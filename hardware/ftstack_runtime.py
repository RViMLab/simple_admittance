"""Official Bota FT Stack adapter for device-specific Gen 0 / Gen A configs.

API reference: https://code.botasys.com/en/gen_a/layer1/driver/driver_py.html
The SDK is optional and imported only when this driver starts.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import time

import numpy as np


_LOGGER = logging.getLogger(__name__)
_TIMESTAMP_MODULUS = 1 << 32
_WRAP_WINDOW_US = 1_000_000


def validate_timestamp_wrap_period(value: int) -> int:
    """A profile may describe a measured counter period, never infer one online."""
    if type(value) is not int or not 2 * _WRAP_WINDOW_US < value <= _TIMESTAMP_MODULUS:
        raise ValueError("timestamp_wrap_period_us must be an integer in 2000001..4294967296")
    return value


def load_sdk_config(config_file: str | None, port: str) -> dict:
    if not config_file:
        raise ValueError("bota_ftstack requires driver_options.config_file: JSON exported for this sensor by the Bota config tool")
    with Path(config_file).expanduser().open() as stream:
        document = json.load(stream)
    config = document.get("driver_config", document)
    if config.get("communication_interface_name") not in {"Bota_Binary", "Bota_Binary_gen0"}:
        raise ValueError("bota_ftstack serial adapter requires Bota_Binary or Bota_Binary_gen0 in the SDK JSON")
    config.setdefault("communication_interface_params", {})["com_port"] = str(port)
    return {"driver_config": config}


class BotaFTStackRuntime:
    """Use nonblocking SDK reads; duplicates never refresh sample freshness."""

    def __init__(self, *, port: str, alpha: float = 1.0, config_file: str | None = None,
                 tare_on_start: bool = True, startup_timeout_s: float = 3.0,
                 timestamp_wrap_period_us: int = _TIMESTAMP_MODULUS):
        del alpha  # the shared sensor boundary owns software filtering
        self.config = load_sdk_config(config_file, port)
        self.tare_on_start = bool(tare_on_start)
        self.startup_timeout_s = float(startup_timeout_s)
        self.timestamp_wrap_period_us = validate_timestamp_wrap_period(timestamp_wrap_period_us)
        if not np.isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be positive and finite")
        self.driver = None
        self._temporary = None
        self._last_timestamp = None
        self._received_s = float("-inf")
        self._sequence = 0
        self.timestamp_wraps = 0

    def start(self) -> None:
        try:
            from bota_driver import BotaDriver
        except ImportError as exc:
            raise RuntimeError("bota_ftstack requires bota-driver; install bota-driver==1.1.18") from exc
        self._temporary = tempfile.TemporaryDirectory(prefix="simple-bota-ftstack-")
        config_path = Path(self._temporary.name) / "sensor.json"
        config_path.write_text(json.dumps(self.config))
        self._last_timestamp, self._sequence = None, 0
        self._received_s = float("-inf")
        self.timestamp_wraps = 0
        try:
            self.driver = BotaDriver(str(config_path))
            if not self.driver.configure():
                raise RuntimeError("Bota FT Stack configure() failed")
            if self.tare_on_start and not self.driver.tare():
                raise RuntimeError("Bota FT Stack tare() failed")
            if not self.driver.activate():
                raise RuntimeError("Bota FT Stack activate() failed")
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                frame = self.driver.read_frame()
                if self._valid_frame(frame):
                    self._observe_timestamp(int(frame.timestamp))
                    return
                time.sleep(0.01)
            raise RuntimeError("Bota FT Stack produced no valid calibrated frame before startup timeout")
        except Exception:
            self.shutdown()
            raise

    @staticmethod
    def _valid_frame(frame, *, allow_zero_timestamp: bool = False) -> bool:
        # SDK status bits: 1=throttled, 2=overrange, 4=invalid, 8=raw.
        # Unknown/reserved bits fail closed, even if boolean flags look valid.
        timestamp = int(frame.timestamp)
        return (0 <= timestamp < _TIMESTAMP_MODULUS
                and (timestamp > 0 or allow_zero_timestamp)
                and int(frame.status.val) in (0, 1)
                and not frame.status.invalid
                and not frame.status.raw and not frame.status.overrange
                and np.all(np.isfinite([*frame.force, *frame.torque])))

    def read_device_sample(self):
        from .sensor_runtime import DeviceSample
        if self.driver is None:
            raise RuntimeError("Bota FT Stack driver has not started")
        frame = self.driver.read_frame()
        # Zero is an uninitialised SDK frame at startup, but is a legitimate
        # uint32 tick at wrap (including repeated cached polls of that tick).
        allow_zero = (self._last_timestamp == 0 or (
            self._last_timestamp is not None
            and self._last_timestamp >= self.timestamp_wrap_period_us - _WRAP_WINDOW_US))
        if not self._valid_frame(frame, allow_zero_timestamp=allow_zero):
            raise RuntimeError(f"invalid Bota FT Stack frame: status={frame.status.val}, "
                               f"timestamp_us={frame.timestamp}, previous_timestamp_us={self._last_timestamp}")
        self._observe_timestamp(int(frame.timestamp))
        # The SDK reports physical units. Preserve all status bits so the
        # common configured runtime can apply the caller's ok_status policy.
        return DeviceSample(np.asarray([*frame.force, *frame.torque], dtype=float),
                            self._received_s, self._sequence, int(frame.status.val),
                            device_timestamp_us=int(frame.timestamp))

    def _observe_timestamp(self, timestamp: int) -> None:
        now = time.monotonic()
        period = self.timestamp_wrap_period_us
        if not 0 <= timestamp < period:
            raise RuntimeError(f"Bota timestamp outside uint32/configured range: timestamp_us={timestamp}, "
                               f"configured_wrap_period_us={period}")
        if (self._last_timestamp is not None and timestamp > self._last_timestamp
                and timestamp - self._last_timestamp >= period // 2):
            # A delayed pre-wrap packet can be numerically greater than the
            # current post-wrap tick. It is not a fresh forward observation.
            raise RuntimeError(
                "Bota timestamp discontinuity; pre-wrap/out-of-order frame or reset suspected: "
                f"previous_timestamp_us={self._last_timestamp}, timestamp_us={timestamp}, "
                f"host_gap_s={now-self._received_s:.6f}, observed_sequence={self._sequence}, "
                f"configured_wrap_period_us={period}")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            delta_us = (timestamp - self._last_timestamp) % period
            host_gap_s = now - self._received_s
            # The SDK uses uint32 microseconds (~71.58 min per wrap). Do not
            # assume its storage width equals the physical counter period.
            # A different period requires explicit, offline-verified config.
            # Never fit a new period to a backwards jump while controlling.
            wrapped = (self._last_timestamp >= period - _WRAP_WINDOW_US
                       and timestamp < _WRAP_WINDOW_US
                       and 0 <= host_gap_s <= 1.0
                       and 0 < delta_us <= min(_WRAP_WINDOW_US,
                                              int((host_gap_s + 0.05) * 1_000_000)))
            if not wrapped:
                raise RuntimeError(
                    "Bota sensor timestamp moved backwards; reset/out-of-order frame suspected: "
                    f"previous_timestamp_us={self._last_timestamp}, timestamp_us={timestamp}, "
                    f"signed_delta_us={timestamp-self._last_timestamp}, "
                    f"uint32_delta_us={(timestamp-self._last_timestamp) % _TIMESTAMP_MODULUS}, "
                    f"wrap_delta_us={delta_us}, configured_wrap_period_us={period}, "
                    f"host_gap_s={host_gap_s:.6f}, observed_sequence={self._sequence}")
            self.timestamp_wraps += 1
            _LOGGER.warning("Bota timestamp wrap: period_us=%d, previous_us=%d, current_us=%d, "
                            "delta_us=%d, host_gap_s=%.6f, wraps=%d",
                            period, self._last_timestamp, timestamp, delta_us, host_gap_s, self.timestamp_wraps)
        if timestamp != self._last_timestamp:
            # The SDK exposes device ticks, not a synchronized host receive
            # clock. Record observation of a *new* frame; polling a duplicate
            # never resets freshness. Avoid assuming identical device/host
            # clock rates (which would cause false stale stops after drift).
            self._last_timestamp = timestamp
            self._received_s = now
            self._sequence += 1

    def shutdown(self) -> None:
        driver, self.driver = self.driver, None
        try:
            if driver is not None:
                driver.shutdown()
        finally:
            if self._temporary is not None:
                self._temporary.cleanup()
                self._temporary = None
