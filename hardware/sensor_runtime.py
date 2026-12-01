"""Configurable sensor boundary; drivers return bias-corrected device samples."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Protocol

import numpy as np

from .ftstack_runtime import BotaFTStackRuntime, load_sdk_config, validate_timestamp_wrap_period


_LOGGER = logging.getLogger(__name__)


class SensorReadError(RuntimeError):
    """The sensor has no usable, fresh measurement for control."""


@dataclass(frozen=True)
class DeviceSample:
    wrench: np.ndarray
    received_monotonic_s: float
    sequence: int
    status: int
    device_timestamp_us: int | None = None


class ForceSensorDriver(Protocol):
    def start(self) -> None: ...
    def read_device_sample(self) -> DeviceSample: ...
    def shutdown(self) -> None: ...


def sensor_settings(config: dict) -> dict:
    settings = dict(config.get("hardware", {}).get("force_sensor", {}) or {})
    driver = str(settings.get("driver", "bota_serial"))
    if driver != "bota_ftstack":
        raise ValueError(f"expected bota_ftstack, got {driver!r}")
    allowed = {
        "driver", "port", "ports", "alpha", "frame", "axis_order", "sign", "force_unit", "torque_unit",
        "deadband", "stale_timeout_s", "ok_status", "driver_options", "allow_throttled",
    }
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"unknown force_sensor settings: {sorted(unknown)}")
    order = settings.get("axis_order", list(range(6)))
    if (not isinstance(order, (list, tuple)) or len(order) != 6
            or any(type(index) is not int for index in order)
            or sorted(order[:3]) != [0, 1, 2] or sorted(order[3:]) != [3, 4, 5]):
        raise ValueError("axis_order must permute force axes 0..2 and torque axes 3..5 separately")
    signs = np.asarray(settings.get("sign", [1] * 6), dtype=float).reshape(-1)
    if signs.size != 6 or not np.all(np.isin(signs, [-1, 1])):
        raise ValueError("sign must contain six values, each +1 or -1")
    force_unit = settings.get("force_unit", "N")
    torque_unit = settings.get("torque_unit", "Nm")
    alpha = float(settings.get("alpha", config.get("parameters", {}).get("force_sensor_alpha", 0.1)))
    thresholds = np.asarray(settings.get("deadband", [1, 1, 1, 0.02, 0.02, 0.02]), dtype=float).reshape(-1)
    timeout = float(settings.get("stale_timeout_s", 0.2))
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("sensor alpha must be in [0, 1]")
    if thresholds.size != 6 or not np.all(np.isfinite(thresholds)) or np.any(thresholds < 0):
        raise ValueError("deadband must contain six nonnegative SI thresholds")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("stale_timeout_s must be positive")
    allow_throttled = settings.get("allow_throttled", False)
    if type(allow_throttled) is not bool:
        raise ValueError("allow_throttled must be a boolean")
    options = settings.get("driver_options", {})
    if not isinstance(options, dict) or set(options) - {
        "config_file", "tare_on_start", "startup_timeout_s", "timestamp_wrap_period_us"
    }:
        raise ValueError("invalid bota_ftstack driver_options")
    if "timestamp_wrap_period_us" in options:
        validate_timestamp_wrap_period(options["timestamp_wrap_period_us"])
    port = str(settings.get("port", "/dev/ttyACM0"))
    sdk = load_sdk_config(options.get("config_file"), port)
    if settings.get("ok_status", 0) != 0:
        raise ValueError("bota_ftstack ok_status must be 0; only the throttled bit may be allowed explicitly")
    if allow_throttled and sdk["driver_config"]["communication_interface_name"] != "Bota_Binary":
        raise ValueError("allow_throttled requires the Gen A Bota_Binary interface")
    if force_unit != "N" or torque_unit != "Nm":
        raise ValueError("Bota FT Stack already reports SI units; use N and Nm")
    return dict(
        settings, driver=driver, port=port, alpha=alpha,
        axis_order=order, sign=signs.tolist(), deadband=thresholds.tolist(),
        force_unit=force_unit, torque_unit=torque_unit, stale_timeout_s=timeout,
        ok_status=int(settings.get("ok_status", 0)), driver_options=options,
        allow_throttled=allow_throttled,
    )


class ConfiguredForceSensorRuntime:
    """Apply mapping/filtering exactly once, retaining transport metadata."""

    def __init__(self, driver: ForceSensorDriver, settings: dict, *, clock=time.monotonic):
        self.driver = driver
        self.settings = settings
        self.clock = clock
        self.previous = np.zeros(6)
        self.last_sample: DeviceSample | None = None
        self.throttled_frames = 0
        self._last_throttled_frame = None
        self._last_throttled_warning_s = float("-inf")

    def start(self) -> None:
        self.previous[:] = 0
        self.last_sample = None
        self.throttled_frames = 0
        self._last_throttled_frame = None
        self._last_throttled_warning_s = float("-inf")
        try:
            self.driver.start()
            self.get_wrench_sample()  # verify readiness before control starts
            self.previous[:] = 0  # readiness checks must not pre-charge the filter
        except Exception:
            self.driver.shutdown()
            raise

    def get_wrench_sample(self, *, use_deadband: bool = True) -> tuple[np.ndarray, np.ndarray]:
        try:
            sample = self.driver.read_device_sample()
            now = float(self.clock())
            age = now - float(sample.received_monotonic_s)
            value = np.asarray(sample.wrench, dtype=float).reshape(6)
            sequence = int(sample.sequence)
        except Exception as exc:
            raise SensorReadError(f"sensor read failed: {exc}") from exc
        if not np.isfinite(age) or age < 0 or age > self.settings["stale_timeout_s"]:
            raise SensorReadError(f"stale sensor sample (age={age:.3f}s)")
        throttled = (self.settings.get("allow_throttled", False)
                     and self.settings["driver"] == "bota_ftstack" and sample.status == 1)
        if sequence <= 0 or (sample.status != self.settings["ok_status"] and not throttled):
            raise SensorReadError(f"invalid sensor status={sample.status}, sequence={sample.sequence}")
        if not np.all(np.isfinite(value)):
            raise SensorReadError("sensor wrench contains NaN/Inf")
        if throttled:
            key = (sequence, sample.received_monotonic_s)
            if key != self._last_throttled_frame:
                self.throttled_frames += 1
                self._last_throttled_frame = key
            # Keep full physical status in last_sample/JSON. Do not turn 1 into
            # 0, refresh cached timestamps or relax freshness/finite checks.
            if now - self._last_throttled_warning_s >= 5.0:
                _LOGGER.warning("Bota throttled: status=1, sequence=%d, age=%.3fs, "
                                "throttled_frames=%d; accepting fresh calibrated data",
                                sequence, age, self.throttled_frames)
                self._last_throttled_warning_s = now
        raw = value[self.settings["axis_order"]] * self.settings["sign"]
        alpha = self.settings["alpha"]
        self.previous = alpha * raw + (1 - alpha) * self.previous
        control = self.previous.copy()
        if use_deadband:
            control[np.abs(control) < self.settings["deadband"]] = 0.0
        self.last_sample = sample
        return raw, control

    def shutdown(self) -> None:
        self.driver.shutdown()


def create_force_sensor_runtime(config: dict) -> ConfiguredForceSensorRuntime:
    settings = sensor_settings(config)
    driver = BotaFTStackRuntime(port=settings["port"], **settings["driver_options"])
    return ConfiguredForceSensorRuntime(driver, settings)
