"""Exercise the Meca Eye configuration at both hardware SDK boundaries."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import admittance_entry as entry
from hardware.sensor_runtime import SensorReadError


CONFIG = Path(__file__).resolve().parents[1] / "config" / "config_admit_meca_eye.yaml"


@pytest.fixture
def sdk(monkeypatch):
    calls = []
    frame = SimpleNamespace(
        timestamp=10000,
        force=[2.0, 0.5, -3.0],
        torque=[0.1, 0.01, -0.2],
        status=SimpleNamespace(val=0, invalid=False, raw=False, overrange=False),
    )

    class Driver:
        def __init__(self, path):
            config = json.loads(Path(path).read_text())["driver_config"]
            assert config["product_name"] == "BFT-MN2S-SER-UB"
            assert config["communication_interface_name"] == "Bota_Binary"
            calls.append(config["communication_interface_params"]["com_port"])

        def configure(self):
            calls.append("configure")
            return True

        def tare(self):
            calls.append("tare")
            return True

        def activate(self):
            calls.append("activate")
            return True

        def read_frame(self):
            return frame

        def shutdown(self):
            calls.append("sensor shutdown")

    monkeypatch.setitem(sys.modules, "bota_driver", SimpleNamespace(BotaDriver=Driver))
    return frame, calls


@pytest.mark.parametrize(("system", "override", "port"), [
    ("Linux", None, "/dev/ttyACM0"),
    ("Windows", None, "COM3"),
    ("Windows", "COM7", "COM7"),
])
def test_sensor_only_cli(monkeypatch, sdk, capsys, system, override, port):
    _, calls = sdk
    monkeypatch.setattr(entry.platform, "system", lambda: system)
    argv = [
        "admittance_entry.py", "--config", str(CONFIG), "--sensor-only",
        "--samples", "2", "--sample-period", "0",
    ]
    if override is not None:
        argv.extend(["--sensor-port", override])
    monkeypatch.setattr(sys, "argv", argv)
    entry.main()
    assert calls == [port, "configure", "tare", "activate", "sensor shutdown"]
    samples = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(samples) == 2
    assert samples[0]["wrench_raw_SI"] == [2, 0.5, -3, 0.1, 0.01, -0.2]
    assert samples[0]["wrench_control_SI"] == [2, 0, -3, 0.1, 0, -0.2]
    assert samples[1]["sequence"] == samples[0]["sequence"] == 1
    assert samples[1]["received_monotonic_s"] == samples[0]["received_monotonic_s"]


def test_observed_device_wrap_and_stale_frame(sdk):
    frame, _ = sdk
    config = entry._load_and_resolve_config(CONFIG)
    runtime = entry._create_sensor(config, "/dev/ttyACM0", 1.0)
    # Learning's sensor-only observation on SN001375 (firmware V1.0.19).
    frame.timestamp = 715783059
    runtime.start()
    try:
        frame.timestamp = 3072
        runtime.get_wrench_sample()
        assert runtime.last_sample.sequence == 2
        assert runtime.driver.timestamp_wraps == 1
        runtime.clock = lambda: runtime.last_sample.received_monotonic_s + 0.201
        with pytest.raises(SensorReadError, match="stale sensor sample"):
            runtime.get_wrench_sample()
    finally:
        runtime.shutdown()


def test_hardware_session_position_commands_and_sensor_fault(monkeypatch, sdk):
    from types import ModuleType

    frame, calls = sdk
    robot_joints = [0.0, 14.3239, 40.1070, 0.0, -25.7831, 0.0]
    commands = []

    def connect(*, address, enable_synchronous_mode):
        assert address == "192.168.0.100"
        assert enable_synchronous_mode is False
        calls.append("connect")

    robot = SimpleNamespace(
        Connect=connect,
        ActivateAndHome=lambda: calls.append("home"),
        WaitHomed=lambda: calls.append("wait homed"),
        GetJoints=lambda: robot_joints,
        MoveJoints=lambda *angles: commands.append(angles),
        ClearMotion=lambda: calls.append("clear motion"),
        WaitIdle=lambda: calls.append("wait idle"),
        DeactivateRobot=lambda: calls.append("deactivate"),
        WaitDeactivated=lambda: calls.append("wait deactivated"),
        Disconnect=lambda: calls.append("disconnect"),
    )
    meca_package = ModuleType("mecademicpy")
    meca_package.robot = SimpleNamespace(Robot=lambda: robot)
    monkeypatch.setitem(sys.modules, "mecademicpy", meca_package)
    monkeypatch.setitem(sys.modules, "mecademicpy.robot", meca_package.robot)
    monkeypatch.setattr(entry.time, "sleep", lambda _: None)
    config = entry._load_and_resolve_config(CONFIG)
    session = entry.HardwareAdmittanceSession(config, "192.168.0.100", "/dev/ttyACM0", 1.0, True)
    session.connect()
    try:
        assert calls[:7] == [
            "/dev/ttyACM0", "configure", "tare", "activate", "connect", "home", "wait homed",
        ]
        np.testing.assert_allclose(session.read_state()[0], np.deg2rad(robot_joints))
        session.start_handguide(max_steps=1)
        session._handguide_thread.join(timeout=5)
        assert not session.is_handguide_running()
        assert len(commands) == 1 and len(commands[0]) == 6
        expected = np.deg2rad(robot_joints) + session.controller.dq * session.dt
        np.testing.assert_allclose(commands[0], np.rad2deg(expected), atol=1e-9)

        frame.status.val = 4
        session.start_handguide(max_steps=1)
        session._handguide_thread.join(timeout=5)
        assert len(commands) == 1
        assert calls[-1] == "clear motion"
        with pytest.raises(RuntimeError, match="Reconnect after sensor fault"):
            session.start_handguide(max_steps=1)
    finally:
        session.disconnect()
    assert calls[-5:] == ["sensor shutdown", "wait idle", "deactivate", "wait deactivated", "disconnect"]


def test_tip_wrench_matches_model_at_nonzero_joint_angles():
    from controller.integrated_admittance_controller import IntegratedAdmittanceController

    config = entry._load_and_resolve_config(CONFIG)
    controller = IntegratedAdmittanceController(config)
    q = entry._extract_home_joint_rad(config)
    sensor_pose = np.asarray(controller.robot.get_link_transform("mate_connector_12", q, "meca_base_link"))
    tip_pose = np.asarray(controller.robot.get_link_transform("ee_tool_tip", q, "meca_base_link"))
    wrench = np.array([2, -3, 5, -0.3, 0.2, 0.1])
    world_force = sensor_pose[:3, :3] @ wrench[:3]
    world_torque = sensor_pose[:3, :3] @ wrench[3:] + np.cross(
        sensor_pose[:3, 3] - tip_pose[:3, 3], world_force
    )
    expected = np.concatenate((tip_pose[:3, :3].T @ world_force, tip_pose[:3, :3].T @ world_torque))
    np.testing.assert_allclose(controller._wrench_at_tip(wrench), expected, atol=1e-9)
