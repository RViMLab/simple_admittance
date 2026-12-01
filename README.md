# Standalone Admittance Module

This folder is an independent admittance-control module using local `IntegratedAdmittanceController` (optas-based).
This project received hardware support from the BOTA System.

## Contents

- `admittance_entry.py`: runtime entry for simulation, hardware, GUI, and FTStack sensor sampling
- `controller/integrated_admittance_controller.py`: standalone integrated controller
- `controller/qp_builder.py`: standalone QP builder
- `controller/config_schema.py`: standalone config schema
- `config/config_admit.yaml`: legacy setup
- `config/config_admit_meca_eye.yaml`: Meca Eye with the MiniONE Gen A sensor
- `urdf/meca_robot_with_botaandshaft.urdf`: standalone URDF
- `meshes/`: URDF mesh assets
- `hardware/ftsensor.py`: legacy serial force sensor driver
- `hardware/ftstack_runtime.py`: MiniONE Gen A SDK adapter

## Dependencies

- `numpy`
- `pyoptas`
- `mecademicpy`
- `pyyaml`
- `optas`
- `casadi`
- `pyserial`
- `crc`
- `mecademicpy` (hardware mode only)

## Optas Setup

Install required packages:

```bash
pip install optas casadi numpy pyyaml pyserial crc mecademicpy pyoptas
```

Quick check:

```bash
python -c "import optas, casadi; print('optas/casadi ok')"
```

If you run in ROS environment, `ament_index_python` can be used automatically.
In standalone mode, this module falls back to local URDF path from config.

## Meca Eye with MiniONE Gen A

The Meca Eye configuration uses the local `urdf/meca_bota_eye.urdf` and its mesh
assets from the `admittance_learning` Meca Eye profile. The controller tracks
`ee_tool_tip` and transfers the six-axis wrench from `mate_connector_12` to the
tip frame and origin before applying the admittance law.

Install the SDK version used by the reference hardware setup:

```bash
python -m pip install bota-driver==1.1.18
```

To read the real sensor without connecting to a robot, start with no external
contact force so the SDK can tare:

```bash
python admittance_entry.py --config config/config_admit_meca_eye.yaml --sensor-only --samples 100
```

For the robot position-command loop or GUI:

```bash
python admittance_entry.py --config config/config_admit_meca_eye.yaml --mode hardware --robot-ip 192.168.0.100
python admittance_entry.py --config config/config_admit_meca_eye.yaml --mode gui --robot-ip 192.168.0.100
```

The profile selects its port from `hardware.force_sensor.ports`. The defaults
are `/dev/ttyACM0` on Linux and `COM3` on Windows. Edit the Windows entry to match
the MiniONE port shown in Device Manager. A fixed `hardware.force_sensor.port`
overrides the platform entry. `--sensor-port` takes precedence over both.

On Windows x64, the pinned SDK provides a wheel for CPython 3.12 and later:

```powershell
py -3.12 -m pip install bota-driver==1.1.18
py -3.12 admittance_entry.py --config config/config_admit_meca_eye.yaml --sensor-only
```

Hardware and GUI mode use the same port selection.

The configured `715827883` µs timestamp wrap period was measured
on MiniONE SN001375 with firmware V1.0.19. Verify the counter period before using
the profile with a different device or firmware.

The interface acceptance tests run with SDK substitutes and require the
controller dependencies and pytest:

```bash
python -m pytest -q tests/test_meca_eye.py
```

## Config Notes (`config/config_admit.yaml`)

Required:

- `parameters.urdf_string`:
  - relative path is resolved from `config/` folder
  - default: `../urdf/meca_robot_with_botaandshaft.urdf`
- `parameters.end_link_name`: tracking link for Jacobian/QP
- `parameters.tip_link_name`: admittance mount frame used for twist transform
- `parameters.dt`: controller step time

QP / limits:

- `parameters.wp`, `parameters.wr`, `parameters.wdq`: twist/velocity costs
- `parameters.q_min`, `parameters.q_max`, `parameters.dq_max`: joint bounds

Admittance:

- `admittance.force_gain`, `admittance.torque_gain`
- `admittance.mass`, `admittance.rot_mass`
- `admittance.damping`, `admittance.rot_damping`
- `admittance.compliance_offset`
- `admittance.reduandant_pos_axis`, `admittance.reduandant_rot_axis` (optional)

## Run

Simulation:

```bash
python admittance_entry.py --mode sim --steps 0
```

Hardware:
(Linux)
```bash
python admittance_entry.py --mode hardware --steps 0 --robot-ip 192.168.0.100 --sensor-port /dev/ttyUSB0
```
(Windows)
```bash
python admittance_entry.py --mode hardware --steps 0 --robot-ip 192.168.0.100 --sensor-port COM3
```

GUI (pure Python `tkinter`, hardware only):
```bash
python admittance_entry.py --mode gui --robot-ip 192.168.0.100 --sensor-port /dev/ttyUSB0
```

Buttons in GUI:
- `Hand-Guide`: enter/stop admittance hand-guiding mode
- `Home`: move robot to predefined home joint angles from config (`parameters.home_joint_deg`)
- `Record`: start/stop CSV recording
- `Replay`: replay the latest recorded CSV trajectory using joint points (`q1_deg ... q6_deg`)

Replay behavior details:
- Replay uses the most recent file in `records/` matching `admittance_record_*.csv` (or the file from the latest `Record` action in the current GUI session).
- Replay timing follows the recorded `elapsed_s` column to preserve trajectory timing.
- Replay command source is joint angle columns `q1_deg ... q6_deg`.
- Starting replay automatically stops `Hand-Guide` and `Record` to avoid command conflicts.
- `Home` also stops replay before moving to the home point.
- Press `Replay` again while replay is running to stop playback.

Recording CSV format:
- `timestamp_unix_s`, `elapsed_s`
- `q1_rad ... q6_rad`
- `q1_deg ... q6_deg`
- `fx, fy, fz, mx, my, mz`
