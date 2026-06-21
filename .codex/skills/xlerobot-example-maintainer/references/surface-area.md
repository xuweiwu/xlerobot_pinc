# XLerobot Example Maintainer Reference

## Main example files

- `examples/xlerobot_pinc/keyboard_teleop_full_body.py`
  Keyboard teleop, head control, optional base behavior, URDF env usage.
- `examples/xlerobot_pinc/vr_teleop_full_body.py`
  VR entrypoint for arms plus optional base. VR must not command head motion.
- `examples/xlerobot_pinc/vr_teleop_dualarm.py`
  Thin dual-arm VR teleop entrypoint over the shared VR runner.
- `examples/xlerobot_pinc/vr_teleop_dualarm_dataset.py`
  Thin dataset-recording CLI wrapper.
- `examples/xlerobot_pinc/vr_dataset_recording.py`
  Example-local dataset recording orchestration for VR teleop.
- `examples/xlerobot_pinc/pi05_inference_dualarm.py`
  Inference-oriented example using the same robot/config surface.

## VR teleop package

- `src/lerobot/robots/xlerobot_pinc/vr_teleop/config.py`
  Tunables and button mapping for the VR teleoperator.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/input_state.py`
  Button, thumbstick mode, and goal state helpers.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/arm_controller.py`
  Arm IK, stale/reanchor safety, precision mode, gripper logic, and action-key constants.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/base_controller.py`
  Optional base command mapping, always gated by teleop config and robot capability.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/teleoperator.py`
  LeRobot-style teleoperator surface and DAgger intervention hooks.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/ipol.py`
  Startup/home interpolation helpers.
- `src/lerobot/robots/xlerobot_pinc/vr_teleop/runners.py`
  Live teleop CLI glue; keep dataset recording out of this package.

## Standalone debug helpers

- `examples/so107_follower/keyboard_joint_control.py`
  Single-arm joint-space keyboard teleop for SO107 debugging.
- `examples/so107_follower/keyboard_ee_control.py`
  Single-arm end-effector keyboard teleop using `XLEROBOT_URDF_PATH`.

## Shared dependencies

- `src/lerobot/robots/xlerobot_pinc/config_xlerobot_pinc.py`
- `src/lerobot/robots/xlerobot_pinc/xlerobot_pinc.py`
- `XLeVR/xlevr/inputs/base.py`
- `XLeVR/xlevr/inputs/vr_ws_server.py`
- `XLeVR/vr_monitor.py`
- `load_xlerobot_env.sh`
- `xlerobot_user_config.example.json`
- `README.md`

## Coordinated changes to watch for

### Config or env var changes

Update:
- config consumer
- env loader
- JSON template
- every affected example
- README

### Base/no-base behavior changes

Check:
- `robot.has_mobile_platform` gating in examples
- `.vel` action usage in the robot class
- any example-level flags such as `ENABLE_BASE`
- VR `enable_platform_teleop` and base thumbstick mode handling

### VR teleop control changes

Check:
- public imports from `lerobot.robots.xlerobot_pinc.vr_teleop`
- XLeVR `ControlGoal` and websocket validation when payload fields change
- `XLerobotPincVRTeleoperator` action schema and DAgger hooks
- stale/reanchor, precision toggle, idle thumbstick forwarding, and gripper/platform mode tests
- README controls, CLI examples, stale behavior, and no-head-motion statement

Do not reintroduce dataset helpers into the VR teleop package API. Keep dataset features in `examples/xlerobot_pinc/vr_dataset_recording.py`.

### URDF or camera setup changes

Check:
- `XLEROBOT_URDF_PATH` usage
- example startup assumptions
- README operator instructions
- the standalone SO107 debug helpers if the change affects shared URDF handling
