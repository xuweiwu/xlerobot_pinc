---
name: xlerobot-example-maintainer
description: Update and verify the example scripts under `examples/xlerobot_pinc/` and the standalone debug helpers under `examples/so107_follower/` when robot config, VR teleop, environment variables, optional mobile-base behavior, URDF handling, or camera/runtime assumptions change. Use when Codex needs to keep examples consistent with `XLerobotPinc`, `XLerobotPincConfig`, `load_xlerobot_env.sh`, or the user runtime JSON schema.
---

# Xlerobot Example Maintainer

## Overview

Use this skill for coordinated maintenance of the example scripts. Focus on consistency between example behavior, the unified robot/config implementation, and the env-backed runtime setup.

## Workflow

1. Read the relevant example scripts in `examples/xlerobot_pinc/`, and include `examples/so107_follower/` when the task touches shared single-arm assumptions such as URDF handling or debug workflows.
2. Read `src/lerobot/robots/xlerobot_pinc/config_xlerobot_pinc.py` and `src/lerobot/robots/xlerobot_pinc/xlerobot_pinc.py`.
3. For VR teleop tasks, read `src/lerobot/robots/xlerobot_pinc/vr_teleop/` before editing examples, and read the XLeVR input files when the browser/controller protocol changes.
4. Read `load_xlerobot_env.sh` and `xlerobot_user_config.example.json` when the task touches env-driven behavior.
5. Update every affected example in the same iteration when a shared assumption changes.
6. Update `README.md` if the operator-facing workflow changes.

## Operating Rules

- Gate base-only behavior on `robot.has_mobile_platform` or the corresponding config state.
- Avoid script-specific user path edits; prefer env-driven values such as `XLEROBOT_URDF_PATH`.
- Keep example naming concise and scope-oriented under both `examples/xlerobot_pinc/` and `examples/so107_follower/`.
- Prefer removing obsolete duplicated examples when a unified example fully replaces them.
- Do not change control semantics casually in one script while leaving sibling examples inconsistent.
- Keep VR examples as thin entrypoints over `src/lerobot/robots/xlerobot_pinc/vr_teleop/`; dataset recording belongs in `examples/xlerobot_pinc/`, not the VR teleop package API.
- Preserve VR safety semantics: no `head_` action keys, platform motion gated on config and `robot.has_mobile_platform`, and DAgger hooks independent from `get_action()`.

## High-Risk Surfaces

- `has_mobile_platform` changes affect both robot actions and example control paths.
- `XLEROBOT_*` env changes can break example startup silently if only some scripts are updated.
- VR teleop spans XLeVR validation, the robot-local VR package, examples, tests, and README controls documentation.
- Thumbstick/trigger mappings are operator muscle memory; preserve the left-trigger gripper/platform mode toggle, neutral gate, stale/reanchor behavior, and no-drift idle forwarding unless the task explicitly changes them.

## Validation

- Run `python -m compileall src examples/so107_follower examples/xlerobot_pinc`.
- For VR teleop changes, run `python -m unittest tests.test_xlerobot_vr_teleop tests.test_xlevr_validation` and `python -m compileall XLeVR`.
- Grep for env vars or config keys touched by the change across all examples.
- Re-read `README.md` if the example invocation or setup assumptions changed.

## References

- Read `references/surface-area.md` for file grouping and common coordinated-change patterns.
