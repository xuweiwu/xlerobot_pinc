#!/usr/bin/env python3
"""VR teleop entrypoint for XLerobotPinc arms plus optional mobile base.

VR head control is intentionally not part of this entrypoint.
"""

from lerobot.robots.xlerobot_pinc.vr_teleop import run_vr_teleop_entrypoint


if __name__ == "__main__":
    run_vr_teleop_entrypoint(default_enable_platform=True)
