#!/usr/bin/env python3
"""Dual-arm VR teleop entrypoint for XLerobotPinc."""

from lerobot.robots.xlerobot_pinc.vr_teleop import run_vr_teleop_entrypoint


if __name__ == "__main__":
    run_vr_teleop_entrypoint(default_enable_platform=False)
