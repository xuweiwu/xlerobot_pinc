"""Live VR teleop runner helpers for XLerobotPinc."""

from __future__ import annotations

import argparse
import logging
import time
import traceback

from .config import XLerobotPincVRTeleopConfig, add_vr_teleop_args
from .teleoperator import XLerobotPincVRTeleoperator


def connect_xlerobot(robot_id: str) -> XLerobotPinc:
    from ..config_xlerobot_pinc import XLerobotPincConfig
    from ..xlerobot_pinc import XLerobotPinc

    robot_config = XLerobotPincConfig(id=robot_id, use_degrees=True)
    robot = XLerobotPinc(robot_config)
    robot.connect()
    return robot


def run_vr_teleop_entrypoint(*, default_enable_platform: bool = False) -> None:
    parser = argparse.ArgumentParser(description="XLerobotPinc shared VR teleop")
    add_vr_teleop_args(parser)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    config = XLerobotPincVRTeleopConfig.from_env()
    config.enable_platform_teleop = default_enable_platform
    config.with_cli_overrides(args)
    run_dual_arm_vr_teleop(
        robot_id=args.robot_id,
        config=config,
        move_to_start=not args.skip_start_pose,
    )


def run_dual_arm_vr_teleop(
    *,
    robot_id: str = "ambient_xlerobot_pinc",
    config: XLerobotPincVRTeleopConfig | None = None,
    move_to_start: bool = True,
) -> None:
    from lerobot.utils.robot_utils import precise_sleep

    print("XLerobotPinc VR Teleop")
    print("=" * 50)
    robot = None
    teleop = None
    try:
        config = config or XLerobotPincVRTeleopConfig.from_env()
        robot = connect_xlerobot(robot_id)
        print("[MAIN] Robot connection successful")
        print(f"[MAIN] Mobile platform enabled: {robot.has_mobile_platform}")
        print(f"[MAIN] VR platform teleop requested: {config.enable_platform_teleop}")

        continue_choice = input("Do you want to continue to teleop the robot? (y/n, [default y]): ").strip().lower()
        if continue_choice in {"n", "no"}:
            return

        teleop = XLerobotPincVRTeleoperator(robot, config=config)
        teleop.connect(start_monitor=True)
        if move_to_start:
            print("[MAIN] Moving robot to start pose...")
            teleop.move_to_start()
            print("[MAIN] Robot in start pose")

        print("[MAIN] Starting VR control loop")
        while True:
            start = time.perf_counter()
            if teleop.right_button_pressed(config.button_map.quit):
                print("[MAIN] Quit requested from right controller")
                break
            if teleop.right_button_pressed(config.button_map.move_to_start):
                print("[MAIN] Move-to-start requested")
                teleop.move_to_start()

            action = teleop.get_action()
            robot.send_action(action)

            precise_sleep(1.0 / config.fps - (time.perf_counter() - start))

    except Exception as exc:
        print(f"Program execution failed: {exc}")
        traceback.print_exc()
    finally:
        if teleop is not None:
            teleop.disconnect()
        if robot is not None:
            try:
                if teleop is not None:
                    teleop.move_home()
                robot.disconnect()
            except Exception:
                traceback.print_exc()
