#!/usr/bin/env python3
"""Dual-arm VR dataset collection entrypoint for XLerobotPinc."""

import argparse
import logging

from lerobot.robots.xlerobot_pinc.vr_teleop import XLerobotPincVRTeleopConfig, add_vr_teleop_args

try:
    from vr_dataset_recording import run_dual_arm_vr_dataset
except ImportError:
    from examples.xlerobot_pinc.vr_dataset_recording import run_dual_arm_vr_dataset

TASK_DESCRIPTION = "Take apart the LEGO build and put all disassembled pieces into the grey zippered bag."
HF_REPO_ID = "ambient-robots/take-part-lego-build-fulltask"
NUM_EPISODES = 50
EPISODE_TIME_SEC = 180
RECORD_ENV_RESET = True


def main() -> None:
    parser = argparse.ArgumentParser(description="XLerobotPinc dual-arm VR dataset collection")
    add_vr_teleop_args(parser)
    parser.add_argument("--task-description", default=TASK_DESCRIPTION)
    parser.add_argument("--hf-repo-id", default=HF_REPO_ID)
    parser.add_argument("--num-episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--episode-time-sec", type=float, default=EPISODE_TIME_SEC)
    parser.add_argument("--dataset-root")
    parser.add_argument("--no-record-env-reset", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )

    config = XLerobotPincVRTeleopConfig.from_env().with_cli_overrides(args)
    config.enable_platform_teleop = False

    run_dual_arm_vr_dataset(
        task_description=args.task_description,
        hf_repo_id=args.hf_repo_id,
        num_episodes=args.num_episodes,
        episode_time_sec=args.episode_time_sec,
        record_env_reset=not args.no_record_env_reset,
        robot_id=args.robot_id,
        config=config,
        dataset_root=args.dataset_root,
    )


if __name__ == "__main__":
    main()
