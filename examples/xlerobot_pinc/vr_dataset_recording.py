#!/usr/bin/env python3
"""Dataset recording runner for XLerobotPinc VR teleoperation.

This module intentionally lives with the examples instead of the reusable
``lerobot.robots.xlerobot_pinc.vr_teleop`` package so recording orchestration
stays decoupled from the teleoperator/control stack.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

from lerobot.robots.xlerobot_pinc.vr_teleop import (
    ARM_ACTION_KEYS,
    DUAL_ARM_START_POS,
    JointIpol,
    XLerobotPincVRTeleopConfig,
    XLerobotPincVRTeleoperator,
    connect_xlerobot,
)


def _dataset_arm_features() -> dict[str, Any]:
    names = list(ARM_ACTION_KEYS)
    return {
        "action": {"dtype": "float32", "shape": (len(names),), "names": names},
        "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
    }


def create_vr_dataset(robot, *, repo_id: str, fps: int, root: str | Path | None = None):
    from datetime import datetime

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import hw_to_dataset_features
    from lerobot.utils.constants import OBS_STR

    timestamp_suffix = datetime.now().strftime("%Y-%m-%d-%H-%M")
    dataset_repo_id = f"{repo_id}_{timestamp_suffix}"
    if root is None:
        safe_repo_path = repo_id.replace("/", "_")
        root = Path.home() / ".cache" / "huggingface" / "lerobot" / f"{safe_repo_path}_{timestamp_suffix}"

    dataset_features = {**_dataset_arm_features(), **hw_to_dataset_features(robot._cameras_ft, OBS_STR)}
    return LeRobotDataset.create(
        repo_id=dataset_repo_id,
        root=str(root),
        fps=fps,
        features=dataset_features,
        robot_type=robot.name,
        image_writer_processes=4,
        image_writer_threads=8,
    )


def run_dual_arm_vr_dataset(
    *,
    task_description: str,
    hf_repo_id: str,
    num_episodes: int,
    episode_time_sec: float,
    record_env_reset: bool,
    robot_id: str = "ambient_xlerobot_pinc",
    config: XLerobotPincVRTeleopConfig | None = None,
    dataset_root: str | Path | None = None,
) -> None:
    from lerobot.datasets.utils import build_dataset_frame
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.robot_utils import precise_sleep

    config = config or XLerobotPincVRTeleopConfig.from_env()
    config.enable_platform_teleop = False
    robot = None
    dataset = None
    teleop = None
    joint_ipol = None

    try:
        robot = connect_xlerobot(robot_id)
        dataset = create_vr_dataset(robot, repo_id=hf_repo_id, fps=config.fps, root=dataset_root)
        teleop = XLerobotPincVRTeleoperator(robot, config=config)
        teleop.connect(start_monitor=True)
        teleop.move_to_start()
        joint_ipol = JointIpol(fps=config.fps, kp=0.8, duration=3.0)

        recorded_episodes = 0
        while recorded_episodes < num_episodes:
            input("Press ENTER to start the next episode ...")
            print(f"[DATASET] Start episode {recorded_episodes}")
            episode_started = False
            start_episode_t = None
            rerecord_episode = False
            exit_episode = False
            stop_recording = False
            if teleop.vr_monitor is not None:
                teleop.vr_monitor.reset_goal_queues()

            while True:
                start_loop_t = time.perf_counter()
                action = teleop.get_action()

                if teleop.right_button_pressed(config.button_map.quit):
                    exit_episode = True
                    print("[DATASET] Exit episode requested")
                if teleop.right_button_pressed(config.button_map.dataset_rerecord):
                    rerecord_episode = True
                    exit_episode = True
                    print("[DATASET] Rerecord requested")
                if teleop.left_button_pressed(config.button_map.dataset_stop):
                    stop_recording = True
                    exit_episode = True
                    print("[DATASET] Stop recording requested")

                if teleop.had_new_goal and not episode_started:
                    episode_started = True
                    start_episode_t = time.perf_counter()

                if exit_episode:
                    break
                if episode_started and time.perf_counter() - start_episode_t >= episode_time_sec:
                    break

                robot.send_action(action)

                if episode_started and dataset is not None:
                    camera_obs = robot.get_camera_observation()
                    obs = {**teleop.last_observation, **camera_obs}
                    observation_frame = build_dataset_frame(dataset.features, obs, prefix=OBS_STR)
                    action_frame = build_dataset_frame(dataset.features, action, prefix=ACTION)
                    frame = {**observation_frame, **action_frame, "task": task_description}
                    dataset.add_frame(frame)

                precise_sleep(1.0 / config.fps - (time.perf_counter() - start_loop_t))

            if record_env_reset and not rerecord_episode:
                joint_ipol.plan_to_target(
                    robot,
                    teleop.left_arm,
                    teleop.right_arm,
                    ctrl_freq=config.fps,
                    target_positions=DUAL_ARM_START_POS,
                )
                while joint_ipol.ipol_step < joint_ipol.num_via_points:
                    start_loop_t = time.perf_counter()
                    action, joint_obs = joint_ipol.get_next_action(robot)
                    robot.send_action(action)
                    camera_obs = robot.get_camera_observation()
                    obs = {**joint_obs, **camera_obs}
                    observation_frame = build_dataset_frame(dataset.features, obs, prefix=OBS_STR)
                    action_frame = build_dataset_frame(dataset.features, action, prefix=ACTION)
                    frame = {**observation_frame, **action_frame, "task": task_description}
                    dataset.add_frame(frame)
                    precise_sleep(1.0 / config.fps - (time.perf_counter() - start_loop_t))
                joint_ipol.reset_ipol(teleop.left_arm, teleop.right_arm)
            else:
                teleop.move_to_start()

            if rerecord_episode:
                dataset.clear_episode_buffer()
                continue

            dataset.save_episode()
            print(f"[DATASET] Saved episode {recorded_episodes}")
            recorded_episodes += 1
            if stop_recording:
                break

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
        if dataset is not None:
            dataset.finalize()
            print(
                f"Collected Dataset {dataset.repo_id}: "
                f"{dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames"
            )
