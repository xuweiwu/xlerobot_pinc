"""Dual-arm interpolation helpers for XLerobotPinc VR teleop startup and reset motion."""

from __future__ import annotations

import time

import numpy as np

from .arm_controller import DUAL_ARM_START_POS, LEFT_JOINT_MAP, RIGHT_JOINT_MAP, XLerobotPincVRArmTeleop


class JointIpol:
    """Dual-arm quadratic spline helper used by teleop and dataset scripts."""

    def __init__(self, *, fps: int, kp: float = 0.8, duration: float = 3.0):
        self.ipol_path = None
        self.ipol_step = 0
        self.num_via_points = 0
        self.target_positions = None
        self.joint_names = tuple(DUAL_ARM_START_POS.keys())
        self.kp = kp
        self.ctrl_freq = fps
        self.duration = duration

    def plan_to_target(
        self,
        robot,
        left_teleop: XLerobotPincVRArmTeleop,
        right_teleop: XLerobotPincVRArmTeleop,
        *,
        ctrl_freq: int | None = None,
        target_positions: dict[str, float] | None = None,
        max_vel_per_joint=None,
        max_acc_per_joint=None,
        max_dev_per_joint=None,
    ):
        from lerobot.utils.quadratic_spline_via_ipol import Limits, QuadraticSplineInterpolator, Via

        if target_positions is None:
            left_target_pos = {full: left_teleop.home_pos[short] for short, full in LEFT_JOINT_MAP.items()}
            right_target_pos = {full: right_teleop.home_pos[short] for short, full in RIGHT_JOINT_MAP.items()}
            target_positions = {**left_target_pos, **right_target_pos}

        self.target_positions = target_positions
        self.ctrl_freq = ctrl_freq or self.ctrl_freq

        left_obs = robot.bus_left_base.sync_read("Present_Position", robot.left_arm_motors)
        right_obs = robot.bus_right_head.sync_read("Present_Position", robot.right_arm_motors)
        obs = {**left_obs, **right_obs}

        q_now = np.array([float(obs[name]) for name in self.joint_names], dtype=float)
        q_goal = np.array([float(target_positions[name]) for name in self.joint_names], dtype=float)

        joint_count = q_now.size
        if max_vel_per_joint is None:
            max_vel_per_joint = np.full(joint_count, 30)
        if max_acc_per_joint is None:
            max_acc_per_joint = np.full(joint_count, 60)
        if max_dev_per_joint is None:
            max_dev_per_joint = np.full(joint_count, 0.0)

        via = [
            Via(q=q_now, max_dev=max_dev_per_joint),
            Via(q=q_goal, max_dev=max_dev_per_joint),
        ]
        limits = Limits(max_vel=np.asarray(max_vel_per_joint), max_acc=np.asarray(max_acc_per_joint))
        ipol = QuadraticSplineInterpolator(via, limits)
        ipol.build()
        ipol.scale_to_duration(self.duration)

        dt = 1.0 / float(self.ctrl_freq)
        _, q, _, _ = ipol.resample(dt)

        self.ipol_path = q.copy()
        self.num_via_points = len(q)
        self.ipol_step = 0

    def get_next_action(self, robot) -> tuple[dict[str, float], dict[str, float]]:
        if self.ipol_path is None:
            return {}, {}

        left_obs = robot.bus_left_base.sync_read("Present_Position", robot.left_arm_motors)
        right_obs = robot.bus_right_head.sync_read("Present_Position", robot.right_arm_motors)
        obs = {**left_obs, **right_obs}

        q_meas = np.array([float(obs[name]) for name in self.joint_names], dtype=float)
        q_ref = self.ipol_path[self.ipol_step, :]
        q_cmd = q_meas + self.kp * (q_ref - q_meas)
        action = {f"{name}.pos": float(q_cmd[i]) for i, name in enumerate(self.joint_names)}

        self.ipol_step += 1
        obs_pos_suffix = {f"{key}.pos": float(value) for key, value in obs.items()}
        return action, obs_pos_suffix

    def execute_plan(
        self,
        robot,
        left_teleop: XLerobotPincVRArmTeleop,
        right_teleop: XLerobotPincVRArmTeleop,
    ) -> None:
        from lerobot.utils.robot_utils import precise_sleep

        next_tick = time.perf_counter()
        dt = 1.0 / float(self.ctrl_freq)
        while self.ipol_path is not None and self.ipol_step < self.num_via_points:
            action, _ = self.get_next_action(robot)
            robot.send_action(action)
            next_tick += dt
            precise_sleep(next_tick - time.perf_counter())

        self.reset_ipol(left_teleop, right_teleop)

    def reset_ipol(
        self,
        left_teleop: XLerobotPincVRArmTeleop,
        right_teleop: XLerobotPincVRArmTeleop,
    ) -> None:
        if self.target_positions is not None:
            left_teleop.set_targets_from_full_positions(self.target_positions)
            right_teleop.set_targets_from_full_positions(self.target_positions)
        self.ipol_path = None
        self.ipol_step = 0
        self.num_via_points = 0
        self.target_positions = None
