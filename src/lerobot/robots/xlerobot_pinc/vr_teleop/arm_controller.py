"""Per-arm VR IK state machine for XLerobotPinc."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .config import XLerobotPincVRTeleopConfig
from .input_state import LowPassEMA, _button_pressed, _goal_buttons, _mode_value, alpha_from_fc

logger = logging.getLogger(__name__)


LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "elbow_roll": "left_arm_elbow_roll",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}

RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "elbow_roll": "right_arm_elbow_roll",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

DUAL_ARM_START_POS = {
    "left_arm_shoulder_pan": 0.0,
    "left_arm_shoulder_lift": -90.0,
    "left_arm_elbow_flex": 45.0,
    "left_arm_elbow_roll": 0.0,
    "left_arm_wrist_flex": 75.0,
    "left_arm_wrist_roll": 0.0,
    "left_arm_gripper": 20.0,
    "right_arm_shoulder_pan": 0.0,
    "right_arm_shoulder_lift": -90.0,
    "right_arm_elbow_flex": 45.0,
    "right_arm_elbow_roll": 0.0,
    "right_arm_wrist_flex": 75.0,
    "right_arm_wrist_roll": 0.0,
    "right_arm_gripper": 20.0,
}

ARM_ACTION_KEYS = tuple(f"{name}.pos" for name in DUAL_ARM_START_POS)
BASE_ACTION_KEYS = ("x.vel", "y.vel", "theta.vel")
FORBIDDEN_VR_ACTION_PREFIXES = ("head_",)
LEFT_THUMBSTICK_GRIPPER_MODE = "gripper"
LEFT_THUMBSTICK_PLATFORM_MODE = "platform"


class XLerobotPincVRArmTeleop:
    """Per-arm VR state machine and action generator."""

    def __init__(
        self,
        joint_map: dict[str, str],
        initial_obs: dict[str, Any],
        *,
        prefix: str,
        config: XLerobotPincVRTeleopConfig,
        urdf_path: str | None = None,
    ):
        self.joint_map = joint_map
        self.prefix = prefix
        self.config = config
        self.dt = 1.0 / float(config.fps)
        self.start_pos = {short: DUAL_ARM_START_POS[full] for short, full in self.joint_map.items()}
        self.home_pos = {
            short: float(initial_obs.get(f"{full}.pos", self.start_pos[short]))
            for short, full in self.joint_map.items()
        }
        self.target_positions = self.start_pos.copy()

        self.vr_calibrated = False
        self.reanchor_required = False
        self.stale = False
        self.connected = False
        self.engaged = False
        self.fault: str | None = None
        self.precision_enabled = False
        self.last_goal_time: float | None = None
        self.last_latency_ms: float | None = None

        self.vr_headset_to_base = Rotation.from_matrix(
            np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)
        )
        self.vr_ctrl_to_ee: Rotation | None = None

        alpha_pos = alpha_from_fc(config.pos_filter_cutoff_hz, self.dt)
        alpha_rot = alpha_from_fc(config.rot_filter_cutoff_hz, self.dt)
        self.vr_pos_lpf = LowPassEMA(dim=3, alpha=alpha_pos)
        self.vr_rot_lpf = LowPassEMA(dim=3, alpha=alpha_rot)

        urdf_path = urdf_path or os.environ.get("XLEROBOT_URDF_PATH")
        if not urdf_path:
            raise ValueError("Missing XLEROBOT_URDF_PATH. Load load_xlerobot_env.sh before VR teleop.")

        from lerobot.model.kinematics import RobotKinematics
        from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline
        from lerobot.processor.converters import (
            robot_action_observation_to_transition,
            transition_to_robot_action,
        )
        from lerobot.robots.so107_follower.robot_kinematic_processor import (
            EEBoundsAndSafety,
            EEReferenceAndDelta,
            GripperVelocityToJoint,
            InverseKinematicsEEToJoints,
        )

        joint_names_wo_gripper = [name for name in self.target_positions if name != "gripper"]
        self.kinematics = RobotKinematics(
            urdf_path=urdf_path,
            target_frame_name="gripper_frame_link",
            joint_names=joint_names_wo_gripper,
        )
        self.kinematics.solver.dt = self.dt

        self.gripper_velocity_processor = GripperVelocityToJoint(
            speed_factor=config.gripper_speed_factor,
            clip_min=config.gripper_clip_min,
            clip_max=config.gripper_clip_max,
        )

        self.ee_relative_to_robot_joints_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            [
                EEReferenceAndDelta(
                    kinematics=self.kinematics,
                    end_effector_step_sizes={"x": 1.0, "y": 1.0, "z": 1.0},
                    motor_names=list(self.target_positions.keys()),
                    use_latched_reference=False,
                ),
                EEBoundsAndSafety(
                    end_effector_bounds={
                        "min": list(config.ee_bounds_min),
                        "max": list(config.ee_bounds_max),
                    },
                    max_ee_step_m=config.max_ee_step_m,
                ),
                self.gripper_velocity_processor,
                InverseKinematicsEEToJoints(
                    kinematics=self.kinematics,
                    motor_names=list(self.target_positions.keys()),
                    weights={
                        "position": config.ik_position_weight,
                        "orientation": config.ik_orientation_weight,
                    },
                    initial_guess_current_joints=False,
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

        self.ref_action_when_disabled = None
        self.last_obs: dict[str, float] | None = None

    def read_arm_observation(self, robot) -> tuple[dict[str, float], dict[str, float]]:
        if self.prefix == "left":
            obs_raw = robot.bus_left_base.sync_read("Present_Position", robot.left_arm_motors)
        else:
            obs_raw = robot.bus_right_head.sync_read("Present_Position", robot.right_arm_motors)

        obs_short = {}
        obs_full = {}
        for short_name, bus_name in self.joint_map.items():
            raw_value = float(obs_raw[bus_name])
            obs_short[f"{short_name}.pos"] = raw_value
            obs_full[f"{bus_name}.pos"] = raw_value
        return obs_short, obs_full

    def seed_from_observation(self, obs: dict[str, Any]) -> None:
        for short_name, bus_name in self.joint_map.items():
            value = obs.get(f"{bus_name}.pos", obs.get(f"{short_name}.pos", self.target_positions[short_name]))
            value = float(value)
            self.home_pos[short_name] = value
            self.target_positions[short_name] = value
        self.vr_calibrated = False
        self.reanchor_required = False
        self.stale = False
        self.fault = None
        self.vr_ctrl_to_ee = None
        self.vr_pos_lpf.reset()
        self.vr_rot_lpf.reset()
        self.ee_relative_to_robot_joints_processor.reset()
        self.ref_action_when_disabled = None
        self.last_obs = None

    def refresh_tunables(self) -> None:
        self.dt = 1.0 / float(self.config.fps)
        self.vr_pos_lpf.set_alpha(alpha_from_fc(self.config.pos_filter_cutoff_hz, self.dt))
        self.vr_rot_lpf.set_alpha(alpha_from_fc(self.config.rot_filter_cutoff_hz, self.dt))
        self.kinematics.solver.dt = self.dt
        self.gripper_velocity_processor.speed_factor = self.config.gripper_speed_factor

    def set_targets_from_full_positions(self, target_positions: dict[str, float]) -> None:
        for short_name, bus_name in self.joint_map.items():
            if bus_name in target_positions:
                self.target_positions[short_name] = float(target_positions[bus_name])
        self.ee_relative_to_robot_joints_processor.reset()
        self.ref_action_when_disabled = None

    def mark_stale(self) -> None:
        if not self.stale:
            logger.warning("[%s VR] stale controller stream; holding last safe target", self.prefix)
        self.stale = True
        self.reanchor_required = True
        self.vr_calibrated = False
        self.vr_ctrl_to_ee = None
        self.vr_pos_lpf.reset()
        self.vr_rot_lpf.reset()

    def check_stale(self, now_s: float | None = None) -> None:
        if not self.engaged or self.last_goal_time is None:
            return
        now_s = time.time() if now_s is None else now_s
        if now_s - self.last_goal_time > self.config.stale_timeout_s:
            self.mark_stale()

    def _calibrate_from_goal(self, robot, goal: Any, obs: dict[str, float] | None = None) -> bool:
        if getattr(goal, "vr_ctrl_rotation", None) is None:
            self.reanchor_required = True
            self.vr_calibrated = False
            return False

        if obs is None:
            obs, _ = self.read_arm_observation(robot)

        q_now = np.array(
            [float(obs[f"{joint}.pos"]) for joint in self.target_positions if joint != "gripper"],
            dtype=float,
        )
        ee_frame = self.kinematics.forward_kinematics(q_now)
        ee_rotation = Rotation.from_matrix(ee_frame[:3, :3])
        vr_rotation = getattr(goal, "vr_ctrl_rotation")
        vr_to_base_rotation = self.vr_headset_to_base * vr_rotation
        self.vr_ctrl_to_ee = ee_rotation.inv() * vr_to_base_rotation
        self.vr_calibrated = True
        self.reanchor_required = False
        self.stale = False
        self.fault = None
        self.vr_pos_lpf.reset()
        self.vr_rot_lpf.reset()
        return True

    def _thumbstick_gripper_velocity(self, goal: Any) -> tuple[float, bool]:
        thumb = getattr(goal, "thumbstick", None)
        if thumb is None:
            return 0.0, False

        thumb_y = float(thumb.get("y", 0.0))
        if abs(thumb_y) <= self.config.gripper_thumbstick_deadzone:
            return 0.0, False
        return (-self.config.gripper_vel_step if thumb_y > 0 else self.config.gripper_vel_step), True

    def _empty_target_action(self, *, enabled: bool) -> dict[str, float | bool]:
        return {
            "enabled": enabled,
            "target_x": 0.0,
            "target_y": 0.0,
            "target_z": 0.0,
            "target_wx": 0.0,
            "target_wy": 0.0,
            "target_wz": 0.0,
            "gripper_vel": 0.0,
        }

    def _apply_gripper_only(self, goal: Any, obs: dict[str, float]) -> bool:
        gripper_vel, gripper_changed = self._thumbstick_gripper_velocity(goal)
        if not gripper_changed:
            return False

        target_action = self._empty_target_action(enabled=False)
        target_action["gripper_vel"] = gripper_vel
        desired_action = self.ee_relative_to_robot_joints_processor((target_action, obs))
        ref_action = self.ref_action_when_disabled.copy() if self.ref_action_when_disabled is not None else obs.copy()
        ref_action["gripper.pos"] = desired_action["gripper.pos"]
        self.ref_action_when_disabled = ref_action.copy()
        self.target_positions["gripper"] = float(ref_action["gripper.pos"])
        self.last_obs = obs.copy()
        return True

    def handle_vr_input(self, robot, goal: Any) -> None:
        if goal is None:
            return

        mode_val = _mode_value(goal)
        self.connected = True
        self.last_goal_time = float(getattr(goal, "server_timestamp", None) or time.time())
        self.last_latency_ms = getattr(goal, "latency_ms", None)
        buttons = _goal_buttons(goal)
        self.engaged = bool(buttons.get(self.config.button_map.arm_clutch, mode_val != "idle"))

        obs, _ = self.read_arm_observation(robot)

        requested_precision = bool(getattr(goal, "precision", False)) or _button_pressed(
            buttons, self.config.button_map.precision
        )
        if requested_precision != self.precision_enabled:
            self.precision_enabled = requested_precision
            self._calibrate_from_goal(robot, goal, obs)
            return

        if mode_val == "reset":
            self.precision_enabled = requested_precision
            self._calibrate_from_goal(robot, goal, obs)
            return

        if mode_val == "idle":
            self._apply_gripper_only(goal, obs)
            self.engaged = False
            self.vr_calibrated = False
            self.reanchor_required = False
            self.vr_ctrl_to_ee = None
            self.vr_pos_lpf.reset()
            self.vr_rot_lpf.reset()
            return

        if self.reanchor_required or not self.vr_calibrated:
            self._apply_gripper_only(goal, obs)
            return

        if self.vr_ctrl_to_ee is None:
            self.fault = "missing_vr_ctrl_to_ee"
            return

        try:
            vr_relative_position = np.asarray(getattr(goal, "relative_position", np.zeros(3)), dtype=float)
            vr_relative_rotvec = np.asarray(getattr(goal, "relative_rotvec", np.zeros(3)), dtype=float)
            if vr_relative_position.shape != (3,) or vr_relative_rotvec.shape != (3,):
                raise ValueError("relative position/rotation must be 3D")
            if not np.all(np.isfinite(vr_relative_position)) or not np.all(np.isfinite(vr_relative_rotvec)):
                raise ValueError("relative position/rotation must be finite")
        except ValueError as exc:
            self.fault = str(exc)
            self.mark_stale()
            return

        pos_scale = self.config.vr_pos_scale
        rot_scale = self.config.vr_rot_scale
        if self.precision_enabled:
            pos_scale *= self.config.precision_scale
            rot_scale *= self.config.precision_scale

        is_stationary_vr_pos = np.linalg.norm(vr_relative_position) < self.config.stationary_pos_m
        is_stationary_vr_rot = np.linalg.norm(vr_relative_rotvec) < self.config.stationary_rot_rad
        if is_stationary_vr_pos:
            vr_relative_position = np.zeros(3, dtype=float)
        if is_stationary_vr_rot:
            vr_relative_rotvec = np.zeros(3, dtype=float)

        vr_relative_position = vr_relative_position * pos_scale
        delta_pos = np.array(
            [
                -vr_relative_position[2],
                -vr_relative_position[0],
                vr_relative_position[1],
            ],
            dtype=float,
        )

        vr_relative_rotvec = vr_relative_rotvec * rot_scale
        delta_rot = self.vr_ctrl_to_ee.apply(vr_relative_rotvec)

        delta_pos_limit = self.config.max_pos_vel_mps / self.config.fps
        delta_rot_limit = self.config.max_rot_vel_radps / self.config.fps
        delta_pos = np.clip(delta_pos, -delta_pos_limit, delta_pos_limit)
        delta_rot = np.clip(delta_rot, -delta_rot_limit, delta_rot_limit)

        if is_stationary_vr_pos:
            self.vr_pos_lpf.reset(np.zeros(3))
            delta_pos = np.zeros(3)
        else:
            delta_pos = self.vr_pos_lpf.step(delta_pos)

        if is_stationary_vr_rot:
            self.vr_rot_lpf.reset(np.zeros(3))
            delta_rot = np.zeros(3)
        else:
            delta_rot = self.vr_rot_lpf.step(delta_rot)

        delta_pos[np.abs(delta_pos) < self.config.pos_deadzone_m] = 0.0
        delta_rot[np.abs(delta_rot) < self.config.rot_deadzone_rad] = 0.0

        target_action = self._empty_target_action(enabled=True)

        ee_pose_changed = bool(np.any(delta_pos != 0.0) or np.any(delta_rot != 0.0))
        target_action["target_x"], target_action["target_y"], target_action["target_z"] = delta_pos.tolist()
        target_action["target_wx"], target_action["target_wy"], target_action["target_wz"] = delta_rot.tolist()

        gripper_vel, gripper_changed = self._thumbstick_gripper_velocity(goal)
        target_action["gripper_vel"] = gripper_vel

        desired_action = self.ee_relative_to_robot_joints_processor((target_action, obs))
        if not ee_pose_changed:
            if self.ref_action_when_disabled is None:
                self.ref_action_when_disabled = obs.copy()
            ref_action = self.ref_action_when_disabled.copy()
            if gripper_changed:
                ref_action["gripper.pos"] = desired_action["gripper.pos"]
        else:
            ref_action = desired_action.copy()

        self.ref_action_when_disabled = ref_action.copy()
        for key, ref_pos in ref_action.items():
            self.target_positions[key.removesuffix(".pos")] = float(ref_pos)
        self.last_obs = obs.copy()

    def p_control_action(self, robot) -> tuple[dict[str, float], dict[str, float]]:
        if self.last_obs is None:
            obs_short, obs_full = self.read_arm_observation(robot)
        else:
            obs_short = self.last_obs
            obs_full = {
                f"{self.joint_map[short]}.pos": value
                for short, value in ((key.removesuffix(".pos"), val) for key, val in self.last_obs.items())
            }
            self.last_obs = None

        tick_deg = 360.0 / 4096.0
        deadband_deg = tick_deg

        action = {}
        for joint, q_des in self.target_positions.items():
            q = float(obs_short[f"{joint}.pos"])
            error = float(q_des) - q
            if joint != "gripper" and abs(error) <= deadband_deg:
                cmd = q
            else:
                cmd = q + self.config.kp * error
            action[f"{self.joint_map[joint]}.pos"] = float(cmd)

        return action, obs_full

    def state_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "engaged": self.engaged,
            "stale": self.stale,
            "reanchor_required": self.reanchor_required,
            "fault": self.fault,
            "precision": self.precision_enabled,
            "latency_ms": self.last_latency_ms,
        }
