"""DAgger-ready VR teleoperator facade for XLerobotPinc."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from .arm_controller import (
    ARM_ACTION_KEYS,
    BASE_ACTION_KEYS,
    DUAL_ARM_START_POS,
    FORBIDDEN_VR_ACTION_PREFIXES,
    LEFT_JOINT_MAP,
    LEFT_THUMBSTICK_GRIPPER_MODE,
    LEFT_THUMBSTICK_PLATFORM_MODE,
    RIGHT_JOINT_MAP,
    XLerobotPincVRArmTeleop,
)
from .base_controller import get_vr_base_action
from .config import LIVE_TUNABLE_FIELDS, XLerobotPincVRTeleopConfig
from .input_state import _button_pressed, _goal_buttons, _goal_with_thumbstick
from .ipol import JointIpol


class XLerobotPincVRTeleoperator:
    """DAgger-ready teleoperator facade over XLeVR controller input."""

    def __init__(
        self,
        robot=None,
        *,
        config: XLerobotPincVRTeleopConfig | None = None,
        vr_monitor=None,
        urdf_path: str | None = None,
    ):
        self.robot = robot
        self.config = config or XLerobotPincVRTeleopConfig.from_env()
        self.vr_monitor = vr_monitor
        self.urdf_path = urdf_path
        self.left_arm: XLerobotPincVRArmTeleop | None = None
        self.right_arm: XLerobotPincVRArmTeleop | None = None
        self.vr_thread: threading.Thread | None = None
        self.last_action: dict[str, float] = {}
        self.last_observation: dict[str, float] = {}
        self.had_new_goal = False
        self._last_feedback_publish_s = 0.0
        self.left_thumbstick_mode = LEFT_THUMBSTICK_GRIPPER_MODE
        self._left_trigger_down = False
        self._left_thumbstick_neutral_required = False

    def connect(self, robot=None, *, start_monitor: bool = True, wait_timeout_s: float = 10.0) -> None:
        if robot is not None:
            self.robot = robot
        if self.robot is None:
            raise ValueError("XLerobotPincVRTeleoperator.connect() requires a robot")
        self._ensure_arms()
        if start_monitor and self.vr_monitor is None:
            from XLeVR.vr_monitor import VRMonitor

            self.vr_monitor = VRMonitor()
            self.vr_thread = threading.Thread(
                target=lambda: asyncio.run(self.vr_monitor.start_monitoring()),
                daemon=True,
            )
            self.vr_thread.start()
            if hasattr(self.vr_monitor, "ready_event") and not self.vr_monitor.ready_event.wait(timeout=wait_timeout_s):
                raise RuntimeError(f"VR monitor did not become ready within {wait_timeout_s:.1f}s")

    def disconnect(self) -> None:
        if self.vr_monitor is not None:
            self.vr_monitor.is_running = False

    def _ensure_arms(self) -> None:
        if self.left_arm is not None and self.right_arm is not None:
            return
        obs = self.robot.get_observation()
        self.left_arm = XLerobotPincVRArmTeleop(
            LEFT_JOINT_MAP,
            obs,
            prefix="left",
            config=self.config,
            urdf_path=self.urdf_path,
        )
        self.right_arm = XLerobotPincVRArmTeleop(
            RIGHT_JOINT_MAP,
            obs,
            prefix="right",
            config=self.config,
            urdf_path=self.urdf_path,
        )

    @property
    def latest_buttons(self) -> dict[str, dict[str, Any]]:
        if self.vr_monitor is None or not hasattr(self.vr_monitor, "get_latest_buttons"):
            return {"left": {}, "right": {}}
        buttons = self.vr_monitor.get_latest_buttons()
        return {
            "left": dict(buttons.get("left", {})),
            "right": dict(buttons.get("right", {})),
        }

    def seed_from_observation(self, obs: dict[str, Any]) -> None:
        self._ensure_arms()
        self.left_arm.seed_from_observation(obs)
        self.right_arm.seed_from_observation(obs)

    def update_settings(self, **settings: Any) -> None:
        """Update live arm/base teleop tunables without restarting the VR monitor."""

        unknown = set(settings) - LIVE_TUNABLE_FIELDS
        if unknown:
            raise ValueError(f"Unknown VR teleop setting(s): {sorted(unknown)}")

        for field_name, value in settings.items():
            setattr(self.config, field_name, value)

        if self.left_arm is not None and hasattr(self.left_arm, "refresh_tunables"):
            self.left_arm.refresh_tunables()
        if self.right_arm is not None and hasattr(self.right_arm, "refresh_tunables"):
            self.right_arm.refresh_tunables()
        self.publish_state()

    def is_engaged(self) -> bool:
        buttons = self.latest_buttons
        clutch = self.config.button_map.arm_clutch
        return bool(
            _button_pressed(buttons.get("left", {}), clutch)
            or _button_pressed(buttons.get("right", {}), clutch)
            or (self.left_arm and self.left_arm.engaged)
            or (self.right_arm and self.right_arm.engaged)
        )

    def is_handoff_pressed(self) -> bool:
        buttons = self.latest_buttons
        handoff = self.config.button_map.handoff
        return bool(_button_pressed(buttons.get("left", {}), handoff) or _button_pressed(buttons.get("right", {}), handoff))

    def is_pause_pressed(self) -> bool:
        buttons = self.latest_buttons
        pause = self.config.button_map.pause
        return bool(_button_pressed(buttons.get("left", {}), pause) or _button_pressed(buttons.get("right", {}), pause))

    def right_button_pressed(self, button: str) -> bool:
        return _button_pressed(self.latest_buttons.get("right", {}), button)

    def left_button_pressed(self, button: str) -> bool:
        return _button_pressed(self.latest_buttons.get("left", {}), button)

    def _pop_arm_goals(self, arm: str):
        if self.vr_monitor is None:
            return None, None
        return self.vr_monitor.pop_ordered_goals_for_arm(arm)

    def _update_stale(self) -> None:
        now_s = time.time()
        self.left_arm.check_stale(now_s)
        self.right_arm.check_stale(now_s)

    def _left_platform_available(self) -> bool:
        return bool(self.config.enable_platform_teleop and getattr(self.robot, "has_mobile_platform", False))

    def _left_trigger_pressed(self, goal: Any) -> bool:
        if goal is None:
            return False

        button_name = self.config.button_map.left_thumbstick_mode_toggle
        buttons = _goal_buttons(goal)
        if button_name == "trigger":
            trigger = getattr(goal, "trigger", None)
            if trigger is not None:
                try:
                    return float(trigger) >= self.config.trigger_toggle_threshold
                except (TypeError, ValueError):
                    return False
        return _button_pressed(buttons, button_name)

    def _left_thumbstick_is_neutral(self, goal: Any) -> bool:
        if goal is None:
            return False
        thumb = getattr(goal, "thumbstick", None)
        if thumb is None:
            return True
        deadzone = max(self.config.gripper_thumbstick_deadzone, self.config.base_thumbstick_deadzone)
        return abs(float(thumb.get("x", 0.0))) <= deadzone and abs(float(thumb.get("y", 0.0))) <= deadzone

    def _update_left_thumbstick_mode(self, goal: Any) -> None:
        if not self._left_platform_available() and self.left_thumbstick_mode == LEFT_THUMBSTICK_PLATFORM_MODE:
            self.left_thumbstick_mode = LEFT_THUMBSTICK_GRIPPER_MODE
            self._left_thumbstick_neutral_required = False

        if goal is None:
            return

        trigger_pressed = self._left_trigger_pressed(goal)
        if trigger_pressed and not self._left_trigger_down:
            if self._left_platform_available():
                self.left_thumbstick_mode = (
                    LEFT_THUMBSTICK_GRIPPER_MODE
                    if self.left_thumbstick_mode == LEFT_THUMBSTICK_PLATFORM_MODE
                    else LEFT_THUMBSTICK_PLATFORM_MODE
                )
                self._left_thumbstick_neutral_required = True
            else:
                self.left_thumbstick_mode = LEFT_THUMBSTICK_GRIPPER_MODE
                self._left_thumbstick_neutral_required = False

        self._left_trigger_down = trigger_pressed

        if self._left_thumbstick_neutral_required and self._left_thumbstick_is_neutral(goal):
            self._left_thumbstick_neutral_required = False

    def _left_arm_goal_for_thumbstick_mode(self, goal: Any) -> Any:
        if (
            goal is None
            or (
                self.left_thumbstick_mode == LEFT_THUMBSTICK_GRIPPER_MODE
                and not self._left_thumbstick_neutral_required
            )
        ):
            return goal
        return _goal_with_thumbstick(goal, {"x": 0.0, "y": 0.0})

    def _base_goal_for_thumbstick_mode(self, goal: Any) -> Any:
        if self.config.button_map.base_source_arm != "left":
            return goal
        if (
            self.left_thumbstick_mode == LEFT_THUMBSTICK_PLATFORM_MODE
            and not self._left_thumbstick_neutral_required
            and self._left_platform_available()
        ):
            return goal
        return _goal_with_thumbstick(goal, {"x": 0.0, "y": 0.0}) if goal is not None else None

    def get_action(self) -> dict[str, float]:
        self._ensure_arms()
        left_reset, left_motion = self._pop_arm_goals("left")
        right_reset, right_motion = self._pop_arm_goals("right")
        self.had_new_goal = any(goal is not None for goal in (left_reset, left_motion, right_reset, right_motion))
        self._update_left_thumbstick_mode(left_motion or left_reset)

        for goal in (
            self._left_arm_goal_for_thumbstick_mode(left_reset),
            self._left_arm_goal_for_thumbstick_mode(left_motion),
        ):
            if goal is not None:
                self.left_arm.handle_vr_input(self.robot, goal)
        for goal in (right_reset, right_motion):
            if goal is not None:
                self.right_arm.handle_vr_input(self.robot, goal)

        self._update_stale()

        left_action, left_obs = self.left_arm.p_control_action(self.robot)
        right_action, right_obs = self.right_arm.p_control_action(self.robot)
        if self.config.button_map.base_source_arm == "left":
            base_source_goal = self._base_goal_for_thumbstick_mode(left_motion or left_reset or self._latest_goal("left"))
        else:
            base_source_goal = self._latest_goal(self.config.button_map.base_source_arm)
        base_action = get_vr_base_action(self.robot, base_source_goal, self.config)
        action = self.filter_action_schema({**left_action, **right_action, **base_action})
        self.last_action = action
        self.last_observation = {**left_obs, **right_obs}
        self.publish_state(throttle_s=0.1)
        return action

    def _latest_goal(self, arm: str):
        if self.vr_monitor is None or not hasattr(self.vr_monitor, "get_latest_goal"):
            return None
        return self.vr_monitor.get_latest_goal(arm)

    @staticmethod
    def filter_action_schema(action: dict[str, Any]) -> dict[str, float]:
        filtered = {}
        for key, value in action.items():
            if key.startswith(FORBIDDEN_VR_ACTION_PREFIXES):
                continue
            if key in ARM_ACTION_KEYS or key in BASE_ACTION_KEYS:
                filtered[key] = float(value)
        return filtered

    def publish_state(self, *, throttle_s: float = 0.0) -> None:
        if self.vr_monitor is None or not hasattr(self.vr_monitor, "publish_feedback"):
            return
        now = time.time()
        if throttle_s > 0.0 and now - self._last_feedback_publish_s < throttle_s:
            return
        self._last_feedback_publish_s = now
        connected = bool(getattr(getattr(self.vr_monitor, "ready_event", None), "is_set", lambda: False)())
        payload = {
            "connected": connected,
            "engaged": self.is_engaged(),
            "handoff": self.is_handoff_pressed(),
            "pause": self.is_pause_pressed(),
            "arms": {
                "left": self.left_arm.state_dict() if self.left_arm else {},
                "right": self.right_arm.state_dict() if self.right_arm else {},
            },
            "config": {
                "vr_pos_scale": self.config.vr_pos_scale,
                "vr_rot_scale": self.config.vr_rot_scale,
                "precision_scale": self.config.precision_scale,
                "stale_timeout_s": self.config.stale_timeout_s,
                "enable_platform_teleop": self.config.enable_platform_teleop,
                "left_thumbstick_mode": self.left_thumbstick_mode,
                "left_thumbstick_neutral_required": self._left_thumbstick_neutral_required,
            },
        }
        self.vr_monitor.publish_feedback(payload)

    def move_to_start(self, *, duration: float = 3.0, control_freq: int = 200) -> None:
        self._ensure_arms()
        ipol = JointIpol(fps=self.config.fps, kp=0.8, duration=duration)
        ipol.plan_to_target(
            self.robot,
            self.left_arm,
            self.right_arm,
            ctrl_freq=control_freq,
            target_positions=DUAL_ARM_START_POS,
        )
        ipol.execute_plan(self.robot, self.left_arm, self.right_arm)
        self.seed_from_observation(self.robot.get_observation())

    def move_home(self, *, duration: float = 3.0, control_freq: int = 200) -> None:
        self._ensure_arms()
        ipol = JointIpol(fps=self.config.fps, kp=0.8, duration=duration)
        ipol.plan_to_target(self.robot, self.left_arm, self.right_arm, ctrl_freq=control_freq)
        ipol.execute_plan(self.robot, self.left_arm, self.right_arm)
