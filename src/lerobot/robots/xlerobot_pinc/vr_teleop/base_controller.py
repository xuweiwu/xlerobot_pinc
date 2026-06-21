"""Optional mobile-base mapping for XLerobotPinc VR teleop."""

from __future__ import annotations

from typing import Any

import numpy as np

from .arm_controller import BASE_ACTION_KEYS
from .config import XLerobotPincVRTeleopConfig
from .input_state import _button_pressed, _goal_buttons


def get_vr_base_action(robot, vr_goal: Any, config: XLerobotPincVRTeleopConfig) -> dict[str, float]:
    """Map VR controls to optional mobile-base .vel action keys."""

    if not config.enable_platform_teleop or not getattr(robot, "has_mobile_platform", False):
        return {}

    pressed_keys: set[str] = set()
    thumb = getattr(vr_goal, "thumbstick", None) if vr_goal is not None else None
    buttons = _goal_buttons(vr_goal) if vr_goal is not None else {}
    if thumb is not None:
        thumb_x = float(thumb.get("x", 0.0))
        thumb_y = float(thumb.get("y", 0.0))
        if abs(thumb_x) > config.base_thumbstick_deadzone:
            pressed_keys.add("6" if thumb_x > 0 else "4")
        if abs(thumb_y) > config.base_thumbstick_deadzone:
            pressed_keys.add("2" if thumb_y > 0 else "8")

    if _button_pressed(buttons, config.button_map.base_rotate_left):
        pressed_keys.add("7")
    if _button_pressed(buttons, config.button_map.base_rotate_right):
        pressed_keys.add("9")

    if not pressed_keys:
        return {key: 0.0 for key in BASE_ACTION_KEYS}
    return robot._from_keyboard_to_base_action(np.array(list(pressed_keys))) or {key: 0.0 for key in BASE_ACTION_KEYS}
