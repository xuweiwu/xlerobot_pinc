"""Small state and input helpers for XLerobotPinc VR teleoperation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

class LowPassEMA:
    def __init__(self, dim: int, alpha: float):
        self.y = np.zeros(dim, dtype=float)
        self.initialized = False
        self.alpha = float(np.clip(alpha, 0.0, 1.0))

    def reset(self, value: np.ndarray | None = None):
        if value is None:
            self.y[:] = 0.0
            self.initialized = False
        else:
            self.y[:] = np.asarray(value, dtype=float)
            self.initialized = True

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))

    def step(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not self.initialized:
            self.y[:] = x
            self.initialized = True
            return self.y.copy()
        self.y += self.alpha * (x - self.y)
        return self.y.copy()


def alpha_from_fc(fc_hz: float, dt: float) -> float:
    return float(1.0 - np.exp(-2.0 * np.pi * float(fc_hz) * float(dt)))


def _mode_value(goal: Any) -> str | None:
    mode = getattr(goal, "mode", None)
    return getattr(mode, "value", mode)


def _button_pressed(buttons: dict[str, Any], name: str | None) -> bool:
    if not name:
        return False
    value = buttons.get(name)
    if isinstance(value, dict):
        return bool(value.get("pressed", False))
    return bool(value)


def _goal_buttons(goal: Any) -> dict[str, Any]:
    return dict(getattr(goal, "normalized_buttons", None) or getattr(goal, "buttons", None) or {})


def _goal_with_thumbstick(goal: Any, thumbstick: dict[str, float]) -> Any:
    if goal is None:
        return None
    try:
        return replace(goal, thumbstick=thumbstick)
    except TypeError:
        setattr(goal, "thumbstick", thumbstick)
        return goal
