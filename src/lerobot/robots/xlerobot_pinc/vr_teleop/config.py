"""Configuration and CLI helpers for XLerobotPinc VR teleoperation."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

LIVE_TUNABLE_FIELDS = {
    "fps",
    "vr_pos_scale",
    "vr_rot_scale",
    "precision_scale",
    "stale_timeout_s",
    "pos_filter_cutoff_hz",
    "rot_filter_cutoff_hz",
    "max_pos_vel_mps",
    "max_rot_vel_radps",
    "pos_deadzone_m",
    "rot_deadzone_rad",
    "stationary_pos_m",
    "stationary_rot_rad",
    "trigger_toggle_threshold",
    "gripper_speed_factor",
    "enable_platform_teleop",
    "base_thumbstick_deadzone",
}


@dataclass
class VRButtonMap:
    """Canonical VR controls shared by all XLerobotPinc VR entrypoints."""

    arm_clutch: str = "grip"
    precision: str = "thumbstick"
    quit: str = "B"
    move_to_start: str = "A"
    handoff: str = "grip"
    pause: str = "Y"
    dataset_stop: str = "X"
    dataset_rerecord: str = "A"
    left_thumbstick_mode_toggle: str = "trigger"
    base_source_arm: str = "left"
    base_rotate_left: str = "X"
    base_rotate_right: str = "Y"


@dataclass
class XLerobotPincVRTeleopConfig:
    """Runtime tunables for the shared XLerobotPinc VR teleop stack."""

    fps: int = 60  # Main teleop control loop rate in Hz.
    vr_pos_scale: float = 1.0  # Multiplier for VR translation deltas before robot-frame mapping.
    vr_rot_scale: float = 1.0  # Multiplier for VR rotation-vector deltas before EE-frame mapping.
    precision_scale: float = 0.50  # Extra arm-delta multiplier while precision mode is active.
    stale_timeout_s: float = 0.25  # Engaged-controller silence limit before holding targets and requiring re-anchor.
    pos_filter_cutoff_hz: float = 10.0  # First-order EMA cutoff for arm translation deltas.
    rot_filter_cutoff_hz: float = 15.0  # First-order EMA cutoff for arm rotation deltas.
    max_pos_vel_mps: float = 0.8  # Per-arm translation velocity cap in meters per second.
    max_rot_vel_radps: float = 120.0 * np.pi / 180.0  # Per-arm rotation velocity cap in radians per second.
    pos_deadzone_m: float = 1e-3 / 60.0  # Per-tick component deadzone for filtered translation deltas.
    rot_deadzone_rad: float = 5e-3 / 60.0  # Per-tick component deadzone for filtered rotation deltas.
    stationary_pos_m: float = 4e-3 / 60.0  # Per-tick norm threshold below which raw translation is zeroed.
    stationary_rot_rad: float = 2e-2 / 60.0  # Per-tick norm threshold below which raw rotation is zeroed.
    kp: float = 0.75  # Joint-space proportional gain for tracking generated arm targets.
    gripper_clip_min: float = 20.0  # Minimum normalized gripper target passed to the velocity processor.
    gripper_clip_max: float = 100.0  # Maximum normalized gripper target passed to the velocity processor.
    gripper_thumbstick_deadzone: float = 0.15  # Thumbstick Y deadzone for velocity gripper open/close.
    gripper_vel_step: float = 1.0  # Gripper velocity command magnitude when using thumbstick control.
    gripper_speed_factor: float = 75.0  # Processor scale from gripper velocity command to position delta.
    trigger_toggle_threshold: float = 0.5  # Analog trigger threshold for left thumbstick mode toggles.
    ik_position_weight: float = 1.0  # IK objective weight for end-effector position tracking.
    ik_orientation_weight: float = 0.3  # IK objective weight for end-effector orientation tracking.
    ee_bounds_min: tuple[float, float, float] = (-0.7, -0.7, -0.7)  # Minimum XYZ workspace bound for EE safety.
    ee_bounds_max: tuple[float, float, float] = (0.7, 0.7, 0.7)  # Maximum XYZ workspace bound for EE safety.
    max_ee_step_m: float = 0.05  # Maximum IK end-effector step accepted by the safety processor.
    enable_platform_teleop: bool = False  # Whether VR may emit base velocity commands when the robot has a base.
    base_thumbstick_deadzone: float = 0.5  # Thumbstick deadzone for optional base translation commands.
    button_map: VRButtonMap = field(default_factory=VRButtonMap)  # Shared VR button mapping for all entrypoints.

    @classmethod
    def from_env(cls) -> "XLerobotPincVRTeleopConfig":
        """Create config from defaults plus XLEROBOT_VR_* environment overrides."""

        config = cls()
        float_fields = {
            "vr_pos_scale": "XLEROBOT_VR_POS_SCALE",
            "vr_rot_scale": "XLEROBOT_VR_ROT_SCALE",
            "precision_scale": "XLEROBOT_VR_PRECISION_SCALE",
            "stale_timeout_s": "XLEROBOT_VR_STALE_TIMEOUT_S",
            "pos_filter_cutoff_hz": "XLEROBOT_VR_POS_FILTER_CUTOFF_HZ",
            "rot_filter_cutoff_hz": "XLEROBOT_VR_ROT_FILTER_CUTOFF_HZ",
            "max_pos_vel_mps": "XLEROBOT_VR_MAX_POS_VEL_MPS",
            "max_rot_vel_radps": "XLEROBOT_VR_MAX_ROT_VEL_RADPS",
            "trigger_toggle_threshold": "XLEROBOT_VR_TRIGGER_TOGGLE_THRESHOLD",
            "gripper_speed_factor": "XLEROBOT_VR_GRIPPER_SPEED_FACTOR",
        }
        for field_name, env_name in float_fields.items():
            value = os.getenv(env_name)
            if value is not None:
                setattr(config, field_name, float(value))

        fps = os.getenv("XLEROBOT_VR_FPS")
        if fps is not None:
            config.fps = int(fps)

        platform = os.getenv("XLEROBOT_VR_ENABLE_PLATFORM_TELEOP")
        if platform is not None:
            config.enable_platform_teleop = platform.strip().lower() in {"1", "true", "yes", "on"}

        precision_button = os.getenv("XLEROBOT_VR_PRECISION_BUTTON")
        if precision_button:
            config.button_map.precision = precision_button.strip()

        return config

    def with_cli_overrides(self, args: argparse.Namespace) -> "XLerobotPincVRTeleopConfig":
        """Apply common CLI overrides in place and return self."""

        for field_name in (
            "fps",
            "vr_pos_scale",
            "vr_rot_scale",
            "precision_scale",
            "stale_timeout_s",
            "pos_filter_cutoff_hz",
            "rot_filter_cutoff_hz",
            "max_pos_vel_mps",
            "max_rot_vel_radps",
            "trigger_toggle_threshold",
            "gripper_speed_factor",
        ):
            value = getattr(args, field_name, None)
            if value is not None:
                setattr(self, field_name, value)

        if getattr(args, "enable_platform_teleop", False):
            self.enable_platform_teleop = True
        if getattr(args, "disable_platform_teleop", False):
            self.enable_platform_teleop = False
        if getattr(args, "precision_button", None):
            self.button_map.precision = args.precision_button
        return self


def add_vr_teleop_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--robot-id", default="ambient_xlerobot_pinc")
    parser.add_argument("--fps", type=int)
    parser.add_argument("--vr-pos-scale", dest="vr_pos_scale", type=float)
    parser.add_argument("--vr-rot-scale", dest="vr_rot_scale", type=float)
    parser.add_argument("--precision-scale", type=float)
    parser.add_argument("--stale-timeout-s", type=float)
    parser.add_argument("--pos-filter-cutoff-hz", type=float)
    parser.add_argument("--rot-filter-cutoff-hz", type=float)
    parser.add_argument("--max-pos-vel-mps", type=float)
    parser.add_argument("--max-rot-vel-radps", type=float)
    parser.add_argument("--trigger-toggle-threshold", type=float)
    parser.add_argument("--gripper-speed-factor", type=float)
    parser.add_argument("--precision-button")
    parser.add_argument("--enable-platform-teleop", action="store_true")
    parser.add_argument("--disable-platform-teleop", action="store_true")
    parser.add_argument("--skip-start-pose", action="store_true")
    return parser


def config_as_dict(config: XLerobotPincVRTeleopConfig) -> dict[str, Any]:
    return asdict(config)
