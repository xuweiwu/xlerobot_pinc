"""XLerobotPinc VR teleoperation package.

This package contains the reusable live-control and DAgger intervention stack.
Dataset recording orchestration intentionally lives under examples/xlerobot_pinc.
"""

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
from .config import (
    LIVE_TUNABLE_FIELDS,
    VRButtonMap,
    XLerobotPincVRTeleopConfig,
    add_vr_teleop_args,
    config_as_dict,
)
from .ipol import JointIpol
from .runners import connect_xlerobot, run_dual_arm_vr_teleop, run_vr_teleop_entrypoint
from .teleoperator import XLerobotPincVRTeleoperator

__all__ = [
    "ARM_ACTION_KEYS",
    "BASE_ACTION_KEYS",
    "DUAL_ARM_START_POS",
    "FORBIDDEN_VR_ACTION_PREFIXES",
    "LEFT_JOINT_MAP",
    "LEFT_THUMBSTICK_GRIPPER_MODE",
    "LEFT_THUMBSTICK_PLATFORM_MODE",
    "LIVE_TUNABLE_FIELDS",
    "RIGHT_JOINT_MAP",
    "JointIpol",
    "VRButtonMap",
    "XLerobotPincVRArmTeleop",
    "XLerobotPincVRTeleopConfig",
    "XLerobotPincVRTeleoperator",
    "add_vr_teleop_args",
    "config_as_dict",
    "connect_xlerobot",
    "get_vr_base_action",
    "run_dual_arm_vr_teleop",
    "run_vr_teleop_entrypoint",
]
