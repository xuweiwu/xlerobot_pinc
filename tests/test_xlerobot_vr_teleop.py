import importlib.util
import sys
import unittest
from pathlib import Path

from XLeVR.xlevr.inputs.base import ControlGoal, ControlMode
from XLeVR.vr_monitor import VRMonitor


def load_vr_teleop_module():
    package_path = Path(__file__).resolve().parents[1] / "src/lerobot/robots/xlerobot_pinc/vr_teleop"
    spec = importlib.util.spec_from_file_location(
        "xlerobot_vr_teleop_light",
        package_path / "__init__.py",
        submodule_search_locations=[str(package_path)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeRobot:
    def __init__(self, has_mobile_platform=False):
        self.has_mobile_platform = has_mobile_platform

    def _from_keyboard_to_base_action(self, pressed_keys):
        return {
            "x.vel": 0.1 if "8" in pressed_keys else 0.0,
            "y.vel": 0.1 if "4" in pressed_keys else 0.0,
            "theta.vel": 15.0 if "7" in pressed_keys else 0.0,
        }


class FakeArm:
    def __init__(self, prefix, action):
        self.prefix = prefix
        self.action = action
        self.modes = []
        self.seeded = None
        self.engaged = False
        self.stale = False
        self.reanchor_required = False

    def handle_vr_input(self, robot, goal):
        self.modes.append(getattr(goal.mode, "value", goal.mode))
        self.engaged = getattr(goal.mode, "value", goal.mode) != "idle"

    def check_stale(self, now_s=None):
        return None

    def p_control_action(self, robot):
        obs = {key: 0.0 for key in self.action}
        return self.action.copy(), obs

    def seed_from_observation(self, obs):
        self.seeded = obs.copy()

    def state_dict(self):
        return {
            "connected": True,
            "engaged": self.engaged,
            "stale": self.stale,
            "reanchor_required": self.reanchor_required,
            "fault": None,
            "precision": False,
            "latency_ms": None,
        }


class XLerobotVRTeleopFacadeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vr = load_vr_teleop_module()

    def make_teleop(self, *, has_mobile_platform=False, enable_platform=False):
        config = self.vr.XLerobotPincVRTeleopConfig()
        config.enable_platform_teleop = enable_platform
        monitor = VRMonitor()
        teleop = self.vr.XLerobotPincVRTeleoperator(
            FakeRobot(has_mobile_platform),
            config=config,
            vr_monitor=monitor,
        )
        teleop.left_arm = FakeArm("left", {"left_arm_shoulder_pan.pos": 1.0, "head_pan.pos": 9.0})
        teleop.right_arm = FakeArm("right", {"right_arm_shoulder_pan.pos": 2.0})
        return teleop, monitor

    def test_fake_vr_smoke_engagement_handoff_seed_and_no_head(self):
        teleop, monitor = self.make_teleop()
        monitor._goal_queues["left"].append(ControlGoal(arm="left", mode=ControlMode.RESET, sequence=1))
        monitor._goal_queues["left"].append(ControlGoal(arm="left", mode=ControlMode.POSITION_CONTROL, sequence=2))
        monitor._latest_buttons["left"] = {"grip": True}
        monitor._latest_buttons["right"] = {"Y": True}

        teleop.seed_from_observation({"left_arm_shoulder_pan.pos": 12.0})
        action = teleop.get_action()

        self.assertEqual(teleop.left_arm.seeded["left_arm_shoulder_pan.pos"], 12.0)
        self.assertEqual(teleop.left_arm.modes, ["reset", "position"])
        self.assertTrue(teleop.is_engaged())
        self.assertTrue(teleop.is_handoff_pressed())
        self.assertTrue(teleop.is_pause_pressed())
        self.assertIn("left_arm_shoulder_pan.pos", action)
        self.assertIn("right_arm_shoulder_pan.pos", action)
        self.assertNotIn("head_pan.pos", action)

    def test_base_action_only_when_enabled_and_robot_has_platform(self):
        goal = ControlGoal(
            arm="left",
            mode=ControlMode.IDLE,
            thumbstick={"x": 0.0, "y": -1.0},
            buttons={},
        )

        config = self.vr.XLerobotPincVRTeleopConfig(enable_platform_teleop=True)
        self.assertEqual(self.vr.get_vr_base_action(FakeRobot(False), goal, config), {})
        self.assertEqual(self.vr.get_vr_base_action(FakeRobot(True), None, config), {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        self.assertEqual(self.vr.get_vr_base_action(FakeRobot(True), goal, config)["x.vel"], 0.1)

    def test_left_thumbstick_defaults_to_gripper_mode_and_blocks_platform(self):
        teleop, monitor = self.make_teleop(has_mobile_platform=True, enable_platform=True)
        monitor._goal_queues["left"].append(
            ControlGoal(
                arm="left",
                mode=ControlMode.IDLE,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": -1.0},
                buttons={"trigger": False},
            )
        )

        action = teleop.get_action()

        self.assertEqual(teleop.left_thumbstick_mode, self.vr.LEFT_THUMBSTICK_GRIPPER_MODE)
        self.assertEqual({key: action[key] for key in self.vr.BASE_ACTION_KEYS}, {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})

    def test_left_trigger_toggles_platform_mode_with_neutral_gate(self):
        teleop, monitor = self.make_teleop(has_mobile_platform=True, enable_platform=True)
        monitor._goal_queues["left"].append(
            ControlGoal(
                arm="left",
                mode=ControlMode.IDLE,
                trigger=1.0,
                thumbstick={"x": 0.0, "y": -1.0},
                buttons={"trigger": True},
            )
        )

        action = teleop.get_action()

        self.assertEqual(teleop.left_thumbstick_mode, self.vr.LEFT_THUMBSTICK_PLATFORM_MODE)
        self.assertTrue(teleop._left_thumbstick_neutral_required)
        self.assertEqual({key: action[key] for key in self.vr.BASE_ACTION_KEYS}, {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})

        monitor._goal_queues["left"].append(
            ControlGoal(
                arm="left",
                mode=ControlMode.IDLE,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": 0.0},
                buttons={"trigger": False},
            )
        )
        action = teleop.get_action()

        self.assertFalse(teleop._left_thumbstick_neutral_required)
        self.assertEqual({key: action[key] for key in self.vr.BASE_ACTION_KEYS}, {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})

        monitor._goal_queues["left"].append(
            ControlGoal(
                arm="left",
                mode=ControlMode.IDLE,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": -1.0},
                buttons={"trigger": False},
            )
        )
        action = teleop.get_action()

        self.assertEqual(action["x.vel"], 0.1)

    def test_filter_action_schema_removes_head_and_unknown_keys(self):
        filtered = self.vr.XLerobotPincVRTeleoperator.filter_action_schema(
            {
                "left_arm_shoulder_pan.pos": 1.0,
                "head_tilt.pos": 2.0,
                "x.vel": 0.1,
                "unknown.pos": 3.0,
            }
        )

        self.assertEqual(filtered, {"left_arm_shoulder_pan.pos": 1.0, "x.vel": 0.1})

    def test_update_settings_mutates_live_config(self):
        teleop, _ = self.make_teleop()
        teleop.update_settings(vr_pos_scale=0.5, stale_timeout_s=0.1)

        self.assertEqual(teleop.config.vr_pos_scale, 0.5)
        self.assertEqual(teleop.config.stale_timeout_s, 0.1)
        with self.assertRaises(ValueError):
            teleop.update_settings(head_pan=True)

    def test_public_imports_exclude_dataset_helpers(self):
        self.assertTrue(hasattr(self.vr, "XLerobotPincVRTeleoperator"))
        self.assertTrue(hasattr(self.vr, "run_dual_arm_vr_teleop"))
        self.assertFalse(hasattr(self.vr, "create_vr_dataset"))
        self.assertFalse(hasattr(self.vr, "run_dual_arm_vr_dataset"))


if __name__ == "__main__":
    unittest.main()
