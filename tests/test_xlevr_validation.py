import asyncio
import math
import unittest

from XLeVR.xlevr.inputs.base import ControlGoal, ControlMode
from XLeVR.xlevr.config import XLeVRConfig
from XLeVR.xlevr.inputs.vr_ws_server import (
    VRFrameValidationError,
    VRWebSocketServer,
    normalize_controller_payload,
)
from XLeVR.vr_monitor import VRMonitor


def valid_controller_payload(**overrides):
    payload = {
        "position": {"x": 0.1, "y": 1.2, "z": -0.3},
        "quaternion": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "gripActive": True,
        "trigger": 0.25,
        "thumbstick": {"x": 0.1, "y": -0.2},
        "buttons": {"X": False, "Y": True},
    }
    payload.update(overrides)
    return payload


class XLeVRValidationTest(unittest.TestCase):
    def test_valid_legacy_message_without_buttons(self):
        payload, _ = normalize_controller_payload(
            "right",
            valid_controller_payload(buttons=None, thumbstick=None),
            packet_timestamp=1_700_000_000_000,
            server_timestamp=1_700_000_001.0,
        )

        self.assertEqual(payload["position"].tolist(), [0.1, 1.2, -0.3])
        self.assertEqual(payload["thumbstick"], {"x": 0.0, "y": 0.0})
        self.assertTrue(payload["buttons"]["grip"])
        self.assertAlmostEqual(payload["latency_ms"], 1000.0)

    def test_valid_rotation_fallback(self):
        payload, _ = normalize_controller_payload(
            "left",
            {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
                "gripActive": False,
            },
        )
        self.assertEqual(payload["quaternion"].tolist(), [0.0, 0.0, 0.0, 1.0])

    def test_rejects_nan_and_inf_positions(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(VRFrameValidationError):
                    normalize_controller_payload("left", valid_controller_payload(position={"x": value, "y": 0, "z": 0}))

    def test_rejects_near_zero_quaternion(self):
        with self.assertRaises(VRFrameValidationError):
            normalize_controller_payload(
                "left",
                valid_controller_payload(quaternion={"x": 0.0, "y": 0.0, "z": 0.0, "w": 0.0}),
            )

    def test_rejects_unknown_arm(self):
        with self.assertRaises(VRFrameValidationError):
            normalize_controller_payload("headset", valid_controller_payload())

    def test_rejects_invalid_button_payload(self):
        with self.assertRaises(VRFrameValidationError):
            normalize_controller_payload("left", valid_controller_payload(buttons={"X": "pressed"}))

    def test_monitor_returns_reset_before_latest_motion(self):
        monitor = VRMonitor()
        monitor._goal_queues["left"].append(ControlGoal(arm="left", mode=ControlMode.POSITION_CONTROL, sequence=1))
        monitor._goal_queues["left"].append(ControlGoal(arm="left", mode=ControlMode.RESET, sequence=2))
        monitor._goal_queues["left"].append(ControlGoal(arm="left", mode=ControlMode.POSITION_CONTROL, sequence=3))

        reset_goal, motion_goal = monitor.pop_ordered_goals_for_arm("left")

        self.assertEqual(reset_goal.sequence, 2)
        self.assertEqual(motion_goal.sequence, 3)


class XLeVRIdleForwardingTest(unittest.IsolatedAsyncioTestCase):
    async def test_forwards_idle_thumbstick_and_neutral_return(self):
        queue = asyncio.Queue()
        server = VRWebSocketServer(queue, XLeVRConfig())

        await server.process_single_controller(
            "left",
            valid_controller_payload(
                gripActive=False,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": 0.8},
                buttons={},
            ),
        )
        active_goal = await asyncio.wait_for(queue.get(), timeout=0.1)
        self.assertEqual(active_goal.mode, ControlMode.IDLE)
        self.assertEqual(active_goal.thumbstick, {"x": 0.0, "y": 0.8})

        await server.process_single_controller(
            "left",
            valid_controller_payload(
                gripActive=False,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": 0.0},
                buttons={},
            ),
        )
        neutral_goal = await asyncio.wait_for(queue.get(), timeout=0.1)
        self.assertEqual(neutral_goal.mode, ControlMode.IDLE)
        self.assertEqual(neutral_goal.thumbstick, {"x": 0.0, "y": 0.0})

    async def test_forwards_idle_trigger_press_and_release(self):
        queue = asyncio.Queue()
        server = VRWebSocketServer(queue, XLeVRConfig())

        await server.process_single_controller(
            "left",
            valid_controller_payload(
                gripActive=False,
                trigger=1.0,
                thumbstick={"x": 0.0, "y": 0.0},
                buttons={},
            ),
        )
        pressed_goal = await asyncio.wait_for(queue.get(), timeout=0.1)
        self.assertTrue(pressed_goal.buttons["trigger"])

        await server.process_single_controller(
            "left",
            valid_controller_payload(
                gripActive=False,
                trigger=0.0,
                thumbstick={"x": 0.0, "y": 0.0},
                buttons={},
            ),
        )
        released_goal = await asyncio.wait_for(queue.get(), timeout=0.1)
        self.assertFalse(released_goal.buttons["trigger"])


if __name__ == "__main__":
    unittest.main()
