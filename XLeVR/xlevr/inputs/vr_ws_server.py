"""
VR WebSocket server for receiving controller data from web browsers.
Adapted from the original vr_robot_teleop.py script.
"""

import asyncio
import json
import logging
import math
import ssl
import time
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import websockets
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal dev envs
    websockets = None

from .base import BaseInputProvider, ControlGoal, ControlMode
from ..config import XLeVRConfig

logger = logging.getLogger(__name__)

VALID_CONTROLLER_ARMS = {"left", "right"}
IDLE_THUMBSTICK_FORWARD_EPS = 1e-4
BUTTON_INDEX_ALIASES = {
    "left": {
        0: "trigger",
        1: "grip",
        2: "menu",
        3: "thumbstick",
        4: "X",
        5: "Y",
    },
    "right": {
        0: "trigger",
        1: "grip",
        2: "menu",
        3: "thumbstick",
        4: "A",
        5: "B",
    },
}


class VRFrameValidationError(ValueError):
    """Raised when a browser VR frame is malformed or unsafe to consume."""


def _finite_float(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise VRFrameValidationError(f"{field_name} is not numeric") from exc
    if not math.isfinite(parsed):
        raise VRFrameValidationError(f"{field_name} is not finite")
    return parsed


def _finite_vector(values: Any, field_name: str, length: int | None = None) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise VRFrameValidationError(f"{field_name} must be a list")
    if length is not None and len(values) != length:
        raise VRFrameValidationError(f"{field_name} must have length {length}")
    return [_finite_float(v, f"{field_name}[{i}]") for i, v in enumerate(values)]


def _xyz_dict_to_array(data: Any, field_name: str) -> np.ndarray:
    if not isinstance(data, dict):
        raise VRFrameValidationError(f"{field_name} must be an object")
    return np.array(
        [
            _finite_float(data.get("x"), f"{field_name}.x"),
            _finite_float(data.get("y"), f"{field_name}.y"),
            _finite_float(data.get("z"), f"{field_name}.z"),
        ],
        dtype=float,
    )


def _normalize_quaternion(data: Any, field_name: str) -> np.ndarray:
    if not isinstance(data, dict):
        raise VRFrameValidationError(f"{field_name} must be an object")
    quat = np.array(
        [
            _finite_float(data.get("x"), f"{field_name}.x"),
            _finite_float(data.get("y"), f"{field_name}.y"),
            _finite_float(data.get("z"), f"{field_name}.z"),
            _finite_float(data.get("w"), f"{field_name}.w"),
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(quat))
    if norm < 1e-6:
        raise VRFrameValidationError(f"{field_name} has near-zero norm")
    if norm < 0.5 or norm > 1.5:
        raise VRFrameValidationError(f"{field_name} is not close to normalized")
    return quat / norm


def _euler_to_quaternion(euler_deg: Dict[str, Any]) -> np.ndarray:
    euler_rad = [
        math.radians(_finite_float(euler_deg.get("x"), "rotation.x")),
        math.radians(_finite_float(euler_deg.get("y"), "rotation.y")),
        math.radians(_finite_float(euler_deg.get("z"), "rotation.z")),
    ]
    return Rotation.from_euler("xyz", euler_rad).as_quat()


def _coerce_timestamp_seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    timestamp = _finite_float(value, "timestamp")
    # Browser Date.now() is milliseconds since epoch. Treat smaller values as
    # seconds, so old clients that already send seconds remain valid.
    if timestamp > 1_000_000_000_000:
        timestamp /= 1000.0
    return timestamp


def _normalize_trigger(value: Any) -> float:
    if value is None:
        return 0.0
    trigger = _finite_float(value, "trigger")
    if trigger < -0.05 or trigger > 1.05:
        raise VRFrameValidationError("trigger must be in [0, 1]")
    return float(np.clip(trigger, 0.0, 1.0))


def _normalize_thumbstick(value: Any) -> Dict[str, float]:
    if value is None:
        return {"x": 0.0, "y": 0.0}
    if not isinstance(value, dict):
        raise VRFrameValidationError("thumbstick must be an object")
    thumbstick = {
        "x": _finite_float(value.get("x", 0.0), "thumbstick.x"),
        "y": _finite_float(value.get("y", 0.0), "thumbstick.y"),
    }
    for axis, axis_value in thumbstick.items():
        if abs(axis_value) > 1.25:
            raise VRFrameValidationError(f"thumbstick.{axis} must be in [-1, 1]")
    return {axis: float(np.clip(axis_value, -1.0, 1.0)) for axis, axis_value in thumbstick.items()}


def _button_pressed(value: Any, field_name: str) -> bool:
    if isinstance(value, dict):
        if "pressed" in value:
            return bool(value["pressed"])
        if "value" in value:
            return _finite_float(value["value"], field_name) > 0.5
        raise VRFrameValidationError(f"{field_name} button object lacks pressed/value")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        numeric = _finite_float(value, field_name)
        if numeric < -0.05 or numeric > 1.05:
            raise VRFrameValidationError(f"{field_name} button value must be in [0, 1]")
        return numeric > 0.5
    raise VRFrameValidationError(f"{field_name} button state is invalid")


def _normalize_buttons(hand: str, raw_buttons: Any, grip_active: bool, trigger: float) -> Dict[str, Any]:
    buttons: Dict[str, Any] = {
        "grip": bool(grip_active),
        "trigger": trigger > 0.5,
        "trigger_value": trigger,
    }
    aliases = BUTTON_INDEX_ALIASES[hand]

    if raw_buttons is None:
        return buttons

    if isinstance(raw_buttons, list):
        for index, value in enumerate(raw_buttons):
            name = aliases.get(index, f"button_{index}")
            buttons[name] = _button_pressed(value, f"buttons[{index}]")
        return buttons

    if not isinstance(raw_buttons, dict):
        raise VRFrameValidationError("buttons must be an object or list")

    for raw_name, value in raw_buttons.items():
        name = str(raw_name)
        if name.isdigit():
            name = aliases.get(int(name), f"button_{name}")
        buttons[name] = _button_pressed(value, f"buttons.{raw_name}")

    return buttons


def _normalize_axes(data: Dict[str, Any], thumbstick: Dict[str, float]) -> list[float]:
    raw_axes = data.get("axes")
    if raw_axes is None:
        return [0.0, 0.0, thumbstick["x"], thumbstick["y"]]
    axes = _finite_vector(raw_axes, "axes")
    if len(axes) > 16:
        raise VRFrameValidationError("axes has too many elements")
    for index, value in enumerate(axes):
        if abs(value) > 1.25:
            raise VRFrameValidationError(f"axes[{index}] must be in [-1, 1]")
    return [float(np.clip(value, -1.0, 1.0)) for value in axes]


def _thumbstick_active(thumbstick: Dict[str, float], eps: float = IDLE_THUMBSTICK_FORWARD_EPS) -> bool:
    return abs(float(thumbstick.get("x", 0.0))) > eps or abs(float(thumbstick.get("y", 0.0))) > eps


def _any_pressed_button(buttons: Dict[str, Any]) -> bool:
    return any(bool(value) for key, value in buttons.items() if key != "trigger_value")


def normalize_controller_payload(
    hand: str,
    data: Dict[str, Any],
    *,
    packet_timestamp: Any = None,
    server_timestamp: Optional[float] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Validate and normalize one controller payload.

    Returns (payload, None) on success. Raises VRFrameValidationError for
    malformed frames so callers can drop them before they reach robot control.
    """

    if hand not in VALID_CONTROLLER_ARMS:
        raise VRFrameValidationError(f"unknown controller hand {hand!r}")
    if not isinstance(data, dict):
        raise VRFrameValidationError("controller payload must be an object")

    server_timestamp = time.time() if server_timestamp is None else float(server_timestamp)
    position = _xyz_dict_to_array(data.get("position"), "position")

    quaternion_data = data.get("quaternion")
    if quaternion_data is not None:
        quaternion = _normalize_quaternion(quaternion_data, "quaternion")
    elif data.get("rotation") is not None:
        quaternion = _euler_to_quaternion(data["rotation"])
    else:
        raise VRFrameValidationError("missing quaternion or rotation")

    trigger = _normalize_trigger(data.get("trigger", 0.0))
    thumbstick = _normalize_thumbstick(data.get("thumbstick"))
    grip_active = bool(data.get("gripActive", False))
    buttons = _normalize_buttons(hand, data.get("buttons"), grip_active, trigger)
    axes = _normalize_axes(data, thumbstick)

    client_timestamp = _coerce_timestamp_seconds(data.get("timestamp", packet_timestamp))
    latency_ms = None
    if client_timestamp is not None and client_timestamp > 1_000_000_000:
        latency_ms = (server_timestamp - client_timestamp) * 1000.0

    precision = bool(buttons.get("precision") or buttons.get("thumbstick"))

    return {
        "position": position,
        "quaternion": quaternion,
        "rotation": Rotation.from_quat(quaternion),
        "grip_active": grip_active,
        "trigger": trigger,
        "thumbstick": thumbstick,
        "buttons": buttons,
        "axes": axes,
        "client_timestamp": client_timestamp,
        "server_timestamp": server_timestamp,
        "latency_ms": latency_ms,
        "precision": precision,
    }, None


class VRControllerState:
    """State tracking for a VR controller."""

    def __init__(self, hand: str):
        self.hand = hand
        self.grip_active = False
        self.sequence = 0

        # Position tracking for relative movement
        self.origin_position = None

        # Quaternion-based rotation tracking (more stable than Euler)
        self.origin_quaternion = None
        self.origin_rotation = None
        self.idle_thumbstick_active = False
        self.last_idle_buttons: Dict[str, Any] = {}

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def reset_grip(self):
        """Reset grip state but preserve sequence state."""
        self.grip_active = False
        self.origin_position = None
        self.origin_rotation = None
        self.origin_quaternion = None

    def reset_origin(self):
        """Reset origin position and rotation for auto-control mode."""
        self.origin_position = None
        self.origin_rotation = None
        self.origin_quaternion = None


class VRWebSocketServer(BaseInputProvider):
    """WebSocket server for VR controller input."""

    def __init__(self, command_queue: asyncio.Queue, config: XLeVRConfig, print_only: bool = False):
        super().__init__(command_queue)
        self.config = config
        self.clients: Set = set()
        self.server = None
        self.print_only = print_only
        self._last_validation_warning: dict[str, float] = {}

        # Controller states
        self.left_controller = VRControllerState("left")
        self.right_controller = VRControllerState("right")
        self._position_goal_rate_stats = {
            "left": {"window_start": None, "last_time": None, "count": 0},
            "right": {"window_start": None, "last_time": None, "count": 0},
        }

    def setup_ssl(self) -> Optional[ssl.SSLContext]:
        """Setup SSL context for WebSocket server."""
        if not self.config.ssl_files_exist:
            logger.info("SSL certificates not found for WebSocket server, attempting to generate them...")
            if not self.config.ensure_ssl_certificates():
                logger.error("Failed to generate SSL certificates for WebSocket server")
                return None

        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        try:
            ssl_context.load_cert_chain(certfile=self.config.certfile, keyfile=self.config.keyfile)
            logger.info("SSL certificate and key loaded successfully for WebSocket server")
            return ssl_context
        except ssl.SSLError as e:
            logger.error(f"Error loading SSL cert/key: {e}")
            return None

    async def start(self):
        """Start the WebSocket server."""
        if not self.config.enable_vr:
            logger.info("VR WebSocket server disabled in configuration")
            return
        if websockets is None:
            logger.error("Missing Python package 'websockets'; install XLeVR requirements before starting VR")
            return

        ssl_context = self.setup_ssl()
        if ssl_context is None:
            logger.error("Failed to setup SSL for WebSocket server")
            return

        host = self.config.host_ip
        port = self.config.websocket_port

        try:
            self.server = await websockets.serve(
                self.websocket_handler,
                host,
                port,
                ssl=ssl_context,
            )
            self.is_running = True
            logger.info(f"VR WebSocket server running on wss://{host}:{port}")
        except Exception as e:
            logger.error(f"Failed to start WebSocket server: {e}")

    async def stop(self):
        """Stop the WebSocket server."""
        self.is_running = False
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            logger.info("VR WebSocket server stopped")

    async def websocket_handler(self, websocket, path=None):
        """Handle WebSocket connections from VR controllers."""
        client_address = websocket.remote_address
        logger.info(f"VR client connected: {client_address}")
        self.clients.add(websocket)

        try:
            async for message in websocket:
                data = None
                try:
                    data = json.loads(message)
                    await self.process_controller_data(data)
                except json.JSONDecodeError:
                    self._warn_validation("json", f"Received non-JSON VR message: {message!r}")
                except VRFrameValidationError as e:
                    self._warn_validation(str(e), f"Dropped malformed VR frame: {e}")
                except Exception as e:
                    logger.error(f"Error processing VR data: {e}")
                    logger.error(f"Data that caused error: {data}")
                    import traceback

                    logger.error(f"Traceback: {traceback.format_exc()}")

        except Exception as e:
            if websockets is not None and isinstance(e, websockets.exceptions.ConnectionClosedOK):
                logger.info(f"VR client {client_address} disconnected normally")
            elif websockets is not None and isinstance(e, websockets.exceptions.ConnectionClosedError):
                logger.warning(f"VR client {client_address} disconnected with error: {e}")
            else:
                logger.error(f"Unexpected error with VR client {client_address}: {e}")
        finally:
            self.clients.discard(websocket)
            await self.handle_grip_release("left")
            await self.handle_grip_release("right")
            logger.info(f"VR client {client_address} cleanup complete")

    def _warn_validation(self, key: str, message: str, interval_s: float = 1.0):
        now = time.monotonic()
        last = self._last_validation_warning.get(key)
        if last is not None and now - last < interval_s:
            return
        self._last_validation_warning[key] = now
        logger.warning(message)

    async def process_controller_data(self, data: Dict):
        """Process incoming VR controller data."""
        packet_timestamp = data.get("timestamp") if isinstance(data, dict) else None

        if "leftController" in data:
            await self.process_single_controller("left", data["leftController"], packet_timestamp=packet_timestamp)

        if "rightController" in data:
            await self.process_single_controller("right", data["rightController"], packet_timestamp=packet_timestamp)

    def _reset_position_goal_rate(self, hand: str):
        stats = self._position_goal_rate_stats.get(hand)
        if stats is None:
            return
        stats["window_start"] = None
        stats["last_time"] = None
        stats["count"] = 0

    def _note_position_control_goal(self, hand: str):
        stats = self._position_goal_rate_stats.get(hand)
        if stats is None:
            return

        now = time.perf_counter()
        window_start = stats["window_start"]
        last_time = stats["last_time"]

        if window_start is None or last_time is None or now - last_time > 2.0:
            stats["window_start"] = now
            stats["last_time"] = now
            stats["count"] = 0
            return

        stats["count"] += 1
        elapsed = now - window_start
        dt_ms = (now - last_time) * 1000.0

        if elapsed >= 1.0:
            hz = stats["count"] / elapsed
            print(f"[XLeVR] {hand} POSITION_CONTROL goal rate: {hz:.1f} Hz, last dt={dt_ms:.1f} ms")
            stats["window_start"] = now
            stats["count"] = 0

        stats["last_time"] = now

    def _metadata(self, hand: str, payload: Dict[str, Any], source: str) -> Dict[str, Any]:
        return {
            "source": source,
            "hand": hand,
            "precision": payload["precision"],
        }

    def _goal_common_kwargs(
        self,
        payload: Dict[str, Any],
        sequence: int,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "trigger": payload["trigger"],
            "thumbstick": payload["thumbstick"],
            "buttons": payload["buttons"],
            "sequence": sequence,
            "client_timestamp": payload["client_timestamp"],
            "server_timestamp": payload["server_timestamp"],
            "latency_ms": payload["latency_ms"],
            "controller_position": payload["position"].copy(),
            "controller_orientation": payload["quaternion"].copy(),
            "axes": list(payload["axes"]),
            "normalized_buttons": payload["buttons"].copy(),
            "precision": payload["precision"],
            "metadata": metadata,
        }

    async def process_single_controller(self, hand: str, data: Dict, *, packet_timestamp: Any = None):
        """Process data for a single controller."""
        controller = self.left_controller if hand == "left" else self.right_controller
        try:
            payload, _ = normalize_controller_payload(hand, data, packet_timestamp=packet_timestamp)
        except VRFrameValidationError as exc:
            self._warn_validation(f"{hand}:{exc}", f"Dropped malformed {hand} VR frame: {exc}")
            return

        sequence = controller.next_sequence()

        if not payload["grip_active"]:
            await self.handle_grip_release(hand, payload=payload, sequence=sequence)
            return

        if not controller.grip_active:
            controller.grip_active = True
            self._reset_position_goal_rate(hand)
            controller.origin_position = payload["position"].copy()
            controller.origin_quaternion = payload["quaternion"].copy()
            controller.origin_rotation = payload["rotation"]

            reset_goal = ControlGoal(
                arm=hand,
                mode=ControlMode.RESET,
                vr_ctrl_rotation=controller.origin_rotation,
                **self._goal_common_kwargs(
                    payload,
                    sequence,
                    self._metadata(hand, payload, f"vr_grip_reset_{hand}"),
                ),
            )
            await self.send_goal(reset_goal)
            logger.info(f"{hand.upper()} grip activated - controlling {hand} arm (origin reset to current)")
            return

        if controller.origin_position is not None:
            current_position = payload["position"]
            relative_position_unscaled = current_position - controller.origin_position
            relative_position = relative_position_unscaled * self.config.vr_to_robot_pos_scale
            controller.origin_position = current_position.copy()

            current_quat = payload["quaternion"]
            relative_rotvec_unscaled = self.compute_relative_rotvec(controller.origin_quaternion, current_quat)
            relative_rotvec = relative_rotvec_unscaled * self.config.vr_to_robot_ori_scale
            controller.origin_quaternion = current_quat.copy()
            controller.origin_rotation = payload["rotation"]

            goal = ControlGoal(
                arm=hand,
                mode=ControlMode.POSITION_CONTROL,
                relative_position=relative_position,
                relative_rotvec=relative_rotvec,
                vr_ctrl_rotation=payload["rotation"],
                **self._goal_common_kwargs(
                    payload,
                    sequence,
                    self._metadata(hand, payload, f"vr_relative_pose_{hand}"),
                ),
            )
            self._note_position_control_goal(hand)
            await self.send_goal(goal)

    async def handle_grip_release(
        self,
        hand: str,
        buttons=None,
        *,
        payload: Optional[Dict[str, Any]] = None,
        sequence: Optional[int] = None,
    ):
        """Handle grip release for a controller."""
        if hand == "left":
            controller = self.left_controller
        elif hand == "right":
            controller = self.right_controller
        else:
            return

        if payload is None:
            normalized_buttons = buttons or {}
            payload = {
                "trigger": 0.0,
                "thumbstick": {"x": 0.0, "y": 0.0},
                "buttons": normalized_buttons,
                "axes": [],
                "client_timestamp": None,
                "server_timestamp": time.time(),
                "latency_ms": None,
                "position": None,
                "quaternion": None,
                "precision": bool(normalized_buttons.get("precision", False)),
            }
        sequence = controller.next_sequence() if sequence is None else sequence

        goal_kwargs = {
            "trigger": payload["trigger"],
            "thumbstick": payload["thumbstick"],
            "buttons": payload["buttons"],
            "sequence": sequence,
            "client_timestamp": payload["client_timestamp"],
            "server_timestamp": payload["server_timestamp"],
            "latency_ms": payload["latency_ms"],
            "axes": list(payload["axes"]),
            "normalized_buttons": payload["buttons"].copy(),
            "precision": payload["precision"],
            "metadata": self._metadata(hand, payload, "vr_grip_release"),
        }
        if payload["position"] is not None:
            goal_kwargs["controller_position"] = payload["position"].copy()
        if payload["quaternion"] is not None:
            goal_kwargs["controller_orientation"] = payload["quaternion"].copy()

        if controller.grip_active:
            controller.reset_grip()
            self._reset_position_goal_rate(hand)
            goal = ControlGoal(arm=hand, mode=ControlMode.IDLE, **goal_kwargs)
            controller.idle_thumbstick_active = _thumbstick_active(payload["thumbstick"])
            controller.last_idle_buttons = payload["buttons"].copy()
            await self.send_goal(goal)
            logger.info(f"{hand.upper()} grip released - arm control stopped")
            return

        thumbstick_active = _thumbstick_active(payload["thumbstick"])
        button_state_changed = payload["buttons"] != controller.last_idle_buttons
        if (
            thumbstick_active
            or controller.idle_thumbstick_active
            or _any_pressed_button(payload["buttons"])
            or button_state_changed
        ):
            goal = ControlGoal(arm=hand, mode=ControlMode.IDLE, **goal_kwargs)
            controller.idle_thumbstick_active = thumbstick_active
            controller.last_idle_buttons = payload["buttons"].copy()
            await self.send_goal(goal)

    def euler_to_quaternion(self, euler_deg: Dict[str, float]) -> np.ndarray:
        """Convert Euler angles in degrees to quaternion [x, y, z, w]."""
        return _euler_to_quaternion(euler_deg)

    def quat_normalize(self, quat):
        """Normalize quaternion quat = [x, y, z, w]."""
        quat = np.array(quat, dtype=float)
        return quat / np.linalg.norm(quat)

    def quat_conjugate(self, quat):
        """Conjugate of quaternion quat = [x, y, z, w]."""
        quat = np.asarray(quat, dtype=float)
        return np.array([-quat[0], -quat[1], -quat[2], quat[3]])

    def quat_mul(self, q1, q2):
        """Quaternion product q = q1 * q2 (x, y, z, w convention)."""
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return np.array(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ]
        )

    def compute_relative_rotvec(self, origin_quat: np.ndarray, current_quat: np.ndarray):
        """Return the relative rotation vector from origin_quat to current_quat."""

        if current_quat is None or origin_quat is None:
            return np.zeros(3, dtype=float)

        origin_quat = self.quat_normalize(origin_quat)
        current_quat = self.quat_normalize(current_quat)

        # Ensure shortest path (handle q and -q equivalence)
        if np.dot(origin_quat, current_quat) < 0.0:
            current_quat = -current_quat

        relative_quat = self.quat_mul(self.quat_conjugate(origin_quat), current_quat)
        rotation_rel = Rotation.from_quat(relative_quat)

        return rotation_rel.as_rotvec()

    async def broadcast_feedback(self, payload: Dict[str, Any]):
        """Send teleop state feedback to all connected VR browser clients."""
        if not self.clients:
            return
        message = json.dumps({"type": "teleop_feedback", "payload": payload})
        stale_clients = []
        for client in list(self.clients):
            try:
                await client.send(message)
            except Exception:
                stale_clients.append(client)
        for client in stale_clients:
            self.clients.discard(client)

    async def send_goal(self, goal: ControlGoal):
        """Send a control goal to the command queue or print it if in print-only mode."""
        if self.print_only:
            print("\nControlGoal:")
            print(f"   Arm: {goal.arm}")
            print(f"   Mode: {goal.mode}")
            if goal.relative_position is not None:
                print(f"   Relative Position: {goal.relative_position}")
            if goal.relative_rotvec is not None:
                print(f"   Relative Rotvec: {goal.relative_rotvec}")
            if goal.vr_ctrl_rotation is not None:
                print(f"   VR Frame: {goal.vr_ctrl_rotation}")
            if goal.trigger is not None:
                print(f"   Trigger: {goal.trigger}")
            if goal.thumbstick is not None:
                print(f"   Thumbstick: x={goal.thumbstick['x']:.2f}, y={goal.thumbstick['y']:.2f}")
            if goal.buttons is not None:
                print(f"   Buttons: {goal.buttons}")
            if goal.sequence is not None:
                print(f"   Sequence: {goal.sequence}")
            if goal.latency_ms is not None:
                print(f"   Latency: {goal.latency_ms:.1f} ms")
            if goal.metadata:
                print(f"   Metadata: {goal.metadata}")
        else:
            await super().send_goal(goal)
