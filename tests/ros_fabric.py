"""A deterministic stand-in for ROS 2, so the real nodes can run together in CI.

``Fabric`` owns a simulated clock, topics and timers. The policy node, both bridges
and the sequence node are the shipped classes; only rclpy, the message types, the
ONNX session and the robot are replaced. The robot model is kinematic (joints move
towards their targets): it tests data flow and stops, not balance or walking.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

from phoenix.real_world import run_identity
from phoenix.sim2real import liveness

REPO = Path(__file__).resolve().parents[1]
SEQUENCE = REPO / "configs/sequences/phm_stage1_v1.csv"
OCTOBER_ONNX = "6d36796f857a490b3d446492581aa1952fa9afdb689bef88b09410db10512c32"
OCTOBER_DATA = "b6ec50ed6e295aecc0bb3b6d801d3a089c890af491956b1f4f1358c25079797b"
NS = 1_000_000_000
#: Unitree's motor order, written out here so that a wrong table in a node shows.
MOTORS = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]


class Obj:
    """Message with whatever fields are set on it."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _message(factory):
    class Msg(Obj):
        def __init__(self, **kw):
            super().__init__(**{**factory(), **kw})

    return Msg


def _motors(n, *fields):
    return [Obj(**{f: 0.0 for f in fields}) for _ in range(n)]


MESSAGES = {
    "std_msgs": {
        "Bool": lambda: {"data": False},
        "String": lambda: {"data": ""},
        "UInt8": lambda: {"data": 0},
        "Float64MultiArray": lambda: {"data": []},
        "Int64MultiArray": lambda: {"data": []},
    },
    "geometry_msgs": {
        "Twist": lambda: {"linear": Obj(x=0.0, y=0.0, z=0.0), "angular": Obj(x=0.0, y=0.0, z=0.0)}
    },
    "sensor_msgs": {
        "Imu": lambda: {
            "header": Obj(),
            "orientation": Obj(),
            "angular_velocity": Obj(),
            "linear_acceleration": Obj(),
        },
        "Joy": lambda: {"buttons": [0, 0, 0, 0, 1, 0]},
        "JointState": lambda: {"header": Obj(), "name": [], "position": [], "velocity": []},
    },
    "unitree_go": {
        "WirelessController": lambda: {"keys": 2},
        "LowState": lambda: {
            "motor_state": _motors(20, "q", "dq", "tau_est", "temperature"),
            "imu_state": Obj(quaternion=[1.0, 0.0, 0.0, 0.0]),
            "bms_state": Obj(soc=0),
            "tick": 0,
        },
        "LowCmd": lambda: {
            "head": [0, 0],
            "level_flag": 0,
            "motor_cmd": _motors(20, "mode", "q", "dq", "tau", "kp", "kd"),
            "crc": 0,
        },
    },
}


class Fabric:
    def __init__(self) -> None:
        self.now_ns = 1000 * NS
        self.subs = defaultdict(list)  # topic -> [(node, callback)]
        self.pubs = defaultdict(list)  # topic -> [node]
        self.timers = []  # [next_ns, period_ns, node, callback]
        self.dead = set()
        self.paused = set()
        self.depth = {}  # (node, topic) -> queue depth
        self.waiting = {}  # frozen node -> {topic: [(callback, message)]}
        self.names = defaultdict(int)
        self.visible_ns = {}  # node -> from when on the graph shows it
        self.ghosts = {}  # killed node -> until when the graph still shows it

    def publish(self, topic, msg) -> None:
        for node, cb in list(self.subs[topic]):
            if node in self.waiting and node not in self.dead:
                queue = self.waiting[node][topic]
                queue.append((cb, msg))
                del queue[: -self.depth.get((node, topic), 1)]
            elif node not in self.dead and node not in self.paused:
                cb(msg)

    # ``paused`` nodes lose their messages. A frozen one finds the newest in its queues.

    def freeze(self, node) -> None:
        self.waiting[node] = defaultdict(list)

    def wake(self, node) -> None:
        """Timers may come before or after the queued messages: call at a random phase."""
        for queue in self.waiting.pop(node).values():
            for cb, msg in queue:
                if node not in self.dead:
                    cb(msg)

    def shown(self, node) -> bool:
        if node in self.dead:
            return self.now_ns < self.ghosts.get(node, 0)
        return self.now_ns >= self.visible_ns.get(node, 0)

    def every(self, hz, cb, node="world") -> None:
        # A different phase per timer: the nodes are not synchronised.
        phase = (len(self.timers) * 3_100_000) % 20_000_000
        self.timers.append([self.now_ns + phase, round(NS / hz), node, cb])

    def timer(self, node, period_s, cb) -> None:
        self.every(1.0 / period_s, cb, node._name)

    def run_until(self, t_ns, stop=lambda: False) -> None:
        while not stop():
            timer = min(self.timers, key=lambda t: t[0])
            if timer[0] > t_ns:
                self.now_ns = t_ns
                return
            self.now_ns = max(self.now_ns, timer[0])  # a test may have jumped ahead
            timer[0] += timer[1]
            if not {timer[2]} & (self.dead | self.paused | self.waiting.keys()):
                timer[3]()

    def run_for(self, seconds, stop=lambda: False) -> None:
        self.run_until(self.now_ns + round(seconds * NS), stop)


def _fake_node_class(fabric):
    class Node:
        def __init__(self, name):
            # A second process with the same node name is another identity.
            fabric.names[name] += 1
            self._name = name if fabric.names[name] == 1 else f"{name}#{fabric.names[name]}"

        def create_subscription(self, _type, topic, cb, qos):
            fabric.depth[self._name, topic] = qos["depth"] if isinstance(qos, dict) else qos
            fabric.subs[topic].append((self._name, cb))

        def create_publisher(self, _type, topic, _qos):
            fabric.pubs[topic].append(self._name)

            def send(msg):
                if self._name not in fabric.dead:
                    fabric.publish(topic, msg)

            return Obj(publish=send, topic=topic)

        def destroy_publisher(self, publisher):
            fabric.pubs[publisher.topic].remove(self._name)

        def create_timer(self, period, cb):
            fabric.every(1.0 / period, cb, self._name)

        def count_publishers(self, topic):
            return sum(1 for n in fabric.pubs[topic] if fabric.shown(n))

        def get_publishers_info_by_topic(self, topic):
            return [
                Obj(endpoint_gid=list(n.encode())) for n in fabric.pubs[topic] if fabric.shown(n)
            ]

        def get_logger(self):
            return Obj(**{level: (lambda *_: None) for level in ("info", "warn", "error")})

        def get_clock(self):
            stamp = Obj(nanoseconds=fabric.now_ns, to_msg=lambda: None)
            return Obj(now=lambda: stamp)

        def destroy_node(self):
            fabric.dead.add(self._name)

    return Node


class Mlp:
    """ELU network on PHM's 45 inputs, in the layout of its ``policy_mlp.npz``."""

    def __init__(self, z) -> None:
        self.q0, self.scale = z["q0"], z["obs_scale"]
        n = sum(1 for k in z if k.startswith("w"))
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]

    def __call__(self, obs45):
        x = np.asarray(obs45, dtype=np.float32) * self.scale
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i + 1 < len(self.layers):
                x = np.where(x > 0, x, np.expm1(x))
        return x.astype(np.float32)


def random_policy(seed=0) -> dict:
    rng = np.random.default_rng(seed)
    f = np.float32
    return {
        "q0": np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1, 1, -1.5, -1.5, -1.5, -1.5], f),
        "obs_scale": np.r_[np.full(3, 0.2), np.ones(18), np.full(12, 0.05), np.ones(12)].astype(f),
        "w0": rng.normal(0, 0.15, (32, 45)).astype(f),
        "b0": rng.normal(0, 0.1, 32).astype(f),
        "w1": rng.normal(0, 0.15, (12, 32)).astype(f),
        "b1": rng.normal(0, 0.1, 12).astype(f),
    }


class Stack:
    """Robot model, deadman, both bridges, policy node and sequence node."""

    def __init__(
        self,
        monkeypatch,
        tmp_path: Path,
        policy: dict | None = None,
        follow: float = 1.0,
        policy_starts: bool = True,
        bare: bool = False,
        after_loss: str = "lower",
    ) -> None:
        self.fabric = fabric = Fabric()
        self.tmp = tmp_path
        self.policy_arrays = policy or random_policy()
        self._install(monkeypatch, Mlp(self.policy_arrays))
        self.rng = np.random.default_rng(1)
        self.cfg = self._config()
        order = self.cfg["joint_order"]
        self.q = np.array([self.policy_arrays["q0"][order.index(n)] for n in MOTORS], float)
        self.dq = np.zeros(12)
        #: Share of the way from the default pose to the target that the joints go. A trained
        #: policy expects a body with weight and walks this one away from its pose.
        self.follow, self.stand = follow, self.q.copy()
        self.target = self.q.copy()
        self.tilt = 0.0
        self.yaw = 0.0
        self.battery, self.motors = 80.0, [30.0 - 0.1 * i for i in range(12)]
        self.deadman_held, self.deadman_alive, self.robot_alive = True, True, True
        self.fed: list[tuple[int, tuple, bool]] = []
        self.sent: list[tuple[int, tuple]] = []
        self.lowcmd: list[tuple[int, float]] = []
        self.gains: list[tuple[int, float]] = []
        self.truth: dict[int, np.ndarray] = {}  # joint sample by receipt time

        fabric.every(100, self._lowstate)
        fabric.subs["/lowcmd"].append(("robot", self._on_lowcmd))
        if bare:  # the test starts its own nodes
            return
        fabric.pubs["/phoenix/estop"].append("deadman")
        fabric.pubs["/phoenix/deadman_input"].append("deadman")
        fabric.every(10, self._deadman)
        fabric.subs["/cmd_vel"].append(("probe", self._on_cmd_vel))
        bridge = self.modules["lowcmd_bridge_node"]
        self.lowstate_bridge = self.modules["lowstate_bridge_node"].LowStateBridge()
        args = bridge._parse_args(
            ["--config", str(self.config_path), "--live", "--after-loss", after_loss]
        )
        self.bridge = bridge.LowCmdBridge(bridge._build_config(args))
        # The operator's part: the policy node starts only after a release and a press.
        self.states: list[str] = []
        fabric.subs["/phoenix/bridge_state"].append(
            ("operator", lambda m: self.states.append(m.data))
        )
        self.deadman_held = False
        fabric.run_for(2.0)
        self.deadman_held = True
        fabric.run_for(0.3)
        self.log = tmp_path / "run.parquet"
        if policy_starts:
            self.policy = self.modules["ros2_policy_node"]._PhoenixPolicyNode(
                self.cfg, self.onnx, log_parquet=self.log, config_path=self.config_path
            )
            fabric.every(50, self._probe_fed)

    def _config(self) -> dict:
        import yaml

        cfg = yaml.safe_load((REPO / "configs/sim2real/deploy.yaml").read_text())
        q0 = self.policy_arrays["q0"]
        cfg["control"]["default_joint_pos"] = {
            n: float(q0[i]) for i, n in enumerate(cfg["joint_order"])
        }
        self.config_path = self.tmp / "deploy.yaml"
        self.config_path.write_text(yaml.safe_dump(cfg))
        self.onnx = self.tmp / "policy.onnx"
        self.onnx.write_bytes(b"stand-in, see ros_fabric.Mlp")
        Path(f"{self.onnx}.data").write_bytes(b"stand-in")
        return cfg

    def _install(self, monkeypatch, mlp) -> None:
        fabric = self.fabric

        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, mod)
            return mod

        module("rclpy", ok=lambda: True, init=lambda **_: None, shutdown=lambda: None)
        module("rclpy.node", Node=_fake_node_class(fabric))
        module("rclpy.executors", SingleThreadedExecutor=None)
        module("rclpy.signals", SignalHandlerOptions=None)
        module(
            "rclpy.qos",
            QoSProfile=lambda **kw: kw,
            ReliabilityPolicy=Obj(BEST_EFFORT=1, RELIABLE=2),
            HistoryPolicy=Obj(KEEP_LAST=1),
        )
        for package, messages in MESSAGES.items():
            types_ = {name: _message(f) for name, f in messages.items()}
            module(package, msg=module(f"{package}.msg", **types_))
        self.msg = {n: getattr(sys.modules[f"{p}.msg"], n) for p, m in MESSAGES.items() for n in m}

        class Session:
            def __init__(self, *_a, **_k):
                pass

            def get_inputs(self):
                return [Obj(shape=[1, 48])]

            def run(self, _names, feeds):
                return [mlp(feeds["obs"][0][3:])[None]]  # the node's first 3 are a zero lin_vel

        module("onnxruntime", InferenceSession=Session)

        self.modules = {}
        for name in (
            "lowstate_bridge_node",
            "deadman_joy_node",
            "wireless_estop_node",
            "lowcmd_bridge_node",
            "ros2_policy_node",
            "command_sequence_node",
        ):
            full = f"phoenix.sim2real.{name}"
            monkeypatch.delitem(sys.modules, full, raising=False)
            self.modules[name] = importlib.import_module(full)
            monkeypatch.setitem(sys.modules, full, self.modules[name])
        # Bitwise in Python and most of the run time; test_motor_crc.py covers it.
        monkeypatch.setattr(self.modules["lowcmd_bridge_node"], "compute_crc", lambda _raw: 1)
        clock = Obj(monotonic_ns=lambda: fabric.now_ns, monotonic=lambda: fabric.now_ns / 1e9)
        node = self.modules["command_sequence_node"]
        for mod in (liveness, *self.modules.values()):
            if hasattr(mod, "time"):
                monkeypatch.setattr(mod, "time", clock)
            if hasattr(mod, "SteadyTimer"):  # paced by the simulated clock instead of a thread
                monkeypatch.setattr(mod, "SteadyTimer", fabric.timer)
        self.boot = "00000000-0000-4000-8000-000000000001"
        for mod in (node, run_identity):
            monkeypatch.setattr(mod, "boot_id", lambda: self.boot)
            monkeypatch.setattr(mod, "uptime_s", lambda: fabric.now_ns / 1e9)
            monkeypatch.setattr(mod, "code_version", lambda: "a" * 40)
        real_hash = run_identity.file_sha256
        pinned = {"policy.onnx": OCTOBER_ONNX, "policy.onnx.data": OCTOBER_DATA}
        monkeypatch.setattr(
            run_identity, "file_sha256", lambda p: pinned.get(Path(p).name) or real_hash(p)
        )

    # --- world

    def _lowstate(self) -> None:
        if not self.robot_alive:
            return
        before = self.q.copy()
        # Smooth second-order joints, so that dq is the derivative of q as on the robot.
        t, dt = self.fabric.now_ns / NS, 0.01
        self.dq += dt * (
            900.0 * (self.stand + self.follow * (self.target - self.stand) - self.q)
            - 60.0 * self.dq
        )
        self.q = before + dt * self.dq + self.rng.normal(0, 1e-6, 12)
        # A small sway and a turn that follows the command at a fifth, as measured.
        amp, wr, wp = 0.02, 2 * np.pi * 1.3, 2 * np.pi * 0.9
        roll, d_roll = self.tilt + amp * np.sin(wr * t), amp * wr * np.cos(wr * t)
        pitch, d_pitch = amp * np.sin(wp * t), amp * wp * np.cos(wp * t)
        d_yaw = 0.2 * float(self.policy._fed_command[2]) if hasattr(self, "policy") else 0.0
        self.yaw += d_yaw * dt
        msg = self.msg["LowState"]()
        for i in range(12):
            m = msg.motor_state[i]
            m.q, m.dq, m.temperature = self.q[i], self.dq[i], self.motors[i]
        (cr, sr), (cp, sp), (cy, sy) = (
            (np.cos(a / 2), np.sin(a / 2)) for a in (roll, pitch, self.yaw)
        )
        msg.imu_state = Obj(
            quaternion=[
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            gyroscope=[
                d_roll - np.sin(pitch) * d_yaw,
                np.cos(roll) * d_pitch + np.sin(roll) * np.cos(pitch) * d_yaw,
                -np.sin(roll) * d_pitch + np.cos(roll) * np.cos(pitch) * d_yaw,
            ],
            accelerometer=[0.0, 0.0, 9.81],
        )
        msg.bms_state.soc = self.battery
        msg.tick = self.fabric.now_ns // 1_000_000
        self.truth[self.fabric.now_ns] = self.q.copy()
        self.fabric.publish("/lowstate", msg)

    def _deadman(self) -> None:
        if self.deadman_alive:
            msg = self.msg["Bool"]()
            msg.data = not self.deadman_held
            self.fabric.publish("/phoenix/estop", msg)
            read = self.msg["UInt8"](data=2 if self.deadman_held else 1)
            self.fabric.publish("/phoenix/deadman_input", read)

    def _on_lowcmd(self, msg) -> None:
        target = np.array([msg.motor_cmd[i].q for i in range(12)])
        self.gains.append((self.fabric.now_ns, msg.motor_cmd[0].kp))
        self.lowcmd.append((self.fabric.now_ns, float(np.abs(target - self.q).max())))
        self.target = target

    def driven(self, since_ns: int) -> list[int]:
        """When the motors followed the policy: only then are the gains 25."""
        return [t for t, kp in self.gains if t > since_ns and kp == 25.0]

    def _on_cmd_vel(self, msg) -> None:
        self.sent.append((self.fabric.now_ns, (msg.linear.x, msg.linear.y, msg.angular.z)))

    def _probe_fed(self) -> None:
        fed = tuple(float(v) for v in self.policy._fed_command)
        self.fed.append((self.fabric.now_ns, fed, self.policy._estopped))

    # --- sequence

    def start_sequence(self, seq, *, policy_window_s=119.0, run_id=None):
        self.record = self.tmp / "run.jsonl"
        self.runner_node = self.modules["command_sequence_node"].SequenceNode(
            seq,
            topics={
                "cmd_vel": "/cmd_vel",
                "policy_state": self.cfg["topics"]["policy_state"],
                "estop": "/phoenix/estop",
            },
            policy_run_id=self.policy._started_ns if run_id is None else run_id,
            policy_deadline_ns=self.fabric.now_ns + round(policy_window_s * NS),
            record_path=self.record,
            header={
                "sequence": seq.name,
                "sequence_sha256": seq.sha256,
                "policy_onnx_sha256": seq.policy_onnx_sha256,
                "boot_id": self.boot,
            },
        )
        return self.runner_node.runner

    def run_to(self, runner, seq_t: float) -> None:
        self.fabric.run_for(5.0, lambda: runner.started_ns is not None or runner.done)
        assert runner.started_ns is not None, runner.waiting_for
        self.fabric.run_until(runner.started_ns + round(seq_t * NS))

    def finish(self) -> None:
        """Runner to its outcome, two more seconds of standing, then the operator releases."""
        runner = self.runner_node.runner
        self.fabric.run_for(80.0, lambda: runner.outcome is not None)
        self.fabric.run_for(2.0)
        self.deadman_held = False
        self.fabric.run_for(1.5, lambda: runner.done)
        self.runner_node.close()
        self.fabric.dead.add("phoenix_command_sequence")

    def joints_by_name(self, rx_ns: int) -> dict[str, float]:
        return dict(zip(MOTORS, self.truth[rx_ns], strict=True))
