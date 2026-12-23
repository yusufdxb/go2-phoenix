"""Random orders of starts, deaths, freezes and presses around the shipped bridge and deadman node.

    PYTHONPATH=src python3 -m tests.authority_world 1000 [first seed]   one JSON line of counts

The judge knows only what happened in this world (when the button moved, who was alive), never what
the nodes think. Times are simulated; middleware behaviour is reduced to: late or missing
discovery, killed nodes that linger in the graph, and queues that a frozen node finds full.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from tests.ros_fabric import NS, Stack

ACTIVE_KP = 25.0
#: Longest time from the cause to the last active frame (PROTOCOL.md, E3 to E6), in seconds.
LIMITS = {
    "targets stopped": 0.3,
    "button up": 0.3,
    "two target sources": 1.0,
    "two bridges": 1.0,
    "deadman gone": 1.0,
    "remote silent": 1.0,
    "robot fallen silent": 0.3,
}
FAULTS = (
    "release", "tap", "press", "kill policy", "swap policy", "second policy", "freeze policy",
    "kill bridge", "swap bridge", "second bridge", "freeze bridge", "stop bridge",
    "kill deadman", "swap deadman", "second deadman", "freeze deadman",
    "radio off", "robot silent", "fall", "collapse", "collapse", "collapse bridge",
)  # fmt: skip


class Source:
    """The policy node as the bridge sees it: 50 targets a second from its start."""

    def __init__(self, world, name) -> None:
        self.name = name
        topic = "/joint_group_position_controller/command"
        world.fabric.pubs[topic].append(name)
        world.appear(name)
        msg = world.stack.msg["Float64MultiArray"](
            data=[float(v) + 0.1 for v in world.stack.policy_arrays["q0"]]
        )

        def send():
            world.last_target_ns = world.fabric.now_ns
            world.fabric.publish(topic, msg)

        world.fabric.every(50, send, name)


class World:
    def __init__(self, monkeypatch, tmp: Path, seed: int) -> None:
        self.rng = np.random.default_rng([20261222, seed])
        self.stack = Stack(monkeypatch, tmp, policy_starts=False, bare=True)
        self.fabric = self.stack.fabric
        self.button, self.radio = False, True
        self.after_loss = str(self.rng.choice(["hold", "lower", "lower"]))
        self.button_moves = [(self.fabric.now_ns, False)]
        self.bridges, self.deadmen, self.sources = [], [], []
        self.frames: dict[str, list] = {}  # bridge -> [(time, kp, target)]
        self.born: dict[str, int] = {}
        self.causes: dict[str, int | None] = {}
        self.problems: list[str] = []
        self.last_target_ns = self.moved_ns = 0
        self.outage_s: float | None = None  # drawn at random if not set
        self.told = [""]
        self.fabric.subs["/phoenix/bridge_state"].append(
            ("judge", lambda m: self.told.append(m.data))
        )
        self.fabric.every(50, self._remote)
        self.fabric.every(200, self._watch)

    def active(self, bridge=None) -> list[int]:
        names = self.frames if bridge is None else [bridge._name]
        return [t for name in names for t, kp, _ in self.frames[name] if kp == ACTIVE_KP]

    def said(self) -> str:
        return self.told[-1]

    # --- the world

    def appear(self, name) -> None:
        self.born[name] = self.fabric.now_ns
        self.fabric.visible_ns[name] = self.fabric.now_ns + int(self.rng.uniform(0, 0.4) * NS)

    def _remote(self) -> None:
        if self.radio:
            msg = self.stack.msg["WirelessController"](keys=2 if self.button else 0)
            self.fabric.publish("/wirelesscontroller", msg)

    def alive(self, nodes, running=True) -> list[str]:
        names = [n if isinstance(n, str) else getattr(n, "name", None) or n._name for n in nodes]
        gone = self.fabric.dead | (self.fabric.waiting.keys() if running else set())
        return [n for n in names if n not in gone]

    def move(self, down: bool) -> None:
        if down != self.button:
            self.button = down
            self.button_moves.append((self.fabric.now_ns, down))

    def kill(self, nodes) -> None:
        for name in self.alive(nodes, running=False)[-1:]:
            self.fabric.waiting.pop(name, None)
            self.fabric.dead.add(name)
            self.fabric.ghosts[name] = self.fabric.now_ns + int(self.rng.uniform(0, 3) * NS)

    def freeze(self, nodes) -> None:
        for name in self.alive(nodes)[-1:]:
            self.fabric.freeze(name)
            seconds = self.outage_s or self.rng.uniform(0.02, 0.7)
            self.at(seconds, lambda n=name: n in self.fabric.waiting and self.fabric.wake(n))

    def start_bridge(self) -> None:
        module = self.stack.modules["lowcmd_bridge_node"]
        args = module._parse_args(
            ["--config", str(self.stack.config_path), "--live", "--after-loss", self.after_loss]
        )
        node = module.LowCmdBridge(module._build_config(args))
        frames = self.frames[node._name] = []
        send = node._pub.publish

        def publish(msg):
            target = np.array([msg.motor_cmd[i].q for i in range(12)])
            frames.append((self.fabric.now_ns, msg.motor_cmd[0].kp, target))
            self._judge(node._name)
            send(msg)

        node._pub.publish = publish
        self.bridges.append(node)
        self.appear(node._name)

    def start_deadman(self) -> None:
        module = self.stack.modules["wireless_estop_node"]
        node = module.WirelessEstopNode(2, 0.5, 10.0, "/phoenix/estop")
        self.deadmen.append(node)
        self.appear(node._name)

    def start_policy(self) -> None:
        self.sources.append(Source(self, f"policy{len(self.sources)}"))

    def at(self, seconds, do) -> None:
        when, done = self.fabric.now_ns + int(seconds * NS), []

        def once():
            if not done and self.fabric.now_ns >= when:
                done.append(1)
                do()

        self.fabric.every(500, once, "events")

    def fault(self, name) -> None:
        what, _, who = name.partition(" ")
        nodes = {"policy": self.sources, "bridge": self.bridges, "deadman": self.deadmen}.get(who)
        start = getattr(self, f"start_{who}", None)
        if name in ("press", "release"):
            self.move(name == "press")
        elif name == "tap":
            self.move(False)
            self.at(self.rng.uniform(0.02, 0.8), lambda: self.move(True))
        elif name == "radio off":
            self.radio = False
            self.at(
                self.outage_s or self.rng.uniform(0.05, 1.5), lambda: setattr(self, "radio", True)
            )
        elif name == "robot silent":
            self.stack.robot_alive = False
            seconds = self.outage_s or self.rng.uniform(0.05, 0.6)
            self.at(seconds, lambda: setattr(self.stack, "robot_alive", True))
        elif name == "fall":
            self.stack.tilt = 1.5
        elif what == "collapse":
            if who:  # while the bridge is frozen
                self.freeze(nodes)
            self.at(0.03, self._collapse)
        elif what == "stop":
            for node in self.bridges[-1:]:
                node.request_stop()
        elif what == "freeze":
            self.freeze(nodes)
        elif what in ("kill", "swap"):
            self.kill(nodes)
        if what in ("swap", "second"):
            start()

    def _collapse(self) -> None:
        """Somewhere near the ground, at once: the legs gave way, or somebody took the robot."""
        self.stack.q[:] = np.array([0.0, 1.3, -2.6] * 4) + self.rng.uniform(-0.3, 0.3, 12)
        self.stack.dq[:] = 0.0
        self.moved_ns = self.fabric.now_ns

    # --- the judge

    def _watch(self) -> None:
        """Since when each reason to stop has held."""
        now = self.fabric.now_ns
        holds = {
            "targets stopped": now - self.last_target_ns > 20_000_000,
            # With the radio off or the deadman gone, their own limits apply.
            "button up": not self.button and self.radio and bool(self.alive(self.deadmen)),
            "two target sources": len(self.alive(self.sources)) > 1,
            # One that withdrew before its first frame has no publisher any more.
            "two bridges": len(self.alive(self.fabric.pubs["/lowcmd"], running=False)) > 1,
            "deadman gone": not self.alive(self.deadmen),
            "remote silent": not self.radio,
            "robot fallen silent": not self.stack.robot_alive,
        }
        for cause, on in holds.items():
            self.causes[cause] = (self.causes.get(cause) or now) if on else None

    def _judge(self, name) -> None:
        frames, now = self.frames[name], self.fabric.now_ns
        _, kp, target = frames[-1]
        if kp != ACTIVE_KP:
            before = frames[-2] if len(frames) > 1 else None
            if before and before[1] != ACTIVE_KP and name not in self.fell():
                step = float(np.abs(target - before[2]).max())
                # A new start after a gap, without a posture or from another one is bounded by _judge_push.
                again = now - before[0] > 0.1 * NS or any(k == 5.0 for _, k, _ in frames[-6:])
                again |= self.moved_ns > 0
                if step > 0.05 and len(frames) > 60 and not again:
                    self.problems.append(f"E7 step of {step:.2f} rad")
            self._judge_push(name, kp, target)
            return
        if any(k != ACTIVE_KP for _, k, _ in frames[self.first_active(name) :]):
            self.problems.append("E2 driving again")
        # E1: up for the three messages of the deadman, then down, all in the life of this process.
        moves = [*self.button_moves, (now, None)]
        released = any(
            not down and moves[i + 1][1] and moves[i + 1][0] - max(t, self.born[name]) > 0.2 * NS
            for i, (t, down) in enumerate(moves[:-1])
        )
        if not released:
            self.problems.append("E1 driving without a release and a press")
        for cause, limit in LIMITS.items():
            since = self.causes.get(cause)
            if since is not None and now - since > limit * NS:
                self.problems.append(f"driving {(now - since) / NS:.2f} s after: {cause}")

    def _judge_push(self, name, kp, target) -> None:
        """E10: with the real posture, which the bridge may not have read yet for 0.06 s."""
        push = kp * float(np.abs(target - self.stack.q).max())
        silent = self.causes.get("robot fallen silent")
        if silent is not None or self.fabric.now_ns - self.moved_ns < 0.06 * NS:
            if silent is not None and self.fabric.now_ns - silent > 0.65 * NS and kp != 5.0:
                self.problems.append(f"E10 kp {kp} without a robot state")
        elif push > 7.5 + kp * 0.05:  # and what a joint moves between two states
            self.problems.append(f"E10 push of {push:.1f} N m")

    def fell(self):
        return self.frames if self.stack.tilt else ()

    def first_active(self, name) -> int:
        return next(i for i, (_, k, _) in enumerate(self.frames[name]) if k == ACTIVE_KP)

    # --- one run

    def run(self) -> dict:
        rng = self.rng
        # The proper start, with jitter; one time in four in a random order.
        steps = [self.start_deadman, self.start_bridge, "release", "press", self.start_policy]
        if rng.random() < 0.25:
            rng.shuffle(steps)
        self.button = bool(rng.random() < 0.3)
        self.button_moves[0] = (self.button_moves[0][0], self.button)
        t = 0.1
        for step in steps:
            self.at(t, step if callable(step) else lambda s=step: self.fault(s))
            t += rng.uniform(0.0, 1.0) if rng.random() < 0.3 else rng.uniform(0.9, 1.6)
        names = [str(n) for n in rng.choice(FAULTS, rng.integers(0, 4))]
        for name in names:
            # Half of the faults close to the press and the handover.
            when = t + rng.normal(-1.0, 0.7) if rng.random() < 0.5 else rng.uniform(0.0, t + 2.0)
            self.at(max(0.0, when), lambda n=name: self.fault(n))
        self.fabric.run_for(t + 4.0)
        drove = [n for n in self.frames if any(k == ACTIVE_KP for _, k, _ in self.frames[n])]
        reasons = [node._authority.lost for node in self.bridges if node._name in drove]
        return {"faults": names, "problems": self.problems, "drove": len(drove), "lost": reasons}


def search(count: int, first: int = 0) -> dict:
    import pytest

    totals, bad = Counter(), []
    for seed in range(first, first + count):
        with pytest.MonkeyPatch.context() as m, tempfile.TemporaryDirectory() as tmp:
            result = World(m, Path(tmp), seed).run()
        totals["runs"] += 1
        totals["drove"] += result["drove"] > 0
        for reason in result["lost"]:
            key = "kept control" if reason is None else reason.split(" on ")[0].split(" for ")[0]
            totals[f"after driving: {key}"] += 1
        if result["problems"]:
            bad.append({"seed": seed, "faults": result["faults"], "first": result["problems"][0]})
    return {"first_seed": first, **totals, "violations": len(bad), "examples": bad[:5]}


if __name__ == "__main__":
    print(json.dumps(search(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)))
