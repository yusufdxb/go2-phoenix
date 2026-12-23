"""A message that waited while the node was frozen must not count as fresh.

The callbacks are called here in the worst order, queued messages before the tick, because
nothing may depend on what the executor serves first. ``tests/ros/test_frozen_nodes.py`` does
the same to real processes with SIGSTOP.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from phoenix.sim2real import liveness
from phoenix.sim2real.command_sequence import load_sequence
from phoenix.sim2real.liveness import SETTLE_S, DeepQueue, NodeLiveness

from .ros_fabric import NS, SEQUENCE, Obj, Stack

TICK = NS // 50

SIM2REAL = Path(__file__).resolve().parents[1] / "src/phoenix/sim2real"
SAFETY_NODES = {
    "lowcmd_bridge_node.py",
    "ros2_policy_node.py",
    "deadman_joy_node.py",
    "wireless_estop_node.py",
    "lowstate_bridge_node.py",
    "command_sequence_node.py",
}


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    s.fabric.run_for(2.0)
    return s


def _estop(stack, value=False):
    msg = stack.msg["Bool"]()
    msg.data = value
    return msg


def _target(stack):
    msg = stack.msg["Float64MultiArray"]()
    msg.data = [float(v) + 0.1 for v in stack.policy_arrays["q0"]]
    return msg


# --------------------------------------------------------------- the measure itself


def _settled(fabric, limit_s=0.2) -> NodeLiveness:
    live = NodeLiveness(limit_s)
    for _ in range(30):
        fabric.now_ns += TICK
        live.tick()
    assert live.usable()
    return live


def test_away_for_longer_than_the_limit_is_final(stack) -> None:
    fabric = stack.fabric
    live = _settled(fabric)
    fabric.now_ns += round(0.2 * NS)
    assert live.running()
    fabric.now_ns += 1
    assert not live.running() and live.away_s == pytest.approx(0.2)
    for _ in range(100):
        fabric.now_ns += TICK
        assert not live.tick() and not live.running() and not live.usable()


def test_freeze_between_reading_the_clock_and_noting_the_tick(stack, monkeypatch) -> None:
    """Frozen right after any one reading of the clock: noticed at the next check at the latest."""
    fabric = stack.fabric
    live = _settled(fabric)
    fabric.now_ns += TICK

    def read_then_freeze():
        now = fabric.now_ns
        fabric.now_ns += 2 * NS
        return now

    with monkeypatch.context() as m:
        m.setattr(liveness, "time", Obj(monotonic_ns=read_then_freeze))
        live.tick()
    assert not live.running()


@pytest.mark.parametrize("late_s", [0.05, 0.3, 5.0])
def test_nothing_is_used_until_the_node_has_ticked_steadily(stack, late_s) -> None:
    fabric, live = stack.fabric, NodeLiveness(0.2)
    created = fabric.now_ns
    assert not live.usable() and live.arrival_ns() == created
    fabric.now_ns += round(late_s * NS)
    assert live.tick() and not live.usable()  # a slow start is not an error
    first = fabric.now_ns
    while not live.usable():
        fabric.now_ns += TICK
        live.tick()
    assert (fabric.now_ns - (created if late_s <= 0.2 else first)) / NS >= SETTLE_S - 0.05
    assert fabric.now_ns - first <= (SETTLE_S + 0.05) * NS


def test_a_node_that_cannot_settle_says_why(stack) -> None:
    fabric, live = stack.fabric, NodeLiveness(0.2)
    start, said = fabric.now_ns + round(0.25 * NS), []
    for _ in range(40):  # 10 s of ticks 0.25 s apart: never settled
        fabric.now_ns += round(0.25 * NS)
        live.tick()
        if text := live.why_not_settled():
            said.append(((fabric.now_ns - start) / NS, text))
    assert live.settled_ns is None and not live.usable() and live.running()
    assert [t for t, _ in said] == [3.0, 6.0, 9.0]
    assert "13 pauses longer than 0.20 s so far, the longest 0.25 s" in said[0][1]


def test_every_pause_of_a_settled_node_is_logged(stack, caplog) -> None:
    """tests/ros/conftest.py repeats a run in which the host caused one."""
    fabric = stack.fabric
    live = _settled(fabric)
    for pause_s in (0.05, 0.09, 0.12, 0.19):
        fabric.now_ns += round(pause_s * NS)
        live.tick()
    said = [r.getMessage() for r in caplog.records if "paused" in r.getMessage()]
    assert [t.split(" until")[0][-7:] for t in said] == ["0.120 s", "0.190 s"]
    assert said[1].endswith(f"until {fabric.now_ns / 1e9:.3f}")


def test_a_normal_or_slow_start_says_nothing(stack) -> None:
    fabric, live = stack.fabric, NodeLiveness(0.2)
    fabric.now_ns += 8 * NS
    for _ in range(500):
        fabric.now_ns += TICK
        live.tick()
        assert live.why_not_settled() is None
    assert live.usable()


@pytest.mark.parametrize("name", ["bridge", "policy", "deadman", "remote", "state"])
def test_every_node_logs_why_it_does_not_settle(monkeypatch, tmp_path, name, caplog) -> None:
    stack = Stack(monkeypatch, tmp_path)
    modules, said = stack.modules, []
    node, tick = {
        "bridge": lambda: _new_bridge(stack),
        "policy": lambda: (stack.policy, stack.policy._control_step),
        "deadman": lambda: _with(modules["deadman_joy_node"].DeadmanNode(4, 0.2, 10.0, "/e")),
        "remote": lambda: _with(
            modules["wireless_estop_node"].WirelessEstopNode(2, 0.2, 10.0, "/e")
        ),
        "state": lambda: _with(modules["lowstate_bridge_node"].LowStateBridge()),
    }[name]()
    quiet = lambda *_: None  # noqa: E731
    node.get_logger = lambda: Obj(info=quiet, error=quiet, warn=said.append)
    for _ in range(16):
        stack.fabric.now_ns += round(0.25 * NS)
        tick()
    said += [r.getMessage() for r in caplog.records]
    assert sum("pauses longer than 0.20 s" in text for text in said) == 1


def _with(node):
    return node, node._note_tick


def _new_bridge(stack, *args):
    module = stack.modules["lowcmd_bridge_node"]
    argv = ["--config", str(stack.config_path), *args]
    bridge = module.LowCmdBridge(module._build_config(module._parse_args(argv)))
    return bridge, bridge._tick


def test_a_message_is_as_old_as_it_can_be(stack) -> None:
    fabric = stack.fabric
    live = _settled(fabric)
    before = fabric.now_ns  # the tick before the last: the message may have waited since then
    fabric.now_ns += TICK
    live.tick()
    fabric.now_ns += TICK // 2
    assert live.arrival_ns() == before


@pytest.mark.parametrize("stall_s", [0.02, 0.1, 0.19])
def test_a_backlog_never_looks_newer_than_it_is(stack, stall_s) -> None:
    """One queued "held" per tick, with a stall below the limit before every tick."""
    fabric = stack.fabric
    live = _settled(fabric)
    queue = DeepQueue(live)
    for _ in range(3):
        fabric.now_ns += TICK
        live.tick()
    died = fabric.now_ns  # ten messages wait from here on, and the source is gone
    for _ in range(10):
        fabric.now_ns += round(stall_s * NS)
        assert live.tick()
        assert queue.arrival_ns() <= died


def test_a_running_deadman_stays_fresh(stack) -> None:
    fabric = stack.fabric
    live = _settled(fabric)
    queue, worst = DeepQueue(live), 0
    for i in range(500):
        fabric.now_ns += TICK
        live.tick()
        if i % 5 == 0:  # 10 Hz
            worst = max(worst, fabric.now_ns - queue.arrival_ns())
    assert worst <= 3 * TICK


@pytest.mark.parametrize("name", sorted(SAFETY_NODES))
def test_no_node_stamps_a_message_with_the_time_of_its_callback(name) -> None:
    """Receipt for safety is NodeLiveness.arrival_ns(). ``_rx_ns`` is for the log only."""
    text = (SIM2REAL / name).read_text()
    assert "NodeLiveness(" in text and text.index("NodeLiveness(") < text.index(
        "create_subscription("
    )
    callbacks = re.findall(r"    def _on_\w+\(.*?(?=\n    def |\Z)", text, flags=re.S)
    assert callbacks
    for body in callbacks:
        lines = [x for x in body.splitlines() if "time." in x and "_rx_ns" not in x]
        assert lines == [], name


# ------------------------------------------------------------------------- bridge


@pytest.mark.parametrize("first", ["target", "estop", "tick"])
def test_bridge_latches_whatever_it_serves_first(stack, first) -> None:
    bridge = stack.bridge
    assert bridge._authority.granted
    stack.fabric.now_ns += 2 * NS
    calls = {
        "target": lambda: bridge._on_cmd(_target(stack)),
        "estop": lambda: bridge._on_estop(_estop(stack)),
        "tick": bridge._tick,
    }
    calls.pop(first)()
    assert bridge._authority.lost
    for call in calls.values():
        call()
    since = stack.fabric.now_ns
    stack.fabric.run_for(1.0)
    assert not stack.driven(since) and stack.gains[-1][0] > since


def test_bridge_does_not_send_a_target_it_prepared_before_a_freeze(stack, monkeypatch) -> None:
    """Frozen between reading the target and publishing it."""
    module, bridge = stack.modules["lowcmd_bridge_node"], stack.bridge

    def frozen_crc(_raw):
        stack.fabric.now_ns += 2 * NS
        return 1

    monkeypatch.setattr(module, "compute_crc", frozen_crc)
    before = len(stack.lowcmd)
    bridge._tick()
    assert len(stack.lowcmd) == before and bridge._authority.lost


def _frozen_bridge(stack) -> tuple[list, np.ndarray]:
    """The bridge after 2 s, alone with its next ticks. Returns what it sends, and the old posture."""
    sent: list = []
    stack.fabric.subs["/lowcmd"].append(
        ("probe", lambda m: sent.append([m.motor_cmd[i].q for i in range(12)]))
    )
    before = stack.bridge._last_measured_unitree.copy()
    stack.fabric.now_ns += 2 * NS
    return sent, before


def test_the_first_hold_after_a_freeze_uses_the_present_posture(stack) -> None:
    sent, before = _frozen_bridge(stack)
    stack.bridge._tick()
    old, new = stack.msg["LowState"](), stack.msg["LowState"]()
    for i in range(12):
        old.motor_state[i].q, new.motor_state[i].q = float(before[i]), float(before[i]) + 0.5
    stack.bridge._on_lowstate(old)  # it had waited in the queue
    stack.fabric.now_ns += TICK
    stack.bridge._tick()
    assert sent == []
    stack.bridge._on_lowstate(new)
    stack.fabric.now_ns += TICK
    stack.bridge._tick()
    # The last target, which was near the old posture, clipped around the present one.
    assert len(sent) == 1 and np.allclose(sent[0], before + 0.5 - 0.175, atol=0.18)
    assert np.abs(sent[0] - before - 0.5).max() < 0.176 < np.abs(sent[0] - before).max()


def test_without_a_robot_state_the_hold_comes_after_five_ticks(stack) -> None:
    sent, before = _frozen_bridge(stack)
    for tick in range(8):
        stack.bridge._tick()
        assert len(sent) == max(0, tick - 4)
        stack.fabric.now_ns += TICK
    assert np.abs(np.array(sent) - before).max() < 0.176


def test_a_short_stall_ages_what_queued_up_meanwhile(stack) -> None:
    """Shorter than the limit: control stays, but the target is not taken for new either."""
    bridge = stack.bridge
    stack.fabric.dead.add("phoenix_policy_node")
    bridge._tick()
    ticked = stack.fabric.now_ns
    stack.fabric.now_ns += round(0.15 * NS)
    bridge._on_cmd(_target(stack))
    assert bridge._authority.granted and bridge._last_cmd_time_ns <= ticked


def test_old_targets_of_a_policy_that_wakes_are_not_followed(monkeypatch, tmp_path) -> None:
    """After the press. A stalled policy node gets up to two old targets out, then nothing."""
    stack = Stack(monkeypatch, tmp_path, policy_starts=False)
    fabric, bridge = stack.fabric, stack.bridge
    topic = stack.cfg["topics"]["joint_command"]
    fabric.pubs[topic].append("source")
    for burst in (1, 2, stack.modules["lowcmd_bridge_node"].STEADY_TARGETS - 1):
        since = fabric.now_ns
        for _ in range(burst):
            fabric.publish(topic, _target(stack))
            fabric.run_for(0.02)
        fabric.run_for(0.5)
        assert bridge._authority.granted and not stack.driven(since)
    since = fabric.now_ns
    fabric.every(50, lambda: fabric.publish(topic, _target(stack)), "source")
    fabric.run_for(0.2)
    assert stack.driven(since)


@pytest.mark.parametrize("stall_s", [0.05, 0.12, 0.16, 0.19])
@pytest.mark.parametrize("who", ["phoenix_policy_node", "phoenix_lowcmd_bridge"])
def test_control_never_returns_by_itself_after_a_stall(monkeypatch, tmp_path, who, stall_s) -> None:
    """Whatever the length of the stall: either the bridge never let go, or it never drives again."""
    lost = 0
    for phase in range(0, 20, 2):
        (tmp_path / str(phase)).mkdir()
        with monkeypatch.context() as m:
            stack = Stack(m, tmp_path / str(phase))
            stack.fabric.run_for(2.0 + phase / 1000)
            assert stack.gains[-1][1] == 25.0
            start = len(stack.gains)
            stack.fabric.paused.add(who)
            stack.fabric.run_for(stall_s)
            stack.fabric.paused.clear()
            stack.fabric.run_for(1.0)
            driving = [kp == 25.0 for _, kp in stack.gains[start:]]
            assert driving == sorted(driving, reverse=True)
            assert driving[-1] == (stack.bridge._authority.lost is None)
            lost += not driving[-1]
    print(who, stall_s, "lost:", lost, "of 10")
    assert lost == 0 if stall_s < 0.1 else True


def test_bridge_uses_the_shorter_of_its_two_timeouts(stack) -> None:
    bridge, _ = _new_bridge(stack, "--watchdog-s", "0.4", "--estop-timeout-s", "0.15")
    stack.fabric.run_for(1.0)
    stack.fabric.now_ns += round(0.16 * NS)
    assert not bridge._still_running()


def test_bridge_latches_when_it_alone_loses_the_robot_state(stack) -> None:
    subscribers = stack.fabric.subs["/lowstate"]
    subscribers[:] = [s for s in subscribers if s[0] != "phoenix_lowcmd_bridge"]
    stack.fabric.run_for(0.15)
    assert stack.bridge._authority.granted
    stack.fabric.run_for(0.15)
    assert stack.bridge._authority.lost and not stack.policy._estopped


@pytest.mark.parametrize("name", ["wireless_estop_node", "deadman_joy_node"])
def test_deadman_rate_is_one_the_listeners_can_follow(stack, name) -> None:
    module = stack.modules[name]
    assert module._parse_args(["--rate", "25"]).rate == 25.0
    for rate in ("26", "0", "nan"):
        with pytest.raises(SystemExit):
            module._parse_args(["--rate", rate])


# ------------------------------------------------------------------ other nodes


@pytest.mark.parametrize("first", ["imu", "estop", "tick"])
def test_policy_latches_and_sends_nothing(stack, first) -> None:
    policy, sent = stack.policy, []
    topic = stack.cfg["topics"]["joint_command"]
    stack.fabric.subs[topic].append(("probe", sent.append))
    stack.fabric.now_ns += 2 * NS
    calls = {
        "imu": lambda: policy._on_imu(policy._latest_imu),
        "estop": lambda: policy._on_estop(_estop(stack)),
        "tick": policy._control_step,
    }
    calls.pop(first)()
    assert policy._abort_reason == "node_frozen"
    stack.fabric.run_for(1.0)
    assert sent == []


def test_policy_that_aborts_after_a_freeze_sends_no_default_pose(stack) -> None:
    """Frozen after the check at the start of the step: every sensor then looks stale."""
    policy, sent = stack.policy, []
    stack.fabric.subs[stack.cfg["topics"]["joint_command"]].append(("probe", sent.append))
    check, calls = policy._still_running, []

    def check_then_freeze():
        running = check()
        if not calls:
            stack.fabric.now_ns += 2 * NS
        calls.append(running)
        return running

    policy._still_running = check_then_freeze
    policy._control_step()
    assert calls[0] and policy._estopped and sent == []


@pytest.mark.parametrize("pause_s", [0.11, 0.15, 0.17])
def test_policy_decides_nothing_on_sensors_from_before_a_pause(stack, pause_s) -> None:
    """Below its limit: the node goes on, but not with what it had read before."""
    sent: list = []
    topic = stack.cfg["topics"]["joint_command"]
    stack.fabric.subs[topic].append(("probe", sent.append))
    stack.fabric.now_ns += round(pause_s * NS)
    stack.policy._control_step()
    assert not sent and not stack.policy._estopped
    stack.fabric.run_for(0.2)
    assert sent and not stack.policy._estopped


def test_policy_does_not_send_a_target_it_computed_before_a_freeze(stack) -> None:
    policy, sent = stack.policy, []
    run = policy.session.run

    def frozen_run(*args):
        stack.fabric.now_ns += 2 * NS
        return run(*args)

    policy.session.run = frozen_run
    stack.fabric.subs[stack.cfg["topics"]["joint_command"]].append(("probe", sent.append))
    policy._control_step()
    assert sent == [] and policy._abort_reason == "node_frozen"


@pytest.mark.parametrize("name", ["wireless_estop_node", "deadman_joy_node"])
def test_deadman_says_stop_for_good(stack, name) -> None:
    module, fabric = stack.modules[name], stack.fabric
    if name == "wireless_estop_node":
        node, kind, topic = (
            module.WirelessEstopNode(2, 0.5, 10.0, "/e"),
            "WirelessController",
            "/wirelesscontroller",
        )
    else:
        node, kind, topic = module.DeadmanNode(4, 0.5, 10.0, "/e"), "Joy", "/joy"
    said = []
    fabric.subs["/e"].append(("probe", lambda m: said.append(m.data)))
    fabric.every(50, lambda: fabric.publish(topic, stack.msg[kind]()), "remote")
    fabric.run_for(2.0)
    assert all(said[:3]) and not any(said[-5:])
    fabric.now_ns += 2 * NS
    said.clear()
    fabric.publish(topic, stack.msg[kind]())  # queued, says "held", served first
    node._tick()
    fabric.run_for(2.0)  # and the remote goes on saying "held"
    assert len(said) > 10 and all(said)


def test_state_bridge_falls_silent(stack) -> None:
    passed = []
    stack.fabric.subs["/joint_states"].append(("probe", passed.append))
    stack.fabric.now_ns += 2 * NS
    stack._lowstate()
    stack.fabric.run_for(0.5)
    assert passed == []


def test_player_sends_zero_if_frozen_while_preparing_a_command(stack) -> None:
    runner = stack.start_sequence(load_sequence(SEQUENCE))
    stack.run_to(runner, 7.0)
    node, step = stack.runner_node, runner.step

    def frozen_step(now, health):
        command = step(now, health)
        stack.fabric.now_ns += NS
        return command

    runner.step = frozen_step
    before = len(stack.sent)
    node.tick()
    assert [v for _, v in stack.sent[before:]] == [(0.0, 0.0, 0.0)]
    assert runner.outcome == "runner_stalled"


# ------------------------------------------------------------------- policy aborts


ABORTS = {
    "sensor stale": lambda s: setattr(s, "robot_alive", False),
    "deadman lost": lambda s: setattr(s, "deadman_alive", False),
    "released": lambda s: setattr(s, "deadman_held", False),
    "attitude": lambda s: setattr(s, "tilt", 1.2),
    "second /cmd_vel": lambda s: s.fabric.pubs["/cmd_vel"].extend(["one", "two"]),
    "not a number": lambda s: s.q.__setitem__(0, float("nan")),
    "runtime": lambda s: setattr(s.policy, "max_runtime", 0.0),
    "shutdown": lambda s: (s.policy.shutdown(), s.fabric.dead.add("phoenix_policy_node")),
}


@pytest.mark.parametrize("why", ABORTS)
def test_an_abort_sends_no_target(stack, why) -> None:
    """Not even one: after an old target from a stall it would be the second in a row."""
    sent = []
    topic = stack.cfg["topics"]["joint_command"]
    default = [float(v) for v in stack.policy.default_q]
    stack.fabric.subs[topic].append(("probe", lambda m: sent.append(list(m.data))))
    ABORTS[why](stack)
    stack.fabric.run_for(2.0)
    assert stack.policy._estopped or why == "shutdown"
    assert not any(target == default for target in sent)
    stopped = len(sent)
    stack.fabric.run_for(1.0)
    assert len(sent) == stopped
