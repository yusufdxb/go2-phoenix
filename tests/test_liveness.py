"""A message that waited while the node was frozen must not count as fresh.

The callbacks are called here in the worst order, queued messages before the tick, because
nothing may depend on what the executor serves first. ``tests/ros/test_frozen_nodes.py`` does
the same to real processes with SIGSTOP.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phoenix.sim2real.command_sequence import load_sequence
from phoenix.sim2real.liveness import NodeLiveness

from .ros_fabric import NS, SEQUENCE, Stack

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


def test_away_for_longer_than_the_limit_is_final(stack) -> None:
    fabric, live = stack.fabric, NodeLiveness(0.2)
    assert live.running() and live.arrival_ns() == fabric.now_ns  # before the first tick
    assert live.tick()
    ticked = fabric.now_ns
    fabric.now_ns += round(0.2 * NS)
    assert live.running() and live.arrival_ns() == ticked  # as old as it can be
    fabric.now_ns += 1
    assert not live.running() and live.away_s == pytest.approx(0.2)
    assert not live.tick()
    fabric.now_ns += NS // 100
    assert not live.running() and not live.tick()


@pytest.mark.parametrize("name", sorted(SAFETY_NODES))
def test_no_node_stamps_a_message_with_the_time_of_its_callback(name) -> None:
    """Receipt for safety is NodeLiveness.arrival_ns(). ``_rx_ns`` is for the log only."""
    text = (SIM2REAL / name).read_text()
    assert "NodeLiveness(" in text
    callbacks = re.findall(r"    def _on_\w+\(.*?(?=\n    def |\Z)", text, flags=re.S)
    assert callbacks
    for body in callbacks:
        lines = [x for x in body.splitlines() if "time." in x and "_rx_ns" not in x]
        assert lines == [], name


# ------------------------------------------------------------------------- bridge


@pytest.mark.parametrize("first", ["target", "estop", "tick"])
def test_bridge_latches_whatever_it_serves_first(stack, first) -> None:
    bridge = stack.bridge
    assert not bridge._estop_latched
    stack.fabric.now_ns += 2 * NS
    calls = {
        "target": lambda: bridge._on_cmd(_target(stack)),
        "estop": lambda: bridge._on_estop(_estop(stack)),
        "tick": bridge._tick,
    }
    calls.pop(first)()
    assert bridge._estop_latched
    for call in calls.values():
        call()
    before = len(stack.lowcmd)
    stack.fabric.run_for(1.0)
    assert max(d for _, d in stack.lowcmd[before:]) < 0.02


def test_bridge_does_not_send_a_target_it_prepared_before_a_freeze(stack, monkeypatch) -> None:
    """Frozen between reading the target and publishing it."""
    module, bridge = stack.modules["lowcmd_bridge_node"], stack.bridge

    def frozen_crc(_raw):
        stack.fabric.now_ns += 2 * NS
        return 1

    monkeypatch.setattr(module, "compute_crc", frozen_crc)
    before = len(stack.lowcmd)
    bridge._tick()
    assert len(stack.lowcmd) == before and bridge._estop_latched


def test_a_short_stall_ages_what_queued_up_meanwhile(stack) -> None:
    """Shorter than the limit: no latch, but the target is not taken for new either."""
    bridge = stack.bridge
    stack.fabric.dead.add("phoenix_policy_node")
    bridge._tick()
    ticked = stack.fabric.now_ns
    stack.fabric.now_ns += round(0.15 * NS)
    bridge._on_cmd(_target(stack))
    assert not bridge._estop_latched and bridge._last_cmd_time_ns == ticked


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
    fabric.run_for(1.0)
    assert not any(said[-5:])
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
