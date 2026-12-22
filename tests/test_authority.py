"""Who commands the joints, and what is sent when nobody may. docs/command_ownership.md

The bridge and the deadman node are the shipped classes in the simulated ROS of ros_fabric.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from phoenix.sim2real import authority
from phoenix.sim2real.authority import HELD, RELEASED, UNKNOWN, Authority, Response, operator_input

from .authority_world import World, search
from .ros_fabric import NS

TICK = NS // 50


# ------------------------------------------------------------------ one grant


def _inputs(a, values, now=0, step=NS // 10):
    for value in values:
        now += step
        a.on_input(value, now)
    return now


@pytest.mark.parametrize(
    "readings, pressed",
    [
        ([RELEASED] * 3 + [HELD], True),
        ([HELD] * 20, False),  # held all along
        ([UNKNOWN] * 5 + [HELD] * 5, False),  # a deadman node that has just started
        ([RELEASED] * 2 + [HELD], False),  # a glitch
        ([HELD, RELEASED, HELD, RELEASED, HELD, RELEASED, HELD], False),  # three glitches
        ([RELEASED] * 5 + [UNKNOWN, HELD], False),  # the remote was away in between
        ([RELEASED] * 3 + [HELD, UNKNOWN], False),
        ([RELEASED] * 3 + [HELD, RELEASED], False),
        ([RELEASED] * 2 + [HELD] + [RELEASED] * 3 + [HELD], True),
    ],
)
def test_only_a_release_and_a_press_that_were_read(readings, pressed) -> None:
    a = Authority(0.8)
    _inputs(a, readings)
    assert a.pressed == pressed
    a.grant()
    assert a.granted == pressed


def test_a_release_from_before_a_silence_does_not_count() -> None:
    a = Authority(0.8)
    now = _inputs(a, [RELEASED] * 5)
    a.on_input(HELD, now + NS)
    assert not a.pressed


def test_a_loss_is_final_and_keeps_its_reason() -> None:
    a = Authority(0.8)
    now = _inputs(a, [RELEASED] * 3 + [HELD])
    a.grant()
    assert a.lose("first") and not a.lose("second")
    _inputs(a, [RELEASED] * 5 + [HELD], now)
    a.grant()
    assert a.lost == "first" and not a.granted


def test_what_a_deadman_node_may_claim() -> None:
    assert operator_input(None, True, NS, 0.5, True) == UNKNOWN
    assert operator_input(0, False, NS, 0.5, True) == UNKNOWN
    assert operator_input(NS, True, NS, 0.5, False) == UNKNOWN
    assert operator_input(NS, True, NS, 0.5, True) == HELD
    assert operator_input(NS, False, NS, 0.5, True) == RELEASED


# ------------------------------------------------------- what the motors get


STANDING = np.array([0.0, 0.8, -1.5] * 4, dtype=np.float32)


def _respond(r, seconds, q, start=0, up=1.0, other=False):
    out = []
    for now in range(start, start + int(seconds * NS), TICK):
        out.append(r.command(now, q, now, up, other))
    return out, now + TICK


def test_before_any_target_the_first_posture_stays() -> None:
    r = Response(20.0, 1.0, 0.02)
    _respond(r, 0.1, STANDING)
    sagged, _ = _respond(r, 5.0, STANDING + 0.1)
    assert all(np.array_equal(t, STANDING) and (kp, kd) == (20.0, 1.0) for t, kp, kd in sagged)


def test_loss_keeps_the_last_target_then_lowers_the_robot() -> None:
    r = Response(20.0, 1.0, 0.02)
    last = STANDING + 0.15  # carries the robot: the joints stay 0.15 rad short of it
    r.lost(last, 0)
    out, _ = _respond(r, 5.0, STANDING, start=TICK)
    targets = np.array([t for t, _, _ in out])
    assert np.allclose(targets[:49], last)
    assert np.allclose(targets[-1], authority.FOLDED) and r.folded
    assert np.abs(np.diff(targets, axis=0)).max() < 0.05
    assert {kp for _, kp, _ in out} == {20.0, authority.RAMP_KP}


def test_never_without_stiffness() -> None:
    for up in (1.0, 0.0, -1.0, None):
        r = Response(20.0, 1.0, 0.02)
        r.lost(STANDING, 0)
        assert min(kp for _, kp, _ in _respond(r, 5.0, STANDING, start=TICK, up=up)[0]) > 0


def test_a_fallen_robot_is_neither_held_nor_folded() -> None:
    r = Response(20.0, 1.0, 0.02)
    r.lost(STANDING, 0)
    _, now = _respond(r, 0.5, STANDING, start=TICK)
    out, now = _respond(r, 0.5, STANDING + 0.3, now, up=0.2)
    again, _ = _respond(r, 0.5, STANDING - 0.3, now, up=1.0)  # stays so
    assert all(kp == authority.SOFT_KP for _, kp, _ in out + again)
    assert np.allclose(again[0][0], STANDING - 0.3)


def test_no_lowering_against_another_writer() -> None:
    r = Response(20.0, 1.0, 0.02)
    r.lost(STANDING, 0)
    out, now = _respond(r, 20.0, STANDING, start=TICK, other=True)
    assert all(np.allclose(t, STANDING) and kp == 20.0 for t, kp, _ in out)
    out, now = _respond(r, authority.ALONE_S - 0.1, STANDING, now)
    assert np.allclose(out[-1][0], STANDING)
    _respond(r, 5.0, STANDING, now)
    assert r.folded


def test_lowering_pauses_when_another_writer_appears() -> None:
    r = Response(20.0, 1.0, 0.02)
    r.lost(STANDING, 0)
    out, now = _respond(r, 2.0, STANDING, start=TICK)
    stopped, _ = _respond(r, 3.0, STANDING, now, other=True)
    assert np.allclose([t for t, _, _ in stopped], out[-1][0])


def test_a_robot_that_collapsed_while_the_bridge_was_frozen_is_not_kicked_up() -> None:
    r = Response(20.0, 1.0, 0.02)
    collapsed = np.array([0.0, 1.3, -2.6] * 4, dtype=np.float32)
    r.lost(STANDING, 3 * NS)
    # The first posture is from before the freeze, the next one is new.
    r.command(3 * NS, STANDING, NS, 1.0, False)
    out, _ = _respond(r, 5.0, collapsed, start=3 * NS + TICK)
    assert max(np.abs(t - collapsed).max() for t, _, _ in out) <= 0.176


def test_robot_is_lowered_also_when_its_state_is_gone() -> None:
    r = Response(20.0, 1.0, 0.02)
    r.lost(STANDING, NS)
    for now in range(NS, 6 * NS, TICK):
        r.command(now, STANDING, NS // 2, 1.0, False)
    assert r.folded


def test_a_pause_of_the_bridge_does_not_skip_part_of_the_ramp() -> None:
    r = Response(20.0, 1.0, 0.02)
    r.lost(STANDING, 0)
    out, now = _respond(r, 1.8, STANDING, start=TICK)
    late, _ = _respond(r, 0.1, STANDING, now + 2 * NS)
    assert np.abs(late[0][0] - out[-1][0]).max() < 0.05


# ------------------------------------------------ every cause in every state


@pytest.fixture
def world(monkeypatch, tmp_path):
    return World(monkeypatch, tmp_path, 0)


def _reach(world, state) -> str:
    """Deadman node, bridge, release, press, policy node: stop at ``state``."""
    world.start_deadman()
    world.fabric.run_for(0.7)
    world.start_bridge()
    world.fabric.run_for(1.5)
    if state != "waiting":
        world.move(True)
        world.fabric.run_for(0.4)
    if state in ("driving", "lowering", "folded"):
        world.start_policy()
        world.fabric.run_for(1.0)
        assert world.active()
    if state in ("lowering", "folded"):
        world.move(False)
        world.fabric.run_for(2.0 if state == "lowering" else 4.5)
        world.move(True)
    assert state in world.said()
    return world.bridges[0]


CAUSES = {
    "release": 0.3,
    "kill policy": 0.4,
    "freeze policy": 0.4,
    "swap policy": 1.0,
    "second policy": 1.0,
    "kill deadman": 1.0,
    "swap deadman": 1.0,
    "second deadman": 1.0,
    "freeze deadman": 1.0,
    "freeze bridge": 0.7,
    "second bridge": 1.0,
    "robot silent": 0.3,
    "radio off": 1.0,
    "stop bridge": 0.1,
}


@pytest.mark.parametrize("state", ["waiting", "granted", "driving", "lowering", "folded"])
@pytest.mark.parametrize("cause", CAUSES)
def test_loss_in_every_state(world, state, cause) -> None:
    """Whatever happens, held or not: the first bridge does not drive after it, and it either keeps
    sending or was the newcomer that withdrew."""
    bridge = _reach(world, state)
    world.outage_s = 0.7
    if "policy" in cause and not world.sources:
        world.start_policy()  # one that came too early, or right now
    since = world.fabric.now_ns
    world.fault(cause)
    world.fabric.run_for(6.0)
    late = [t for t in world.active(bridge) if t > since + CAUSES[cause] * NS]
    if state == "driving":
        assert not late and bridge._authority.lost
        # Pressing again does not help this process.
        world.move(False)
        world.fabric.run_for(1.0)
        world.move(True)
        world.fabric.run_for(1.0)
        assert not [t for t in world.active(bridge) if t > since + CAUSES[cause] * NS]
    elif state in ("lowering", "folded"):
        assert not [t for t in world.active(bridge) if t > since]
    assert not world.problems, world.problems[0]
    times = [t for t, _, _ in world.frames[bridge._name] if t > since]
    gaps = np.diff([since, *times]) / NS
    assert gaps.max() < (0.8 if cause == "freeze bridge" else 0.1)


def test_a_held_button_carries_nothing_into_a_new_bridge(world) -> None:
    _reach(world, "driving")
    world.fault("swap bridge")
    world.fabric.run_for(5.0)
    new = world.bridges[1]
    assert not world.active(new)


def test_targets_that_were_there_before_the_press_are_refused(world) -> None:
    bridge = _reach(world, "waiting")
    world.start_policy()
    world.fabric.run_for(0.5)
    for _ in range(2):
        world.move(True)
        world.fabric.run_for(1.0)
        assert not world.active(bridge) and "stop the policy node" in world.said()
        world.move(False)
        world.fabric.run_for(1.0)
    world.kill(world.sources)
    world.fabric.run_for(4.0)  # until the graph has forgotten it as well
    world.move(True)
    world.fabric.run_for(0.4)
    assert "granted" in world.said()


def test_a_deadman_node_restarted_under_a_held_button_grants_nothing(world) -> None:
    """Before the bridge starts, so that its new identity cannot be the reason."""
    world.start_deadman()
    world.move(True)
    world.fabric.run_for(1.0)
    world.start_bridge()
    world.fabric.run_for(3.0)
    assert "release the deadman" in world.said()


def test_a_short_dropout_of_the_remote_is_no_release(world) -> None:
    world.start_deadman()
    world.move(True)
    world.start_bridge()
    world.fabric.run_for(2.0)
    for seconds in (0.1, 0.3, 0.45, 0.6, 2.0):
        world.radio = False
        world.fabric.run_for(seconds)
        world.radio = True
        world.fabric.run_for(0.5)
        assert "release the deadman" in world.said() or "lost" in world.said()


def test_a_dropout_does_not_stretch_a_short_release(world) -> None:
    """The button is up for less than two readings, then the radio is away for a moment."""
    world.start_deadman()
    world.move(True)
    world.start_bridge()
    world.fabric.run_for(2.0)
    world.move(False)
    world.fabric.run_for(0.08)
    world.radio = False
    world.move(True)
    world.fabric.run_for(0.42)
    world.radio = True
    world.fabric.run_for(1.0)
    assert "release the deadman" in world.said()


def test_of_two_bridges_that_start_together_one_remains_at_most(world) -> None:
    world.start_deadman()
    world.fabric.run_for(1.0)
    world.start_bridge()
    world.fabric.run_for(0.1)
    world.start_bridge()
    world.fabric.run_for(3.0)
    world.move(True)
    world.start_policy()
    world.fabric.run_for(2.0)
    # The first to withdraw may be gone before the other one has seen it.
    assert not world.active() and sum(not b._withdrawn for b in world.bridges) <= 1


def test_operator_asks_to_stop_and_the_robot_is_lowered_first(world) -> None:
    bridge = _reach(world, "driving")
    bridge.request_stop()
    world.fabric.run_for(3.0)
    assert not bridge.finished
    world.fabric.run_for(1.0)
    assert bridge.finished
    assert np.allclose(world.frames[bridge._name][-1][2], authority.FOLDED)


def test_a_bridge_that_never_drove_stops_at_once(world) -> None:
    bridge = _reach(world, "granted")
    bridge.request_stop()
    assert bridge.finished


def test_random_orders_of_events() -> None:
    """The same search with 20000 sequences: docs/evidence/2026-12-22_command_ownership."""
    result = search(150)
    print(result)
    assert not result["violations"], result["examples"]
    assert result["drove"] > 50  # else it would say nothing
