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


def _target(world):
    data = [float(v) + 0.1 for v in world.stack.policy_arrays["q0"]]
    return world.stack.msg["Float64MultiArray"](data=data)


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


def _lowering() -> Response:
    return Response(20.0, 1.0, 0.02, "lower")


def _respond(r, seconds, q, start=0, up=1.0, other=False):
    """The posture is new in every tick. Returns the frames that went out, and the time."""
    out = []
    for now in range(start, start + int(seconds * NS), TICK):
        command = r.command(now, q, now, up, other)
        if command is not None:
            out.append(command)
    return out, now + TICK


def _lost(r, last=None, now=0) -> Response:
    r.drove(STANDING if last is None else last, now)
    r.lost(now)
    return r


def _push(command, q) -> float:
    """The most that a joint is pushed, in N m."""
    target, kp, _ = command
    return float(kp * np.abs(target - q).max())


def test_the_limits_are_these() -> None:
    """Written out, because a limit that is read from the code cannot catch a changed limit."""
    out, _ = _respond(_lost(_lowering()), 5.0, STANDING, start=TICK)
    assert {(kp, kd) for _, kp, kd in out} == {(20.0, 1.0), (30.0, 1.5)}
    side, _ = _respond(_lost(_lowering()), 0.1, STANDING, start=TICK, up=0.0)
    assert {(kp, kd) for _, kp, kd in side} == {(5.0, 2.0)}
    pushed, _ = _respond(_lost(_lowering()), 5.0, STANDING, start=TICK)
    assert max(_push(c, STANDING) for c in pushed) == pytest.approx(7.5, abs=1e-3)


def test_before_any_target_the_first_posture_stays() -> None:
    r = _lowering()
    _respond(r, 0.1, STANDING)
    sagged, _ = _respond(r, 5.0, STANDING + 0.1, start=5 * TICK)
    assert all(np.array_equal(t, STANDING) and (kp, kd) == (20.0, 1.0) for t, kp, kd in sagged)


def _follow(r, seconds, q, start):
    """A robot whose joints reach every target."""
    out = []
    for now in range(start, start + int(seconds * NS), TICK):
        command = r.command(now, q, now, 1.0, False)
        if command is not None:
            out.append(command)
            q = command[0].copy()
    return out, now + TICK


def test_loss_keeps_the_last_target_then_lowers_the_robot() -> None:
    last = STANDING + 0.15  # carries the robot: the joints stay 0.15 rad short of it
    r = _lost(_lowering(), last)
    first, now = _respond(r, 0.9, STANDING, start=TICK)
    out, _ = _follow(r, 5.0, STANDING + 0.15, now)
    targets = np.array([t for t, _, _ in first + out])
    assert np.allclose(targets[:45], last)
    assert np.allclose(targets[-1], authority.FOLDED) and r.folded
    assert np.abs(np.diff(targets, axis=0)).max() < 0.05


def test_hold_does_not_lower_and_never_ends_by_itself() -> None:
    r = _lost(Response(20.0, 1.0, 0.02, "hold"))
    out, _ = _respond(r, 30.0, STANDING, start=TICK)
    assert all(np.allclose(t, STANDING) and kp == 20.0 for t, kp, _ in out)
    assert not r.folded and r.phase == "holding"


def test_never_without_stiffness() -> None:
    for up in (1.0, 0.0, -1.0, None):
        r = _lost(_lowering())
        assert min(kp for _, kp, _ in _respond(r, 5.0, STANDING, start=TICK, up=up)[0]) > 0


def test_a_fallen_robot_is_neither_held_nor_folded() -> None:
    r = _lost(_lowering())
    _, now = _respond(r, 0.5, STANDING, start=TICK)
    out, now = _respond(r, 0.5, STANDING + 0.3, now, up=0.2)
    again, _ = _respond(r, 0.5, STANDING - 0.3, now, up=1.0)  # stays so
    assert all(kp == 5.0 for _, kp, _ in out + again)
    assert np.allclose(again[0][0], STANDING - 0.3)


def test_no_lowering_against_another_writer() -> None:
    r = _lost(_lowering())
    out, now = _respond(r, 20.0, STANDING, start=TICK, other=True)
    assert all(np.allclose(t, STANDING) and kp == 20.0 for t, kp, _ in out)
    out, now = _respond(r, authority.ALONE_S - 0.1, STANDING, now)
    assert np.allclose(out[-1][0], STANDING)
    _follow(r, 5.0, STANDING, now)
    assert r.folded


def test_lowering_pauses_when_another_writer_appears() -> None:
    r = _lost(_lowering())
    out, now = _follow(r, 2.0, STANDING, TICK)
    stopped, _ = _respond(r, 3.0, out[-1][0], now, other=True)
    assert np.allclose([t for t, _, _ in stopped], out[-1][0])


COLLAPSED = np.array([0.0, 1.3, -2.6] * 4, dtype=np.float32)


@pytest.mark.parametrize("gap_s", [0.12, 0.3, 0.5, 3.0])
@pytest.mark.parametrize("at_s", [0.0, 0.1, 0.5, 1.2, 1.8, 2.2, 2.9, 4.0])
@pytest.mark.parametrize("after_loss", ["hold", "lower"])
def test_a_robot_that_collapsed_during_a_gap_is_not_pushed(after_loss, at_s, gap_s) -> None:
    """In every phase, and the second gap as well as the first: the posture is read again. The first
    state in the queue can be from before the gap."""
    r = _lost(Response(20.0, 1.0, 0.02, after_loss))
    now, q = TICK, STANDING
    for after in (COLLAPSED, STANDING):
        if at_s:
            _, now = _respond(r, at_s, q, now)
        now += int(gap_s * NS)
        assert r.command(now, q, now - int(gap_s * NS), 1.0, False) is None
        q = after
        out, now = _respond(r, 0.1, q, now + TICK)
        assert out and max(_push(c, q) for c in out) < 6.0  # 0.175 rad at kp 30, then the ramp


@pytest.mark.parametrize("after_loss", ["hold", "lower"])
def test_a_posture_from_before_a_gap_is_used_after_five_ticks_and_within_the_limit(
    after_loss,
) -> None:
    r = _lost(Response(20.0, 1.0, 0.02, after_loss))
    _, now = _respond(r, 0.5, STANDING, TICK)
    seen, now = now, now + NS // 4
    out = [r.command(now + i * TICK, STANDING, seen, 1.0, False) for i in range(8)]
    assert out[:5] == [None] * 5 and None not in out[5:]
    assert max(_push(c, STANDING) for c in out[5:]) <= 7.5


@pytest.mark.parametrize("after_loss", ["hold", "lower"])
@pytest.mark.parametrize("q", [COLLAPSED, STANDING - 0.6, STANDING + 0.6], ids=str)
def test_no_joint_is_pushed_hard_whatever_the_robot_does(after_loss, q) -> None:
    """Blocked, collapsed or moved by hand, without any gap, in every phase."""
    r = _lost(Response(20.0, 1.0, 0.02, after_loss))
    now = TICK
    for _ in range(12):
        calm, now = _respond(r, 0.3, STANDING, now)
        moved, now = _respond(r, 0.1, q, now)
        assert max(_push(c, STANDING) for c in calm) < 7.51
        assert max(_push(c, q) for c in moved) < 7.51


def test_the_same_before_the_first_target() -> None:
    r = _lowering()
    _, now = _respond(r, 1.0, STANDING)
    out, now = _respond(r, 1.0, COLLAPSED, now)
    assert max(_push(c, COLLAPSED) for c in out) < 7.51
    out, _ = _respond(r, 1.0, COLLAPSED, now + NS)  # a gap: it stays where it is then
    assert np.allclose(out[-1][0], COLLAPSED)


@pytest.mark.parametrize("after_loss", ["hold", "lower"])
def test_without_the_robot_state_the_joints_get_soft(after_loss) -> None:
    """Nobody sees then what a joint pushes against: at most 5 N m per rad."""
    r = _lost(Response(20.0, 1.0, 0.02, after_loss))
    _, now = _respond(r, 0.8, STANDING, TICK)
    seen, out = now, []
    for now in range(seen, seen + 5 * NS, TICK):
        out.append((now - seen, r.command(now, STANDING, seen, 1.0, False)))
    assert {c[1] for age, c in out if age > 0.5 * NS} == {5.0}
    assert max(_push(c, STANDING) for age, c in out if age <= 0.5 * NS) <= 7.5
    assert not r.folded  # nobody has seen it
    back, _ = _respond(r, 0.3, COLLAPSED, now + TICK)
    assert max(_push(c, COLLAPSED) for c in back) < 7.51 and back[-1][1] >= 20.0


def test_a_blocked_robot_is_not_reported_as_down() -> None:
    r = _lost(_lowering())
    _respond(r, 8.0, STANDING, TICK)
    assert not r.folded and "NOT DOWN" in r.phase


def test_after_a_gap_the_ramp_starts_again_from_where_the_robot_is() -> None:
    r = _lost(_lowering())
    out, now = _follow(r, 1.8, STANDING, TICK)
    here = out[-1][0]
    late, _ = _follow(r, 1.0, here, now + 2 * NS)
    targets = np.array([here, *(t for t, _, _ in late)])
    assert np.abs(np.diff(targets, axis=0)).max() < 0.05


# ------------------------------------------------ every cause in every state


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World(monkeypatch, tmp_path, 0)
    w.after_loss = "lower"
    return w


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


def test_a_release_that_only_the_input_topic_shows_ends_control(world) -> None:
    bridge = _reach(world, "driving")
    world.fabric.subs["/phoenix/estop"].clear()
    since = world.fabric.now_ns
    bridge._last_estop_ns = since + 60 * NS  # the heartbeat stays fresh and says "held"
    world.move(False)
    world.fabric.run_for(1.0)
    assert bridge._authority.lost == "the deadman was released"
    assert not [t for t in world.active(bridge) if t > since + 0.3 * NS]


@pytest.mark.parametrize(
    ("quaternion", "fallen"),
    [
        ([1.0, 0.0, 0.0, 0.0], False),
        ([0.7071, 0.7071, 0.0, 0.0], True),  # on its side
        ([0.7071, 0.0, 0.7071, 0.0], True),  # nose down
        ([0.0, 0.0, 0.0, 1.0], False),  # turned around, w x y z
        ([0.8870, 0.4617, 0.0, 0.0], False),  # 55 degrees
        ([0.8434, 0.0, 0.5373, 0.0], True),  # 65 degrees
        ([0.0, 0.0, 0.0, 0.0], False),  # no reading
    ],
)
def test_which_way_is_up(world, quaternion, fallen) -> None:
    bridge = _reach(world, "driving")
    msg = world.stack.msg["LowState"]()
    msg.imu_state.quaternion = quaternion
    world.fabric.subs["/lowstate"].clear()
    world.move(False)
    for _ in range(20):
        bridge._on_lowstate(msg)
        world.fabric.run_for(0.02)
    assert bridge._response.fallen == fallen


@pytest.mark.parametrize("what", ["deadman", "robot"])
def test_what_is_missing_before_the_grant_is_refused_and_not_final(world, what) -> None:
    """The deadman node or /lowstate comes late, or goes away for a while."""
    if what == "robot":
        world.start_deadman()
    world.start_bridge()
    world.fabric.run_for(3.0)
    if what == "robot":
        world.stack.robot_alive = False
        world.fabric.run_for(0.5)
        world.move(True)
        world.fabric.run_for(1.0)
        assert "stale /lowstate; then release" in world.said()
        world.stack.robot_alive = True
        world.fabric.run_for(1.0)
        world.move(False)
    else:
        assert "no deadman publisher; then release" in world.said()
        world.start_deadman()
    world.fabric.run_for(1.5)
    assert "press the deadman" in world.said()
    world.move(True)
    world.fabric.run_for(0.5)
    assert "granted" in world.said()
    # From here on the same is final.
    world.stack.robot_alive = False
    world.fabric.run_for(0.5)
    world.stack.robot_alive = True
    world.fabric.run_for(0.5)
    assert "lost" in world.said()


def test_targets_that_come_too_slowly_are_named(world) -> None:
    bridge = _reach(world, "granted")
    topic = world.stack.cfg["topics"]["joint_command"]
    world.fabric.pubs[topic].append("slow")
    for _ in range(5):
        world.fabric.publish(topic, _target(world))
        world.fabric.run_for(0.15)
    assert "apart and are not followed" in world.said() and not world.active(bridge)


def test_live_needs_an_explicit_choice(world, capsys) -> None:
    module = world.stack.modules["lowcmd_bridge_node"]
    with pytest.raises(SystemExit):
        module._parse_args(["--live"])
    assert "--after-loss hold|lower" in capsys.readouterr().err
    assert module._parse_args([]).after_loss == "hold"
    assert module._parse_args(["--live", "--after-loss", "lower"]).after_loss == "lower"


@pytest.mark.parametrize("pause_s", [0.11, 0.13, 0.15, 0.17])
def test_no_target_around_the_old_posture_after_a_pause_while_driving(world, pause_s) -> None:
    """Shorter than the watchdog: control stays, and the joints are elsewhere on waking."""
    bridge = _reach(world, "driving")
    pushes: list[float] = []
    world.fabric.subs["/lowcmd"].append(
        (
            "probe",
            lambda m: pushes.append(
                max(c.kp * abs(c.q - q) for c, q in zip(m.motor_cmd, world.stack.q, strict=False))
            ),
        )
    )
    world.fabric.freeze(bridge._name)
    world.fabric.run_for(pause_s / 2)
    world._collapse()
    world.fabric.run_for(pause_s / 2)
    bridge._tick()  # the timer comes before the messages that waited
    world.fabric.wake(bridge._name)
    world.fabric.run_for(0.08)
    assert pushes and max(pushes) < 25.0 * 0.175 + 1.0  # and what a joint moves in a tick


@pytest.mark.parametrize("stall_s", [0.12, 0.15, 0.17, 0.19])
def test_one_old_target_does_not_prolong_the_drive(world, stall_s) -> None:
    """A policy node stalls while sending, for less than the watchdog, gets that target out when it
    wakes and aborts."""
    bridge = _reach(world, "driving")
    world.kill(world.sources)
    last = world.last_target_ns
    world.fabric.run_until(last + int(stall_s * NS))
    world.fabric.publish(world.stack.cfg["topics"]["joint_command"], _target(world))
    world.fabric.run_for(0.5)
    assert max(world.active(bridge)) <= last + 0.22 * NS and bridge._authority.lost


def test_a_policy_that_goes_on_after_a_short_stall_keeps_control(world) -> None:
    bridge = _reach(world, "driving")
    world.fabric.freeze(world.sources[0].name)
    world.fabric.run_for(0.12)
    world.fabric.wake(world.sources[0].name)
    world.fabric.run_for(1.0)
    assert bridge._authority.granted and max(world.active(bridge)) > world.fabric.now_ns - 0.05 * NS


@pytest.mark.parametrize("driving", [True, False], ids=["driving", "after a loss"])
@pytest.mark.parametrize("ticks_between", [1, 2])
@pytest.mark.parametrize("second_s", [0.11, 0.13, 0.15])
def test_a_second_pause_during_the_wait_starts_it_again(driving, ticks_between, second_s) -> None:
    """The posture that arrives between two pauses is old after the second one."""
    r = _lowering()
    r.drove(STANDING, 0)
    if not driving:
        r.lost(0)

    def goes_out(now, q, q_ns) -> bool:
        if driving:
            return not r.must_wait(now, q_ns)
        return r.command(now, q, q_ns, 1.0, False) is not None

    first = now = int(0.13 * NS)
    for i in range(ticks_between):
        now = first + i * TICK
        assert not goes_out(now, STANDING, 0)
    arrived = now + TICK // 2  # after the first pause, and right before the second one
    now += int(second_s * NS)
    assert not goes_out(now, STANDING, arrived)
    assert goes_out(now + 2 * TICK, COLLAPSED, now + TICK)


def test_a_frame_that_is_late_is_not_sent(world, monkeypatch) -> None:
    """Frozen between reading the posture and sending, for less than the watchdog, after a loss."""
    bridge = _reach(world, "lowering")
    module = world.stack.modules["lowcmd_bridge_node"]

    def slow_crc(_raw):
        world.fabric.now_ns += int(0.15 * NS)
        return 1

    before = len(world.frames[bridge._name])
    with monkeypatch.context() as m:
        m.setattr(module, "compute_crc", slow_crc)
        bridge._tick()
    assert len(world.frames[bridge._name]) == before


def test_random_orders_of_events() -> None:
    """The same search with 20000 sequences: docs/evidence/2026-12-22_command_ownership."""
    result = search(150)
    print(result)
    assert not result["violations"], result["examples"]
    assert result["drove"] > 50  # else it would say nothing


def test_without_robot_state_the_last_target_stays(monkeypatch, tmp_path) -> None:
    """/lowstate stops while the policy drives. From 0.5 s on the joints are soft, but the target must not go
    back to the posture that the bridge held before the run, as it did: the robot may have lain then.
    """
    from .ros_fabric import NS, Stack

    s = Stack(monkeypatch, tmp_path)
    s.fabric.run_for(4.0)
    assert s.states[-1] == "driving"
    sent, publish = [], s.bridge._publish

    def spy(now_ns, target, kp, kd):  # noqa: ANN001, ANN202
        sent.append((now_ns, np.array(target), kp))
        publish(now_ns, target, kp, kd)

    s.bridge._publish = spy
    s.robot_alive, t0 = False, s.fabric.now_ns
    s.fabric.run_for(1.1)  # lowering begins 1 s after the loss
    assert s.states[-1].startswith("lost") and sent[-1][0] > t0 + 1.05 * NS
    after = [(q, kp) for _, q, kp in sent if kp != 25.0]
    assert {kp for _, kp in after} == {20.0, 5.0}
    for q, _ in after:
        np.testing.assert_allclose(q, s.bridge._last_target_unitree, atol=1e-6)


@pytest.mark.parametrize("mode", ["hold", "lower"])
@pytest.mark.parametrize("first", ["stop", "release", "release only"])
def test_the_order_of_the_two_deadman_messages_does_not_matter(
    monkeypatch, tmp_path, mode, first
) -> None:
    """A release comes on two topics, and nothing orders them. If the bridge read /phoenix/deadman_input
    before the stop on /phoenix/estop, the hold went back to the posture from before the run, and
    ``lower`` never lowered.
    """
    from .ros_fabric import Stack

    s = Stack(monkeypatch, tmp_path, after_loss=mode)
    s.fabric.run_for(4.0)
    assert s.states[-1] == "driving"
    s.deadman_alive, last = False, s.bridge._last_target_unitree.copy()
    stop = ("/phoenix/estop", s.msg["Bool"](data=True))
    release = ("/phoenix/deadman_input", s.msg["UInt8"](data=1))
    order = {"stop": [stop, release], "release": [release, stop], "release only": [release]}
    for topic, msg in order[first]:
        s.fabric.publish(topic, msg)
    s.fabric.run_for(0.1)
    np.testing.assert_allclose(s.target, last, atol=0.05)
    s.fabric.run_for(4.0)
    assert ("folded" if mode == "lower" else "holding") in s.states[-1]


@pytest.mark.parametrize("mode", ["hold", "lower"])
def test_the_response_needs_no_posture_from_before(mode) -> None:
    from phoenix.sim2real.authority import Response

    q, ms = np.array([0, 0.8, -1.5] * 4, np.float32), 1_000_000
    r = Response(20.0, 1.0, 0.02, mode)
    r.drove(q + 0.1, 180 * ms)
    r.lost(200 * ms)
    for k in range(200):
        c = r.command((200 + 20 * k) * ms, q, 0, 1.0, False)
        assert c is None or (np.all(np.isfinite(c[0])) and c[1] > 0)
