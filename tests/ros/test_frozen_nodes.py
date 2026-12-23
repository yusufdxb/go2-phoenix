"""A node that was frozen must not take what queued up meanwhile for fresh. ``pytest -m ros``.

SIGSTOP stands for anything that keeps a process from running: a stalled host, swapping, a
debugger. While it lasts, messages wait in sockets and queues, and the clock goes on. Nobody
can stop the motors in that time; this is about the moment after.

One message is beyond any check inside the process: the one it was sending when it froze. It leaves
when the process wakes. ``freeze_window.py`` measures that; ``after_waking`` allows exactly it.
"""

from __future__ import annotations

from signal import SIGKILL, SIGSTOP, SIGUSR1

import pytest

pytestmark = pytest.mark.ros

AT = 1.0
FROZEN_S = 2.0
BACK = AT + FROZEN_S
DURATION = BACK + 2.0
ACTIVE = 25.0  # kp with control


def let_go(commands) -> bool:
    """Only hold and the ramp to the ground."""
    return bool(commands) and {kp for kp, _ in commands} <= {20.0, 30.0}


OTHERS = {
    "alive": {},
    "dead": {"signals": [("policy", SIGKILL), ("deadman", SIGKILL)]},
    "dying": {
        "during": {"after": 1.0, "signals": [("policy", SIGKILL), ("deadman", SIGKILL)]},
    },
    "released": {"during": {"after": 1.0, "release": ["remote"]}},
}


def timeline(seen, name):
    """What came out after the freeze, as [(first time, value, how often)]."""
    steps: list = []
    for t, value in seen[name]:
        value = tuple(round(v, 3) for v in value) if isinstance(value, list) else value
        if t < BACK - 0.05:
            continue
        if steps and steps[-1][1] == value:
            steps[-1][2] += 1
        else:
            steps.append([round(t - BACK, 3), value, 1])
    print(f"{name}, seconds after the freeze:", steps)
    return steps


def made_from(seen, value):
    """When the input was sent that this message was made from (observer.Feed.next)."""
    value = value[1] if isinstance(value, list) else value
    base = 0.1 if value > 0.05 else 0.0  # joint targets; the state bridge passes the mark on
    return min((abs(value - base - mark), t) for t, mark in seen["marks"])[1]


def after_waking(seen, name, frozen_s=FROZEN_S):
    """What came out after the freeze, without the one message that was already being sent.

    That may only be the very first one, and its content has to come from an input from before the
    freeze. A deadman node's yes or no carries no mark; there a freeze at a known point tells an old
    message from a new one (test_a_deadman_node_frozen_around_its_last_check). How long it takes says nothing: 56 ms have been measured on a loaded computer. A second
    one or one made from a later input stays in the result and fails the test."""
    woken = seen["woken"]
    after = [(t - woken, v) for t, v in seen[name] if t >= woken]
    before = [v for t, v in seen[name] if t < woken]
    old = bool(after and before and after[0][1] == before[-1])
    drives = after and name != "estop" and (name != "lowcmd" or after[0][1][0] == ACTIVE)
    if drives:
        source = made_from(seen, after[0][1])
        old = source < woken - frozen_s + 0.05
        print(f"{name}: first after {1000 * after[0][0]:.1f} ms, from the input at {source:.3f} s")
    print(f"{name}: {'one old message, then' if old else 'after waking'}", after[old:][:2], "...")
    return [v for _, v in after[old:]]


@pytest.mark.parametrize("others", OTHERS)
def test_bridge_never_drives_again_after_a_freeze(run, policy, others) -> None:
    scenario = dict(OTHERS[others])
    seen = run(
        {
            "deadman": ["wireless_estop_node"],
            "state": ["lowstate_bridge_node"],
            "policy": ["ros2_policy_node", *policy],
            "bridge": ["lowcmd_bridge_node", "--config", policy[1]],
        },
        inputs=["remote", "lowstate"],
        outputs=["lowcmd", "target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        lowstate_readers=2,
        ready_target=0.1,
        signals=[("bridge", SIGSTOP), *scenario.pop("signals", [])],
        resume_after=FROZEN_S,
        **scenario,
    )
    assert {kp for t, (kp, _) in seen["lowcmd"] if t < AT} == {ACTIVE}
    timeline(seen, "lowcmd")
    after = after_waking(seen, "lowcmd")
    assert after, "the bridge never came back"
    assert let_go(after)


@pytest.mark.parametrize("remote", ["alive", "dead", "dying", "released"])
@pytest.mark.parametrize(
    ("module", "source"), [("wireless_estop_node", "remote"), ("deadman_joy_node", "joy")]
)
def test_deadman_says_stop_after_a_freeze(run, module, source, remote) -> None:
    scenario = {
        "alive": {},
        "dead": {"stop": [source]},
        "dying": {"during": {"after": 1.0, "stop": [source]}},
        "released": {"during": {"after": 1.0, "release": [source]}},
    }[remote]
    seen = run(
        {"deadman": [module]},
        inputs=[source],
        outputs=["estop"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("deadman", SIGSTOP)],
        resume_after=FROZEN_S,
        **scenario,
    )
    assert not any(v for t, v in seen["estop"] if t < AT)
    timeline(seen, "estop")
    after = after_waking(seen, "estop")
    assert after, "the deadman never came back"
    assert all(after)


@pytest.mark.parametrize("sources", ["alive", "dead", "dying"])
def test_policy_sends_no_target_after_a_freeze(run, policy, sources) -> None:
    inputs = ["joints", "imu", "estop"]
    scenario = {
        "alive": {},
        "dead": {"stop": inputs},
        "dying": {"during": {"after": 1.0, "stop": inputs}},
    }[sources]
    seen = run(
        {"policy": ["ros2_policy_node", *policy]},
        inputs=inputs,
        outputs=["target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("policy", SIGSTOP)],
        resume_after=FROZEN_S,
        **scenario,
    )
    assert any(v == pytest.approx(0.1, abs=0.005) for t, v in seen["target"] if t < AT)
    timeline(seen, "target")
    assert after_waking(seen, "target") == []


@pytest.mark.parametrize("robot", ["alive", "dead"])
def test_state_bridge_does_not_pass_on_old_states_as_new(run, robot) -> None:
    seen = run(
        {"state": ["lowstate_bridge_node"]},
        inputs=["lowstate"],
        outputs=["joints", "imu"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("state", SIGSTOP)],
        resume_after=FROZEN_S,
        **({"stop": ["lowstate"]} if robot == "dead" else {}),
    )
    assert [t for t, _ in seen["joints"] if t < AT]
    timeline(seen, "joints")
    assert after_waking(seen, "joints") == []  # at most one old message on each topic
    assert after_waking(seen, "imu") == []


# ------------------------------------------------------- frozen at one exact moment

BRIDGE_ALONE = {"inputs": ["remote", "lowstate"], "lowstate_readers": 2, "ready_target": 0.1}


def _stack(policy, bridge):
    return {
        "deadman": ["wireless_estop_node"],
        "state": ["lowstate_bridge_node"],
        "policy": ["ros2_policy_node", *policy],
        "bridge": [*bridge, "--config", policy[1]],
    }


def test_bridge_frozen_inside_its_tick_latches(run, policy) -> None:
    """Between reading the clock and noting the tick. The sources die in the meantime. Shorter
    than the deadman timeout (0.8 s), so that only the node's own check can notice."""
    woken = AT + 0.5
    seen = run(
        _stack(policy, ["trap.py", "tick", "lowcmd_bridge_node"]),
        outputs=["lowcmd", "target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("bridge", SIGUSR1)],
        resume_after=0.5,
        during={"after": 0.3, "signals": [("policy", SIGKILL), ("deadman", SIGKILL)]},
        **BRIDGE_ALONE,
    )
    assert not [t for t, _ in seen["lowcmd"] if AT + 0.1 < t < woken - 0.05], "it never froze"
    after = [tuple(v) for t, v in seen["lowcmd"] if t > woken - 0.05]
    print("driven after waking for", sum(kp == ACTIVE for kp, _ in after) / 50, "s")
    assert let_go(after)


def test_bridge_that_starts_slowly_does_not_follow_the_dead(run, policy) -> None:
    """Targets and heartbeats already flow when the bridge starts, and wait for it."""
    seen = run(
        _stack(policy, ["trap.py", "start", "lowcmd_bridge_node"]),
        outputs=["lowcmd", "target"],
        ready_outputs=["target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("policy", SIGKILL), ("deadman", SIGKILL)],
        resume=["bridge"],
        resume_after=0.3,
        press=False,
        **BRIDGE_ALONE,
    )
    assert seen["lowcmd"], "the bridge never woke"
    print("driven for", sum(kp == ACTIVE for _, (kp, _) in seen["lowcmd"]) / 50, "s")
    assert let_go([v for _, v in seen["lowcmd"]])


@pytest.mark.parametrize(
    ("module", "source"), [("wireless_estop_node", "remote"), ("deadman_joy_node", "joy")]
)
def test_deadman_that_starts_slowly_does_not_say_held(run, module, source) -> None:
    seen = run(
        {"deadman": ["trap.py", "start", module]},
        inputs=[source],
        outputs=["estop"],
        ready_outputs=[],
        at=AT,
        offset=0.0,
        duration=DURATION,
        stop=[source],
        resume=["deadman"],
        resume_after=0.3,
    )["estop"]
    assert seen and all(value for _, value in seen)


def test_policy_that_starts_slowly_does_not_run_on_old_sensors(run, policy) -> None:
    inputs = ["joints", "imu", "estop"]
    seen = run(
        {"policy": ["trap.py", "start", "ros2_policy_node", *policy]},
        inputs=inputs,
        outputs=["target"],
        ready_outputs=[],
        at=AT,
        offset=0.0,
        duration=DURATION,
        stop=inputs,
        resume=["policy"],
        resume_after=0.3,
    )["target"]
    assert seen, "the policy node never woke"
    assert {value for _, value in seen} == {0.0}  # the network would ask for 0.1


def test_bridge_that_alone_loses_the_robot_state_latches(run, policy) -> None:
    """The policy node still gets its sensor data, so nobody else notices."""
    seen = run(
        {
            "deadman": ["wireless_estop_node"],
            "policy": ["ros2_policy_node", *policy],
            "bridge": ["lowcmd_bridge_node", "--config", policy[1]],
        },
        inputs=["remote", "joints", "imu", "lowstate"],
        outputs=["lowcmd", "target"],
        ready_target=0.1,
        at=AT,
        offset=0.0,
        duration=DURATION,
        stop=["lowstate"],
    )
    assert {kp for t, (kp, _) in seen["lowcmd"] if t < AT} == {ACTIVE}
    late = {tuple(v) for t, v in seen["lowcmd"] if t > AT + 0.5}
    assert late and {kp for kp, _ in late} <= {20.0, 5.0}  # hold, then soft without a robot state
    assert {kp for t, (kp, _) in seen["lowcmd"] if t > DURATION - 1.0} == {5.0}
    assert [v for t, v in seen["target"] if t > DURATION - 0.5], "the policy was to go on"


# ------------------------------------------------------------ the message on its way


@pytest.mark.parametrize(("point", "old"), [("compute", 0), ("send", 1)])
def test_a_bridge_frozen_around_its_last_check(run, policy, point, old) -> None:
    """Before the check nothing old gets out. After it, exactly the one message being sent."""
    seen = run(
        _stack(policy, ["trap.py", point, "lowcmd_bridge_node"]),
        outputs=["lowcmd", "target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("bridge", SIGUSR1)],
        resume_after=FROZEN_S,
        **BRIDGE_ALONE,
    )
    after = [tuple(v) for t, v in seen["lowcmd"] if t >= seen["woken"]]
    assert [kp for kp, _ in after].count(ACTIVE) == old
    assert let_go(after_waking(seen, "lowcmd"))


@pytest.mark.parametrize(
    ("point", "old"), [("begin", 0), ("noted", 0), ("compute", 0), ("send", 1)]
)
def test_a_policy_node_frozen_around_its_last_check(run, policy, point, old) -> None:
    seen = run(
        {"policy": ["trap.py", point, "ros2_policy_node", *policy]},
        inputs=["joints", "imu", "estop"],
        outputs=["target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("policy", SIGUSR1)],
        resume_after=FROZEN_S,
    )
    assert len([t for t, _ in seen["target"] if t >= seen["woken"]]) == old
    assert after_waking(seen, "target") == []


@pytest.mark.parametrize(("point", "old"), [("begin", 0), ("tick", 0), ("send", 1)])
@pytest.mark.parametrize(
    ("module", "source"), [("wireless_estop_node", "remote"), ("deadman_joy_node", "joy")]
)
def test_a_deadman_node_frozen_around_its_last_check(run, module, source, point, old) -> None:
    """The button is held all the time, so every "held" after waking looks the same. Frozen outside
    the call that sends it, there may be none."""
    seen = run(
        {"deadman": ["trap.py", point, module]},
        inputs=[source],
        outputs=["estop"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("deadman", SIGUSR1)],
        resume_after=FROZEN_S,
    )
    after = [stop for t, stop in seen["estop"] if t >= seen["woken"]]
    assert after[:old] == [False] * old and len(after) > old and all(after[old:])


def test_bridge_does_not_follow_the_old_target_of_a_policy_that_wakes(run, policy) -> None:
    """The policy node froze while sending. The bridge ran all the time and is in hold."""
    nodes = _stack(policy, ["lowcmd_bridge_node"])
    nodes["policy"] = ["trap.py", "send", *nodes["policy"]]
    seen = run(
        nodes,
        outputs=["lowcmd", "target"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("policy", SIGUSR1)],
        resume_after=FROZEN_S,
        **BRIDGE_ALONE,
    )
    assert len([v for t, v in seen["target"] if t >= seen["woken"]]) == 1  # it does arrive
    assert after_waking(seen, "target") == []
    after = [tuple(v) for t, v in seen["lowcmd"] if t > AT + 0.5]
    print("driven after the freeze for", sum(kp == ACTIVE for kp, _ in after) / 50, "s")
    assert let_go(after)


@pytest.mark.parametrize("stall_s", [0.17, 0.185, 0.2, 0.215])
def test_bridge_does_not_follow_a_policy_that_stalled_below_its_limit(run, policy, stall_s) -> None:
    """It wakes in the middle of sending, finds its sensors stale and aborts: the old target and
    then a default pose were two targets in a row, and the bridge drove for 0.2 s. A policy node
    that is still in control may go on, that is another matter (docs/DEVELOPMENT.md)."""
    nodes = _stack(policy, ["lowcmd_bridge_node"])
    nodes["policy"] = ["trap.py", "send", *nodes["policy"]]
    seen = run(
        nodes,
        outputs=["lowcmd", "target"],
        at=AT,
        offset=0.0,
        duration=AT + 2.0,
        signals=[("policy", SIGUSR1)],
        resume_after=stall_s + 0.02,  # the trap closes within one tick
        **BRIDGE_ALONE,
    )
    targets = [(round(t - seen["woken"], 3), v) for t, v in seen["target"] if t >= seen["woken"]]
    # From the last target before the stall on: the stall that the bridge saw, whatever the trap and
    # this process did in between. Its watchdog of 0.2 s, and 0.05 s for its tick and the way.
    last = max(t for t, _ in seen["target"] if t < seen["woken"])
    driven = [t for t, (kp, _) in seen["lowcmd"] if t > last + 0.25 and kp == ACTIVE]
    print(f"stalled for {seen['woken'] - last:.3f} s")
    print(len(targets), "targets:", targets[:3], "driven:", len(driven) / 50, "s")
    if len(targets) >= 10:
        pytest.skip("not measured: the policy node did not abort, it went on")
    assert len(targets) <= 1 and not driven
