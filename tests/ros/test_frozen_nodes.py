"""A node that was frozen must not take what queued up meanwhile for fresh. ``pytest -m ros``.

SIGSTOP stands for anything that keeps a process from running: a stalled host, swapping, a
debugger. While it lasts, messages wait in sockets and queues, and the clock goes on. Nobody
can stop the motors in that time; this is about the moment after.
"""

from __future__ import annotations

from signal import SIGKILL, SIGSTOP, SIGUSR1

import pytest

pytestmark = pytest.mark.ros

AT = 1.0
FROZEN_S = 2.0
BACK = AT + FROZEN_S
DURATION = BACK + 2.0
HOLD, ACTIVE = (20.0, 0.0), 25.0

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
    after = timeline(seen, "lowcmd")
    assert after, "the bridge never came back"
    assert {value for _, value, _ in after} == {HOLD}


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
    after = timeline(seen, "estop")
    assert after, "the deadman never came back"
    assert all(value for _, value, _ in after)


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
    assert any(v == pytest.approx(0.1) for t, v in seen["target"] if t < AT)
    assert timeline(seen, "target") == []


@pytest.mark.parametrize("robot", ["alive", "dead"])
def test_state_bridge_does_not_pass_on_old_states_as_new(run, robot) -> None:
    seen = run(
        {"state": ["lowstate_bridge_node"]},
        inputs=["lowstate"],
        outputs=["joints"],
        at=AT,
        offset=0.0,
        duration=DURATION,
        signals=[("state", SIGSTOP)],
        resume_after=FROZEN_S,
        **({"stop": ["lowstate"]} if robot == "dead" else {}),
    )
    assert [t for t, _ in seen["joints"] if t < AT]
    assert timeline(seen, "joints") == []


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
    assert after and set(after) == {HOLD}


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
        expect_startup_latch=True,
        **BRIDGE_ALONE,
    )
    assert seen["lowcmd"], "the bridge never woke"
    print("driven for", sum(kp == ACTIVE for _, (kp, _) in seen["lowcmd"]) / 50, "s")
    assert {tuple(v) for _, v in seen["lowcmd"]} == {HOLD}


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
    assert late == {HOLD}
    assert [v for t, v in seen["target"] if t > DURATION - 0.5], "the policy was to go on"
