"""The deploy stack as four real processes, with one failure at a time. ``pytest -m ros``.

Remote -> deadman node -> policy node and bridge; /lowstate -> state bridge -> policy node ->
bridge -> /lowcmd_dry. The observer plays the robot and the remote. This shows what the
software commands, not what a robot does with it.
"""

from __future__ import annotations

from signal import SIGHUP, SIGKILL, SIGSTOP, SIGTERM

import pytest

pytestmark = pytest.mark.ros

AT = 1.0
DURATION = 4.0
NO_STEP, BACK, FORWARD = 0.0, -30.0, 30.0
ACTIVE, PASSIVE = 25.0, {20.0, 30.0}  # kp with control; kp of hold and of the ramp to the ground
#: Time until hold: the bridge's command watchdog (0.2 s) or estop timeout (0.8 s, after the
#: deadman node's own 0.5 s), plus scheduling.
FAST_S, SLOW_S = 0.7, 1.8
MAX_GAP_S = 0.5


@pytest.fixture
def stack(run, policy):
    def go(at=AT, duration=DURATION, extra=None, outputs=("lowcmd", "target"), **scenario):
        nodes = {
            "deadman": ["wireless_estop_node"],
            "state": ["lowstate_bridge_node"],
            "policy": ["ros2_policy_node", *policy],
            "bridge": ["lowcmd_bridge_node", "--config", policy[1]],
            **(extra or {}),
        }
        return run(
            nodes,
            inputs=["remote", "lowstate"],
            outputs=list(outputs),
            at=at,
            duration=duration,
            lowstate_readers=2,  # state bridge and motor bridge
            ready_target=0.1,
            **scenario,
        )

    return go


def commands(seen, since, until=DURATION):
    """What the bridge sent in this time. Silence is a failure: the motors would keep the
    last command, and a hold that is never sent is no hold."""
    times = [since, *(t for t, _ in seen["lowcmd"] if since < t < until), until]
    gap, at = max((b - a, a) for a, b in zip(times, times[1:], strict=False))
    assert gap < MAX_GAP_S, f"the bridge was silent for {gap:.2f} s from {at:.2f} s"
    found = {(round(kp, 3), round(q, 3)): t for t, (kp, q) in seen["lowcmd"] if since < t < until}
    print("last seen:", {k: round(t, 2) for k, t in found.items()})
    return set(found)


def let_go(found) -> bool:
    return bool(found) and {kp for kp, _ in found} <= PASSIVE


def assert_active_before(seen):
    before = commands(seen, 0.0, AT)
    assert {kp for kp, _ in before} == {ACTIVE} and all(q > 0.05 for _, q in before), before


FAULTS = {
    "policy killed": ({"signals": [("policy", SIGKILL)]}, FAST_S),
    "policy frozen": ({"signals": [("policy", SIGSTOP)]}, FAST_S),
    "deadman killed": ({"signals": [("deadman", SIGKILL)]}, SLOW_S),
    "deadman frozen": ({"signals": [("deadman", SIGSTOP)]}, SLOW_S),
    "policy and deadman killed": (
        {"signals": [("policy", SIGKILL), ("deadman", SIGKILL)]},
        FAST_S,
    ),
    "state bridge killed": ({"signals": [("state", SIGKILL)]}, FAST_S),
    "button released": ({"release": ["remote"]}, FAST_S),
    "remote lost": ({"stop": ["remote"]}, SLOW_S),
}


@pytest.mark.parametrize("offset", [NO_STEP, BACK, FORWARD], ids=["no step", "back", "forward"])
@pytest.mark.parametrize("fault", FAULTS)
def test_failure_ends_in_hold(stack, fault, offset) -> None:
    scenario, limit = FAULTS[fault]
    seen = stack(offset=offset, **scenario)
    assert_active_before(seen)
    driven = max((t for t, (kp, _) in seen["lowcmd"] if kp == ACTIVE), default=AT) - AT
    print(f"driven on after {fault}: {driven:.2f} s")
    assert let_go(commands(seen, AT + limit))


@pytest.mark.parametrize("offset", [BACK, FORWARD], ids=["back", "forward"])
def test_healthy_stack_is_not_stopped_by_a_step(stack, offset) -> None:
    seen = stack(offset=offset)
    assert {kp for kp, _ in commands(seen, 0.0)} == {ACTIVE}


# ---------------------------------------------------------------- resuming


def test_frozen_deadman_that_comes_back_does_not_release_the_hold(stack) -> None:
    seen = stack(offset=NO_STEP, signals=[("deadman", SIGSTOP)], resume_after=1.5)
    assert let_go(commands(seen, AT + SLOW_S))


def test_release_during_a_frozen_bridge_is_obeyed_when_it_wakes(stack) -> None:
    seen = stack(
        offset=NO_STEP, signals=[("bridge", SIGSTOP)], resume_after=1.5, release=["remote"]
    )
    frozen = [t for t, _ in seen["lowcmd"] if AT + 0.1 < t < AT + 1.5]
    assert not frozen  # nothing in this stack can stop the motors while the bridge is frozen
    assert let_go(commands(seen, AT + 1.5 + 0.3))


def test_a_closed_terminal_does_not_silence_the_bridge(stack) -> None:
    """A dropped SSH session sends SIGHUP: control is lost, and the bridge goes on sending. Also
    after another one: that is not the second Ctrl-C."""
    second = {"after": 1.0, "signals": [("bridge", SIGHUP)]}
    seen = stack(offset=NO_STEP, signals=[("bridge", SIGHUP)], during=second)
    assert_active_before(seen)
    assert let_go(commands(seen, AT + FAST_S))


# ---------------------------------------------- duplicate writers and authority


def test_second_source_of_joint_targets_ends_in_hold(stack) -> None:
    seen = stack(offset=NO_STEP, add=["target"])
    assert_active_before(seen)
    assert let_go(commands(seen, AT + SLOW_S))


def test_joint_targets_cannot_outlive_a_released_deadman(stack) -> None:
    """The policy is dead, someone else publishes targets, and the button is released."""
    seen = stack(offset=BACK, add=["target"], release=["remote"], signals=[("policy", SIGKILL)])
    assert let_go(commands(seen, AT + FAST_S))


def test_second_heartbeat_cannot_stand_in_for_a_dead_deadman(stack) -> None:
    """scripts/estop_publisher.sh left running next to the real deadman."""
    seen = stack(offset=NO_STEP, add=["estop"], signals=[("deadman", SIGKILL)])
    assert_active_before(seen)
    assert let_go(commands(seen, AT + SLOW_S))


def test_replaced_policy_and_deadman_are_not_followed(stack) -> None:
    """Both leave cleanly and others take their place: there are never two at a time."""
    seen = stack(
        offset=NO_STEP,
        signals=[("policy", SIGTERM), ("deadman", SIGTERM)],
        add=["target", "estop"],
        add_after=0.5,
    )
    assert_active_before(seen)
    assert let_go(commands(seen, AT + 1.3))


def test_of_two_bridges_one_withdraws(run, policy) -> None:
    """Started together. Many more orders: authority_runs.py."""
    bridge = ["lowcmd_bridge_node", "--config", policy[1]]
    seen = run(
        {"bridge": bridge, "second": bridge},
        lowstate_readers=2,
        inputs=["lowstate", "target", "estop", "button"],
        outputs=["lowcmd"],
        at=AT,
        offset=NO_STEP,
        duration=DURATION,
    )
    assert len(seen["lowcmd"]) / DURATION < 60  # one of them sends 50 a second


# ------------------------------------------------------------- start order


@pytest.mark.parametrize("offset", [NO_STEP, BACK], ids=["no step", "back"])
def test_bridge_started_before_the_deadman_stays_in_hold(run, offset) -> None:
    seen = run(
        {"bridge": ["lowcmd_bridge_node"]},
        inputs=["lowstate", "target"],
        outputs=["lowcmd"],
        at=AT,
        offset=offset,
        duration=DURATION,
        add=["estop"],
        press=False,
    )
    assert let_go(commands(seen, 0.0))


def test_policy_without_an_imu_never_runs_and_gives_up(run, policy) -> None:
    """Only the default pose goes out, and after the first-message timeout nothing does, also
    when the clock steps back while the node waits."""
    seen = run(
        {
            "policy": [
                "ros2_policy_node",
                *policy,
                "--config",
                policy[1].replace("deploy", "impatient"),
            ]
        },
        inputs=["joints", "estop"],
        outputs=["target"],
        at=AT,
        offset=BACK,
        duration=9.0,
    )["target"]
    assert {v for _, v in seen} == {0.0}  # the network would ask for 0.1
    assert not [t for t, _ in seen if t > 7.0]
