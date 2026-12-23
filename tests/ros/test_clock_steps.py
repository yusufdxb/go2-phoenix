"""Single nodes while the wall clock steps, under both RMWs. Needs ROS 2: ``pytest -m ros``.

A 30 s step is what NTP does to a board that booted without a battery-backed clock. Each
node is alone with its inputs, because a message that arrives after the step wakes a
frozen executor and hides the stall. The bridge runs in dry mode.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.ros

AT = 1.0
DURATION = 4.0
BACK, FORWARD = -30.0, 30.0
#: Longest silence of an output that runs at 10 or 50 Hz.
MAX_GAP_S = 0.5
#: Time to notice a dead input: the longest timeout (0.8 s) and some scheduling.
NOTICED_S = 1.3
PASSIVE_KP, ACTIVE_KP = {20.0, 30.0}, 25.0  # hold, and the ramp to the ground
BRIDGE = {"bridge": ["lowcmd_bridge_node"]}
BRIDGE_INPUTS = ["lowstate", "target", "estop", "button"]
REMOTES = pytest.mark.parametrize(
    ("module", "source"), [("wireless_estop_node", "remote"), ("deadman_joy_node", "joy")]
)


def assert_no_gap(seen):
    times = [0.0, *(t for t, _ in seen), DURATION]
    gap, at = max((b - a, a) for a, b in zip(times, times[1:], strict=False))
    assert gap < MAX_GAP_S, f"silent for {gap:.2f} s from {at:.2f} s"


@pytest.mark.parametrize(
    "stop", [["target", "estop", "button"], BRIDGE_INPUTS], ids=["robot", "alone"]
)
def test_bridge_holds_when_its_inputs_die_as_the_clock_steps_back(run, stop) -> None:
    seen = run(
        BRIDGE,
        inputs=BRIDGE_INPUTS,
        outputs=["lowcmd"],
        at=AT,
        offset=BACK,
        duration=DURATION,
        stop=stop,
    )["lowcmd"]
    assert {kp for t, (kp, _) in seen if t < AT} == {ACTIVE_KP}
    assert_no_gap(seen)
    late = {kp for t, (kp, _) in seen if t > AT + NOTICED_S}
    # Without the robot state the joints have to get soft.
    assert late == {5.0} if "lowstate" in stop else late <= PASSIVE_KP


@pytest.mark.parametrize("offset", [BACK, FORWARD])
def test_bridge_stays_active_when_nothing_died(run, offset) -> None:
    seen = run(
        BRIDGE, inputs=BRIDGE_INPUTS, outputs=["lowcmd"], at=AT, offset=offset, duration=DURATION
    )["lowcmd"]
    assert_no_gap(seen)
    assert {kp for _, (kp, _) in seen} == {ACTIVE_KP}


@REMOTES
def test_deadman_reports_a_lost_remote_as_the_clock_steps_back(run, module, source) -> None:
    seen = run(
        {"deadman": [module]},
        inputs=[source],
        outputs=["estop"],
        at=AT,
        offset=BACK,
        duration=DURATION,
        stop=[source],
    )["estop"]
    assert not any(v for t, v in seen if t < AT)
    assert_no_gap(seen)
    assert all(v for t, v in seen if t > AT + NOTICED_S)


@REMOTES
def test_held_deadman_survives_a_step_forward(run, module, source) -> None:
    seen = run(
        {"deadman": [module]},
        inputs=[source],
        outputs=["estop"],
        at=AT,
        offset=FORWARD,
        duration=DURATION,
    )["estop"]
    assert_no_gap(seen)
    assert not any(v for _, v in seen)


def test_policy_node_keeps_its_rate_as_the_clock_steps_back(run, policy) -> None:
    seen = run(
        {"policy": ["ros2_policy_node", *policy]},
        inputs=["joints", "imu", "estop"],
        outputs=["target"],
        at=AT,
        offset=BACK,
        duration=DURATION,
    )["target"]
    assert_no_gap(seen)
