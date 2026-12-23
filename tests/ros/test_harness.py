"""The harness itself: a host that holds up a process must not decide a test. ``pytest -m ros``."""

from __future__ import annotations

from signal import SIGSTOP

import pytest

pytestmark = pytest.mark.ros

INPUTS = ["lowstate", "target", "estop", "button"]
SCENARIO = {"inputs": INPUTS, "outputs": ["lowcmd"], "at": 1.0, "offset": 0.0, "duration": 1.5}


@pytest.mark.parametrize("frozen_later", [False, True], ids=["alive", "frozen later"])
def test_a_pause_before_the_scenario_is_repeated_and_reported(run, tmp_path, frozen_later) -> None:
    """The bridge drives already then, loses control and still holds when the scenario begins."""
    marker = tmp_path / "paused"
    freeze = {"signals": [("bridge", SIGSTOP)], "resume_after": 0.3} if frozen_later else {}
    with pytest.warns(UserWarning, match="void run: the host held up {'bridge': \\['0\\."):
        seen = run(
            {"bridge": ["trap.py", "once", str(marker), "lowcmd_bridge_node"]}, **SCENARIO, **freeze
        )
    assert marker.exists()
    assert {kp for t, (kp, _) in seen["lowcmd"] if t < 1.0} == {25.0}


def test_a_held_up_observer_is_repeated_and_reported(run, tmp_path) -> None:
    marker = tmp_path / "held_up"
    with pytest.warns(UserWarning, match="void run: the host stalled the observer"):
        seen = run({"bridge": ["lowcmd_bridge_node"]}, hold_up=str(marker), **SCENARIO)
    assert marker.exists() and seen["lowcmd"]


def test_starts_that_fail_are_reported_and_end_the_test(run) -> None:
    """Without a deadman the bridge is never ready."""
    scenario = {**SCENARIO, "inputs": ["lowstate"], "patience": 2.0}
    with pytest.warns(UserWarning, match="void run: not ready") as said:
        with pytest.raises(pytest.fail.Exception, match="nothing was measured in 4 runs"):
            run({"bridge": ["lowcmd_bridge_node"]}, **scenario)
    assert sum("not ready" in str(w.message) for w in said) == 4
