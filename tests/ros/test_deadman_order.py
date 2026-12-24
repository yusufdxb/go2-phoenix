"""A release reaches the bridge on two topics, and no middleware orders them. ``pytest -m ros``.

The bridge as a real process, everything else by the observer: its robot reports every joint at 0,
its joint targets are at 0.1. So after a loss a target near 0.1 is the last one of the policy, and
one near 0 is the posture from before the run.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.ros

AT, LATER_S, DURATION = 1.0, 0.1, 4.0
ORDERS = {"stop first": ("estop", "button"), "release first": ("button", "estop")}


@pytest.mark.parametrize("mode", ["hold", "lower"])
@pytest.mark.parametrize("order", ORDERS)
def test_the_hold_starts_from_the_last_target(run, policy, order, mode) -> None:
    first, second = ORDERS[order]
    seen = run(
        {"bridge": ["lowcmd_bridge_node", "--config", policy[1], "--after-loss", mode]},
        inputs=["lowstate", "target", "estop", "button"],
        outputs=["lowcmd"],
        at=AT,
        duration=DURATION,
        offset=0.0,
        release=[first],
        during={"after": LATER_S, "release": [second]},
    )
    driven = [q for t, (kp, q) in seen["lowcmd"] if t < AT and kp == 25.0]
    held = [(kp, q) for t, (kp, q) in seen["lowcmd"] if AT + 0.4 < t < AT + 0.9]
    late = {round(kp) for t, (kp, _) in seen["lowcmd"] if t > AT + 1.5}
    print(
        f"driven at {driven[-1]:.3f}; then held at", sorted({(kp, round(q, 3)) for kp, q in held})
    )
    assert driven and all(q > 0.05 for q in driven)
    assert held and all(kp == 20.0 and q > 0.05 for kp, q in held)
    assert late == ({20} if mode == "hold" else late | {30})  # lower: the ramp to the ground
