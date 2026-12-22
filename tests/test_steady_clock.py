"""No safety timeout or control timer may depend on the wall clock."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from phoenix.sim2real.safety import deadman_should_estop, estop_is_active, sensor_is_stale
from phoenix.sim2real.steady_timer import SteadyTimer

SIM2REAL = Path(__file__).resolve().parents[1] / "src/phoenix/sim2real"
NOW = 10**12
#: Header stamps are the only use of the node clock.
STAMP = "now = self.get_clock().now().to_msg()"


@pytest.mark.parametrize("path", sorted(SIM2REAL.glob("*.py")), ids=lambda p: p.name)
def test_no_wall_clock_in_the_deploy_stack(path) -> None:
    wall = re.compile(r"get_clock\(|create_timer\(|time\.time(_ns)?\(|create_rate\(")
    lines = [line.strip() for line in path.read_text().splitlines()]
    assert [line for line in lines if wall.search(line) and line != STAMP] == []


def test_a_receipt_time_in_the_future_is_not_fresh() -> None:
    later = NOW + 30 * 10**9
    clock = {"now_ns": NOW, "timeout_s": 0.5}
    assert estop_is_active(last_msg_received_ns=later, latest_value=False, **clock)
    assert sensor_is_stale(last_msg_received_ns=later, **clock)
    assert deadman_should_estop(last_input_ns=later, button_held=True, **clock)
    for ns in (NOW, NOW - 4 * 10**8):
        assert not estop_is_active(last_msg_received_ns=ns, latest_value=False, **clock)
        assert not sensor_is_stale(last_msg_received_ns=ns, **clock)
        assert not deadman_should_estop(last_input_ns=ns, button_held=True, **clock)


def test_timer_paces_and_ends_with_the_node() -> None:
    class Guard:
        calls = 0
        destroyed = False

        def trigger(self):
            if self.destroyed:
                raise RuntimeError("destroyed")
            self.calls += 1

    class Node:
        def create_guard_condition(self, _callback):
            return guard

    guard = Guard()
    SteadyTimer(Node(), 0.01, lambda: None)
    time.sleep(0.3)
    assert 10 <= guard.calls <= 31
    guard.destroyed = True
    time.sleep(0.05)
    calls, guard.destroyed = guard.calls, False
    time.sleep(0.05)
    assert guard.calls == calls
