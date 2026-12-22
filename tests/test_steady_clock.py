"""No safety timeout or control timer may depend on the wall clock."""

from __future__ import annotations

import re
import sys
import time
import types
from pathlib import Path

import pytest

from phoenix.sim2real.safety import deadman_should_estop, estop_is_active, sensor_is_stale
from phoenix.sim2real.steady_timer import SteadyTimer

SIM2REAL = Path(__file__).resolve().parents[1] / "src/phoenix/sim2real"
NOW = 10**12
#: The header stamp, and the one timer, which names the steady clock.
ALLOWED = {
    "now = self.get_clock().now().to_msg()",
    "self._timer = node.create_timer(period_s, callback, clock=steady)",
}


@pytest.mark.parametrize("path", sorted(SIM2REAL.glob("*.py")), ids=lambda p: p.name)
def test_no_wall_clock_in_the_deploy_stack(path) -> None:
    wall = re.compile(r"get_clock\(|create_timer\(|time\.time(_ns)?\(|create_rate\(")
    lines = [line.strip() for line in path.read_text().splitlines()]
    assert [line for line in lines if wall.search(line) and line not in ALLOWED] == []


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


class FakeNode:
    """Only what SteadyTimer asks of a node. Real nodes are covered by tests/ros."""

    def __init__(self) -> None:
        self.wakes = 0
        self.destroyed = False

    def create_timer(self, period_s, callback, clock):
        self.timer = (period_s, callback, clock)

    def create_guard_condition(self, callback):
        callback()  # does nothing: the tick belongs to the timer

        def trigger():
            if self.destroyed:
                raise RuntimeError("destroyed")
            self.wakes += 1

        return types.SimpleNamespace(trigger=trigger)


def test_the_tick_is_a_steady_timer_and_the_thread_only_wakes(monkeypatch) -> None:
    clock = types.ModuleType("rclpy.clock")
    clock.ClockType = types.SimpleNamespace(STEADY_TIME="steady")
    clock.Clock = lambda clock_type: clock_type
    monkeypatch.setitem(sys.modules, "rclpy", types.ModuleType("rclpy"))
    monkeypatch.setitem(sys.modules, "rclpy.clock", clock)
    node, ticks = FakeNode(), []
    timer = SteadyTimer(node, 0.01, lambda: ticks.append(1))
    assert node.timer[0] == 0.01 and node.timer[2] == "steady"
    time.sleep(0.3)
    assert 5 <= node.wakes <= 16 and not ticks
    node.destroyed = True
    timer._thread.join(timeout=1.0)
    assert not timer._thread.is_alive()
