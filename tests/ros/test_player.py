"""The recording sequence on the real deploy stack, with the bridge in dry mode.

Policy node, bridges, deadman node and player are the shipped programs in their own
processes; the policy network is a constant. ``pytest -m ros``.
"""

from __future__ import annotations

import json
from signal import SIGKILL, SIGSTOP, SIGTERM

import pytest

pytestmark = pytest.mark.ros

AT = 1.0  # after the first walk has reached 0.2 m/s
DURATION = 3.5
BACK = -30.0


@pytest.fixture
def play(run, policy, tmp_path):
    def go(offset=0.0, signals=(), **scenario):
        def clean():
            for old in tmp_path.iterdir():
                old.unlink()

        config, onnx = policy[1], policy[3]
        log = tmp_path / "log.parquet"
        nodes = {
            "deadman": ["wireless_estop_node"],
            "state": ["lowstate_bridge_node"],
            "policy": ["ros2_policy_node", *policy, "--log-parquet", str(log)],
            "bridge": ["lowcmd_bridge_node", "--config", config],
            "player": ["play.py", onnx, config, str(tmp_path / "log.run.json"), str(tmp_path)],
        }
        return run(
            nodes,
            signals=signals,
            inputs=["remote", "lowstate"],
            outputs=["lowcmd", "cmd"],
            at=AT,
            offset=offset,
            duration=DURATION,
            lowstate_readers=3,
            wait_for_motion=True,
            ready_target=0.1,
            prepare=clean,
            **scenario,
        )

    return go


def speeds(seen, since, until=DURATION):
    return [vx for t, (vx, _) in seen["cmd"] if since < t < until]


def test_player_keeps_walking_through_a_step_back(play) -> None:
    seen = play(offset=BACK)
    times = [t for t, _ in seen["cmd"]]
    assert max(b - a for a, b in zip(times, times[1:], strict=False)) < 0.4
    assert max(speeds(seen, AT, AT + 1.0)) == pytest.approx(0.3)
    # Active to the end: nothing has latched. A stall of the host may cause a short hold.
    assert seen["lowcmd"][-1][1][0] == 25.0


def test_teleop_stops_player_and_robot(play, tmp_path) -> None:
    seen = play(add=["teleop"], may_exit=["player"])  # it stops and leaves
    # Only teleop (0.4) and the player's zeros are left on the topic.
    assert all(vx == 0.0 or vx == pytest.approx(0.4) for vx in speeds(seen, AT + 0.8))
    assert {tuple(v) for t, v in seen["lowcmd"] if t > AT + 1.3} == {(20.0, 0.0)}
    commands = [json.loads(x) for x in (tmp_path / "record.jsonl").read_text().splitlines()]
    assert commands[-1]["record"] == "command" or commands[-1]["outcome"] != "complete"


@pytest.mark.parametrize("number", [SIGTERM, SIGKILL], ids=["SIGTERM", "SIGKILL"])
def test_a_killed_player_stops_the_walk(play, tmp_path, number) -> None:
    seen = play(signals=[("player", number)])
    assert not any(speeds(seen, AT + 0.3))
    if number == SIGTERM:
        last = json.loads((tmp_path / "record.jsonl").read_text().splitlines()[-1])
        assert last["outcome"] == "interrupted"


def test_a_frozen_player_does_not_walk_on(play, tmp_path) -> None:
    seen = play(signals=[("player", SIGSTOP)], resume_after=1.0)
    assert not any(speeds(seen, AT + 0.95))
    rows = [json.loads(x) for x in (tmp_path / "record.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows if r["record"] == "command"][-1] == "abort"
    # Every reading is as old as the freeze, and its own stall counts too.
    assert rows[-1].get("outcome") in ("estop_stale", "runner_stalled")
