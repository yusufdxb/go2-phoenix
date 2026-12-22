"""The Stage 1 sequence through the shipped nodes, and the ways it must stop."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import subprocess
import sys
import time

import numpy as np
import pytest

from phoenix.sim2real import command_sequence as cs
from phoenix.sim2real.command_sequence import (
    Authorization,
    Health,
    Limits,
    SequenceRunner,
    load_sequence,
    static_problems,
)

from .ros_fabric import MOTORS, NS, REPO, SEQUENCE, Stack

WARM = (30.0,) * 12
GOOD = Health(False, 0.05, 0.005, 0.02, 80.0, WARM, 1.0, 0)
SEQ = load_sequence(SEQUENCE)


# ----------------------------------------------------------------- the file


def test_sequence_is_the_registered_one() -> None:
    assert cs.REGISTERED_SEQUENCES[SEQ.name] == SEQ.sha256
    assert SEQ.duration_s == 60.0
    assert {r.mode for r in SEQ.rows} == set(cs.MODES)


def test_sequence_stays_in_the_envelope_at_every_tick() -> None:
    env = cs.VALIDATED_ENVELOPES[SEQ.policy_onnx_sha256]
    c = np.array([SEQ.command_at(i / 1000)[:3] for i in range(60_500)])
    assert c[:, 0].min() >= 0 and c[:, 0].max() == pytest.approx(env.max_vx)
    assert not c[:, 1].any()
    assert c[:, 2].min() >= 0 and c[:, 2].max() == pytest.approx(env.max_wz)
    assert not np.any((c[:, 0] != 0) & (c[:, 2] != 0))
    rate = np.abs(np.diff(c, axis=0)).max(0) * 1000
    assert rate[0] <= env.max_accel + 1e-6 and rate[2] <= env.max_yaw_accel + 1e-6
    assert not c[54_500:].any() and not c[:5_000].any()


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("5.6,0.3,", "5.6,0.5,", "outside"),
        ("9.0,0.3,0.0", "9.0,0.3,0.1", "lateral"),
        ("12.5,0.0,0.0,0.5", "12.5,0.0,0.0,-0.5", "outside"),
        ("12.5,0.0,0.0,0.5", "12.5,0.2,0.0,0.5", "together"),
        ("5.6,0.3", "5.2,0.3", "faster"),
        ("9.0,0.3", "9.5,0.3", "faster"),
        ("9.6,0.0,0.0,0.0,stand", "11.0,0.0,0.0,0.0,stand", "longest validated"),
        ("5.0,0.0,0.0,0.0,start", "5.0,0.0,0.0,0.0,stand", "mode"),
        ("60.0,0.0", "60.0,0.1", "end at a zero"),
        ("18.4,0.2", "18.4,nan", "non-finite"),
        ("18.4,0.2", "17.0,0.2", "do not increase"),
        ("6d36796f", "00000000", "no validated envelope"),
    ],
)
def test_edited_sequences_are_refused(tmp_path, old, new, why) -> None:
    text = SEQUENCE.read_text()
    assert old in text
    path = tmp_path / "s.csv"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=why):
        load_sequence(path)


def test_footprint() -> None:
    exact = cs.path_box(SEQ, cs.Tracking())
    measured = cs.path_box(SEQ, cs.MEASURED_TRACKING)
    planned = cs.planned_box(SEQ)
    floor = cs.required_floor(SEQ)
    # Under-turning opens the path: exact tracking is not the worst case.
    assert measured.length > exact.length
    for b in (exact, measured):
        assert planned.x_min <= b.x_min and b.x_max <= planned.x_max
        assert planned.y_min <= b.y_min and b.y_max <= planned.y_max
    assert (round(floor.length, 1), round(floor.width, 1)) == (6.9, 5.5)


def test_published_numbers_are_regenerated() -> None:
    path = REPO / "docs/evidence/2026-12-21_phm_stage1/sequence.json"
    assert json.loads(path.read_text()) == cs.describe(SEQ)


def test_comparison_is_regenerated_and_describes_the_committed_sequence() -> None:
    path = REPO / "docs/evidence/2026-12-21_phm_stage1/footprints.json"
    script = [sys.executable, str(REPO / "scripts/compare_stage1_sequences.py")]
    out = subprocess.run(script, capture_output=True, text=True, check=True).stdout
    assert out == path.read_text()
    row = json.loads(out)["candidates"]["phm_stage1_v1"]
    floor = cs.describe(SEQ)["required_clear_floor_m"]
    assert row["floor_m"] == [floor["length"], floor["width"]]


def test_the_smaller_draft_is_valid_but_cannot_be_played() -> None:
    draft = load_sequence(REPO / "configs/sequences/phm_stage1_small_draft.csv")
    assert any("not registered" in p for p in _static(seq=draft))


# ---------------------------------------------------------------- the refusals


def _static(seq=SEQ, **change):
    floor = cs.required_floor(SEQ)
    kw = {
        "auth": Authorization(
            "Y", "2027-01-12", "Y", floor.x_max, -floor.x_min, floor.y_max, -floor.y_min
        ),
        "today": "2027-01-12",
        "identity": {
            "boot_id": "b",
            "policy_onnx_sha256": SEQ.policy_onnx_sha256,
            "started_mono_ns": 0,
            "max_runtime_s": 120.0,
            "config_sha256": "c",
        },
        "preflight": {
            "result": "pass",
            "mock": False,
            "boot_id": "b",
            "t_mono_ns": 0,
            "deploy_cfg_sha256": "c",
        },
        "config_sha256": "c",
        "boot_id": "b",
        "now_ns": 10 * NS,
    }
    for key, value in change.items():
        if isinstance(value, dict):
            value = {**kw[key], **value}
        elif key == "auth":
            value = dataclasses.replace(kw["auth"], **dict([value]))
        kw[key] = value
    return static_problems(seq, **kw)


def test_all_static_checks_can_pass() -> None:
    assert _static() == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"auth": ("authorized_by", " ")}, "authorization"),
        ({"auth": ("authorized_on", "2027-01-11")}, "authorization"),
        ({"auth": ("remote_holder", "")}, "remote"),
        ({"auth": ("floor_ahead_m", 3.0)}, "ahead"),
        ({"auth": ("floor_behind_m", float("nan"))}, "behind"),
        ({"auth": ("floor_left_m", 1.0)}, "left"),
        ({"auth": ("floor_right_m", 0.0)}, "right"),
        ({"identity": {"boot_id": "other"}}, "another boot"),
        ({"identity": {"policy_onnx_sha256": "0"}}, "not the one"),
        ({"identity": {"ended": {"reason": "x"}}}, "ended"),
        ({"identity": {"max_runtime_s": 60.0}}, "max_runtime_s"),
        ({"identity": {"started_mono_ns": None}}, "max_runtime_s"),
        ({"identity": {"config_sha256": "other"}}, "runs another deploy config"),
        ({"preflight": {"deploy_cfg_sha256": "stand"}}, "checked another deploy config"),
        ({"preflight": {"deploy_cfg_sha256": None}}, "checked another deploy config"),
        ({"preflight": {"mock": True}}, "preflight"),
        ({"preflight": {"result": None}}, "preflight"),
        ({"preflight": {"boot_id": "other"}}, "another boot"),
        ({"now_ns": 1801 * NS}, "older"),
        ({"boot_id": None}, "boot id"),
    ],
)
def test_static_refusals(change, why) -> None:
    assert any(why in p for p in _static(**change))


def test_unregistered_content_is_refused(monkeypatch) -> None:
    monkeypatch.setitem(cs.REGISTERED_SEQUENCES, SEQ.name, "0" * 64)
    assert any("not registered" in p for p in _static())


# ----------------------------------------------------------------- the runner

BAD_HEALTH = {
    "estop_value": (True, None),
    "estop_age_s": (0.6, None),
    "lowstate_age_s": (0.3, None),
    "policy_age_s": (0.3, None),
    "battery_pct": (30.0, None, float("nan"), 0.0, 255.0),
    "motors_c": (
        (*WARM[:11], 60.0),
        (*WARM[:11], 0.0),
        (*WARM[:11], -128.0),
        (*WARM[:11], float("nan")),
        (0.0,) * 12,
        WARM[:11],
        None,
    ),
    "tilt_deg": (23.0, None, float("nan")),
    "other_cmd_vel_publishers": (1, 2),
}
CASES = [(k, v) for k, vs in BAD_HEALTH.items() for v in vs]


def _runner(window_s=200.0) -> SequenceRunner:
    return SequenceRunner(SEQ, policy_deadline_ns=round(window_s * NS))


@pytest.mark.parametrize(("field", "value"), CASES)
def test_never_starts_with_a_bad_reading(field, value) -> None:
    r = _runner()
    bad = dataclasses.replace(GOOD, **{field: value})
    out = [r.step(i * NS // 50, bad) for i in range(50 * 20)]
    assert not any(out) and r.done and r.started_ns is None
    want = "other_cmd_vel_publisher" if field == "other_cmd_vel_publishers" else "late_start"
    assert r.outcome == want


@pytest.mark.parametrize(("field", "value"), CASES)
def test_any_bad_reading_stops_at_every_time_and_for_good(field, value) -> None:
    bad = dataclasses.replace(GOOD, **{field: value})
    for at in range(60, 50 * 61, 97):  # every 1.94 s, never in step with the keyframes
        r = _runner()
        out = [r.step(i * NS // 50, bad if i == at else GOOD) for i in range(at + 100)]
        assert r.outcome not in (None, "complete")
        # The deadman is still held: zeros go on until it is released, and then it ends.
        assert r.done == (r.outcome in ("deadman_released", "estop_stale"))
        r.step((at + 100) * NS // 50, dataclasses.replace(GOOD, estop_value=True))
        assert r.done
        assert all(c.values == (0.0, 0.0, 0.0) for c in out[at:] if c)
        assert out[at] is not None and out[at + 50] is not None  # a second of zeros
        assert r.exit_code == 2


def test_a_release_between_two_ticks_is_not_missed() -> None:
    r = _runner()
    for i in range(50 * 8):
        r.step(i * NS // 50, GOOD)
    r.on_estop(True)
    r.on_estop(False)
    assert r.step(8 * NS, GOOD).values == (0.0, 0.0, 0.0)
    assert r.outcome == "deadman_released"


def test_a_stalled_runner_stops_instead_of_jumping_ahead() -> None:
    r = _runner()
    for i in range(50 * 7):
        r.step(i * NS // 50, GOOD)
    assert r.step(round(7.15 * NS), GOOD).values == (0.0, 0.0, 0.0)
    assert r.outcome == "runner_stalled"


def test_an_interrupt_does_not_hide_the_first_reason() -> None:
    r = _runner()
    for i in range(50 * 7):
        r.step(i * NS // 50, GOOD)
    r.step(7 * NS, dataclasses.replace(GOOD, tilt_deg=30.0))
    r.interrupt(round(7.5 * NS))
    assert r.outcome == "tilt"
    r.step(round(8.1 * NS), GOOD)
    assert r.done  # a signal also ends the wait for the release


def test_start_needs_a_continuous_hold() -> None:
    r = _runner()
    for i in range(200):
        r.step(i * NS // 50, dataclasses.replace(GOOD, estop_value=i % 45 == 0))
    assert r.started_ns is None


def test_motor_temperature_is_stricter_for_a_start() -> None:
    warm = dataclasses.replace(GOOD, motors_c=(*WARM[:11], 55.0))
    assert cs.health_problem(warm, Limits(), starting=True) == "motor_hot"
    assert cs.health_problem(warm, Limits()) is None


def test_no_start_when_the_policy_window_is_too_short() -> None:
    r = _runner(window_s=65.5)
    assert not any(r.step(i * NS // 50, GOOD) for i in range(200))
    assert r.outcome == "policy_window_too_short"


# ------------------------------------------------------- through the real nodes


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    s.fabric.run_for(2.0)
    return s


def test_whole_sequence_through_policy_node_and_bridge(stack) -> None:
    runner = stack.start_sequence(SEQ)
    stack.finish()
    assert runner.outcome == "complete"
    assert stack.policy._abort_reason == "external_estop"  # the release after the run
    fed = np.array([f[1] for f in stack.fed])
    t = np.array([f[0] for f in stack.fed]) / NS
    assert fed[:, 0].max() == pytest.approx(0.3) and fed[:, 2].max() == pytest.approx(0.5)
    assert fed.min() >= 0 and not fed[:, 1].any()
    assert np.abs(np.diff(fed, axis=0)).max() < 0.05  # no step between policy ticks
    assert not fed[t > runner.started_ns / NS + 54.6].any()
    assert stack.sent[-1][1] == (0.0, 0.0, 0.0)
    assert max(d for _, d in stack.lowcmd) <= 0.175 + 1e-5  # the bridge's slew clip


def _fault(stack, name: str) -> None:
    if name == "deadman released":
        stack.deadman_held = False
    elif name == "deadman publisher lost":
        stack.deadman_alive = False
    elif name == "sequence node killed":
        stack.fabric.dead.add("phoenix_command_sequence")
    elif name == "sequence node stalled":
        stack.fabric.paused.add("phoenix_command_sequence")
    elif name == "policy node killed":
        stack.fabric.dead.add("phoenix_policy_node")
    elif name == "robot state lost":
        stack.robot_alive = False
    elif name == "battery":
        stack.battery = 30.0
    elif name == "motor hot":
        stack.motors[7] = 60.0
    elif name == "motor record empty":
        stack.motors = [0.0] * 12
    elif name == "tilt 25 deg":
        stack.tilt = math.radians(25)
    elif name == "tilt 50 deg":
        stack.tilt = math.radians(50)
    elif name == "second publisher":
        stack.fabric.pubs["/cmd_vel"].append("teleop")
    elif name == "interrupt":
        stack.runner_node.runner.interrupt(stack.fabric.now_ns)


#: Fault, and the longest time until the policy is fed zero or has latched.
FAULTS = {
    "deadman released": 0.2,
    "deadman publisher lost": 0.7,
    "sequence node killed": 0.6,
    "sequence node stalled": 0.6,
    "policy node killed": 0.3,
    "robot state lost": 0.3,
    "battery": 0.1,
    "motor hot": 0.1,
    "motor record empty": 0.1,
    "tilt 25 deg": 0.1,
    "tilt 50 deg": 0.1,
    "second publisher": 0.1,
    "interrupt": 0.1,
}


@pytest.mark.parametrize("name", FAULTS)
def test_faults_during_motion_end_in_zero(monkeypatch, tmp_path, name) -> None:
    rng = np.random.default_rng([12, 21, len(name)])
    moving = [r.t for r in SEQ.rows if r.mode in ("walk", "turn")]
    for k, t0 in enumerate(rng.choice(moving, 2, replace=False)):
        (tmp_path / str(k)).mkdir()
        with monkeypatch.context() as m:
            stack = Stack(m, tmp_path / str(k))
            stack.fabric.run_for(2.0)
            runner = stack.start_sequence(SEQ)
            stack.run_to(runner, t0 + rng.uniform(0.1, 2.0))
            assert any(stack.fed[-1][1])
            at = stack.fabric.now_ns
            _fault(stack, name)
            stack.fabric.run_for(2.0)
            # The fault clears; nothing may start again by itself.
            stack.deadman_held = stack.deadman_alive = stack.robot_alive = True
            stack.battery, stack.motors, stack.tilt = 80.0, [30.0] * 12, 0.0
            stack.fabric.paused.clear()
            stack.fabric.run_for(8.0)
            limit = at + round(FAULTS[name] * NS)
            if name == "policy node killed":
                # Nothing is fed any more; the runner stops and the bridge holds the joints.
                assert runner.outcome == "policy_not_in_control"
                late = [c for t, c in stack.sent if t > limit]
                held = [d for t, d in stack.lowcmd if t > limit]
                assert held and max(held) < 0.02
            else:
                late = [c for t, c, latched in stack.fed if t > limit and not latched]
            assert not any(any(c) for c in late)
            assert runner.outcome != "complete"


def test_lost_command_stream_is_logged_as_the_zero_the_policy_saw(stack) -> None:
    import pyarrow.parquet as pq

    runner = stack.start_sequence(SEQ)
    stack.run_to(runner, 7.0)
    stack.fabric.dead.add("phoenix_command_sequence")
    stack.fabric.run_for(2.0)
    stack.policy.shutdown()
    log = pq.read_table(stack.log)
    rows = log.slice(log.num_rows - 50).to_pydict()
    assert all(rows["command_stale"]) and not np.any(rows["command_vel"])


def test_a_replaced_policy_is_not_followed(stack) -> None:
    """The old writer has left the graph before the new one appears: never two at a time."""
    topic = stack.cfg["topics"]["joint_command"]
    stack.fabric.run_for(1.0)
    stack.fabric.dead.add("phoenix_policy_node")
    stack.fabric.run_for(1.0)
    msg = stack.msg["Float64MultiArray"]()
    msg.data = [float(v) + 0.1 for v in stack.policy_arrays["q0"]]
    stack.fabric.pubs[topic].append("replacement")
    stack.fabric.every(50, lambda: stack.fabric.publish(topic, msg), "replacement")
    stack.fabric.run_for(0.5)
    before = len(stack.lowcmd)
    stack.fabric.run_for(2.0)
    assert stack.bridge._estop_latched
    assert max(d for _, d in stack.lowcmd[before:]) < 0.02


def test_joint_targets_reach_the_right_motors(stack) -> None:
    order = stack.cfg["joint_order"]
    want = {n: stack.joints_by_name(max(stack.truth))[n] + 0.01 * i for i, n in enumerate(order)}
    stack.fabric.dead.add("phoenix_policy_node")
    msg = stack.msg["Float64MultiArray"]()
    msg.data = [want[n] for n in order]
    got = []
    stack.fabric.subs["/lowcmd"].append(("probe", lambda m: got.append(m)))
    stack.fabric.publish(stack.cfg["topics"]["joint_command"], msg)
    stack.fabric.run_for(0.021)
    sent = [got[-1].motor_cmd[i].q for i in range(12)]
    assert sent == pytest.approx([want[n] for n in MOTORS], abs=1e-6)


def test_teleop_during_a_sequence_stops_the_policy_and_the_player(stack) -> None:
    runner = stack.start_sequence(SEQ)
    stack.run_to(runner, 7.0)
    msg = stack.msg["Twist"]()
    msg.linear.x = 0.4
    stack.fabric.pubs["/cmd_vel"].append("teleop")
    stack.fabric.every(20.0, lambda: stack.fabric.publish("/cmd_vel", msg), "teleop")
    stack.fabric.run_for(5.0)
    assert runner.outcome == "other_cmd_vel_publisher"
    # Neither of them drives: the policy has latched and the bridge holds the joints.
    assert stack.policy._abort_reason == "cmd_vel_contention"
    assert max(d for t, d in stack.lowcmd if t > stack.fabric.now_ns - 4 * NS) < 0.02


def test_second_player_neither_takes_over_nor_disturbs_the_first(stack) -> None:
    first = stack.start_sequence(SEQ)
    first_node = stack.runner_node
    stack.run_to(first, 7.0)
    stack.tmp = stack.tmp / "second"
    stack.tmp.mkdir()
    second = stack.start_sequence(SEQ)
    stack.fabric.run_for(3.0)
    assert second.done and second.outcome == "other_cmd_vel_publisher"
    assert second.started_ns is None and stack.runner_node._pub is None
    assert first.outcome is None
    # Also after the first has finished: it keeps the topic until the deadman is released.
    stack.fabric.run_until(first.started_ns + 63 * NS)
    assert first.outcome == "complete" and not first.done
    stack.deadman_held = False
    stack.fabric.run_for(0.5)
    assert first.done and first.released
    first_node.close()


@pytest.mark.parametrize("case", ["waiting for sensors", "another run", "stopped counting"])
def test_no_start_unless_the_policy_itself_is_running(monkeypatch, tmp_path, case) -> None:
    """Joint targets are no evidence: the node also sends its default pose while it waits."""
    stack = Stack(monkeypatch, tmp_path)
    if case == "waiting for sensors":
        stack.fabric.subs["/imu/data"].clear()
    elif case == "stopped counting":
        send = stack.policy.state_pub.publish

        def stuck(msg):
            msg.data = [msg.data[0], 5]
            send(msg)

        stack.policy.state_pub.publish = stuck
    targets = []
    topic = stack.cfg["topics"]["joint_command"]
    stack.fabric.subs[topic].append(("probe", targets.append))
    runner = stack.start_sequence(SEQ, run_id=1 if case == "another run" else None)
    stack.fabric.run_for(12.0)
    assert len(targets) > 100  # targets do flow
    assert runner.started_ns is None and runner.waiting_for == "policy_not_in_control"


def test_a_pause_of_the_policy_while_standing_ends_the_run(stack) -> None:
    runner = stack.start_sequence(SEQ)
    stack.run_to(runner, 2.0)
    stack.fabric.paused.add("phoenix_policy_node")
    stack.fabric.run_for(0.4)
    stack.fabric.paused.clear()
    stack.fabric.run_for(6.0)
    assert runner.outcome == "policy_not_in_control"
    assert not any(any(c) for _, c in stack.sent)


def test_command_beyond_the_cap_or_not_finite_never_reaches_the_policy(stack) -> None:
    for sent, fed in (
        ((3.0, -3.0, 3.0), (0.5, -0.3, 0.8)),
        ((float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0)),
    ):
        msg = stack.msg["Twist"]()
        msg.linear.x, msg.linear.y, msg.angular.z = sent
        stack.fabric.publish("/cmd_vel", msg)
        stack.fabric.run_for(0.1)
        assert stack.fed[-1][1] == pytest.approx(fed)


# ------------------------------------------------------------------ the command


def _argv(tmp_path, node, *extra):
    floor = cs.required_floor(SEQ)
    (tmp_path / "p.run.json").write_text(
        json.dumps(
            {
                "boot_id": node.boot_id(),
                "config_sha256": node.file_sha256("configs/sim2real/deploy.yaml"),
                "policy_onnx_sha256": SEQ.policy_onnx_sha256,
                "started_mono_ns": node.time.monotonic_ns(),
                "max_runtime_s": 120.0,
            }
        )
    )
    (tmp_path / "preflight.json").write_text(
        json.dumps(
            {
                "boot_id": node.boot_id(),
                "deploy_cfg_sha256": node.file_sha256("configs/sim2real/deploy.yaml"),
                "result": "pass",
                "mock": False,
                "t_mono_ns": node.time.monotonic_ns(),
            }
        )
    )
    floor_args = [str(v) for v in (floor.x_max, -floor.x_min, floor.y_max, -floor.y_min)]
    return [
        *(str(SEQUENCE), "--config", "configs/sim2real/deploy.yaml"),
        *("--policy-run", str(tmp_path / "p.run.json")),
        *("--preflight", str(tmp_path / "preflight.json"), "--record", str(tmp_path / "r.jsonl")),
        *("--authorized-by", "Y", "--remote-holder", "Y"),
        *("--floor", *floor_args),
        *extra,
    ]


def test_command_moves_nothing_without_live(tmp_path, monkeypatch, capsys) -> None:
    from phoenix.sim2real import command_sequence_node as node

    monkeypatch.setitem(sys.modules, "rclpy", None)  # importing it would raise
    monkeypatch.setattr(node, "boot_id", lambda: "b")
    today = node.date.today().isoformat()
    assert node.main(_argv(tmp_path, node, "--authorized-on", today)) == 0
    out = capsys.readouterr().out
    assert "explicit authorization on the day" in out and "Nothing was published" in out
    # Yesterday's authorization is refused before ROS is touched, also with --live.
    assert node.main(_argv(tmp_path, node, "--authorized-on", "2020-01-01", "--live")) == 1
    assert "REFUSED: no authorization recorded for today" in capsys.readouterr().out
    assert not (tmp_path / "r.jsonl").exists()


def test_a_policy_run_plays_only_one_sequence(tmp_path, monkeypatch, capsys) -> None:
    from phoenix.sim2real import command_sequence_node as node

    monkeypatch.setattr(node, "boot_id", lambda: "b")
    argv = _argv(tmp_path, node, "--authorized-on", node.date.today().isoformat())
    node.claim_path(tmp_path / "p.run.json").touch()
    assert node.main([*argv, "--live"]) == 1
    assert "already played a sequence" in capsys.readouterr().out


def test_the_player_does_not_outlive_a_killed_parent(tmp_path) -> None:
    out, pipe = tmp_path / "outcome", subprocess.PIPE
    helper = str(REPO / "tests/orphan_player.py")
    argv = [sys.executable, helper, "parent", str(out)]
    parent = subprocess.Popen(argv, stdin=pipe, stdout=pipe)
    assert parent.stdout.readline() == b"ready\n"
    time.sleep(0.5)
    parent.kill()
    parent.wait()
    deadline = time.monotonic() + 10
    while not (out.exists() and out.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert out.exists() and out.read_text() == "parent_gone"


def test_keyframes_are_strictly_ordered() -> None:
    assert all(a.t < b.t for a, b in itertools.pairwise(SEQ.rows))
