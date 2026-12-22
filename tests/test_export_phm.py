"""Controller log to PHM recording: values, order, refusals, and PHM's own reader."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phoenix.real_world import export_phm
from phoenix.real_world.export_phm import (
    PHM_JOINT_ORDER,
    ExportError,
    build_export,
    build_legacy_export,
    identity_text,
    write_export,
)
from phoenix.real_world.run_identity import file_sha256
from phoenix.sim2real.command_sequence import load_sequence

from .ros_fabric import OCTOBER_DATA, OCTOBER_ONNX, SEQUENCE, Mlp, Stack

SEQ = load_sequence(SEQUENCE)
NAME = "p1A_c1_r01"


def _run(monkeypatch, tmp_path, policy=None, follow=1.0) -> Stack:
    stack = Stack(monkeypatch, tmp_path, policy, follow)
    stack.fabric.run_for(2.0)
    stack.start_sequence(SEQ)
    stack.finish()
    return stack


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One complete simulated run: files of the shipped nodes, and the robot's true joints."""
    with pytest.MonkeyPatch.context() as mp:
        stack = _run(mp, tmp_path_factory.mktemp("run"))
        yield stack


@pytest.fixture
def files(run, tmp_path):
    """A private copy that a test may damage."""
    for name in ("run.parquet", "run.run.json", "run.jsonl"):
        shutil.copy(run.tmp / name, tmp_path / name)
    return tmp_path


def _export(d: Path):
    return build_export(d / "run.parquet", d / "run.jsonl", SEQ, NAME)


def _rewrite_log(d: Path, change) -> None:
    """Replace the log and re-seal it, so only the content check under test can object."""
    table = change(pq.read_table(d / "run.parquet"))
    pq.write_table(table, d / "run.parquet")
    identity = json.loads((d / "run.run.json").read_text())
    identity["ended"].update(rows=table.num_rows, log_sha256=file_sha256(d / "run.parquet"))
    (d / "run.run.json").write_text(json.dumps(identity))


def _set(table: pa.Table, name: str, change) -> pa.Table:
    i = table.schema.get_field_index(name)
    values = change(table.column(name).to_pylist())
    return table.set_column(i, table.schema.field(i), pa.array(values, table.schema.field(i).type))


def _edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def _edit_record(d: Path, change) -> None:
    rows = [json.loads(line) for line in (d / "run.jsonl").read_text().splitlines()]
    rows = change(rows) or rows
    (d / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


# ------------------------------------------------------------------- content


def test_arrays_and_metadata(run) -> None:
    arrays, side = _export(run.tmp)
    n = len(arrays["t"])
    assert 2999 <= n <= 3001 and arrays["t"].dtype == np.float64
    for name, width in (("gyro", 3), ("gravity", 3), ("cmd", 3), ("q", 12), ("dq", 12)):
        assert arrays[name].shape == (n, width) and arrays[name].dtype == np.float32
    assert np.allclose(np.linalg.norm(arrays["gravity"], axis=1), 1, atol=1e-5)
    assert arrays["gravity"][:, 2].max() < -0.99
    meta = dict(line.split("=", 1) for line in arrays["meta"].tobytes().decode().splitlines())
    assert meta["format"] == "phm-recording/1" and meta["recording"] == NAME
    assert meta["boot_id"] == meta["boot_id_end"] == run.boot
    assert meta["ticks_planned"] == "3000" and meta["end_reason"] == "completed"
    assert meta["sequence_sha256"] == SEQ.sha256
    assert (meta["policy_onnx_sha256"], meta["policy_data_sha256"]) == (OCTOBER_ONNX, OCTOBER_DATA)
    assert side["samples"]["missing"] == 3000 - min(n, 3000)
    assert side["samples"]["longest_command_delay_s"] <= 0.04
    assert side["joint_order"] == run.cfg["joint_order"] == PHM_JOINT_ORDER


def test_joint_order_and_sign_against_the_robot_model(run) -> None:
    """Follow single joints by name from LowState (motor order) to the exported column."""
    arrays, _ = _export(run.tmp)
    log = pq.read_table(run.tmp / "run.parquet", columns=["t_mono_ns", "joint_rx_ns"]).to_pydict()
    rx = dict(zip(log["t_mono_ns"], log["joint_rx_ns"], strict=True))
    for i in range(0, len(arrays["t"]), 211):
        truth = run.joints_by_name(rx[round(arrays["t"][i] * 1e9)])
        want = [truth[name] for name in PHM_JOINT_ORDER]
        assert arrays["q"][i] == pytest.approx(want, abs=1e-6)


def test_policy_reproduces_the_actions_from_the_export(run) -> None:
    """What PHM checks: right order, sign, unit and pairing, or the actions do not come out."""
    arrays, _ = _export(run.tmp)
    mlp = Mlp(run.policy_arrays)

    def error(a) -> float:
        obs = np.hstack(
            [
                a["gyro"],
                a["gravity"],
                a["cmd"],
                a["q"] - mlp.q0,
                a["dq"],
                np.roll(a["action"], 1, 0),
            ]
        )
        out = np.stack([mlp(o) for o in obs[1:500]])
        return float(np.median(np.abs(out - a["action"][1:500]).max(1)))

    assert error(arrays) < 1e-5
    swap = [1, 0, *range(2, 12)]
    for wrong in (
        {"q": arrays["q"][:, swap]},
        {"dq": -arrays["dq"]},
        {"q": np.degrees(arrays["q"])},
        {"gravity": -arrays["gravity"]},
        {"gyro": arrays["gyro"][:, [1, 0, 2]]},
        {"action": np.roll(arrays["action"], 1, 0)},
    ):
        assert error({**arrays, **wrong}) > 1e-4, list(wrong)


def test_same_input_same_bytes_and_no_overwrite(run, tmp_path) -> None:
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        write_export(tmp_path / d / f"{NAME}.npz", *_export(run.tmp))
    for suffix in (".npz", ".json"):
        a, b = ((tmp_path / d / NAME).with_suffix(suffix).read_bytes() for d in ("a", "b"))
        assert a == b
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(ExportError, match="not exist"):
        write_export(tmp_path / "a" / f"{NAME}.npz", *_export(run.tmp))


# ------------------------------------------------------------------ refusals


def test_untouched_copy_is_accepted(files) -> None:
    _export(files)
    _rewrite_log(files, lambda t: t)
    _export(files)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda t: t.slice(0, 2500), "does not cover"),
        (lambda t: pa.concat_tables([t.slice(0, 900), t.slice(901)]), "missing or out of order"),
        (
            lambda t: pa.concat_tables(
                [t.slice(0, 900), t.slice(901, 1), t.slice(900, 1), t.slice(902)]
            ),
            "out of order",
        ),
        (
            lambda t: _set(t, "t_mono_ns", lambda v: [*v[:900], v[901], v[900], *v[902:]]),
            "do not increase",
        ),
        (lambda t: t.drop_columns(["t_mono_ns"]), "t_mono_ns"),
        (lambda t: _set(t, "imu_rx_ns", lambda v: [None, *v[1:900], None, *v[901:]]), "imu_rx_ns"),
        (
            lambda t: _set(t, "command_stale", lambda v: [*v[:900], True, *v[901:]]),
            "stream was lost",
        ),
        (
            lambda t: _set(t, "command_vel", lambda v: [*v[:900], [0.25, 0, 0.1], *v[901:]]),
            "not fed the published",
        ),
        (
            lambda t: _set(t, "base_quat", lambda v: [*v[:900], [0, 0, 0, 0], *v[901:]]),
            "unit quaternion",
        ),
        (
            lambda t: _set(t, "action", lambda v: [*v[:900], [float("nan")] * 12, *v[901:]]),
            "not finite",
        ),
    ],
)
def test_damaged_logs_are_refused(files, change, why) -> None:
    _rewrite_log(files, change)
    with pytest.raises(ExportError, match=why):
        _export(files)


def _hold(first, count):
    """Repeat one value for ``count`` ticks from ``first`` on."""
    return lambda v: [*v[:first], *([v[first]] * count), *v[first + count :]]


def _scale(name, factors):
    """Multiply the columns of a list-valued field."""
    return lambda t: _set(
        t, name, lambda v: [[x * f for x, f in zip(row, factors, strict=True)] for row in v]
    )


def _one(width, index, factor=-1.0):
    return [factor if i == index else 1.0 for i in range(width)]


def _swap(t, i, j):
    """Two joints mixed up on the way from the robot, in position and speed."""
    order = list(range(12))
    order[i], order[j] = j, i
    for name in ("joint_pos", "joint_vel"):
        t = _set(t, name, lambda v: [[row[k] for k in order] for row in v])
    return t


def _one_frozen_joint(t):
    ticks = [i for i, c in enumerate(t.column("command_vel").to_pylist()) if any(c)]

    def hold(v):
        v = [list(row) for row in v]
        for i in ticks[60:110]:
            v[i][6] = v[ticks[60]][6]
        return v

    return _set(t, "joint_pos", hold)


def _frozen_joints(t):
    return _set(_set(t, "joint_pos", _hold(900, 50)), "joint_vel", _hold(900, 50))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_frozen_joints, "frozen joint positions: 49 identical"),
        (lambda t: _set(t, "joint_pos", _hold(900, 50)), "frozen joint positions: 49"),
        (lambda t: _set(t, "joint_vel", _hold(900, 50)), "frozen joint speeds: 49"),
        (lambda t: _set(t, "base_quat", _hold(900, 50)), "frozen orientation: 49"),
        (_one_frozen_joint, "frozen RL_thigh_joint"),
        (lambda t: _swap(t, 0, 1), "swapped joints: FL_hip_joint, FR_hip_joint"),
        (lambda t: _swap(t, 0, 2), "swapped joints: FL_hip_joint, RL_hip_joint"),
        (lambda t: _swap(t, 1, 3), "swapped joints: FR_hip_joint, RR_hip_joint"),
        (lambda t: _set(t, "base_ang_vel_body", _hold(900, 50)), "frozen gyro"),
        (lambda t: _set(t, "action", _hold(900, 50)), "frozen action"),
        (_scale("action", [0.0] * 12), "frozen action"),
        (
            lambda t: _set(t, "action", lambda v: [*v[:900], [0.0] * 12, *v[901:]]),
            "all-zero action",
        ),
        (
            lambda t: _set(t, "joint_rx_ns", lambda v: [x - 3600 * 10**9 for x in v]),
            "joint_rx_ns: the policy read a sample 3600.0",
        ),
        (
            lambda t: _set(t, "imu_rx_ns", lambda v: [*v[:900], v[900] + 10**9, *v[901:]]),
            "imu_rx_ns",
        ),
        (lambda t: _set(t, "command_stale", lambda v: [None] * len(v)), "'command_stale' is"),
        (lambda t: t.drop_columns(["command_stale"]), "'command_stale' is"),
        (
            lambda t: _set(
                t.take([i for i in range(t.num_rows) if not 900 <= i < 925]),
                "step",
                lambda v: list(range(len(v))),
            ),
            "no controller tick for 0.5",
        ),
        (_scale("joint_vel", [-1.0] * 12), "joint speed: wrong sign or unit"),
        (_scale("joint_vel", _one(12, 7)), "speed of RR_thigh_joint"),
        (_scale("joint_vel", [57.3] * 12), "joint speed"),
        (_scale("joint_pos", [57.3] * 12), "joint speed"),
        (_scale("base_ang_vel_body", _one(3, 0)), "body rate x"),
        (_scale("base_ang_vel_body", _one(3, 1)), "body rate y"),
        (_scale("base_ang_vel_body", _one(3, 2)), "body rate z"),
        (_scale("base_ang_vel_body", [57.3] * 3), "body rate x"),
        (_scale("base_quat", [-1.0, -1.0, -1.0, 1.0]), "body rate"),
        (
            lambda t: _set(t, "joint_pos", lambda v: [[x + 0.5 for x in row] for row in v]),
            "from the default pose",
        ),
    ],
)
def test_implausible_logs_are_refused(files, change, why) -> None:
    _rewrite_log(files, change)
    with pytest.raises(ExportError, match=why):
        _export(files)


@pytest.mark.parametrize("key", export_phm.REQUIRED_IDENTITY)
def test_every_identity_key_is_required(files, key) -> None:
    _edit_json(files / "run.run.json", lambda d: d.pop(key))
    with pytest.raises(ExportError, match=key):
        _export(files)


@pytest.mark.parametrize("rate", [25.0, 45.0, 100.0])
def test_a_wrong_rate_is_refused(files, rate) -> None:
    _edit_json(files / "run.run.json", lambda d: d.update(rate_hz=rate))
    with pytest.raises(ExportError, match="the ticks come at 50.0"):
        _export(files)


def test_other_units_are_refused(files) -> None:
    _edit_json(files / "run.run.json", lambda d: d["units"].update(joint_pos="deg, absolute"))
    with pytest.raises(ExportError, match="units"):
        _export(files)


def test_gravity_formula_is_the_one_of_the_policy_node() -> None:
    from phoenix.sim2real.ros2_policy_node import _projected_gravity_from_quat

    q = np.random.default_rng(0).normal(size=(50, 4))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    want = np.stack([_projected_gravity_from_quat(*map(float, row)) for row in q])
    assert np.allclose(export_phm._gravity(q), want, atol=1e-6)


def test_too_many_missed_ticks_are_refused_and_few_are_counted(files) -> None:
    def drop(count):
        def change(t):
            keep = [i for i in range(t.num_rows) if not 500 <= i < 500 + count]
            return _set(t.take(keep), "step", lambda v: list(range(len(v))))

        return change

    full = _export(files)[1]["samples"]
    _rewrite_log(files, drop(4))
    samples = _export(files)[1]["samples"]
    assert samples["written"] == full["written"] - 4
    assert samples["longest_gap_s"] == pytest.approx(0.1)
    assert samples["gaps_over_1_5_periods"] == 1
    _rewrite_log(files, drop(30))
    with pytest.raises(ExportError, match="only 29.. of 3000 ticks were logged"):
        _export(files)


def test_truncated_or_swapped_files_are_refused(files) -> None:
    log = files / "run.parquet"
    whole = log.read_bytes()
    log.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(ExportError, match="complete parquet"):
        _export(files)
    pq.write_table(pq.read_table(pa.BufferReader(whole)), log, compression="none")
    with pytest.raises(ExportError, match="not the file"):
        _export(files)
    (files / "run.run.json").unlink()
    with pytest.raises(ExportError, match="no readable run identity"):
        _export(files)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda d: d.update(schema="other"), "schema"),
        (lambda d: d.pop("ended"), "did not close"),
        (lambda d: d["joint_order"].reverse(), "joint order"),
        (lambda d: d.update(boot_id="other"), "same boot"),
        (lambda d: d.update(policy_onnx_sha256="0"), "same policy"),
        (lambda d: d.update(code_version="a" * 40 + "-dirty"), "clean"),
        (lambda d: d.update(policy_weights_sha256=None), "policy_weights_sha256"),
        (lambda d: d.update(config_sha256=None), "config_sha256"),
    ],
)
def test_wrong_identity_is_refused(files, change, why) -> None:
    _edit_json(files / "run.run.json", change)
    with pytest.raises(ExportError, match=why):
        _export(files)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda r: r[:-1], "truncated"),
        (lambda r: [r[0], r[2], r[1], *r[3:]], "out of order"),
        (lambda r: [*r[:700], *r[701:]], "summary says otherwise"),
        (lambda r: r[-1].update(outcome="tilt"), "'tilt'"),
        (lambda r: r[0].update(sequence_sha256="0"), "another sequence"),
        (lambda r: r[700].update(command=[0.1, 0.0, 0.0]), "not this sequence"),
        (lambda r: r[-1]["end"].update(boot_id="other"), "same boot"),
        (lambda r: r[-1]["end"].update(robot_tick_ms=5), "robot tick advanced"),
        (lambda r: r[-1]["end"].update(uptime_s=0.0), "uptime advanced"),
        (lambda r: r[-1]["start"].update(robot_tick_ms=None), "robot_tick_start_ms"),
        (lambda r: r[0].update(policy_onnx_sha256=None), "lacks policy_onnx_sha256"),
        (lambda r: r[-1].update(start=None), "lacks start"),
    ],
)
def test_wrong_record_is_refused(files, change, why) -> None:
    _edit_record(files, change)
    with pytest.raises(ExportError, match=why):
        _export(files)


def test_aborted_run_is_refused(monkeypatch, tmp_path) -> None:
    stack = Stack(monkeypatch, tmp_path)
    stack.fabric.run_for(2.0)
    runner = stack.start_sequence(SEQ)
    stack.run_to(runner, 7.0)
    stack.deadman_held = False
    stack.finish()
    with pytest.raises(ExportError, match="deadman_released"):
        _export(tmp_path)


def test_killed_policy_node_leaves_a_run_that_is_refused(monkeypatch, tmp_path) -> None:
    stack = Stack(monkeypatch, tmp_path)
    stack.fabric.run_for(3.0)
    assert "ended" not in json.loads((tmp_path / "run.run.json").read_text())


def test_legacy_logs_convert_but_are_marked(files, tmp_path, capsys) -> None:
    new = ["t_mono_ns", "imu_rx_ns", "joint_rx_ns", "command_stale"]
    old = pq.read_table(files / "run.parquet").drop_columns(new)
    pq.write_table(old, files / "old.parquet")
    arrays, side = build_legacy_export(files / "old.parquet")
    assert side["stage1_eligible"] is False and "meta" not in arrays
    out = files / "old.npz"
    assert (
        export_phm.main(["--legacy", "--log", str(files / "old.parquet"), "--out", str(out)]) == 0
    )
    with np.load(out) as z:
        assert set(z) == {"t", "gyro", "gravity", "cmd", "q", "dq", "action"}
    args = ["--log", str(files / "old.parquet"), "--record", str(files / "run.jsonl")]
    args += ["--sequence", str(SEQUENCE), "--out", str(files / "new.npz")]
    assert export_phm.main(args) == 1
    assert "REFUSED" in capsys.readouterr().err


# ------------------------------------------------------- PHM's own executable


@pytest.mark.skipif(
    not (os.environ.get("PHM_STAGE1_BIN") and os.environ.get("PHM_POLICY_NPZ")),
    reason="needs PHM_STAGE1_BIN (phm_stage1) and PHM_POLICY_NPZ (weights, not public)",
)
def test_round_trip_through_phm_stage1(monkeypatch, tmp_path) -> None:
    binary = os.environ["PHM_STAGE1_BIN"]
    with np.load(os.environ["PHM_POLICY_NPZ"]) as z:
        policy = {k: z[k] for k in z}
    (tmp_path / "run").mkdir()
    stack = _run(monkeypatch, tmp_path / "run", policy, follow=0.2)
    root = tmp_path / "campaign"
    (root / "p1A").mkdir(parents=True)
    shutil.copy(os.environ["PHM_POLICY_NPZ"], root / "policy_mlp.npz")

    def phm(*args):
        return subprocess.run(
            [binary, *args, "--root", str(root)], capture_output=True, text=True, timeout=120
        )

    assert phm("plan", "--sequence", SEQ.sha256).returncode == 0
    # The identity file PHM wants before the first motion of a power cycle.
    identity = json.loads((stack.tmp / "run.run.json").read_text())
    summary = json.loads((stack.tmp / "run.jsonl").read_text().splitlines()[-1])
    (tmp_path / "identity").write_text(identity_text(identity, SEQ, summary["start"]))
    first = ("--day", "p1A", "--number", "1")
    before = phm("preflight", *first, "--identity", str(tmp_path / "identity"))
    assert before.returncode == 0, before.stdout + before.stderr
    arrays, side = _export(stack.tmp)
    out = root / "p1A" / f"{NAME}.npz"
    write_export(out, arrays, side)
    good = phm("check", *first)
    assert good.returncode == 0 and good.stdout.startswith(f"OK {NAME}"), good.stdout + good.stderr
    # Every wrong order, sign or unit is refused here. PHM's check alone does not see them all:
    # its limit is a median action error of 0.02, which a small signal does not reach.
    swap = [4, 1, 2, 3, 0, *range(5, 12)]
    default_q = np.asarray(identity["default_joint_pos"])
    missed = []
    for name, wrong in {
        "hip and thigh swapped": {"q": arrays["q"][:, swap]},
        "dq sign": {"dq": -arrays["dq"]},
        "q in degrees": {"q": np.degrees(arrays["q"])},
        "gravity x sign": {"gravity": arrays["gravity"] * np.float32([-1, 1, 1])},
        "gyro in degrees/s": {"gyro": np.degrees(arrays["gyro"])},
    }.items():
        with pytest.raises(ExportError):
            export_phm._check_signs_and_units({**arrays, **wrong}, default_q)
        out.unlink()
        out.with_suffix(".json").unlink()
        write_export(out, {**arrays, **wrong}, side)
        answer = phm("check", *first)
        print(name, "|", answer.stdout.strip())
        if answer.returncode == 0:
            missed.append(name)
    assert "q in degrees" not in missed and "gyro in degrees/s" not in missed
    print("missed by PHM's check alone:", missed)
