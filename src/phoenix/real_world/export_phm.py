"""Turn one sequence run into a policy-health-monitor (PHM) recording. Offline only.

    python3 -m phoenix.real_world.export_phm --log run.parquet --record run.jsonl \\
        --sequence configs/sequences/phm_stage1_v1.csv --out p1A_c1_r01.npz

Input is the policy node's log, its ``.run.json`` and the sequence runner's record.
Output is a ``phm-recording/1`` file, the format PHM owns (its docs/RECORDING_FORMAT.md),
and ``<out>.json`` with units, joint order, sample accounting and source hashes. The same input gives the same bytes. Nothing is interpolated, reordered or filled in:
a log that is incomplete, out of order or from another run raises ``ExportError``.
Ticks the controller missed are counted, not repaired.

``--legacy`` converts logs made before the timing columns existed. They can test the
format, but the output is marked as not eligible for a Stage 1 recording.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phoenix.sim2real.command_sequence import CommandSequence, load_sequence

from .run_identity import IDENTITY_SCHEMA, file_sha256, identity_path

PHM_FORMAT = "phm-recording/1"
EXPORT_SCHEMA = "phoenix-phm-export/1"
RECORD_SCHEMA = "phoenix-sequence-record/1"
#: Joint order of PHM's recordings: hips, thighs, calves, each FL FR RL RR.
PHM_JOINT_ORDER = [
    f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in "FL FR RL RR".split()
]
PHM_UNITS = {
    "t": "s, CLOCK_MONOTONIC of the controller computer at the start of the tick",
    "gyro": "rad/s, body frame",
    "gravity": "unit gravity direction in the body frame, level = (0, 0, -1)",
    "cmd": "m/s, m/s, rad/s: vx, vy, yaw rate as fed to the policy",
    "q": "rad, absolute",
    "dq": "rad/s",
    "action": "raw policy output, before action_scale",
}
#: Older than this is stale by the policy node's own sensor limit. The longest delay is reported.
MAX_COMMAND_DELAY_S = 0.2
MIN_TICKS_FRACTION = 0.99
#: Uptime, robot tick and log must advance together, as PHM checks too.
MAX_CLOCK_ERROR_S = 1.0


class ExportError(ValueError):
    """The input is not a complete, consistent run."""


def _columns(table: pa.Table, name: str, width: int) -> np.ndarray:
    if name not in table.column_names or table.column(name).null_count:
        raise ExportError(f"log column {name!r} is missing or has nulls")
    out = np.asarray(table.column(name).to_pylist(), dtype=np.float32)
    if out.shape != (table.num_rows, width) or not np.all(np.isfinite(out)):
        raise ExportError(f"log column {name!r} is not finite with {width} values per tick")
    return out


def _int_column(table: pa.Table, name: str) -> np.ndarray:
    if name not in table.column_names or table.column(name).null_count:
        raise ExportError(f"log column {name!r} is missing or has nulls")
    return table.column(name).to_numpy().astype(np.int64)


def _gravity(quat_xyzw: np.ndarray) -> np.ndarray:
    """World gravity direction in the body frame, as the policy node computes it."""
    from phoenix.sim2real.ros2_policy_node import _projected_gravity_from_quat

    norm = np.linalg.norm(quat_xyzw.astype(np.float64), axis=1)
    if np.any(np.abs(norm - 1.0) > 0.01):
        raise ExportError("base_quat is not a unit quaternion")
    return np.stack([_projected_gravity_from_quat(*map(float, row)) for row in quat_xyzw])


def _arrays(table: pa.Table, t: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "t": t,
        "gyro": _columns(table, "base_ang_vel_body", 3),
        "gravity": _gravity(_columns(table, "base_quat", 4)),
        "cmd": _columns(table, "command_vel", 3),
        "q": _columns(table, "joint_pos", 12),
        "dq": _columns(table, "joint_vel", 12),
        "action": _columns(table, "action", 12),
    }


def _read_log(path: Path) -> pa.Table:
    try:
        table = pq.read_table(path)
    except (pa.ArrowException, OSError) as exc:
        raise ExportError(f"{path}: not a complete parquet file: {exc}") from exc
    step = _int_column(table, "step")
    if len(step) < 2 or np.any(step != np.arange(len(step))):
        raise ExportError("log steps are not 0, 1, 2, ...: rows are missing or out of order")
    return table


def _read_record(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        kinds = [r["record"] for r in rows]
    except (ValueError, KeyError, TypeError) as exc:
        raise ExportError(f"{path}: damaged sequence record: {exc}") from exc
    if len(rows) < 3 or kinds != ["header", *["command"] * (len(rows) - 2), "summary"]:
        raise ExportError(f"{path}: truncated or reordered sequence record")
    header, commands, summary = rows[0], rows[1:-1], rows[-1]
    if header.get("schema") != RECORD_SCHEMA:
        raise ExportError(f"{path}: unknown record schema {header.get('schema')!r}")
    if summary.get("n_commands") != len(commands):
        raise ExportError(f"{path}: {len(commands)} commands, summary says otherwise")
    return header, commands, summary


def _check_identity(identity: dict[str, Any], log: Path, rows: int) -> None:
    ended = identity.get("ended")
    if identity.get("schema") != IDENTITY_SCHEMA:
        raise ExportError(f"unknown run identity schema {identity.get('schema')!r}")
    if not ended:
        raise ExportError("the policy run did not close its log")
    if ended["rows"] != rows or ended["log_sha256"] != file_sha256(log):
        raise ExportError("the log is not the file this run closed")
    if identity.get("joint_order") != PHM_JOINT_ORDER:
        raise ExportError("the controller's joint order is not PHM's")


def _check_commands(
    seq: CommandSequence,
    start_ns: int,
    commands: list[dict[str, Any]],
    ticks_ns: np.ndarray,
    fed: np.ndarray,
) -> float:
    """The runner played this file, and the policy was fed what it published. Longest delay."""
    sent_ns = [int(c["t_mono_ns"]) for c in commands]
    if any(b <= a for a, b in zip(sent_ns, sent_ns[1:], strict=False)) or sent_ns[0] != start_ns:
        raise ExportError("the published commands are out of order")
    for t_ns, c in zip(sent_ns, commands, strict=True):
        want = seq.command_at((t_ns - start_ns) / 1e9)[:3]
        if max(abs(a - b) for a, b in zip(c["command"], want, strict=True)) > 1e-9:
            raise ExportError("the published commands are not this sequence")
    sent = np.asarray([c["command"] for c in commands], dtype=np.float32)
    worst = 0.0
    for tick, value in zip(ticks_ns, fed, strict=True):
        i = bisect_right(sent_ns, int(tick)) - 1
        while i >= 0 and not np.array_equal(sent[i], value):
            i -= 1
        # The first ticks may precede the first message; the command is zero either way.
        delay = (int(tick) - (sent_ns[i] if i >= 0 else start_ns)) / 1e9
        if delay > MAX_COMMAND_DELAY_S or (i < 0 and np.any(value != 0.0)):
            raise ExportError(
                f"at {(tick - start_ns) / 1e9:.2f} s the policy was not fed the published command"
            )
        worst = max(worst, delay)
    return worst


def identity_meta(
    identity: dict[str, Any], seq: CommandSequence, power: dict[str, Any]
) -> dict[str, str]:
    """PHM's metadata as far as it is known before the motion; every value is required."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("code_version"))):
        raise ExportError("the controller did not run from a clean, known commit")
    meta = {
        "format": PHM_FORMAT,
        "boot_id": power["boot_id"],
        "uptime_start_s": power["uptime_s"],
        "robot_tick_start_ms": power["robot_tick_ms"],
        "utc_start": power["utc"],
        "policy_onnx_sha256": identity["policy_onnx_sha256"],
        "policy_data_sha256": identity["policy_weights_sha256"],
        "controller": identity["code_version"],
        "config_sha256": identity["config_sha256"],
        "sequence_sha256": seq.sha256,
        "ticks_planned": round(seq.duration_s * identity["rate_hz"]),
    }
    missing = [k for k, v in meta.items() if v is None or v == ""]
    if missing:
        raise ExportError(f"unknown metadata: {', '.join(missing)}")
    return {k: str(v) for k, v in meta.items()}


def _lines(meta: dict[str, str]) -> str:
    return "\n".join(f"{k}={v}" for k, v in meta.items())


def identity_text(identity: dict[str, Any], seq: CommandSequence, power: dict[str, Any]) -> str:
    """Content of the identity file PHM checks before the first motion of a power cycle."""
    return _lines(identity_meta(identity, seq, power)) + "\n"


def build_export(
    log: Path, record: Path, seq: CommandSequence, recording: str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    table = _read_log(log)
    try:
        identity = json.loads(identity_path(log).read_text())
    except (OSError, ValueError) as exc:
        raise ExportError(f"no readable run identity beside {log}: {exc}") from exc
    _check_identity(identity, log, table.num_rows)
    header, commands, summary = _read_record(record)
    if summary["outcome"] != "complete":
        raise ExportError(f"the sequence ended with {summary['outcome']!r}, not complete")
    if header["sequence_sha256"] != seq.sha256:
        raise ExportError("the record is of another sequence")
    start, end = summary["start"], summary["end"]
    boots = {identity.get("boot_id"), header["boot_id"], start["boot_id"], end["boot_id"]}
    if len(boots) != 1 or None in boots:
        raise ExportError("log and record are not from the same boot")
    if not (
        header["policy_onnx_sha256"] == identity["policy_onnx_sha256"] == seq.policy_onnx_sha256
    ):
        raise ExportError("log, record and sequence do not name the same policy")

    tick_ns = _int_column(table, "t_mono_ns")
    if np.any(np.diff(tick_ns) <= 0):
        raise ExportError("log timestamps do not increase")
    period_ns = round(1e9 / identity["rate_hz"])
    start_ns = int(summary["started_mono_ns"])
    end_ns = start_ns + round(seq.duration_s * 1e9)
    if tick_ns[0] > start_ns or tick_ns[-1] < end_ns:
        raise ExportError("the log does not cover the whole sequence")
    keep = np.flatnonzero((tick_ns >= start_ns) & (tick_ns < end_ns))
    if not len(keep):
        raise ExportError("no controller tick inside the sequence")
    table = table.slice(int(keep[0]), len(keep))
    tick_ns = tick_ns[keep]
    if any(table.column("command_stale").to_pylist()):
        raise ExportError("the command stream was lost during the sequence")
    arrays = _arrays(table, tick_ns / 1e9)
    delay = _check_commands(seq, start_ns, commands, tick_ns, arrays["cmd"])

    planned = round(seq.duration_s * identity["rate_hz"])
    if len(tick_ns) < MIN_TICKS_FRACTION * planned:
        raise ExportError(f"only {len(tick_ns)} of {planned} ticks were logged")
    gaps = np.diff(tick_ns)
    span_s = float(tick_ns[-1] - tick_ns[0]) / 1e9
    meta = {
        "recording": recording,
        **identity_meta(identity, seq, start),
        "boot_id_end": str(end["boot_id"]),
        "uptime_end_s": str(end["uptime_s"]),
        "robot_tick_end_ms": str(end["robot_tick_ms"]),
        "end_reason": "completed",
    }
    for clock, advance in (
        ("uptime", float(end["uptime_s"]) - float(start["uptime_s"])),
        ("robot tick", (end["robot_tick_ms"] - start["robot_tick_ms"]) / 1000.0),
    ):
        if not abs(advance - span_s) <= MAX_CLOCK_ERROR_S:
            raise ExportError(f"{clock} advanced {advance:.1f} s, the log {span_s:.1f} s")
    arrays["meta"] = np.frombuffer(_lines(meta).encode(), np.uint8)
    provenance = {
        "schema": EXPORT_SCHEMA,
        "stage1_eligible": True,
        "units": PHM_UNITS,
        "joint_order": PHM_JOINT_ORDER,
        "rate_hz": identity["rate_hz"],
        "sequence": {"name": seq.name, "sha256": seq.sha256, "duration_s": seq.duration_s},
        "sequence_start_ns": start_ns,
        "policy_run_end_reason": identity["ended"]["reason"],
        "samples": {
            "planned": planned,
            "written": len(tick_ns),
            "missing": max(0, planned - len(tick_ns)),
            "gaps_over_1_5_periods": int(np.sum(gaps > 1.5 * period_ns)),
            "longest_gap_s": float(gaps.max() / 1e9),
            "repeated_imu": int(np.sum(np.diff(_int_column(table, "imu_rx_ns")) == 0)),
            "repeated_joints": int(np.sum(np.diff(_int_column(table, "joint_rx_ns")) == 0)),
            "longest_command_delay_s": delay,
        },
        "source": {"log_sha256": file_sha256(log), "record_sha256": file_sha256(record)},
    }
    return arrays, provenance


def build_legacy_export(log: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Format check only: such a log cannot show its boot, policy, sequence or joint order."""
    table = _read_log(log)
    t = table.column("timestamp_s").to_numpy()
    if not np.all(np.diff(t) > 0):
        raise ExportError("log timestamps do not increase")
    provenance = {
        "schema": EXPORT_SCHEMA,
        "stage1_eligible": False,
        "why_not": "log without run identity, monotonic tick times or sequence record; no PHM metadata",
        "units": {**PHM_UNITS, "t": "s since the policy node started"},
        "joint_order": "assumed PHM's, not stated by the log",
        "source": {"log_sha256": file_sha256(log)},
    }
    return _arrays(table, t), provenance


def write_export(out: Path, arrays: dict[str, np.ndarray], provenance: dict[str, Any]) -> None:
    sidecar = out.with_suffix(".json")
    if out.suffix != ".npz" or out.exists() or sidecar.exists():
        raise ExportError(f"{out}: must end in .npz and not exist yet")
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, out)
    data = {**provenance, "npz_sha256": file_sha256(out)}
    sidecar.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export one sequence run to a PHM recording.")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--record", type=Path)
    p.add_argument("--sequence", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy", action="store_true", help="old log, format check only")
    args = p.parse_args(argv)
    if args.legacy == (args.record is not None or args.sequence is not None):
        p.error("give --record and --sequence, or --legacy alone")
    if not args.legacy and (args.record is None or args.sequence is None):
        p.error("--record and --sequence are both required")
    try:
        if args.legacy:
            arrays, provenance = build_legacy_export(args.log)
        else:
            arrays, provenance = build_export(
                args.log, args.record, load_sequence(args.sequence), args.out.stem
            )
        write_export(args.out, arrays, provenance)
    except (ExportError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(provenance.get("samples", {"stage1_eligible": False})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
