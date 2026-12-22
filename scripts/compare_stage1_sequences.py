#!/usr/bin/env python3
"""Compare the Stage 1 sequence with smaller candidates. Calculation only, nothing is adopted.

    python3 scripts/compare_stage1_sequences.py > docs/evidence/2026-12-21_phm_stage1/footprints.json

Every candidate is built from the episodes the policy has done on the floor and has to
pass the same validation. Floor and margins come from ``command_sequence``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phoenix.sim2real import command_sequence as cs  # noqa: E402

POLICY = next(iter(cs.VALIDATED_ENVELOPES))
W3, W2, S3, T = ("walk", 0.3, 4.0), ("walk", 0.2, 4.0), ("walk", 0.3, 2.0), ("turn", 0.5, 3.0)
#: name: (seconds, episodes, what it is)
CANDIDATES = {
    "phm_stage1_v1": (60.0, [W3, T, W2, T, W3, T, W2, T], "the committed sequence"),
    "slow": (60.0, [W2, T, W2, T, W2, T, W2, T], "all walks at 0.2 m/s"),
    "short_legs": (60.0, [S3, T, S3, T, S3, T, S3, T, S3, T], "2 s walks, five of each"),
    "turn_heavy": (60.0, [W3, T, T, T, W2, T, T, T], "two walks, six turns in place"),
    "fewer_turns": (60.0, [W3, T, W2, T, W2], "three walks, two turns, long stands"),
    "forty_seconds": (40.0, [W3, T, W2, T], "40 s recordings, 30 per day instead of 20"),
}
#: PHM's candidate detector on recorded October walks and stands, its recorded_swapped split:
#: events and seconds within 1 s of a command change, and elsewhere. Seconds are counted from
#: the private recordings with PHM's own definition; the events are in its healthy.csv.
PHM_NEAR = {"events": 4, "seconds": 12.86}
PHM_STEADY = {"events": 1, "seconds": 77.74}


def build(name: str, seconds: float, episodes) -> cs.CommandSequence:
    """5 s of standing, the episodes with their stands, and at least 2.4 s at the end."""
    busy = sum(m + v / (0.5 if k == "walk" else 1.0) for k, v, m in episodes)
    rest = min(3.0, math.floor((seconds - 5.0 - busy) / len(episodes) * 10) / 10)
    t, rows = 5.0, [cs.Keyframe(0.0, 0.0, 0.0, 0.0, "stand")]
    for kind, v, motion in episodes:
        ramp = v / (0.5 if kind == "walk" else 1.0)
        go = (v, 0.0, 0.0) if kind == "walk" else (0.0, 0.0, v)
        stop = (0.0, 0.0, 0.0)
        for at, command, mode in (
            (t, stop, "start"),
            (t + ramp, go, kind),
            (t + motion, go, "stop"),
            (t + motion + ramp, stop, "stand"),
        ):
            rows.append(cs.Keyframe(round(at, 3), *command, mode))
        t += motion + ramp + rest
    rows.append(cs.Keyframe(seconds, 0.0, 0.0, 0.0, "stand"))
    seq = cs.CommandSequence(name, POLICY, "calculated", rows)
    problems = cs.sequence_problems(seq)
    if problems:
        raise ValueError(f"{name}: {problems}")
    return seq


def exposure(seq: cs.CommandSequence) -> tuple[float, float]:
    """Seconds within 1 s after a command change, and the rest, without PHM's 1 s warm-up."""
    n = round(seq.duration_s * 50)
    c = [seq.command_at(i / 50)[:3] for i in range(n)]
    near = [any(c[k] != c[k - 1] for k in range(max(1, i - 50), i + 1)) for i in range(50, n)]
    return sum(near) / 50, (len(near) - sum(near)) / 50


def row(name: str, seconds: float, episodes, note: str) -> dict:
    seq = build(name, seconds, episodes)
    d = cs.describe(seq)
    near, steady = exposure(seq)
    floor = d["required_clear_floor_m"]
    recordings = round(1200 / seconds)
    walking = sum(b.t - a.t for a, b in zip(seq.rows, seq.rows[1:], strict=False) if a.vx or b.vx)
    turning = sum(b.t - a.t for a, b in zip(seq.rows, seq.rows[1:], strict=False) if a.wz or b.wz)
    # The same with the sideways shift of a turn measured as nothing, to show what it costs.
    turns = sum(1 for e in episodes if e[0] == "turn")
    shift = 2 * turns * cs.TURN_SHIFT_M
    alarms = near * PHM_NEAR["events"] / PHM_NEAR["seconds"]
    alarms += steady * PHM_STEADY["events"] / PHM_STEADY["seconds"]
    return {
        "note": note,
        "seconds": seconds,
        "recordings_per_day": recordings,
        "floor_m": [floor["length"], floor["width"]],
        "floor_m_if_turns_do_not_shift": [
            round(floor["length"] - shift, 2),
            round(floor["width"] - shift, 2),
        ],
        "commanded_walk_m": d["commanded_walk_m"],
        "walking_s": round(walking, 1),
        "turning_s": round(turning, 1),
        "starts_and_stops": 2 * len(episodes),
        "starts_and_stops_per_day": 2 * len(episodes) * recordings,
        "walking_s_per_day": round(walking * recordings),
        "s_near_a_command_change": round(near, 1),
        "s_near_a_command_change_per_day": round(near * recordings),
        "relative_false_alarms_per_day": alarms * recordings,
    }


def out_and_back() -> dict:
    """What a half turn would take inside the envelope."""
    per_turn = 0.5 * 3.0  # rad commanded
    result = {}
    for label, fraction in (("measured", cs.MEASURED_TRACKING.yaw), ("exact", 1.0)):
        turns = math.ceil(math.pi / (per_turn * fraction) - 1e-9)
        result[label] = {"turns": turns, "seconds": round(turns * (3.5 + 2.4), 1)}
    return result


def main() -> None:
    rows = {name: row(name, *spec) for name, spec in CANDIDATES.items()}
    base = rows["phm_stage1_v1"]["relative_false_alarms_per_day"]
    for r in rows.values():
        r["relative_false_alarms_per_day"] = round(r["relative_false_alarms_per_day"] / base, 2)
    print(
        json.dumps(
            {
                "label": "calculated; no sequence here was run on the robot",
                "margins_m": {
                    "half_body": cs.BODY_RADIUS_M,
                    "per_turn": cs.TURN_SHIFT_M,
                    "clear": cs.CLEARANCE_M,
                },
                "phm_events": {"near_a_command_change": PHM_NEAR, "elsewhere": PHM_STEADY},
                "candidates": rows,
                "half_turn_for_out_and_back": out_and_back(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
