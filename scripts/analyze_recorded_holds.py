#!/usr/bin/env python3
"""How the GO2 carried itself in the holds and sits of recorded sessions.

    python3 scripts/analyze_recorded_holds.py bridge.jsonl... > recorded_holds.jsonl

Reads the tick log of the October bridge, which is not in this repository. One line per change
from the policy to a hold and per sit after a hold, with the motors live. Joint values are the
largest over the twelve joints.
"""

import json
import sys

import numpy as np


def ticks(path):
    with open(path) as f:
        for line in f:
            if '"record":"tick"' in line:
                d = json.loads(line)
                if d.get("q_unitree") and d.get("final_target_unitree") and d.get("live"):
                    yield d


def episodes(path):
    before, run = None, []
    for d in [*ticks(path), None]:
        if run and (d is None or d["mode"] != run[-1]["mode"]):
            yield before, run
            before, run = run[-1], []
        if d:
            run.append(d)


def largest(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def main() -> None:
    episode = 0
    for path in sys.argv[1:]:
        for before, run in episodes(path):
            mode = run[0]["mode"]
            came_from = before and before["mode"]
            if (came_from, mode) not in {("policy", "hold"), ("hold", "sit")}:
                continue
            q = [d["q_unitree"] for d in run]
            target = [d["final_target_unitree"] for d in run]
            tilt = [d["tilt_deg"] for d in run if d.get("tilt_deg") is not None]
            episode += 1
            row = {
                "episode": episode,
                "change": f"{came_from}->{mode}",
                "seconds": round((run[-1]["t_mono_ns"] - run[0]["t_mono_ns"]) / 1e9, 2),
                "kp": run[0]["kp"],
                "kd": run[0]["kd"],
                "target_minus_q_before": round(
                    largest(before["final_target_unitree"], before["q_unitree"]), 3
                ),
                "target_minus_q_first": round(largest(target[0], q[0]), 3),
                "target_minus_q_max": round(max(map(largest, target, q)), 3),
                "target_moved": round(max(largest(t, target[0]) for t in target), 3),
                "joints_moved": round(max(largest(x, q[0]) for x in q), 3),
                "tilt_max_deg": round(max(tilt), 1) if tilt else None,
            }
            print(json.dumps(row))


if __name__ == "__main__":
    main()
