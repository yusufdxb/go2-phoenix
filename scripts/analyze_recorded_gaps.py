#!/usr/bin/env python3
"""How old the inputs of the motor bridge got while a policy drove the robot.

    python3 scripts/analyze_recorded_gaps.py bridge.jsonl... > recorded_gaps.json

Reads the tick log of the October bridge, which is not in this repository. Ages are the ones that
the bridge logged on the robot's computer, over all its ticks with the policy in control.
"""

import json
import sys

import numpy as np


def main() -> None:
    ages = {"joint targets": [], "deadman": [], "robot state": []}
    keys = ("cmd_age_s", "estop_age_s", "lowstate_age_s")
    runs, seconds = 0, 0.0
    for path in sys.argv[1:]:
        last = None
        drove = False
        with open(path) as f:
            for line in f:
                if '"record":"tick"' not in line:
                    continue
                d = json.loads(line)
                if d["mode"] != "policy" or not d["live"]:
                    last = None
                    continue
                now = d["t_mono_ns"] / 1e9
                seconds += now - last if last else 0.0
                last, drove = now, True
                for values, key in zip(ages.values(), keys, strict=True):
                    if d[key] is not None:
                        values.append(d[key])
        runs += drove
    out = {"runs": runs, "seconds_with_the_policy_in_control": round(seconds, 1)}
    for name, values in ages.items():
        out[name] = {
            "ticks": len(values),
            "median_s": round(float(np.median(values)), 4),
            "longest_s": round(max(values), 4),
            "over_0.2_s": sum(v > 0.2 for v in values),
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
