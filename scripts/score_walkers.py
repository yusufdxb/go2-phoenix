"""Score any exported walker the way ``phoenix bench`` scores the released ones.

    python scripts/score_walkers.py policy.onnx other.onnx --stance h25 [--out scores.json]

Prints the share of the command each policy covers in MuJoCo with the fitted joint friction.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from phoenix.artifacts import sha256_file
from phoenix.playground import bench

STANCES = {"h25": "walk-a", "tall": "walk-tall"}


def score(job: tuple[str, str, str]) -> dict:
    path, stance, command = job
    start = bench._start

    def start_with(walk, mark, plant):  # the released bundle gives stance and gains, the file the net
        s = bench.Session(walk, mark, plant, walk_onnx=path)
        s.manager.request("stand_up")
        s.run_until("walk", 8.0)
        s.run(2.0)
        return s

    bench._start = start_with
    try:
        r = bench.walk_case((STANCES[stance], "fitted joint friction", command))
    finally:
        bench._start = start
    return {**r, "policy": path}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("onnx", nargs="+")
    p.add_argument("--stance", choices=list(STANCES), default="h25")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(score, [(f, a.stance, c) for f in a.onnx for c in bench.COMMANDS]))
    out = {}
    for f in a.onnx:
        mine = {r["command"]: r for r in rows if r["policy"] == f}
        print(f, " ".join(f"{c}: {r['ratio']:.2f}{' FELL' if r['fell'] else ''}" for c, r in mine.items()))  # fmt: skip
        out[f] = {"sha256": sha256_file(f), **{c: [r["ratio"], r["fell"]] for c, r in mine.items()}}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
