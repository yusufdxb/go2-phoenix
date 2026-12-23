"""Recompute the walking trial from the tape readings. Plain Python, no packages."""
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

walks = {"A": [], "B": [], "C": []}
for line in Path(__file__).with_name("operator_tape_readings.jsonl").read_text().splitlines():
    row = json.loads(line)
    walks[row["arm"]].append(row["mean_fwd_m"])

for arm in "BC":
    pool = walks["A"] + walks[arm]
    gap = abs(mean(walks["A"]) - mean(walks[arm]))
    splits = [set(c) for c in combinations(range(8), 4)]
    diffs = [abs(mean(pool[i] for i in s) - mean(pool[i] for i in range(8) if i not in s)) for s in splits]
    p = sum(d >= gap - 1e-9 for d in diffs) / len(diffs)
    print(f"A {mean(walks['A']):.2f} m, {arm} {mean(walks[arm]):.2f} m, p = {p:.3f}")
