"""Apply the rule of PREREGISTRATION.md to scores.json. Standard library only."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent


def mean(x: list[float]) -> float:
    return sum(x) / len(x)


def main() -> None:
    s = json.loads((HERE / "scores.json").read_text())
    for name in ("forward 0.3", "turn 0.5"):
        arm = {a: [v[name][0] for k, v in s.items() if k[0] == a] for a in "ABCD"}
        a, f, d = mean(arm["A"]), mean(arm["B"] + arm["C"]), arm["D"]
        mid = (a + f) / 2
        verdict = "supported" if max(d) < mid else "refuted" if mean(d) >= mid else "unclear"
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in arm.items()))
        print(f"  midpoint of A and B/C {mid:.3f}, mean of D {mean(d):.3f}: {verdict}")


if __name__ == "__main__":
    main()
