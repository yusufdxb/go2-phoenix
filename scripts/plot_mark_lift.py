"""docs/figures/mark_lift.png: the leg lift of MARK on the robot and in the simulator.

Both curves use the same measurement, forward kinematics from the joint angles. Needs matplotlib.
"""

from __future__ import annotations

import importlib.util
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phoenix.artifacts import REPO_ROOT
from phoenix.playground.session import Session
from phoenix.skills import TRANSITIONS, Transition

EVIDENCE = REPO_ROOT / "docs/evidence/2026-11-05_mark_hardware"
PANELS = (
    ("Short stance", ("walk-a", "mark-short"), ("short_stand_1", "short_stand_2", "short_walk")),
    ("Tall stance", ("walk-tall", "mark-tall"), ("tall_1", "tall_2")),
)


def _rr_height():
    spec = importlib.util.spec_from_file_location("recompute", EVIDENCE / "recompute.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.rr_height


def simulate(walk: str, mark: str) -> tuple[np.ndarray, np.ndarray]:
    """The same hard switch into MARK as on the robot."""
    table = {**TRANSITIONS, ("walk", "mark"): Transition(gate=True)}
    s = Session(walk, mark, transitions=table)
    s.manager.request("stand_up")
    s.run_until("walk", 8.0)
    s.run(1.0)
    s.manager.request("mark")
    s.run_until("mark", 8.0)
    q = []
    while s.manager.owner == "mark":
        q.append(s.plant.sim.joint_pos())
        s.tick()
    return 0.02 * np.arange(len(q)), np.array(q)


def main() -> None:
    height = _rr_height()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True, dpi=200)
    for ax, (title, policies, runs) in zip(axes, PANELS, strict=True):
        t, q = simulate(*policies)
        h = height(q)
        ax.plot(t, 100 * (h - h[t < 1.0].mean()), color="#b9bdc2", lw=6, solid_capstyle="round")
        for r in runs:
            z = np.load(EVIDENCE / "telemetry" / f"{r}.npz")
            meta = json.loads((EVIDENCE / "telemetry" / f"{r}.json").read_text())
            t0, t1 = (0.02 * next(k for k, p in meta["phase_log"] if p == w)
                      for w in ("MARK", "RESUME_BLEND"))  # fmt: skip
            w = (z["t"] > t0) & (z["t"] < t1)
            tr, hr = z["t"][w] - t0, height(z["q"][w])
            ax.plot(tr, 100 * (hr - hr[tr < 1.0].mean()), color="#17181a", lw=1.1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", color="#17181a")
        ax.set_xlabel("Seconds since MARK took the joints", color="#4a4d52")
        ax.set_xlim(0, 11.5)
        ax.set_ylim(-1.5, 24.5)
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.grid(axis="y", color="#e6e8ea", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#4a4d52")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b9bdc2")
        n = {3: "three", 2: "two"}[len(runs)]
        ax.plot([6.9, 7.5], [22.6, 22.6], color="#17181a", lw=1.1)
        ax.text(7.75, 22.6, f"Robot, {n} runs", va="center", color="#17181a")
        ax.plot([6.9, 7.5], [20.1, 20.1], color="#b9bdc2", lw=6, solid_capstyle="round")
        ax.text(7.75, 20.1, "MuJoCo", va="center", color="#17181a")
    axes[0].set_ylabel("Rear-right foot, cm", color="#4a4d52")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(REPO_ROOT / "docs/figures/mark_lift.png", facecolor="white")


if __name__ == "__main__":
    main()
