"""Recompute every number of this page from the telemetry in telemetry/. Needs numpy and phoenix.

    python docs/evidence/2026-11-05_mark_hardware/recompute.py            # print
    python docs/evidence/2026-11-05_mark_hardware/recompute.py --check    # and compare with results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from phoenix.sim2real.leg_odometry import LEGS, foot_positions_body

HERE = Path(__file__).parent
RUNS = ("short_stand_1", "short_stand_2", "short_walk", "tall_1", "tall_2")
RR = LEGS.index("RR")


def rr_height(q: np.ndarray) -> np.ndarray:
    """Distance of the rear-right foot from the plane through the three support feet (m).

    From the joint encoders. On a flat floor that plane is the floor, however the body tilts.
    """
    f = np.asarray(foot_positions_body(np.asarray(q, dtype=np.float64)))
    a, b, c = (f[:, i] for i in range(4) if i != RR)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign(n[:, 2:3])
    return np.sum((f[:, RR] - a) * n, axis=1)


def switch(t, dq, target, kp, kd, q, ts) -> dict[str, float]:
    """-60 to +300 ms around a switch: 10 ms joint acceleration, 20 ms target and torque steps."""
    w = (t >= ts - 0.06) & (t <= ts + 0.30)
    t, dq, target, q = t[w], dq[w], target[w], q[w]
    tau = kp[w, None] * (target - q) - kd[w, None] * dq

    def step(x: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        j = np.searchsorted(t, t + dt)
        ok = j < len(t)
        return x[j[ok]] - x[ok], t[j[ok]] - t[ok]

    a, dt = step(dq, 0.01)
    return {
        "peak_acc": round(float(np.abs(a / dt[:, None]).max()), 0),
        "target_step": round(float(np.abs(step(target, 0.0199)[0]).max()), 2),
        "torque_step": round(float(np.abs(step(tau, 0.0199)[0]).max()), 1),
    }


def analyse(name: str) -> dict:
    z = np.load(HERE / "telemetry" / f"{name}.npz")
    meta = json.loads((HERE / "telemetry" / f"{name}.json").read_text())
    t, q = z["t"], z["q"]
    phase = {p: 0.02 * k for k, p in reversed(meta["phase_log"])}
    mark, back = phase["MARK"], phase["RESUME_BLEND"]
    h = rr_height(q)
    before, lift = (t > mark) & (t < mark + 1.0), (t > mark) & (t < back)
    rise = h - h[before].mean()
    args = (t, z["dq"], z["target"], z["kp"], z["kd"], q)
    policy = z["mode"] == "policy"
    out = {
        "lift_mm": round(1000 * float(rise[lift].max())),
        "raised_s": round(float(_time_above(t[lift], rise[lift], 0.10)), 2),
        "max_tilt_deg": round(float(np.nanmax(z["tilt_deg"][policy])), 1),
        "into_mark": switch(*args, mark),
        "out_of_mark": switch(*args, back),
        "final_phase": meta["final_phase"],
        "walked_again": meta["walked_again"],
        "overruns": meta["loop_overruns"],
        "latency_p99_ms": meta["step_latency_ms"]["p99"],
    }
    return out


def _time_above(t: np.ndarray, x: np.ndarray, level: float) -> float:
    return float(np.sum(np.diff(t)[(x > level)[:-1]]))


if __name__ == "__main__":
    got = {r: analyse(r) for r in RUNS}
    for r, v in got.items():
        print(f"{r:14} {v}")
    f = HERE / "results.json"
    if "--check" in sys.argv:
        want = json.loads(f.read_text())
        print("matches results.json" if got == want else "DIFFERS from results.json")
        raise SystemExit(got != want)
    if "--write" in sys.argv:
        f.write_text(json.dumps(got, indent=1) + "\n")
