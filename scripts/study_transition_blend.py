"""How long should the walker's targets blend into MARK's? A paired simulation study.

On the robot the switch from walking to MARK was a hard one: a joint target stepped by up to 0.26 rad
in 20 ms. The way back has always blended over 15 ticks and shows no spike. Arms: 0 (the hardware runs),
5, 10, 15 and 25 ticks. Every arm meets the same randomized robots, floors and headings.

Rule, fixed before the run: take the shortest blend whose peak joint acceleration at the switch is within
10 % of the lowest arm, provided its falls and failed MARKs exceed those of 0 ticks by no more than one
episode in each stance. If none qualifies, the default stays 0.

    python scripts/study_transition_blend.py --episodes 60 --jobs 10 \\
        --out docs/evidence/2026-12-23_transition_blend/results.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phoenix.playground.session import Session
from phoenix.sim2sim.plant import PlantSettings
from phoenix.skills import TRANSITIONS, Transition

ARMS = (0, 5, 10, 15, 25)
SETS = {"short": ("walk-a", "mark-short"), "tall": ("walk-tall", "mark-tall")}
SAMPLE_S = 0.005


def draw(seed: int) -> tuple[PlantSettings, np.ndarray, float, float]:
    r = np.random.default_rng(seed)
    s = PlantSettings(
        foot_friction=float(r.uniform(0.5, 1.0)),
        joint_friction=float(r.uniform(0.5, 1.5)),
        payload_kg=float(r.uniform(0.0, 2.0)),
        motor_strength=float(r.uniform(0.85, 1.15)),
        latency_steps=int(r.integers(0, 5)),
    )
    return s, r.uniform(-0.03, 0.03, 12), float(r.uniform(0.2, 0.4)), float(r.uniform(1.5, 2.5))


def switch_metrics(trace: list, tick0: int, targets: np.ndarray, kp: float) -> dict[str, float]:
    """The window and the 10 ms difference of the hardware analysis: -60 to +300 ms at the switch."""
    n = 4  # physics steps per tick
    a, b = (tick0 - 3) * n, (tick0 + 15) * n
    dq = np.array([t[0] for t in trace[a:b]])
    tau = np.array([t[1] for t in trace[a:b]])
    step = np.abs(np.diff(targets[tick0 - 3 : tick0 + 16], axis=0))
    return {
        "peak_acc": float(np.abs(dq[2:] - dq[:-2]).max() / (2 * SAMPLE_S)),
        "peak_vel": float(np.abs(dq).max()),
        "torque_step": float(np.abs(tau[n:] - tau[:-n]).max()),
        "target_step": float(step.max()),
    }


def episode(job: tuple[str, int, int]) -> dict:
    name, arm, seed = job
    settings, noise, vx, walk_s = draw(seed)
    table = {**TRANSITIONS, ("walk", "mark"): Transition(gate=True, blend_ticks=arm)}
    s = Session(*SETS[name], settings, transitions=table)
    s.plant.sim.data.qpos[s.plant.sim.idx.qpos_adr] += noise
    m, s.plant.trace = s.manager, []
    row = {"set": name, "arm": arm, "seed": seed, "mark_done": False, "fell": False}
    m.request("stand_up")
    log = s.run_until("walk", 8.0)
    log += s.run(2.0)
    log += s.run(walk_s, (vx, 0.0, 0.0))
    m.request("mark")
    log += s.run_until("mark", 7.0)
    if m.owner != "mark":
        return {**row, "refused": True, "fell": bool(m.fault), "outcome": m.fault or "gate"}
    k0 = len(log) - 1
    lift = 0.0
    while m.owner == "mark" and not m.fault:
        log.append(s.tick())
        lift = max(lift, float(s.plant.foot_heights()[3]))
    done = not m.locked and not m.fault
    log += s.run(1.0)
    log += s.run(2.0, (vx, 0.0, 0.0))
    t = np.array([x.targets for x in log])
    row.update(switch_metrics(s.plant.trace, k0, t, 25.0))
    row.update(
        refused=False,
        mark_done=done,
        fell=bool(m.fault),
        lift_m=lift,
        outcome=m.fault or m.locked or "done",
    )
    return row


def summarize(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for name in SETS:
        for arm in ARMS:
            r = [x for x in rows if x["set"] == name and x["arm"] == arm]
            ran = [x for x in r if not x["refused"]]
            med = {
                k: float(np.median([x[k] for x in ran]))
                for k in ("peak_acc", "torque_step", "target_step", "peak_vel", "lift_m")
            }
            out[f"{name}/{arm}"] = {
                "episodes": len(r),
                "refused": len(r) - len(ran),
                "mark_done": sum(x["mark_done"] for x in r),
                "fell": sum(x["fell"] for x in r),
                **{k: round(v, 4) for k, v in med.items()},
                "peak_acc_p90": round(float(np.percentile([x["peak_acc"] for x in ran], 90)), 1),
            }
    return out


def choose(summary: dict) -> int:
    ok = []
    for arm in ARMS[1:]:
        good = True
        for name in SETS:
            c, z = summary[f"{name}/{arm}"], summary[f"{name}/0"]
            low = min(summary[f"{name}/{a}"]["peak_acc"] for a in ARMS)
            good &= c["peak_acc"] <= 1.1 * low
            good &= c["fell"] <= z["fell"] + 1 and c["mark_done"] >= z["mark_done"] - 1
        if good:
            ok.append(arm)
    return min(ok) if ok else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    jobs = [(n, arm, a.seed + i) for n in SETS for arm in ARMS for i in range(a.episodes)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(episode, jobs, chunksize=4))
    s = summarize(rows)
    for k, v in s.items():
        print(f"{k:9s} {v}")
    print("chosen blend:", choose(s), "ticks")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"label": "Simulation (MuJoCo) only", "seed": a.seed, "chosen_ticks": choose(s)}
    a.out.write_text(json.dumps({**doc, "summary": s, "episodes": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
