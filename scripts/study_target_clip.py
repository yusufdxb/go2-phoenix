"""What the 0.175 rad target clip of the ROS 2 nodes on main does to the released policies.

The nodes on main cut every joint target to 0.175 rad around the measured position. The hardware runs
of October and November used a torque limit instead. Same policies, same simulated robot, both ways.

    python scripts/study_target_clip.py --out docs/evidence/2026-12-23_target_clip/results.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from phoenix.playground.session import Session
from phoenix.sim2real.safety import MAX_DELTA_PER_STEP_RAD, per_step_clip_array
from phoenix.sim2sim.plant import PlantSettings

PAIRS = {"walk-a": "mark-short", "walk-b": "mark-short", "walk-c": "mark-short", "walk-tall": "mark-tall", "walk-tall-fast": "mark-tall"}  # fmt: skip


def case(job: tuple[str, float, bool]) -> dict:
    walk, friction, clip = job
    s = Session(walk, PAIRS[walk], PlantSettings(joint_friction=friction))
    m, step = s.manager, s.plant.step
    m.request("stand_up")
    s.run_until("walk", 8.0)
    cut = []

    def clipped(targets, kp, kd):  # what lowcmd_bridge_node does before it sends
        t = per_step_clip_array(targets, s.plant.sim.joint_pos(), MAX_DELTA_PER_STEP_RAD)
        cut.append(bool(np.any(t != targets)))
        step(t if clip else targets, kp, kd)

    s.plant.step = clipped
    t0 = m.time
    s.run(5.0)
    row = {"walk": walk, "joint_friction": friction, "limit": "clip" if clip else "torque"}
    row |= {"stand_height_m": round(s.plant.sim.base_height(), 3)}
    row |= {"stand_ticks_cut": round(float(np.mean(cut)), 2)}
    row |= {"stood_5_s": not m.fault}
    x0 = float(s.plant.sim.data.qpos[0])
    s.run(4.0, (0.3, 0.0, 0.0))
    row |= {"walk_ratio": round((float(s.plant.sim.data.qpos[0]) - x0) / 1.2, 2)}
    m.request("mark")
    s.run_until("mark", 7.0)
    entered = m.owner == "mark"
    while m.owner == "mark" and not m.fault:
        s.tick()
    return row | {"mark_done": entered and not m.fault and not m.locked, "fault": m.fault,
                  "fault_after_s": round(_fault_time(m) - t0, 2) if m.fault else None}


def _fault_time(m) -> float:
    return next(e["t"] for e in m.events if e["event"] == "fault")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(case, product(PAIRS, (0.0, 1.0, 1.5), (False, True))))
    for r in rows:
        print(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"label": "Simulation (MuJoCo) only", "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
