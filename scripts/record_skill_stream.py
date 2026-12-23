"""Record the sensor stream the equivalence test replays (tests/fixtures/skills/).

Runs the walk, MARK, walk supervisor of the hardware runs in closed loop in MuJoCo and stores what the
robot could measure on every tick. tests/test_skills_equivalence.py feeds the stream to that supervisor
and to the SkillManager and compares their joint targets.

    python scripts/record_skill_stream.py --walk walk-a --mark mark-short
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from phoenix.artifacts import REPO_ROOT, get_policy
from phoenix.mark.composite import CompositePlan, Phase, WalkMarkSupervisor
from phoenix.mark.policy_core import load_onnx_policy
from phoenix.mark.spec import spec_from_dict
from phoenix.sim2sim.plant import Plant, PlantSettings


def record(walk: str, mark: str, *, push_at: int | None = None) -> dict[str, np.ndarray]:
    w, m = get_policy(walk), get_policy(mark)
    sup = WalkMarkSupervisor(
        spec_from_dict(m.json("spec.json")),
        load_onnx_policy(w.onnx),
        load_onnx_policy(m.onnx),
        plan=CompositePlan(mark_abort_tilt_rad=0.20, abort_blend_ticks=1),
    )
    plant = Plant(PlantSettings(latency_steps=2))
    plant.reset(sup.walker.default_q, 0.36)
    for _ in range(75):
        plant.step(sup.walker.default_q, 60.0, 2.0)
    rows: dict[str, list] = {"gyro": [], "quat": [], "q": [], "dq": []}
    done = 0
    for k in range(1500):
        s = plant.sim
        sens = (s.gyro_body(), s.base_quat_wxyz(), s.joint_pos(), s.joint_vel())
        for name, v in zip(rows, sens, strict=True):
            rows[name].append(v)
        out = sup.step(gyro_body=sens[0], quat_wxyz=sens[1], joint_pos=sens[2], joint_vel=sens[3])
        if out.targets is None:
            break
        plant.step(out.targets, 25.0, 0.5)
        if k == push_at:
            plant.push(0.0, 1.6)
        done += out.phase in (Phase.DONE, Phase.MARK_ABORTED)
        if done > 25:
            break
    print(f"{walk} + {mark}: {len(rows['q'])} ticks, {[p for _, p in sup.log]}")
    return {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--walk", default="walk-a")
    p.add_argument("--mark", default="mark-short")
    p.add_argument("--push-at", type=int, default=None, help="tick of a sideways push, 1.6 m/s")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    tag = f"{a.walk}_{a.mark}" + ("" if a.push_at is None else "_pushed")
    out = a.out or REPO_ROOT / "tests/fixtures/skills" / f"{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **record(a.walk, a.mark, push_at=a.push_at))


if __name__ == "__main__":
    main()
