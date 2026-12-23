"""The published benchmark: every released policy, in MuJoCo, on robots it was not trained on.

Three parts. ``walk``: one command at a time on fixed robots, so the numbers can be read against the
hardware trial. ``push``: a sideways velocity step while standing. ``sequence``: stand up, walk, stop,
MARK, walk, sit, on randomized robots. ``phoenix bench`` reruns it and compares with ``benchmarks/v1.json``.
Simulation only.
"""

from __future__ import annotations

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from phoenix.artifacts import REPO_ROOT, policies
from phoenix.sim2sim.plant import PlantSettings
from phoenix.skills import SETS

from .session import CONTROL_DT, Session

REFERENCE = REPO_ROOT / "benchmarks" / "v1.json"
PLANTS = {
    "fitted joint friction": PlantSettings(),
    "no joint friction": PlantSettings(joint_friction=0.0),
    "slippery floor": PlantSettings(foot_friction=0.35),
    "3 kg payload": PlantSettings(payload_kg=3.0),
}
#: name: (command, seconds). The first is the command of the hardware trial of 2026-10-20.
COMMANDS = {
    "forward 0.3": ((0.3, 0.0, 0.0), 4.0),
    "forward 0.6": ((0.6, 0.0, 0.0), 4.0),
    "sideways 0.2": ((0.0, 0.2, 0.0), 4.0),
    "turn 0.5": ((0.0, 0.0, 0.5), 3.0),
}
PUSHES = (0.4, 0.8, 1.2, 1.6)
SEQUENCE_EPISODES = 40
#: How far a rerun may differ. Rates are counted in episodes; contact simulation is chaotic, so another
#: MuJoCo version may tip a borderline one.
TOLERANCE = {"ratio": 0.05, "rate": 0.10}


def _start(walk: str, mark: str | None, plant: PlantSettings) -> Session:
    s = Session(walk, mark, plant)
    s.manager.request("stand_up")
    s.run_until("walk", 8.0)
    s.run(2.0)
    return s


def walk_case(job: tuple[str, str, str]) -> dict[str, Any]:
    pid, plant, command = job
    c, seconds = COMMANDS[command]
    s = _start(pid, None, PLANTS[plant])
    d = s.plant.sim.data
    x0, yaw0, e0 = d.qpos[:3].copy(), _yaw(d.qpos[3:7]), s.plant.energy_j
    yaw, prev, err, tilt = 0.0, yaw0, [], 0.0
    for k in range(round((seconds + 0.5) / CONTROL_DT)):  # the last half second is the stop
        on = k * CONTROL_DT < seconds
        s.run(CONTROL_DT, c if on else (0.0, 0.0, 0.0))
        if s.manager.fault:
            break
        now = _yaw(d.qpos[3:7])
        yaw, prev = yaw + _wrap(now - prev), now
        tilt = max(tilt, s.plant.sim.tilt())
        if on and k * CONTROL_DT >= 1.0:
            v = s.plant.sim.lin_vel_body()
            err.append([v[0] - c[0], v[1] - c[1], s.plant.sim.gyro_body()[2] - c[2]])
    dx = d.qpos[:2] - x0[:2]
    along = np.array([dx[0] * np.cos(yaw0) + dx[1] * np.sin(yaw0), dx[1] * np.cos(yaw0) - dx[0] * np.sin(yaw0)])  # fmt: skip
    axis = int(np.argmax(np.abs(c)))
    done = yaw if axis == 2 else float(along[axis])
    dist = float(np.hypot(*dx))
    mass = float(np.sum(s.plant.sim.model.body_mass))
    rms = np.sqrt(np.mean(np.square(err), axis=0)) if err else np.full(3, np.nan)
    return {
        "policy": pid, "plant": plant, "command": command,
        "ratio": round(done / (c[axis] * seconds), 3),
        "rms_error": [round(float(v), 3) for v in rms],
        "max_tilt_deg": round(float(np.degrees(tilt)), 1),
        "cost_of_transport": round((s.plant.energy_j - e0) / (mass * 9.81 * dist), 2) if axis < 2 and dist > 0.2 else None,
        "fell": bool(s.manager.fault),
    }  # fmt: skip


def push_case(job: tuple[str, float, int]) -> dict[str, Any]:
    pid, dv, k = job
    s = _start(pid, None, PlantSettings())
    a = 2 * np.pi * k / 8
    s.plant.push(dv * np.cos(a), dv * np.sin(a))
    s.run(3.0)
    return {"policy": pid, "push": dv, "direction": k, "fell": bool(s.manager.fault)}


def sequence_case(job: tuple[str, int]) -> dict[str, Any]:
    name, seed = job
    r = np.random.default_rng(1_000_000 + seed)
    plant = PlantSettings(
        foot_friction=float(r.uniform(0.5, 1.0)), joint_friction=float(r.uniform(0.5, 1.5)),
        payload_kg=float(r.uniform(0.0, 2.0)), motor_strength=float(r.uniform(0.85, 1.15)),
        latency_steps=int(r.integers(0, 5)),
    )  # fmt: skip
    vx, wz = float(r.uniform(0.2, 0.4)), float(r.uniform(-0.3, 0.3))
    s = _start(SETS[name]["walk"], SETS[name]["mark"], plant)
    m = s.manager
    s.run(3.0, (vx, 0.0, wz))
    m.request("mark")
    log = s.run_until("mark", 7.0)
    marked, rest, lift = m.owner == "mark", s.plant.foot_heights()[3], 0.0
    while m.owner == "mark" and not m.fault:
        log.append(s.tick())
        lift = max(lift, float(s.plant.foot_heights()[3] - rest))
    mark_ok = marked and not m.locked and not m.fault
    if m.locked:
        m.acknowledge()
    s.run(1.0)
    s.run(3.0, (vx, 0.0, 0.0))
    walked = not m.fault
    m.request("sit")
    s.run_until("idle", 12.0)
    return {
        "set": name, "seed": seed, "mark": mark_ok, "lift_m": round(lift, 3),
        "walked_again": walked, "sat_down": m.owner == "idle" and not m.fault,
        "complete": mark_ok and walked and m.owner == "idle" and not m.fault,
        "fault": m.fault,
    }  # fmt: skip


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def run(jobs: int, quick: bool = False) -> dict[str, Any]:
    walkers = [p.id for p in policies().values() if p.skill == "walk"]
    plants = list(PLANTS)[:1] if quick else list(PLANTS)
    pushes, dirs = (PUSHES[1:2], range(0, 8, 4)) if quick else (PUSHES, range(8))
    n = 3 if quick else SEQUENCE_EPISODES
    with ProcessPoolExecutor(jobs) as ex:
        a = ex.map(walk_case, [(w, p, c) for w in walkers for p in plants for c in COMMANDS])
        b = ex.map(push_case, [(w, v, k) for w in walkers for v in pushes for k in dirs])
        c = ex.map(sequence_case, [(s, k) for s in SETS for k in range(n)], chunksize=2)
        walk, push, seq = list(a), list(b), list(c)
    out: dict[str, Any] = {"walk": walk, "push": {}, "sequence": {}}
    for w in walkers:
        for v in pushes:
            r = [x["fell"] for x in push if x["policy"] == w and x["push"] == v]
            out["push"][f"{w} {v}"] = {"stood": len(r) - sum(r), "of": len(r)}
    for s in SETS:
        r = [x for x in seq if x["set"] == s]
        out["sequence"][s] = {
            "of": len(r),
            **{k: sum(x[k] for x in r) for k in ("complete", "mark", "walked_again", "sat_down")},
            "lift_m_median": round(float(np.median([x["lift_m"] for x in r])), 3),
            "faults": sorted(x["fault"] for x in r if x["fault"]),
        }
    return out


def compare(got: dict[str, Any], ref: dict[str, Any]) -> list[str]:
    """Differences beyond TOLERANCE, over the cases both have."""
    bad = []
    want = {(w["policy"], w["plant"], w["command"]): w for w in ref["walk"]}
    for g in got["walk"]:
        w = want.get(key := (g["policy"], g["plant"], g["command"]))
        if w and (g["fell"] != w["fell"] or abs(g["ratio"] - w["ratio"]) > TOLERANCE["ratio"]):
            bad.append(f"{', '.join(key)}: {g['ratio']}, published {w['ratio']}")
    for part, key in (("push", "stood"), ("sequence", "complete")):
        for name, g in got[part].items():
            w = ref[part].get(name)
            if (
                w
                and g["of"] == w["of"]
                and abs(g[key] - w[key]) > max(1, TOLERANCE["rate"] * w["of"])
            ):
                bad.append(f"{part} {name}: {g[key]}/{g['of']}, published {w[key]}/{w['of']}")
    return bad


def show(r: dict[str, Any]) -> None:
    names = list(dict.fromkeys(w["policy"] for w in r["walk"]))
    print("\nShare of the command covered (1.00 is on command, F: fell)")
    for plant in dict.fromkeys(w["plant"] for w in r["walk"]):
        print(f"\n  {plant:22}" + "".join(f"{n:>16}" for n in names))
        for c in COMMANDS:
            row = {w["policy"]: w for w in r["walk"] if w["plant"] == plant and w["command"] == c}
            cells = (f"{row[n]['ratio']:.2f}{' F' if row[n]['fell'] else ''}" for n in names)
            print(f"  {c:22}" + "".join(f"{x:>16}" for x in cells))
    print("\nStill standing after a push, eight directions")
    for k, v in r["push"].items():
        print(f"  {k:22}{v['stood']}/{v['of']}")
    print("\nStand up, walk, stop, MARK, walk, sit, on randomized robots")
    for k, v in r["sequence"].items():
        print(f"  {k:22}{v['complete']}/{v['of']} complete, MARK {v['mark']}/{v['of']}, median lift {100 * v['lift_m_median']:.0f} cm")  # fmt: skip


def main(a: Any) -> int:
    import mujoco

    r = run(a.jobs or max(1, (os.cpu_count() or 2) // 2), a.quick)
    show(r)
    doc = {
        "label": "Simulation (MuJoCo) only",
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "policies": {p.id: p.sha256 for p in policies().values()},
        **r,
    }  # fmt: skip
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    if not REFERENCE.is_file():
        return 0
    ref = json.loads(REFERENCE.read_text())
    if ref["policies"] != doc["policies"]:
        print("\nThe policies are not the published ones; no comparison.")
        return 1
    bad = compare(r, ref)
    print("\n" + ("Differs from the published results:\n  " + "\n  ".join(bad) if bad
                  else "Matches the published results (benchmarks/v1.json)."))  # fmt: skip
    return 1 if bad else 0
