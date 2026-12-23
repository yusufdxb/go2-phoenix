#!/usr/bin/env python3
"""What the GO2 does in MuJoCo for each way the motor bridge can answer a loss of control.

    PYTHONPATH=src python3 scripts/sim_fault_response.py --xml .../unitree_go2/go2.xml --onnx policy.onnx

Simulation only. ``--xml`` is the MuJoCo Menagerie model of the GO2 (not in this repository),
``--onnx`` the 45-input walking policy of docs/evidence/2026-10-20_abc_hardware, arm A (not public).
The motors get tau = kp (q* - q) + kd (0 - dq), as in the LowCmd message, from commands at 50 Hz.
One JSON object per case on stdout: [lowest, highest] over the moments in the gait at which control
was lost. ``sag_mm_1s`` is how much lower the trunk is after one second.
"""

from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np

from phoenix.sim2real.authority import Response
from phoenix.sim2real.motor_crc import PHOENIX_FOR_MOTOR

#: The bridge counts in Unitree's motor order, this script in the policy's.
MOTOR = np.array([PHOENIX_FOR_MOTOR[k] for k in range(12)])
JOINTS = [
    f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in "FL FR RL RR".split()
]
DEFAULT = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
TORQUE = np.array([23.7] * 8 + [45.4] * 4)
SCALE = np.r_[np.full(3, 0.2), np.ones(3), np.ones(3), np.ones(12), np.full(12, 0.05), np.ones(12)]
TICK = 0.02
RESPONSES = {
    "retarget": "target = measured posture on every tick, kp 20 kd 1 (the hold until now)",
    "hold_entry": "target = posture measured at the loss, stays, kp 20 kd 1 (as in the recordings)",
    "bridge_hold": "what the bridge sends with --after-loss hold",
    "bridge_lower": "the same with --after-loss lower",
    "bridge_lower_frozen": "lower, but nothing is sent from 1.5 to 2 s and the motors go limp",
    "damp": "kp 0 kd 2",
    "limp": "no torque: what silence did on the robot, reported once, lying",
    "last": "last command stays in the motors, kp 25 kd 0.5: what silence would do otherwise",
}
#: A second writer that holds a stand at kp 60 kd 5: how much of each 20 ms tick is ours.
OTHERS = {
    "other_500hz": 0.1,
    "other_50hz": 0.5,
    "other_500hz_unseen": 0.1,
    "other_50hz_unseen": 0.5,
}


class Robot:
    def __init__(self, xml: str, onnx: str, friction: float) -> None:
        spec = mujoco.MjSpec.from_file(xml)
        if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms):
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], friction=[0.8, 0.02, 0.01]
            )
        for geom in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(geom)  # looks only
        for mesh in list(spec.meshes):
            spec.delete(mesh)
        for key in list(spec.keys):
            spec.delete(key)
        while spec.actuators:
            spec.delete(spec.actuators[0])
        self.m = spec.compile()
        self.m.opt.timestep = 0.002
        ids = [self.m.joint(n).id for n in JOINTS]
        self.qi = np.array([self.m.jnt_qposadr[i] for i in ids])
        self.vi = np.array([self.m.jnt_dofadr[i] for i in ids])
        self.m.dof_frictionloss[self.vi] = friction
        self.d = mujoco.MjData(self.m)
        import onnxruntime

        self.net = onnxruntime.InferenceSession(onnx, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = [0, 0, 0.33]
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.qi] = DEFAULT
        self.last = np.zeros(12)

    @property
    def q(self):
        return self.d.qpos[self.qi].copy()

    @property
    def dq(self):
        return self.d.qvel[self.vi].copy()

    def rotation(self):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.d.qpos[3:7])
        return r.reshape(3, 3)

    def tilt(self) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, self.rotation()[2, 2]))))

    def act(self, command) -> np.ndarray:
        gravity = self.rotation().T @ np.array([0, 0, -1.0])
        obs = (
            np.r_[self.d.qvel[3:6], gravity, command, self.q - DEFAULT, self.dq, self.last] * SCALE
        )
        name = self.net.get_inputs()[0].name
        out = self.net.run(None, {name: obs.astype(np.float32)[None]})[0][0]
        self.last = out.astype(float)
        return DEFAULT + 0.25 * self.last

    def step(self, target, kp, kd, ours=1.0) -> None:
        steps = round(TICK / self.m.opt.timestep)
        for k in range(steps):
            if k >= ours * steps:  # the newest frame wins
                target, kp, kd = DEFAULT, 60.0, 5.0
            tau = kp * (target - self.q) - kd * self.dq
            self.d.qfrc_applied[self.vi] = np.clip(tau, -TORQUE, TORQUE)
            mujoco.mj_step(self.m, self.d)


class Bridge:
    """The shipped response, fed like in the bridge."""

    def __init__(self, held, mode, others) -> None:
        self.response = Response(20.0, 1.0, TICK, mode)
        self.response.drove(held[MOTOR].astype(np.float32), 0)
        self.response.lost(0)
        self.others = others

    def __call__(self, t, robot):
        now = round((t + TICK) * 1e9)
        up = float(robot.rotation()[2, 2])
        command = self.response.command(now, robot.q[MOTOR], now, up, self.others)
        if command is None:
            return robot.q, 0.0, 0.0
        target = np.empty(12)
        target[MOTOR] = command[0]
        return target, *command[1:]


def answer(name, entry, held, others):
    """A function of the time since the loss and the robot: (target, kp, kd)."""
    if name.startswith("bridge"):
        bridge = Bridge(held, "hold" if name == "bridge_hold" else "lower", others)
        if name != "bridge_lower_frozen":
            return bridge
        return lambda t, r: (r.q, 0.0, 0.0) if 1.5 <= t < 2.0 else bridge(t, r)
    return {
        "retarget": lambda t, r: (r.q, 20.0, 1.0),
        "hold_entry": lambda t, r: (entry, 20.0, 1.0),
        "damp": lambda t, r: (r.q, 0.0, 2.0),
        "limp": lambda t, r: (r.q, 0.0, 0.0),
        "last": lambda t, r: (held, 25.0, 0.5),
    }[name]


def run(robot, response, command, phase, clip, other=None, seconds=5.0) -> dict:
    robot.reset()
    ticks = round((2.0 + phase) / TICK)
    for i in range(ticks):
        target = robot.act(command if i > 50 else (0.0, 0.0, 0.0))
        q = robot.q
        if clip:
            target = np.clip(target, q - clip, q + clip)
        robot.step(target, 25.0, 0.5)
    held, entry, z0 = target, robot.q, robot.d.qpos[2]
    z, tilt, speed, torque, moved, push = [], [], [], [], [], []
    # With "unseen" the bridge does not know about the other writer.
    respond = answer(response, entry, held, other is not None and "unseen" not in other)
    for i in range(round(seconds / TICK)):
        target, kp, kd = respond(i * TICK, robot)
        push.append(float(kp * np.abs(target - robot.q).max()))
        robot.step(target, kp, kd, ours=OTHERS.get(other, 1.0))
        torque.append(float(np.abs(robot.d.qfrc_applied[robot.vi]).max()))
        moved.append(float(np.abs(robot.q - entry).max()))
        z.append(robot.d.qpos[2])
        tilt.append(robot.tilt())
        speed.append(robot.d.qvel[2])
    low = next((i * TICK for i, h in enumerate(z) if h < 0.15), None)
    return {
        "response": response,
        "other_writer": other,
        "command": list(command),
        "clip_rad": clip,
        "phase_s": round(phase, 3),
        "height_m": round(float(z0), 3),
        "sag_mm_1s": round(1000 * float(z0 - z[49]), 1),
        "joints_moved_1s": round(max(moved[:50]), 3),
        "fastest_fall_mps": round(-float(min(speed)), 2),
        "s_to_trunk_below_15cm": low,
        "height_end_m": round(float(z[-1]), 3),
        "max_tilt_deg": round(max(tilt), 1),
        "max_torque_nm": round(max(torque), 1),
        "max_push_nm": round(max(push), 1),
        "end_tilt_deg": round(tilt[-1], 1),
    }


def summary(rows: list[dict]) -> dict:
    same = ("response", "other_writer", "command", "clip_rad")
    out = {k: rows[0][k] for k in same} | {"runs": len(rows)}
    out["toppled"] = sum(row["max_tilt_deg"] > 45 for row in rows)
    for k in rows[0]:
        values = [row[k] for row in rows if row[k] is not None]
        if k not in same and k != "phase_s":
            out[k] = [min(values), max(values)] if values else None
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--xml", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--friction", type=float, default=0.3, help="joint friction in N m")
    p.add_argument("--phases", type=int, default=20, help="moments within the gait")
    p.add_argument(
        "--clip",
        type=float,
        default=0.175,
        help="limit of the policy's targets around the measured posture before the loss, rad; 0: none",
    )
    args = p.parse_args()
    robot = Robot(args.xml, args.onnx, args.friction)
    for command in ((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.0, 0.5)):
        cases = [(r, None) for r in RESPONSES]
        cases += [("bridge_lower", o) for o in OTHERS]
        for response, other in cases:
            rows = [
                run(robot, response, command, 0.05 * k, args.clip, other)
                for k in range(args.phases)
            ]
            print(json.dumps({"friction_nm": args.friction, **summary(rows)}), flush=True)


if __name__ == "__main__":
    main()
