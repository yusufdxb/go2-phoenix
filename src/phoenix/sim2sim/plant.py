"""The MuJoCo GO2 used by the playground and the benchmark, with settings that can change live.

Same plant as ``build_plant`` in ``scripts/mark_sim2sim.py`` (real_go2 profile, the training motor
limits, five PD substeps per 5 ms, joint friction fitted to the hardware walks); a test holds the two
together. Here friction, payload, motor strength, latency and pushes can be changed while it runs.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from phoenix.physics.joint_friction import FrictionModel
from phoenix.velocity.contract import JOINT_ORDER

from .dc_motor import GO2_DC_MOTOR, dc_motor_torque
from .model import PROFILE_REAL
from .mujoco_runner import CONTROL_DT, DECIMATION, MujocoGo2

PD_SUBSTEPS = 5
FEET = ("FL", "FR", "RL", "RR")


@dataclass(frozen=True)
class PlantSettings:
    foot_friction: float = 0.8
    #: Multiple of the joint friction fitted to the hardware walks. 0 is the frictionless joint most
    #: simulators assume.
    joint_friction: float = 1.0
    payload_kg: float = 0.0
    #: Scale on the motor stiffness and damping: a weak battery, a warm motor.
    motor_strength: float = 1.0
    #: Delay between a target and its torque, in physics steps of 5 ms.
    latency_steps: int = 0

    LIMITS = {
        "foot_friction": (0.1, 1.5),
        "joint_friction": (0.0, 2.5),
        "payload_kg": (0.0, 8.0),
        "motor_strength": (0.5, 1.3),
        "latency_steps": (0, 8),
    }

    def __post_init__(self) -> None:
        for name, (lo, hi) in self.LIMITS.items():
            v = getattr(self, name)
            if not (math.isfinite(v) and lo <= v <= hi):
                raise ValueError(f"{name} must be in [{lo}, {hi}], got {v}")
        if int(self.latency_steps) != self.latency_steps:
            raise ValueError("latency_steps must be an integer")


class Plant:
    """Step it with joint targets and gains; read what the robot could measure, and the truth."""

    def __init__(self, settings: PlantSettings | None = None) -> None:
        from phoenix.velocity.env_cfg import (
            CALF_EFFORT_LIMIT_NM,
            CALF_VELOCITY_LIMIT_RAD_S,
            HIP_THIGH_EFFORT_LIMIT_NM,
            HIP_THIGH_VELOCITY_LIMIT_RAD_S,
        )

        calf = np.array([j.endswith("calf_joint") for j in JOINT_ORDER])
        eff = np.where(calf, CALF_EFFORT_LIMIT_NM, HIP_THIGH_EFFORT_LIMIT_NM)
        vel = np.where(calf, CALF_VELOCITY_LIMIT_RAD_S, HIP_THIGH_VELOCITY_LIMIT_RAD_S)
        self.torque_limit = eff
        motor = dataclasses.replace(
            GO2_DC_MOTOR, effort_limit=eff, saturation_effort=eff, velocity_limit=vel
        )
        self.settings = settings or PlantSettings()
        self.sim = MujocoGo2(
            profile=PROFILE_REAL, foot_friction=self.settings.foot_friction, motor=motor
        )
        m, idx = self.sim.model, self.sim.idx
        m.actuator_ctrlrange[np.asarray(idx.actuator_id)[calf]] = np.array([-1.0, 1.0]) * (
            CALF_EFFORT_LIMIT_NM + 0.2
        )
        m.opt.timestep = m.opt.timestep / PD_SUBSTEPS
        self._base_mass = float(m.body_mass[idx.base_body_id])
        self._fric = FrictionModel.hw_fit()
        self._coulomb = np.asarray(self._fric.coulomb(JOINT_ORDER), dtype=float)
        self._viscous = np.asarray(self._fric.viscous(JOINT_ORDER), dtype=float)
        self._queue: deque[np.ndarray] = deque()
        self.torque = np.zeros(12)
        self.energy_j = 0.0
        #: Set to a list to collect (joint velocity, torque) every 5 ms, close to the 390 Hz of the
        #: robot's own bridge log.
        self.trace: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.apply(self.settings)

    # ------------------------------------------------------------------ settings
    def apply(self, s: PlantSettings) -> None:
        """Change the plant now. Safe between control ticks."""
        m, idx = self.sim.model, self.sim.idx
        for g in idx.foot_geom_ids:
            m.geom_friction[g, 0] = s.foot_friction
        dof = np.asarray(idx.dof_adr)
        self._load = float(self._fric.load_coeff) * s.joint_friction
        m.dof_frictionloss[dof] = self._coulomb * s.joint_friction
        m.dof_damping[dof] = self._viscous * s.joint_friction
        m.dof_solref[dof, 0] = 2.0 * m.opt.timestep
        mass = self._base_mass + s.payload_kg
        if m.body_mass[idx.base_body_id] != mass:
            m.body_mass[idx.base_body_id] = mass
            q, v = self.sim.data.qpos.copy(), self.sim.data.qvel.copy()
            self.sim._mj.mj_setConst(m, self.sim.data)  # uses qpos0, so put the state back
            self.sim.data.qpos[:], self.sim.data.qvel[:] = q, v
            self.sim._mj.mj_forward(m, self.sim.data)
        self.settings = s

    def reset(self, joint_pos: np.ndarray, base_height: float) -> None:
        self.sim.reset(base_height)
        self.sim.data.qpos[self.sim.idx.qpos_adr] = joint_pos
        self.sim._mj.mj_forward(self.sim.model, self.sim.data)
        self._queue.clear()
        self.torque, self.energy_j = np.zeros(12), 0.0

    # ------------------------------------------------------------------ stepping
    def step(self, targets: np.ndarray, kp: float, kd: float) -> None:
        """One 20 ms control tick."""
        s, sim, m, d = self.settings, self.sim, self.sim.model, self.sim.data
        sim.motor = dataclasses.replace(
            sim.motor, stiffness=kp * s.motor_strength, damping=kd * s.motor_strength
        )
        dof, act = sim.idx.dof_adr, sim.idx.actuator_id
        base = self._coulomb * s.joint_friction
        for _ in range(DECIMATION):
            self._queue.append(np.asarray(targets, dtype=np.float64))
            while len(self._queue) > s.latency_steps + 1:
                self._queue.popleft()
            q_des = self._queue[0]
            for _ in range(PD_SUBSTEPS):
                dq = sim.joint_vel()
                _, tau = dc_motor_torque(q_des, sim.joint_pos(), dq, sim.motor)
                if self._load:
                    m.dof_frictionloss[dof] = base + self._load * np.abs(tau)
                d.ctrl[act] = tau
                sim._mj.mj_step(m, d)
                self.energy_j += float(np.sum(np.maximum(tau * dq, 0.0))) * m.opt.timestep
            if self.trace is not None:
                self.trace.append((sim.joint_vel(), tau))
        self.torque = tau

    def push(self, dvx: float, dvy: float) -> None:
        """Change the base velocity at once, in the world frame (m/s)."""
        self.sim.push([dvx, dvy, 0.0])

    # ------------------------------------------------------------------ truth, for scoring only
    def foot_contacts(self) -> list[bool]:
        sim, f6 = self.sim, np.zeros(6)
        force, floor = np.zeros(4), sim.idx.floor_geom_id
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            for k, g in enumerate(sim.idx.foot_geom_ids):
                if pair == {g, floor}:
                    sim._mj.mj_contactForce(sim.model, sim.data, i, f6)
                    force[k] += abs(f6[0])
        return [bool(x > 1.0) for x in force]

    def foot_heights(self) -> np.ndarray:
        g = list(self.sim.idx.foot_geom_ids)
        return self.sim.data.geom_xpos[g, 2] - self.sim.model.geom_size[g, 0]


__all__ = ["CONTROL_DT", "FEET", "Plant", "PlantSettings"]
