"""Phase 0 (stand up) + the learned sequence, as one vectorised episode runner (Isaac-only).

Phase 0 reproduces the stand-up that ran on the real GO2, not a new mechanism:

* ``ActuatorGate`` STANDUP (``phoenix.sim2real.actuator_gate``, bridge
  ``--standup-s 2.0``): from the MEASURED posture, a linear ramp
  ``(1 - a) q0 + a q_stand`` (clipped to the hard limits) over ``standup_s`` at
  kp 60 / kd 5;
* the measured-state check of ``phoenix.sim2real.handoff.HandoffMonitor`` (the
  repository's handoff criteria, evaluated per env with the real class) while the
  stance is held at kp 60 / kd 5. One threshold differs from the class default and
  is passed explicitly: ``max_q_error_rad`` 0.05 -> 0.15, because a PD stance at kp
  60 / kd 5 settles 0.096 rad away from q_stand under gravity (MuJoCo GO2,
  scripts/mark_phase0_sag.py -> results/mark/phase0_sag.json; a zero-offset PD
  at the policy gains kp 25 sags 0.246 rad, so the policy must hold the stance
  with its own offsets) and the 0.05 default (documented in
  handoff.py as an untested engineering choice) can never pass. A base-height
  check (>= ``min_stand_height_m``) is added: the class has none and "stood up"
  must mean the trunk is up;
* the frozen hardware handover: the first POLICY tick steps kd to 0.5 and kp blends
  60 -> 25 linearly over ``handover_s`` (actuator_gate.handover_s, 2026-10-04 desk
  gate). The policy holds the stance (mark clock frozen in PRE) during the blend.
* a second stability check UNDER THE POLICY (same criteria, stance error vs the
  default pose) sustained ``policy_stand_check_ticks``; only then does the mark
  clock start (``MarkPhaseCommand.start_sequence``).

Per-env motor-strength DR is kept: every gain is ``nominal x the env's factor``.

Sim-only adaptations, measured in Isaac on 2026-10-20 (32 to 64 envs, seed 101,
results/mark/phase0_*), each a departure from the hardware values above:

* ``standup_kd`` 5 -> 2. Isaac evaluates the PD explicitly once per 5 ms physics
  step; the real GO2 runs it in motor firmware. At kd 5 (and 3) the stand-up
  oscillates at the joint velocity limit: 0/32 stood with DR off, 28 % fell. kd 2
  stood 28/32, kd 1 9/32 (too little damping to settle in the window).
* ``handoff_max_q_error_rad`` 0.20 and ``handoff_max_dq_rad_s`` 1.0. With DR on at
  kd 2 the failing envs were marginal: static sag 0.150 to 0.177 rad (0.85x motors,
  +3 kg) and a residual limit cycle of 0.55 to 0.73 rad/s (kd 2 plus 1 to 4 step
  actuator latency). Each threshold is the worst measured value plus margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from phoenix.sim2real.go2_model import (
    JOINT_POSITION_LIMITS_RAD,
    POLICY_JOINT_ORDER,
    UNITREE_EXAMPLE_FOLDED_POSE,
    UNITREE_MOTOR_ORDER,
)
from phoenix.sim2real.handoff import HandoffCriteria, HandoffMonitor, HandoffSample
from phoenix.sim2real.handover import blend_kp, blend_target
from phoenix.velocity.mdp import as_torch

from .mdp import ARMED_ATTR
from .spec import COMMAND_NAME

DEPLOY_KP, DEPLOY_KD = 25.0, 0.5

S_SETTLE, S_RAMP, S_VERIFY, S_HANDOVER, S_POLICY_CHECK, S_SEQUENCE, S_FAILED = range(7)
PC_CRITERIA = ("qerr", "dq", "gyro", "tilt", "negz")
STAGE_NAMES = ("settle", "ramp", "verify", "handover", "policy_check", "sequence", "standup_failed")

FOLDED_POSE: dict[str, float] = dict(
    zip(UNITREE_MOTOR_ORDER, UNITREE_EXAMPLE_FOLDED_POSE, strict=True)
)


@dataclass(frozen=True)
class Phase0Params:
    settle_s: float = 1.0
    standup_s: float = 2.0
    standup_kp: float = 60.0
    standup_kd: float = 2.0
    handover_s: float = 1.0
    verify_timeout_s: float = 3.0
    policy_check_timeout_s: float = 3.0
    policy_check_ticks: int = 25
    handoff_max_q_error_rad: float = 0.20
    handoff_max_dq_rad_s: float = 1.0
    min_stand_height_m: float = 0.25
    folded_base_z_m: float = 0.10
    folded_joint_noise_rad: float = 0.05
    folded_yaw_range_rad: float = 3.14159


class MarkEpisodeRunner:
    """Drives N envs from the folded pose through Phase 0 and the learned sequence.

    ``policy(obs) -> raw action`` is called every step for all envs; envs still in
    Phase 0 get the stand-up action instead (``(target - default) / 0.25``).
    """

    def __init__(
        self, env: Any, policy: Any, params: Phase0Params | None = None, clip_actions: float = 100.0
    ):
        self.env = env
        self.policy = policy
        self.p = params or Phase0Params()
        self.clip = float(clip_actions)
        self.N = env.num_envs
        self.dev = env.device
        self.dt = env.step_dt
        self.robot = env.scene["robot"]
        names = list(self.robot.joint_names)
        if tuple(names) != POLICY_JOINT_ORDER:
            raise RuntimeError(f"articulation order {names} != policy order")
        self.names = names
        # the articulation's default pose = the spec stance (init_state; pose contract v2)
        self.q_stand = torch.as_tensor(self.robot.data.default_joint_pos, device=self.dev)[0].clone()
        self.q_fold = torch.tensor([FOLDED_POSE[n] for n in names], device=self.dev)
        self.lo = torch.tensor([JOINT_POSITION_LIMITS_RAD[n][0] for n in names], device=self.dev)
        self.hi = torch.tensor([JOINT_POSITION_LIMITS_RAD[n][1] for n in names], device=self.dev)
        self.cmd = env.command_manager.get_term(COMMAND_NAME)
        self.criteria = HandoffCriteria(
            max_q_error_rad=self.p.handoff_max_q_error_rad, max_dq_rad_s=self.p.handoff_max_dq_rad_s
        )
        self.stage = torch.full((self.N,), S_SETTLE, dtype=torch.long, device=self.dev)
        self.stage_t = torch.zeros(self.N, device=self.dev)
        self.q0 = self.q_fold.repeat(self.N, 1)
        self.handoff_step = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
        self.sequence_step = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
        self.standup_fail_reason: list[str | None] = [None] * self.N
        self.step_count = 0
        self._capture_dr_factors()

    # --------------------------------------------------------------- gains
    def _capture_dr_factors(self) -> None:
        self.fac = {}
        for name, act in self.robot.actuators.items():
            self.fac[name] = (act.stiffness / DEPLOY_KP).clone(), (act.damping / DEPLOY_KD).clone()

    def _set_gains(self, kp: torch.Tensor, kd: torch.Tensor) -> None:
        """kp, kd: (N,) per-env nominal gains; scaled by each env's per-joint DR factor."""
        for name, act in self.robot.actuators.items():
            fk, fd = self.fac[name]
            act.stiffness[:] = fk * kp[:, None]
            act.damping[:] = fd * kd[:, None]

    def _gains_for_stage(self) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.p
        kp = torch.full((self.N,), p.standup_kp, device=self.dev)
        kd = torch.full((self.N,), p.standup_kd, device=self.dev)
        policy = self.stage >= S_HANDOVER
        policy &= self.stage != S_FAILED
        alpha = self._handover_alpha()
        kp = torch.where(policy, blend_kp(alpha, p.standup_kp, DEPLOY_KP), kp)
        kd = torch.where(policy, torch.full_like(kd, DEPLOY_KD), kd)
        return kp, kd

    def _handover_alpha(self) -> torch.Tensor:
        since = (self.step_count - self.handoff_step).float() * self.dt
        return torch.clamp(since / self.p.handover_s, 0.0, 1.0)

    def _handover_action(self, action: torch.Tensor) -> torch.Tensor:
        """The policy action re-expressed so its target blends from q_stand with the gains
        (actuator_gate.handover_target_blend): the torque the gate commands on hardware."""
        a = self._handover_alpha()[:, None]
        q_stand = self.q_stand[None, :]
        target = blend_target(a, q_stand, q_stand + 0.25 * action, self.p.standup_kp, DEPLOY_KP)
        return (target - q_stand) / 0.25

    # --------------------------------------------------------------- reset
    def reset_folded(self, seed: int) -> torch.Tensor:
        import random

        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        random.seed(seed)
        env = self.env
        env.reset()
        ids = torch.arange(self.N, device=self.dev)
        q = (
            self.q_fold[None, :]
            + (torch.rand(self.N, 12, device=self.dev) * 2 - 1) * self.p.folded_joint_noise_rad
        )
        q = torch.clamp(q, self.lo + 0.01, self.hi - 0.01)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        root = as_torch(self.robot.data.root_pos_w).clone()
        yaw = (torch.rand(self.N, device=self.dev) * 2 - 1) * self.p.folded_yaw_range_rad
        quat = torch.stack(
            [torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)],
            1,
        )
        root[:, 2] = env.scene.env_origins[:, 2] + self.p.folded_base_z_m
        pose = torch.cat([root, quat], dim=1)
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(self.N, 6, device=self.dev), env_ids=ids
        )
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=0.0)
        self._capture_dr_factors()
        setattr(env, ARMED_ATTR, torch.zeros(self.N, dtype=torch.bool, device=self.dev))
        self.cmd.freeze(ids)
        self.stage[:] = S_SETTLE
        self.stage_t[:] = 0.0
        self.handoff_step[:] = -1
        self.sequence_step[:] = -1
        self.standup_fail_reason = [None] * self.N
        self.monitors = [
            HandoffMonitor(self.names, self.q_stand.cpu().numpy(), self.criteria)
            for _ in range(self.N)
        ]
        self.policy_good = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        # policy-check diagnostics: ticks each criterion failed, and its best (smallest) value
        self.pc_fail = torch.zeros(self.N, 5, dtype=torch.long, device=self.dev)
        self.pc_best = torch.full((self.N, 5), float("inf"), device=self.dev)
        self.step_count = 0
        self._set_gains(*self._gains_for_stage())
        # the action manager's last action becomes the folded hold, so the first obs is consistent
        return env.observation_manager.compute()

    # ---------------------------------------------------------------- step
    def _measured(self) -> dict[str, torch.Tensor]:
        d = self.robot.data
        return {
            "q": as_torch(d.joint_pos),
            "dq": as_torch(d.joint_vel),
            "gyro": as_torch(d.root_ang_vel_b),
            "grav": as_torch(d.projected_gravity_b),
            "z": as_torch(d.root_pos_w)[:, 2] - self.env.scene.env_origins[:, 2],
        }

    def _advance_phase0(self, m: dict[str, torch.Tensor]) -> None:
        p, dt = self.p, self.dt
        self.stage_t += dt
        # settle -> ramp: q0 = MEASURED posture at the ramp start (as the gate does)
        go = (self.stage == S_SETTLE) & (self.stage_t >= p.settle_s)
        if bool(go.any()):
            self.q0[go] = torch.clamp(m["q"][go], self.lo, self.hi)
            self.stage[go] = S_RAMP
            self.stage_t[go] = 0.0
        done = (self.stage == S_RAMP) & (self.stage_t >= p.standup_s)
        if bool(done.any()):
            self.stage[done] = S_VERIFY
            self.stage_t[done] = 0.0
        ver = (self.stage == S_VERIFY).nonzero().flatten().tolist()
        if ver:
            q, dq, gy, gr, z = (m[k][ver].cpu().numpy() for k in ("q", "dq", "gyro", "grav", "z"))
            for j, i in enumerate(ver):
                st = self.monitors[i].update(
                    HandoffSample(
                        t_ns=self.step_count * 20_000_000,
                        q=q[j],
                        dq=dq[j],
                        gyro_body=gy[j],
                        projected_gravity=gr[j],
                        lowstate_age_s=0.0,
                        imu_age_s=0.0,
                        estop_ok=True,
                        deadman_ok=True,
                        fix_stand_complete=True,
                        fix_stand_aborted=False,
                        faults=(
                            () if z[j] >= p.min_stand_height_m else (f"base_height_{z[j]:.3f}m",)
                        ),
                    )
                )
                if st.ready:
                    self.stage[i] = S_HANDOVER
                    self.stage_t[i] = 0.0
                    self.handoff_step[i] = self.step_count
                elif float(self.stage_t[i]) >= p.verify_timeout_s:
                    self.stage[i] = S_FAILED
                    self.standup_fail_reason[i] = "verify_timeout:" + ";".join(st.failing)
        # handover -> policy check once the kp blend is done
        hdone = (self.stage == S_HANDOVER) & (self.stage_t >= p.handover_s)
        if bool(hdone.any()):
            self.stage[hdone] = S_POLICY_CHECK
            self.stage_t[hdone] = 0.0
        pc = self.stage == S_POLICY_CHECK
        if bool(pc.any()):
            c = self.criteria
            tilt = torch.acos(torch.clamp(-m["grav"][:, 2], -1.0, 1.0))
            vals = torch.stack(
                (
                    (m["q"] - self.q_stand).abs().amax(1),
                    m["dq"].abs().amax(1),
                    torch.linalg.norm(m["gyro"], dim=1),
                    tilt,
                    -m["z"],
                ),
                1,
            )
            lim = torch.tensor(
                (c.max_q_error_rad, c.max_dq_rad_s, c.max_gyro_rad_s, c.max_tilt_rad,
                 -p.min_stand_height_m),
                device=self.dev,
            )
            ok = vals <= lim
            good = ok.all(1)
            self.pc_fail += (pc[:, None] & ~ok).long()
            self.pc_best = torch.where(pc[:, None], torch.minimum(self.pc_best, vals), self.pc_best)
            self.policy_good = torch.where(
                pc & good, self.policy_good + 1, torch.zeros_like(self.policy_good)
            )
            start = pc & (self.policy_good >= p.policy_check_ticks)
            if bool(start.any()):
                ids = start.nonzero().flatten()
                self.cmd.start_sequence(ids, delay_s=0.0)
                self.stage[start] = S_SEQUENCE
                self.stage_t[start] = 0.0
                self.sequence_step[start] = self.step_count
            late = pc & ~start & (self.stage_t >= p.policy_check_timeout_s)
            for i in late.nonzero().flatten().tolist():
                self.stage[i] = S_FAILED
                self.standup_fail_reason[i] = "policy_stand_check_timeout:" + ";".join(
                    f"{n}_{int(self.pc_fail[i, k])}x_best{float(self.pc_best[i, k]):.3f}"
                    for k, n in enumerate(PC_CRITERIA)
                    if int(self.pc_fail[i, k]) > 0
                )

    def phase0_action(self) -> torch.Tensor:
        """Stand-up target as a raw action for every env (used only where stage < HANDOVER or FAILED)."""
        a = torch.clamp(self.stage_t / self.p.standup_s, 0.0, 1.0)[:, None]
        ramp = torch.clamp((1 - a) * self.q0 + a * self.q_stand[None, :], self.lo, self.hi)
        target = torch.where(
            (self.stage == S_SETTLE)[:, None], self.q_fold[None, :].expand_as(ramp), ramp
        )
        target = torch.where(
            ((self.stage == S_VERIFY) | (self.stage == S_FAILED))[:, None],
            self.q_stand[None, :].expand_as(ramp),
            target,
        )
        return (target - self.q_stand[None, :]) / 0.25

    def step(self, obs: torch.Tensor) -> tuple[torch.Tensor, dict]:
        m = self._measured()
        self._advance_phase0(m)
        with torch.inference_mode():
            raw = self.policy(obs)
        policy_env = (self.stage >= S_HANDOVER) & (self.stage != S_FAILED)
        action = torch.where(
            policy_env[:, None],
            self._handover_action(raw.clamp(-self.clip, self.clip)),
            self.phase0_action(),
        )
        setattr(self.env, ARMED_ATTR, policy_env.clone())
        self._set_gains(*self._gains_for_stage())
        obs_dict, rew, terminated, truncated, extras = self.env.step(action)
        self.step_count += 1
        return obs_dict["policy"], {
            "action": action,
            "raw": raw,
            "policy_env": policy_env,
            "terminated": terminated,
            "truncated": truncated,
        }
