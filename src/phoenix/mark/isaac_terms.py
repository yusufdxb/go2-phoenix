"""Isaac Lab manager terms of PHOENIX-MARK (Isaac-only module: imports torch / isaaclab).

* :class:`MarkPhaseCommand` owns the per-env phase clock, the per-env curriculum
  stage, the reference signals (:mod:`.reference`) and the per-episode success
  accumulators (:mod:`.metrics`). Its ``command`` is the 13-D mark part of the
  actor observation.
* :class:`MarkCurriculum` gates the global stage on the finished episodes' stage
  success and fall rates (:class:`phoenix.mark.spec.MarkCurriculumSpec`).
* :func:`push_by_stage` is the interval shove, scaled per env by its stage.

The evaluation drives the same command term through :meth:`MarkPhaseCommand.freeze`
(hold the clock in PRE while FIX_STAND and the handoff run) and
:meth:`MarkPhaseCommand.start_sequence`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase
from isaaclab.utils import configclass

from phoenix.sim2real.go2_model import JOINT_TORQUE_LIMITS_NM
from phoenix.velocity.mdp import as_torch

from . import metrics as mm
from .mdp import geometry
from .reference import reference
from .spec import LEGS, PHASE_INDEX, MarkTaskSpec, spec_from_dict

ENV_CURRICULUM_ATTR = "phoenix_mark_curriculum"
#: Phase-level pass flags logged by :class:`MarkCurriculum` (see ``phase_outcomes``).
PHASE_RATE_KEYS: tuple[str, ...] = ("pre_quiet", "shift", "lift", "recovery")


def _ids(env: Any, env_ids: Any) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(env.device).long()
    return torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)


class MarkPhaseCommand(CommandTerm):
    cfg: MarkPhaseCommandCfg

    def __init__(self, cfg: MarkPhaseCommandCfg, env: Any):
        super().__init__(cfg, env)
        spec: MarkTaskSpec = spec_from_dict(cfg.spec)
        self.spec = spec
        self.pose = spec.pose
        self.timing = spec.timing
        self.succ = spec.success
        n, dev = self.num_envs, self.device
        robot = env.scene["robot"]
        self.robot = robot
        names = list(robot.joint_names)
        self.lift_joint_ids = [names.index(j) for j in self.pose.lifted_joint_names()]
        self.lift_index = LEGS.index(self.pose.lifted_leg)
        self.torque_limits = torch.tensor([JOINT_TORQUE_LIMITS_NM[j] for j in names], device=dev)
        self.lift_default = torch.tensor(
            [self.pose.lifted_joint_default()[j] for j in self.pose.lifted_joint_names()],
            device=dev,
        )
        st = spec.curriculum.stages
        self.stage_table = torch.tensor(
            [[s.shift, s.amplitude, s.hold_s[0], s.hold_s[1], s.push_scale] for s in st], device=dev
        )
        self.num_levels = len(st)
        self.global_level = (
            int(spec.curriculum.start_level) if spec.curriculum.enabled else self.num_levels - 1
        )
        self.replay_fraction = (
            float(spec.curriculum.replay_fraction) if spec.curriculum.enabled else 0.0
        )
        self.level = torch.full((n,), self.global_level, dtype=torch.long, device=dev)
        self.is_replay = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shift_scale = torch.zeros(n, device=dev)
        self.amplitude = torch.zeros(n, device=dev)
        self.push_scale = torch.zeros(n, device=dev)
        self.hold_s = torch.full((n,), float(self.timing.hold_s[0]), device=dev)
        self.pre_s = torch.full((n,), float(self.timing.pre_s[0]), device=dev)
        self.start_xy = torch.zeros(n, 2, device=dev)
        self.t = torch.full((n,), -1.0, device=dev)
        self.frozen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.forced_hold_s: float | None = None
        self.acc = {k: torch.zeros(n, device=dev) for k in mm.ACC_KEYS}
        self.completed = torch.zeros(n, dtype=torch.bool, device=dev)
        #: Phase 0 policy-check bookkeeping in PRE: current and best quiet streak (steps)
        self.pre_streak = torch.zeros(n, device=dev)
        self.pre_best = torch.zeros(n, device=dev)
        self._completion_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self._command = torch.zeros(n, 13, device=dev)
        self.ref: dict[str, torch.Tensor] = {}
        self._refresh_reference()

    # ------------------------------------------------------------ properties
    @property
    def command(self) -> torch.Tensor:
        return self._command

    def sequence_end_s(self) -> torch.Tensor:
        return (
            self.timing.shift_s
            + self.timing.raise_s
            + self.hold_s
            + self.timing.lower_s
            + self.timing.recover_s
        )

    def completion_event(self) -> torch.Tensor:
        return self._completion_now

    # ------------------------------------------------------- eval controls
    def set_level(self, level: int) -> None:
        self.global_level = int(max(0, min(self.num_levels - 1, level)))

    def freeze(self, env_ids: Any = None) -> None:
        """Hold the clock in PRE (t = -1) until :meth:`start_sequence`."""
        self.frozen[_ids(self._env, env_ids)] = True
        self._refresh_reference()

    def start_sequence(self, env_ids: Any, delay_s: float) -> None:
        """Unfreeze: PRE ends ``delay_s`` from now (the policy holds the stance until then)."""
        ids = _ids(self._env, env_ids)
        now = self._env.episode_length_buf[ids].float() * self._env.step_dt
        self.pre_s[ids] = now + float(delay_s)
        self.frozen[ids] = False
        self._refresh_reference()

    # ------------------------------------------------------------- CommandTerm
    def _resample_command(self, env_ids: Sequence[int]) -> None:
        ids = _ids(self._env, env_ids)
        k = ids.numel()
        if k == 0:
            return
        dev = self.device
        lvl = torch.full((k,), self.global_level, dtype=torch.long, device=dev)
        replay = torch.zeros(k, dtype=torch.bool, device=dev)
        if self.global_level > 0 and self.replay_fraction > 0:
            replay = torch.rand(k, device=dev) < self.replay_fraction
            lvl = torch.where(replay, torch.randint(0, self.global_level, (k,), device=dev), lvl)
        self.level[ids] = lvl
        self.is_replay[ids] = replay
        row = self.stage_table[lvl]
        self.shift_scale[ids] = row[:, 0]
        self.amplitude[ids] = row[:, 1]
        u = torch.rand(k, device=dev)
        hold = row[:, 2] + (row[:, 3] - row[:, 2]) * u
        if self.forced_hold_s is not None:
            hold = torch.full_like(hold, float(self.forced_hold_s))
        self.hold_s[ids] = hold
        self.push_scale[ids] = row[:, 4]
        lo, hi = self.timing.pre_s
        self.pre_s[ids] = lo + (hi - lo) * torch.rand(k, device=dev)
        self.start_xy[ids] = as_torch(self.robot.data.root_pos_w)[ids, :2]
        for v in self.acc.values():
            v[ids] = 0.0
        self.completed[ids] = False
        self.pre_streak[ids] = 0.0
        self.pre_best[ids] = 0.0
        self._completion_now[ids] = False
        # time_left is sampled by the base class from resampling_time_range (huge): one draw per episode

    def _refresh_reference(self) -> None:
        t = self._env.episode_length_buf.float() * self._env.step_dt - self.pre_s
        t = torch.where(self.frozen, torch.full_like(t, -1.0), t)
        self.t = t
        self.ref = reference(
            t, self.hold_s, self.shift_scale, self.amplitude, self.timing, self.pose
        )
        self._command = torch.cat(
            [
                self.ref["phase_onehot"],
                self.ref["progress"][:, None],
                self.ref["lift_ref"] - self.lift_default[None, :],
                self.ref["airborne"].float()[:, None],
                self.ref["shift_weight"][:, None],
            ],
            dim=1,
        )

    def _update_command(self) -> None:
        self._refresh_reference()

    def _update_metrics(self) -> None:
        """Accumulate this step's success evidence (for envs that did not just reset)."""
        env = self._env
        live = (env.episode_length_buf > 0).float()
        g = geometry(env)
        ref, s = self.ref, self.succ
        ph = ref["phase"]
        hold = (ph == PHASE_INDEX["HOLD"]).float() * live
        support = torch.ones_like(g["contact"][:, 0])
        for i in range(4):
            if i != self.lift_index:
                support = support & g["contact"][:, i]
        lift_ok = mm.lift_step_ok_math(g["lift_clearance"], g["lift_outward"], self.amplitude, s)
        self.acc["n_hold"] += hold
        self.acc["n_hold_lift_ok"] += hold * lift_ok.float()
        self.acc["n_hold_support_ok"] += hold * support.float()
        full_shift = ((ref["shift_weight"] >= 0.99) & (self.shift_scale > 0)).float() * live
        self.acc["n_shift"] += full_shift
        self.acc["n_shift_ok"] += (
            full_shift * (g["support_margin"] >= s.min_support_margin_m).float()
        )
        t_post = self.t - self.sequence_end_s()
        in_win = (t_post >= s.recovery_settle_s) & (
            t_post < s.recovery_settle_s + s.recovery_window_s
        )
        d = self.robot.data
        q_err = (as_torch(d.joint_pos) - as_torch(d.default_joint_pos)).abs().amax(dim=1)
        speed = torch.linalg.norm(as_torch(d.root_lin_vel_b)[:, :2], dim=1)
        rec = mm.recovered_now_math(g["contact"], q_err, g["tilt"], speed, s)
        dq_max = as_torch(d.joint_vel).abs().amax(dim=1)
        gyro = torch.linalg.norm(as_torch(d.root_ang_vel_b), dim=1)
        quiet = mm.quiet_now_math(q_err, dq_max, gyro, g["tilt"], s)
        in_pre = (ph == PHASE_INDEX["PRE"]) & (live > 0)
        self.pre_streak = mm.streak_update_math(self.pre_streak, quiet, in_pre)
        self.pre_best = torch.maximum(self.pre_best, self.pre_streak)
        w = in_win.float() * live
        self.acc["n_rec"] += w
        self.acc["n_rec_ok"] += w * rec.float()
        # completion event: the first step at/after the window's end, stage success so far
        closed = (
            (t_post >= s.recovery_settle_s + s.recovery_window_s) & ~self.completed & (live > 0)
        )
        ok = mm.stage_success_math(
            self.acc, self.amplitude, self.shift_scale, torch.zeros_like(closed), s, env.step_dt
        )
        self._completion_now = closed & ok
        self.completed |= closed

    def phase_outcomes(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-phase pass flags of finished episodes (logging; stage success is separate)."""
        acc = {k: v[env_ids] for k, v in self.acc.items()}
        return {
            "pre_quiet": self.pre_best[env_ids] >= self.succ.stand_check_ticks,
            "shift": mm.shift_ok_math(acc, self.succ),
            "lift": mm.lift_ok_math(acc, self.succ),
            "recovery": mm.recovery_ok_math(acc, self.succ, self._env.step_dt),
        }

    def stage_success(self, env_ids: torch.Tensor, fell: torch.Tensor) -> torch.Tensor:
        acc = {k: v[env_ids] for k, v in self.acc.items()}
        return mm.stage_success_math(
            acc,
            self.amplitude[env_ids],
            self.shift_scale[env_ids],
            fell,
            self.succ,
            self._env.step_dt,
        )


@configclass
class MarkPhaseCommandCfg(CommandTermCfg):
    class_type: type = MarkPhaseCommand
    #: MarkTaskSpec.to_dict()
    spec: dict = None  # type: ignore[assignment]
    #: one draw per episode; the clock is the episode time, never resampled mid-episode
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)


class MarkCurriculum(ManagerTermBase):
    """Global-level gate (reads finished episodes BEFORE the command term resets them)."""

    def __init__(self, cfg: Any, env: Any):
        super().__init__(cfg, env)
        spec = spec_from_dict(cfg.params["spec"])
        self.cur = spec.curriculum
        self.window = self.cur.window_episodes(env.num_envs)
        self.n = 0
        self.n_success = 0
        self.n_fell = 0
        self.history: list[dict] = []
        self._last = {"success_rate": 0.0, "fall_rate": 0.0, "replay_success_rate": 0.0}
        self._replay = [0, 0]
        #: per-phase pass counts over the same window (current-level episodes)
        self._phase = dict.fromkeys(PHASE_RATE_KEYS, 0)
        #: bool (num_envs,) or None: when set, only these envs' episodes are counted
        self.probe: torch.Tensor | None = None
        setattr(env, ENV_CURRICULUM_ATTR, self)

    def set_probe(self, mask: torch.Tensor) -> None:
        """Count only ``mask`` envs (the deterministic probes) and size the window to them."""
        self.probe = mask
        self.window = self.cur.window_episodes(int(mask.sum()))

    def state_dict(self) -> dict:
        cmd = self._env.command_manager.get_term(self.cfg.params["command_name"])
        return {"level": cmd.global_level, "history": list(self.history)}

    def __call__(self, env: Any, env_ids: Any, command_name: str, spec: dict) -> dict[str, float]:
        cmd: MarkPhaseCommand = env.command_manager.get_term(command_name)
        ids = _ids(env, env_ids)
        done = env.episode_length_buf[ids] > 0
        if self.probe is not None:
            done = done & self.probe[ids]
        ids = ids[done]
        # Counted with the curriculum disabled too (a pinned stage still logs its rates).
        if ids.numel():
            fell = env.termination_manager.terminated[ids]
            ok = cmd.stage_success(ids, fell)
            cur_lvl = cmd.level[ids] == cmd.global_level
            self.n += int(cur_lvl.sum())
            self.n_success += int((ok & cur_lvl).sum())
            self.n_fell += int((fell & cur_lvl).sum())
            for k, flag in cmd.phase_outcomes(ids).items():
                self._phase[k] += int((flag & ~fell & cur_lvl).sum())
            rep = cmd.is_replay[ids]
            self._replay[0] += int(rep.sum())
            self._replay[1] += int((ok & rep).sum())
            if self.n >= self.window:
                sr, fr = self.n_success / self.n, self.n_fell / self.n
                self._last = {
                    "success_rate": sr,
                    "fall_rate": fr,
                    "replay_success_rate": self._replay[1] / max(1, self._replay[0]),
                    **{f"{k}_rate": v / self.n for k, v in self._phase.items()},
                }
                advance = (
                    self.cur.enabled
                    and sr >= self.cur.advance_success_rate
                    and fr <= self.cur.max_fall_rate
                )
                if advance and cmd.global_level < cmd.num_levels - 1:
                    cmd.set_level(cmd.global_level + 1)
                    self.history.append(
                        {
                            "step": int(env.common_step_counter),
                            "level": cmd.global_level,
                            "success_rate": sr,
                            "fall_rate": fr,
                        }
                    )
                    name = self.cur.stages[cmd.global_level].name
                    print(
                        f"[phoenix.mark] curriculum -> level {cmd.global_level} ({name}) at step "
                        f"{env.common_step_counter}: success {sr:.3f} fall {fr:.3f}",
                        flush=True,
                    )
                self.n = self.n_success = self.n_fell = 0
                self._replay = [0, 0]
                self._phase = dict.fromkeys(PHASE_RATE_KEYS, 0)
        return {"level": float(cmd.global_level), **{k: float(v) for k, v in self._last.items()}}


def push_by_stage(
    env: Any, env_ids: Any, velocity_range: tuple[float, float], command_name: str = "mark_phase"
) -> None:
    """Add a uniform planar root velocity, scaled per env by its stage's push_scale (0 = no push)."""
    cmd: MarkPhaseCommand = env.command_manager.get_term(command_name)
    ids = _ids(env, env_ids)
    scale = cmd.push_scale[ids]
    ids = ids[scale > 0]
    if ids.numel() == 0:
        return
    robot = env.scene["robot"]
    d = robot.data
    vel = torch.cat(
        [as_torch(d.root_lin_vel_w)[ids], as_torch(d.root_ang_vel_w)[ids]], dim=1
    ).clone()
    lo, hi = velocity_range
    dv = lo + (hi - lo) * torch.rand(ids.numel(), 2, device=env.device)
    vel[:, :2] += dv * cmd.push_scale[ids][:, None]
    robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)


class MarkTelemetry(ManagerTermBase):
    """Logging-only: stage mix, phase occupancy and the instantaneous geometry."""

    def __call__(self, env: Any, env_ids: Any, command_name: str) -> dict[str, float]:
        cmd: MarkPhaseCommand = env.command_manager.get_term(command_name)
        g = geometry(env)
        ph = cmd.ref["phase"]
        hold = ph == PHASE_INDEX["HOLD"]
        out = {
            "frac_hold": float(hold.float().mean()),
            "replay_frac": float(cmd.is_replay.float().mean()),
            "mean_env_level": float(cmd.level.float().mean()),
            "margin_mean": float(g["support_margin"].mean()),
            "tilt_mean": float(g["tilt"].mean()),
        }
        if bool(hold.any()):
            out["hold_clearance_mean"] = float(g["lift_clearance"][hold].mean())
            out["hold_outward_mean"] = float(g["lift_outward"][hold].mean())
            out["hold_margin_mean"] = float(g["support_margin"][hold].mean())
        return out


#: env attribute holding the per-env friction model the load term refreshes from.
FRICTION_STATE_ATTR = "_phoenix_joint_friction"


def randomize_joint_friction_model(
    env: Any, env_ids: Any, distribution: dict[str, Any], asset_name: str = "robot"
) -> None:
    """Startup: sample the joint friction model per env (phoenix.physics FrictionDistribution).

    Ported unchanged from research/abc-turn (Arm C). Writes Coulomb (static = dynamic) and
    viscous to PhysX and keeps the per-env base Coulomb and k_load on the env so
    :func:`update_load_dependent_friction` can refresh the bound every control step.
    """
    from phoenix.physics.joint_friction import FrictionDistribution

    asset = env.scene[asset_name]
    ids = _ids(env, env_ids)
    names = list(asset.joint_names)
    fd = FrictionDistribution(
        **{k: (tuple(v) if isinstance(v, list) else v) for k, v in distribution.items()}
    )
    coulomb, viscous, load = fd.sample(
        ids.numel(), names, lambda shape: torch.rand(shape, device=env.device)
    )
    asset.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=coulomb,
        joint_dynamic_friction_coeff=coulomb.clone(),
        joint_viscous_friction_coeff=viscous,
        env_ids=ids,
    )
    st = getattr(env, FRICTION_STATE_ATTR, None)
    if st is None:
        st = {
            "base": torch.zeros((env.num_envs, len(names)), device=env.device),
            "viscous": torch.zeros((env.num_envs, len(names)), device=env.device),
            "k": torch.zeros((env.num_envs, 1), device=env.device),
        }
        setattr(env, FRICTION_STATE_ATTR, st)
    st["base"][ids] = coulomb
    st["viscous"][ids] = viscous
    st["k"][ids] = load.reshape(-1, 1)


def update_load_dependent_friction(env: Any, env_ids: Any, asset_name: str = "robot") -> None:
    """Every control step: Coulomb_j = base_j + k_load * |applied torque_j| (all envs)."""
    st = getattr(env, FRICTION_STATE_ATTR, None)
    if st is None or not bool((st["k"] > 0).any()):
        return
    asset = env.scene[asset_name]
    tau = as_torch(asset.data.applied_torque)
    coulomb = st["base"] + st["k"] * tau.abs()
    asset.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=coulomb, joint_dynamic_friction_coeff=coulomb
    )
