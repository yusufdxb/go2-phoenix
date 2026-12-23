"""PHOENIX-MARK deploy core: the 13-D phase input, the 58-D observation and the entry/exit logic.

numpy only. No torch, no ROS, no Isaac: this is the part of the marking policy that has
to run on the robot's computer, written so that it can be tested against the training
code (:mod:`phoenix.mark.reference`) tick by tick and replayed in MuJoCo through the
exact same functions.

What is here
------------
* :func:`phase_clock`: the 13 phase terms (7 one-hot phase, 1 progress, 3 lifted-leg
  reference minus its default, 1 airborne flag, 1 shift weight) as pure timer math. The
  clock is *seconds since the policy check passed*; it is the only state the 13-D input
  has, so a deploy node needs a monotonic timer and nothing else.
* :func:`build_observation`: 45-D walking observation (``phoenix.velocity.observation``)
  followed by those 13 terms.
* :class:`MarkSequencer`: the entry gate and the clock owner. It holds the clock at -1
  (PRE) through the gain handover and the Phase 0 policy check (``stand_check_ticks``
  consecutive quiet ticks within ``check_timeout_s``). On a pass the clock starts; on a
  timeout the sequencer is REFUSED: the sequence is **never** started, the clock never
  leaves PRE and the caller must hold the stance. (The MuJoCo evaluation keeps running
  after a failed check so that it can score the rest; hardware must not.)
* :func:`deploy_contract` / :func:`contract_sha256`: everything the 13-D input and the
  entry gate depend on, as one JSON-able dict that is hashed into the export manifest.

Sequence length, pose and thresholds are read from the training spec
(:mod:`phoenix.mark.spec`), never retyped here.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .spec import NUM_PHASES, PHASE_INDEX, MarkPoseSpec, MarkTaskSpec, MarkTimingSpec

WALK_OBS_DIM = 45
PHASE_DIM = 13
OBS_DIM = WALK_OBS_DIM + PHASE_DIM
ACTION_DIM = 12
ACTION_SCALE = 0.25
#: Seconds the clock sits at -1 (PRE) while the gains hand over and the stance is checked.
PRE_CLOCK_S = -1.0
CONTRACT_SCHEMA = "phoenix-mark-deploy/v1"
#: Tolerance on a phase boundary: a tick whose time is within this of a boundary counts as
#: past it, so 50 Hz tick times built as ``n * dt`` do not flip on float rounding.
BOUNDARY_EPS_S = 1e-9


# --------------------------------------------------------------------------- phase clock


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def phase_boundaries(timing: MarkTimingSpec, hold_s: float) -> tuple[float, float, float, float, float]:
    """Cumulative end times of SHIFT, RAISE, HOLD, LOWER, RECOVER (seconds since PRE ended)."""
    d = (timing.shift_s, timing.raise_s, float(hold_s), timing.lower_s, timing.recover_s)
    out, acc = [], 0.0
    for x in d:
        acc += float(x)
        out.append(acc)
    return tuple(out)  # type: ignore[return-value]


def phase_of(t: float, timing: MarkTimingSpec, hold_s: float) -> tuple[int, float]:
    """(phase index, progress in [0, 1]) at clock ``t``; ``t < 0`` is PRE.

    Same rule as :func:`phoenix.mark.reference.phase_of`: POST progress is the time in
    POST over 1 s, clipped.
    """
    if t < 0.0:
        return PHASE_INDEX["PRE"], 0.0
    ends = phase_boundaries(timing, hold_s)
    k = sum(1 for e in ends if t >= e - BOUNDARY_EPS_S)  # 0..5 -> SHIFT..POST
    phase = k + 1
    start = 0.0 if k == 0 else ends[k - 1]
    if k >= 5:
        dur, end = 1.0, math.inf
    else:
        end = ends[k]
        dur = end - start
    prog = min(max((t - start) / dur, 0.0), 1.0)
    return phase, prog


def _shift_weight(phase: int, prog: float) -> float:
    p = PHASE_INDEX
    if phase == p["SHIFT"]:
        return _smoothstep(prog)
    if p["RAISE"] <= phase <= p["LOWER"]:
        return 1.0
    if phase == p["RECOVER"]:
        return 1.0 - _smoothstep(prog)
    return 0.0


def _lift_fraction(phase: int, prog: float) -> float:
    p = PHASE_INDEX
    if phase == p["RAISE"]:
        return _smoothstep(prog)
    if phase == p["HOLD"]:
        return 1.0
    if phase == p["LOWER"]:
        return 1.0 - _smoothstep(prog)
    return 0.0


def phase_clock(
    t: float,
    hold_s: float,
    timing: MarkTimingSpec,
    pose: MarkPoseSpec,
    *,
    shift_scale: float = 1.0,
    amplitude: float = 1.0,
) -> np.ndarray:
    """The 13 phase terms at clock ``t`` as float32, in the order the policy was trained on.

    ``[one_hot(7), progress, lift_ref - lift_default (3), airborne, shift_weight]``
    (``scripts/mark_sim2sim.py`` ``cmd13``, ``phoenix.mark.env_cfg`` observation).
    ``shift_scale`` and ``amplitude`` are the curriculum stage's values; deployment uses
    1.0 and 1.0 (stage E).
    """
    phase, prog = phase_of(t, timing, hold_s)
    w = _shift_weight(phase, prog) * shift_scale
    extent = _lift_fraction(phase, prog) * amplitude
    q0 = np.array([pose.lifted_joint_default()[n] for n in pose.lifted_joint_names()], dtype=np.float64)
    q1 = np.array([pose.lifted_joint_pos()[n] for n in pose.lifted_joint_names()], dtype=np.float64)
    lift_ref = q0 + extent * (q1 - q0)
    out = np.zeros(PHASE_DIM, dtype=np.float64)
    out[phase] = 1.0
    out[NUM_PHASES] = prog
    out[NUM_PHASES + 1 : NUM_PHASES + 4] = lift_ref - q0
    out[NUM_PHASES + 4] = 1.0 if extent >= pose.airborne_extent else 0.0
    out[NUM_PHASES + 5] = w
    return out.astype(np.float32)


def sequence_duration_s(timing: MarkTimingSpec, hold_s: float) -> float:
    """Seconds from the end of PRE to the start of POST."""
    return float(timing.sequence_s(hold_s))


def build_observation(walk_obs45: np.ndarray, phase13: np.ndarray) -> np.ndarray:
    """Concatenate the 45-D walking observation and the 13 phase terms (float32, 58-D)."""
    a = np.asarray(walk_obs45, dtype=np.float32).reshape(-1)
    b = np.asarray(phase13, dtype=np.float32).reshape(-1)
    if a.shape != (WALK_OBS_DIM,):
        raise ValueError(f"walking observation must be {WALK_OBS_DIM}-D, got {a.shape}")
    if b.shape != (PHASE_DIM,):
        raise ValueError(f"phase input must be {PHASE_DIM}-D, got {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("non-finite observation")
    return np.concatenate([a, b])


def action_to_targets(raw_action: np.ndarray, default_q: np.ndarray, clip: float) -> np.ndarray:
    """Raw policy output -> absolute joint targets (``default + 0.25 * clip(a)``)."""
    a = np.clip(np.asarray(raw_action, dtype=np.float64).reshape(ACTION_DIM), -clip, clip)
    return np.asarray(default_q, dtype=np.float64) + ACTION_SCALE * a


# --------------------------------------------------------------------------- sequencer


class SeqState(enum.Enum):
    HANDOVER = "handover"  # policy acts, gains blending, clock held at -1
    POLICY_CHECK = "policy_check"  # clock held at -1, counting quiet ticks
    SEQUENCE = "sequence"  # clock running
    DONE = "done"  # sequence and the post window finished
    REFUSED = "refused"  # policy check timed out; the sequence never started
    ABORTED = "aborted"  # an abort condition tripped after the sequence started


TERMINAL = (SeqState.DONE, SeqState.REFUSED, SeqState.ABORTED)


@dataclass(frozen=True)
class CheckBounds:
    """The Phase 0 policy stand check (``MarkSuccessSpec.stand_check_*`` + the height floor)."""

    max_q_err_rad: float = 0.20
    max_dq_rad_s: float = 1.0
    max_gyro_rad_s: float = 0.30
    max_tilt_rad: float = 0.15
    #: Evaluation: trunk height >= 0.25 m (Phase0Params.min_stand_height_m). On the robot the
    #: caller supplies a *kinematic* stance height (no ground-relative sensor); None skips it.
    min_stance_height_m: float = 0.25
    ticks: int = 25
    timeout_s: float = 3.0

    @staticmethod
    def from_spec(spec: MarkTaskSpec) -> CheckBounds:
        s = spec.success
        return CheckBounds(
            max_q_err_rad=s.stand_check_max_q_err_rad,
            max_dq_rad_s=s.stand_check_max_dq_rad_s,
            max_gyro_rad_s=s.stand_check_max_gyro_rad_s,
            max_tilt_rad=s.stand_check_max_tilt_rad,
            ticks=s.stand_check_ticks,
        )


@dataclass(frozen=True)
class AbortBounds:
    """Policy-side abort once the sequence runs (the bridge/attitude latches are separate)."""

    tilt_rad: float = 0.80  # training termination (spec.terminations.tilt_limit_rad)
    min_stance_height_m: float = 0.16  # training termination (spec.terminations.min_base_height_m)


@dataclass(frozen=True)
class SeqOut:
    state: SeqState
    clock_s: float  # value for phase_clock (-1 while held)
    reason: str  # "" unless REFUSED / ABORTED
    check_streak: int
    sequence_started: bool


class MarkSequencer:
    """Owns the 13-D clock. One :meth:`step` per 50 Hz control tick, after the sensors are read.

    The first call is the first POLICY tick (gains start blending from the stand-up gains).
    ``handover_s`` of ticks pass with the clock held; the quiet-stance check then runs on
    every tick for up to ``check.timeout_s``. Quiet = q_err, |dq|, gyro, tilt (and the
    kinematic height when given) inside :class:`CheckBounds` for ``check.ticks`` consecutive
    ticks. The clock then starts at 0 on the *next* tick (as ``mark_sim2sim`` does).
    """

    def __init__(
        self,
        *,
        hold_s: float,
        timing: MarkTimingSpec,
        min_post_s: float | None = None,
        handover_s: float = 1.0,
        control_dt: float = 0.02,
        check: CheckBounds | None = None,
        abort: AbortBounds | None = None,
    ) -> None:
        self.hold_s = float(hold_s)
        self.timing = timing
        self.handover_s = float(handover_s)
        self.dt = float(control_dt)
        self.check = check or CheckBounds()
        self.abort = abort or AbortBounds()
        self.seq_s = sequence_duration_s(timing, self.hold_s)
        self.post_s = float(timing.min_post_s if min_post_s is None else min_post_s)
        self.state = SeqState.HANDOVER
        self.ticks = 0
        self.streak = 0
        self.t_check0: float | None = None
        self.t_start: float | None = None
        self.reason = ""

    def _quiet(self, q_err: float, dq_max: float, gyro: float, tilt: float, height: float | None) -> bool:
        c = self.check
        ok = q_err <= c.max_q_err_rad and dq_max <= c.max_dq_rad_s and gyro <= c.max_gyro_rad_s and tilt <= c.max_tilt_rad
        if height is not None:
            ok = ok and height >= c.min_stance_height_m
        return bool(ok)

    def step(
        self, *, q_err: float, dq_max: float, gyro: float, tilt: float, stance_height_m: float | None = None
    ) -> SeqOut:
        """Advance one tick with the max joint error vs the default pose, max |dq|, |gyro|, tilt."""
        values = (q_err, dq_max, gyro, tilt)
        bad = (not all(math.isfinite(v) for v in values)) or (
            stance_height_m is not None and not math.isfinite(stance_height_m)
        )
        now = self.ticks * self.dt
        self.ticks += 1
        if self.state in TERMINAL:
            return self._out()
        if bad:
            # a sensor that returns NaN is never "quiet": before the sequence it fails the
            # tick, during it the sequence is aborted
            if self.state == SeqState.SEQUENCE:
                return self._abort("non_finite_sensor")
            self.streak = 0
            ok = False
        else:
            ok = None
        if self.state == SeqState.HANDOVER:
            if now + self.dt >= self.handover_s - BOUNDARY_EPS_S:
                self.state = SeqState.POLICY_CHECK
                self.t_check0 = now + self.dt
            return self._out()
        if self.state == SeqState.POLICY_CHECK:
            assert self.t_check0 is not None
            if ok is None:
                ok = self._quiet(q_err, dq_max, gyro, tilt, stance_height_m)
            self.streak = self.streak + 1 if ok else 0
            if self.streak >= self.check.ticks:
                self.state = SeqState.SEQUENCE
                self.t_start = now + self.dt
            elif now - self.t_check0 >= self.check.timeout_s - BOUNDARY_EPS_S:
                self.state = SeqState.REFUSED
                self.reason = "policy_check_timeout"
            return self._out()
        # SEQUENCE
        assert self.t_start is not None
        if tilt > self.abort.tilt_rad:
            return self._abort("tilt")
        if stance_height_m is not None and stance_height_m < self.abort.min_stance_height_m:
            return self._abort("stance_height")
        if now - self.t_start >= self.seq_s + self.post_s - BOUNDARY_EPS_S:
            self.state = SeqState.DONE
        return self._out()

    def _abort(self, reason: str) -> SeqOut:
        self.state = SeqState.ABORTED
        self.reason = reason
        return self._out()

    def _out(self) -> SeqOut:
        if self.state == SeqState.SEQUENCE and self.t_start is not None:
            clock = max(self.ticks * self.dt - self.t_start, 0.0)
        elif self.state == SeqState.DONE and self.t_start is not None:
            clock = self.ticks * self.dt - self.t_start
        else:
            clock = PRE_CLOCK_S
        return SeqOut(self.state, clock, self.reason, self.streak, self.t_start is not None)

    @property
    def sequence_started(self) -> bool:
        return self.t_start is not None


# --------------------------------------------------------------------------- contract


def deploy_contract(spec: MarkTaskSpec, *, hold_s: float = 2.5) -> dict[str, Any]:
    """Everything the 13-D input and the entry gate depend on, JSON-able and order-stable."""
    from phoenix.velocity.contract import JOINT_ORDER, pose_joint_pos

    chk = CheckBounds.from_spec(spec)
    stance = pose_joint_pos(spec.pose.stance)
    return {
        "schema": CONTRACT_SCHEMA,
        "obs_dim": OBS_DIM,
        "walk_obs_dim": WALK_OBS_DIM,
        "walk_obs_schema": spec.walk_obs_schema,
        "mark_obs_schema": spec.obs_schema,
        "phase_dim": PHASE_DIM,
        "phase_layout": [
            *[f"onehot_{n}" for n in PHASE_INDEX],
            "progress",
            "lift_ref_minus_default_hip",
            "lift_ref_minus_default_thigh",
            "lift_ref_minus_default_calf",
            "airborne",
            "shift_weight",
        ],
        "joint_order": list(JOINT_ORDER),
        "default_joint_pos": [float(stance[j]) for j in JOINT_ORDER],
        "action_dim": ACTION_DIM,
        "action_scale": ACTION_SCALE,
        "action_clip": float(spec.ppo.clip_actions),
        "policy_gains": {"kp": 25.0, "kd": 0.5},
        "stage": {"shift_scale": 1.0, "amplitude": 1.0, "hold_s": float(hold_s)},
        "clock": {
            "pre_value": PRE_CLOCK_S,
            "unit": "seconds since the policy check passed (first sequence tick = 0)",
            "control_hz": 50,
            "boundary_eps_s": BOUNDARY_EPS_S,
            "sequence_s": sequence_duration_s(spec.timing, hold_s),
            "min_post_s": float(spec.timing.min_post_s),
        },
        "timing": dataclasses.asdict(spec.timing),
        "pose": spec.pose.to_dict(),
        "entry_check": {
            "max_q_err_rad": chk.max_q_err_rad,
            "max_dq_rad_s": chk.max_dq_rad_s,
            "max_gyro_rad_s": chk.max_gyro_rad_s,
            "max_tilt_rad": chk.max_tilt_rad,
            "min_stance_height_m": chk.min_stance_height_m,
            "ticks": chk.ticks,
            "timeout_s": chk.timeout_s,
            "on_timeout": "REFUSE: hold the stance, never start the clock",
        },
        "abort": {
            "tilt_rad": AbortBounds().tilt_rad,
            "min_stance_height_m": AbortBounds().min_stance_height_m,
        },
    }


def contract_sha256(contract: dict[str, Any]) -> str:
    blob = json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


__all__ = [
    "ACTION_DIM",
    "ACTION_SCALE",
    "AbortBounds",
    "CheckBounds",
    "MarkSequencer",
    "OBS_DIM",
    "PHASE_DIM",
    "PRE_CLOCK_S",
    "SeqOut",
    "SeqState",
    "WALK_OBS_DIM",
    "action_to_targets",
    "build_observation",
    "contract_sha256",
    "deploy_contract",
    "phase_boundaries",
    "phase_clock",
    "phase_of",
    "sequence_duration_s",
]
