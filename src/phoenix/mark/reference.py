"""The phase clock and reference signals of PHOENIX-MARK (pure tensor math).

Everything is a function of ``t`` = seconds since PRE ended (negative while in
PRE), the episode's hold duration and the stage's ``shift`` / ``amplitude``. The
same functions feed the training env (observation + reward), the evaluation and
the non-learning pose-tracking baseline, so all three mean the same motion.

Torch is imported lazily (CI convention, ``feedback_phoenix_lazy_torch``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .spec import NUM_PHASES, PHASE_INDEX, MarkPoseSpec, MarkTimingSpec

if TYPE_CHECKING:  # pragma: no cover
    import torch


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    import torch

    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def phase_boundaries(timing: MarkTimingSpec, hold_s: torch.Tensor) -> torch.Tensor:
    """(N, 6) cumulative end times of SHIFT, RAISE, HOLD, LOWER, RECOVER (and POST = inf)."""
    import torch

    n = hold_s.shape[0]
    d = torch.stack(
        [
            torch.full((n,), timing.shift_s, device=hold_s.device),
            torch.full((n,), timing.raise_s, device=hold_s.device),
            hold_s,
            torch.full((n,), timing.lower_s, device=hold_s.device),
            torch.full((n,), timing.recover_s, device=hold_s.device),
        ],
        dim=1,
    )
    ends = torch.cumsum(d, dim=1)
    return torch.cat([ends, torch.full((n, 1), float("inf"), device=hold_s.device)], dim=1)


def phase_of(
    t: torch.Tensor, timing: MarkTimingSpec, hold_s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase index (PHASES order) and progress in [0, 1] within that phase.

    ``t < 0`` is PRE (progress 0). POST has progress = min(1, time in POST / 1 s).
    """
    import torch

    ends = phase_boundaries(timing, hold_s)  # (N, 6)
    starts = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :-1]], dim=1)
    k = torch.sum(t[:, None] >= ends[:, :5], dim=1)  # 0..5 -> SHIFT..POST
    phase = torch.where(t < 0, torch.zeros_like(k), k + 1)
    start = starts.gather(1, k[:, None]).squeeze(1)
    end = ends.gather(1, k[:, None]).squeeze(1)
    dur = torch.where(torch.isinf(end), torch.ones_like(end), end - start)
    prog = torch.clamp((t - start) / dur, 0.0, 1.0)
    prog = torch.where(t < 0, torch.zeros_like(prog), prog)
    return phase, prog


def shift_weight(phase: torch.Tensor, prog: torch.Tensor) -> torch.Tensor:
    """0 in PRE/POST, smoothstep up in SHIFT, 1 through LOWER, smoothstep down in RECOVER."""
    import torch

    p = PHASE_INDEX
    w = torch.zeros_like(prog)
    w = torch.where(phase == p["SHIFT"], smoothstep(prog), w)
    w = torch.where((phase >= p["RAISE"]) & (phase <= p["LOWER"]), torch.ones_like(prog), w)
    w = torch.where(phase == p["RECOVER"], 1.0 - smoothstep(prog), w)
    return w


def lift_fraction(phase: torch.Tensor, prog: torch.Tensor) -> torch.Tensor:
    """0 outside RAISE..LOWER, smoothstep up in RAISE, 1 in HOLD, smoothstep down in LOWER."""
    import torch

    p = PHASE_INDEX
    lam = torch.zeros_like(prog)
    lam = torch.where(phase == p["RAISE"], smoothstep(prog), lam)
    lam = torch.where(phase == p["HOLD"], torch.ones_like(prog), lam)
    lam = torch.where(phase == p["LOWER"], 1.0 - smoothstep(prog), lam)
    return lam


def lift_joint_reference(
    extent: torch.Tensor, pose: MarkPoseSpec, device: str | torch.device
) -> torch.Tensor:
    """(N, 3) absolute (hip, thigh, calf) targets of the lifted leg at lift extent e in [0, 1]."""
    import torch

    q0 = torch.tensor(
        [pose.lifted_joint_default()[n] for n in pose.lifted_joint_names()], device=device
    )
    q1 = torch.tensor(
        [pose.lifted_joint_pos()[n] for n in pose.lifted_joint_names()], device=device
    )
    return q0[None, :] + extent[:, None] * (q1 - q0)[None, :]


def reference(
    t: torch.Tensor,
    hold_s: torch.Tensor,
    shift_scale: torch.Tensor,
    amplitude: torch.Tensor,
    timing: MarkTimingSpec,
    pose: MarkPoseSpec,
) -> dict[str, torch.Tensor]:
    """All reference signals at time ``t`` (per env)."""
    import torch

    phase, prog = phase_of(t, timing, hold_s)
    w = shift_weight(phase, prog) * shift_scale
    extent = lift_fraction(phase, prog) * amplitude
    return {
        "phase": phase,
        "progress": prog,
        "phase_onehot": torch.nn.functional.one_hot(phase, NUM_PHASES).float(),
        "shift_weight": w,
        "extent": extent,
        "lift_ref": lift_joint_reference(extent, pose, t.device),
        "airborne": extent >= pose.airborne_extent,
        "clearance_target": extent * pose.target_clearance_m,
    }


__all__ = [
    "lift_fraction",
    "lift_joint_reference",
    "phase_boundaries",
    "phase_of",
    "reference",
    "shift_weight",
    "smoothstep",
]
