"""Stand-up -> policy handover blend, shared by ActuatorGate and every simulator mirror of it.

2026-11-04 hardware (MARK full, both runs): the gate applied the policy target in full on the
first POLICY tick while kp ramped 60 -> 25, so the walker gravity offsets (|target - q| up to
0.24 rad, sized for kp 25) ran at up to 2.3x their torque with kd already at 0.5. The base
popped 40 mm in 0.2 s and settled 24 mm lower.

``blend_target`` is torque-continuous. With ``kp = (1 - a) kp_stand + a kp_policy`` the PD
term it commands, ``kp (target - q)``, equals ``(1 - a) kp_stand (q_stand - q) + a kp_policy
(q_policy - q)``: the stand-up hold at a = 0 and the policy alone at a = 1. kd is not blended
here (it steps to the policy kd on the first POLICY tick, 2026-10-04 desk gate).

Plain arithmetic, so the same function serves numpy (the bridge, MuJoCo) and torch (Isaac).
"""

from __future__ import annotations

from typing import Any


def blend_kp(alpha: Any, kp_stand: Any, kp_policy: Any) -> Any:
    """The kp of the linear handover; ``alpha`` in [0, 1]."""
    return kp_stand + (kp_policy - kp_stand) * alpha


def blend_target(alpha: Any, q_stand: Any, q_policy: Any, kp_stand: Any, kp_policy: Any) -> Any:
    """The target that, at ``blend_kp(alpha, ...)``, commands the blended stand-up + policy torque."""
    kp = blend_kp(alpha, kp_stand, kp_policy)
    return ((1.0 - alpha) * kp_stand * q_stand + alpha * kp_policy * q_policy) / kp
