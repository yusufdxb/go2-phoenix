"""Who may command the joints, and what the motors get when nobody may.

No ROS in here. ``docs/command_ownership.md`` has the reasons and what is not known yet.

``Authority`` answers the first question for one bridge process: it is granted once, by a button
that the operator let go and pressed while the process was watching, and it is lost once.
``Response`` answers the second one. Joints are in Unitree's motor order.
"""

from __future__ import annotations

import numpy as np

from phoenix.sim2real.safety import MAX_DELTA_PER_STEP_RAD, deadman_should_estop

#: What a deadman node read from the remote (std_msgs/UInt8), one message per new reading. The "stop" on /phoenix/estop cannot
#: stand in for RELEASED: a deadman node also says it before it has heard the remote.
INPUT_TOPIC = "/phoenix/deadman_input"
UNKNOWN, RELEASED, HELD = 0, 1, 2
#: State of the bridge and the reason, for the operator (std_msgs/String).
STATE_TOPIC = "/phoenix/bridge_state"
#: One message can be a glitch of the radio, or have waited in a queue.
RELEASE_MESSAGES = 3

HOLD_S = 1.0
RAMP_S = 2.0
SETTLED_S = 0.5  # in the folded pose
RAMP_KP, RAMP_KD = 30.0, 1.5
SOFT_KP, SOFT_KD = 5.0, 1.0
FALLEN_COS = 0.5  # 60 degrees
#: How long another writer has to be gone before the robot is lowered.
ALONE_S = 1.0
#: How long to wait for a posture measured after the loss. Without one the robot is lowered too.
STATE_WAIT_S = 0.5
#: Hip, thigh, calf: the folded pose of Unitree's go2_stand_example.
FOLDED = np.array([0.0, 1.36, -2.65] * 4, dtype=np.float32)


def operator_input(
    last_input_ns: int | None, button_held: bool, now_ns: int, timeout_s: float, usable: bool
) -> int:
    """What a deadman node may claim to have read from the remote."""
    if not usable or deadman_should_estop(
        last_input_ns=last_input_ns, button_held=True, now_ns=now_ns, timeout_s=timeout_s
    ):
        return UNKNOWN
    return HELD if button_held else RELEASED


class Authority:
    def __init__(self, input_timeout_s: float) -> None:
        self._timeout_ns = int(input_timeout_s * 1e9)
        self._last_input_ns: int | None = None
        self._released = 0
        self.pressed = False
        self.granted = False
        self.refusal: str | None = None
        self.lost: str | None = None

    def on_input(self, value: int, now_ns: int) -> None:
        if self.lost or self.granted:
            if value == RELEASED:
                self.lose("the deadman was released")
            return
        if self._last_input_ns is None or now_ns - self._last_input_ns > self._timeout_ns:
            self._forget()
        self._last_input_ns = now_ns
        if value == RELEASED:
            self._released += 1
            self.pressed = False
        elif value == HELD and self._released >= RELEASE_MESSAGES:
            self.pressed = True
        else:
            self._forget()

    def _forget(self) -> None:
        self._released = 0
        self.pressed = False

    def refuse(self, why: str) -> None:
        self._forget()
        self.refusal = why

    def grant(self) -> None:
        self.granted = self.lost is None and self.pressed

    def lose(self, why: str) -> bool:
        """Final. False if it was lost before: the first reason stays."""
        if self.lost:
            return False
        self.lost, self.granted = why, False
        return True

    def waiting_for(self) -> str:
        if self._released >= RELEASE_MESSAGES:
            return "press the deadman"
        again = f"{self.refusal}; then " if self.refusal else ""
        return f"{again}release the deadman, for at least half a second"


class Response:
    """Joint target and gains for every tick without authority."""

    def __init__(self, hold_kp: float, hold_kd: float, tick_s: float) -> None:
        self._hold = (hold_kp, hold_kd)
        self._longest_step_s = 2 * tick_s
        self._held: np.ndarray | None = None
        self._lost_ns: int | None = None  # set only if targets had been followed
        self._anchored = False
        self._last_ns: int | None = None
        self._other_ns: int | None = None
        self._progress_s = 0.0
        self.fallen = False

    def lost(self, last_target: np.ndarray, now_ns: int) -> None:
        """Control ended after ``last_target`` had been sent."""
        if self._lost_ns is None:
            self._held, self._lost_ns = last_target.copy(), now_ns

    @property
    def folded(self) -> bool:
        return self.fallen or self._progress_s >= HOLD_S + RAMP_S + SETTLED_S

    @property
    def phase(self) -> str:
        if self.fallen:
            return "robot fallen, joints soft"
        if self._lost_ns is None or self._progress_s < HOLD_S:
            return "holding"
        return "lowering" if self._progress_s < HOLD_S + RAMP_S else "folded"

    def command(
        self, now_ns: int, q: np.ndarray, q_ns: int, up: float | None, other_writer: bool
    ) -> tuple[np.ndarray, float, float]:
        """``q`` was measured at ``q_ns`` at the earliest, ``up`` is the cosine of the tilt."""
        if self._held is None:
            self._held = q.copy()
        if self._lost_ns is None:
            return self._held, *self._hold

        if up is not None and up < FALLEN_COS and q_ns > self._lost_ns:
            self.fallen = True
        if self.fallen:
            return q, SOFT_KP, SOFT_KD

        # The robot may have moved far while this process was frozen, and the newest posture may
        # still be from before that.
        if not self._anchored:
            near = np.clip(self._held, q - MAX_DELTA_PER_STEP_RAD, q + MAX_DELTA_PER_STEP_RAD)
            if q_ns <= self._lost_ns and now_ns - self._lost_ns < STATE_WAIT_S * 1e9:
                return near, *self._hold
            self._held, self._anchored = near, True

        if other_writer:
            self._other_ns = now_ns
        if self._other_ns is None or now_ns - self._other_ns > ALONE_S * 1e9:
            # After a pause of this process the ramp goes on from where it was.
            step_s = 0.0 if self._last_ns is None else (now_ns - self._last_ns) / 1e9
            self._progress_s += min(step_s, self._longest_step_s)
        self._last_ns = now_ns

        a = min(1.0, max(0.0, (self._progress_s - HOLD_S) / RAMP_S))
        target = self._held + a * a * (3 - 2 * a) * (FOLDED - self._held)
        return target, *(self._hold if a in (0.0, 1.0) else (RAMP_KP, RAMP_KD))
