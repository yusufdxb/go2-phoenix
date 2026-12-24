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

#: What the bridge does after a loss of control (--after-loss).
HOLD, LOWER = "hold", "lower"
HOLD_S = 1.0
RAMP_S = 2.0
SETTLED_S = 0.5  # in the folded pose
RAMP_KP, RAMP_KD = 30.0, 1.5
#: For a robot on its side, or one that cannot be seen. Never zero stiffness.
SOFT_KP, SOFT_KD = 5.0, 2.0
FALLEN_COS = 0.5  # 60 degrees
#: Longest target ahead of the measured posture, as kp times the difference. The recorded holds
#: needed 6.2 N m to carry the standing robot, the recorded sits 6.5. While the policy drives, the
#: clip of 0.175 rad at kp 25 allows 4.4.
MAX_PUSH_NM = 7.5
#: After a pause this long without output the robot can be anywhere: the posture is read again.
GAP_S = 0.1
#: How long the first command after a gap waits for a posture measured after it.
WAKING_S = 0.1
#: A posture this old is still good for the command that is being sent, but the ramp stops.
OLD_STATE_S = 0.2
#: Without a posture for this long, soft gains: nobody knows what a stiff joint pushes against.
BLIND_S = 0.5
#: Joints this close to the folded pose: the robot is down. The load bends them by up to 0.3 rad.
DOWN_RAD = 0.4
#: How long another writer has to be gone before the robot is lowered.
ALONE_S = 1.0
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
            self.forget()
        self._last_input_ns = now_ns
        if value == RELEASED:
            self._released += 1
            self.pressed = False
        elif value == HELD and self._released >= RELEASE_MESSAGES:
            self.pressed = True
        else:
            self.forget()

    def forget(self) -> None:
        self._released = 0
        self.pressed = False

    def refuse(self, why: str) -> None:
        self.forget()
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
    """Joint target and gains for every tick without authority.

    A target is only good for the posture it was made for. So after every gap in the output, and
    after every time without a posture, it starts again from where the robot is then. And no target
    is further from the measured posture than ``MAX_PUSH_NM`` allows: a robot that has collapsed,
    or that something blocks, is not pushed hard.
    """

    def __init__(self, hold_kp: float, hold_kd: float, tick_s: float, after_loss: str) -> None:
        self._hold = (hold_kp, hold_kd)
        self._gains = self._hold
        self._longest_step_s = 2 * tick_s
        self._lower = after_loss == LOWER
        self._sent: np.ndarray | None = None  # the last target that went out
        self._held: np.ndarray | None = None  # where the ramp starts
        self._last_ns: int | None = None  # last output, also of the policy's targets
        self._followed = False
        self._lost_ns: int | None = None  # set only if targets had been followed
        self._since_ns: int | None = None  # waiting for a posture measured after this
        self._resumed_ns: int | None = None  # when the output came back after a gap
        self._asked_ns = 0  # last tick of that wait
        self._other_ns: int | None = None
        self._progress_s = 0.0
        self._down = False
        self.fallen = False

    def drove(self, target: np.ndarray, now_ns: int) -> None:
        """A target of the policy goes out."""
        self._sent, self._last_ns, self._followed = target.copy(), now_ns, True
        self._resumed_ns = None

    def must_wait(self, now_ns: int, q_ns: int) -> bool:
        """While the policy drives: after a gap its target would be clipped around the posture from
        before. True until one has arrived since the output came back."""
        if self._last_ns is None or now_ns - self._last_ns <= GAP_S * 1e9:
            return False
        self._wait_from(now_ns)
        return q_ns < self._resumed_ns

    def _wait_from(self, now_ns: int) -> bool:
        """True if the wait for a posture starts now: after a gap, or after another pause of this
        process in the middle of a wait."""
        again = self._resumed_ns is None or now_ns - self._asked_ns > GAP_S * 1e9
        if again:
            self._resumed_ns = now_ns
        self._asked_ns = now_ns
        return again

    def lost(self, now_ns: int) -> None:
        """Control ended. Nothing changes if no target had been followed."""
        if self._followed and self._lost_ns is None:
            self._lost_ns = self._since_ns = now_ns
            self._held = None  # it was the posture before the run

    @property
    def folded(self) -> bool:
        """The robot needs no support any more: the process may end."""
        return self.fallen or (self._down and self._progress_s >= HOLD_S + RAMP_S + SETTLED_S)

    @property
    def phase(self) -> str:
        if self.fallen:
            return "robot fallen, joints soft"
        if self._gains[0] == SOFT_KP:
            return "no robot state, joints soft"
        if self._lost_ns is None or self._progress_s <= HOLD_S:
            return "holding"
        if self._progress_s < HOLD_S + RAMP_S:
            return "lowering"
        return "folded" if self._down else "NOT DOWN, something is in the way"

    def command(
        self, now_ns: int, q: np.ndarray, q_ns: int, up: float | None, other_writer: bool
    ) -> tuple[np.ndarray, float, float] | None:
        """``q`` was measured at ``q_ns`` at the earliest, ``up`` is the cosine of the tilt. None:
        send nothing, the posture is not known yet."""
        if self._sent is None:
            self._sent = self._held = q.copy()
        if self._last_ns is not None and now_ns - self._last_ns > GAP_S * 1e9:
            if self._wait_from(now_ns):
                self._since_ns = now_ns

        if self._since_ns is not None and q_ns >= self._since_ns:
            self._start_from(q)
        if self._resumed_ns is not None:
            if self._since_ns is not None and now_ns - self._resumed_ns < WAKING_S * 1e9:
                return None
            self._resumed_ns = None
        step_s = 0.0 if self._last_ns is None else (now_ns - self._last_ns) / 1e9
        self._last_ns = now_ns

        if self._lost_ns is not None and q_ns > self._lost_ns and up is not None:
            self.fallen |= up < FALLEN_COS
        if self.fallen:
            self._sent = q.copy()
            return self._sent, SOFT_KP, SOFT_KD

        age_s = (now_ns - q_ns) / 1e9
        if other_writer:
            self._other_ns = now_ns
        alone = self._other_ns is None or now_ns - self._other_ns > ALONE_S * 1e9
        blind = age_s > BLIND_S
        if self._lower and self._lost_ns is not None and alone and (blind or age_s <= OLD_STATE_S):
            if self._since_ns is None or blind:
                self._progress_s += min(step_s, self._longest_step_s)
        if blind:
            self._since_ns = now_ns
            self._gains = (SOFT_KP, SOFT_KD)
            if self._held is None:  # no posture has been read since the loss
                self._held = self._sent.copy()
            self._sent = self._course()
            return self._sent, *self._gains
        self._down = float(np.abs(q - FOLDED).max()) < DOWN_RAD
        if self._since_ns is None:
            a = self._share()
            self._gains = self._hold if a in (0.0, 1.0) else (RAMP_KP, RAMP_KD)
            self._sent = self._course()
        elif self._gains[0] == SOFT_KP:
            self._gains = self._hold
        ahead = MAX_PUSH_NM / self._gains[0]
        self._sent = np.clip(self._sent, q - ahead, q + ahead)
        return self._sent, *self._gains

    def _start_from(self, q: np.ndarray) -> None:
        """The posture is known again. Without an earlier target of the policy, just stay there."""
        near = np.clip(self._sent, q - MAX_DELTA_PER_STEP_RAD, q + MAX_DELTA_PER_STEP_RAD)
        self._held = near if self._followed else q.copy()
        self._progress_s = min(self._progress_s, HOLD_S)
        self._since_ns = None

    def _share(self) -> float:
        a = min(1.0, max(0.0, (self._progress_s - HOLD_S) / RAMP_S))
        return a * a * (3 - 2 * a)

    def _course(self) -> np.ndarray:
        return self._held + self._share() * (FOLDED - self._held)
