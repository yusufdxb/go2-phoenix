"""Walk -> MARK -> walk supervisor: phase order, every refusal/abort/fault path, blends, seeding.
Stub policies only (no ONNX, no simulator, no ROS)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from phoenix.mark.composite import CompositePlan, Phase, WalkMarkSupervisor
from phoenix.mark.deploy import SeqState

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "mark_shadow"
SRC = ROOT / "src" / "phoenix" / "mark" / "composite.py"
CMD = slice(6, 9)  # velocity_command in the v2 45-D obs
LAST = slice(33, 45)  # last_action


def _spec():
    from phoenix.mark.spec import spec_from_dict

    return spec_from_dict(json.loads((FIX / "spec_r6.json").read_text()))


def _q0() -> np.ndarray:
    from phoenix.velocity.contract import DEFAULT_JOINT_POS, JOINT_ORDER

    return np.array([DEFAULT_JOINT_POS[j] for j in JOINT_ORDER], dtype=float)


class _Const:
    def __init__(self, a) -> None:  # noqa: ANN001
        self.a = np.asarray(a, dtype=float)
        self.n = 0

    def __call__(self, obs):  # noqa: ANN001, ANN204
        self.n += 1
        return self.a.copy()


def _stand(**kw):  # noqa: ANN003, ANN202
    s = {"gyro_body": np.zeros(3), "quat_wxyz": np.array([1.0, 0, 0, 0]), "joint_pos": _q0(), "joint_vel": np.zeros(12)}
    s.update(kw)
    return s


def _run(sup: WalkMarkSupervisor, n: int, sensors=None) -> list:  # noqa: ANN001
    outs = []
    for i in range(n):
        outs.append(sup.step(**(sensors(i, sup) if sensors else _stand())))
    return outs


def _sup(walker=None, mark=None, **plan) -> WalkMarkSupervisor:  # noqa: ANN001
    return WalkMarkSupervisor(_spec(), walker or _Const(np.zeros(12)), mark or _Const(np.zeros(12)),
                              plan=CompositePlan(**plan))


def test_happy_path_phase_order_commands_and_done() -> None:
    sup = _sup()
    outs = _run(sup, 1200)
    order = [p for _, p in sup.log]
    assert order == ["STAND", "WALK", "STOPPING", "SETTLE_GATE", "MARK", "RESUME_BLEND", "POST_STAND",
                     "WALK_RESUME", "FINAL_STAND", "DONE"], order
    assert sup.walked_again
    assert all(o.targets is not None and not o.hold for o in outs)
    walk = [o for o in outs if o.phase in (Phase.WALK, Phase.WALK_RESUME)]
    assert walk and all(o.command == (0.3, 0.0, 0.0) for o in walk)
    assert all(o.command == (0.0, 0.0, 0.0) for o in outs if o.phase not in (Phase.WALK, Phase.WALK_RESUME))
    assert sum(o.switched == "walker->mark" for o in outs) == 1
    assert sum(o.switched == "mark->walker" for o in outs) == 1
    marks = [o for o in outs if o.phase == Phase.MARK]
    assert any(o.mark_state == SeqState.SEQUENCE for o in marks)
    # phase durations at 50 Hz: stand 1 s, walk 2 s, stop 1 s, gate passes in 25 quiet ticks
    ticks = {p: k for k, p in sup.log}
    assert ticks["WALK"] - ticks["STAND"] == 50 and ticks["STOPPING"] - ticks["WALK"] == 100
    assert ticks["SETTLE_GATE"] - ticks["STOPPING"] == 50 and ticks["MARK"] - ticks["SETTLE_GATE"] == 25
    assert outs[-1].phase == Phase.DONE and outs[-1].command == (0.0, 0.0, 0.0)


def test_walker_sees_the_command_it_is_given() -> None:
    sup = _sup()
    seen = []
    for _ in range(400):
        o = sup.step(**_stand())  # read last_obs on the same tick it was built
        if o.phase in (Phase.WALK, Phase.STAND) and sup.walker.last_obs is not None:
            seen.append((o.phase, np.asarray(sup.walker.last_obs[CMD], dtype=float)))
    walk = [c for p, c in seen if p == Phase.WALK]
    stand = [c for p, c in seen if p == Phase.STAND]
    assert walk and stand
    np.testing.assert_allclose(walk, [[0.3, 0.0, 0.0]] * len(walk), atol=1e-6)  # obs is float32
    np.testing.assert_allclose(stand, np.zeros((len(stand), 3)), atol=0)


def test_settle_gate_timeout_refuses_and_never_marks_or_walks_again() -> None:
    def shaky(i, sup):  # noqa: ANN001, ANN202
        return _stand(gyro_body=np.array([2.0, 0, 0])) if sup.phase == Phase.SETTLE_GATE else _stand()

    mark = _Const(np.zeros(12))
    sup = _sup(mark=mark, gate_timeout_s=1.0)
    outs = _run(sup, 600, shaky)
    assert sup.phase == Phase.REFUSED and sup.reason == "settle_gate_timeout"
    assert mark.n == 0 and sup.mark is None
    after = outs[[o.phase for o in outs].index(Phase.REFUSED):]
    assert all(o.targets is not None and o.command == (0.0, 0.0, 0.0) for o in after)


def test_mark_refusal_stands_with_walker_and_blends() -> None:
    def shaky_in_mark(i, sup):  # noqa: ANN001, ANN202
        return _stand(gyro_body=np.array([2.0, 0, 0])) if sup.phase == Phase.MARK else _stand()

    walker, mark = _Const(np.full(12, 0.4)), _Const(np.full(12, -0.4))
    sup = _sup(walker=walker, mark=mark)
    outs = _run(sup, 800, shaky_in_mark)
    assert sup.phase == Phase.REFUSED and sup.reason == "mark_policy_check_timeout"
    assert not sup.walked_again
    i = [o.switched for o in outs].index("mark->walker")
    seq = np.array([o.targets for o in outs[i - 1:i + 20]])
    jumps = np.abs(np.diff(seq, axis=0)).max()
    assert jumps <= 0.25 * 0.8 / 15 + 1e-9, jumps  # (0.4 - -0.4) * 0.25 spread over 15 ticks
    assert all(o.command == (0.0, 0.0, 0.0) for o in outs[i:])


def test_mark_abort_stands_and_ends_walking() -> None:
    tilt_q = np.array([np.cos(0.5), np.sin(0.5), 0.0, 0.0])  # 1.0 rad roll

    def spike(i, sup):  # noqa: ANN001, ANN202
        m = sup.mark
        if sup.phase == Phase.MARK and m is not None and m.seq.sequence_started and m.seq.state == SeqState.SEQUENCE:
            return _stand(quat_wxyz=tilt_q)
        return _stand()

    sup = _sup()
    outs = _run(sup, 1200, spike)
    assert sup.phase == Phase.MARK_ABORTED and sup.reason == "mark_tilt", (sup.phase, sup.reason)
    assert not sup.walked_again
    i = [o.phase for o in outs].index(Phase.MARK_ABORTED)
    assert all(o.targets is not None and o.command == (0.0, 0.0, 0.0) for o in outs[i:])


@pytest.mark.parametrize("phase", [Phase.STAND, Phase.WALK, Phase.SETTLE_GATE, Phase.WALK_RESUME])
def test_non_finite_sensor_in_walker_phase_faults_and_latches(phase: Phase) -> None:
    def bad(i, sup):  # noqa: ANN001, ANN202
        if sup.phase == phase:
            q = _q0()
            q[4] = np.nan
            return _stand(joint_pos=q)
        return _stand()

    sup = _sup()
    outs = _run(sup, 1200, bad)
    assert sup.phase == Phase.FAULT and sup.reason == "non_finite_sensor"
    i = [o.phase for o in outs].index(Phase.FAULT)
    assert all(o.hold and o.targets is None for o in outs[i:])


def test_tilt_and_height_guards_fault_in_walker_phases() -> None:
    tilt_q = np.array([np.cos(0.45), np.sin(0.45), 0.0, 0.0])  # 0.9 rad
    sup = _sup()
    _run(sup, 60, lambda i, s: _stand(quat_wxyz=tilt_q) if s.phase == Phase.WALK else _stand())
    assert sup.phase == Phase.FAULT and sup.reason == "tilt"
    crouch = _q0()
    crouch[4:8] = 2.6  # thighs up, calves folded: kinematic height well under 0.16 m
    crouch[8:] = -2.7
    sup = _sup()
    _run(sup, 5, lambda i, s: _stand(joint_pos=crouch))
    assert sup.phase == Phase.FAULT and sup.reason == "stance_height", sup.reason


def test_bad_walker_output_faults() -> None:
    sup = _sup(walker=_Const(np.full(12, np.nan)))
    out = _run(sup, 3)
    assert sup.phase == Phase.FAULT and sup.reason == "bad_walker_output"
    assert out[0].hold and out[0].targets is None


def test_seeding_controls_last_action_across_both_switches() -> None:
    wa, ma = np.linspace(-0.3, 0.3, 12), np.linspace(0.2, -0.2, 12)
    for seed in (False, True):
        sup = _sup(walker=_Const(wa), mark=_Const(ma), seed_mark_action=seed, seed_walker_action=seed)
        mark_first_obs = walker_first_obs = None
        for _ in range(1200):
            o = sup.step(**_stand())
            if o.switched == "walker->mark":
                mark_first_obs = sup.mark.last_obs.copy()
            if o.switched == "mark->walker":
                walker_first_obs = sup.walker.last_obs.copy()
        assert mark_first_obs is not None and walker_first_obs is not None
        np.testing.assert_allclose(mark_first_obs[LAST], wa if seed else np.zeros(12))
        np.testing.assert_allclose(walker_first_obs[LAST], ma if seed else wa)


def test_mark_blend_in_ramps_from_walker_stand_targets() -> None:
    wa, ma = np.full(12, 0.4), np.full(12, -0.4)
    sup = _sup(walker=_Const(wa), mark=_Const(ma), mark_blend_ticks=10)
    outs = _run(sup, 400)
    i = [o.switched for o in outs].index("walker->mark")
    seq = np.array([o.targets for o in outs[i - 1:i + 12]])
    assert np.abs(np.diff(seq, axis=0)).max() <= 0.25 * 0.8 / 10 + 1e-9
    np.testing.assert_allclose(seq[-1], _q0() + 0.25 * ma)


def test_no_resume_walk_goes_straight_to_done() -> None:
    sup = _sup(resume_walk=False)
    _run(sup, 1200)
    assert [p for _, p in sup.log][-2:] == ["POST_STAND", "DONE"] and not sup.walked_again


def test_module_is_ros_free_and_sends_nothing() -> None:
    src = SRC.read_text()
    tree = ast.parse(src)
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m.split(".")[0] in ("rclpy", "unitree_sdk2py", "torch", "mujoco") for m in mods), mods
    for banned in ("lowcmd", "LowCmd", "api/sport", "motion_switcher", "create_publisher"):
        assert banned not in src, banned


def _tilt_in_sequence(rad: float):  # noqa: ANN202
    q = np.array([np.cos(rad / 2), np.sin(rad / 2), 0.0, 0.0])

    def f(i, sup):  # noqa: ANN001, ANN202
        m = sup.mark
        if sup.phase == Phase.MARK and m is not None and m.seq.sequence_started and m.seq.state == SeqState.SEQUENCE:
            return _stand(quat_wxyz=q)
        return _stand()

    return f


def test_supervisor_tilt_abort_fires_only_when_enabled_and_in_sequence() -> None:
    # 0.3 rad in SEQUENCE: under MARK's own 0.80 abort, so only the supervisor limit can stop it
    sup = _sup(mark_abort_tilt_rad=0.20)
    outs = _run(sup, 1200, _tilt_in_sequence(0.3))
    assert sup.phase == Phase.MARK_ABORTED and sup.reason == "mark_supervisor_tilt", (sup.phase, sup.reason)
    assert not sup.walked_again
    i = [o.phase for o in outs].index(Phase.MARK_ABORTED)
    assert outs[i].switched == "mark->walker"
    assert all(o.targets is not None and not o.hold and o.command == (0.0, 0.0, 0.0) for o in outs[i:])
    sup = _sup()  # default None: same tilt does not abort
    _run(sup, 1200, _tilt_in_sequence(0.3))
    assert sup.reason != "mark_supervisor_tilt" and sup.phase != Phase.MARK_ABORTED, (sup.phase, sup.reason)


def test_supervisor_tilt_abort_ignores_pre_sequence_tilt() -> None:
    q = np.array([np.cos(0.15), np.sin(0.15), 0.0, 0.0])  # 0.3 rad during MARK's pre-sequence check
    sup = _sup(mark_abort_tilt_rad=0.20)
    _run(sup, 1200, lambda i, s: _stand(quat_wxyz=q) if s.phase == Phase.MARK else _stand())
    assert sup.reason != "mark_supervisor_tilt", sup.reason  # MARK's own check refuses instead
    assert sup.phase == Phase.REFUSED, (sup.phase, sup.reason)


@pytest.mark.parametrize("n", [1, 5, None])
def test_abort_blend_ticks_sets_handback_ramp(n) -> None:  # noqa: ANN001
    walker, mark = _Const(np.full(12, 0.4)), _Const(np.full(12, -0.4))
    sup = _sup(walker=walker, mark=mark, mark_abort_tilt_rad=0.20, abort_blend_ticks=n)
    outs = _run(sup, 1200, _tilt_in_sequence(0.3))
    assert sup.reason == "mark_supervisor_tilt"
    i = [o.switched for o in outs].index("mark->walker")
    seq = np.array([o.targets for o in outs[i - 1:i + 20]])
    ticks = n if n is not None else 15  # None falls back to resume_blend_ticks
    span = 0.25 * 0.8
    jump = np.abs(np.diff(seq, axis=0)).max()
    assert span / ticks - 1e-9 <= jump <= span / ticks + 1e-9, (n, jump)  # linear ramp: exact step
    np.testing.assert_allclose(seq[-1], _q0() + 0.25 * 0.4)  # fully on the walker by the end


# ---------------------------------------------------------------- planned rung stops (lab card Rungs 2-4)
def test_rung_stop_table_matches_the_lab_card() -> None:
    from phoenix.mark.composite import RUNG_STOPS

    assert set(RUNG_STOPS) == {"check", "shift", "partial", "full"}
    assert RUNG_STOPS["full"] == {"clock_s": None, "clearance_m": None}
    assert RUNG_STOPS["check"]["clock_s"] == 0.0 and RUNG_STOPS["shift"]["clock_s"] == 1.0
    assert RUNG_STOPS["partial"]["clearance_m"] == 0.03 and RUNG_STOPS["partial"]["clock_s"] < 2.0  # before HOLD


@pytest.mark.parametrize("clock", [0.0, 1.0])
def test_planned_clock_stop_hands_back_to_the_walker_stand(clock) -> None:  # noqa: ANN001
    sup = _sup(resume_walk=False, mark_stop_clock_s=clock, stop_blend_ticks=1)
    outs = _run(sup, 1200)
    assert sup.phase == Phase.MARK_STOPPED and sup.reason == f"planned_stop_clock_{clock:g}", (sup.phase, sup.reason)
    assert not sup.walked_again
    i = [o.phase for o in outs].index(Phase.MARK_STOPPED)
    assert outs[i].switched == "mark->walker"
    assert outs[i - 1].phase == Phase.MARK and outs[i - 1].mark_clock_s >= clock
    assert all(o.mark_clock_s is None or o.mark_clock_s < clock for o in outs[:i - 1] if o.phase == Phase.MARK)
    assert all(o.targets is not None and not o.hold and o.command == (0.0, 0.0, 0.0) for o in outs[i:])
    assert [p for _, p in sup.log][-1] == "MARK_STOPPED"  # terminal: nothing after it


def test_planned_clearance_stop_fires_on_lifted_foot_height() -> None:
    from phoenix.velocity.contract import JOINT_ORDER

    spec = _spec()
    leg = spec.pose.lifted_leg
    lifted = _q0().copy()
    lifted[JOINT_ORDER.index(f"{leg}_calf_joint")] -= 0.6  # fold the calf: the foot rises well above 3 cm

    seq_ticks = {"n": 0}

    def sensors(i, sup):  # noqa: ANN001, ANN202
        m = sup.mark
        if sup.phase == Phase.MARK and m is not None and m.seq.sequence_started:
            seq_ticks["n"] += 1
            if seq_ticks["n"] > 10:  # level for the baseline tick, then the foot comes up
                return _stand(joint_pos=lifted)
        return _stand()

    sup = _sup(resume_walk=False, mark_stop_clearance_m=0.03)
    flat = np.array([1.0, 0, 0, 0])
    c0 = sup.lifted_clearance_m(_q0(), flat)
    assert 0.0 < c0 < 0.015  # default stance: rear feet ~1 cm above the front ones (why the stop is relative)
    assert sup.lifted_clearance_m(lifted, flat) - c0 > 0.03
    _run(sup, 1200, sensors)
    assert sup.phase == Phase.MARK_STOPPED and sup.reason == "planned_stop_clearance_0.03", (sup.phase, sup.reason)


def test_no_planned_stop_by_default_and_stop_is_a_standing_end() -> None:
    from phoenix.mark.composite import STANDING_END

    assert Phase.MARK_STOPPED in STANDING_END
    sup = _sup(resume_walk=False)
    _run(sup, 1200)
    assert sup.phase == Phase.DONE and "MARK_STOPPED" not in [p for _, p in sup.log]


def test_tilt_abort_wins_over_a_planned_stop_on_the_same_tick() -> None:
    # tilted from the first sequence tick AND a clock-0 stop: the abort must be what is recorded
    sup = _sup(resume_walk=False, mark_abort_tilt_rad=0.20, mark_stop_clock_s=0.0)
    _run(sup, 1200, _tilt_in_sequence(0.3))
    assert sup.phase == Phase.MARK_ABORTED and sup.reason == "mark_supervisor_tilt", (sup.phase, sup.reason)


def test_degenerate_quaternion_never_crashes_the_clearance_stop() -> None:
    sup = _sup(resume_walk=False, mark_stop_clearance_m=0.03)
    with pytest.raises(ValueError):
        sup.lifted_clearance_m(_q0(), np.zeros(4))
    sup.mark = type("M", (), {"seq": type("S", (), {"sequence_started": True})()})()
    sup._mark_last = type("O", (), {"hold": False, "clock_s": 0.5})()
    assert sup._planned_stop(_q0(), np.zeros(4)) == ""
