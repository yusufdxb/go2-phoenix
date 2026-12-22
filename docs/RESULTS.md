# Results

Detail moved from the front-page README. Dates here are the dates of the runs.

## On-robot walking trials

**First live stands and first walking commands on the GO2 (on-robot trial, 2026-10-07).**
A newer walking policy (trained in Isaac Lab, on an unpublished
development branch) passed every live stand gate on the robot at zero command: 2 s, 5 s and three
10 s windows of policy control, body tilt under 0.09 rad, no safety-layer interventions.
Each live start was a scripted stand-up from the folded pose; the policy took over once the
robot was standing. It then executed its first walking commands on a free floor (no gantry
or rope). It walks but under-tracks: about 60 % of the commanded forward distance and about 20 % of the
commanded turn, against 89 % and 76 % for the same policy and command profile replayed
in MuJoCo.

**The likely cause is unmodeled joint friction.** An active probe on the
hung robot (feet off the ground, one joint ramped slowly each way until it breaks away)
measured static friction of 0.24-0.35 N m at the hips, 0.17-0.34 N m at the thighs and
0.42-0.96 N m at the calves; the training simulator modelled none. Replaying the walk
profiles in MuJoCo with the measured values drops tracking to 66 % / 34-47 %, and about
1.25-1.5x the measured values (one candidate explanation is friction rising under
load) matches the robot. Floor friction and control latency do not
reproduce the gap in simulation.

**Earlier stand-v3 track.** The sim-to-real deploy stack (ONNX export, the ROS 2 policy node,
the fail-closed safety layer) ran end-to-end on the real GO2 on 2026-04-21; that run surfaced
a per-step slew-rate saturation (about 33% at `cmd_vel = 0`). The earlier single-cause
attribution of that saturation (see [`EVIDENCE.md`](../EVIDENCE.md)) is superseded: three
mismatches were live in the 2026-04-21 run (a deploy-only per-step rate
limiter, all four hip joints set to 0.0 in the deploy config while training
used +0.1 left / -0.1 right, and `base_lin_vel` fed to the policy as zeros).
The record identifies which mismatches were present; ranking them is the job of `scripts/deploy_ablation.py` on the `feat/causal-viability-replication` branch, part of the Gate 7 retry on the [Roadmap](VALIDATION.md#roadmap) (see its [superseded-results record](https://github.com/yusufdxb/go2-phoenix/blob/feat/causal-viability-replication/docs/superseded_results.md#3-the-gate-7-root-cause-attribution)).

[`EVIDENCE.md`](../EVIDENCE.md) is the verified / inferred / not-validated ledger for every claim here.
Full milestone trail: [`docs/changelog.md`](changelog.md).

## Walking comparison, free floor

On-robot trial. That the plan predates the walks rests on its commit date, 2026-10-18, because it was published only after them. Four walks per policy on one free floor, balanced order, tape-measured (resolution about 1.3 cm, 1.1% of the commanded 1.20 m). Exact permutation p = 0.029 for B and for C against A. Forward fraction (tape distance over commanded distance): incumbent policy A 0.677, retrain B (friction randomized around the measured values) 0.994, retrain C (broad friction randomization, 0 to 1.6 N m) 1.032. Policy C averaged about 1.24 m of the 1.20 m commanded. The trial shows that friction-randomized fine-tuning closed the gap, not that friction alone did: B and C had 1,000 more iterations than A, C did not use the measured values, and no arm was fine-tuned without friction. B and C also differ in viscous friction range, jitter and seed. Full protocol, per-trial data and limits: [`evidence/2026-10-20_abc_hardware/`](evidence/2026-10-20_abc_hardware/README.md); the simulation side is in [`evidence/2026-10-17_friction_model/`](evidence/2026-10-17_friction_model/README.md) and the stand-mark trial in [`evidence/2026-11-05_mark_hardware/`](evidence/2026-11-05_mark_hardware/README.md).

## Demo video

A 25-second cut, published on 2026-10-09, before the A/B/C trial: a policy trained on
8,192 simulated GO2s in Isaac Lab (policy A), then the same policy on the real robot.
It holds the stand, makes a partial turn and walks forward. The retrained policies B
and C are not in it.

Three on-screen texts need correcting:

- "The policy wakes up. It lifts the GO2 off the floor." Getting up from lying flat and
  sitting down are scripted joint motions. The policy takes over once the robot stands.
- "Gantry test". The walks were on a free floor, without a gantry or rope.
- "87%" of a commanded turn in simulation. That number fits a different MuJoCo test of
  policy A: the steady turning rate at a command of 0.6 rad/s
  ([0.524 rad/s](evidence/2026-10-17_friction_model/candidates/A_2750/export/sim2sim_gate/gate_report.json)).
  The robot was told to turn at 0.5 rad/s for 3 s, 86 degrees in all. For that command,
  MuJoCo without joint friction
  [gives 66 degrees](evidence/2026-10-17_friction_model/candidates/A_2750/mujoco/A_2750_table.md)
  (76%), and the robot turned about 18 (about 20%).

<p align="center">
  <a href="https://youtu.be/eCzeuW2WKgY">
    <img src="https://img.youtube.com/vi/eCzeuW2WKgY/maxresdefault.jpg" alt="Watch the Phoenix demo on YouTube" width="640">
  </a>
</p>
