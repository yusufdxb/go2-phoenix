# Results

Detail moved from the front-page README. Dates here are the dates of the runs.

## On-robot walking trials

**First live stands and first walking commands on the GO2 (on-robot trial, 2026-10-07).**
A newer walking policy (`walk-a`, trained in Isaac Lab, run with code of a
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

[Watch the video](https://youtu.be/eCzeuW2WKgY)

## What the October trial shows and does not show

| Policy | Walked, mean of 4 | Share of command | Heading drift |
|---|---|---|---|
| A: original, no joint friction in training | 0.81 m | 68 % | 1.5 deg |
| B: fine-tuned, friction around the values measured on the robot | 1.19 m | 99 % | 1.4 deg |
| C: fine-tuned, broad friction range, measured values not used | 1.24 m | 103 % | 0.2 deg |

Physical GO2, 20 October 2026: 0.3 m/s for 4 s, four walks per policy in balanced order. Distances are by tape, which resolves about 1.3 cm, or 1.1 % of 1.20 m. B and C each differ from A with exact permutation p = 0.029, the smallest value four against four can give. [Protocol, every reading, deviations](evidence/2026-10-20_abc_hardware/README.md).

**Not shown on the robot:** that friction is what made the difference. B and C had 1,000 more training iterations than A. The control, the same fine-tuning without friction, was run in simulation on 2026-12-23 and [stays at the level of A](evidence/2026-12-23_friction_control/README.md); it has not been on the robot. Also not shown: turns, other speeds or other floors with B and C. One robot, one floor, one day. The deploy code now on `main` has not run on the robot.

<img src="evidence/2026-10-20_abc_hardware/compare/forward.png" alt="Distance walked as a fraction of the command for all 12 walks. By tape: policy A at about 0.68, B at about 0.99, C at about 1.03. Leg odometry reads lower for every policy." width="560">

*All 12 walks. Filled marks are the tape, open marks the robot's own leg odometry, which reads about 14 % short.*

## How the friction was found

1. **The gap.** In the first walks, on 7 October, policy A covered 0.71 m of 1.20 m and turned about 18 of 86 degrees. The same commands in MuJoCo, without joint friction, gave 1.06 m and 66 degrees ([replay table](evidence/2026-10-17_friction_model/candidates/A_2750/mujoco/A_2750_table.md)).
2. **The measurement.** With the robot hung and its feet off the ground, each joint was ramped slowly in both directions until it broke away. Static friction was 0.24 to 0.35 N m at the hips, 0.17 to 0.34 at the thighs and 0.42 to 0.96 at the calves ([data and probe](https://github.com/yusufdxb/go2-phoenix/tree/e54c66fad7741d063c1b47ec56203c2f5543efb6/docs/hardware/2026-10-07_friction_probe)). The training simulator had none.
3. **The check.** With the measured values, the MuJoCo replay drops to 0.79 m and 30 degrees. That reproduces much of the gap in simulation, not all of it. Friction that grows under load would fit the rest; it has not been measured.
4. **The fine-tuning.** B and C each continue from A for 1,000 iterations. B draws static friction around the measured values, C from 0 to 1.6 N m. They also differ in viscous friction (up to 0.05 and up to 0.1), in per-robot jitter (0.15 and none) and in seed, so B against C does not isolate the friction range. MuJoCo predicted 54, 84 and 98 % of the command for A, B and C. The robot gave 68, 99 and 103 %: the same order, further in every case.

## From simulation to the robot

- **Train:** PPO in Isaac Lab with randomized dynamics.
- **Export:** ONNX, compared with the PyTorch policy on 2,000 inputs. The largest difference for the three walked policies was 1.7e-6, against a limit of 1e-5. This checks the conversion, not the policy.
- **Replay:** the exported policy runs in MuJoCo, a second simulator, before it goes on the robot.
- **Deploy:** ROS 2 nodes on the robot's computer. A lost stop signal or stale sensor data latches a stop instead of letting the policy continue.

A loop from recorded failures back into training is written and unit-tested, but has not yet been used on a failure from the robot ([diagram](architecture.svg)).

## Limits of the walking result

- **Short, straight walks only.** All 12 were at 0.3 m/s for 4 s.
- **Turns fall short.** Before the retrain, the robot made about a fifth of a commanded turn (two attempts). In MuJoCo, B and C reach 59 % and 71 %; neither has turned on the robot.
- **Small trial.** The plan calls it exploratory. That it predates the walks rests on its commit date, 18 October, because it was published only after them. B and C were each chosen as the best of several candidates in MuJoCo.
- **Starting needs care.** Starting the bridge is not safe while another controller is active, and the robot must be supported at every start.
- **Tape readings** were relayed verbally, not photographed.

Training needs Isaac Lab 3.0 or later: see [docs/DEVELOPMENT.md](DEVELOPMENT.md). The training code and the MuJoCo benchmark are in this repository since 2026-12-23, the policy weights are assets of the v1.0.0 release: [REPRODUCE.md](REPRODUCE.md).
