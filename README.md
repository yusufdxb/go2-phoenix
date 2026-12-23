# go2-phoenix

[![CI](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Sim-to-real walking for the Unitree GO2: train a policy in simulation, run it on the robot, measure where it falls short, and fine-tune it with joint friction in the simulator.

**Told to walk 1.20 m, the original policy covered 0.81 m. Two policies fine-tuned from it with randomized joint friction covered 1.19 m and 1.24 m: in this trial, that fine-tuning closed the gap.**

| Policy | Walked, mean of 4 | Share of command | Heading drift |
|---|---|---|---|
| A: original, no joint friction in training | 0.81 m | 68 % | 1.5 deg |
| B: fine-tuned, friction around the values measured on the robot | 1.19 m | 99 % | 1.4 deg |
| C: fine-tuned, broad friction range, measured values not used | 1.24 m | 103 % | 0.2 deg |

Physical GO2, 20 October 2026: 0.3 m/s for 4 s, four walks per policy in balanced order. Distances are by tape, which resolves about 1.3 cm, or 1.1 % of 1.20 m. B and C each differ from A with exact permutation p = 0.029, the smallest value four against four can give. [Protocol, every reading, deviations](docs/evidence/2026-10-20_abc_hardware/README.md).

**Not shown:** that friction is what made the difference. B and C had 1,000 more training iterations than A, and the control arm, the same fine-tuning without friction, was not run. Also not shown: turns, other speeds or other floors with B and C. One robot, one floor, one day. The deploy code now on `main` has not run on the robot.

<img src="docs/evidence/2026-10-20_abc_hardware/compare/forward.png" alt="Distance walked as a fraction of the command for all 12 walks. By tape: policy A at about 0.68, B at about 0.99, C at about 1.03. Leg odometry reads lower for every policy." width="560">

*All 12 walks. Filled marks are the tape, open marks the robot's own leg odometry, which reads about 14 % short.*

[Video, 25 s](https://youtu.be/eCzeuW2WKgY): the original policy's first steps on a free floor, filmed before the trial. The retrained policies are not in it. Getting up and sitting down are scripted motions, although the on-screen text credits the policy.

## How the friction was found

1. **The gap.** In the first walks, on 7 October, policy A covered 0.71 m of 1.20 m and turned about 18 of 86 degrees. The same commands in MuJoCo, without joint friction, gave 1.06 m and 66 degrees ([replay table](docs/evidence/2026-10-17_friction_model/candidates/A_2750/mujoco/A_2750_table.md)).
2. **The measurement.** With the robot hung and its feet off the ground, each joint was ramped slowly in both directions until it broke away. Static friction was 0.24 to 0.35 N m at the hips, 0.17 to 0.34 at the thighs and 0.42 to 0.96 at the calves ([data and probe](https://github.com/yusufdxb/go2-phoenix/tree/e54c66fad7741d063c1b47ec56203c2f5543efb6/docs/hardware/2026-10-07_friction_probe)). The training simulator had none.
3. **The check.** With the measured values, the MuJoCo replay drops to 0.79 m and 30 degrees. That reproduces much of the gap in simulation, not all of it. Friction that grows under load would fit the rest; it has not been measured.
4. **The fine-tuning.** B and C each continue from A for 1,000 iterations. B draws static friction around the measured values, C from 0 to 1.6 N m. They also differ in viscous friction (up to 0.05 and up to 0.1), in per-robot jitter (0.15 and none) and in seed, so B against C does not isolate the friction range. MuJoCo predicted 54, 84 and 98 % of the command for A, B and C. The robot gave 68, 99 and 103 %: the same order, further in every case.

## From simulation to the robot

- **Train:** PPO in Isaac Lab with randomized dynamics.
- **Export:** ONNX, compared with the PyTorch policy on 2,000 inputs. The largest difference for the three walked policies was 1.7e-6, against a limit of 1e-5. This checks the conversion, not the policy.
- **Replay:** the exported policy runs in MuJoCo, a second simulator, before it goes on the robot.
- **Deploy:** ROS 2 nodes on the robot's computer. A lost stop signal or stale sensor data latches a stop instead of letting the policy continue.

A loop from recorded failures back into training is written and unit-tested, but has not yet been used on a failure from the robot ([diagram](docs/architecture.svg)).

## Safety layer: tested in software only

Reviews in December found real defects in the deploy nodes. These fixes are merged and tested in software only:

- **Clock steps** ([#13](https://github.com/yusufdxb/go2-phoenix/pull/13)). Timeouts used the wall clock. After a 30 s step back, the motor bridge stopped publishing until the clock caught up, and a dead policy or a lost stop signal went unnoticed.
- **Resuming after a freeze** ([#14](https://github.com/yusufdxb/go2-phoenix/pull/14)). A bridge that had been frozen for 2 s took the messages queued meanwhile for fresh and went on driving the joints. The first fix had made this worse.
- **Message age** ([#15](https://github.com/yusufdxb/go2-phoenix/pull/15)). A freeze at the wrong moment or a slow start could still let the bridge follow dead sources for 0.2 s. A bridge that alone lost the robot's state did not stop.
- **Old commands** ([#17](https://github.com/yusufdxb/go2-phoenix/pull/17)). After a full freeze, one old target could still drive the joints for up to 0.2 s. After a policy node had stalled for just under 0.2 s, it could be two.
- **Who has control** ([how it works](docs/command_ownership.md)). After a short stall, the bridge handed control back to the policy by itself. Its hold also did not carry a standing robot: in simulation it sinks by about 24 cm within a second ([evidence](docs/evidence/2026-12-22_command_ownership/sim_responses.jsonl)). Now every start needs the operator to release the button and press it again, and the operator chooses at the start what the robot does after a loss of control.

**Do not run this version on a robot.** Four problems are open on `main`:

- **What the robot does after a loss of control is a proposal.** The bridge either keeps the last target or lowers the robot to the ground (experimental). Both allow more push than the policy gets, both were tested in simulation only, and the owner decides before any use on the robot. Until then, support the robot first.
- **One old command still gets through.** It is the one that a node was already sending when it froze. No check inside the node can stop it.
- **Targets may be cut too tightly to carry the robot.** While the policy drives, bridge and policy node limit every joint target to 0.175 rad from the measured position ([code](src/phoenix/sim2real/safety.py)). In simulation, the October walking policy stands at 16 cm with this limit and at 32 cm without it if the joints have little friction, and at 27 to 30 cm with more ([details](docs/command_ownership.md#open-question-the-clip-of-0175-rad)). The development branch used for the October trial had replaced it with a torque limit. The limit is unchanged and has to be measured on the robot.
- **It is unknown what the motors do when the bridge goes silent while the robot stands.** They most likely go limp. With one of the two middlewares (FastDDS), the bridge was silent for up to 0.35 s after another node had been killed.

The tests start the real ROS 2 nodes under two middlewares, then step their clocks and freeze, kill or duplicate them, with the motor bridge in dry mode. Nothing here has been confirmed on the robot. The October trial ran deploy code from a development branch, not this version. While the bridge itself is frozen, it sends nothing, and nothing in this repository catches that. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying.

## Reproduce

Recompute the trial result from the tape readings, with plain Python:

```bash
git clone https://github.com/yusufdxb/go2-phoenix.git && cd go2-phoenix
python3 - <<'EOF'
import json
from itertools import combinations
from statistics import mean

walks = {"A": [], "B": [], "C": []}
for line in open("docs/evidence/2026-10-20_abc_hardware/operator_tape_readings.jsonl"):
    row = json.loads(line)
    walks[row["arm"]].append(row["mean_fwd_m"])

for arm in "BC":
    pool = walks["A"] + walks[arm]
    gap = abs(mean(walks["A"]) - mean(walks[arm]))
    splits = [set(c) for c in combinations(range(8), 4)]
    diffs = [abs(mean(pool[i] for i in s) - mean(pool[i] for i in range(8) if i not in s)) for s in splits]
    p = sum(d >= gap - 1e-9 for d in diffs) / len(diffs)
    print(f"A {mean(walks['A']):.2f} m, {arm} {mean(walks[arm]):.2f} m, p = {p:.3f}")
EOF
```

Run the unit tests:

```bash
pip install -e ".[dev,real]" && pytest tests -m "not sim and not ros"
```

Training needs Isaac Lab 3.0 or later: see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). The walking policies cannot be rebuilt from `main`: their weights are not public, and the friction training and MuJoCo code is on the unmerged branch [`research/actuator-s2r`](https://github.com/yusufdxb/go2-phoenix/tree/research/actuator-s2r).

## Limits

- **Short, straight walks only.** All 12 were at 0.3 m/s for 4 s.
- **Turns fall short.** Before the retrain, the robot made about a fifth of a commanded turn (two attempts). In MuJoCo, B and C reach 59 % and 71 %; neither has turned on the robot.
- **Small trial.** The plan calls it exploratory. That it predates the walks rests on its commit date, 18 October, because it was published only after them. B and C were each chosen as the best of several candidates in MuJoCo.
- **Starting needs care.** Starting the bridge is not safe while another controller is active, and the robot must be supported at every start.
- **Tape readings** were relayed verbally, not photographed.

## More

[Results](docs/RESULTS.md) | [Evidence ledger](EVIDENCE.md) | [Validation by component](docs/VALIDATION.md) | [Development and safety semantics](docs/DEVELOPMENT.md) | [Friction retrain, simulation](docs/evidence/2026-10-17_friction_model/README.md) | [Changelog](docs/changelog.md) | [Citation](CITATION.cff)
