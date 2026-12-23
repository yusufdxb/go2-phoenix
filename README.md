# Phoenix

Learned motor skills for the Unitree GO2, trained in simulation, run on the robot, and corrected with what the robot measured.

<img src="docs/figures/playground.png" alt="The Phoenix Playground. A GO2 in MuJoCo stands on three legs with its rear-right leg raised. Beside it: sliders for friction, payload, motor strength and delay, and live plots of speed, height, tilt, foot contacts and joint torque.">

*The playground: the learned policies in MuJoCo, driven from the browser. The networks compute every step; standing up and sitting down are scripted, and the page says which is which.*

> **The policy weights are not published yet.** The license terms of the training simulator do not say whether trained weights may be passed on, so NVIDIA has been asked. Until then `phoenix play` and `phoenix bench` have nothing to run. Everything else works: the evidence, the training code, the simulator, and scoring a walker you trained yourself.

```bash
git clone https://github.com/yusufdxb/go2-phoenix.git && cd go2-phoenix
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[play]"
python docs/evidence/2026-10-20_abc_hardware/recompute.py            # the walking trial, from the tape readings
python docs/evidence/2026-11-05_mark_hardware/recompute.py --check   # MARK, from the robot's telemetry
```

No GPU, no ROS.

## On the robot

**It walked short, so I measured the joints.** The first policy covered 68 % of the distance. With the robot hanging, a slow ramp on each joint showed 0.17 to 0.96 N m of static friction that the training simulator did not have. Two fine-tuned policies with joint friction covered the distance:

| Told to walk 1.20 m, mean of 4 walks | Distance |
|---|---|
| `walk-a`, original | 0.81 m (68 %) |
| `walk-b`, friction around the measured values | **1.19 m (99 %)** |
| `walk-c`, broad friction range | 1.24 m (103 %) |

One robot, one floor, 0.3 m/s, tape-measured, balanced order, exact permutation p = 0.029 for each against the original. [Protocol and every reading](docs/evidence/2026-10-20_abc_hardware/README.md)

**MARK does the same thing in both worlds.** It shifts onto three legs, lifts the fourth, holds it and recovers. Five runs on the robot in two stances, no falls; in one of them the robot walked, stopped, did MARK and walked on.

<img src="docs/figures/mark_lift.png" alt="Height of the rear-right foot over time in two stances. The robot's five runs lie on the simulated curve, up to 20 to 22 cm for three seconds." width="820">

*Foot height from the joint angles. The policies never saw MuJoCo in training; the simulator's joint friction was fitted to earlier walks of this robot.* [Telemetry and script](docs/evidence/2026-11-05_mark_hardware/README.md)

**Was it the friction, or just more training?** The fine-tuned policies also had 1,000 more iterations. So I wrote down a rule, then trained the same thing without friction, three times. In simulation it covers 63 to 64 % of the distance, the original 61 %, the friction-trained ones 91 to 108 %. Turning is less clear: more training alone recovers part of it. The control has not walked on the robot yet. [Control experiment](docs/evidence/2026-12-23_friction_control/README.md)

## What is here

| | |
|---|---|
| [Seven policies](policies/README.md) | training configs, hashes, and what each has *not* been shown to do; weights to follow |
| [Skills](docs/SKILLS.md) | one interface for learned and scripted skills, one owner of the joints per tick; with blending off, the same targets as the code that ran on the robot |
| [Benchmark](docs/REPRODUCE.md) | `phoenix bench`: tracking, pushes, payload, friction, and the whole sequence; needs the weights, [results](benchmarks/v1.json) |
| [Training](docs/REPRODUCE.md#3-retrain-a-gpu-and-isaac-lab) | Isaac Lab, PPO; runs on a consumer GPU with 12 GB |
| [ROS 2 deployment](docs/command_ownership.md) | software-tested only, see below |

## Not ready for a robot

The deploy code on `main` has never driven the GO2. It does not accept the released policies yet, and in simulation [its target clip stops every released walker](docs/evidence/2026-12-23_target_clip/README.md). The robot runs above used a development branch. Read the [open safety points](docs/SAFETY.md) and the [January checks](docs/command_ownership.md#checks-on-the-robot-in-january-in-order-of-risk).<a id="safety-layer-tested-in-software-only"></a>

Also open: turning on the robot falls far short with `walk-a` and is untested with the others; one robot, one lab floor so far.

## More

[Reproduce](docs/REPRODUCE.md) · [Results and limits](docs/RESULTS.md) · [Evidence ledger](EVIDENCE.md) · [Next experiments](docs/ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Changelog](docs/changelog.md)

MIT license, [third-party material](THIRD_PARTY.md). [Citation](CITATION.cff)
