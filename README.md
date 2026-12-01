<div align="center">

# go2-phoenix

[![CI](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml)
&nbsp;![Python](https://img.shields.io/badge/python-3.10%2B-blue)
&nbsp;[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
&nbsp;![Robot](https://img.shields.io/badge/robot-Unitree%20GO2-orange)

</div>

Sim-to-real locomotion for the Unitree GO2: train a walking policy in simulation, export it to ONNX behind a parity check, and deploy it to the real robot through a ROS 2 node with a fail-closed safety layer. It also measures the joint friction the simulator missed and retrains against it.

<p align="center">
  <a href="https://youtu.be/eCzeuW2WKgY">
    <img src="https://img.youtube.com/vi/eCzeuW2WKgY/maxresdefault.jpg" alt="Watch the Phoenix demo on YouTube" width="240">
  </a>
</p>

## Headline result

**Walking error cut from 32% to under 1% on the real robot.**

Preregistered on-robot trial. Four walks per policy on one free floor, balanced order, tape-measured. Exact permutation p = 0.029. A second retrain with broad friction randomization averaged 1.24 m.

## What it does

- Trains a locomotion policy in Isaac Lab and exports it to ONNX, checked against the torch model before deploy.
- Runs the policy on the robot through a ROS 2 node whose safety layer fails closed on a stale e-stop or sensor.
- Measures joint friction on the hung robot and replays walks in MuJoCo to explain the sim-to-real gap.
- Retrains with friction randomization and compares the result on the robot.

## Results

| Measure | Value | Basis |
|---|---|---|
| Forward distance / commanded, original policy | 68% | 4 walks, tape |
| Forward distance / commanded, friction-aware retrain | 99% | 4 walks, tape |
| Forward distance / commanded, broad-friction retrain | 103% | 4 walks, tape |
| Permutation p, each retrain against original | 0.029 | Both retrains |
| Static friction, calves | 0.42 to 0.96 N m | Hung robot probe |
| ONNX parity drift, walked policies | 1.2e-06 to 1.7e-06 | Tolerance 1e-5 |
| Unit tests passing in CI | 236 | Torch-free, ROS-free |

## Quick start

```bash
export ISAACLAB_PATH=/path/to/IsaacLab              # Isaac Lab 3.0+
./scripts/train.sh configs/train/ppo.yaml           # train a baseline policy
./scripts/deploy.sh checkpoints/phoenix-base/latest.pt   # export to ONNX, bench, print Jetson steps
pip install -e ".[dev]" && pytest tests -m "not sim and not ros"
```

`checkpoints/phoenix-base/latest.pt` is a placeholder for the path to your trained checkpoint. Replay and fine-tune commands, the test breakdown and the layout map are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Phoenix architecture" width="90%">
</p>

Training and export run in the Isaac Lab Python context; the ROS 2 deploy stack runs in a separate one. Data crosses between them as files.

## Validation

| Component | Evidence | Environment |
|---|---|---|
| Simulation training | PPO, layered YAML configs | Isaac Lab |
| ONNX export and parity check | Drift below tolerance | Workstation, CI |
| ROS 2 deploy stack, safety layer | 236 unit tests | CI, GO2 |
| Live stand and walking | Free floor, no gantry | GO2 |
| Joint-friction measurement | Hips, thighs, calves | GO2 (hung) |
| Friction-aware retrain | 4 walks per policy | GO2 |

## Limitations

- The walking trial is four walks per policy, one robot, one day, one floor and one forward command; the preregistration calls it exploratory.
- Turns were not retested after the retrain; before it, the robot reached about 20% of a commanded turn.
- Get-up and sit-down in the video are scripted motions, not the policy.
- Earlier deploy exports dropped observation normalization; every checkpoint is scheduled for re-export and a fresh parity check.
- Failure-replay fine-tuning is wired and unit-tested, but has not run on a failure captured from the robot. More in [docs/VALIDATION.md](docs/VALIDATION.md).

## Documentation

- [docs/RESULTS.md](docs/RESULTS.md): on-robot trials, friction measurement, the walking comparison and the demo video.
- [docs/VALIDATION.md](docs/VALIDATION.md): evidence per component, full limitations and roadmap.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): design rationale, full quick start, tests, safety semantics and configuration.
- [EVIDENCE.md](EVIDENCE.md): verified, inferred and not-validated ledger. [docs/structure.md](docs/structure.md): layout map. [docs/changelog.md](docs/changelog.md): milestone trail.

MIT license, see [LICENSE](LICENSE). Citation: [CITATION.cff](CITATION.cff).
