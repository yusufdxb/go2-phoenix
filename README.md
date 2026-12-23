# Phoenix

I trained a walking policy for the Unitree GO2 in simulation, measured the friction in the robot's joints when it fell short, and fine-tuned it until it walked the commanded distance.

<a href="docs/evidence/2026-10-20_abc_hardware/README.md"><img src="docs/figures/walks.png" alt="Eight bars beside a tape measure. The original policy's four walks end between 0.81 and 0.82 m, the fine-tuned policy's between 1.18 and 1.20 m."></a>
<sub>Rendered from the tape readings: four walks per policy on the real GO2. The view starts near 0.70 m.</sub>

| Told to walk 1.20 m | Original | Fine-tuned with joint friction |
|---|---|---|
| Distance covered, mean of 4 walks | 0.81 m (68%) | **1.19 m (99%)** |

One robot, one floor, 0.3 m/s for 4 s, tape-measured, order balanced; exact permutation p = 0.029. The fine-tuned policy also had 1,000 more training iterations. A second one, trained with a broad friction range instead of the measured values, covered 1.24 m ([what the trial separates](docs/RESULTS.md#what-the-october-trial-shows-and-does-not-show)).

[Video of the original policy's first steps, 25 s](https://youtu.be/eCzeuW2WKgY), filmed before the fine-tuning. Standing up and sitting down are scripted.

## What I built

- **Walking policies** trained with PPO in Isaac Lab, on 8,192 simulated robots in parallel.
- **A friction probe.** With the robot hanging, each joint is ramped slowly until it breaks away: 0.17 to 0.96 N m, where the training simulator had none.
- **The fine-tuning.** Joint friction is randomized around those values. In MuJoCo, adding the measured friction had already reproduced much of the shortfall.
- **An export gate.** ONNX and PyTorch outputs are compared on 2,000 inputs; the largest difference was 1.7e-6, against a limit of 1e-5.
- **ROS 2 deployment** with one rule for who commands the joints: after a lost stop signal or stale sensor data the policy is cut off, and a new run needs a restart and a fresh press.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow-dark.svg"><img src="docs/figures/flow-light.svg" alt="Isaac Lab trains, the ONNX export is compared with PyTorch, MuJoCo replays, the GO2 walks. Joint friction measured on the robot goes back into training."></picture>

MuJoCo is a second opinion: it predicted the order of the policies before they went on the robot.

## Run it

```bash
git clone https://github.com/yusufdxb/go2-phoenix.git && cd go2-phoenix
python3 docs/evidence/2026-10-20_abc_hardware/recompute.py
pip install -e ".[dev,real]" && pytest tests -m "not sim and not ros"
```

The script recomputes the trial from the tape readings; the tests need no robot or GPU. Training needs Isaac Lab 3.0 or later ([setup](docs/DEVELOPMENT.md)).

**On hardware:** the deploy code on `main` has been tested in software only. Do not run it on a robot; read the [open safety points](docs/SAFETY.md) first.<a id="safety-layer-tested-in-software-only"></a>

## Evidence

[Results and limits](docs/RESULTS.md) · [Trial protocol and every reading](docs/evidence/2026-10-20_abc_hardware/README.md) · [Evidence ledger](EVIDENCE.md) · [Validation by component](docs/VALIDATION.md) · [One-leg lift on the robot](docs/evidence/2026-11-05_mark_hardware/README.md) · [Changelog](docs/changelog.md)

MIT license. [Citation](CITATION.cff)
