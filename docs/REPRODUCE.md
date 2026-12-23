# Reproduce Phoenix

**Weights:** not published yet, pending an answer from NVIDIA on redistribution. Marked **(weights)** below is what
waits for them. Their hashes are fixed in [`policies/registry.json`](../policies/registry.json) already, and
`phoenix fetch` will download and check them as soon as they are release assets. No code has to change.

## 1. Install, and run the policies

```bash
git clone https://github.com/yusufdxb/go2-phoenix.git && cd go2-phoenix
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[play]"
phoenix fetch --model-only && phoenix verify
phoenix play        # (weights)
```

For exactly the versions this release was tested with, on Python 3.10 to 3.12:

```bash
pip install --require-hashes -r requirements.lock && pip install --no-deps -e .
```

The robot model (30 MB) comes from MuJoCo Menagerie at a pinned commit, every file checked. `phoenix verify` checks everything that is installed.

## 2. Reproduce the results: about a minute

```bash
phoenix bench                                                        # simulation benchmark (weights)
python docs/evidence/2026-10-20_abc_hardware/recompute.py            # walking trial, from the tape readings
python docs/evidence/2026-11-05_mark_hardware/recompute.py --check   # MARK, from the robot's telemetry
```

`phoenix bench` ends with "Matches the published results" or lists what differs by more than its tolerance.
The studies rerun with `scripts/study_transition_blend.py` and `scripts/study_target_clip.py` (weights).

## 3. Retrain: a GPU and Isaac Lab

Tested with Isaac Lab v3.0.0-beta (`a4a7602f`), Isaac Sim 6.0.0, rsl-rl 5.0.1, PyTorch 2.10, Python 3.12,
on a consumer GPU with 12 GB. Install Isaac Lab as its guide says, then:

```bash
phoenix fetch --checkpoints walk-a
PYTHON=/path/to/isaaclab/python ARMS="B C D" SEEDS="60" scripts/train_friction_arms.sh
```

The checkpoint of `walk-a` is a weight file too **(weights)**; to start without it, train the policy from nothing first,
below, and pass it as `BASE`. The script fine-tunes `walk-a` with measured friction (B), broad friction (C) and none (D): 1,000 iterations on
4,096 robots each. For a policy from nothing:

```bash
python scripts/train_velocity.py --spec vnext3 --seed 47 --num-envs 8192 --max-iterations 3001 \
    --run-name walk --headless
```

Then export and score. This works without our weights:

```bash
python -m phoenix.sim2real.export --checkpoint model_3749.pt --output policy.onnx --verify
python scripts/score_walkers.py policy.onnx
```

PhysX on a GPU is not bit-reproducible. The same seed gives a similar policy, not the same file.
MARK trains with `scripts/train_mark.py`; see [which policies can be retrained](../policies/README.md).

## 4. The robot: not yet

The deploy code on `main` has never driven the robot, does not accept the released policies yet, and in simulation
[its target clip stops every released walker](evidence/2026-12-23_target_clip/README.md). Read
[SAFETY.md](SAFETY.md) and the [January checks](command_ownership.md#checks-on-the-robot-in-january-in-order-of-risk). Level 4 opens when they have passed.

## What was tested with what

| Part | Versions |
|---|---|
| Playground, benchmark | Ubuntu 22.04; Python 3.10 with MuJoCo 3.17 and ONNX Runtime 1.18; Python 3.12 with MuJoCo 3.5 and ONNX Runtime 1.23 |
| Training | the versions above, Linux only |
| ROS 2 nodes | ROS 2 Humble, FastDDS and CycloneDDS, in software |
| Robot | GO2 EDU, Jetson Orin NX 16 GB, development branch, October and November 2026 |
