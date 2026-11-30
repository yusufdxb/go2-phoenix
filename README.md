<div align="center">

# go2-phoenix

**Sim-to-real locomotion for the Unitree GO2: ONNX parity gate, on-robot walking, and a measured joint-friction gap.**

[![CI](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufdxb/go2-phoenix/actions/workflows/ci.yml)
&nbsp;![Python](https://img.shields.io/badge/python-3.10%2B-blue)
&nbsp;[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
&nbsp;![Robot](https://img.shields.io/badge/robot-Unitree%20GO2-orange)

</div>

---

go2-phoenix trains a locomotion policy in simulation, exports it to ONNX behind a
torch / onnxruntime parity gate, and deploys it to the real GO2 through a ROS 2 policy
node with a fail-closed safety layer. On the robot, a newer walking policy held live
stands and executed walking commands on a free floor. An active joint-friction probe on
the robot measured the friction that the training simulator did not model, and replaying
the walk in MuJoCo with those values lowers simulated tracking to 66 % / 34-47 %, and about 1.25-1.5x those values matches the robot. Every stage is a concrete Python
module with its own CLI, configuration, and (where possible) unit tests.

<p align="center">
  <img src="docs/architecture.svg" alt="Phoenix architecture" width="90%">
</p>

## Demo

A 25-second cut: a policy trained on 8,192 simulated GO2s in Isaac Lab, then
the same policy on the real robot, on a free floor: it holds the stand, walks
forward and makes a partial turn. Getting up from lying flat and sitting down are
scripted joint motions, not the learned policy, which was trained from near the
standing pose. The turn panel shows the sim-to-real gap: in simulation the policy
reaches 87% of a commanded turn, on the real robot 20% (17 of 86 degrees).

<p align="center">
  <a href="https://youtu.be/eCzeuW2WKgY">
    <img src="https://img.youtube.com/vi/eCzeuW2WKgY/maxresdefault.jpg" alt="Watch the Phoenix demo on YouTube" width="640">
  </a>
</p>

## Results

**First live stands and first walking commands on the GO2 (on-robot trial, 2026-10-07).**
A newer walking policy (trained in Isaac Lab, on an unpublished
development branch) passed every live stand gate on the robot at zero command: 2 s, 5 s and three
10 s windows of policy control, body tilt under 0.09 rad, no safety-layer interventions.
Each live start was a scripted stand-up from the folded pose; the policy took over once the
robot was standing. It then executed its first walking commands on a free floor (no gantry
or rope). It walks but under-tracks: about 60 % of the commanded forward distance and about 20 % of the
commanded turn, against 89 % and 76 % for the same policy and command profile replayed
in MuJoCo.

**The cause is measured: unmodeled joint friction.** An active probe on the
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
attribution of that saturation (see [`EVIDENCE.md`](EVIDENCE.md)) is superseded: three
mismatches were live in the 2026-04-21 run (a deploy-only per-step rate
limiter, all four hip joints set to 0.0 in the deploy config while training
used +0.1 left / -0.1 right, and `base_lin_vel` fed to the policy as zeros).
The record identifies which mismatches were present; ranking them is the job of `scripts/deploy_ablation.py` on the `feat/causal-viability-replication` branch, part of the Gate 7 retry on the Roadmap (see its [superseded-results record](https://github.com/yusufdxb/go2-phoenix/blob/feat/causal-viability-replication/docs/superseded_results.md#3-the-gate-7-root-cause-attribution)).

[`EVIDENCE.md`](EVIDENCE.md) is the verified / inferred / not-validated ledger for every claim below.
Full milestone trail: [`docs/changelog.md`](docs/changelog.md).

## Validation

| Component | Evidence | Environment |
|---|---|---|
| Simulation training (PPO, layered-YAML env) | rsl_rl, ~10 shell entry points | Isaac Lab, workstation GPU |
| Locomotion policy (stand-v3-h25) | sim eval: 32/32 success. Its slew figures (3.30% nominal / 2.91% under full DR, against a &lt;5% gate) are superseded: they use a legacy raw-action-delta metric that the `feat/causal-viability-replication` branch has since replaced with deploy-equivalent clip activation, so they are not comparable to the 33% hardware figure ([why](https://github.com/yusufdxb/go2-phoenix/blob/feat/causal-viability-replication/docs/superseded_results.md#2-every-simulator-slew-saturation-percentage)) | Isaac Lab |
| ONNX export and torch / onnxruntime parity gate | `verify_deploy`, max drift 3.8e-06 on the stand-v2 export (2026-04-17) and 4.77e-06 on the stand-v3-h25 export (2026-06-20), both against a 1e-4 tolerance. A 2026-05-21 audit found every pre-audit export dropped observation normalization, so every checkpoint is scheduled for re-export and a fresh parity check before the Gate 7 retry ([EVIDENCE.md](EVIDENCE.md)) | Workstation, CI |
| ROS 2 deploy stack and fail-closed safety layer | 3 bridges, policy node, shared slew cap; 236 unit tests in CI | CI, GO2 |
| Deploy stack end-to-end | on-robot trial 2026-04-21 on the Jetson; ran end to end and surfaced the 33% slew saturation; the stand gate was first passed on 2026-10-06 (two rows down) | GO2 (Jetson) |
| Failure detector and Parquet trajectory logging | rule-based attitude / collapse / slip; unit-tested | CI |
| Replay and failure-curriculum fine-tune | wired and unit-tested in CI (reset bridge, variation sampler, curriculum scheduler); a run on a hardware-captured failure is on the Roadmap | CI; Isaac Sim hand-off exercised locally |
| Live on-robot stand (Gate 7) | 2026-10-06: a newer walking policy at zero command passed 2 s, 5 s and 3 x 10 s live stands; the stand-v3-h25 retry is on the Roadmap | GO2 |
| Live velocity tracking (Gate 8) | 2026-10-07: first walking commands, on a free floor; under-tracks (about 60 % forward, 20 % yaw); cause measured as joint friction (see above) | GO2, MuJoCo replay |
| Joint-friction measurement | static friction 0.24-0.35 N m (hips), 0.17-0.34 N m (thighs), 0.42-0.96 N m (calves) | GO2 (hung robot probe) |
| Stand-mark and free-floor A/B/C trials; friction-aware retrain | Friction-aware retrains on a free floor (2026-10-20, 12 blocks, n = 4 per arm): forward fraction A 0.677 (incumbent), B 0.994 (around the measured friction), C 1.032 (broad 0-1.6 N m), p = 0.029 for B and for C against A. [`2026-11-05 MARK`](docs/evidence/2026-11-05_mark_hardware/README.md), [`2026-10-20 A/B/C`](docs/evidence/2026-10-20_abc_hardware/README.md), [`2026-10-17 friction model`](docs/evidence/2026-10-17_friction_model/README.md) | GO2 (MARK, A/B/C); Isaac Lab / MuJoCo (friction model) |

## Roadmap

- Gate 7 retry on the stand-v3-h25 policy: re-export with normalization, confirm the ONNX export behaves as the sim eval predicts, and bring per-step slew saturation under the 5% gate for a 10 s stand.
- Run the failure-replay fine-tuning loop (hardware failure capture, replay in simulation under a randomized physics sweep, fine-tune, redeploy) on a hardware-captured failure.

## Why this repo exists

Most open-source quadruped RL projects stop at "trained in sim, deployed
once." Phoenix is designed around the loop after the first deployment:
reproducing real failures in sim, using them as training seeds, and shipping
a better policy. The loop is wired and unit-tested in CI. The full pipeline is driven by YAML configs and ~10 shell
entry points.


## Quick start

```bash
# Install Isaac Lab 3.0+ (https://isaac-sim.github.io/IsaacLab/).
export ISAACLAB_PATH=/path/to/IsaacLab

# Train a baseline policy (~4h on an NVIDIA (Blackwell) consumer GPU at 4096 envs)
./scripts/train.sh configs/train/ppo.yaml

# Export to ONNX, bench it, and print the Jetson bringup steps
./scripts/deploy.sh checkpoints/phoenix-base/latest.pt

# Once a failure has been recorded on the real robot, replay it in sim
# (placeholder path for a recorded failure file)
./scripts/replay.sh data/failures/<recorded_failure>.parquet

# Fine-tune with the failure curriculum
./scripts/adapt.sh configs/train/adaptation.yaml
```

For a full layout map, see [`docs/structure.md`](docs/structure.md).

## Two Python contexts, one filesystem

Phoenix runs in two Python environments that never share a process.
Data crosses the boundary as files (`*.onnx`, `*.parquet`, `*.mp4`);
no module imports `torch` *and* `rclpy`.

| Context | Where | Optional extra |
|---|---|---|
| Isaac Lab Python | `$ISAACLAB_PATH/isaaclab.sh -p` | `pip install -e ".[sim]"` |
| System Python + ROS 2 | `/opt/ros/humble` + venv | `pip install -e ".[real]"` |

## Tests

```bash
pip install -e ".[dev]"
pytest tests -m "not sim and not ros"
```

236 unit tests pass torch-free and ROS-free by construction (5 more exercise
the torch path when torch is installed; 4 are marked `sim`/`ros` and deselected
here; re-measured 2026-09-30 with the CI command in a clean Python 3.10 venv:
236 passed, 5 skipped, 4 deselected). They cover the config loader, observation builder, failure detector, trajectory logger,
Parquet round-trip, Halton variation sampler, curriculum scheduler, per-env
variation translation, the fail-closed estop / sensor-freshness predicates,
the projected-gravity helper, the `verify_deploy` parity gate, the ONNX-export
observation-normalizer reconstruction, the `reset_bridge` quat/pose
conversion, the lowcmd bridge config builder, the sweep runner, and the
lab-day harness.

Isaac Lab and ROS 2 paths run manually on the workstation and the robot:

```bash
pytest tests -m sim    # requires Isaac Lab + GPU
pytest tests -m ros    # requires a running ROS 2 environment
```

## Safety semantics on the deploy path

The real-robot side fails closed by default. `ros2_policy_node` and
`lowcmd_bridge_node` both treat a stale `/phoenix/estop` heartbeat as an
asserted estop, not as "OK to keep going." Every gate is a pure function in
`src/phoenix/sim2real/safety.py` and is unit-tested in `tests/test_safety.py`.

- **Startup is locked.** The policy node refuses to publish until it has
  received a fresh `/phoenix/estop` heartbeat with `data == False` AND fresh
  `/imu/data` AND fresh `/joint_states`. During cold startup with any
  precondition unmet, the node stays silent; the bridge's own fail-closed
  watchdog holds the motors with conservative `hold_kp` / `hold_kd` gains.
- **Past the grace window**, an unmet precondition latches the abort with a
  specific reason (`estop_publisher_missing`, `estop_heartbeat_stale`,
  `external_estop`, `sensor_missing`, `sensor_stale`); the node publishes the
  safe default stand pose.
- **Slew-rate cap is shared.** Both sides call
  `per_step_clip_array(target, current, MAX_DELTA_PER_STEP_RAD)` with the
  constant living in `safety.py`.
- **Wireless / joystick deadman**: stale input *or* released button publishes
  `estop=True` within one tick.

The relevant knobs live under `safety:` in `configs/sim2real/deploy.yaml`.
Defaults are deliberate and tighter than the upstream Unitree examples.

## Configuration model

YAML files under `configs/` support a Hydra-style `defaults:` chain:

```yaml
# configs/env/slippery.yaml
defaults:
  - base
domain_randomization:
  friction_range: [0.05, 0.4]   # overrides base
```

All configs are serialized into each run's log directory as `train.yaml` /
`env.yaml`, so a rollout is fully reproducible from the artifact alone.

## Limitations

- **Failure-curriculum adaptation.** The `reset_bridge` is wired
  (env-origin-relative poses, xyzw to wxyz quat conversion, configurable
  seed-row and opt-in velocity write) and unit-tested. `adaptation.yaml`
  ships with `failure_sample_fraction: 0.0`; it is raised once
  hardware-captured parquets exist to validate against. The opt-in velocity
  write passes body-frame velocities into Isaac Lab's world-frame
  `write_root_velocity_to_sim` unrotated; for a failure seeded at a
  non-trivial orientation the injected velocity points the wrong way. It is
  off by default; a proper fix rotates by the base quaternion first.
- **Replay variation application.** The pure-Python variation
  translation in `replay/apply_variations.py` is unit-tested in CI; the
  Isaac Sim hand-off in `replay/reconstruct.py` runs in simulation on a local workstation.
- **rsl_rl 3.0 iter-0 logging artifact.** Fine-tune from a trained baseline
  uses `init_at_random_ep_len=False`; without it, `runner.learn` reports an
  iter-0 "mean reward near 0" even with a byte-exact warm-start. Cosmetic
  only, the warm-start itself is correct.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
