# Validation

Evidence per component, moved from the front-page README. **"GO2" as an environment means a historical run with development code, not a validation of v1.0.0** ([status](../EVIDENCE.md#hardware-status-of-v100)). [`EVIDENCE.md`](../EVIDENCE.md) is the verified / inferred / not-validated ledger.

## Evidence per component

- **Simulation training (PPO, layered-YAML env).** rsl_rl, ~10 shell entry points. Environment: Isaac Lab, workstation GPU.
- **Locomotion policy (stand-v3-h25).** sim eval: 32/32 success. Its slew figures (3.30% nominal / 2.91% under full DR, against a &lt;5% gate) are superseded: they use a legacy raw-action-delta metric that a former development branch replaced with deploy-equivalent clip activation, so they are not comparable to the 33% hardware figure ([why](superseded_results.md#2-every-simulator-slew-saturation-percentage)). Environment: Isaac Lab.
- **ONNX export and torch / onnxruntime parity gate.** `verify_deploy`, max drift 3.8e-06 on the stand-v2 export (2026-04-17) and 4.77e-06 on the stand-v3-h25 export (2026-06-20), both against a 1e-4 tolerance. A 2026-05-21 audit found every pre-audit export dropped observation normalization, so every checkpoint is scheduled for re-export and a fresh parity check before the Gate 7 retry ([EVIDENCE.md](../EVIDENCE.md)). Environment: Workstation, CI.
- **ROS 2 deploy stack and fail-closed safety layer.** 3 bridges, policy node, shared slew cap; unit tests in CI. Environment: CI, GO2.
- **Deploy stack end-to-end.** on-robot trial 2026-04-21 on the Jetson; ran end to end and surfaced the 33% slew saturation; the stand gate was first passed on 2026-10-06 (Live on-robot stand, below). Environment: GO2 (Jetson).
- **Failure detector and Parquet trajectory logging.** rule-based attitude / collapse / slip; unit-tested. Environment: CI.
- **Replay and failure-curriculum fine-tune.** wired and unit-tested in CI (reset bridge, variation sampler, curriculum scheduler); a run on a hardware-captured failure is on the Roadmap. Environment: CI; Isaac Sim hand-off exercised locally.
- **Live on-robot stand (Gate 7).** 2026-10-06: a newer walking policy at zero command passed 2 s, 5 s and 3 x 10 s live stands; the stand-v3-h25 retry is on the Roadmap. Environment: GO2.
- **Live velocity tracking (Gate 8).** 2026-10-07: first walking commands, on a free floor; under-tracks (about 60 % forward, 20 % yaw); likely cause: joint friction, measured on the robot; its effect was not isolated (see RESULTS.md). Environment: GO2, MuJoCo replay.
- **Joint-friction measurement.** static friction 0.24-0.35 N m (hips), 0.17-0.34 N m (thighs), 0.42-0.96 N m (calves). Environment: GO2 (hung robot probe).
- **Stand-mark and free-floor A/B/C trials; friction-aware retrain.** Friction-aware retrains on a free floor (2026-10-20, 12 blocks, n = 4 per arm): forward fraction A 0.677 (incumbent), B 0.994 (around the measured friction), C 1.032 (broad 0-1.6 N m), p = 0.029 for B and for C against A. [`2026-11-05 MARK`](evidence/2026-11-05_mark_hardware/README.md), [`2026-10-20 A/B/C`](evidence/2026-10-20_abc_hardware/README.md), [`2026-10-17 friction model`](evidence/2026-10-17_friction_model/README.md). Environment: GO2 (MARK, A/B/C); Isaac Lab / MuJoCo (friction model).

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

## Roadmap

- Gate 7 retry on the stand-v3-h25 policy: re-export with normalization, confirm the ONNX export behaves as the sim eval predicts, and bring per-step slew saturation under the 5% gate for a 10 s stand.
- Run the failure-replay fine-tuning loop (hardware failure capture, replay in simulation under a randomized physics sweep, fine-tune, redeploy) on a hardware-captured failure.
