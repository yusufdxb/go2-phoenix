# Evidence Index

Last reviewed: 2026-12-24 (hardware status of v1.0.0 stated; superseded results and friction data moved here). This page exists so a reviewer can see, at a glance,
what is **verified by reproducible artifact**, what is **inferred from
indirect evidence**, and what is **open** in this repo. If a
claim in the README is not listed here as Verified, treat it as Inferred or
Open until proven otherwise.

## Hardware status of v1.0.0

**Not validated on hardware.** v1.0.0 is simulation-validated research. The entries below that name the GO2 are historical experiments, kept because
they are what was measured:

| | What happened | What it does not show |
|---|---|---|
| Policies `walk-a`, `walk-b`, `walk-c`, `mark-short`, `mark-tall` | small trials in October and November 2026: one robot, one lab floor, one or two commands | that they work on another robot or floor, at other speeds, or turn well |
| `walk-tall` | stood | walking |
| `walk-tall-fast` | never ran on a robot | anything on hardware |
| Code that drove those trials | a development branch with a torque limit; a few of its files are here [byte for byte](policies/hardware_code.json) | anything about the ROS 2 nodes here |
| **ROS 2 deploy nodes of v1.0.0** | never drove a robot; they do not accept the seven policies, and [their target clip stops them in simulation](docs/evidence/2026-12-23_target_clip/README.md) | |
| April 2026 runs | older policies and an older deploy stack | anything about v1.0.0 |

Commits named in this repository that are not in the history of `main` are kept in a private archive.

## Verified

Claims with a reproducible artifact in this repo or a captured log.

- **Live stand gates and first walking commands on the GO2 (2026-10-06/07)**: a newer
  walking policy (`walk-a`, run with code of a development branch) passed the staged hardware
  gates at zero command (2 s, 5 s, 3 x 10 s of policy control; max tilt 0.082 rad; no
  target altered by the safety layer), then ran three short walking commands on a
  free floor (no gantry or rope): 0.71 m measured for a 0.3 m/s, 4 s command (about 60 %), 17-19 deg for a
  0.5 rad/s, 3 s turn (about 20 %). Captured logs are held with the development branch.
- **Measured joint static friction (2026-10-07)**: active breakaway probe on the hung
  robot, estimator validated in MuJoCo against set friction (0-1.5 N m recovered within
  0.03 N m): hips 0.24-0.35, thighs 0.17-0.34, calves 0.42-0.96 N m. [Data](docs/evidence/2026-10-07_friction_probe/README.md). A MuJoCo replay of
  the hardware command profiles with these values gives 66 % forward / 34-47 % yaw
  tracking, against 89 % / 76 % without friction.
- **Friction-aware walking retrain, simulation only (2026-10-17)**: two policies retrained
  from the incumbent with a joint-friction actuator model (B: around the measured values;
  C: broad 0-1.6 N m). In MuJoCo replay over the identified friction family, tracking error
  falls from 0.585 (incumbent) to 0.258 (B) and 0.128 (C) on the hardware command presets;
  both pass ONNX parity and the sim2sim gate. In the frictionless environment B and C
  overshoot the command. Reproduction: [docs/REPRODUCE.md](docs/REPRODUCE.md). Evidence and limits:
  [docs/evidence/2026-10-17_friction_model/](docs/evidence/2026-10-17_friction_model/README.md).

- **A/B/C walking trial on the physical GO2 (2026-10-20)**: incumbent (A)
  against the two friction-aware retrains (B: around the measured friction; C: broad
  0-1.6 N m), 12 balanced blocks on a free floor, 0.3 m/s for 4 s (1.20 m commanded),
  every walk taped. Forward fraction (tape / commanded): A 0.677, B 0.994, C 1.032;
  exact permutation p = 0.029 for B and for C against A (n = 4 per arm). C also cut
  heading drift from 1.48 to 0.20 deg. MuJoCo predicted the same ordering (0.54, 0.84,
  0.98). No safety latch fired in 26 valid trials; the bridge was the only `/lowcmd`
  publisher in all 43 logs. One command, one floor, one day. Evidence, deviations and
  limits: [`docs/evidence/2026-10-20_abc_hardware/`](docs/evidence/2026-10-20_abc_hardware/README.md).
  Tape resolution is about 1.3 cm (1.1 % of 1.20 m). Not shown: that friction alone made the
  difference. B and C had 1,000 more training iterations than A, C did not use the measured
  values, and no arm was fine-tuned without friction. B and C also differ in viscous friction
  range, jitter and seed. That the plan predates the walks rests on its commit date
  (2026-10-18), because it was published only after them.
- **MARK on the physical GO2 (2026-11-05)**: five complete runs, no falls, 0 control-loop overruns,
  policy step p99 under 1.8 ms. The rear-right foot rose 21 to 22 cm in the short stance and 20 cm in the
  tall one above the plane of the support feet (joint encoders; two independent computations agree within 2 mm),
  as in MuJoCo. One run was stand, walk, stop, MARK, stand, walk, stand. The switch
  from walking to MARK is hard: 96 to 276 rad/s2 of joint acceleration. Recomputed from published telemetry:
  [docs/evidence/2026-11-05_mark_hardware/](docs/evidence/2026-11-05_mark_hardware/README.md). An earlier entry
  gave a raise of about 80 mm, which the telemetry does not support.
- **Control for the October trial, simulation (2026-12-23)**: preregistered; fine-tuning without joint friction covers
  63 to 64 % of the distance (3 seeds), the original 61 %, with friction 91 to 108 % (5 seeds). Turning is unclear.
  [docs/evidence/2026-12-23_friction_control/](docs/evidence/2026-12-23_friction_control/README.md)
- **Released policies in MuJoCo (2026-12-23)**: `phoenix bench` reruns `benchmarks/v1.json`; it matched on
  MuJoCo 3.5 and 3.17. Stand up, walk, stop, MARK, walk, sit completes in 39, 40 and 38 of 40 randomized episodes
  for the three policy sets.
- **The 0.175 rad clip of the deploy nodes on main, simulation**: no released walker walks with it, 15 of 15 cases
  fail; all 15 walk with the torque limit of the hardware runs.
  [docs/evidence/2026-12-23_target_clip/](docs/evidence/2026-12-23_target_clip/README.md)
- **1360 unit tests green in CI**: `pytest tests -m "not sim and not ros"`
  (2026-12-24, Python 3.10 and 3.12, with PyTorch, MuJoCo and the released weights; 6 listed skips, 4 known failures). Coverage
  listed in [docs/DEVELOPMENT.md Tests](docs/DEVELOPMENT.md#tests).
- **ONNX↔torch parity gate**: `verify_deploy` reports max abs-diff
  **3.8e-06** on the stand-v2 candidate, against a 1e-4 tolerance. Serialized
  by the 2026-04-17 pre-lab gate run: `steps=200 max_diff=3.815e-06
  mean_diff=5.449e-07 tol=1.0e-04 -> PASS`, i.e. 26x under tolerance. (The
  gate transcript was removed from this repo when hardware identity was
  scrubbed; the numbers are inlined here so the claim stays checkable.)
  Caveat (audit 2026-05-21): this gate compares ONNX vs TorchScript exports
  of the *same* `_ExportablePolicy` wrapper, so it verifies runtime numeric
  parity but cannot catch a wrong wrapper. The audit found that
  `export._load_normalizer` searched for checkpoint keys rsl_rl 3.x never
  writes (the `EmpiricalNormalization` buffers live inside `actor_state_dict`
  as `obs_normalizer._mean/_var`), so every pre-2026-05-21 export silently
  dropped observation normalization despite `empirical_normalization: true`
  in every training config. Fixed in branch `audit-fix/skeptic-2026-05-21`;
  all checkpoints must be re-exported and re-parity-checked, and the
  corrected export must be re-verified on hardware before any Gate-7 retry.
- **Stand-v2 sim rollout**: 16 / 16 success @ 20.0 s mean length, 4096-env
  PPO. Raw metrics were recorded in the 2026-04-17 pre-lab rollout json,
  removed from this repo in the hardware-identity scrub; the headline
  figures are the 16/16 success and 20.0 s mean episode length quoted here.
- **Stand-v3-h25 slew-saturation fix (2026-06-16/20)**: the month-long Gate-7
  saturation was attributed to Isaac's `randomize_actuator_gains` zeroing
  explicit (DCMotor) actuator gains; replaced with a custom
  `scale_explicit_actuator_gains` startup term. **That single-cause
  attribution is superseded**: three deploy-path mismatches were live in the
  2026-04-21 run (a deploy-only per-step rate limiter, all four hip joints set
  to 0.0 in `deploy_stand_v2.yaml` while training used +0.1 left / -0.1 right,
  and `base_lin_vel` fed to the policy as zeros), and which dominates is
  Open until the ablation runs (a script of a former
  development branch, not public; [record](docs/superseded_results.md#3-the-gate-7-root-cause-attribution)). The winning recipe
  (`configs/env/stand_v3_h25.yaml`: `action_rate -3` + per-motor
  `slew_sat_hinge -25` + full `[0.85,1.15]` actuator DR, 800-iter fine-tune)
  evaluated at **32/32 success**, 16 envs x 32 episodes via
  `phoenix.training.evaluate` on `stand_nodr.yaml` / `stand_v3_h25.yaml`. Its
  slew figures (3.30% nominal / 2.91% under full DR, against a <5% gate) are
  **superseded**: they use a legacy raw-action-delta metric that the same branch
  replaced with deploy-equivalent clip activation, so they are not comparable
  to hardware slew figures ([record](docs/superseded_results.md#2-every-simulator-slew-saturation-percentage)). ONNX-torch parity **4.77e-06** on
  the stand-v3-h25 export. The 800-iter checkpoint is the deliverable; a
  1500-iter run of the same config regressed slew to 5.31% (same legacy
  metric; return traded up), so training is early-stopped at 800. Deliverable at
  `checkpoints/phoenix-stand-v3-h25-final/` (weights gitignored, local only).
- **v3b flat-velocity sim eval**: 0.091 m/s lin_err, 0.087 rad/s ang_err,
  32 / 32 success on `Isaac-Velocity-Flat-Unitree-Go2-v0`, 16 envs × 32
  episodes, after the warp-array `flat_tracking_error` fix. Reproduce with
  `phoenix.training.evaluate`.
- **v4 negative result**: written up as a negative result at
  [`checkpoints/phoenix-flat-v4/NEGATIVE_RESULT.md`](checkpoints/phoenix-flat-v4/NEGATIVE_RESULT.md);
  v4 was not shipped.
- **Slew-saturation root-cause analysis**: four training runs (v3b
  fine-tune, slewhinge w=-50, slewhinge w=-5, scratch w=-50) all converge
  to the same 0.57-0.66 m/s lin_err band. The table was removed from the README in commit 121c64c; see git history. Full
  analysis was recorded in the 2026-04-19 retrain note, removed from this
  repo in the hardware-identity scrub; the four-run convergence band quoted
  here is the result it reported.
- **Hardware deploy chain ran live, 2026-04-18**: `ros2_policy_node`,
  `lowcmd_bridge_node`, estop, parity gates all ran on the GO2 end-to-end.
  Outcome: 30.23% per-step slew saturation specifically at `cmd_vel = 0`,
  which directly motivated stand-v2.
- **Mode-switch runtime**: `policy.mode_switch.enabled` flag, hysteresis +
  25-tick linear blend, unit-tested; runtime path is implemented
  and tested, see "Open items" below for hardware status.
- **Fail-closed safety semantics**: every safety gate (`estop_publisher_missing`,
  `estop_heartbeat_stale`, `external_estop`, `sensor_missing`, `sensor_stale`)
  is a free function in `src/phoenix/sim2real/safety.py` with unit tests in
  `tests/test_safety.py`. Slew cap shared between policy node and bridge via
  `per_step_clip_array(...)`.
  This is about the gates in software, not about the robot. The version on
  `main` must not run on a robot: the [README](README.md#safety-layer-tested-in-software-only)
  lists the open problems.

## Inferred

Claims supported by indirect evidence but not directly measured.

- **"Phoenix loop" generalizes sim → real → fine-tune → real.** The
  *architecture* exists end-to-end (env, training, ONNX export, ROS 2
  deploy, failure detector + parquet logger, replay, adaptation). The loop
  has not closed on real failure data (see "Open items").
- **stand-v2 will hold the robot upright on hardware.** Inferred from sim
  rollout (16/16) + parity gate (3.8e-06) + the 2026-04-20 dryrun showing
  16.67% slew sat localized to rear thighs (posture-mismatch, not policy
  fault). The live 10 s × 3 stand is Open.
- **The 2026-04-19 single-policy path is exhausted.** Supported by 4
  converging negative runs, not by a formal exploration of the
  reward-weight space.
- **Mode-switch on hardware = stand-v2 at cmd=0, v3b for nonzero.** Logic is
  unit-tested in sim; behavior on hardware is inferred from the two
  sub-policies' individual behavior, not measured as a switched system.

## Open items

Claims that require hardware time or further experiments. Treat as Open.

- **Gate 7 with the stand-v3-h25 policy**: 10 s live stand x3 on real GO2 in low-level mode.
  Re-run is Open (the gate passed on 2026-10-06 with a newer walking policy, see Verified).
  The stand-v3-h25 sim slew figures (3.30% / 2.91%) that were read as clearing
  the <5% gate are legacy-metric and superseded (see Verified above), and the
  cause of the 2026-04-21 saturation is Open until the ablation runs, so the sim-side
  blocker is not shown to be resolved. Live hardware retry is Open.
- **60 s recording sequence for policy-health-monitor**: written, tested in software and exported
  through PHM's own reader; never run on the robot, and this repository's policy node cannot load the
  policy it is for ([docs/phm_stage1_recording.md](docs/phm_stage1_recording.md)).
- **Gate 8 beyond one forward command**: the friction-aware retrains walked the full
  commanded distance forward on hardware (see Verified, 2026-10-20), but turns, faster
  commands and a second floor surface are Open on the robot.
- **Friction under load**: the 1.25-1.5x factor that makes the replay match is a
  hypothesis (friction measured unloaded, legs hanging); loaded measurement is Open.
- **Failure-curriculum adaptation against real-robot parquets.**
  `adaptation.yaml` ships with `failure_sample_fraction: 0.0`; the headline
  adaptation result (16.64 / 100% on slippery) is **plain warm-start PPO**,
  not the failure curriculum. The reset bridge is wired and unit-tested; driving it with real captures is Open.
- **Adapt result generalization.** The `phoenix-adapt` numbers are sim-on-sim
  (slippery overlay); unseen disturbances and the real robot are Open.
- **Halton replay reconstruction in Isaac Sim.** Pure-numpy translation in
  `replay/apply_variations.py` is unit-tested; the Isaac-Sim
  mass/friction/init-velocity hand-off in `replay/reconstruct.py` has been
  exercised locally but hardware-rollout comparison is Open.
- **Cross-terrain transfer of v3b.** Trained and evaluated on flat-v0 only.
  Rough-v0 was retired after the 2026-04-14 dryrun showed 99.5% slew sat.

## Artifacts

- Sim eval metrics: inlined above (the 2026-04-17 gate transcript and
  rollout json were removed in the hardware-identity scrub)
- Negative results: `checkpoints/phoenix-flat-v4/NEGATIVE_RESULT.md`
- Deploy runbook: `docs/deploy_mode_switch_runbook.md`
- Demo videos: regenerated locally via `scripts/demo.sh` (media/ is not tracked)
- Hardware logs (parquet) are not in this repo.
