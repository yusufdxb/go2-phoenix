# Policies

For research in simulation. Not hardware-validated, not ready to deploy.

The weights are assets of the [v1.0.0 release](https://github.com/yusufdxb/go2-phoenix/releases/tag/v1.0.0), under the
[MIT license](../LICENSE). `phoenix fetch` downloads them and checks every hash. Here are their training configurations and limits.

`phoenix policies --long` prints this from [`registry.json`](registry.json), which pins the SHA-256 of
every file, the training commit and the seed.

| Policy | Stance | Trained for | On the robot | Not shown |
|---|---|---|---|---|
| `walk-a` | 32 cm | walking, no joint friction | 0.81 m of 1.20 m, mean of 4 walks; once walk, MARK, walk | turns reach about a fifth of the command |
| `walk-b` | 32 cm | `walk-a` plus 1,000 iterations with friction around the measured values | 1.19 m of 1.20 m, mean of 4 | turns, other speeds, other floors |
| `walk-c` | 32 cm | `walk-a` plus 1,000 iterations with broad friction | 1.24 m of 1.20 m, mean of 4 | turns, other speeds, other floors |
| `walk-tall` | 34 cm | walking in the tall stance | **stood only**, around two MARK runs | walking |
| `walk-tall-fast` | 34 cm | up to 2.5 m/s, cut to 1.0 here | **never** | everything on the robot; speeds above 0.6 m/s are not in the benchmark |
| `mark-short` | 32 cm | MARK: shift, lift the rear-right leg, hold, recover | three runs, 21 to 22 cm | other floors |
| `mark-tall` | 34 cm | the same in the tall stance | two runs, 20 cm | after walking |

**Inputs.** Walkers read 45 values: gyro, gravity direction, velocity command, joint positions and
velocities, last action. MARK reads 58: the same and 13 for its clock. Neither uses a camera, foot sensors or
an estimate of the base velocity. **Output:** 12 joint offsets, times 0.25, added to the stance, at 50 Hz,
tracked at 25 N m/rad and 0.5 N m s/rad.

**Files.** Weights, downloaded: `policy.onnx` (walkers keep theirs in `policy.onnx.data`). Here: the export `manifest.json`, and
the full training configuration (`training_spec.json`, or `spec.json` for MARK). The PyTorch checkpoints:
`phoenix fetch --checkpoints` (without CUDA, load them with `map_location="cpu"`).

**Retraining.** `walk-a`, `walk-b`, `walk-c` and `walk-tall-fast` start from nothing or from a released
checkpoint. `walk-tall` and both MARK policies were trained in several stages from checkpoints that are not
released, so their last stage cannot be rerun exactly. [`lineage.json`](lineage.json) lists every stage back to the
random initialization, and says which links were checked against both files and which are inferred. The checkpoint of `mark_s42_r6`, a stage
of both MARK policies, is missing: their ancestry before `mark_r7_off_s2` is inferred. The training commits in the registry are on development branches that are not public;
the training code itself is here.

**Use.** Research on a GO2, or in simulation. They were trained for flat ground, do not see obstacles, and do
not know people. They are not approved for any robot: read [SAFETY.md](../docs/SAFETY.md) first. They were trained in Isaac Lab on
the GO2 model that ships with it ([notice](../THIRD_PARTY.md)).
