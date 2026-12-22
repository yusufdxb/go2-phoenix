# Development

Moved from the front-page README.

## Why this repo exists

Most open-source quadruped RL projects stop at "trained in sim, deployed
once." Phoenix is designed around the loop after the first deployment:
reproducing real failures in sim, using them as training seeds, and shipping
a better policy. Every stage is a concrete Python module with its own CLI, configuration, and (where possible) unit tests. The loop is wired and unit-tested in CI. The full pipeline is driven by YAML configs and ~10 shell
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

For a full layout map, see [`docs/structure.md`](structure.md).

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

517 unit tests pass torch-free and ROS-free by construction (5 more exercise
the torch path when torch is installed; 150 are marked `sim`/`ros` and deselected
here; re-measured 2026-12-22 with the CI command in a clean Python 3.10 venv:
517 passed, 6 skipped, 150 deselected; the sixth skip needs
an executable and weights that are not in this repository). They cover the config loader, observation builder, failure detector, trajectory logger,
Parquet round-trip, Halton variation sampler, curriculum scheduler, per-env
variation translation, the fail-closed estop / sensor-freshness predicates,
the projected-gravity helper, the `verify_deploy` parity gate, the ONNX-export
observation-normalizer reconstruction, the `reset_bridge` quat/pose
conversion, the lowcmd bridge config builder, the sweep runner, and the
lab-day harness.

Isaac Lab and ROS 2 paths run manually on the workstation and the robot:

```bash
pytest tests -m sim    # requires Isaac Lab + GPU
pytest tests -m ros    # requires ROS 2 and the unitree_go messages; run in CI under both RMWs
```

## Safety semantics on the deploy path

### Before every start of the motor bridge

**No other controller may be active, and the robot must be supported or lying. At every start with `--live`, not only after a latch.** One person
holds the robot's own remote. The bridge takes the motors by itself:

- Without a deadman it sends hold at kp 20 about 1.3 s after its start (0.5 s to settle, 0.8 s deadman timeout).
- A "stop" from the deadman makes it send hold at once, also within the first 0.5 s, as soon as it has read `/lowstate`.
- Until then it sends nothing. If the previous controller has already let go, **nothing commands the motors in between**, and a standing robot
  can fall. If it has not let go, two controllers command them.
- Once it hears a held deadman, it follows whatever joint targets arrive, at kp 25.


Timeouts and control timers run on `CLOCK_MONOTONIC`, so a step of the wall clock (NTP, a board without a clock
battery) neither hides a dead node nor stops a healthy one. `tests/ros` starts the shipped nodes as real processes, steps their
wall clock by 30 s both ways, and kills, freezes and duplicates them. It shows what the software commands, with the bridge in dry
mode; it is not evidence about the robot.

A node whose ticks pause for longer than its shortest timeout (bridge and policy node 0.2 s, deadman nodes 0.5 s, state bridge 0.2 s)
does not trust anything that queued up meanwhile. The bridge and the policy node latch, a deadman node says stop, the state bridge
falls silent, each until it is restarted (`sim2real/liveness.py`). While the bridge is frozen, the motors keep their last command:
nothing in this repository catches that.

The effective limits are tighter, because a message counts from up to two ticks before it arrived. A pause of the bridge of 0.165 s can already latch it
with every source alive, on the age of `/lowstate`, and from 0.18 s it always does (simulated, over the phases of the timers). In the review a
0.19 s freeze did.

A node that cannot settle, because it keeps pausing for longer than its limit, uses no message at all. It logs the reason 3 s after its
first tick and every 3 s after that.

Not covered: a message delayed on its way, for example a deadman on another computer over a bad network. The messages carry no
send time that could be compared, so they count from their arrival.

### How long the motors can follow a dead source

With the timeouts of `configs/sim2real/deploy.yaml`. The first three were measured in the review of #14, in software, with real processes and the
bridge in dry mode; the motors themselves were never part of a measurement.

| What is lost | Until hold |
|---|---|
| policy node dies | 0.3 s |
| deadman node dies | 0.9 s |
| remote lost, deadman node running | 0.66 s until the deadman node says stop; hold follows with the next tick of the bridge, 0.02 s |
| remote lost, and the deadman node dies before it says stop | 2.1 s, calculated |
| the bridge itself is frozen or gone | **no limit** |

The calculated case adds up the worst of everything: 0.5 s remote timeout, 0.5 s stall of the deadman node just below its limit, 0.1 s publish
period, 0.8 s deadman timeout and 0.2 s stall of the bridge just below its limit. During all of this the policy goes on, so the robot does what the
policy wants, without a deadman. The robot's own remote is the only stop that does not depend on this chain.

### After a latch

The bridge latches for good on a stop, a lost deadman, a second or replaced publisher, or after it was frozen itself. **The latch does not stop the policy,
and a restarted bridge follows a running policy at once, from whatever posture the robot is in.** So:

1. Zero command. Robot supported or lying. One person holds the robot's own remote.
2. Stop the policy node first, and anything that publishes `/cmd_vel`.
3. Stop the bridge. The motors are then left with its last command.
4. Check again what applies [before every start](#before-every-start-of-the-motor-bridge), then start in this order: deadman node, button
   held; state bridge; motor bridge; policy node.

**The bridge may latch at the start although nothing is wrong**, more likely on a loaded computer: in the review it did so in 1 of 19 starts. That is
the safe direction. The robot then holds and does not follow the policy. Read the reason in the bridge's output, find out what loads the
computer, and start again from step 1. Do not restart the bridge alone.

A restarted policy or deadman node needs a restarted bridge every time, however long the pause: the bridge
recognises publishers by identity. A killed node also stays in the ROS graph for up to about 20 s.

The real-robot side fails closed by default. `ros2_policy_node` and
`lowcmd_bridge_node` both treat a stale `/phoenix/estop` heartbeat as an
asserted estop, not as "OK to keep going." Every gate is a pure function in
`src/phoenix/sim2real/safety.py` and is unit-tested in `tests/test_safety.py`.

- **Startup: no inference, but not silence.** The policy node does not run the policy until it
  has received a fresh `/phoenix/estop` heartbeat with `data == False` and fresh
  `/imu/data` and `/joint_states`. **While it waits it sends the default pose on every tick,
  and a bridge that hears a held deadman follows it at kp 25**, clipped to 0.175 rad from the
  measured posture. So the joints move towards the default pose before the policy runs.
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

## Citation

See [`CITATION.cff`](../CITATION.cff).
