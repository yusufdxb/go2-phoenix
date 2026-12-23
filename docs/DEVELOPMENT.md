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

753 unit tests pass torch-free and ROS-free by construction (5 more exercise
the torch path when torch is installed; 194 are marked `sim`/`ros` and deselected
here; re-measured 2026-12-22 with the CI command in a clean Python 3.10 venv:
753 passed, 6 skipped, 194 deselected; the sixth skip needs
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

- It sends hold at kp 20 as soon as it has settled (0.5 s) and heard the deadman node, or without one after 0.8 s more.
- Until then it sends nothing. If the previous controller has already let go, **nothing commands the motors in between**, and a standing robot
  can fall. If it has not let go and shows up as a publisher of `/lowcmd`, the bridge withdraws.
- It follows joint targets only after the operator has let go of the deadman and pressed it again: **[the procedure](command_ownership.md#for-the-operator)**, with
  what every state means and what the robot does when control is lost.


Timeouts and control timers run on `CLOCK_MONOTONIC`, so a step of the wall clock (NTP, a board without a clock
battery) neither hides a dead node nor stops a healthy one. `tests/ros` starts the shipped nodes as real processes, steps their
wall clock by 30 s both ways, and kills, freezes and duplicates them. It shows what the software commands, with the bridge in dry
mode; it is not evidence about the robot.

A node whose ticks pause for longer than its shortest timeout (bridge and policy node 0.2 s, deadman nodes 0.5 s, state bridge 0.2 s)
does not trust anything that queued up meanwhile. The bridge gives up control, the policy node latches, a deadman node says stop, the state bridge
falls silent, each until it is restarted (`sim2real/liveness.py`). While the bridge is frozen, it sends nothing, and
nothing in this repository catches that. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying.

**One old message can still get out when a frozen node wakes**: the one it was sending when it froze. No check inside the process can call it
back. **After a freeze longer than the node's limit** there was at most one per topic, decided before the freeze, and the first message out: 0 second messages in 6320 freezes, which
excludes a rate above about 0.05 %. How long it takes after waking has no bound: up to 56 ms were measured on a loaded desktop. If the node is frozen again within a fraction of a
millisecond, the same message leaves only after the second freeze (7 of 40 when provoked), as old as both together. That may be what the review saw once, an old target 4 s after waking;
its cause was not established. How often it happens at a random moment, measured twice with different programs:

| Old messages per freeze | Bridge, FastDDS | Bridge, CycloneDDS | Policy node, FastDDS | Policy node, CycloneDDS |
|---|---|---|---|---|
| [ours](evidence/2026-12-22_freeze_window/README.md), `tests/ros/freeze_window.py` | 5 of 1000 | 4 of 1000 | 2 of 1000 | 0 of 1000 |
| independent review | 20 of 3000 | 18 of 3000 | 4 of 1500 | 1 of 1500 |

For the robot that means:

- **From the bridge:** one command at kp 25 that may be as old as the freeze. Its targets are within 0.175 rad of the posture measured *before* the
  freeze, not of the present one. Then the last target at hold gains, clipped to 0.175 rad around the present posture. The bridge waits for that posture for five ticks. **During the wait
  it sends nothing, also if a stop arrives.** It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying. If `/lowstate` is gone, hold comes with the sixth tick, about 0.1 s after waking, around the posture from before the freeze.
- **From the policy node:** one target. After a gap of more than 0.1 s between two targets the bridge does not use the first one: it can be as old as the gap. Without that rule, one old target after a stall
  just below 0.2 s prolonged the drive to 0.34 to 0.37 s in 9 of 200 runs. The policy node in turn decides nothing on sensors from before a pause of its own of more than 0.1 s.
- **From a deadman node:** one old "held", then "stop". It can only matter if the bridge has not given up yet, after a freeze of 0.5 to 0.8 s.
- **From the state bridge:** one old message on each of its two topics, `/imu/data` and `/joint_states`.
- **From the player:** one old velocity command followed by zero.

The effective limits are tighter, because a message counts from up to two ticks before it arrived. A pause of the bridge of about 0.15 s can already end its control
with every source alive, and from 0.18 s it always does (simulated, over the phases of the timers). **For a pause of the policy node about 0.11 s can be enough**, because the bridge does not use the first target after a gap and the policy node
waits for new sensors: in the simulated ROS control was lost in 5 of 20 pauses of 0.11 s, 15 of 20 of 0.13 s and 20 of 20 of 0.14 s; before that rule in none of them. With real processes and 0.14 s it was 8 of 8, before 1 of 8. In the review a
0.19 s freeze did.

**Control never returns by itself**, however short the stall was. Either the bridge did not let go at all, or it takes a new run and a new press
(`test_control_never_returns_by_itself_after_a_stall`).

Every node logs a pause of its own of more than 0.1 s: `this node paused for 0.123 s until ...` (monotonic time).

A node that cannot settle, because it keeps pausing for longer than its limit, uses no message at all. It logs the reason 3 s after its
first tick and every 3 s after that.

Not covered: a message delayed on its way, for example a deadman on another computer over a bad network. The messages carry no
send time that could be compared, so they count from their arrival.

### How long the motors can follow a dead source

With the timeouts of `configs/sim2real/deploy.yaml`. The first three were measured in the review of #14, in software, with real processes and the
bridge in dry mode; the motors themselves were never part of a measurement.

| What is lost | Until the bridge gives up control |
|---|---|
| policy node dies | 0.3 s |
| deadman node dies | 0.9 s |
| remote lost, deadman node running | 0.66 s until the deadman node says stop; the bridge follows with its next tick, 0.02 s |
| remote lost, and the deadman node dies before it says stop | 2.1 s, calculated |
| the bridge itself is frozen or gone | **no limit** |

The calculated case adds up the worst of everything: 0.5 s remote timeout, 0.5 s stall of the deadman node just below its limit, 0.1 s publish
period, 0.8 s deadman timeout and 0.2 s stall of the bridge just below its limit. During all of this the policy goes on, so the robot does what the
policy wants, without a deadman. The robot's own remote is the only stop that does not depend on this chain.

### After a loss of control

The bridge gives up control for good on a stop, targets older than 0.2 s, a lost deadman, a second or replaced publisher, a stale `/lowstate`, a closed terminal, or after it was frozen itself. What the robot does then is chosen at the start,
and `--live` refuses to start without the choice:

- `--after-loss hold` keeps the last target.
- `--after-loss lower` keeps it for 1 s and then lowers the robot to the folded pose in 2 s. **Experimental, gantry only: a proposal that was tested in simulation only** and that the owner of the robot has to
  [decide on](command_ownership.md#what-can-go-wrong).

Then:

1. Zero command. One person holds the robot's own remote. Read the reason on `/phoenix/bridge_state`.
2. Stop the policy node, and anything that publishes `/cmd_vel`.
3. **Support the robot first**, also if the bridge has gone silent by itself. Then stop the bridge with Ctrl-C, with `hold` twice. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying.
4. Start again as [before every start](#before-every-start-of-the-motor-bridge): deadman node, state bridge, motor bridge, **release and press**, policy node.

**Control may be lost at the start although nothing is wrong**, more likely on a loaded computer. The policy then does not drive, but that alone does not make a standing robot safe: before the first followed target
the bridge only holds the posture that it found, with at most 7.5 N m per joint, and that has never been tried on the robot. So the robot has to be supported at every start. Find out what loads the computer and start again. A
missing deadman node or `/lowstate` before the grant is not a loss: the bridge says what is missing and waits.

A restarted policy or deadman node needs a restarted bridge every time, however long the pause: the bridge recognises publishers by identity. A killed node also stays in the ROS
graph for up to about 20 s.

The real-robot side fails closed by default. `ros2_policy_node` and
`lowcmd_bridge_node` both treat a stale `/phoenix/estop` heartbeat as an
asserted estop, not as "OK to keep going." Every gate is a pure function in
`src/phoenix/sim2real/safety.py` and is unit-tested in `tests/test_safety.py`.

- **Startup: no inference, but not silence.** The policy node does not run the policy until it
  has received a fresh `/phoenix/estop` heartbeat with `data == False` and fresh
  `/imu/data` and `/joint_states`. **While it waits it sends the default pose on every tick,
  and a bridge that has control follows it at kp 25**, clipped to 0.175 rad from the
  measured posture. So the joints move towards the default pose before the policy runs.
- **Past the grace window**, an unmet precondition latches the abort with a
  specific reason (`estop_publisher_missing`, `estop_heartbeat_stale`,
  `external_estop`, `sensor_missing`, `sensor_stale`); the node sends no more
  targets, and the bridge gives up control.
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
