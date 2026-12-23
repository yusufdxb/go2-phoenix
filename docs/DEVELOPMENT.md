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

531 unit tests pass torch-free and ROS-free by construction (5 more exercise
the torch path when torch is installed; 184 are marked `sim`/`ros` and deselected
here; re-measured 2026-12-22 with the CI command in a clean Python 3.10 venv:
531 passed, 6 skipped, 184 deselected; the sixth skip needs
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
  freeze, not of the present one. Then hold at kp 20, once the bridge has read the present posture. It waits for that for five ticks. **During the wait it sends nothing, also if a stop
  arrives.** It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying. If `/lowstate` is gone, hold comes with the sixth tick and targets the posture from before the freeze, unclipped. In the review that was after
  about 94 ms, 111 ms at most.
- **From the policy node:** one target, which the bridge does not follow. After a gap it follows from the second target on; before
  that, one old target drove the motors for 0.16 to 0.18 s. **An abort sends no target either**: a node that stalled for 0.17 to 0.215 s in the middle
  of sending sent the old target and then the default pose, two in a row, and the bridge drove for 0.16 to 0.18 s.
- **From a deadman node:** one old "held", then "stop". It can only matter if the bridge has not latched yet, after a freeze of 0.5 to 0.8 s.
- **From the state bridge:** one old message on each of its two topics, `/imu/data` and `/joint_states`.
- **From the player:** one old velocity command followed by zero.

The effective limits are tighter, because a message counts from up to two ticks before it arrived. A pause of the bridge of 0.165 s can already latch it
with every source alive, on the age of `/lowstate`, and from 0.18 s it always does (simulated, over the phases of the timers). In the review a
0.19 s freeze did.

**Open: after a shorter stall control returns to the policy by itself.** Hold for old targets is not latched: if the policy node or the bridge pauses for
less than its limit, the bridge follows the targets again at kp 25, from the second one on, and nobody has to agree. The worst case seen in the
review: no new command reaches the motors for 0.15 to 0.17 s, then 20 to 60 ms of hold at kp 20, then kp 25 without a ramp, with only the clip of
0.175 rad per command around the measured posture. **During a walk the robot could stumble or fall. This has not been tested, not even in a physics
simulation.** In the simulated ROS a 0.16 s pause of either node in all 10 timer phases led to hold and back
(`test_control_returns_by_itself_after_a_stall_below_the_limit`). It has been decided that control must not return without a new press of the deadman;
until that change is merged, main behaves as described here.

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

The bridge latches for good on a stop, a lost deadman, a second or replaced publisher, or after it was frozen itself (one old command may precede the hold). **The latch does not stop the policy,
and a restarted bridge follows a running policy at once, from whatever posture the robot is in.** So:

1. Zero command. Robot supported or lying. One person holds the robot's own remote.
2. Stop the policy node first, and anything that publishes `/cmd_vel`.
3. Stop the bridge. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying.
4. Check again what applies [before every start](#before-every-start-of-the-motor-bridge), then start in this order: deadman node, button
   held; state bridge; motor bridge; policy node.

**The bridge may latch at the start although nothing is wrong**, more likely on a loaded computer: in the review it did so in 1 of 19 starts. The
bridge then holds and does not follow the policy. **Hold does not carry a standing robot:** in simulation it sinks by about 24 cm within a second. Read the reason in the bridge's output, find out what loads the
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
  `external_estop`, `sensor_missing`, `sensor_stale`); the node sends no more
  targets, and the bridge holds.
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
