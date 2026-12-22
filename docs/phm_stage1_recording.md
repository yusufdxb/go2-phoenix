# 60 s mixed-motion recordings for policy-health-monitor

**Hardware motion needs Yusuf's explicit authorization on the day.** Nothing here was run on the robot.
The tool records an authorization; it does not grant one.

Stage 1 of [policy-health-monitor](https://github.com/yusufdxb/policy-health-monitor) (PHM) needs the same 60 s of
standing, walking, turning and stopping, repeated, with the walking policy in control. This page covers the
sequence, how it stops, the floor, and the export.

## Status: what cannot run yet

The policy the recordings are for (`6d36796f...`, arm A of the
[2026-10-20 trial](evidence/2026-10-20_abc_hardware/README.md)) has 45 inputs. The policy node in this repository builds
48 and refuses to load it. The hardware runs used the development branch, whose free-floor permission allows this
policy a single 2 s walk. Before a recording, the modules below have to be carried into that harness and its own gates
extended and reviewed. The extended gates must keep the harness's own deadman, stop and sit paths.

## The sequence

[`configs/sequences/phm_stage1_v1.csv`](../configs/sequences/phm_stage1_v1.csv), sha256 `ea35ca73...`: keyframes with linear
interpolation. 5 s standing, then four times a walk (0.3, 0.2, 0.3, 0.2 m/s for 4 s) and a turn (0.5 rad/s for 3 s), each
followed by about 2.5 s standing, and 5.5 s standing at the end. 32 s of motion, 4.0 m and 344 deg commanded.

Every episode is one this policy has done on the floor, and the loader refuses anything else:

| Limit | Value | Evidence |
|---|---|---|
| forward | 0 to 0.3 m/s, 4 s plus ramp | [EVIDENCE.md](../EVIDENCE.md) 2026-10-07; arm A, n = 4 |
| turn | 0 to 0.5 rad/s, counter-clockwise, 3 s plus ramp | EVIDENCE.md 2026-10-07, n = 2 |
| lateral, backward, clockwise, walking while turning | none | never run with this policy |
| change of command | 0.5 m/s^2, 1.0 rad/s^2 | as in those runs |

0.2 m/s lies inside the range but was not run by itself. PHM's draft profile also has 0.5 m/s, which this policy has done
only in simulation, and an arc, for which there is no evidence here. Both are left out. PHM's own check accepts the sequence without them.

## Floor

PHM assumed 2.1 m x 0.4 m, which holds if the robot follows exactly. It does not: this policy covered 0.68 of the forward
command and 0.21 of the turn. Because it turns too little, the walks do not fold back on each other.

| Path of the body centre | Length x width |
|---|---|
| this sequence, exact tracking | 1.36 x 0.97 m |
| this sequence, measured tracking and drift | 2.20 x 1.20 m |
| planned range: forward 0.55 to 0.85, turn 0.10 to 1.05, drift up to 3 deg per walk | 3.55 x 2.17 m |
| **clear floor needed**: plus 0.38 m half body, 0.20 m for stepping while turning, 0.50 m clear | **5.71 x 4.33 m** |

From the start mark, facing ahead: 4.44 m ahead, 1.27 m behind, 3.15 m left, 1.18 m right. The last two margins are
judgement. At the measured tracking, PHM's draft profile covers 2.27 x 2.22 m, not 2.1 x 0.4 m. Numbers:
[`sequence.json`](evidence/2026-12-21_phm_stage1/sequence.json), [`checks.json`](evidence/2026-12-21_phm_stage1/checks.json).

## What is new compared with the 2 s walk

| Risk | Limited by the software | The operator |
|---|---|---|
| 60 s under policy control instead of about 10 s | stops if the policy goes silent; refuses to start unless the policy window outlasts the sequence by 5 s | holds the remote throughout, watches the robot and nothing else |
| drift towards obstacles | nothing: the robot does not know where it is | taped box; release when a foot reaches its edge; back to the mark for every run |
| motor heat over 20 runs | no start at 50 C, stop at 65 C. **These two values are judgement; confirm them** | feels for hot motors, pauses between runs |
| battery | no start and no run at or below 30 %, the floor of the 2026-10-20 trial | two trial recordings first, as PHM's runbook asks |
| eight starts and stops, each turn right after a walk | at least 2.4 s at zero between episodes | stops on any stumble |
| turning in place on a new floor | one direction, 0.5 rad/s | stops if the robot walks sideways |

## How it stops

`command_sequence_node` only publishes `/cmd_vel`. All existing stops stay: the deadman, the attitude, sensor and runtime aborts of
the policy node, and the bridge's clip and hold. New:

- The policy node drops a command older than 0.5 s and feeds zero. Before, it kept the last command for ever if the
  publisher died. It also clips commands to 0.5, 0.3, 0.8 and turns a non-finite one into zero. All teleoperation on this
  node now has to publish continuously.
- The sequence ends at a zero command, for good, on: deadman released or silent, robot state older than 0.2 s, policy
  silent, tilt over 25 deg, battery, motor heat, a second `/cmd_vel` publisher, a stall of its own over 0.1 s, SIGINT,
  SIGTERM or SIGHUP. Missing data counts as a fault. A stop drops the command to zero at once, not along the ramp.
- It refuses to start without `--live`, today's date, a named remote holder, the taped floor, a preflight of this
  boot under 30 minutes old, the registered sequence, and the right policy already running and logging.

If the sequence stops but the deadman is held, the policy keeps standing at zero. If the deadman is released, the bridge holds the joints
where they are with softer gains; the robot does not sit by itself with this repository's bridge.

`tests/test_command_sequence.py` plays the whole sequence through the shipped policy node and both bridges, with 12 faults
each at two random moments of motion, and every bad reading every 1.94 s. The robot in these tests is kinematic: they
test the stops, not balance.

## Recording and export

```bash
S=configs/sequences/phm_stage1_v1.csv
python3 -m phoenix.sim2real.command_sequence $S                      # describe, moves nothing
python3 -m phoenix.sim2real.command_sequence_node $S --config DEPLOY.yaml --policy-run RUN.run.json \
  --preflight preflight.json --record RUN.jsonl --authorized-by NAME --authorized-on YYYY-MM-DD \
  --remote-holder NAME --floor AHEAD BEHIND LEFT RIGHT               # checks only
#   --identity-out FILE   PHM's identity file for this power cycle; reads /lowstate, publishes nothing
#   --live                MOVES THE ROBOT
python3 -m phoenix.real_world.export_phm --log RUN.parquet --record RUN.jsonl --sequence $S --out p1A_c1_r01.npz
```

`--policy-run` and `RUN.parquet` come from the policy node's `--log-parquet`. The export writes PHM's
`phm-recording/1` and a `.json` with units, joint order, source hashes, missed ticks, gaps and repeated sensor samples.
It refuses a log that is truncated, reordered, from another boot, policy or sequence, from a modified checkout, or whose
logged commands are not the published ones. It fills nothing in.

The log gained four columns (tick time, receipt times of the two sensor samples, lost-command flag) and a `.run.json`. On a desktop this
adds 0 to 3 us and 16 bytes per tick; the robot computer was not measured. The existing write every 512 rows took up to 9.5 ms of the 20 ms tick on
a desktop, so expect missed ticks there; they are counted.

## Before the robot moves

1. Yusuf: authorize the day; confirm the 25 deg, 30 %, 50 C and 65 C limits; accept 0.3 m/s as the fastest walk.
2. Tape 5.71 x 4.33 m. If it does not fit, the sequence needs a new version, not a smaller number on the command line.
3. Carry the modules into the harness that ran in October, review its gates, and rehearse there without motors.
4. Without motion, check that `/lowstate` `tick` counts milliseconds and restarts with the robot, and that
   `bms_state.soc` and motor `temperature` read plausibly. PHM's power-cycle check and the limits above depend on it.
5. First motion: the known 2 s walk, then one sequence, then stop and look at the log before any series.
