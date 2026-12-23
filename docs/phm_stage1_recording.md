# 60 s mixed-motion recordings for policy-health-monitor

**Hardware motion needs Yusuf's explicit authorization on the day.** Nothing here was run on the robot, and none of it
shows that the robot is ready. The tool records an authorization; it does not grant one.

Stage 1 of [policy-health-monitor](https://github.com/yusufdxb/policy-health-monitor) (PHM) needs the same 60 s of
standing, walking, turning and stopping, repeated, with the walking policy in control. This page covers the
sequence, how it stops, the floor, and the export.

## Status: what cannot run yet

The policy the recordings are for (`6d36796f...`, arm A of the
[2026-10-20 trial](evidence/2026-10-20_abc_hardware/README.md)) has 45 inputs. The policy node in this repository builds
48 and refuses to load it. The October runs used the development branch, whose free-floor permission allows this
policy a single 2 s walk. Using these modules there is a separate, reviewed step.

The player does not depend on this repository's policy node. It needs a controller that writes a `.run.json`, listens to
`/cmd_vel`, and publishes `[run id, step]` on `/phoenix/policy_state` whenever its policy ran on fresh sensors.

## The sequence

[`configs/sequences/phm_stage1_v1.csv`](../configs/sequences/phm_stage1_v1.csv), sha256 `ea35ca73...`: keyframes with linear
interpolation. 5 s standing, then four times a walk (0.3, 0.2, 0.3, 0.2 m/s for 4 s) and a turn (0.5 rad/s for 3 s), each
followed by about 2.5 s standing, and 5.5 s standing at the end. 32 s of motion, 4.0 m and 344 deg commanded.

The loader refuses anything longer or faster than this policy has done on the floor:

| Limit | Value | Evidence |
|---|---|---|
| forward | 0 to 0.3 m/s, 4 s plus ramp | [EVIDENCE.md](../EVIDENCE.md) 2026-10-07, n = 1; arm A, n = 4 |
| turn | 0 to 0.5 rad/s, counter-clockwise, 3 s plus ramp | EVIDENCE.md 2026-10-07, **n = 2** |
| lateral, backward, clockwise, walking while turning | none | never run with this policy |
| change of command | 0.5 m/s^2, 1.0 rad/s^2 | as in those runs |

The policy has not done all of it: **0.2 m/s was never run**, it only lies inside the range, and no two episodes were ever run in
one go. PHM's draft profile also has 0.5 m/s, which this policy has done only in simulation, and an arc, for which there is
no evidence here. Both are left out. PHM's own check accepts the sequence without them.

## Floor

**The lab floor is not confirmed for this or any other size.** PHM assumed 2.1 m x 0.4 m, which holds if the robot follows
exactly. It does not: this policy covered 0.68 of the forward command (n = 4) and 0.21 of the turn (n = 2). Because it turns
too little, the walks do not fold back on each other.

| Path of the body centre | Length x width |
|---|---|
| exact tracking | 1.36 x 0.97 m |
| measured tracking and drift | 2.20 x 1.20 m |
| planned range: forward 0.55 to 0.85, turn 0.10 to 1.05, drift up to 3 deg per walk | 3.55 x 2.17 m |
| **clear floor needed** | **6.91 x 5.53 m** |

The last row adds 0.38 m for half the body, 0.20 m for each of the four turns, because the robot may step sideways while it
turns, and 0.50 m clear. From the start mark, facing ahead: 5.04 m ahead, 1.87 m behind, 3.75 m left, 1.78 m right. The 0.20 m
and 0.50 m are judgement. The sideways step was never measured and accounts for 1.6 m of the length and of the width; measuring it on the first
single turn is the cheapest way to a smaller floor.

### Smaller sequences

Calculated by `scripts/compare_stage1_sequences.py` with the same margins, all valid under the limits above:

| Candidate | Floor | If turns do not shift | Walking per recording | Starts and stops | False alarms per day, relative |
|---|---|---|---|---|---|
| `phm_stage1_v1` | 6.91 x 5.53 m | 5.31 x 3.93 m | 18.0 s | 16 | 1.00 |
| all walks at 0.2 m/s | 6.27 x 5.15 m | 4.67 x 3.55 m | 17.6 s | 16 | 0.97 |
| 2 s walks, five of each | 6.52 x 5.53 m | 4.52 x 3.53 m | 13.0 s | 20 | 1.26 |
| two walks, six turns in place | 5.81 x 5.57 m | 3.41 x 3.17 m | 9.0 s | 16 | 1.00 |
| **three walks, two turns** (draft) | **4.93 x 3.82 m** | 4.13 x 3.02 m | 13.4 s | 10 | 0.65 |
| 40 s, two walks, two turns, 30 a day | 4.26 x 3.29 m | 3.46 x 2.49 m | 9.0 s | 8 | 0.77 |

- **Out and back does not work.** Backward walking was never run, and a half turn at the measured fraction takes 10 turns, 59 s.
- **Shorter legs save little floor** and add transitions, which is where PHM's alarms were.
- The last column uses PHM's recorded October data (its `recorded_swapped` split): 4 alarms in 12.9 s within 1 s of a command change
  and 1 in 77.7 s elsewhere. That is 24 times the rate, with a 95 % interval from 2.4 to over 1000, from five
  alarms in a split used for development. The other split had none. It ranks the candidates; it predicts nothing.
- Fewer transitions make the false-alarm test easier, so a change of sequence changes what stage 1 asks. It has to be decided
  before the first recording.

The draft is [`phm_stage1_small_draft.csv`](../configs/sequences/phm_stage1_small_draft.csv). It is not registered, so the
player refuses it. [The amendment it would need](phm_stage1_small_amendment_draft.md) is a draft too. **Neither is adopted.**

## Limits and where they come from

No manufacturer limit is known here for any of these. None was raised above what the October trial used.

| Limit | Value | Source |
|---|---|---|
| motor stop | 60 C | [October preregistration](evidence/2026-10-20_abc_hardware/PREREGISTRATION.md), Amendment 1: "an operational limit chosen for this campaign, not a Unitree rating". That session peaked at 32 C |
| motor, no start | 50 C | none; a choice that can only refuse |
| battery, no start and stop | 30 % | the same amendment, raised from 20 % for that trial. No other source |
| tilt | 22.9 deg | 0.40 rad, the October policy abort, there per axis, here for the whole tilt. The trial reached at most 5 deg |
| readings | motors 5 to 120 C, battery above 0 % | none; outside this the value is missing, not real |

An earlier version of this page had 65 C and 25 deg. 65 C had no source and was looser than October. 25 deg came from PHM's protocol,
which gives no source, and was also looser. Both are withdrawn.

**A hot stop does not cool the motors.** It sets the command to zero; the policy keeps standing under load until the operator
releases the deadman, and then the bridge still holds the joints. In October the motor latch held and then sat the robot. October
also had a collapse latch (stance under 0.20 m for 0.25 s). This repository has neither, so the operator has to sit the
robot. The policy node here also tolerates more tilt (0.8 rad pitch, 0.6 rad roll) than October's.

## What is new compared with the 2 s walk

| Risk | Limited by the software | The operator |
|---|---|---|
| 60 s under policy control instead of about 10 s | stops if the policy is not in control; no start unless the policy window outlasts the sequence by 5 s | holds the remote throughout, watches the robot and nothing else |
| drift towards obstacles | nothing: the robot does not know where it is | taped box; release when a foot reaches its edge; back to the mark for every run |
| motor heat over 20 runs | stops at 60 C, see above | sits the robot between runs |
| battery | 30 % | two trial recordings first, as PHM's runbook asks |
| eight starts and stops, each turn right after a walk | at least 2.4 s at zero between episodes | stops on any stumble |
| turning in place, known from two runs | one direction, 0.5 rad/s | stops if the robot walks sideways |

## How it stops

`command_sequence_node` only publishes `/cmd_vel`. All existing stops stay: the deadman, the attitude, sensor and runtime aborts of
the policy node, and the bridge's clip and hold. New:

- The policy node drops a command older than 0.5 s and feeds zero. Before, it kept the last command for ever if the
  publisher died. It also clips commands to 0.5, 0.3, 0.8 and turns a non-finite one into zero. Anything that publishes slower than
  2 Hz now alternates between walking and standing, including `ros2 topic pub` at its default 1 Hz: use `-r 10` or more.
- The motion ends for good on: deadman released or silent, robot state older than 0.2 s, policy not in control, tilt, battery, motor
  heat, an unreadable reading, a second `/cmd_vel` publisher, a stall of its own over 0.1 s, a signal, or the death of the process
  that started it. A stop drops the command to zero at once, not along the ramp.
- After the end it keeps publishing zero until the deadman is released, so nothing else can take over a robot that still stands under
  policy control. After a signal it leaves after 1 s.
- **It cannot overrule another publisher.** If teleoperation joins in, both streams would reach the policy. The policy node
  therefore latches `cmd_vel_contention` and stops; then nobody is in control and the bridge holds the joints. With a controller
  that lacks this latch, teleoperation would keep driving.
- It starts only after 1.5 s in which nobody else published `/cmd_vel`, and 1 s in which the deadman was held and every check was good. The
  policy must have reported steps of the expected run all that time and through the 5 s stand; joint targets alone do not count, because
  the policy node also sends its default pose while it waits for sensors.
- One policy run plays one sequence. Releasing the deadman ends the policy run and the control of the bridge. What the robot does then depends on `--after-loss`: with `hold` somebody has to take it. The next recording needs both
  started again, with a new press, in the order of [After a loss of control](DEVELOPMENT.md#after-a-loss-of-control).
- It refuses to start without `--live`, today's date, a named remote holder, the taped floor, a preflight of this boot under
  30 minutes old and of the same deploy config, and the registered sequence.

**A stop is not instant.** Losing the remote takes up to about 0.7 s to reach the motors (0.66 s until the deadman node says stop), and 2.1 s in the calculated worst case:
[table](DEVELOPMENT.md#how-long-the-motors-can-follow-a-dead-source).

**Every start of the bridge takes the motors.** No other controller may be active and the robot must be supported, at every recording:
[before every start](DEVELOPMENT.md#before-every-start-of-the-motor-bridge).

**Nothing here catches a frozen bridge.** It then sends nothing, whatever the player, the policy node and the deadman do. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying. Only the robot's own remote is left, which is one more reason to hold it
throughout. If the bridge runs again after more than 0.2 s, it has [lost control](DEVELOPMENT.md#after-a-loss-of-control); a pause of about 0.15 s can be enough, and about 0.11 s of the policy node. One command from before the freeze can still get out first
([details](DEVELOPMENT.md#safety-semantics-on-the-deploy-path)).

If the player is killed with SIGKILL, the policy is fed zero after 0.5 s; a new policy run would then not require a release first.

`tests/test_command_sequence.py` plays the whole sequence through the shipped policy node and both bridges, with 13 faults
each at two random moments of motion, and every bad reading every 1.94 s. The robot in these tests is kinematic: they
test the stops, not balance. `tests/ros/test_player.py` runs the player and
the stack as real processes under FastDDS and CycloneDDS, through the first walk: a clock step, teleoperation joining in, SIGTERM and
SIGKILL.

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
It fills nothing in, and refuses a log that

- is truncated, reordered, or from another boot, policy, sequence or a modified checkout, or lacks any identity entry;
- has a gap of more than 0.2 s, repeats all joint positions, all joint speeds, the gyro, the orientation or the action for longer than that, or
  one joint position for more than 0.5 s while moving; has a sensor sample older than 0.2 s, an all-zero action, or a lost command stream;
- has ticks at another rate than it states;
- has two hips swapped. Each hip has to follow its own action, which told the hips apart in all 8 recorded October walks. **Swapped thighs or
  calves are not reliably seen here**; PHM's replay of the policy is the check for those;
- has a wrong sign, unit or axis: joint speed must be the derivative of joint position, gravity must turn with the gyro, a commanded turn
  must show in the gyro, and the robot must stand near its default pose.

The log gained four columns (tick time, receipt times of the two sensor samples, lost-command flag) and a `.run.json`. On a desktop this
adds 0 to 3 us and 16 bytes per tick; the robot computer was not measured. The existing write every 512 rows took up to 9.5 ms of the 20 ms
tick on a desktop, so expect missed ticks there; they are counted.

Numbers: [`sequence.json`](evidence/2026-12-21_phm_stage1/sequence.json) and
[`footprints.json`](evidence/2026-12-21_phm_stage1/footprints.json) are generated;
[`checks.json`](evidence/2026-12-21_phm_stage1/checks.json) was entered by hand from runs that need private data.

## Before the robot moves

1. Yusuf: authorize the day, confirm the limits above, and accept 0.3 m/s as the fastest walk.
2. Measure the floor. Then fix the sequence, before the first recording: a smaller floor needs another registered sequence, not a smaller
   number on the command line.
3. Use a controller that can run this policy, with its own gates reviewed, and rehearse there without motors.

Then one step at a time, on that controller, and **look at the log after each step before the next one**:

| Step | What | Look at |
|---|---|---|
| 1 | no motion: read `/lowstate` | `tick` counts milliseconds and restarts with the robot; battery and all twelve motor temperatures are plausible |
| 2 | the known 2 s walk | tracking and tilt as in October, and that the export accepts the log's format |
| 3 | a 4 s walk | distance by tape, temperature before and after |
| 4 | one turn | heading, and **the sideways shift by tape** |
| 5 | walk, stand, turn | the first two episodes in one go; starts and stops |
| 6 | 60 s, once | everything above, battery used, missed ticks, export and PHM's `check` |

Steps 3 to 5 need sequence files of their own. None is registered yet.
