# Who commands the joints

How the motor bridge decides whether the policy may drive, and what the motors get when it may not.

> **The lowering after a loss of control is a proposal.** It is a new motion of the robot after a fault, tested in simulation only. **The owner of the robot decides on it before this
> code runs on the robot in any form**, with the list of [what can go wrong](#what-can-go-wrong-with-the-lowering). Nothing here replaces or changes the independent stop on the robot's own remote.

Software only so far: nothing here has run on the robot. Code: `src/phoenix/sim2real/authority.py`, `lowcmd_bridge_node.py`. Rules, expected results and later changes:
[protocol](evidence/2026-12-22_command_ownership/PROTOCOL.md).

## For the operator

**Nothing moves again without a new press.** One bridge process gives control once and takes it back once.

1. Robot supported or lying, no other controller active, one person on the robot's own remote.
2. Start the deadman node, the state bridge and the motor bridge. Watch `ros2 topic echo /phoenix/bridge_state`.
3. Let go of the deadman for at least half a second, then press and hold it: `granted: start the policy node, keep the deadman pressed`.
4. Start the policy node: `driving`.
5. To stop, let go. The robot stands for 1 s, sits down in 2 s and stays folded: `lost (folded): the deadman was released`.
6. For a new run: stop the policy node, restart the bridge (Ctrl-C ends it only when the robot is down; a second Ctrl-C ends it at once and **the
   robot falls if it stands**), then again from step 2.

What the state topic says otherwise:

| Text | What to do |
|---|---|
| `waiting: release the deadman ...` | A button that was held all along does not count. Let go, then press. |
| `waiting: joint targets arrived before the press ...` | A policy node is running already. Stop it, let go, press. |
| `lost (...): <reason>` | The reason, first of all. Then a new run. |
| `ANOTHER WRITER ON /lowcmd: stop it` | **Two controllers command the motors and this bridge cannot silence the other one.** Stop it, or stop the robot with its own remote. The bridge holds and sits down only when it is alone. |
| `lost (sending nothing): another writer ...` | This bridge came second and has withdrawn. If the other one was killed, it stays visible for up to 20 s: wait, then start again. |

A returning `/cmd_vel` is not covered: while the policy keeps the joints and the deadman is held, a dropout of `/cmd_vel` makes the robot stand (0.5 s
timeout), and new commands make it walk again without a press.

## What the robot does without a policy

The old hold, **which is what main does today**, sends the *measured* posture as target in every tick. The position error is then always near zero and so is the torque: it damps, it
does not carry. Every option, as far as the code, Unitree's public example, recordings and a simulation go:

| Sent | Known | Assumed | Needs the robot |
|---|---|---|---|
| Measured posture, every tick, kp 20 (old hold) | Simulated: the trunk sinks by 24 to 26 cm within a second, to the ground, at up to 0.8 m/s | the same on the robot | never recorded with a standing robot; not worth a test |
| Posture at the loss, fixed, kp 20 | **Recorded on the robot, 27 times:** stands for 1 s at 2.5 degrees of tilt at most, while the joints give way by up to 0.28 to 0.31 rad until they carry it. Simulated: 0.31 to 0.39 rad, 4 to 5 cm | | |
| **Last target, fixed, kp 20** (chosen for the first second) | Simulated: sinks by at most 2.7 cm. Before the loss the target was 0.15 to 0.31 rad ahead of the joints in the recordings: that lead carries the robot, and it stays | no jump, because the motors had this target already | first test standing |
| The same for longer | Simulated: 3 of 120 toppled within 5 s, after 2 s or more, all of them among the 40 that walked forward | | |
| **Ramp to the folded pose, kp 30** (chosen after that) | **Recorded on the robot, 31 times** with a similar ramp: every one ended folded, at most 6.2 degrees of tilt. Simulated: none of 120 toppled | our ramp does as well: 2 s, fixed course, no feedback | first test standing |
| Damping only, kp 0 kd 2 | Simulated: down within 0.5 to 0.9 s at up to 0.56 m/s | | not planned |
| **Nothing** | Robot **lying**, bridge killed: motors limp, joints moved 0.005 rad or less. Seen once, in October 2026; the note survives, the recording does not | limp when standing too. Simulated: the trunk hits the ground after 0.2 s at 1.2 to 1.6 m/s | how soon after the last command; what the firmware does if it comes back |
| Stiffness zero while standing | the same as nothing | | never sent |
| `Damp`, api 1001 | belongs to the sport service, drops the robot | | **never sent** |

Unitree's low-level example (`go2_stand_example.cpp`) sends `/lowcmd` every 2 ms and mentions no timeout and no owner of the topic. A LowCmd message names no
sender. We found no public statement about either.

The simulation (`scripts/sim_fault_response.py`, [results](evidence/2026-12-22_command_ownership/sim_responses.jsonl)) is MuJoCo with the October walking policy, 20 moments of
the gait for each of three commands. It agrees with the robot in the one thing that was recorded in both, how far the joints give way under kp 20. That is weak support
for the rest. [Recorded holds and sits](evidence/2026-12-22_command_ownership/recorded_holds.jsonl) come from `scripts/analyze_recorded_holds.py`; the raw logs are not public.

### Open question: the clip of 0.175 rad

The bridge clips every target to 0.175 rad around the measured posture, on main and here. At kp 25 that is 4.4 N m per joint. In the simulation the October walking policy **stands with the
trunk at 16 cm with this clip and at 32 cm without it**. The October runs on the robot used a bridge without the clip; just before 27 recorded holds the targets were 0.15 to 0.31 rad ahead
of the joints, so some of them would have been cut. So the bridge on main may not be able to carry a standing robot at all. That has been seen in the simulation only, and nothing was changed.

To measure in January, with the robot in the gantry and its feet on the ground, before any walk: one fixed standing target through this bridge at kp 25, with the clip, and with the rope
taken up by hand if the trunk sinks. Height of the trunk, |target - q| and torque per joint over 5 s. If the trunk stays within 2 cm of the height that the same target gives in the
simulation without the clip, the simulation is wrong and the clip can stay. If it sinks, the clip has to be decided anew before a policy may walk with this bridge.

## The choice, by situation (proposal)

| Situation | Response | Why |
|---|---|---|
| Button up, targets stop, deadman lost, freeze, second source of targets, `/lowstate` stale, Ctrl-C | last target for 1 s, ramp to the folded pose in 2 s, folded pose until the process ends | carries the robot, ends on the ground, both parts seen on the robot |
| Another writer on `/lowcmd` while this bridge drives | the last target stays, no ramp until the other one has been gone for 1 s | Simulated against a second controller that holds a stand: hold takes 10 N m at most, the ramp 40 N m (the motors allow 23.7 at hip and thigh, 45.4 at the calf). Going silent leaves the robot to a writer that may not send anything |
| Another writer, and this bridge is the newcomer: no targets followed yet, first frame less than 5 s ago | withdraw: nothing more is sent, the publisher goes away | the other one may be carrying the robot |
| Loss before any target was followed | the posture of the first frame, fixed, kp 20 | the bridge does not start a motion that nobody asked for |
| Tilt over 60 degrees after a loss | measured posture, kp 5 kd 1 | a robot on its side must not fold its legs against the ground |
| The bridge itself frozen or gone | **nothing can be sent** | the robot probably falls. Only its own remote is left |

### What can go wrong with the lowering

The ramp is a fixed course of 2 s at kp 30. **It feels nothing.** Up to 16 N m per joint in the simulation, against an obstacle up to the limit of the motors.

| Situation | What happens | What helps |
|---|---|---|
| **A person, a hand or an object under the trunk or between the legs** | The robot comes down on it with 15 kg and presses on. The knees close to 2.65 rad: **a pinch point** | Nobody reaches under a robot whose bridge runs. The bridge has no stop for this; the robot's own remote has |
| One leg off the ground, in mid-stride | Hold keeps the leg where it was. In the simulation no run of 120 with the ramp toppled, at up to 21.5 degrees of tilt; holding for longer did topple 3 of 120 | that is why the ramp comes after 1 s. Never tried on the robot |
| Pushed, on a slope, on a step, a foot caught | not simulated. The ramp may tip the robot over | flat floor, clear area |
| Tipped by more than 60 degrees | soft hold at kp 5, no folding | |
| Tipped by less, leaning on something | the ramp folds the legs all the same | not covered |
| On a stand or in the gantry | **the legs fold in the air**, 2 s after 1 s of standing still | keep hands off after a loss of control |
| Low battery | the ramp needs up to 16 N m in the simulation; whether a weak battery cuts out during it is not known | battery above 20 % at the start of every session |
| Motors hot after a long run | the folded pose is held at kp 20 without a limit in time. Lying, it needs little torque; not measured | stop the bridge when the robot is down |
| Bridge killed, frozen, or its computer without power | no lowering: the robot most likely falls | only the gantry |
| `/lowstate` gone | after 0.5 s the ramp runs without feedback, and a fall is not noticed | |

Alternatives, if the owner decides against it: hold only (the robot stands until somebody takes it; topples in 3 of 120 simulated runs, in mid-stride), or the old behaviour (it sinks to the ground
in about half a second). In the code the lowering is one method, `Response.command`.

More weak points of the choice:

- **An idle second writer keeps the robot standing on a fixed target**, for as long as it is visible. In mid-stride that can topple it (3 of 120 in the simulation).
- After a freeze the bridge clips the last target to 0.175 rad around the present posture, so that a robot that has collapsed is not kicked up.

## Why a press has to be read from the remote

"Stop" on `/phoenix/estop` is no proof of a release: a deadman node says it as well before it has heard the remote, and after a freeze. So the deadman nodes also
publish what they read, on `/phoenix/deadman_input`: 1 released, 2 held, 0 unknown, one message per new reading. The bridge wants three times 1, then 2, without a 0 in
between. A deadman node that was restarted under a held button, a dropout of the remote and a short glitch all fail that. What it cannot tell apart is a remote that
*sends* "no button" while it is out of range: see the checks below.

`scripts/estop_publisher.sh` has no button, so the bridge never lets the policy drive with it, in dry mode either.

## What it costs

**A stall of the computer ends a run.** Without any fault, in software on a desktop that was running other tests, a stack with the real nodes was left driving
([data](evidence/2026-12-22_command_ownership/cost.jsonl), `tests/ros/authority_runs.py healthy`):

| | Driving time, both middlewares | Runs ended | Reason |
|---|---|---|---|
| no extra load | 40 min | 2 | `/lowstate` counted as older than 0.2 s, after pauses of 0.14 to 0.16 s between two frames |
| stack pinned to two cores that it shared with four busy processes | 40 min | 2 | the same, 0.12 to 0.13 s |
| 20 % loss and 3 ms +- 3 ms delay on every packet | 40 min | 0 | |

So about once in 30 minutes on a desktop that is not real-time. The bridge counts ages from up to two ticks before a message, that is why a pause of 0.14 s can be enough. 6 of 16 attempts did
not get as far as driving, because the bridge started before the deadman node was up on the network or lost `/lowstate` in the first second; that costs a restart, not a fall.

On the robot's computer, in 27 recorded runs of the October bridge, 187.5 s with the policy in control, no input was older than 0.103 s and no joint target older than 0.049 s
([data](evidence/2026-12-22_command_ownership/recorded_gaps.json)). **That excludes only more than about one such stop per minute.** The rate on the robot has to be measured in January with the bridge in
dry mode, before anybody is tempted to work around it. The way out is then a computer that stalls less, not a longer limit.

**FastDDS over shared memory: a killed node stops the others for a third of a second.** After `kill -9` of any ROS node `publish()` in the bridge blocked for 0.33 to 0.35 s in 62 of 97 runs (policy node killed) and
for up to 0.35 s in 21 of 104 (deadman node killed), so the motors got nothing in that time. With CycloneDDS it never happened (0 of 208), nor with FastDDS over UDP only (0 of 8). **Use CycloneDDS on the robot**, as the scripts here do.

## What was tested

Expected results were fixed [before the runs](evidence/2026-12-22_command_ownership/PROTOCOL.md). Bridge in dry mode.

**Real processes**, each middleware in a network namespace of its own ([data](evidence/2026-12-22_command_ownership/races.jsonl)). No frame at kp 25 without a new press, and none after a loss, in 2068 valid runs:

| Scenario | CycloneDDS | FastDDS | Longest driving after the cause |
|---|---|---|---|
| two sources of targets appear together | 0 of 104 wrong | 0 of 102 | **2.5 s with FastDDS**, see below |
| policy node killed and replaced, same name | 0 of 104 | 0 of 97, output silent for 0.35 s in 62 | 0.33 s |
| deadman node killed and restarted, button held | 0 of 104 | 0 of 104, output silent in 21 | 0.38 s |
| two bridges start together | 0 of 104 | 0 of 104 | never both |
| a second bridge while the first one drives | 0 of 104 | 0 of 104 | the second never sent a frame |
| bridge killed and restarted, button held | 0 of 104 | 0 of 104 | |
| bridge frozen for 0.05 to 0.6 s around the press or the first target | 0 of 208 | 0 of 208 | |
| clock stepped by 30 s at the press | 0 of 104 | 0 of 102 | |
| clock stepped by 30 s at the release | 0 of 104 | 0 of 103 | 0.11 s |

100 runs without a violation exclude a rate above 3 %, 208 above 1.4 %, per scenario and middleware. That is all they exclude.

**A second source of targets can stay unseen.** The bridge notices it when the middleware shows it. The longest measured time from the existence of the second publisher to the end of control was **2.6 s, with FastDDS. That is the worst case
measured, not a bound.** Until then none of its targets had been followed; from the first one that was, it took 0.16 s at most.

After a step of the clock 30 s back, CycloneDDS did not show a newly started policy node to the bridge in 53 of 104 runs. The bridge then waits.

**Simulated ROS, random orders** ([data](evidence/2026-12-22_command_ownership/random_orders.jsonl), `tests/authority_world.py`): 20000 sequences of starts, kills, freezes, presses and dropouts, 9325 of them with the policy driving at some point.
One broke a limit: the radio went away and the deadman node was killed before it had noticed, and the bridge drove for 1.02 s instead of 1.0 s. For two faults at once the limits add up, [to 2.1 s](DEVELOPMENT.md#how-long-the-motors-can-follow-a-dead-source).
Zero violations would have excluded a rate above 0.015 % *of these sequences*; how often such an order happens in reality is unknown.

Every one of 12 deliberate errors in the code (a held button is enough, targets may stop, no check for a second writer, ...) makes at least one unit test fail.

## Checks on the robot in January, in order of risk

Each one needs the go-ahead of the owner on the day. A step that does not show the expected result ends the list. Robot's own remote in hand throughout.

| | Robot | Check | Expected |
|---|---|---|---|
| 1 | off or in sport mode, bridge dry | Remote: `/wirelesscontroller` while the button is held, released, and **the remote is switched off or carried out of range with the button held** | no message or a constant one. If it sends "no button" and then "held" again, a dropout looks like a release and a press: **stop, the rule has to change** |
| 2 | bridge dry | Steps 2 to 6 above, with the state topic; targets of `/lowcmd_dry` recorded | the texts above; 1 s, then 2 s of ramp |
| 3 | bridge dry | `ros2 topic info -v /lowcmd` with sport mode on and off | who else writes there; none in October with the motors off |
| 4 | lying folded, low-level mode, bridge live | Start, no press, 10 s. Then Ctrl-C | joints stay within 0.05 rad; process ends at once; motors limp without a jerk |
| 5 | lying folded | Press, no policy node, release | no motion |
| 6 | lying folded | Kill the bridge with -9 while it holds, `/lowstate` recorded | limp, and **how long after the last command**: the number that is missing above |
| 7 | hanging in the gantry, feet off the ground | Hold and ramp after a release while a constant target is sent | the ramp ends in the folded pose, no joint limit, no jump at the start |
| 8 | gantry, feet on the ground, standing | Release | stands 1 s, sits in 2 s, tilt below 6 degrees |
| 9 | the same | Kill the policy node; freeze it for 0.3 s; Ctrl-C on the bridge | as in 8 |
| 10 | the same, rope short | A second, idle publisher on `/lowcmd` | holds; sits down 1 s after the other one is gone. Watch for a drift of the posture |
| 11 | gantry, walking slowly, rope catches | Release, then kill the policy node, in several phases of the stride | stands or sits without going over. The riskiest part of the choice |
| 12 | standing, rope catches | Kill the bridge | falls into the rope. Only if 6 has shown nothing violent, and only if the number is needed |

Not on the list: two controllers that both send to `/lowcmd` on a standing robot. The simulation says 10 to 40 N m of alternating torque; that is a way to break a gearbox.
