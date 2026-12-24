# Who commands the joints

How the motor bridge decides whether the policy may drive, and what the motors get when it may not.

> **What the robot does after a loss of control is a proposal, and the owner of the robot decides on it before this code runs on the robot in any form.** The bridge does not start with
> `--live` until somebody chooses: `--after-loss hold` keeps the last target; `--after-loss lower` stands for a second and then goes down to the ground. **`lower` is experimental and for the gantry
> only.** Both are tested in simulation only, both [use wider limits than the policy gets](#limits-that-are-wider-than-while-driving), and [this can go wrong with them](#what-can-go-wrong). Nothing here
> replaces or changes the independent stop on the robot's own remote.

**What the tests showed, in short.** The policy never drove without a new release and press, and never after a loss (3407 races between real processes). **The bridge did not always keep sending:** in 166 of these runs it was silent for more
than 0.1 s, up to 0.4 s. 141 of those followed the kill of another node, 137 of them with FastDDS over shared memory; the others came while the desktop itself stalled. What the motors do in such a silence is unknown.

Software only so far: nothing here has run on the robot. Code: `src/phoenix/sim2real/authority.py`, `lowcmd_bridge_node.py`. Rules, expected results and later changes:
[protocol](evidence/2026-12-22_command_ownership/PROTOCOL.md).

## For the operator

**Nothing moves again without a new press.** One bridge process gives control once and takes it back once.

1. Robot supported or lying, no other controller active, one person on the robot's own remote.
2. Start the deadman node, the state bridge and the motor bridge. Watch `ros2 topic echo /phoenix/bridge_state`.
3. Let go of the deadman for at least half a second, then press and hold it: `granted: start the policy node, keep the deadman pressed`.
4. Start the policy node: `driving`.
5. To stop, let go. With `hold` the robot stays as it is, `lost (holding): ...`, and somebody has to take it. With `lower` it stands for 1 s, goes down in 2 s and stays folded: `lost (folded): ...`.
6. For a new run: **support the robot first**, stop the policy node, restart the bridge, then again from step 2.

**Ctrl-C, SIGTERM and a closed terminal** (SIGHUP) count as a loss of control:

- While the policy drives or after a loss, the robot does the same as above. With `lower` the process ends when the robot is down. With `hold` it goes on until a second Ctrl-C. A closed terminal never counts as the second one.
- **To end a bridge that still holds after its terminal has gone:** support the robot, then send SIGTERM twice, a second apart: `pkill -TERM -f lowcmd_bridge_node`. With `lower` once is enough when the robot is down.
- **A second Ctrl-C ends the bridge at once, and a standing robot most likely falls.**
- **Before any target of the policy was followed, the first Ctrl-C ends the bridge at once**, also if the robot stands on its hold.

What the state topic says otherwise:

| Text | What to do |
|---|---|
| `waiting: release the deadman ...` | A button that was held all along does not count. Let go, then press. |
| `waiting: joint targets arrived before the press ...` | A policy node is running already. Stop it, let go, press. |
| `waiting: no deadman publisher; ...`, `waiting: stale /lowstate; ...` | Something is not there yet. Nothing is lost: start it, then let go and press. After `granted` the same is final. |
| `lost (...): <reason>` | The reason, first of all. Then a new run. |
| `lost (NOT DOWN, something is in the way)` | The lowering is over and the joints are not where they should be. Look before you touch: the joints push with up to 7.5 N m. |
| `ANOTHER WRITER ON /lowcmd: stop it` | **Two controllers command the motors and this bridge cannot silence the other one.** Stop it, or stop the robot with its own remote. The bridge holds, and goes down only when it is alone. |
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
| **Last target, kp 20, at most 7.5 N m per joint** (`hold`, and the first second of `lower`) | Simulated: sinks by at most 3.4 cm in a second, none of 240 toppled within 5 s, tilt up to 19 degrees. Just before the recorded holds the target was 0.15 to 0.31 rad ahead of the joints: that lead carries the robot, and it stays | no jump, because the motors had this target already | first test standing |
| The same without the limit of 7.5 N m, kp 25 (what the motors would keep) | Simulated: 3 of 120 toppled in mid-stride, 20 N m | | |
| **Ramp to the folded pose, kp 30, at most 7.5 N m** (`lower` after the first second) | **Recorded on the robot, 31 times** with a similar ramp: every one ended folded, at most 6.2 degrees of tilt. Simulated: none of 240 toppled, at most 9.6 N m | our ramp does as well: 2 s, fixed course | first test in the gantry |
| Damping only, kp 0 kd 2 | Simulated: down within 0.5 to 0.9 s at up to 0.56 m/s | | not planned |
| **Nothing** | Robot **lying**, bridge killed: motors limp, joints moved 0.005 rad or less. Seen once, in October 2026; the note survives, the recording does not | **It is unknown what the motors do when commands stop while the robot stands.** They most likely go limp. Simulated then: the trunk hits the ground after 0.2 s at 1.2 to 1.6 m/s | how soon after the last command; what the firmware does if it comes back |
| Stiffness zero while standing | the same as nothing | | never sent |
| `Damp`, api 1001 | belongs to the sport service, drops the robot | | **never sent** |

Unitree's low-level example (`go2_stand_example.cpp`) sends `/lowcmd` every 2 ms and mentions no timeout and no owner of the topic. A LowCmd message names no
sender. We found no public statement about either.

The simulation (`scripts/sim_fault_response.py`, [results](evidence/2026-12-22_command_ownership/sim_responses.jsonl)) is MuJoCo with the October walking policy, 20 moments of
the gait for each of three commands, two joint frictions, and with and without the clip of 0.175 rad before the loss. `hold` and `lower` there are the shipped code. It agrees with the robot in the one thing that was recorded in both, how far the joints give way under kp 20. That is weak support
for the rest. [Recorded holds and sits](evidence/2026-12-22_command_ownership/recorded_holds.jsonl) come from `scripts/analyze_recorded_holds.py`; the raw logs are not public.

### Open question: the clip of 0.175 rad

While the policy drives, the bridge clips every target to 0.175 rad around the measured posture, on main and here. At kp 25 that is 4.4 N m per joint. In simulation the October walking policy **stands with the trunk at 16 cm
instead of 32 cm with this clip**, if the joints have little friction (0.3 N m). With more (0.8 N m) it is 27 to 30 cm. The October runs on the robot used a bridge without the clip; just before 27 recorded holds
the targets were 0.15 to 0.31 rad ahead of the joints, so some of them would have been cut. So the bridge on main may not be able to carry a standing robot at all. That has been seen in simulation only, and the clip was not changed.

To measure in January, with the robot in the gantry and its feet on the ground, before any walk: one fixed standing target through this bridge at kp 25, with the clip, and with the rope
taken up by hand if the trunk sinks. Height of the trunk, |target - q| and torque per joint over 5 s. If the trunk stays within 2 cm of the 32 cm, the clip can stay. If it sinks, the clip has to be decided anew before a policy may walk with this bridge.

### Limits that are wider than while driving

**For the decision of the owner: after a loss the bridge allows more than it allows the policy.**

| | While the policy drives | `hold` | `lower`, during the ramp |
|---|---|---|---|
| kp | 25 | 20 | **30** |
| target ahead of the measured joint, at most | 0.175 rad | **0.375 rad** | **0.25 rad** |
| that is, per joint | 4.4 N m | **7.5 N m** | **7.5 N m** |

The reason: 4.4 N m may not carry the robot (see above), and after a loss nothing else does. The recorded holds needed 6.2 N m at the worst joint, the recorded sits 6.5. The limit is for the push of the target; damping comes on top, 9.6 N m
in all in simulation. Right after a loss, and again after every gap, the target starts within 0.175 rad of the joint. **Alternative:** the same 4.4 N m as while driving. Then a robot that the clip cannot carry sinks slowly instead of standing.

## The choice, by situation (proposal)

| Situation | Response | Why |
|---|---|---|
| Button up, targets stop, deadman lost, freeze, second source of targets, Ctrl-C | `hold`: last target. `lower`: last target for 1 s, ramp to the folded pose in 2 s, folded pose until the process ends | carries the robot; a similar hold and a similar ramp were recorded on the robot |
| No output for more than 0.1 s, for whatever reason, after a loss or while the policy drives | nothing is sent until the present posture has been read. Another pause of more than 0.1 s during that wait starts it again. After a loss the course starts anew from there, and without a posture it goes on after five ticks | a robot that has collapsed in the meantime must not get the old target |
| `/lowstate` older than 0.2 s | the same command goes on; from 0.5 s on kp 5, kd 2, at most 5 N m per rad. **Not if the policy was driving: then the bridge crashes** ([SAFETY.md](SAFETY.md)) | nobody sees then what a joint pushes against. A standing robot sinks |
| Another writer on `/lowcmd` while this bridge drives | the last target stays, no ramp until the other one has been gone for 1 s | Simulated against a second controller that holds a stand at kp 60: 11 N m per joint at most with a policy that stood upright (no clip), 23 N m if the bridge lowered against it. **With the clip the robot crouches first, the other controller lifts it, and the calf reaches the 45.4 N m that the motor has**, whatever this bridge does; its own part is 7.5 N m at most. Going silent leaves the robot to a writer that may not send anything |
| Another writer, and this bridge is the newcomer: no targets followed yet, first frame less than 5 s ago | withdraw: nothing more is sent, the publisher goes away | the other one may be carrying the robot |
| Loss before any target was followed | the posture of the first frame, fixed, kp 20 | the bridge does not start a motion that nobody asked for |
| Tilt over 60 degrees after a loss | measured posture, kp 5 kd 2 | a robot on its side must not fold its legs against the ground |
| The bridge itself frozen or gone | **nothing can be sent** | the robot probably falls. Only its own remote is left |

### What can go wrong

The ramp is a fixed course of 2 s. It feels nothing but the difference to the measured joints, and pushes with up to 7.5 N m per joint, about 35 N at a foot.

| Situation | What happens | What helps |
|---|---|---|
| **A person, a hand or an object under the trunk or between the legs** (`lower`) | The robot comes down on it with its 15 kg and presses on. The knees close to 2.65 rad: **a pinch point** | Nobody reaches under a robot whose bridge runs. The bridge has no stop for this; the robot's own remote has |
| One leg off the ground, in mid-stride | The leg stays where it was. In simulation none of 240 runs toppled | Never tried on the robot |
| Nobody takes the robot (`hold`) | It stands on a fixed target and does not balance. In simulation it tilts by up to 19 degrees within 5 s; longer was not simulated | take the robot at once |
| Pushed, on a slope, on a step, a foot caught | not simulated. The ramp may tip the robot over | flat floor, clear area |
| Tipped by more than 60 degrees | soft joints, no folding | |
| Tipped by less, leaning on something | the ramp folds the legs all the same | not covered |
| On a stand or in the gantry (`lower`) | **the legs fold in the air**, after 1 s of standing still | keep hands off after a loss of control |
| Low battery | the ramp needs up to 9.6 N m in simulation; whether a weak battery cuts out during it is not known | battery above 20 % at the start of every session |
| Motors hot after a long run | the pose is held without a limit in time; not measured | stop the bridge when the robot is down |
| Bridge killed, frozen, or its computer without power | nothing is sent: the robot most likely falls | only the gantry |
| `/lowstate` gone | soft joints after 0.5 s, a standing robot sinks. While the policy drove: **the bridge crashes and sends nothing** ([SAFETY.md](SAFETY.md)) | only the gantry |

Other weak points:

- **An idle second writer keeps the robot standing on a fixed target**, for as long as it is visible, also with `lower`.
- The limits hold against the posture that the bridge has *read*. After a pause of more than 0.1 s while the policy drives, it now waits for a new one, which lengthens the silence by 40 to 60 ms. Before, one frame at kp 25 still
  went out around the old posture: 30 N m at the calf when the joints had collapsed meanwhile, 19.5 N m after about 0.15 s of free fall ([12 of 16 pauses](evidence/2026-12-22_command_ownership/pauses.jsonl) of 0.11 to 0.17 s; 0 of 16 now, at most 4.4 N m). **A pause of up to 0.1 s is not
  treated like this:** there the push can be larger than 4.4 N m by as much as the joints have moved, times kp 25.
- The one frame that is being sent when the process freezes still goes out when it wakes, also during the ramp. A frame that took longer than 0.05 s before that call is not sent.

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

So once in 30 minutes over all three, **once in 20 minutes without packet loss**, on a desktop that is not real-time. The bridge counts ages from up to two ticks before a message, that is why a pause of 0.14 s can be enough.
**This was measured before a pause of the policy node of about 0.11 s could end control** ([limits](DEVELOPMENT.md#safety-semantics-on-the-deploy-path)); until then about 0.15 s were needed. So it may happen more often now. January check 3 has to measure it on the robot's computer.

**Starts.** In that measurement 6 of 16 starts failed for good, because the bridge began before the deadman node was up or lost `/lowstate` in the first second. Both are now only refused until they are there. Measured again, with the bridge and
the deadman node started within 2 s of each other in any order, then a release and a press ([data](evidence/2026-12-22_command_ownership/starts.jsonl)):

| | CycloneDDS, driving | FastDDS, driving | The others |
|---|---|---|---|
| no extra load | 40 of 40 | 40 of 40 | |
| 20 % loss, 3 ms +- 3 ms delay | 36 of 40 | 37 of 40 | 6 had control but had not seen the policy node after 5 s; 1 had not counted the release |
| two cores shared with four busy processes | 40 of 40 | 39 of 40 | 1 lost control to a stall of 0.33 s |

On the robot's computer, in 27 recorded runs of the October bridge, 187.5 s with the policy in control, no input was older than 0.103 s and no joint target older than 0.049 s
([data](evidence/2026-12-22_command_ownership/recorded_gaps.json)). **That excludes only more than about one such stop per minute.** The rate on the robot has to be measured in January with the bridge in
dry mode, before anybody is tempted to work around it. The way out is then a computer that stalls less, not a longer limit.

**FastDDS over shared memory: a killed node stops the others for a third of a second.** After `kill -9` of a ROS node `publish()` in the bridge blocked for about 0.35 s: in 104 of 149 runs with the policy node killed and
in 33 of 155 with the deadman node killed, over both series. With CycloneDDS there was none in the first series (0 of 208) and 4 of 103 in the second, of 0.11 to 0.25 s, at a time when the desktop itself stalled in runs of
every kind. With FastDDS over UDP only there was none (0 of 8). **Use CycloneDDS on the robot**, as the scripts here do.

## What was tested

Expected results were fixed [before the runs](evidence/2026-12-22_command_ownership/PROTOCOL.md). Bridge in dry mode.

**Real processes**, each middleware in a network namespace of its own. Two series: [the first](evidence/2026-12-22_command_ownership/races.jsonl) with commit 870f26d, [the second](evidence/2026-12-22_command_ownership/races_2.jsonl) after the review. **No frame at kp 25 without a new press, and
none after a loss, in 2068 and 1339 valid runs.** Silent means no frame for more than 0.1 s while the bridge ran.

| Scenario | CycloneDDS, runs (silent) | FastDDS, runs (silent) | Longest driving after the cause |
|---|---|---|---|
| two sources of targets appear together | 104 + 51 (2) | 102 + 51 (2) | **2.5 s with FastDDS**, see below |
| policy node killed and replaced, same name | 104 + 52 (2) | 97 + 52 (**104**) | 0.33 s |
| deadman node killed and restarted, button held | 104 + 51 (2) | 104 + 51 (**33**) | 0.38 s |
| two bridges start together | 104 + 52 | 104 + 52 | never both |
| a second bridge while the first one drives | 104 + 52 | 104 + 52 | the second never sent a frame |
| bridge killed and restarted, button held | 104 + 51 | 104 + 50 | |
| bridge frozen for 0.05 to 0.6 s around the press or the first target | 208 + 102 (6) | 208 + 104 (7) | |
| clock stepped by 30 s at the press | 104 + 51 | 102 + 51 (3) | |
| clock stepped by 30 s at the release | 104 + 50 (2) | 103 + 52 (3) | 0.15 s |
| **bridge frozen after a loss, robot collapsed meanwhile** | 104 | 104 | push at most 5.3 N m; before the review 28 N m |
| terminal closed while driving (SIGHUP) | 52 | 52 | 0.004 s, and the bridge went on sending |

100 runs without a violation exclude a rate above 3 %, 50 above 6 %, per scenario and middleware. That is all they exclude. Silence was not judged where two bridges send, nor in the first 0.15 s after a freeze.

**A second source of targets can stay unseen.** The bridge notices it when the middleware shows it. The longest measured time from the existence of the second publisher to the end of control was **2.6 s, with FastDDS. That is the worst case
measured, not a bound.** Until then none of its targets had been followed; from the first one that was, it took 0.16 s at most.

After a step of the clock 30 s back, CycloneDDS did not show a newly started policy node to the bridge in 53 of 104 runs. The bridge then waits.

**Simulated ROS, random orders** ([data](evidence/2026-12-22_command_ownership/random_orders.jsonl), `tests/authority_world.py`): 20000 sequences of starts, kills, freezes, presses, dropouts and robots that collapse at any moment, 9792 of them with the
policy driving at some point. None broke a limit, the limit of the push included; that excludes a rate above 0.015 % *of these sequences*. With 870f26d one of 20000 had driven for 1.02 s instead of
1.0 s after two faults at once; for two faults the limits add up, [to 2.1 s](DEVELOPMENT.md#how-long-the-motors-can-follow-a-dead-source).
How often such orders happen in reality is unknown.

Every one of 23 deliberate errors in the code (a held button is enough, ramp at kp 60, wrong tilt axis, no new posture after a gap, ...) makes at least one unit test fail.

## Checks on the robot in January, in order of risk

Each one needs the go-ahead of the owner on the day. A step that does not show the expected result ends the list. Robot's own remote in hand throughout.

Order by risk; the first five need no standing robot.

| | Robot | Check | Expected |
|---|---|---|---|
| 1 | off or in sport mode, bridge dry | **Remote out of range:** `/wirelesscontroller` while the button is held, released, and while the remote is switched off or carried away with the button held | no message, or a constant one. If it sends "no button" and then "held" again, a dropout looks like a release and a press: **stop, the rule has to change** |
| 2 | bridge dry | **Who else writes `/lowcmd`:** `ros2 topic info -v /lowcmd` with sport mode on and off | none in October with the motors off |
| 3 | bridge dry, whole stack, at least 60 min in all | **How often control drops** on the robot's computer without a fault, with the reasons from the state topic, and how many starts fail. The rate from the desktop is older than the present limits | below once per 60 min. More often: find the stall before anything else |
| 4 | lying folded, low-level mode, `--live --after-loss hold` | Start, no press, 10 s; press, no policy node, release; Ctrl-C | joints stay within 0.05 rad; the process ends |
| 5 | lying folded | **When the motors go limp:** kill the bridge with -9 while it holds, `/lowstate` recorded at its full rate; the same with SIGSTOP for 0.1, 0.35 and 1 s | limp, and **how long after the last command**. If it is shorter than 0.35 s, a silence as with FastDDS drops the robot |
| 6 | gantry, feet on the ground, rope takes over | **Does the clipped target carry the robot:** one fixed standing target at kp 25 with the clip of 0.175 rad | see [the open question](#open-question-the-clip-of-0175-rad). If not, no walking |
| 7 | the same, `hold` | Release; kill the policy node; freeze it for 0.3 s | stands, sinks by less than 4 cm |
| | | **From here on only if the owner has decided for the lowering** | |
| 8 | hanging in the gantry, feet off the ground, `lower` | Release while a constant target is sent | folded pose after 3 s, no joint limit, no jump at the start |
| 9 | gantry, feet on the ground, standing | Release; kill the policy node; Ctrl-C on the bridge; close its terminal | stands 1 s, goes down in 2 s, tilt below 6 degrees |
| 10 | the same, rope short | A second, idle publisher on `/lowcmd` | holds; goes down 1 s after the other one is gone |
| 11 | gantry, walking slowly, rope catches | Release, then kill the policy node, in several phases of the stride | stands or goes down without tipping over. The riskiest part |

Not on the list: two controllers that both send to `/lowcmd` on a standing robot. In simulation the torque reaches 45.4 N m at the calf, all that the motor has; that is a way to break a gearbox.
