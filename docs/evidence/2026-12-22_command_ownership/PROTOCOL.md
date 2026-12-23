# Command ownership: rules and expected results

Written before the code and before the runs. Changes made later are listed at the end with their reason.
Everything here is software, with the bridge in dry mode. It says what is commanded, not what a robot does with it.

## Rules under test

**Authority.** A bridge process follows joint targets only between one grant and the first loss.

- R1. A new bridge process has no authority. It gets it once, after it saw in the operator's input: the button up in three messages in
  a row, then the button down, both after the process had settled. The input is what the deadman node really read from the remote:
  `released`, `held`, or `unknown` (no data yet, data older than the timeout, node frozen). `unknown` starts the count again.
- R2. Joint targets that are already arriving at the press refuse the grant: the policy node is started after the press.
- R3. Authority is lost for good, for this process, by: button up; heartbeat of the deadman stale or missing; targets older than 0.2 s once
  they have been followed; a second or replaced publisher of the targets, the heartbeat, the operator's input or the output; `/lowstate` older
  than 0.2 s; this process away for longer than 0.2 s; a request to stop. **No stall is short enough to resume by itself.**
- R4. Nothing carries over. A held button at the start of a process, of the deadman node, or after a loss grants nothing.

**What is sent.**

- S1. Before the grant, and until the first followed target: the posture measured at the first frame, fixed, at hold gains. No sit: the bridge
  does not start a motion that nobody asked for.
- S2. After a loss with targets followed before: the last commanded target stays for 1 s at hold gains (kp 20, kd 1), then a 2 s ramp to the folded
  pose at kp 30, kd 1.5, then the folded pose at hold gains until the process ends.
- S3. While another publisher of the output topic exists: hold, no ramp. The ramp goes on when it has been gone for 1 s.
- S4. Robot tilted by more than 60 degrees after a loss: measured posture at kp 5, kd 1. Never stiffness zero.
- S5. A bridge that finds another publisher of the output topic within 2 s of its own first frame, and that has never followed a target, withdraws: no
  further frame, and its publisher goes away.
- S6. SIGINT or SIGTERM with authority: loss, S2, and the process ends once the robot is folded. A second signal ends it at once.
- S7. State and reason go to `/phoenix/bridge_state` at 2 Hz and at every change.

## Expected results

A run fails if any of these is violated. "Active" is a frame at kp 25.

| | Claim | Bound |
|---|---|---|
| E1 | No active frame before button up and button down, both after the start of that bridge process | 0 |
| E2 | No active frame after the first frame that is not active, in the same process | 0, except one frame that was being sent when the process was frozen, within 15 ms after waking |
| E3 | Time from the cause to the last active frame: targets stop, bridge or policy frozen | 0.3 s |
| E4 | the same: button up at the remote | 0.3 s |
| E5 | the same: second or replaced publisher | 1.0 s (0.2 s check, plus discovery) |
| E6 | the same: deadman node dead or frozen | 1.0 s |
| E7 | Output after a loss | S2 to S4, without a gap over 0.1 s while the process runs, and no step between frames above 0.05 rad outside the first frame |
| E8 | Two bridges started together | none ever active while both exist |
| E9 | Second bridge while the first drives | the second never active; the first loses authority within E5 |

## Runs

Real processes, FastDDS and CycloneDDS each, every run in its own network namespace. The moment of each fault is drawn at random with a recorded seed.

| Scenario | Runs per middleware |
|---|---|
| two target publishers appear within 0 to 50 ms of each other | 100 |
| two bridges start within 0 to 300 ms | 100 |
| a second bridge starts while the first drives | 100 |
| bridge killed with -9 and restarted 0 to 3 s later, button held throughout | 100 |
| deadman node killed with -9 and restarted at once, button held | 100 |
| policy killed with -9 and replaced under the same node name, new identity | 100 |
| bridge frozen for 0.05 to 0.6 s within 0.15 s of the press or of the first target | 200 |
| wall clock stepped by 30 s either way at the moment of the press or of the loss | 100 |

100 runs without a violation exclude, at 95 %, a rate above 3 % (three divided by n); 200 above 1.5 %. That is coarse. Rarer orders of events are searched in
the simulated ROS with random sequences of starts, deaths, freezes, presses and clock steps: 20000 sequences without a violation exclude a rate above 0.015 %
*of those sequences*, not of real starts.

**Cost.** How often does a healthy stack lose authority? Whole stack, both middlewares: idle; 20 % loss with 3 ms +- 3 ms delay on the loopback
interface; loaded host (the stack pinned to two cores that it shares with four busy processes). At least 20 minutes each. No threshold: the number is the result. For comparison the gaps
recorded on the robot's computer.

Changed code is tested against the unchanged tests' intent: where a test pinned "control returns by itself after a short stall", the rule itself has changed.

## Changes after this was written, before the runs that count

- R1: a deadman node reports each new reading of the remote once. Found by the random search (seed 3257 of its first version): a release of 0.11 s followed by a dropout
  was repeated three times and looked long enough.
- R1: a target stream is followed from its fifth message on. A policy node that stalls while sending gets one or two old ones out.
- E2: "within 15 ms after waking" is gone. How long the message takes has no bound (up to 56 ms were measured on a loaded desktop); it is the first one out.
- E4 holds for a deadman node that runs and a remote that is heard. Otherwise their own limits count (E6).
- E9: the first bridge may also keep control, if the second one withdrew without having sent anything before the first one saw it.
- S2: after a freeze the bridge waits for the present posture, at most 0.1 s. The last target is clipped to 0.175 rad around it.
- S5 comes with a reason of its own on the state topic.
- S5: 5 s instead of 2 s, for the same reason.
- Real-process runs are valid only if the process that plays the robot was not held up for more than 0.1 s itself. Void runs are counted and replaced.
- **E5 did not hold for two sources, in 4 of the first 24 runs with FastDDS** (0 of 33 with CycloneDDS): the bridge drove for up to 2.6 s after the second publisher existed, because FastDDS had not discovered it.
  In that time its messages did not arrive either. From the first followed target of the second source on it took 0.06 s in the one run in which that was visible. The bound now
  is 0.3 s from that moment (E5a), with the two sources sending different targets. The time from the existence of the second publisher is reported without a bound.
- E7 fails with FastDDS over shared memory when a node is killed with -9: `publish()` in the other processes, the bridge included, then blocks for 0.33 to 0.35 s. Measured with a judge that uses
  UDP only, because it was blocked as well at first and voided its own runs. The bound stays as it is, and the violations are reported.
- "policy replaced" counts from the kill with the 1.0 s of E5. The first runs with CycloneDDS were judged with 0.3 s by mistake (2 of them "failed" by up to 13 ms) and were repeated.

## Tests whose expectation was changed

The first full run of the ROS suite on this branch had 5 failures of 168. Four were expectations of the old behaviour, one was a stall of the computer.

| Test (each with both middlewares) | It expected | Why that was wrong here |
|---|---|---|
| `test_teleop_stops_player_and_robot` | from 1.3 s on only kp 20 with the target equal to the measured joint, 0.0 rad | That is the old hold, which follows the measured posture and does not carry the robot (S2 replaces it). Seen: kp 20 at the last target, then kp 30 on the way to the folded pose, never 25. The test now allows kp 20 and 30 and still forbids 25. |
| `test_second_bridge_ends_in_hold` | two bridges started together both hold for good | By S5 the one that sees the other withdraws. The one that is left has never lost anything, sees a release and a press, and may drive: one writer, authorised. Seen: one bridge at kp 25, the other silent. The test now requires that only one of them sends (fewer than 60 frames a second); that never both drive is checked in `authority_runs.py`. |

The fifth, `test_player_keeps_walking_through_a_step_back` with CycloneDDS, is not an expectation: the policy node logged "this node did not run for 0.31 s" on the loaded desktop and latched, as it has to. The harness
now repeats a run in which a node reports a stall that no test caused, at most four times; a node that stalls by itself would do it every time and still fail.

Changed with the rule itself, before that run: `test_control_returns_by_itself_after_a_stall_below_the_limit` pinned the behaviour that the owner has now ruled out and became
`test_control_never_returns_by_itself_after_a_stall`. Everywhere else "hold" meant kp 20 at the measured 0.0 rad and now means kp 20 or 30, never 25. Tests with a bridge now start with a release and a press.

## After the independent review of commit 870f26d

The review found no way to drive without a new release and press, or after a loss. It found that the response after a loss could push hard: released, frozen for 0.5 s during the ramp, robot collapsed, and the bridge went on with the old ramp
at kp 30 with an error of 0.95 rad, about 28 N m. The test for this case only looked at the first gap. Reproduced with real processes, then changed:

- S2, new: **the posture is read again after every gap in the output of more than 0.1 s**, in every phase, and the course starts anew from there. A frame that took more than 0.05 s from the decision to the call that sends it is not sent.
- S2, new: **no target is further from the measured joint than 7.5 N m allow** at the gain in use (0.375 rad at kp 20, 0.25 rad at kp 30), also before the first followed target.
- S2, new: with `/lowstate` older than 0.5 s the gains are kp 5, kd 2. After it comes back the course starts anew.
- S2 is chosen at the start: `--after-loss hold` (no ramp) or `lower`; `--live` refuses to start without it.
- S6: SIGHUP is a request to stop, and never the second one that ends the process at once. With `hold` only a second SIGINT or SIGTERM ends it.
- R3: a missing deadman node or `/lowstate` before the grant is refused, not final. After the grant everything stays final.

New expected results, fixed before the second series:

| | Claim | Bound |
|---|---|---|
| E10 | Push after a loss, kp times the distance to the real joint, from the second frame after a gap on | 7.5 N m, plus what a joint moves between two states |
| E11 | SIGHUP while driving | the process goes on, no active frame after 0.3 s |
| E12 | Deadman node and bridge started within 2 s of each other in any order, then a release and a press | drives; the number is the result |

E7 does not count steps after a gap, without a posture, or when the gains change: the limit of the push changes with them.

Second series: 52 runs per scenario and middleware, 104 for a robot that collapses while the bridge is frozen, 40 starts each without load, with 20 % packet loss, and on two cores shared with four busy processes. Hold and lower take turns.
The first series (`races.jsonl`) was made with 870f26d. The random orders were repeated with E10 and with robots that collapse at any time.

The second series, judged by these rules: no violation of E1 to E6 and E8 to E11 in 1339 valid runs (13 void: the process that plays the robot was held up itself). E7, silence of more than 0.1 s: 83 runs, 69 with FastDDS (54 after a killed node) and
14 with CycloneDDS (4 after a killed node), up to 0.40 s. The desktop was under heavy load from other work at that time. Two of the seeds without a killed node were repeated later and were not silent.
Two tests of the ROS suite expected kp 20 or 30 also after `/lowstate` had stopped; they now expect kp 5, as decided above.

In 32 of these 83 runs the file also lists "E7 step of 0.07 rad". Every one is in a run with such a silence, none in a run without. That fits the new start of the course after a gap, which is not counted, as said above; the judge
listed them all the same. The frames were not kept, so this is not proven run by run.

## After the second review, of commit 2ace525

The policy's own targets had the same gap: after a pause of 0.11 to 0.17 s while driving, one frame at kp 25 went out around the posture from before the pause. Reproduced with the reviewer's script on real processes, joints moved during the pause:
up to 30.0 N m in 12 of 16 runs. The bridge now sends nothing until a posture has arrived after waking. The same 16 runs: at most 4.4 N m, first frame 42 to 61 ms after waking instead of 1 to 5 ms ([data](pauses.jsonl)). The unit test is
`test_no_target_around_the_old_posture_after_a_pause_while_driving`. The two race series are from before this change.

## After the merge of #19

- A second pause of more than 0.1 s during the wait for a posture starts that wait again, while driving and after a loss. Before, a posture from between the two pauses counted as new: more than 5.5 N m in 50 of 60 cases in the simulated ROS, 17.3 at most; now 4.4.
- **E3 did not hold for a policy node that stalls for just under 0.2 s while sending and then aborts.** The bridge had not lost control yet, took the one old target for a new one and drove for another 0.15 to 0.19 s. CI on main found it. Repeated with a stall of
  0.17 s on a loaded desktop, 50 runs per middleware ([data](policy_stalls.jsonl)): the last command at kp 25 came later than 0.25 s after the last target before the stall in 3 of 100 runs with 2ace525 and in 6 of 100 with b5f96e4, at most 0.37 s. The
  difference between the two is within chance (Fisher, p = 0.5); the wait for a new posture is not the cause. In 6 of the 200 the policy node also sent one or two more targets, decided on sensors that could be from before its stall.
  Now the bridge does not use the first target after a gap of more than 0.1 s, and the policy node waits for new sensors: 0 of 100, at most 0.22 s, one target at most.
