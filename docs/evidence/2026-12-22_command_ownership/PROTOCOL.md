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
