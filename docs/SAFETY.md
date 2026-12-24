# Safety layer: what is fixed and what is open

Moved word for word from the front page on 2026-12-23. Read it before any use on a robot, together with [who commands the joints](command_ownership.md).

## Safety layer: tested in software only

Reviews in December found real defects in the deploy nodes. These fixes are merged and tested in software only:

- **Clock steps** ([#13](https://github.com/yusufdxb/go2-phoenix/pull/13)). Timeouts used the wall clock. After a 30 s step back, the motor bridge stopped publishing until the clock caught up, and a dead policy or a lost stop signal went unnoticed.
- **Resuming after a freeze** ([#14](https://github.com/yusufdxb/go2-phoenix/pull/14)). A bridge that had been frozen for 2 s took the messages queued meanwhile for fresh and went on driving the joints. The first fix had made this worse.
- **Message age** ([#15](https://github.com/yusufdxb/go2-phoenix/pull/15)). A freeze at the wrong moment or a slow start could still let the bridge follow dead sources for 0.2 s. A bridge that alone lost the robot's state did not stop.
- **Old commands** ([#17](https://github.com/yusufdxb/go2-phoenix/pull/17)). After a full freeze, one old target could still drive the joints for up to 0.2 s. After a policy node had stalled for just under 0.2 s, it could be two.
- **Who has control** ([how it works](command_ownership.md)). After a short stall, the bridge handed control back to the policy by itself. Its hold also did not carry a standing robot: in simulation it sinks by about 24 cm within a second ([evidence](evidence/2026-12-22_command_ownership/sim_responses.jsonl)). Now every start needs the operator to release the button and press it again, and the operator chooses at the start what the robot does after a loss of control.
- **Lost robot state while driving** ([#26](https://github.com/yusufdxb/go2-phoenix/pull/26)). About 0.5 s after `/lowstate` stopped, the target went back to the posture that the bridge had held before the run, with soft joints, instead of staying where it was. **Correction:** for a few hours on 2026-12-23 this page said that the bridge crashes then. It does not; the error came from testing one class outside of the bridge.

- **Order of the deadman's messages** ([#29](https://github.com/yusufdxb/go2-phoenix/pull/29), in v1.0.1). If the bridge read the released button before the stop, the hold went back to the posture from before the run instead of keeping the last target, and the lowering never started. v1.0.0 has this defect.

**Do not run this version on a robot.** Five problems are open on `main`:

- **What the robot does after a loss of control is a proposal.** The bridge either keeps the last target or lowers the robot to the ground (experimental). Both allow more push than the policy gets, both were tested in simulation only, and the owner decides before any use on the robot. Until then, support the robot first.
- **One old command still gets through.** It is the one that a node was already sending when it froze. No check inside the node can stop it.
- **The policy node does not accept the released walkers.** It builds the 48-value observation of the April policies; the walkers read 45.
- **Targets are cut too tightly for the released policies.** In simulation [none of them walks](evidence/2026-12-23_target_clip/README.md) with this limit, in 15 of 15 cases. While the policy drives, bridge and policy node limit every joint target to 0.175 rad from the measured position ([code](../src/phoenix/sim2real/safety.py)). In simulation, the October walking policy stands at 16 cm with this limit and at 32 cm without it if the joints have little friction, and at 27 to 30 cm with more ([details](command_ownership.md#open-question-the-clip-of-0175-rad)). The development branch used for the October trial had replaced it with a torque limit. The limit is unchanged and has to be measured on the robot.
- **It is unknown what the motors do when the bridge goes silent while the robot stands.** They most likely go limp. With one of the two middlewares (FastDDS), the bridge was silent for up to 0.35 s after another node had been killed.

The tests start the real ROS 2 nodes under two middlewares, then step their clocks and freeze, kill or duplicate them, with the motor bridge in dry mode. Nothing here has been confirmed on the robot. The October trial ran deploy code from a development branch, not this version. While the bridge itself is frozen, it sends nothing, and nothing in this repository catches that. It is unknown what the motors do when commands stop while the robot stands. They most likely go limp; this was seen once, with the robot lying.
