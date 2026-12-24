# Changelog

Release-style summary of past Phoenix milestones.

## 1.0.1, 2026-12-24: safety patch for the motor bridge

- **The hold no longer depends on the order of two messages** ([#29](https://github.com/yusufdxb/go2-phoenix/pull/29)). A release of the deadman
  reaches the bridge on two topics. If the reading of the button came before the stop, `--after-loss hold` went back to the posture from before the run, and
  `--after-loss lower` never lowered the robot. v1.0.0 has this defect. Reproduced and fixed with real ROS 2 processes under CycloneDDS and FastDDS.
  **Validated in software, not on hardware.**
- The policies are the same. Their weights stay assets of v1.0.0, and `phoenix fetch` gets them from there.
- Contains the documents of the entry below. **Still not ready for a robot:** see [SAFETY.md](SAFETY.md).

## 2026-12-24: old evidence moved to `main`

- [Superseded results](superseded_results.md) and the [joint friction data](evidence/2026-10-07_friction_probe/README.md) were only on branches that are removed now.
  The documents of the v1.0.0 tag link to one of them; a branch of that name holds a copy of that page.
- `EVIDENCE.md` states the hardware status of v1.0.0: none validated. `phoenix policies` and the playground say "robot trial", not "hardware".
- The runbook of the April mode switch and `harness_preflight.sh` are marked as historical.

## 1.0.0, 2026-12-24: the weights

- **The weights of the seven policies are release assets**, under the MIT license, as ONNX and as PyTorch checkpoints. `phoenix fetch`
  gets them. They are the files whose hashes were pinned in 1.0.0-rc1.
- `policies/lineage.json`: every stage from the random initialization to each policy, and which links are checked and which inferred. The
  checkpoint of one stage of the MARK policies, `mark_s42_r6`, is missing. Corrected: `walk-tall` goes back to
  `walk-c`; before, only "earlier tall walkers" was given.
- `THIRD_PARTY.md`: the motor model with delay and parts of the training tasks are adapted from Isaac Lab. That notice was missing.
- **CI ran without PyTorch**, so the tests of the training configuration were skipped, and two of their golden files were broken without
  notice. PyTorch is installed now, and a skipped test that is not on a short list fails the run.
- No change to what the motors get. **Still not ready for a robot:** see [SAFETY.md](SAFETY.md).

## 2026-12-23: the target stays when the robot's state is lost

- When `/lowstate` stopped while the policy drove, the soft hold from 0.5 s on went back to the posture from before the run. It keeps the last target now,
  as documented. Tested in software only.

## 1.0.0-rc1, 2026-12-23: policies, playground, skills

- **Seven policies documented** with configurations, hashes and limits, and the code that trained them. The weights
  follow when their redistribution is settled.
- `phoenix play`, `phoenix bench`, `phoenix fetch`, `phoenix verify`.
- **Skills:** learned and scripted ones behind one interface, with explicit ownership and transitions.
- Walking blends into MARK over 25 ticks, in simulation.
- **The control of the October trial**, in simulation: without friction, the same extra training does not close the gap.
- **MARK evidence corrected** and recomputable: the leg rises 20 to 22 cm, not 45 to 80 mm.
- **Fixed before it could matter here:** the motor-gain randomizer multiplied the current gains. The stand task calls
  it once, at startup, so nothing trained from `main` was affected. The walking task calls it at every reset, where the
  gains would drift for as long as a run lasts. It scales the nominal gains now, as in the training of the released policies.
- **Found, not fixed:** the 0.175 rad clip of the ROS 2 nodes stops every released walker in simulation.

## 2026-12-23: the run log no longer stops the policy node

- With `--log-parquet` the policy node stood still for 0.1 to 0.3 s when it wrote its first 512 rows, 10 s into every run, while libraries were loaded. That is long enough to end control. They are loaded at the start now.
- Every node logs a pause of its own of more than 0.1 s. `tests/ros` repeats a run in which the computer caused one, and fails after four.

## 2026-12-22: who commands the joints

[How it works, what is known about the robot, and the checks for January](command_ownership.md).

- **Control needs a release and a press of the deadman that the bridge has seen, once per bridge process, before the policy node starts.** No stall and no returning node gives
  it back. Before, a held button was enough, and after a stall below 0.2 s the bridge followed the policy again by itself.
- **What the robot does after a loss has to be chosen:** `--live` needs `--after-loss hold`, which keeps the last target, or `lower`, which lowers the robot after a second. `lower` is experimental. Both are proposals, tested in
  simulation only. The old hold followed the measured posture, which does not carry a standing robot: in simulation it sinks by about 24 cm within a second.
- After every gap in the output the bridge reads the posture again before it goes on, and it pushes no joint by more than 7.5 N m.
- The first target after a gap of more than 0.1 s is not used: a policy node that stalled gets an old one out when it wakes.
- Another writer on `/lowcmd`: hold, no lowering against it. A bridge that comes second withdraws.
- Ctrl-C, SIGTERM and a closed terminal count as a loss of control. The process ends when the robot is down, or at a second Ctrl-C.
- The bridge says on `/phoenix/bridge_state` what it waits for or why it stopped.

## 2026-12-22: one old message after a freeze

The entries below say that a node that wakes from a freeze latches, says stop or falls silent. **Not quite: the message it was sending when it froze still
gets out first.** At most one per topic after a freeze longer than the limit of the node, decided before it; no check inside the process can prevent it. CI found it.

- **A real hole, closed:** a policy node frozen at the start of a step woke, found its sensors stale, aborted and sent the default pose, a target
  decided after waking (7 of 800 freezes aimed at its publishing). The default pose now passes the same check as every other target.
- **A second one, found in review:** stalled for 0.17 to 0.215 s in the middle of sending, the policy node sent the old target and then the default pose of
  its abort. The bridge took the two for a policy in control and drove at kp 25 for 0.16 to 0.18 s. **An abort now sends no target at all**, whatever
  its reason, and neither does a shutdown. The bridge then holds 0.2 s after the last target.
- After a freeze the bridge waits for the present posture, for five ticks at most, before it holds, and sends nothing until then. The first hold commands used the posture from before the freeze.
- The bridge follows targets after a gap only from the second one on. One old target from a waking policy node had driven the motors at kp
  25 for 0.16 to 0.18 s.
- The freeze tests allow exactly that one message and nothing else, and freeze both nodes on either side of their last check. The inputs change with every
  message, so the tests recognise the old one by its content and not by its time.
- Documented, and changed above: after a stall below the limit the bridge returns control to the policy by itself, without a stand-up.
- [What it means for the robot](DEVELOPMENT.md#safety-semantics-on-the-deploy-path), measured with `tests/ros/freeze_window.py`.

## 2026-12-22: start of the bridge documented, one log line

- A node that cannot settle, because the computer keeps stalling it, says so in its log. Before, it ignored every message in silence.
- [Before every start of the motor bridge](DEVELOPMENT.md#before-every-start-of-the-motor-bridge): no other controller active, robot supported.
- Corrected: the policy node is not silent while it waits at the start, it sends the default pose; the 0.66 s after a lost remote ran until
  the deadman's "stop", not until hold; a pause of the bridge of 0.165 s can already latch it.

## 2026-12-22: remaining gaps in the age of messages

Each of the first two let the bridge follow dead sources at kp 25 for 0.2 s, measured in real processes under both RMWs.

- A freeze inside the tick, between checking the clock and noting it, went unnoticed. It is one reading of the clock now.
- A node that started slowly took what had waited in its queues for fresh. Every node now ignores targets, sensor data and "held" for its
  first 0.5 s of steady running. A "stop" counts at any time.
- **The bridge latches hold when `/lowstate` stops for more than 0.2 s.** If only the bridge lost it, targets were clipped around an old
  posture at kp 25 without a latch.
- A backlog in the deadman queue could look up to 1.9 s newer than it was, under repeated stalls just below the limit. Its messages now
  count from when the queue was last seen empty. A deadman node therefore publishes at 25 Hz at most (default 10).
- The bridge measures its own absence against the shorter of its watchdog and its deadman timeout.
- [How long the motors can follow a dead source](DEVELOPMENT.md#how-long-the-motors-can-follow-a-dead-source).

## 2026-12-22: a frozen node no longer takes queued messages for fresh

**`main` from `dcfb2ec` up to this fix had a safety defect. Do not run or port the deploy nodes from those commits.** The clock fix of
2026-12-21 ran the control ticks from a guard condition, which rclpy serves after subscriptions. A node that had been frozen (a
stalled host, SIGSTOP) therefore read its queued messages first, with a current time. After a 2 s freeze the bridge went on
driving at kp 25 without a latch; with the policy and the deadman dead by then, it still did so for 0.2 s under CycloneDDS. Found in
software, while porting.

Older than that, and fixed as well: after a freeze a deadman node reported a lost remote as held for 0.5 s, and the state bridge passed
on old states as new.

- `sim2real/liveness.py`: every callback first asks whether its own node kept running. A node that was away for longer than its
  shortest timeout latches (bridge, policy node), says stop (deadman nodes) or falls silent (state bridge) until it is restarted. A
  message counts as having arrived at the last tick, not when its callback ran.
- The tick is a real timer again, on the steady clock. Targets and sensor data have queue depth 1.
- `tests/ros/test_frozen_nodes.py`: every node frozen for 2 s, under both RMWs.

## 2026-12-21: 60 s recording sequence for policy-health-monitor (software only)

- `configs/sequences/phm_stage1_v1.csv` and `sim2real/command_sequence{,_node}.py`: hashed command
  sequence with its own refusals and stops. Not run on the robot.
- Policy node: `/cmd_vel` now times out to zero (0.5 s) and is clipped; before, the last command
  was kept if its publisher died.
- Log: four timing columns and a `.run.json`; `real_world/export_phm.py` writes PHM's format.
- Policy node: a second `/cmd_vel` publisher latches `cmd_vel_contention`; `/phoenix/policy_state` reports each policy step.
- Bridge: a replaced publisher latches hold as well, however long the pause, so a restarted policy or deadman node always
  needs a restarted bridge. Procedure: [After a loss of control](DEVELOPMENT.md#after-a-loss-of-control).
- [docs/phm_stage1_recording.md](phm_stage1_recording.md), with smaller sequences compared and one drafted, not adopted.

## 2026-12-21: safety timeouts no longer depend on the wall clock

- After a 30 s step back, the lowcmd bridge, both deadman nodes and the policy node stopped publishing until the
  clock caught up. After a step forward the bridge latched although nothing had failed. All now use the monotonic clock.
- The bridge latches hold when a second node publishes joint targets, the estop heartbeat or motor commands.
  Restarting a killed policy or deadman node within about 20 s has the same effect, because the killed one is still in the graph.
- `tests/ros`: real processes under FastDDS and CycloneDDS, in CI. Software only, not run on the robot.

## 2026-09-30: evidence reconciliation (docs only)

Annotated earlier entries in place rather than rewriting them. Every sim slew
percentage in this log (for example 0.33%) used a legacy raw-action-delta
metric that has since been replaced by deploy-equivalent clip activation, so
it is not comparable to hardware slew figures. The single-cause Gate 7
root-cause attribution is superseded by three candidate train/deploy
mismatches (a deploy-only per-step rate limiter, all four hips at 0.0 in
`configs/sim2real/deploy_stand_v2.yaml` against +/-0.1 in training, and
`base_lin_vel` fed to the policy as zeros); which dominates is pending
an ablation on a development branch that is not public. Record: [superseded results](superseded_results.md).

- `docs/changelog.md`, `README.md`, `EVIDENCE.md`
- No code, config, or data changes; README and EVIDENCE test count set to the
  measured 236.

## 2026-05-17: sweep + harness system

Added a 12-cell sim-side benchmark sweep over friction range, lateral push,
and action-rate weight to stress-test the stand-v3 baseline. Added a
four-script lab-day harness (preflight, recorder, diversity validator, EOD
rsync).

- `scripts/sweep_run.py`, `configs/train/sweep_stand_v3_stress.yaml`
- `scripts/harness_{preflight,record,diversity,eod}.{sh,py}`
- +28 tests, full no-sim suite at 228 passed.

No `src/phoenix/*` changes; no policy retrain.

## 2026-05-17: H0 bridge fix

`reset_bridge` made configurable: opt-in velocity write plus a selectable
seed-row strategy (first / explicit / last_failure_minus_k). Defaults
preserve legacy behavior bit-for-bit. Closes a synth-distribution mismatch
where the bridge silently dropped initial forward velocity and seeded from
row 0 even when the failure label fired at row 60+.

- `src/phoenix/adaptation/reset_bridge.py`, `tests/test_reset_bridge.py`
- +6 tests, suite 189 passed.

## 2026-04-21: stand-v3 retrain

A live hardware Gate 7 attempt on stand-v3 saturated the per-step slew clip
at 33% on the rear thighs. Two coupled causes were diagnosed (a stand-posture
offset plus out-of-distribution policy output). v3 attacks the latter via a
4x action_rate plus 5x joint_acc penalty. Sim slew dropped to 0.33% at cmd=0.

> **Superseded (2026-09-30).** The 0.33% sim figure is a legacy raw-action-delta
> metric, not deploy-equivalent clip activation, so it is not comparable to the
> 33% hardware figure ([record](superseded_results.md#2-every-simulator-slew-saturation-percentage)).
> The two-cause diagnosis above is also superseded: three train/deploy
> mismatches were live in that run (a deploy-only per-step rate limiter, all
> four hips at 0.0 in `deploy_stand_v2.yaml` against +/-0.1 in training, and
> `base_lin_vel` fed as zeros), and which dominates is pending
> an ablation that has not been reported ([record](superseded_results.md#3-the-gate-7-root-cause-attribution)).

## 2026-04-19: two-policy mode switch shipped

The single-policy v3b replacement path was exhausted across four retrain
attempts (`flat-scratch`, `flat-v3b-ft`, `flat-slewhinge`,
`flat-slewhinge-w5`). Root cause: reward-landscape dominance, not init
conditioning. Pivoted to a runtime mode switch: `stand-v2` and `v3b` loaded
together, hysteresis plus a 25-tick blend, routed on `cmd_vel` magnitude.
Opt-in flag, zero retraining, 179 unit tests green. See
`docs/deploy_mode_switch_runbook.md` for how to flip it on.

## 2026-04-18: first live hardware dryrun

`sim2real.ros2_policy_node` ran end-to-end on a live GO2. The per-step slew
clip saturated at 30.23% specifically when `cmd_vel = (0, 0, 0)`. Root cause:
the rough-v0 baseline was trained on 235-dim obs (proprioception plus height
scan) and zero-padded at deploy, so the policy could not respect the slew
cap. A flat-v0 retrain in `ppo_flat.yaml` was the next attempt.

> **Note (2026-09-30).** No ablation isolating this single cause is recorded in
> this repo. For the later 2026-04-21 run, single-cause attribution is
> superseded by three candidate train/deploy mismatches (deploy-only per-step
> rate limiter, hips at 0.0 at deploy against +/-0.1 in training,
> `base_lin_vel` fed as zeros), with the ablation pending
> ([record](superseded_results.md#3-the-gate-7-root-cause-attribution)). Whether those
> mismatches also applied to this rough-v0 run is not verified.

## 2026-04-17: pre-lab gates cleared for phoenix-stand

| Gate | Metric | Result |
|---|---|---:|
| 0a, sim rollout | success at 20.0 s mean length | 16 / 16 |
| 0b, ONNX staging | hashes match deploy path | pass |
| 0c, verify_deploy parity | max torch / ort abs-diff | 3.8e-06 (26x under 1e-4 tol) |

## 2026-04-14: baseline + warm-start adaptation result

| Policy | Terrain | Mean return | Success | Episodes |
|---|---|---:|---:|---:|
| rough-v0 baseline (500 iters) | rough | 18.95 | 100% | 16 |
| phoenix-base | slippery | 15.90 | 90.6% | 64 |
| phoenix-adapt | slippery | 16.64 | 100% | 64 |
| phoenix-adapt | rough | 17.56 | 96.9% | 64 |

The adaptation is plain warm-start PPO on the slippery overlay, not a
failure-curriculum result (`adaptation.yaml` ships with
`failure_sample_fraction: 0.0` until a hardware-captured parquet exists).
