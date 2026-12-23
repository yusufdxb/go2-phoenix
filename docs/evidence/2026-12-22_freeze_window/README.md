# What leaves a node right after a freeze

Measured in software on a desktop with other work running: the shipped bridge (dry mode) and policy node as real processes, frozen for
0.35 s with SIGSTOP, 6320 times, each middleware in a network namespace of its own. No robot was involved. Each line of `results.jsonl` comes from

```bash
RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONPATH=src:tests/ros:$PYTHONPATH python3 tests/ros/freeze_window.py bridge random 1000
```

The inputs change with every message (the targets for the bridge, the gyro for the policy node), so the content of a message shows which input it was made from.

| Old messages after a freeze | FastDDS, bridge | FastDDS, policy | CycloneDDS, bridge | CycloneDDS, policy |
|---|---|---|---|---|
| at a random moment | 5 of 1000 | 2 of 1000 | 4 of 1000 | 0 of 1000 |
| aimed at the moment of sending | 26 of 400 | 28 of 400 | 25 of 400 | 20 of 400 |
| before the last check | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| between the last check and `publish()` | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 |
| after `publish()` had returned | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |

Never more than one per freeze (0 of 6320 excludes a rate above about 0.05 %; the freezes are longer than the limits of the nodes), never one whose last check began after waking, never one made from an input sent after the freeze. The latest came
7.17 ms after waking.

**These times and rates are no bounds.** They depend on what else the computer does. An independent review of the same code found the old message in 20 of 3000 (FastDDS) and 18 of
3000 (CycloneDDS) random freezes of the bridge and in 4 and 1 of 1500 of the policy node, and up to 15 ms after waking on an idle desktop and 56 ms on a loaded one. In
about 19000 freezes it found no second message either, above the limit of the node.

Below the limit there was one, found in the review: a policy node held up for 0.17 to 0.215 s in the middle of sending sent the old target and then the default pose of its
abort. On commit aeb78ec that happened in 12 of 24 aimed stalls in the review and in 4 of 8 here. An abort sends nothing any more: 0 of 24 in both
(`test_bridge_does_not_follow_a_policy_that_stalled_below_its_limit`).
