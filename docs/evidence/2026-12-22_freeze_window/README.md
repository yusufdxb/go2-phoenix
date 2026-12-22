# What leaves a node right after a freeze

Measured in software on a desktop with other work running: the shipped bridge (dry mode) and policy node (constant network) as real processes, frozen for
0.35 s with SIGSTOP, 6320 times. No robot was involved. Each line of `results.jsonl` comes from

```bash
RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONPATH=src:tests/ros:$PYTHONPATH python3 tests/ros/freeze_window.py bridge random 1000
```

The policy node also needs `--config` and `--onnx`; its `max_runtime_s` was raised for the long runs. One line was repeated because another
program on the computer published `/cmd_vel` in the same ROS domain, which the policy node answers by latching.

| Old messages after a freeze | FastDDS, bridge | FastDDS, policy | CycloneDDS, bridge | CycloneDDS, policy |
|---|---|---|---|---|
| at a random moment | 3 of 1000 | 0 of 1000 | 2 of 1000 | 2 of 1000 |
| aimed at the moment of sending | 31 of 400 | 12 of 400 | 33 of 400 | 9 of 400 |
| before the last check | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| between the last check and `publish()` | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 |
| after `publish()` had returned | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |

Never more than one per freeze, never one whose last check began after waking, always equal to the last one before the freeze (the inputs were
constant), and at most 5.55 ms after waking.
