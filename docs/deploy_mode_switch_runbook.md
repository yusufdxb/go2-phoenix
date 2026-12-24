# Mode-switch bringup runbook

> **Historical, April 2026. Do not follow it on a robot.** It is for the April policies and the deploy stack of that time. What applies now: [SAFETY.md](SAFETY.md) and
> [the checks on the robot](command_ownership.md#checks-on-the-robot-in-january-in-order-of-risk).

Checklist for the two-policy runtime (stand-v2 @ cmd=0, v3b @ walking).

## 1. Copy both checkpoints to the robot's computer

Copy `checkpoints/phoenix-flat/` and `checkpoints/phoenix-flat/v3b/`, then compare the hash of each `policy.onnx` with the original.

## 2. Offline gates on Jetson

- `python3 -m phoenix.sim2real.verify_deploy --deploy-cfg configs/sim2real/deploy.yaml --parquet <trained-distribution parquet>`: parity gate on whichever ONNX `onnx_path` points at (defaults to stand-v2).
- Temporarily swap `onnx_path` to the v3b path and re-run verify_deploy. Both should show `max_diff < 1e-4`.
- Revert `onnx_path` back to stand-v2.
- `pytest tests/test_mode_switch.py -q`: all mode-switch unit tests green.

## 3. Edit `configs/sim2real/deploy.yaml`

Set:
```yaml
policy:
  mode_switch:
    enabled: true
```
Leave all thresholds at spec defaults for the first bringup. `stand_onnx_path` / `walk_onnx_path` already point at the correct files.

## 4. Three-bridge bringup + estop heartbeat

Unchanged from the bringup before it. Mode-switch has no ROS 2 topic changes.

## 5. Hardware gates

### G7: live stand (cmd=0 throughout)
Publish `cmd_vel = (0, 0, 0)` for 10 s × 3 attempts. Expect:
- Mode stays STAND throughout (no state transitions). Confirm via `ros2 topic echo /phoenix/estop` plus any debug logging enabled.
- No attitude abort, no collapse, no estop latch.
- Slew saturation in the parquet log < 5%.

### G8a: step 0 → 0.3 m/s forward → 0
Teleop sequence: `(0, 0, 0)` for 3 s → `(0.3, 0, 0)` for 5 s → `(0, 0, 0)` for 3 s. Expect:
- One STAND→WALK transition at the 3 s mark, completing in ~0.5 s (25 ticks).
- One WALK→STAND transition at the 8 s mark, completing in ~0.5 s.
- No attitude abort, no collapse during either transition.
- Walking-phase slew saturation in parquet < 5%.
- Stopping-phase slew saturation < 5% (this is the pattern that failed at 30% pre-mode-switch).

### G8d: combined lin + yaw
`(0, 0, 0)` for 3 s → `(0.3, 0, 0.3)` for 5 s → `(0, 0, 0)` for 3 s. Same pass criteria as G8a.

### G8b / G8c / G8e (nice-to-have)
- G8b: 0.5 m/s instead of 0.3.
- G8c: yaw only, `(0, 0, 0.5)`.
- G8e: rapid toggle 1 s walk / 1 s stop × 10 cycles. Confirms hysteresis handles noisy teleop without flutter.
