# MARK on the physical GO2 (evening of 4 November and 5 November 2026)

MARK is a learned skill: from a stand, the robot shifts its weight onto three legs, lifts the rear-right
leg up and outward, holds it, puts it down and recovers its stance. Five complete runs, no falls.

<img src="../../figures/mark_lift.png" alt="Height of the rear-right foot over time. The three robot runs in the short stance and the two in the tall stance lie on the simulated curve: up to 21 to 22 cm and 20 cm for about three seconds." width="760">

*Distance of the foot from the plane through the three support feet, from the joint angles, on the robot and in
MuJoCo with the same formula. The policies had
never seen MuJoCo. The simulator had seen the robot: its joint friction was fitted to earlier walks.*

| Run | Date (UTC) | Sequence | Lift | Above 10 cm for | Max tilt while a policy drove |
|---|---|---|---|---|---|
| `short_stand_1` | 5 Nov 00:14 | stand, MARK, stand | 210 mm | 3.5 s | 3.5° |
| `short_walk` | 5 Nov 00:26 | **stand, walk, stop, MARK, stand, walk, stand** | 217 mm | 3.5 s | 4.4° |
| `short_stand_2` | 5 Nov 22:21 | stand, MARK, stand | 219 mm | 3.6 s | 4.7° |
| `tall_1` | 5 Nov 22:30 | stand, MARK, stand | 195 mm | 3.4 s | 5.0° |
| `tall_2` | 5 Nov 22:32 | stand, MARK, stand | 197 mm | 3.4 s | 4.9° |

Every run ended as planned with no overrun of the 50 Hz loop; the policy step took at most 1.8 ms at the
99th percentile. The scripted motions tilt more than the policies: up to 8.8° while standing up, and 10.1° and
10.4° in the sit after the two tall runs (raw logs; the published telemetry ends before the sit). Standing up and sitting down are scripted. Policies: `mark-short` with `walk-a`,
`mark-tall` with `walk-tall` ([bundles](../../../policies/README.md)).

## The switch into MARK

| Run | Joint acceleration, rad/s² | Target step in 20 ms | Torque step in 20 ms | The way back |
|---|---|---|---|---|
| short, three runs | 213, 96, 175 | 0.20, 0.15, 0.26 rad | 5.7, 4.3, 7.4 N m | 14, 17, 13 rad/s² |
| tall, two runs | 274, 276 | 0.24, 0.25 rad | 6.3, 6.3 N m | 14, 15 rad/s² |

The targets jump because nothing blended the walker's last targets into MARK's first. The way back blends
and is as quiet as standing. The fix is [tested in simulation](../2026-12-23_transition_blend/README.md)
and has not been on the robot.

## Limits

- One robot, one floor. **Walking around MARK was run once**, in the short stance only.
- Foot height comes from the joint encoders, not from an external measurement. Estimated error: 10 mm.
- The hash of the MARK policy was recorded for the runs of 22:21 to 22:32. For the first two it is known by
  its path in the log only.
- The robot ran a development commit. For the tall runs its control modules are in this repository byte for
  byte ([list](../../../policies/hardware_code.json); in one file comments were shortened since). The short runs used two earlier versions; replayed on the
  same sensor streams, they return the same targets on every tick. Its ROS 2 nodes are not here.

## Corrections, 2026-12-23

An earlier version gave a "max raise" of 45 to 80 mm. The script behind it is lost and the telemetry does
not support it. The height was then measured a second time from the raw logs, without sight of either figure, with
other kinematics (MuJoCo, and a closed form) and against the IMU: 209, 216, 218, 196 and 198 mm in the order of the
table. No other quantity in the logs was found that gives 45 and 80 mm. It also cited files that were never published, and left out the two runs of 4 November.

## Files

`telemetry/*.npz` holds joint positions, velocities, targets, gains and tilt at 50 Hz, and every sample
(about 390 Hz) around the switches; `*.json` holds the phase log and the commit.
`python recompute.py --check` recomputes the numbers above.
