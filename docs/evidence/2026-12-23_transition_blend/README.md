# Blending the walker into MARK (simulation)

On the robot the switch from walking to MARK was hard: one joint target moved by 0.15 to 0.26 rad within
20 ms, a torque step of 4 to 7 N m ([telemetry](../2026-11-05_mark_hardware/README.md)). The way back
has always blended over 15 ticks and shows a tenth of that.

`scripts/study_transition_blend.py` runs stand up, walk, stop, MARK, walk in MuJoCo with 60 randomized
robots and floors per stance. Every arm meets the same 60. The rule for the choice was written into
the script before it ran (script and results share one commit, so that rests on my word): the shortest blend within 10 % of the lowest peak acceleration, with no more than one
extra fall or failed MARK. Median at the switch:

| Blend | Joint acceleration, rad/s², short / tall | Torque step, N m | MARK completed | Falls at or after the switch | Lift |
|---|---|---|---|---|---|
| none (hardware runs) | 36 / 70 | 4.0 / 5.3 | 57 / 59 of 60 | 0 / 0 | 20 / 18 cm |
| 5 ticks | 7.6 / 7.7 | 1.1 / 1.1 | 57 / 59 | 0 / 0 | the same |
| 10 ticks | 3.1 / 3.4 | 0.6 / 0.6 | 57 / 59 | 0 / 0 | the same |
| 15 ticks | 1.9 / 1.9 | 0.4 / 0.4 | 57 / 59 | 0 / 0 | the same |
| **25 ticks (0.5 s), chosen** | **1.0 / 1.0** | **0.2 / 0.2** | 57 / 59 | 0 / 0 | the same |

The missing episodes never reached MARK, in every arm alike: one per stance failed its scripted stand-up, and two
in the short stance were refused at the stance check. **Everything that started MARK completed it**, so the study
cannot tell whether a blend changes the risk of a fall.

The blend ends inside MARK's own stance check, before any weight moves, so it changes nothing after it.
It is the default of `phoenix.skills`. The supervisor of the hardware runs keeps the hard switch.

**Not shown:** that the robot gets smoother. With no blend the simulator gives 36 to 70 rad/s², the robot
gave 96 to 276, so the simulator misses part of the effect. A quiet stand on the robot already reads 12 to
17 because of sensor noise, so there 5 ticks and 25 may look alike.
