# Was it the friction? The missing control of the October trial

Written and committed on 2026-12-23, before the control was trained. Simulation only.

## The gap

Policies B and C were fine-tuned from A for 1,000 more iterations with joint friction, and walked the
commanded distance on the robot; A did not. The trial could not say whether the friction did it or the
extra iterations, because nothing was fine-tuned without friction.

## Claim to test

Fine-tuning with joint friction, not the extra training, closes the walking gap.

## Arms

All fine-tuned arms use the same script, start (A, iteration 2750), curriculum state, rewards, other
randomization, number of robots (4,096) and iterations (1,000). Only the friction differs.

| Arm | Joint friction in fine-tuning | Seeds |
|---|---|---|
| A | not fine-tuned | 47 |
| B | around the values measured on the robot | 61, 62 |
| C | broad, 0 to 1.6 N m | 60, 61, 62 |
| **D, new** | **none** | 60, 61, 62 |

B with seed 60 is not available. Every arm is read at its last checkpoint, 3749, with no selection.

## Measure

MuJoCo with the joint friction fitted to the robot's walks, as in `phoenix bench`. Primary: share of the
distance covered at 0.3 m/s for 4 s, the command of the trial. Secondary: the 0.5 rad/s turn for 3 s.
Let `a` be the value of A and `f` the mean over B and C.

* **Supported** if every D seed lies below the midpoint of `a` and `f`.
* **Refuted** if the mean of D lies at or above the midpoint.
* Anything else is unclear and is reported as unclear.

## What it cannot show

The friction in this simulator was fitted to walks of A on the robot, so this asks what closes the gap in
that simulator. The answer for the robot needs D on the floor, in the same balanced design as October.
