# It was the friction, in simulation

In October two policies that were fine-tuned with joint friction walked the commanded distance on the robot and
the original did not. They also had 1,000 more training iterations. This is the missing control: the same
fine-tuning **without** friction, three seeds. The [question, arms and rule](PREREGISTRATION.md) were committed
before it was trained, in the private development history; the public history starts with the result, so from outside
that order rests on my word.

Share of the command covered in MuJoCo, last checkpoint of every seed, no selection:

| Arm | Fine-tuning | 0.3 m/s for 4 s | 0.5 rad/s turn for 3 s |
|---|---|---|---|
| A | none | 0.61 | 0.24 |
| **D, control** | 1,000 iterations, **no friction** | **0.64, 0.64, 0.63** | 0.41, 0.49, 0.57 |
| B | 1,000 iterations, friction around the measured values | 0.91, 0.93 | 0.51, 0.71 |
| C | 1,000 iterations, broad friction | 1.07, 1.06, 1.08 | 0.84, 0.85, 0.81 |

- **Walking distance, the primary measure: supported.** Every control seed lies below the midpoint of 0.81. More
  training alone moved the result by 2 points, training with friction by 30 to 47.
- **Turning, secondary: unclear.** The rule needs every seed below 0.49; two are not. More training alone recovers
  part of the turn. Broad friction still does best.

## Limits

- **Simulation only.** The friction in this simulator was fitted to walks of A on this robot, so this shows what closes
  the gap in that simulator. D has not been on the robot; that walk is planned with seed 60, chosen now.
- B has two seeds; its seed 60 is lost.
- B and C were trained in October on another computer with an earlier version of the same training code; the
  configurations differ from D in the friction settings only.

`scores.json` holds the numbers and the hash of each exported policy, `python decide.py` applies the rule.
Retrain with `ARMS="D" scripts/train_friction_arms.sh`, score with `scripts/score_walkers.py`.
