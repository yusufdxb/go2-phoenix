# What comes next

Not implemented, not validated. Each item says what would have to be true first.

**From telemetry to a better policy, as one command.** The parts exist: a friction probe, a fitted simulator,
friction-randomized training, export, a benchmark, a tape trial. They were connected by hand. Next: one
script from a folder of bridge logs to a fitted plant with a held-out error, and a rule that refuses to train
on a fit that does not predict new runs.

**Disturbance recovery.** Every released walker survives a sideways push of 0.8 m/s in all eight directions
and 3 to 5 of 8 at 1.6 m/s (`phoenix bench`). Hypothesis: training with pushes up to 1.5 m/s raises that to 7 of 8
without losing tracking. Arms: the same fine-tuning with and without strong pushes, three seeds. Stop if
the walking score drops by more than 5 %.

**Learned stand-up.** The scripted one works from the folded pose on flat ground, so a learned one has to earn
its place: from random joint poses and on slopes, where the script fails. First measure how often the
script fails there. Below 10 %, do not train it.

**Fall recovery.** Needs contact of the trunk and thighs with the floor, which neither simulator here has been
checked for. First step: compare a slow scripted roll in MuJoCo and Isaac Lab. A policy goes on the robot only
after a thermal and torque budget for the roll.

**Longer term:** the skill manager in the ROS 2 nodes, once the
[January checks](command_ownership.md#checks-on-the-robot-in-january-in-order-of-risk) have passed.
