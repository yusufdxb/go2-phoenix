# The 0.175 rad target clip on `main` stops the released walkers (simulation)

The ROS 2 nodes on `main` cut every joint target to 0.175 rad around the measured position. The code that
ran on the robot in October and November limited the torque instead. All five released walkers, three amounts of
joint friction, both limits: stand for 5 s, walk at 0.3 m/s for 4 s, do MARK.

| | Torque limit (hardware runs) | 0.175 rad clip (`main`) |
|---|---|---|
| Still standing after 5 s at zero command | 15 of 15, trunk at 31 to 34 cm | **5 of 15**; the others fault after 1.5 to 4.3 s |
| Then walked | 15 of 15, 45 to 124 % of the command | **0 of 5**, at most 7 % |
| Completed MARK | 15 of 15 | 0 of 15 |

In a normal stand 82 to 97 % of the ticks hold a target further than 0.175 rad from the joint. That offset is
what carries the robot at a stiffness of 25 N m/rad.

**So `main` must not drive the robot with this clip.** Its replacement is open. Not shown: anything on the robot. The study applies the clip in the
loop of the released policies; the policy node on `main` does not accept those policies at all, because it only builds
the 48-value observation of the April ones.

`python scripts/study_target_clip.py --out results.json` reruns it in under a minute.
