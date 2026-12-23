# Skills

A skill owns the twelve joints for as long as it runs. It gets what the robot can measure and a velocity
command, and returns joint targets and gains ([`skills/base.py`](../src/phoenix/skills/base.py)).

| Skill | Kind | What it is |
|---|---|---|
| `stand_up` | scripted | joint ramp to the stance |
| `walk` | learned | velocity tracking; at zero command the same network stands |
| `mark` | learned | weight shift, leg lift, hold, recovery |
| `sit` | scripted | joint path to the ground |

`SkillInfo.kind` is in every row of telemetry, with the hash of the network. A learned skill cannot be
registered without its observation and hash, and a scripted one cannot name a policy.

## Who may follow whom

```
idle > stand_up > walk <> mark
                  walk > sit > idle
```

[`TRANSITIONS`](../src/phoenix/skills/manager.py) lists every allowed change and how it happens:

- **Into MARK or a sit:** zero command for 1 s, then 25 quiet ticks in a row. A restless robot is refused MARK
  and stands until somebody acknowledges it.
- **Blending:** 25 ticks into MARK ([why](evidence/2026-12-23_transition_blend/README.md)), 15 out of it, 1 after
  an abort, to catch a tipping stance.
- **Gains** change without a step in torque.

One source owns the velocity command, and a command older than 0.5 s counts as zero. After an abort the robot
stands and ignores commands until somebody acknowledges it. A fault cuts the policy off for good: hold, then
sit; limp after a fall or when the robot is on the ground. An exception in a skill counts as a fault. Only a reset ends it.

## The same as on the robot

The learned skills call the classes of the tall runs of 5 November, unchanged. **With the blend into MARK off**, the
manager returns the same targets as their supervisor on every tick of three sensor streams recorded in MuJoCo,
one of them with a push that aborts MARK. The two older versions of the short runs also return the same targets (`tests/test_skills_equivalence.py`).

**The manager itself has not run on the robot** and is not connected to the ROS 2 nodes.

## Adding one

1. Write a class with `info`, `enter(state, handoff)` and `step(state, command) -> SkillOut`.
2. For a network, add its bundle to `policies/registry.json` with what has *not* been shown.
3. Add its rows to `TRANSITIONS`: gate, blend, and in `SUCCESSOR` what follows it.
4. Test what happens when it refuses, aborts and faults.

Skills of different stances cannot be combined; the manager refuses.
