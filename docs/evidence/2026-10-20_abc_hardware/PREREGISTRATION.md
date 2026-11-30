# Preregistration: 12-trial A/B/C forward-walk comparison on the free floor (2026-10-18)

Written before any trial of this campaign. Arms file:
`configs/sim2real/campaigns/abc12_2026-10-18.arms.json`. Everything not changed here follows
`2026-10-07-gantry-ab-exploratory.md` with its Amendments 1-4 (validity, abort, STOP drill,
log-decided exits), as implemented by `scripts/hw_campaign.sh` and
`scripts/gantry_ab_analyze.py`.

## Question

Do the friction-aware fine-tunes walk further toward the commanded distance on the real
GO2 than the incumbent, as the identified friction model predicts?

## Arms (unchanged from campaign abc_2026-10-17; same bytes, same locks)

| arm | policy | checkpoint sha256 | policy.onnx sha256 |
|---|---|---|---|
| A | incumbent model_2750 | e03013d19ccc5df9... | 6d36796f857a490b... |
| B | friction-hardware fine-tune fm_B_s62 model_3749 | a3bcbc3555dce982... | b7427fb8406a4faf... |
| C | broad-friction fine-tune fm_C_s60 model_3749 | 2cb90346dfaa8bad... | c71f9c1ba58736ef... |

Full hashes are in the arms file. On 2026-10-18 all six locks verified against the archived
artifacts, and every hardware run of 2026-10-17 recorded exactly these hashes at code 003c527.

## Predictions (recorded before the campaign)

MuJoCo, identified friction family (results/friction_model/summary.md on
research/friction-aware-s2r, vx03_4s family tracking fraction): **A 0.54, B 0.84, C 0.98**.
Hardware so far, arm A only: tape 0.71 m of 1.20 m commanded on 2026-10-07 (F = 0.59).

## Setup and sequence

- Free floor, level, no gantry or rope (`LIVE W vx03_4s ON FLOOR`), the setup of the
  2026-10-07 and 2026-10-17 walks. Spotter, clear 2 m radius, operator holds the deadman.
- One command for every trial: `vx03_4s` (vx 0.3 m/s for 4 s, 1.2 m commanded, 2 s lead-in,
  3 s tail). No other walking preset in this campaign.
- 12 blocks in the fixed order **A B C A C B C B A B C A**: four rounds, each a permutation
  of the three arms, no arm twice in a row, and the same sum of trial positions for every
  arm (22), so a linear battery or temperature trend is balanced across arms. Each block is
  `G` (5 s stand) then `W vx03_4s`. The STOP drill (Amendment 2) runs in each arm's last
  block (10, 11, 12).
- Ladder A-G for each arm in this campaign's own session directories before block 1.
- Battery: block start refused below 30 % (runner default; no override planned). If a
  block is refused, the remaining blocks are not run and the campaign is reported as is.
- At least 60 s between walks. The robot is re-centred on the start marks before each walk.

## Measurements per trial

- PRIMARY: tape forward displacement, floor marks under both rear feet at start and end,
  averaged, along the initial heading (m); tape lateral (m, + left). Entered by the operator
  or relayed verbatim by the agent (`answers_entered_by` in the run record). A value the
  agent enters without the operator's observation is not a measurement.
- IMU heading change over the walk (deg), from the policy log.
- Battery: state of charge from the harness check before each walk, pack voltage on every
  bridge tick (`sensors.power_v`).
- ESTIMATE, reported beside the tape and never in its place: kinematic leg odometry
  (`phoenix.sim2real.leg_odometry`). Validated on four model_2750 walks with tape before this
  campaign: odometry / tape = 0.853 +- 0.022, leave-one-out error <= 4.2 %
  (`results/hw_abc_2026-10-17/leg_odometry_validation.json`). Its ratio to tape is reported
  per arm, because the calibration so far covers arm A only.

## Analysis (fixed now)

    python3 scripts/gantry_ab_analyze.py --campaign <campaign.jsonl> --out <dir> \
        --remap logs/hw_sessions=logs/hw_sessions_orin --remap logs/gantry_ab=logs/hw_sessions_orin/gantry_ab
    python3 scripts/abc_compare.py --runs <dir>/runs.json --out <dir>/compare

Valid trials only (the analyzer's rules; first valid attempt per block). Per arm: mean, SD
and n of F = tape / commanded, forward error (commanded - tape), tape lateral drift, IMU
heading drift. B vs A and C vs A: difference of means of F with an exact two-sided
permutation p over all relabelings. With 4 trials per arm the smallest attainable p is
0.029.

Reading of the result (exploratory, n = 4 per arm):

- An arm "walked further than A" if its mean F exceeds A's by at least 0.10 and p <= 0.05,
  with no safety event in that arm.
- "No difference shown" otherwise. Fewer than 3 valid trials in an arm = INSUFFICIENT for
  that arm.
- Prediction check: per arm, hardware mean F against the MuJoCo prediction above.

## What this campaign may NOT do

- Use commanded distance, or the leg-odometry estimate, as the measured distance.
- Change the order, the command or the arms after the first trial.
- Re-run a started block (Amendment 2), or repeat a slot more than once.

## Amendment 1 (2026-10-18, before any trial of this campaign; protection gaps)

Three protection gaps found by the pre-hardware readiness audit are closed in code before
block 1. The changes are the same for every arm: fixed defaults in the bridge gate
(`GateParams`), which no deploy config, lock or CLI flag sets. Checkpoints, ONNX, locks,
gains, the scripted stand-up and sit, the command profile, the block order, the slots and
the measurements are unchanged. Code: commit `d0e3fb8` on
`research/friction-s2r-deploy-protect` (parent `08a2042`), plus the commit that adds this
amendment (this text and one corrected code comment, no behaviour change). The arms file is
unchanged.

1. **/lowcmd ownership for the whole session.** Previously checked only at stage start
   (contention probe). The bridge's 1 Hz graph poll now also lists the publishers of its
   output topic. Any publisher other than `phoenix_lowcmd_bridge`, or a second one under
   that name, latches `lowcmd_contention:<names>`. Basis: on 2026-10-17 (stage B, motors
   off) `/lowcmd` had 0 publishers and `/lowcmd_dry` only `phoenix_lowcmd_bridge`, for all
   three arms. The robot's own DDS writers do show in this graph (`/lowstate` is listed as
   `_CREATED_BY_BARE_DDS_APP_`), so a robot-side LowCmd writer would be seen.
2. **Battery, motor temperature, attitude and collapse during walking.**
   - Battery: `bms_state.soc` at or below 30 % for 1 s on LowState latches
     `battery_floor`. The block-start floor stays 30 %. `PHOENIX_MIN_BLOCK_SOC`
     (`hw_campaign.sh`) and `PHOENIX_MIN_BATTERY_SOC` (`harness_preflight.sh`, stage
     check, default raised from 20 to 30) may raise the floor, never lower it. Either
     runner halts on a lower value. The 2026-10-17 runs used a 6 % block floor through this
     override; that is no longer possible.
   - Motor temperature: any `motor_state[i].temperature` at or above 60 C for 1 s latches
     `motor_overtemp`. An unreadable reading fails closed. 60 C is an operational limit
     chosen for this campaign, not a Unitree rating. The 2026-10-17 session peaked at 32 C
     over 107,979 samples.
   - Attitude: unchanged and verified in code. The policy node's gate ladder
     (`gate.py`, evaluated on every control tick, including walking) aborts on |pitch| or
     |roll| > 0.40 rad. The bridge
     gate's IMU fall detection (60 deg, debounced) goes to FALL_SOFT.
   - Collapse: previously unavailable on hardware (no height source). The bridge gate now
     computes a kinematic stance height from the measured joints: minus the mean body-frame
     z of the two lowest feet (`leg_odometry` kinematics). It latches `collapse` when this
     stays below 0.20 m for 0.25 s after a completed stand-up ramp (the policy in control,
     or the stand-up at its end waiting for the first policy command). Validation on every
     live recording on the workstation (2026-10-06 to 2026-10-17, 32 bridge logs): 89,154
     post-stand-up policy ticks, of which 9,819 were walking, minimum 0.290 m; 15,284
     ticks at the end of the stand-up ramp, minimum 0.279 m. So no false trip on that data. The sit pose reads about
     0.07 m. The walking subset is arm A only. B and C have only stands on hardware so
     far, so their walking margin is not yet shown.
   Every one of these latches uses the existing path: hold at the measured posture for
   `sit.fault_hold_s`, then the closed-loop sit.
3. **Live walk grants: vx03_4s only.** A non-rehearsal grant may only be `GANTRY vx03_4s`,
   refused at issue and by both verifiers (bridge and policy node). Every other preset and
   every FREE_FLOOR grant is now rehearsal-only.

Consequence for the analysis: a trial that ends in any of these latches has an abnormal
bridge fault and is invalid (Amendment 2 of the 2026-10-07 preregistration). Its evidence
is kept, and it is not repeated. `lowcmd_contention`, `motor_overtemp` and `collapse` count
as safety events of the arm. `battery_floor` does not: which arm meets the floor depends on
the run order, not on the policy. It is reported as a battery stop, and, as for a block
refused at block start, the remaining blocks are not run. The block-start check needs SoC
above 30 %, so a block that starts at 31 % can meet the in-walk latch; charging to >= 90 %
before block 1 is the mitigation, not a lower latch.

Qualification rerun at the amendment commit (workstation, before any hardware): stage A for all three
arms, the full no-hardware suite, and the localhost desk rehearsal against the static fake
plant. On the payload: the bundles and their hashes are re-verified, `~/phoenix/abc_run.sh`
is read for any floor override, and stage A --payload plus B-E are rerun at this commit
before the per-arm ladder. Results are recorded in the session directories, not here.
