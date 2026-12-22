# DRAFT, not adopted: a smaller sequence for stage 1

Belongs to PHM's `docs/JANUARY_VALIDATION.md` if Yusuf adopts it, **before the first recording**. Until then the protocol and
`phm_stage1_v1` stand unchanged.

**Reason.** The floor for `phm_stage1_v1` is 6.91 x 5.53 m and the room is not confirmed. This sequence needs 4.93 x 3.82 m with the same
margins ([comparison](phm_stage1_recording.md#smaller-sequences)).

**Change.** All 20 recordings of every day use `phm_stage1_small`: 60 s with walks of 4 s at 0.3, 0.2 and 0.2 m/s and two turns of 3 s at
0.5 rad/s. The file is `configs/sequences/drafts/phm_stage1_small_draft.csv`; on adoption it gets its final name, is registered, and its new
sha256 goes into the plan. Recordings of the two sequences are never mixed.

**What stays.** Two days, 20 recordings of 60 s, the power cycles, the threshold level, the detectors, both endpoints, the stop rules and
the decision steps. Healthy time per day is the same.

**What it changes for the question.**

| Per recording | `phm_stage1_v1` | Small |
|---|---|---|
| walking | 18.0 s | 13.4 s |
| turning | 14.0 s | 7.0 s |
| starts and stops | 16 | 10 |
| within 1 s of a command change | 24.0 s | 14.8 s |

- In PHM's October recordings 4 of 5 false alarms fell within 1 s of a command change. With fewer changes, fewer false alarms are
  to be expected for that reason alone, about 0.65 of the number, very uncertain. "Continue" would be weaker evidence than with `phm_stage1_v1`.
- The limits of 16 events and 12 per hour were not derived for either sequence. They stay, and the report gives the alarms per
  second near a command change and elsewhere, so that the two sequences can be compared.
- Faults that show only while walking get 26 % less walking time to be injected into.
- All later stages would have to use the same sequence.

**Open.** 0.2 m/s was never run with this policy. The floor falls to 4.13 x 3.02 m if the single-turn step shows no sideways shift.
