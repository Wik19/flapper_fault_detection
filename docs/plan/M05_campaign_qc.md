# M05: recording campaign and quality report (short form)

Needs: M02, DP0, DP1. Time: about 8 h, mostly at the cage (**guess**).
Expand into a full recipe when DP0 and DP1 are answered.

1. **Goal and why.** Record campaign 3 as designed and prove, per flight and without looking
   at labels, that the data is complete and timed. M06–M09 use only flights that pass.
2. **Ingredients.** `recording_protocol.md`; `tools/receiver.py`; per flight
   `data/campaign3/<flight_id>/` (`stream.bin`, `imu.npz`, `audio.wav`, `audio_blocks.csv`,
   `loss_report.json`); `data/campaign3_flights.csv`.
3. **The math.** From M02 §3: missing and hidden samples, fitted rates, tap offsets δ.
   Segments = stretches between counter jumps (exact, no ±20-row margin needed).
   Hover and figure parts are cut by time from take-off; take-off is the first time the
   accelerometer magnitude's 0.5-s standard deviation exceeds a threshold fixed on the first
   block (label-blind).
4. **Steps.** Record (protocol). `convert` every flight. `load_flight(flight_id)` returning the
   same (N, 6) float array, units and channel order as `load_imu` of M01, plus a segment table.
   Quality table, one row per flight: duration, loss % per stream, kicks, number of segments,
   windows available, tap offset median and spread, IMU clip fraction, `status`.
5. **Tests first.** `load_flight` on a synthetic `stream.bin` gives the right units and channel
   order; a counter jump produces two segments; unit conversion matches the old CSV scale
   factors on hand-made integers.
6. **Expected.** Unknown until measured. Compare loss with the bench run.
7. **Pass checks.** Every `ok` flight has a quality row; flights enter the analysis set by a
   rule written **before** the table is read: `status = ok`, loss ≤ 5 %, at least 20 windows,
   tap spread ≤ 10 ms (limits are proposals; fix them at expansion time). The table of
   included/excluded flights is committed before M06 starts.
8. **Pitfalls.** No feature, spectrum or plot by label in this milestone. Block order as
   printed. Back up before converting.
9. **Reviewer checklist.** Inclusion rule committed before the quality table (check commit
   order). `load_flight` output matches `load_imu` conventions. Raw campaign files unmodified.
10. **Quiz.** Why exclude by rule and not by inspection? Why keep aborted flights on disk?
11. **Output.** `src/loading.py` (extended), `scripts/m05_quality.py`, `results/m05/quality.csv`,
    `docs/campaign3/analysis_set.csv`. Commit: `M05: campaign 3 recorded; quality table and analysis set`.

**Fill-in rule.** Block counts and sets come from DP0. If DP1 chose v1 firmware: segments come
from `hidden_gaps` (`docs/SYNC_CHECKS.md`) with the M01 margin, and the tap test is skipped.
