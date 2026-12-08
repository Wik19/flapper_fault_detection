# M01: loader, segments, windows, nuisance baselines

Data: the 23 old recordings. Time: about 5 h (**guess**). Needs: nothing.

## 1. Goal and why
- Turn each old recording into IMU windows that never contain a hidden gap.
- Put two numbers on record from committed code: how many windows survive, and how well the
  label can be predicted **without looking at the signals** (campaign, recording order).
- Everything later reads the window table made here. The nuisance numbers are the bar any
  pilot result has to beat (overview §5.4).

## 2. Ingredients
| File | Content |
|---|---|
| `data/manifest.csv` | 24 rows: `recording, label, damage, campaign, cropped, original_file, crop_start_s, crop_end_s, notes` |
| `data/raw/IMU/<recording>.csv` | columns `Packet_ID` (int64), `Rx_Time_Sec`, `Acc_X`, `Acc_Y`, `Acc_Z` (m/s²), `Gyro_X`, `Gyro_Y`, `Gyro_Z` (rad/s), all float64. Example `H1S2`: 23540 rows × 8. 20 rows per packet. Nominal 416 Hz. |
| `results/sync/gaps.csv` | 111 rows, one per stall event: `recording, stall_at_sample, stall_at_s, drop_at_sample, drop_at_s, n_stalls, stall_duration_s, lost_s`. Regenerated in step 1. |

- `Rx_Time_Sec` was overwritten in the 10 cropped files: don't use it here.
- Read the docstring of `hidden_gaps` in `src/sync_checks.py` (after step 1) for the exact
  meaning of `stall_at_sample` and `drop_at_sample`, and `docs/SYNC_CHECKS.md` §4.
- Libraries: numpy 2.4, pandas 3.0, scipy 1.17, matplotlib 3.10, pytest 9 (all in `.venv`).
- Never open the raw CSVs with a file viewer or file-read tool; use pandas.

## 3. The math
**Notation.** Recording r has N rows x[n] ∈ R⁶, n = 0 … N−1, at fs = 416 Hz.

**Lossy event.** An event e of `gaps.csv` is lossy if `lost_s` > 0.05 s. Its gap is located at
row d_e = `drop_at_sample`, to within ±1 packet = ±20 rows. If the event is a burst
(`n_stalls` > 1) only the last gap is located; the earlier ones lie somewhere after
s_e = `stall_at_sample`.

**Forbidden interval** of a lossy event, with margin m rows:

    single stall:  G_e = [d_e − m, d_e + m)
    burst:         G_e = [s_e − m, d_e + m)

clipped to [0, N). The pipeline uses m = 20. m = 0 is used once, to compare with October.

**Segments.** Merge overlapping forbidden intervals. The segments are the maximal intervals
[b_j, e_j) of [0, N) outside all of them. Inside a segment the samples are consecutive in time
(up to events that lost less than 0.05 s, see Pitfalls).

**Windows.** Length L = 1248 rows (3 s), hop H = 416 rows (1 s). In segment j the window starts are

    a = b_j + k·H,  k = 0 … K_j − 1,   K_j = floor((e_j − b_j − L) / H) + 1  if e_j − b_j ≥ L, else 0.

L and H are inherited from the legacy pipeline and are **not tuned**: 13 flights cannot support
tuning them. With a Hann taper, 3 s resolves lines about 2/3 Hz apart (`KNOWN_FACTS` §4).

**AUC of a single score** (Mann–Whitney form). For damaged scores s_i (n_D of them) and healthy
scores s_j (n_H):

    AUC = (1 / (n_D · n_H)) · Σ_i Σ_j [ 1(s_i > s_j) + ½ · 1(s_i = s_j) ]

It is the probability that a random damaged flight scores higher than a random healthy one.

**Hand values to reproduce.**
- Campaign-only, all 23 flights, score = 1 for campaign 1, 0 for campaign 2. Damaged: 8 ones,
  4 zeros. Healthy: 1 one, 10 zeros. Wins 8·10 = 80; ties 8·1 + 4·10 = 48.
  AUC = (80 + 24) / 132 = 0.788.
- Order-only, campaign 2, the 13 used flights, score = position in the session (order
  `H1S1`–`H1S7`, `Hole1S1`, `Hole1S2`, `Hole2S1`, `Hole2S2W12`, `H1S8`, `H1S9`, `H1S10`; from
  the archive's `docs/DECISIONS.md` D3). Each damaged flight beats 7 healthy and loses to 2:
  AUC = 28 / 36 = 0.778. With `H1S9` included: 28 / 40 = 0.700.

## 4. Steps
1. **Restore the gap code** (boilerplate).
   `git checkout rewrite-v1-archive -- src/sync_checks.py tests/test_sync_checks.py scripts/run_sync_checks.py docs/SYNC_CHECKS.md docs/figures/sync_hole2_full.png pyproject.toml`
   Then `.venv/bin/python -m pytest -q` (4 tests pass) and
   `.venv/bin/python scripts/run_sync_checks.py` (writes `results/sync/*.csv`).
2. **Add the recording order** to `data/manifest.csv`: a column `order_in_session`
   (campaign 2: 1–14 as listed above; campaign 1: leave empty unless the originals' timestamps
   give it). This is the only edit to the manifest.
3. **`load_imu(recording) -> (x, packet_id)`** in `src/loading.py`.
   - `pandas.read_csv(path, usecols=[...])`, then `.to_numpy()`.
   - Column order fixed: `Acc_X, Acc_Y, Acc_Z, Gyro_X, Gyro_Y, Gyro_Z`.
   - Shapes: x (N, 6) float64, packet_id (N,) int64.
4. **`forbidden_intervals(gaps, n_rows, margin=20, min_lost_s=0.05) -> ndarray (E, 2)`** in
   `src/windows.py`. `gaps` is the sub-table of one recording. Apply the two formulas, clip with
   `numpy.clip`. Shape: (number of lossy events, 2), int.
5. **`segments(n_rows, forbidden) -> ndarray (J, 2)`**. Sort by start, sweep once to merge
   overlapping or touching intervals, return the complement. Drop empty segments.
6. **`window_starts(segs, length=1248, hop=416) -> (starts, segment_index)`**. For each segment,
   `numpy.arange(b, e − length + 1, hop)`. Shapes: both (K,), int.
7. **Window table** (`scripts/m01_window_table.py`). Loop over the 23 usable recordings; one row
   per window: `recording, label, campaign, segment, start`. Save `results/m01/windows.csv`.
8. **Summary per recording** → `results/m01/window_summary.csv`: N, duration N/416, number of
   lossy events, windows with no gap handling (one segment [0, N)), windows with m = 0, windows
   with m = 20, `used` (overview §5.7; keep the three excluded names in one constant, with the
   reference to `KNOWN_FACTS` §3.3).
9. **`auc(scores_damaged, scores_healthy) -> float`** in `src/nuisance.py`: the double sum above,
   with `numpy.subtract.outer` to get the (n_D, n_H) matrix of differences.
10. **Nuisance table** → `results/m01/nuisance_auc.csv`, per flight:
    - campaign-only (all 23);
    - order-only (campaign 2; 13 used flights and all 14);
    - loss fraction (Σ `lost_s` / duration), on the 20 used flights and inside campaign 2;
    - clip fraction (share of rows with |Acc_X| ≥ 156.8), same two groups.
    For the last two, report the AUC and also 1 − AUC: the direction is not known in advance.
11. **Figure** (boilerplate): one recording, `Acc_Z` against row index, forbidden intervals
    shaded, window starts as ticks → `results/m01/segments_<recording>.png`.

## 5. Tests to write first (`tests/test_windows.py`, `tests/test_nuisance.py`)
Synthetic, answers known by hand:
- `segments(100, [[30, 40]])` → `[[0, 30], [40, 100]]`.
- `segments(100, [[10, 20], [15, 25]])` → `[[0, 10], [25, 100]]` (merged).
- `segments(100, [[0, 5], [95, 100]])` → `[[5, 95]]`; `segments(100, [])` → `[[0, 100]]`.
- `window_starts([[0, 1248]])` → `[0]`; `[[0, 1247]]` → none; `[[0, 1664]]` → `[0, 416]`;
  `[[100, 2180]]` → `[100, 516, 932]`.
- Property: for 100 random sets of forbidden intervals (fixed seed), no window overlaps any
  forbidden interval, and every window lies inside [0, N).
- `forbidden_intervals`: a single stall at d = 500 with m = 20 → `[480, 520)`; a burst with
  s = 300, d = 900 → `[280, 920)`; an event with `lost_s` = 0.03 → nothing.
- `auc([3, 4], [1, 2])` = 1; `auc([1], [1])` = 0.5; `auc([1, 2], [3, 4])` = 0.
- The campaign-only arrays above give 104/132.
- `auc` agrees with `sklearn.metrics.roc_auc_score` on 50 random draws with ties.

Real data:
- Every recording loads with 6 finite columns; `Packet_ID` never decreases.
- For every row of `gaps.csv`: 0 ≤ `stall_at_sample` ≤ `drop_at_sample` < N of that recording.
  If this fails for cropped files, the table is indexed on the originals: stop and read
  `scripts/run_sync_checks.py`.

## 6. Expected result
- 23 usable recordings, about 17.5 min of IMU in total (`KNOWN_FACTS` §2).
- With m = 0, about 21 % of all windows contain a gap; by group about 30 % (campaign 1 healthy),
  22 % (campaign 1 damaged), 22 % (campaign 2 healthy), 15 % (campaign 2 damaged)
  (`KNOWN_FACTS` §3.2). October counted about 992 windows in total and about 787 without a gap;
  those counts were estimates, so small differences are expected.
- Campaign-only AUC per flight = 0.788 exactly. Order-only = 0.778 (13 flights), 0.700 (14).
- **Unknown until measured:** windows left with m = 20; the loss-fraction and clip-fraction AUCs.
- Something is wrong if: a recording has zero windows (check its segments by hand), the m = 0
  share is far from 21 %, or the window count with no gap handling differs from
  floor((N − 1248)/416) + 1.

## 7. Pass checks
- [ ] All tests pass, including the 4 restored sync tests.
- [ ] Campaign-only AUC = 104/132 and order-only AUC = 28/36 from the script, not by hand.
- [ ] m = 0 gap shares within 2 percentage points of `KNOWN_FACTS` §3.2 for the total and for
      each of the 4 groups, or the difference is explained in writing.
- [ ] `window_summary.csv` has 23 rows and a `used` column with exactly 20 True.
- [ ] `KNOWN_FACTS` §3.1 is updated: the numbers now come from committed code.

## 8. Pitfalls
- **Events below 0.05 s are ignored** (38 of the 111). Each still shifts the signal by up to 21
  samples inside a window. Say so in the thesis; M04 can test whether dropping those windows
  changes anything.
- **Row index is not time** across a gap. Never compute a time axis as n/416 over a whole
  recording; only inside a segment.
- **Cropped files:** `Rx_Time_Sec` is fake there. The gap table already accounts for the crop.
- **Short recordings:** `hole1_failure_cropped` is 8.5 s; it may yield very few windows.
- **Gap share differs by group** (15–30 %): this is why the loss fraction is a nuisance baseline.
- **Do not look at signals by label here.** M01 is about structure, not about damage.

## 9. Reviewer checklist
- The margin, L, H and the 0.05 s threshold are named constants, not numbers scattered in code.
- `segments` merges touching intervals and handles forbidden intervals at both ends.
- No window crosses a segment boundary (the property test exists and is not weakened).
- `auc` counts ties as ½ and is tested against the two hand values.
- The exclusion list is a constant with its source, and is not derived from labels or results.
- Nothing writes into `data/raw/`, `data/original/` or `legacy/`.
- The restored files are byte-identical to the archive (`git diff rewrite-v1-archive -- src/sync_checks.py` is empty).

## 10. Quiz
1. *Why not just delete the windows that contain a gap, as October planned?* It is the same
   thing. Segments make the rule explicit and work unchanged on new data, where counter jumps
   give the segments exactly.
2. *Why is a campaign-only AUC of 0.79 a problem for the legacy 0.93?* A model can reach 0.79
   by recognising the day, with no information about wings. Part of 0.93 may be that.
3. *Why a margin of 20 rows?* The gap is located to within one packet, and a packet is 20 samples.

## 11. Output and commit
- Code: `src/loading.py`, `src/windows.py`, `src/nuisance.py`, `scripts/m01_window_table.py`,
  tests. Restored: the six archive files. Edited: `data/manifest.csv`, `docs/KNOWN_FACTS.md` §3.1.
- Results (git-ignored): `results/m01/`. Report figure copied to `docs/reports/figures/`.
- Commit: `M01: gap-free windows and nuisance baselines from committed code`
