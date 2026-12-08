# Thesis plan: overview (written 2026-12-07)

Read this file first. Each milestone has its own recipe, `docs/plan/Mnn_<name>.md`. The cage
checklist is `docs/plan/recording_protocol.md`. Facts about the data are in `docs/KNOWN_FACTS.md`.

Every number here is one of three things: taken from `docs/KNOWN_FACTS.md`, computed here with
its formula, or marked **guess** / **unknown until measured**.

## 1. Question and claim

**Question.** Can damage to a wing pair of a Flapper Nimble+ be detected from the onboard IMU
(and microphone) during flight?

**Claim the thesis aims for** (needs the new campaign, section 4):
1. *Causal:* damaging a wing pair changes a pre-chosen flight score, beyond what time, battery,
   remounting and wing-set differences explain (difference-in-differences, section 5.5).
2. *Unseen flights:* a detector trained on some flights detects damage on other flights of the
   same wing sets.
3. *Unseen wings (small case study):* the same detector, applied to wing sets it never saw.

**What the 23 existing recordings can support** (pilot only): inside campaign 2, flights with
holed wings differ from healthy flights of that day. They cannot show the cause: the four
damaged flights form one consecutive block (flights 8–11 of 14), so anything that drifts with
time separates them too. A predictor that knows only the recording order already reaches
AUC 28/36 = 0.78 on the 13 flights used (each of 4 damaged flights comes after 7 of the 9
healthy ones: 4 × 7 = 28 correctly ordered pairs out of 4 × 9 = 36).

## 2. The chosen plan: hybrid

| Plan | What | Verdict |
|---|---|---|
| A | Existing 23 recordings only | Fallback if no recording is possible. Ends as a pilot with caveats. |
| B | New campaign only | Rejected: the code would first run on the data it is judged on (legacy flaw 7.2-3). |
| **Hybrid** | Old data = development set, new data = confirmation | **Chosen.** |

How the hybrid works:
- The whole pipeline is built and debugged on the old recordings (M01, M03, M04).
- Every choice (window, features, model, regularisation) is fixed there, written to
  `docs/plan/FROZEN_PIPELINE.md`, and the repo is tagged `pipeline-frozen-v1`.
- Only then is the pipeline run on the new campaign (M06 onwards). Anything changed after the
  tag goes in `docs/DEVIATIONS.md` with the reason.
- If no new recording is possible, M01–M04 plus M07 and M08 on old data are Plan A.

## 3. Time budget

- 1–5 h per week for about 18–20 weeks: 20–100 h, about 55 h at 3 h/week.
- One milestone per two-week block, with something to show at the end of each block.
- Hours per milestone (**guesses**): M01 5, M02 10, M03 5, M04 6, M05 8, M06 5, M07 4, M08 6,
  M09 5. Total 54.
- Nine blocks fill 18 weeks with no slack. Cut order if time runs short: M09, then M08.
  At 1 h/week the plan does not fit; the minimum thesis is M01–M06.

## 4. New campaign design (details: `recording_protocol.md`)

- **Unit of damage: a wing pair.** A pair or a whole set can be swapped, not one wing. Every
  pair gets a written ID.
- **Sets:**
  - `C`: control set, never damaged.
  - `T`: test set, damaged in steps: L0 intact, L1 one hole, L2 more damage.
  - `O1`, `O2`: the two old damaged sets. `N`: any newly bought intact pair. These are flown
    only as unseen wings.
- **Block:** mount a set, fly 2 scripted flights on one battery, dismount. Blocks alternate
  between `C` and `T` in a random order printed before the session.
- **Sham remount:** when `T` is taken off to be damaged, `C` is taken off and put back too.
- **Flights:** scripted with OptiTrack (hover, a fixed figure, hover). Same script every flight.
  An aborted flight is logged and flown again, never cropped.
- **Size (target):** about 48 flights in 2 sessions, about 26 healthy and 22 damaged. Exact
  numbers depend on the supervisor's answers (section 9).
- **Precision this buys:** with 20 healthy and 20 damaged flights and a true AUC A = 0.85, the
  Hanley–McNeil (1982) standard error is
  SE² = [A(1−A) + (n−1)(Q1−A²) + (n−1)(Q2−A²)] / n², with Q1 = A/(2−A) = 0.739,
  Q2 = 2A²/(1+A) = 0.781, n = 20: SE = 0.062, so a 95 % interval of about ±0.12. It assumes
  independent flights. Flights of the same set are not independent, so the real interval is wider.

## 5. Evaluation protocol

### 5.1 Units
- The **flight** is the unit of analysis: one feature vector, one label, one score per flight.
- Windows are an intermediate step. A flight's vector is the median of its window features.
- No classifier is trained on windows, so there is no window-level pseudo-replication.

### 5.2 Splits
| Data | Split | Claim |
|---|---|---|
| Old, campaign 2 | leave-pair-out (one healthy + one damaged flight held out) | pilot |
| New | leave-one-block-out (both flights of a block held out together) | unseen flights |
| New | train on `C` + `T`, test on `N` + `O1` + `O2` | unseen wings |

### 5.3 Metrics (per flight)
- ROC-AUC (leave-pair-out estimate, Airola et al. 2011; **verify the reference before citing**).
- Permutation p-value: exact on old data (715 labelings), by block on new data.
- PR-AUC, confusion matrix and false-positive rate at a threshold set on training folds only.
- Never accuracy alone.

### 5.4 Nuisance baselines (always in the same table as the result)
Predictors that see only one nuisance variable: recording order, battery, campaign, fraction of
data lost, fraction of clipped samples. A result counts only if it clearly beats all of them.

### 5.5 Difference-in-differences (new data only)
For a pre-chosen flight score s (named in `FROZEN_PIPELINE.md` before the campaign):

    Δ = (mean s of T after damage − mean s of T before) − (mean s of C after − mean s of C before)

Time drift, battery ageing and day effects appear in both brackets and cancel. Remounting cancels
because of the sham remount. What is left in Δ is the effect of the damage.

### 5.6 Leakage rules
- Scalers, covariance estimates and thresholds are fitted on training folds only.
- Hyperparameters are fixed in the recipes; none is tuned on the data it is evaluated on.
- Old data may be explored freely: that is its role. New data may not be opened for analysis
  before the freeze tag exists (quality checks in M05 are label-blind and allowed).

### 5.7 Which old recordings are used (rule fixed 2026-12-07, before any result)
A recording is used only if its audio–IMU offset was measurable in the October sync check
(`docs/KNOWN_FACTS.md` §3.3). The criterion is label-blind and already existed. It removes
`H1S9`, `hole1_loss_of_control_cropped` and `hole1_loss_of_control2_cropped`, leaving 20
recordings (10 healthy, 10 damaged); in campaign 2, 13 (9 healthy, 4 damaged). Results on all 23
are reported once as a sensitivity check.

### 5.8 Approaches compared
| Axis | Options | Milestone |
|---|---|---|
| Sensor | IMU, audio, both (average of the two flight scores) | M06, M08 |
| Framing | two-class logistic regression, healthy-only Mahalanobis distance | M06, M07 |
| Flight segment | hover, manoeuvre, whole flight | M09 |
| Damage level | L1, L2, old damaged sets | M09 |

## 6. Milestone map

| # | Milestone | Data | Needs | Shows | Recipe |
|---|---|---|---|---|---|
| M01 | Loader, segments, windows, nuisance baselines | old | – | window table, campaign-only AUC | full |
| M02 | Firmware v2, receiver v2, bench test | bench | lab access | loss and sync numbers | full |
| M03 | IMU spectral features | old | M01 | spectrum figure, feature table | full |
| M04 | Pilot evaluation, freeze | old | M03 | pilot table, tag | full |
| M05 | Recording campaign, quality report | new | M02, DP0, DP1 | per-flight quality table | short |
| M06 | Confirmatory result, difference-in-differences | new | M04, M05 | main result | short |
| M07 | Healthy-only detector | new | M06 | comparison table | short |
| M08 | Audio features, fusion | new | M06 | comparison table | short |
| M09 | Severity, flight segment, detection delay | new | M06 | dose–response figure | short |

Two tracks run independently until M06: analysis (M01 → M03 → M04) and hardware (M02 → M05).
Order them around lab access. Suggested: M01, M03, M02, M04, M05, M06, M07, M08, M09.

### Decision points
| DP | When | Rule |
|---|---|---|
| DP0 | by the end of M01 | Supervisor answers section 9 (questions 1, 2 and 6 first, with report R01; the rest before M02's lab part). No recording possible → Plan A. |
| DP1 | after M02 | Bench test passes (M02 §7) → record with firmware v2. Fails → record with the old firmware and the new design; gaps are then located as in `docs/SYNC_CHECKS.md`. |
| DP2 | after M04 | Never stops the campaign. Fixes the frozen feature set. If no feature set beats the order-only baseline, the L1 damage is made larger. |
| DP3 | after M06 | Δ and leave-one-block-out AUC clearly above the nuisance baselines → M07–M09 as written. Otherwise M07–M09 ask at which damage level detection starts. |

## 7. Reuse decisions
- **Gap location on old data** reuses `src/sync_checks.py` from the first rebuild (tag
  `rewrite-v1-archive`), with its tests and `docs/SYNC_CHECKS.md`. It is validated, documented,
  and rewriting it would cost about a fifth of the budget for data that is now only the pilot.
- Nothing else from the first rebuild or from `legacy/` is reused.

## 8. Changes to the methodology rules in CLAUDE.md, with reasons
1. **"Synchronization first" → "quality gate first".** New recordings carry source counters and
   one shared clock, so each must pass counter and timestamp checks before any feature is
   computed. Sample-level audio–IMU alignment is no longer a prerequisite: the two sensors are
   fused on flight scores, which need no alignment.
2. **Split unit.** Still "never split a recording". Added: both flights of a block stay together
   (same mounting, same battery), and the wing set is the unit for the unseen-wings claim. Wing
   IDs are now logged, so the October "when wing IDs are mapped" clause becomes concrete.
3. **Metrics.** The flight is the primary unit. The new campaign is balanced by design, so
   PR-AUC stays but is no longer the headline; permutation tests and nuisance baselines are
   added because the sample is small and confounds were the main failure of the old data.
4. **Campaign confound.** "Validate across campaigns and within campaign 2" is replaced by
   "old data is development only; claims come from new data with a frozen pipeline". The old
   campaigns cannot be de-confounded by any validation scheme.
5. **Hyperparameters.** Strengthened: fixed in the recipes and frozen by a git tag.
6. **Baselines before deep learning.** Kept. Deep learning is limited to an optional frozen
   pre-trained audio embedding (M08), because 50 flights cannot train a network.

## 9. DP0: questions for the supervisor
M01, M03 and M04 need none of these answers. Questions 1, 2 and 6 go with the first two-week
report (end of M01), because the campaign needs lead time. The others can wait until before
M02's lab part, or be asked in person.
1. Can we record again? From when, and how many sessions?
2. How many intact wing pairs are there, left and right? Can we damage one whole set (`T`)?
   Cost and delivery time of new pairs?
3. Do both old damaged sets still exist, and can they be flown?
4. How long does a wing swap take, and does the drone need re-trimming afterwards?
5. How long does a battery take to charge? Do 4 batteries give two 1-minute flights each?
6. Can OptiTrack fly a fixed script (hover, figure, hover) repeatably? Which control software?
7. Can that software log pose, setpoints and battery voltage with timestamps?
8. Is a clamped bench run possible (body fixed, wings flapping at fixed throttle)?
9. Are loss limits of 1 % (bench) and a tap-test spread of 10 ms acceptable as go/no-go (M02 §7)?

## 10. Two-week report
One file per block, `docs/reports/Rnn_YYYY-MM-DD.md`, at most one page:
1. What was done (milestone, hours spent).
2. The figure or table.
3. What it means for the question in section 1.
4. What is next, and any decision needed from the supervisor.
Figures for reports are copied from `results/` (git-ignored) to `docs/reports/figures/`.

### Literature track (added 2026-12-08)
About 1 h per block, in a separate Opus 5.5 session. Each topic is read just before the milestone
that uses it, so the recipe's choices can cite a source.
- Every paper is checked to exist (DOI or arXiv) before it is cited.
- Notes go in `literature/README.md`, in its existing format: what it does, the numbers worth
  remembering, what it means for us. BibTeX goes in `literature/references.bib`.

| Block | Before | Topic | Feeds |
|---|---|---|---|
| L1 | M01 | Evaluation pitfalls with little data: leakage, grouped CV, confounds | methods chapter, nuisance baselines |
| L2 | M03 | Damage detection on drones from IMU vibration; flapping-wing aerodynamics and wingbeat frequency | related work, M03 hypothesis |
| L3 | M04 | Permutation tests, AUC confidence intervals, difference-in-differences | evaluation chapter |
| L4 | M05 | Experiment design: blocking, randomisation | recording protocol |
| L5 | M07–M08 | Anomaly detection, audio-based fault detection, sensor fusion | related work (extends the 3 supervisor papers) |

## 11. Not verified yet
- LSM6DS3TR-C filtering above 208 Hz at the current register settings (M02 step 1).
- Whether `esp_timer_get_time()` may be called inside the IMU interrupt handler (M02 step 3).
- Whether the flight controller can log battery voltage and setpoints (section 9, question 7).
- That lower wing lift raises the flapping frequency: a hypothesis (M03), not a fact.
- Session length: **guess** of 2–3 h for 24 flights.

## 12. Glossary
- **Flight / recording:** one take-off to landing, about 1 minute, one CSV + one WAV (old) or one
  folder (new).
- **Window:** 3 s of IMU data (1248 samples at 416 Hz), hop 1 s.
- **Segment:** a stretch of a recording with no located gap inside. Windows never cross segments.
- **Wing pair / set:** a pair is the two wings of one side; a set is both pairs.
- **Block:** one mounting of one set with one battery, 2 flights.
- **Sham remount:** taking the control set off and on without changing it.
- **Nuisance baseline:** a predictor that sees one variable unrelated to wing condition.
- **AUC:** probability that a random damaged flight scores higher than a random healthy one.
- **Leave-pair-out:** hold out one healthy and one damaged flight, train on the rest, check that
  the damaged one scores higher; repeat for every pair.
- **Difference-in-differences (Δ):** section 5.5.
- **Pilot / confirmatory:** results on old data / on new data with the frozen pipeline.
- **f0:** wingbeat (flapping) frequency, near 13–14 Hz in the old flights.
- **Frozen pipeline:** the choices listed in `FROZEN_PIPELINE.md` at tag `pipeline-frozen-v1`.
