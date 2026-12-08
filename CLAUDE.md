# Flapper wing fault detection — thesis (plan agreed 2026-12-07)

## Start of every session
1. Read `PROGRESS.md` (where we are, what is next).
2. Read `docs/plan/00_overview.md` once per session, and the recipe of the current milestone.

## Context
- Master's thesis: detect wing damage on a 4-wing flapping drone (Flapper Nimble+) from an
  onboard IMU (416 Hz, 6 channels) and microphone (16 kHz), streamed over WiFi from a custom PCB.
- **What is already known about the data:** `docs/KNOWN_FACTS.md`. Read it before planning anything.
- The old, vibecoded pipeline is quarantined in `legacy/` (tag `v0-vibecoded`). Read
  `legacy/LEGACY_AUDIT.md` before proposing anything that resembles the old code.
  Never modify anything in `legacy/`.
- A first rebuild (Oct–Nov 2026) is archived at tag `rewrite-v1-archive` (also branch `rewrite`).
  Its evidence can be read with `git show rewrite-v1-archive:<path>`. Only its gap-location code
  (`src/sync_checks.py`) is reused (overview §7).
- `data/raw/MIC/*.wav` + `data/raw/IMU/*.csv` are paired by base name; labels and campaigns are
  in `data/manifest.csv`. Treat `data/raw/` and `data/original/` as read-only: never write, crop,
  or rename files in them. Uncropped originals are on Google Drive.
- New recordings go in `data/campaign3/<flight_id>/`, read-only once backed up; their log is
  `data/campaign3_flights.csv`.
- Context guardrail: NEVER use file-read tools on raw `.csv`, `.wav`, `.bin` or `.npz` files.
  Inspect shapes, headers, sampling intervals and stats with inline Python snippets.

## Roadmap (tick a box only when the recipe's pass checks are met and Opus has reviewed)
Plan: hybrid. Old recordings are the development set; the new campaign gives the claim.
- [ ] M01 Loader, segments, windows, nuisance baselines (`docs/plan/M01_loader_windows.md`)
- [ ] M02 Firmware v2, receiver v2, bench test → DP1 (`M02_firmware_receiver.md`)
- [ ] M03 IMU spectral features (`M03_imu_features.md`)
- [ ] M04 Pilot evaluation, freeze → DP2, tag `pipeline-frozen-v1` (`M04_pilot_evaluation.md`)
- [ ] M05 Recording campaign, quality report (`M05_campaign_qc.md`, `recording_protocol.md`)
- [ ] M06 Confirmatory result, difference-in-differences → DP3 (`M06_confirmatory.md`)
- [ ] M07 Healthy-only detector (`M07_healthy_only.md`)
- [ ] M08 Audio features, fusion (`M08_audio_fusion.md`)
- [ ] M09 Severity, flight segment, detection delay (`M09_severity_segments.md`)

M05–M09 are short-form recipes: expand each into the full 11-section format (same as M01)
when its milestone is reached, using its fill-in rule, before any code is written for it.

## About me
- I must be able to defend every line and every number to my supervisor.
- I'm ~6/10 at code and stronger at math: say what an operation computes mathematically first,
  then the numpy/scipy idiom.
- If you're unsure, say so. Never invent numbers or cite unverified results.
- I have 1–5 hours a week. I write a one-page report every two weeks (overview §10).

## Who does what
- **I write all the code.** Claude does not write implementations of pipeline, firmware or
  receiver code unless I ask for a specific fix. Boilerplate marked as such in a recipe (plot
  formatting, file I/O) may be delegated when I say so.
- **Reviewer rules (Claude reviewing a milestone):**
  - Review my code against the milestone's recipe: its math, steps, pitfalls and reviewer
    checklist. The recipe and the repo are the only reference; don't assume earlier chats.
  - Run my tests and check every pass check. Report each as met or not met, with the output.
  - Help in this order: a question, then a hint, then the line where the problem is. Give a fix
    only if I ask for one.
  - Don't rewrite working code for style. Don't add features the recipe doesn't ask for.
  - If the recipe itself looks wrong, say so and propose a change to the recipe; don't
    silently deviate.
  - After a pass: tick the roadmap box, update `PROGRESS.md`, and remind me of the commit
    message in the recipe.

## Methodology rules (revised 2026-12-07; reasons in `docs/plan/00_overview.md` §8)
- **Two data sets, two roles.** The 23 old recordings are for development and a pilot result
  only. Claims come from campaign 3, analysed with the pipeline frozen at tag
  `pipeline-frozen-v1`. Changes after the tag go in `docs/DEVIATIONS.md` with a reason.
- **Quality gate first.** A new recording is analysed only after its counters and timestamps
  pass the M05 checks. Inclusion rules are written before the quality table is read.
- **The flight is the unit.** One feature vector, one label, one score per flight. Windows are
  an intermediate step and never cross a gap (segments).
- **Splits.** Never split a flight. Both flights of a block (same mounting, same battery) stay
  together. The wing set is the unit for the unseen-wings claim.
- **Zero data leakage.** Scalers, covariance estimates, thresholds and feature selection are
  computed strictly on training folds.
- **Metrics.** Per flight: ROC-AUC (leave-pair-out or leave-one-block-out), permutation p-value,
  PR-AUC, confusion matrix and false-positive rate. Never raw accuracy alone.
- **Nuisance baselines.** Every result table also shows predictors that see only recording
  order, battery, campaign, loss fraction and clip fraction. A result counts only if it clearly
  beats them.
- **No tuning.** Hyperparameters are fixed in the recipes. If one must change, it changes in
  the recipe first, with the reason, before the code.
- **Simple models first.** Deep learning only as an optional frozen pre-trained audio embedding.
- **Numbers.** Every number in a report is produced by committed code, or marked as a guess.

## Practical
- Run Python from the repo root with `.venv/bin/python`. Tests: `.venv/bin/python -m pytest -q`.
- Branch `rewrite-v2` is the fresh start; `main` stays untouched.
- Never commit WiFi credentials. The firmware is committed only after the credentials are moved
  to an untracked file (M02 step 8).
- Commit after each completed step with a concise message explaining what changed and why.
- `results/` is git-ignored; figures for reports are copied to `docs/reports/figures/`.
