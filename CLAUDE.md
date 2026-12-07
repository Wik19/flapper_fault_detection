# Flapper wing fault detection — thesis (fresh start, 2026-12-07)

## Context
- Master's thesis: detect wing damage on a 4-wing flapping drone (Flapper Nimble+) from an
  onboard IMU (416 Hz, 6 channels) and microphone (16 kHz), streamed over WiFi from a custom PCB.
- **What is already known about the data:** `docs/KNOWN_FACTS.md`. Read it before planning anything.
- The old, vibecoded pipeline is quarantined in `legacy/` (tag `v0-vibecoded`). Read
  `legacy/LEGACY_AUDIT.md` before proposing anything that resembles the old code.
  Never modify anything in `legacy/`.
- A first rebuild (Oct–Nov 2026) is archived at tag `rewrite-v1-archive` (also branch `rewrite`).
  Its evidence can be read with `git show rewrite-v1-archive:<path>`, but its plan is not binding.
- `data/raw/MIC/*.wav` + `data/raw/IMU/*.csv` are paired by base name; labels and campaigns are
  in `data/manifest.csv`. Treat `data/raw/` and `data/original/` as read-only: never write, crop,
  or rename files in them. Uncropped originals are on Google Drive.
- Context guardrail: NEVER use file-read tools on raw `.csv` or `.wav` files. Inspect shapes,
  headers, sampling intervals and stats with inline Python snippets.

## Status
The plan is being redone from scratch. Until a new plan is agreed and written here, don't write
pipeline code.

## About me
- I must be able to defend every line and every number to my supervisor.
- I'm ~6/10 at code and stronger at math: say what an operation computes mathematically first,
  then the numpy/scipy idiom.
- If you're unsure, say so. Never invent numbers or cite unverified results.

## Methodology rules (from October; revisit with the new plan if you disagree)
- Synchronization first: verify packet continuity, sample interval regularity, and IMU-audio
  time alignment before running preprocessing.
- The recording is the split unit: all windows of a recording belong to the same fold.
  When wing IDs are mapped, split by wing/drone instance to test out-of-sample generalization.
- Zero data leakage: scalers, imputers, normalisation statistics, and feature selection must be
  computed strictly on training folds.
- Metrics: fault detection is imbalanced. Report PR-AUC, per-class F1, false positive rate and
  confusion matrices, per window and per recording. Never report raw accuracy alone.
- Campaign confound: validate across campaigns and within campaign 2 separately.
- Fix hyperparameters before testing; if tuning, use nested CV with explicit seed control.
- Simple baselines (time/spectral features) come before deep learning.

## Practical
- Run Python from the repo root with `.venv/bin/python`.
- Branch `rewrite-v2` is the fresh start; `main` stays untouched.
- Never commit `microcontroller-firmware/` as it is: it contains plaintext WiFi credentials.
- Commit after each completed step with a concise message explaining what changed and why.
