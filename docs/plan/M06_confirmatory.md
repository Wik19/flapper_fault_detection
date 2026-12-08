# M06: confirmatory result on new data (short form)

Needs: M04 (tag `pipeline-frozen-v1`), M05. Time: about 5 h (**guess**). Ends at DP3.
Expand when the analysis set of M05 exists.

1. **Goal and why.** The thesis's main result: does the frozen pipeline detect damage on the
   new flights, and is the change caused by the damage?
2. **Ingredients.** `docs/campaign3/analysis_set.csv`, `load_flight`, the frozen code of M01,
   M03, M04, `FROZEN_PIPELINE.md` (feature set, primary scalar feature and its sign).
3. **The math.**
   - Flight features as in M03, on the windows of each flight's segments.
   - Difference-in-differences on the primary scalar feature s (overview §5.5), per damage step:
     Δ = (mean s of `T` after − before) − (mean s of `C` after − before), using the phases next
     to the step. Uncertainty: bootstrap over blocks, resampling within each of the four cells;
     permutation test that swaps the "before/after" tags of blocks within each set.
   - Leave-one-block-out AUC on `C` + `T` flights with the frozen model (fresh fit per fold).
     Permutation test: shuffle damage labels between blocks of `T`'s phases, keeping block structure.
   - Unseen wings: train on all `C` + `T` flights, score `N`, `O1`, `O2`; report per set.
   - Nuisance baselines: flight order, battery ID, voltage, loss %, clip fraction.
4. **Steps.** Features for all analysis-set flights; Δ per step with its interval; AUC table;
   unseen-wing strip plot; nuisance rows.
5. **Tests first.** Δ on synthetic data with a common drift and a known damage effect returns
   the effect; with drift only, returns 0 within noise. Leave-one-block-out never puts flights
   of one block on both sides.
6. **Expected.** Unknown. State the M04 pilot value next to it.
7. **Pass checks.** All numbers come from the tagged pipeline or are listed in
   `docs/DEVIATIONS.md`. DP3 rule (overview §6) applied as written.
8. **Pitfalls.** `C` and `T` are two different healthy sets: a classifier can learn "set T" in
   phases with damage. The healthy `T` flights of phase 1 and Δ guard against this; report how
   the classifier scores `T`(L0). Session 2 is another day: the link phase measures the day effect.
9. **Reviewer checklist.** No refitting of choices; block-wise splits; the direction of Δ was
   fixed before the data; nuisance baselines on the same flights.
10. **Quiz.** What does Δ remove that an AUC cannot? Why is the sham remount needed?
11. **Output.** `scripts/m06_confirmatory.py`, `results/m06/`. Commit: `M06: confirmatory
    detection result and difference-in-differences on campaign 3`.

**Fill-in rule.** The cells of Δ follow the phases actually flown. If fewer than 3 blocks per
cell exist, report Δ without an interval and say so.
