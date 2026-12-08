# M04: pilot evaluation on old data, then freeze

Data: campaign 2 of the old recordings. Time: about 6 h (**guess**). Needs: M03. Ends at DP2.

## 1. Goal and why
- Build the evaluation harness that every later result goes through: leave-pair-out AUC, exact
  permutation test, nuisance baselines in the same table.
- Get the **pilot** answer: inside campaign 2, do the M03 features separate holed-wing flights
  from healthy flights better than recording order does?
- Fix every pipeline choice and tag the repo. From then on the new data can be analysed without
  tuning on it.
- This result is never the thesis claim (overview §1): the 4 damaged flights are one consecutive
  block in time.

## 2. Ingredients
- `results/m03/flight_features.csv`: 23 rows, 25 features, plus `recording`.
- `results/m01/window_summary.csv`: `label`, `campaign`, `used`.
- `results/m01/nuisance_auc.csv`: the baselines.
- Analysis set: campaign 2 and `used` → n = 13 flights, 9 healthy (y = 0), 4 damaged (y = 1).
- Feature sets F1 (1 feature), F2 (18), F3 (25) from M03 §3.
- Libraries: numpy, pandas, scikit-learn 1.8, itertools, matplotlib.

## 3. The math
**Model.** For a flight with feature vector φ ∈ R^p:
- standardise with the **training** flights' mean μ and standard deviation σ: z = (φ − μ)/σ;
- logistic regression: P(y = 1 | z) = 1 / (1 + e^(−s)), with score s = wᵀz + b;
- w, b minimise  Σ_i c_{y_i} · log(1 + e^(−ỹ_i s_i)) + (1/(2C)) · ‖w‖²,  ỹ = ±1;
- C = 1 (fixed, not tuned); class weights c_y = n / (2 n_y), so both classes weigh the same.

With p up to 25 and 11 training flights the penalty ‖w‖² is what makes the problem well posed.

**Leave-pair-out AUC** (Airola et al. 2011; verify the reference before citing). For every pair
(i damaged, j healthy), train on the other n − 2 flights and score both:

    AUC_LPO = (1 / (n_D n_H)) · Σ_i Σ_j [ 1(s_i > s_j) + ½ · 1(s_i = s_j) ]

Here n_D · n_H = 36 pairs, so the AUC moves in steps of 1/36 = 0.028. Why not leave-one-out
with pooled scores: each held-out score comes from a different model, and pooling them biases
the AUC; leave-pair-out compares two scores from the same model.

**Exact permutation test.** There are C(13, 4) = 715 ways to choose which 4 flights are called
damaged. Compute AUC_LPO for each. The p-value is

    p = #{labelings with AUC_LPO ≥ observed} / 715.

The true labeling is one of the 715, so p ≥ 1/715 = 0.0014. Three feature sets are tested:
compare p with 0.05/3 (Bonferroni).

**What the test does and does not say.** It rejects "the labels are unrelated to the features".
It does not reject "the features follow time": the true labeling is a consecutive block, and
most of the 715 labelings are not. Hence the order-only baseline in the same table.

**Primary scalar feature** (for the difference-in-differences in M06). For each of the 25
features, the standardised difference between classes on the 13 flights:

    d = (mean_damaged − mean_healthy) / s_pooled,
    s_pooled² = ((n_D − 1) s_D² + (n_H − 1) s_H²) / (n_D + n_H − 2).

The feature with the largest |d| and its sign are written down. Choosing it among 25 on 13
flights is optimistic; that is acceptable only because it is then tested on new data.

## 4. Steps
1. **`make_model()`** in `src/evaluation.py`:
   `make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced',
   max_iter=1000))`. A fresh pipeline per fit, so the scaler never sees held-out flights.
2. **`lpo_auc(X, y, make_model) -> float`**. Loop over `itertools.product(damaged_idx,
   healthy_idx)`; `numpy.delete` the two rows; `fit`; `decision_function` on the two held-out
   rows; accumulate 1, ½ or 0. Shapes: X (n, p), y (n,) → scalar.
3. **`exact_permutation_p(X, y, make_model) -> (auc_obs, p, null)`**. Loop over
   `itertools.combinations(range(n), n_D)`; build the label vector; call `lpo_auc`. `null` has
   shape (715,). Runtime: 715 × 36 fits per feature set, about a minute (**guess**).
4. **Pilot table** (`scripts/m04_pilot.py`) → `results/m04/pilot_table.csv`. Rows: F1, F2, F3,
   then the nuisance baselines of M01 restricted to the same 13 flights. Columns: number of
   features, AUC, p (models only).
5. **Per-flight scores for display.** Leave-one-flight-out: train on 12, score the 13th.
   Strip plot of the 13 scores, coloured by label, ordered by `order_in_session`. Confusion matrix
   at s > 0. Marked "display only" in the report (pooled scores, see §3).
6. **Campaign 1 as a description.** Train on the 13 flights, score the used campaign-1 flights
   (1 healthy, 6 damaged). Strip plot only: with one healthy flight no AUC is reported.
7. **Sensitivity.** Repeat step 4 with all 14 campaign-2 flights (`H1S9` included).
8. **Primary scalar feature:** table of d for the 25 features → `results/m04/effect_sizes.csv`.
9. **Freeze** (rule in §7), write `docs/plan/FROZEN_PIPELINE.md`, tag `pipeline-frozen-v1`.

## 5. Tests to write first (`tests/test_evaluation.py`)
Synthetic, answers known by hand (one feature):
- Damaged [3, 4], healthy [1, 2] → AUC_LPO = 1. (Each model is trained on one damaged and one
  healthy value with damaged > healthy, so w > 0.)
- Damaged [1, 4], healthy [2, 3] → AUC_LPO = 0. (Check all four pairs by hand: the two training
  points always point the wrong way.) This shows the estimate can fall below 0.5 on tiny data.
- Two well-separated Gaussian classes (means ±5, variance 1, 9 + 4 points, 5 features) → 1.
- Pure noise, 9 + 4 points, 5 features, 200 random data sets (fixed seed): mean AUC_LPO within
  0.50 ± 0.03.
- Permutation: with 3 healthy and 2 damaged, exactly C(5, 2) = 10 labelings are visited, the
  observed one among them, and p is a multiple of 0.1.
- Leakage: after fitting on rows `train`, the scaler's `mean_` equals `X[train].mean(axis=0)`
  and differs from `X.mean(axis=0)`.
- A feature equal to the label plus tiny noise gives AUC 1 and p = 1/715 on 13 flights.

Real data:
- The script uses exactly 13 flights, 9 + 4, and prints their names.
- The order-only AUC in the table equals 28/36.

## 6. Expected result
- **Unknown until measured:** all three AUCs and p-values. Do not expect any particular value.
- For orientation only: the legacy CNN reached window-level AUC 1.00 on a fold with two
  campaign-2 damaged recordings (`LEGACY_AUDIT` §7.2-1), so a high AUC here would not be
  surprising, and would not prove damage detection either.
- Something is wrong if: AUC = 1.000 for F1 alone with p = 1/715 (check that the label or the
  order did not slip into the features), the null distribution is not centred near 0.5, or the
  results change when the rows of X are shuffled together with y.

## 7. Pass checks and the freeze rule (DP2)
- [ ] All tests pass.
- [ ] `pilot_table.csv` holds F1–F3 and all nuisance baselines on the same 13 flights.
- [ ] The report states the result in one sentence that includes the order-only baseline.
- [ ] **Freeze rule, applied mechanically:**
  - frozen feature set = the one with the highest AUC_LPO; if two are within 1/36, the smaller;
  - if no set has both p < 0.05/3 and AUC above the order-only 0.78: freeze F3, and make the
    L1 damage in the campaign larger (`recording_protocol.md` §4);
  - primary scalar feature = largest |d| in step 8, with its sign.
- [ ] `FROZEN_PIPELINE.md` lists: L, H, margin, the 0.05 s threshold, the feature definitions
      (by reference to M03), the frozen set, the model and C, the primary scalar feature, the
      commit hash. Tag `pipeline-frozen-v1` exists.

## 8. Pitfalls
- **Time block:** the damaged flights are flights 8–11. Any drift (battery, temperature,
  loosening mount) can produce a high AUC. Never write "detects damage" for this result.
- **Wing swap:** `H1S8`–`H1S10` probably used different wings from `H1S1`–`H1S7`, unlogged.
- **13 flights, up to 25 features:** the model can separate anything in-sample. Only held-out
  scores count; never report training accuracy.
- **Three feature sets + sensitivity runs** are multiple looks at the same 13 flights. Report
  all of them, not the best.
- **No tuning of C, L, H, bands.** If you feel the need, write the idea in the report as future
  work; changing them after seeing this table breaks the freeze logic.
- **Gap share and clip share differ by class:** check their rows in the table before believing
  a feature result.

## 9. Reviewer checklist
- The scaler is inside the pipeline and a new pipeline is created for every fit.
- `lpo_auc` holds out exactly one damaged and one healthy flight and trains on all others.
- The permutation loop enumerates all 715 labelings and includes the observed one in the count.
- No feature selection, scaling or threshold uses held-out flights.
- The nuisance baselines are computed on the same 13 flights as the models.
- The freeze rule was applied as written; `FROZEN_PIPELINE.md` matches the code at the tag.
- The report does not claim damage detection.

## 10. Quiz
1. *Your AUC is 0.95 with p = 0.003. Have you detected wing damage?* No. The damaged flights were
   recorded consecutively; a model of "time since the session started" would also score high
   (order-only 0.78, and a block-shaped function of time would reach 1). The new campaign is
   designed to separate the two.
2. *Why is the smallest possible p-value 1/715?* The test enumerates all 715 labelings and the
   observed one always counts as at least as extreme as itself.
3. *Why fix C = 1 instead of cross-validating it?* Tuning on 13 flights needs a second, inner
   split of 11 flights with 3 damaged; the choice would be noise. A fixed, stated value is
   honest and repeatable.

## 11. Output and commit
- Code: `src/evaluation.py`, `scripts/m04_pilot.py`, `tests/test_evaluation.py`.
- Docs: `docs/plan/FROZEN_PIPELINE.md`. Results (git-ignored): `results/m04/`.
- Commit: `M04: pilot evaluation on campaign 2 and frozen pipeline`, then
  `git tag pipeline-frozen-v1`.
