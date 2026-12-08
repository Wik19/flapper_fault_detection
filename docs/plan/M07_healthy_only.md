# M07: healthy-only detector (short form)

Needs: M06. Time: about 4 h (**guess**).

1. **Goal and why.** The supervisor's framing question: a detector that never sees damaged
   flights, compared with the two-class model on the same flights.
2. **Ingredients.** Flight features of M06; healthy training flights only.
3. **The math.** Mahalanobis distance to the healthy flights: D²(φ) = (φ − μ)ᵀ Σ⁻¹ (φ − μ),
   μ and Σ from training healthy flights, Σ estimated with Ledoit–Wolf shrinkage (needed: more
   features than flights makes the sample covariance singular). Score = D².
   Threshold: a quantile of leave-one-block-out healthy scores, fixed on training data.
4. **Steps.** `sklearn.covariance.LedoitWolf`; leave-one-block-out over healthy blocks; score
   all damaged flights with each fold's model or with the all-healthy model (decide at
   expansion); same metrics and nuisance rows as M06.
5. **Tests first.** Identity covariance → D² is the squared Euclidean distance; a point at μ
   scores 0; training flights are never scored by a model that saw them.
6. **Expected.** Unknown. Usually below the two-class model when damage types are few.
7. **Pass checks.** Same flights, same metrics, one table with M06.
8. **Pitfalls.** It flags anything unusual, not only damage: another set, another day. Train on
   `C` and `T`(L0) and report how `N` (unseen healthy wings) scores: that is its false-alarm test.
9. **Reviewer checklist.** No damaged flight in any fit; threshold from training data only.
10. **Quiz.** When is a healthy-only detector the right choice in practice? What does it cost?
11. **Output.** `src/anomaly.py`, `scripts/m07_healthy_only.py`. Commit: `M07: healthy-only
    Mahalanobis detector vs two-class`.

**Fill-in rule.** If M06 failed DP3, run M07 anyway on L2 and the old sets only.
