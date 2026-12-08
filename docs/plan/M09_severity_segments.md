# M09: severity, flight segment, detection delay (short form)

Needs: M06. Time: about 5 h (**guess**). First to cut.

1. **Goal and why.** Three practical questions: does the score grow with damage, does it work
   better in hover or while manoeuvring, and how many seconds of flight are needed?
2. **Ingredients.** Flight and window features of M06; damage levels and photos; hover/figure
   time marks of M05.
3. **The math.**
   - Dose–response: score against damage level (L0, L1, L2) for `T`; Spearman rank correlation
     and a permutation test over blocks.
   - Segment: recompute flight features from hover windows only and from figure windows only;
     same evaluation as M06.
   - Delay: flight features from the first m windows, m = 1 … M; AUC against seconds of flight.
4. **Steps.** Three small scripts, one figure each.
5. **Tests first.** Feature recomputation on a subset of windows equals the full computation
   when the subset is all windows; the m-window curve at m = M equals the M06 value.
6. **Expected.** Unknown.
7. **Pass checks.** Each figure has its caption and one sentence of interpretation.
8. **Pitfalls.** These are exploratory on the confirmatory data: label them so. L2 comes after
   L1 in time; `C` flights of the same phases are the control for drift.
9. **Reviewer checklist.** No new tuning; subsets defined by time marks, not by results.
10. **Quiz.** Why is a monotone dose–response stronger evidence than one comparison?
11. **Output.** `scripts/m09_*.py`, `results/m09/`. Commit: `M09: severity, segment and delay analyses`.

**Fill-in rule.** If DP3 failed: this milestone becomes the main analysis, asking at which
level (L1, L2, old sets) detection starts.
