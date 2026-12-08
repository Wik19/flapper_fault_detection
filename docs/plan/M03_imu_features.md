# M03: IMU spectral features

Data: the 23 old recordings. Time: about 5 h (**guess**). Needs: M01.

## 1. Goal and why
- Describe each flight by a few physically meaningful numbers: the wingbeat frequency, the
  vibration level at the wingbeat frequency and its harmonics, and the broadband level.
- Hypotheses these features encode (to be tested, not assumed):
  - a damaged wing produces less lift, so the drone flaps faster to carry the same weight;
  - damage on one side makes the forces of a wingbeat less symmetric, which changes the body
    vibration at f0 and its harmonics.
- M04 evaluates these features; the same code runs unchanged on the new campaign.

## 2. Ingredients
- `results/m01/windows.csv` (window starts) and `load_imu` from M01.
- One window: x (1248, 6) float64; columns `Acc_X, Acc_Y, Acc_Z` (m/s²), `Gyro_X, Gyro_Y,
  Gyro_Z` (rad/s); fs = 416 Hz.
- Libraries: numpy, scipy.signal, pandas, matplotlib.
- Known from `KNOWN_FACTS` §4: a wingbeat line near 13–14 Hz and a harmonic near 27 Hz in the
  accelerometer of every flight; the frequency moves within a flight.

## 3. The math
**Spectrum of one window.** Channel c, samples x_c[n], n = 0 … L−1, L = 1248. Subtract the mean.
With a Hann taper w[n], the one-sided power spectral density (periodogram) is

    S_c[k] = (2 / (fs · Σ_n w[n]²)) · | Σ_n w[n] x_c[n] e^(−j2πkn/L) |²,   0 < k < L/2

(without the factor 2 at k = 0 and k = L/2), at frequencies f_k = k·Δf, Δf = fs/L = 1/3 Hz.
There are L/2 + 1 = 625 bins. Units: (m/s²)²/Hz or (rad/s)²/Hz.
Sanity property (Parseval): Σ_k S_c[k]·Δf equals, on average, the variance of x_c.

**Band power.** P_c(f_lo, f_hi) = Σ_{k : f_lo ≤ f_k ≤ f_hi} S_c[k] · Δf. A sine A·sin(2πft)
whose frequency is well inside the band contributes A²/2. The Hann main lobe is 4Δf = 1.33 Hz
wide, so "well inside" means at least 0.67 Hz from both edges.

**Wingbeat frequency of a window.** Let S_acc[k] = S_AccX[k] + S_AccY[k] + S_AccZ[k], and
k* its largest bin with 10 ≤ f_k ≤ 18 Hz. Refine by fitting a parabola through the logarithms
of the three bins around the peak (quadratic peak interpolation, J. O. Smith, *Spectral Audio
Signal Processing*): with α = ln S_acc[k*−1], β = ln S_acc[k*], γ = ln S_acc[k*+1],

    δ = ½ (α − γ) / (α − 2β + γ),     f0 = (k* + δ) · Δf.

If k* is the first or last bin of the search band, f0 is undefined for that window (NaN): the
peak is probably outside the band. The band 10–18 Hz is chosen wide around the observed 13–14 Hz.

**Window features** (25 numbers):
- f0 (1).
- Harmonic levels (18): h_{c,k} = 10·log10 P_c(k·f0 − 1, k·f0 + 1), for the 6 channels and
  k = 1, 2, 3. The half-width of 1 Hz covers the main lobe and some drift of f0 inside the window.
- Broadband levels (6): q_c = 10·log10 P_c(60, 200). The band starts above the third harmonic
  (3 · 18 + 1 = 55 Hz).

**Flight features.** For flight r, φ_r = the median over its windows of each window feature
(NaN ignored). Median, not mean: a few windows during hard manoeuvres should not dominate.

**Feature sets** (fixed now; M04 picks one):
- F1 = {f0} (1 feature).
- F2 = {h_{c,k}} (18 features).
- F3 = F1 ∪ F2 ∪ {q_c} (25 features).

## 4. Steps
1. **`psd(window, fs=416.0) -> (f, S)`** in `src/features.py`.
   - `scipy.signal.periodogram(window, fs=fs, window='hann', detrend='constant',
     scaling='density', axis=0)`.
   - `detrend='constant'` subtracts the mean (gravity). `scaling='density'` gives units²/Hz.
   - Shapes: window (1248, 6) → f (625,), S (625, 6).
2. **`band_power(f, S, f_lo, f_hi) -> ndarray (6,)`**. Boolean mask on f, sum times Δf
   (Δf = f[1] − f[0]). Returns NaN if the band leaves [0, fs/2].
3. **`wingbeat_frequency(f, S, band=(10.0, 18.0)) -> float`**. Sum columns 0–2, `numpy.argmax`
   inside the band, parabola on the logs, NaN at the band edge.
4. **`window_features(window) -> ndarray (25,)`**, with a fixed list of 25 names
   (`f0`, `h_AccX_1`, …, `q_GyroZ`) kept next to the function. If f0 is NaN, the 18 harmonic
   levels are NaN too; the broadband levels are still computed.
5. **Loop** (`scripts/m03_features.py`): for every row of `windows.csv`, cut
   `x[start : start + 1248]`, compute the features. Shape: (K, 25). Save
   `results/m03/window_features.csv` with the window's identifying columns.
6. **`flight_features`**: `groupby('recording').median()` → (23, 25); add the number of windows
   and the share of windows with NaN f0. Save `results/m03/flight_features.csv`.
7. **Checks on f0** (table in the report): per flight, median and interquartile range of f0, and
   the median absolute change of f0 between consecutive windows.
8. **Figures** (boilerplate):
   - median spectrum S_acc per flight against f/f0 (0 to 5), campaign 2, one line per flight,
     two colours for the label;
   - f0 against time for 3 flights.

## 5. Tests to write first (`tests/test_features.py`)
Synthetic, 3-s windows at 416 Hz:
- Sine, amplitude 2, 13.3 Hz, on `Acc_Z`, zeros elsewhere: f0 = 13.3 ± 0.05 Hz;
  h_{AccZ,1} = 10·log10(2²/2) = 3.01 ± 0.1 dB.
- Add a sine of amplitude 1 at 26.6 Hz: h_{AccZ,2} = 10·log10(0.5) = −3.01 ± 0.1 dB, and
  h_{AccZ,1} unchanged.
- Add a constant 9.81 to the signal: nothing changes (mean removed).
- Sine at 9 Hz only: f0 is NaN (peak at the band edge) and the 18 harmonic levels are NaN.
- White noise, variance 1, on all channels, averaged over 200 windows (fixed seed):
  Σ S·Δf = 1 ± 0.02, and P(60, 200) = 140/208 = 0.673 ± 0.02 (white noise has one-sided density
  1/208 per Hz).
- `window_features` returns exactly 25 values in the order of the name list.

Real data:
- For `H1S2`: more than 90 % of windows have a defined f0, and the flight median lies in
  10–18 Hz.
- No feature is infinite (a level of −inf means a band with zero power: a bug or a dead channel).

## 6. Expected result
- Flight medians of f0 near 13–14 Hz (`KNOWN_FACTS` §4). `H1S9` showed almost no manoeuvring in
  October, so its f0 spread should be small.
- A visible peak at f/f0 = 1 and 2 in the normalised spectra.
- **Unknown until measured:** every feature value, how much f0 moves inside 3 s, and whether
  anything differs between healthy and damaged flights. Do not expect a difference.
- Something is wrong if: many windows have NaN f0 (band too narrow, or the 13 Hz line is not
  the largest peak), levels differ by tens of dB between similar flights, or f0 sits on an
  exact multiple of 1/3 Hz in every window (the interpolation is not applied).

## 7. Pass checks
- [ ] All tests pass.
- [ ] `flight_features.csv` has 23 rows, 25 feature columns, no infinite value.
- [ ] Share of windows with NaN f0 is reported per flight; if any used flight is above 20 %,
      the reason is found and written down before M04.
- [ ] The two figures exist and the report states, in one sentence each, what they show.

## 8. Pitfalls
- **Clipping:** `Acc_X` saturates at 156.8 m/s² in 0.12 % of samples. Clipping adds harmonics
  that the drone did not produce, exactly where the harmonic features look. Keep the clip
  fraction (M01) next to every `Acc_X` result.
- **Aliasing:** whether vibration above 208 Hz folds into the band is not verified (M02 step 1).
  The broadband level q_c is the feature most exposed to it.
- **Two flapping frequencies:** roll is produced by a left/right frequency difference, so
  during a roll there can be two lines near f0. The argmax takes the stronger one.
- **Level features see absolute amplitude.** That is deliberate (legacy audit 7.2-8: amplitude
  was normalised away without ever being tested), but amplitude also changes with manoeuvring.
- **The label is visible in the figures.** That is allowed on old data (development set). It is
  the reason the old data can never give the confirmatory result.
- **Not time-aligned with audio:** irrelevant here, IMU only.

## 9. Reviewer checklist
- The periodogram uses a Hann window, mean removal and density scaling; Δf is taken from the
  frequency vector, not typed as a number.
- Band power multiplies by Δf (it is an integral, not a sum of bins).
- The parabola is fitted to logarithms and its denominator cannot be zero silently.
- NaN handling: undefined f0 gives NaN harmonics, and the flight median ignores NaN
  (`numpy.nanmedian` or pandas default), never zero-filling.
- Feature names and order are defined once.
- No statistic is computed across flights here (no scaling, no selection): that would leak in M04.

## 10. Quiz
1. *Why a Hann window?* A 3-s window cut out of a longer signal with a rectangular window leaks
   the strong wingbeat line into every other bin. Hann trades a wider main lobe (4Δf) for much
   lower side lobes.
2. *Why levels in dB?* Vibration power spans orders of magnitude; the logarithm makes
   differences additive and the distributions closer to symmetric, which suits a linear model.
3. *Why track f0 instead of using fixed bands?* The wingbeat frequency moves with manoeuvres and
   may move with damage. Fixed bands would mix "the line moved" with "the line got stronger".

## 11. Output and commit
- Code: `src/features.py`, `scripts/m03_features.py`, `tests/test_features.py`.
- Results (git-ignored): `results/m03/`. Report figures copied to `docs/reports/figures/`.
- Commit: `M03: wingbeat-tracked spectral features per window and per flight`
