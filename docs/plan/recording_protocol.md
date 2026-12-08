# Recording protocol for the new campaign (campaign 3)

A checklist to follow at the cage. Design reasons are in `00_overview.md` §4 and §5.5.
Numbers marked **TBD** are fixed after the supervisor's answers (overview §9); times are guesses.

## 1. Before the first session
- [ ] DP0 answered; DP1 decided (`M02_firmware_receiver.md` §7).
- [ ] `pipeline-frozen-v1` exists, or at least nobody analyses new data before it does.
- [ ] Firmware v2 flashed; `tools/receiver.py record` and `convert` work on a 30-s test.
- [ ] Every wing pair has an ID written on it with a marker: `C-L`, `C-R`, `T-L`, `T-R`,
      `O1-L`, `O1-R`, `O2-L`, `O2-R`, `N-L`, … Photograph every pair next to a ruler.
- [ ] Measure and photograph the existing damage on `O1` and `O2` (hole diameters, tear length,
      position from the wing root).
- [ ] Batteries numbered 1–4. A way to read battery voltage before and after a flight: **TBD**.
- [ ] Flight script agreed with the supervisor and saved under a name (section 3).
- [ ] Block order printed (section 2).
- [ ] `data/campaign3_flights.csv` created (section 6), with a line in `.gitignore` that keeps
      it tracked: `!data/campaign3_flights.csv`.
- [ ] WiFi: the access point that passed the bench test, placed as in the bench test.

## 2. Design
**Sets:** `C` control (never damaged), `T` test (damaged in steps), `O1`, `O2` old damaged sets,
`N` new intact pair(s) if bought.

**Block:** mount a set → 2 flights on one battery → dismount. Both flights of a block share
mounting and battery; they are held out together in the evaluation.

**Target plan** (48 flights; adjust the block counts to what DP0 allows, keep the structure):

| Session | Phase | Sets flown | Blocks per set | Flights |
|---|---|---|---|---|
| 1 | 1: both intact | `C`, `T`(L0) | 3 | 12 healthy |
| 1 | damage `T` to L1, sham remount of `C` | | | |
| 1 | 2 | `C`, `T`(L1) | 3 | 6 healthy + 6 damaged |
| 2 | 3: link to session 1 | `C`, `T`(L1) | 1 | 2 healthy + 2 damaged |
| 2 | damage `T` to L2, sham remount of `C` | | | |
| 2 | 4 | `C`, `T`(L2) | 3 | 6 healthy + 6 damaged |
| 2 | 5: unseen wings | `O1`, `O2` (and `N`) | 2 | 8 damaged (+ 4 healthy with `N`) |

Totals without `N`: 26 healthy, 22 damaged.

**Order inside a phase:** random, generated once at home and printed. Rule: the phase's blocks
are drawn as a random permutation (`numpy.random.default_rng(seed).permutation`), seed written
on the sheet. Do not reorder at the cage; if a block must be skipped, write why.

**Batteries:** rotate 1 → 2 → 3 → 4 in a fixed cycle, so every set meets every battery.

**If only one side can be swapped quickly:** damage one wing of `T-L` only, and swap pairs
instead of sets. Keep the same table with "pair" in place of "set".

## 3. Flight script (same for every flight; exact values TBD with the supervisor)
1. Drone on the floor at the cage centre, motors off.
2. Receiver started (`record`, 90 s).
3. **Three pen taps** on the airframe, about 1 s apart (sync check for this flight).
4. Take-off to a fixed height.
5. **Hover** at the centre, 20 s.
6. **Figure**: a fixed closed path (for example a 1 m square or a figure of eight) at a fixed
   speed, 25 s.
7. **Hover**, 10 s. Land. Motors off. Recording ends.

If OptiTrack can log pose and setpoints with timestamps, save that log under the flight ID.
If scripted flight turns out impossible, fly by hand **with the same sequence** and note it.

## 4. Damage procedure
- Done by the same person with the same tool. The wing is dismounted for it.
- **L1:** one hole made with the soldering iron in one wing of `T` (side and wing noted).
  Target diameter **TBD**: similar to the old `hole1` damage, measured in section 1. If DP2
  says the pilot showed no signal, use about twice that diameter.
- **L2:** a second hole in the same wing pair, or the first hole enlarged: **TBD**, decided
  before session 2 and written here.
- After each step: measure the diameter with a caliper or ruler, measure the distance from the
  wing root and from the leading edge, photograph next to a ruler, file the photo as
  `docs/campaign3/photos/<set>_<level>.jpg`.
- **Sham:** while `T` is being damaged, dismount `C`, wait, remount `C`.

## 5. At the cage, per block
- [ ] Mount the set named on the sheet. Note the time.
- [ ] Battery: number, voltage before.
- [ ] Flight 1: run the script. Write the flight row (section 6) **immediately**.
- [ ] Flight 2: same.
- [ ] Battery voltage after. Dismount.
- [ ] Run `convert` on both flights and read `loss_report.json`: note the loss percentage.

**First block of each session is also a check:** if loss is above 5 % (**proposal**), stop and
fix the WiFi before continuing; flights already made stay in the log, marked.

**Aborted or disturbed flight** (crash, wall contact, lost tracking): write `aborted` and the
reason in the row, keep the files, and fly it again as an extra flight in the same block. Never
crop, never delete. An aborted flight is excluded by this written rule, not by looking at data.

## 6. Flight log: `data/campaign3_flights.csv`, one row per flight
`flight_id, session, date, time, phase, block, flight_in_block, set_left, set_right,
damage_level, label, damaged_wing, battery_id, v_before, v_after, script, flown_by, status,
loss_pct, notes`

- `flight_id`: `C3_S<session>_B<block>_F<1|2>`, e.g. `C3_S1_B03_F2`. Extra flights: `F3`, …
- `label`: `healthy` or `damaged`. `status`: `ok` or `aborted`.
- Fill it at the cage, by hand on paper if needed, and type it in the same day.

## 7. After each session
- [ ] Copy `data/campaign3/` to a second disk and to Google Drive before anything else.
- [ ] Make the copies read-only. Add `data/campaign3/` to the read-only rules of `CLAUDE.md`.
- [ ] Commit `data/campaign3_flights.csv` and the photos.
- [ ] Run the M05 quality report. Do **not** compute features or look at spectra by label.

## 8. Time (guesses, to replace with measured values after session 1)
| Item | Guess |
|---|---|
| Set-up | 10 min |
| One block (mount, 2 flights, notes, dismount) | 6–8 min |
| Damage step with photos | 15 min |
| Session 1 (12 blocks) | 2–2.5 h |
| Session 2 (12–14 blocks) | 2–3 h |

Battery charging time is unknown; with 4 batteries and 2 flights per battery it may set the pace.

## 9. Optional extras (only if a session has spare time)
- Motors-only or clamped run with each set, 30 s: separates wing aerodynamics from drivetrain
  vibration.
- 30 s of room noise with the drone off: the microphone's noise floor.
- One hover-only flight per set.
