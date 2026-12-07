# Known facts about the data (as of 2026-12-07)

Facts any new plan has to respect: measured, verified, or stated by me about the setup. **This
is not a plan.** Each item says where the evidence is. `archive:` means the file is in the first
rebuild, readable with `git show rewrite-v1-archive:<path>`.

## 1. Hardware and recording setup
- **Drone:** Flapper Nimble+, built on the DelFly Nimble design (Karásek et al., *Science* 2018).
  It has 4 wings in two flapping pairs. Roll comes from a left/right difference in flapping
  frequency, pitch from dihedral, yaw from wing-root twist.
- **Sensor board:** a custom PCB with an ESP32-C3, rigidly mounted at the centre of the main board
  as a hat. It only takes power from the drone: there is no data link to the flight controller
  (not enough pins), so motor commands were **not** recorded.
- **Flights:** inside a walk-in cage of about 3 × 3 × 3 m (floor to ceiling), flown around the
  whole space in every condition, healthy and damaged alike. The flights are manoeuvring
  flights, not hovering.
- **Motion capture:** the cage has an OptiTrack system. With a marker hat on, the drone flies
  the trajectories it is commanded. Whether it was used for the existing recordings is not known.

### The measurement chain (firmware in `microcontroller-firmware/`, untracked)
The whole chain is ours (firmware, receiver, flights), so it can be fixed and the measurements
repeated.
1. **IMU:** an ST LSM6DS-series chip (the driver says "LSM6DS series"; the exact part number is
   not confirmed), read over SPI on every gyroscope data-ready interrupt.
   - Configured in `src/imu_driver.c`: accelerometer 416 Hz, ±16 g (`CTRL1_XL = 0x64`);
     gyroscope 416 Hz, ±2000 °/s (`CTRL2_G = 0x6C`); block data update on.
   - 6 channels as int16. The receiver converts them to m/s² and rad/s.
   - **Clipping:** the accelerometer saturates at 156.8 m/s². Acc_X hits it in 0.12 % of samples
     (0.28 % at most in one recording), Y and Z never do. Clipping adds harmonics the drone isn't
     making. The gyroscope never clips: 29 rad/s at most, against ≈ 40 rad/s where the int16
     scale saturates.
   - **Not verified:** how the chip's internal filtering treats vibration above 208 Hz (half the
     sampling rate), i.e. whether it aliases into the band we analyse.
2. **Microphone:** a TDK InvenSense ICS-43434 MEMS microphone on I2S (24-bit samples in 32-bit
   frames), 16 kHz, one channel. The WAV files are 16-bit mono.
3. **Packets:**
   - The ESP32-C3 runs a TCP server (port 8080). IMU packets (header `0xBB`) carry 20 samples
     each; audio packets (header `0xAA`) carry 256 samples (16 ms). Each has its own sequence number.
   - Samples are queued *before* they are numbered, which hides data loss (§3.2).
4. **Receiver:** `main.py`, outside this repo: `~/Documents/uni/thesis/thesis_data/main.py`, with
   an identical copy in `~/Documents/projects/WAVe/project-WAVe-dual_sensor_capture/data-processing/`.
   It writes one CSV and one WAV per flight.
   - CSV columns: `Packet_ID`, `Rx_Time_Sec`, `Acc_X`, `Acc_Y`, `Acc_Z`, `Gyro_X`, `Gyro_Y`,
     `Gyro_Z`. `Rx_Time_Sec` is the laptop time, in seconds since recording started, when the
     packet's header byte arrived: one value per packet.
   - **Every WAV is peak-normalised.** The receiver takes the 32-bit I2S samples, subtracts the
     recording's mean, divides by the largest absolute value, and saves int16. The scale factor
     is not stored.
     - Checked on the files: 19 of 24 WAVs peak at exactly 32767. The other 5 are crops (`H1S5`,
       `H1S9`, `H1S10`, both `tear_n_hole2` crops), whose peak was in the part removed as
       "disturbance".
     - **Consequence:** loudness can't be compared between recordings. Spectral shape and ratios
       within a recording can.
     - The gain is set by each flight's loudest moment. If that differs between healthy and
       damaged flights, it is a possible confound, like the gaps.
   - `microcontroller-firmware/test.py` and `test_collection.py` (repo root, untracked) are older
     test receivers that were not used for the dataset.
5. **Sensor timing:** the IMU and microphone are sampled independently; there is no shared clock
   and no sync marker in the files. Alignment has to be estimated afterwards (§3.3).

## 2. The recordings (`data/manifest.csv`)
- **24 recordings in two campaigns** (recording days):

  | Campaign | Healthy | Damaged | Excluded |
  |:--:|:--:|:--:|:--:|
  | 1 (2026-05-25) | 1 | 8 | 1 (taped wing) |
  | 2 | 10 | 4 | 0 |

  That leaves **23 usable recordings: 11 healthy, 12 damaged**. The taped (repaired) wing is
  neither class.
- **Length:** IMU 6–59.5 s per recording (median 56.6 s), about 17.5 min in total for the 23.
- **Damage codes**, applied progressively to the same wing set:

  | Code | Physical state |
  |---|---|
  | `none` | 4 intact wings |
  | `hole1` | one hole in one wing |
  | `hole2` | `hole1` + a hole in the diagonally opposite wing |
  | `tear_n_hole2` | `hole2` + a tear in a third wing |
  | `taped` | all damage patched with tape |

- **Order and wing sets** (from the original files' timestamps; archive: `docs/DECISIONS.md` D3):
  - Each campaign started from a fresh wing set, damaged progressively, healthy flights first.
    So within a campaign, damage is confounded with recording order.
  - In campaign 2, three healthy flights (`H2S8`–`H2S10`, renamed `H1S8`–`H1S10` by the legacy
    crop script) were recorded about 7 minutes *after* the last damaged flight. I recall only two
    wing sets in total, so the holed wings were most likely swapped for intact ones. Rule
    adopted: a recording named `H…` is healthy.
  - Wing identities were not logged, so splitting by wing is impossible with this data.
- **Crops:** several files are crops of longer originals. Crop times were recovered exactly and
  are in the manifest. Originals are in `data/original/` (read-only) and on Google Drive.
- **Independence:** the label is constant within a flight. However many windows are cut, there
  are only **23 independent labels**.

## 3. Data defects (measured)
Method, validation and per-recording tables: archive `docs/SYNC_CHECKS.md`, code
archive `src/sync_checks.py`. Results are also in `results/sync/*.csv` (on disk, git-ignored).

### 3.1 The campaign predicts the label
- Campaign 1 is 1 healthy / 8 damaged, campaign 2 is 10 / 4.
- A predictor that knows only the campaign scores ROC-AUC 0.79 (PR-AUC 0.77) per flight, and
  ROC-AUC 0.71 (PR-AUC 0.69) per 3-s window. This was a quick check during the October sessions,
  not produced by committed code: **re-compute before citing**.

### 3.2 Both streams have hidden gaps
- **Mechanism** (firmware in `microcontroller-firmware/src/`):
  - Samples are queued *before* they get sequence numbers: the IMU queue holds 512 samples
    (1.23 s) and the microphone queue 64 × 256 samples (1.02 s). Both are filled with timeout 0.
  - During a WiFi stall longer than the queue, new samples are dropped silently. Packet IDs
    still look continuous (all 24 recordings pass a continuity check), but data is missing.
  - A stall loses about (its duration − 1.25 s).
- **Size:**
  - 0–7.3 s of IMU data lost per recording (45 % of one short crop).
  - 111 stall events, 73 of which lose more than 0.05 s. Each gap is located to within ±48 ms.
  - Campaign 1 lost more than campaign 2.
- **Consequences:**
  - Row index ÷ 416 Hz is not a reliable clock.
  - 21 % of 3-s windows (1-s hop) contain a gap. The share differs by group: 30 % (campaign 1,
    healthy), 22 % (campaign 1, damaged), 22 % (campaign 2, healthy), 15 % (campaign 2, damaged).
    A model could learn the gaps instead of the wings.
  - Dropping those windows would leave about 787 windows (an estimate from the table above).

### 3.3 Audio and IMU are misaligned
- The offset reaches ±1.4 s (`H1S8`: +0.88 s at the start, +1.38 s at the end) and changes by up
  to 0.5 s within a recording.
- It is explained by the different amount of data each stream loses (r = 0.89 over 14
  recordings), plus the legacy crop script cutting both streams at the same nominal second.
- The IMU and microphone clocks agree to within about 0.15 s per minute, so nominal rates are fine.
- The offset can't be measured reliably for three short recordings:
  `hole1_loss_of_control_cropped`, `hole1_loss_of_control2_cropped` and `H1S9`.

## 4. Label-free look at the signals
Spectra and spectrograms of all 23 flights, no labels shown: archive `scripts/eda_spectra.py`.
The figures are in `results/eda/` (on disk).
- The accelerometer shows a clear wingbeat line near 13–14 Hz and a harmonic near 27 Hz in every
  flight. The frequency moves within a flight as the drone manoeuvres.
- `H1S9` is unusually steady, with almost no manoeuvring (see §6).
- Resolving two spectral lines Δf apart needs a window T ≳ 1/Δf (about 2/Δf with a Hann window).

## 5. What the legacy pipeline claimed (`legacy/LEGACY_AUDIT.md`, `docs/LEGACY_HISTORY.md`)
- **Best result:** ROC-AUC 0.93 healthy vs damaged (Attempt 4: a CNN fusing audio and IMU, with
  stratified group 5-fold over recordings). Per-fold AUCs: 1.00, 0.99, 0.67, 0.97, 1.00.
- **Why it is optimistic:** it ignores the campaign confound (§3.1), keeps windows with gaps
  (§3.2), and uses misaligned audio (§3.3).
- **Model:** `BinaryLateFusionNet`, 45,522 parameters; the IMU branch sees about 0.28 s at a time.

## 6. Open questions
- **Supervisor feedback from the 25 Nov meeting:**
  - detection framing: a two-class classifier, or a detector trained on healthy flights only?
  - scope of the claim: unseen flights of these wing sets, or unseen wings?
  - is there time for a new recording campaign?
- Was `H1S9` a different kind of flight (tethered, hovering in place)?
- Which wings were used for `H2S8`–`H2S10`?
- **New recordings, if possible:** several wing sets; healthy and damaged flights interleaved;
  wing IDs logged; firmware fixed so drops become visible or stop; ideally a data link to the
  flight controller to record motor commands.

## 7. Constraints
- `data/raw/` and `data/original/` are read-only. Never read raw `.csv`/`.wav` with file tools.
- `legacy/` is read-only (tag `v0-vibecoded`).
- `microcontroller-firmware/` (untracked) contains plaintext WiFi credentials: never commit it as is.
