# M02: firmware v2, receiver v2, bench test

Data: bench recordings. Time: about 10 h (**guess**; the largest milestone, may take two
blocks). Part A needs no drone; Part B needs the drone on a table. Ends at DP1.

## 1. Goal and why
- Make every lost sample **visible** and give both sensors **one clock**, without new hardware.
- Store recordings raw, so nothing is lost or rescaled before analysis.
- Measure, on the bench, how much is lost and how well the two sensors line up. These numbers
  decide DP1 and go in the thesis's data-acquisition chapter.

## 2. Ingredients
Current code (read it before changing anything):
| File | What it does now |
|---|---|
| `microcontroller-firmware/src/imu_driver.c` | `imu_task`: on each data-ready interrupt reads 6 × int16 (struct order: gyro x, y, z, then acc x, y, z) and queues **one sample** (queue of 512, timeout 0). After 100 ms without an interrupt it does a "kick" read and discards it. |
| `microcontroller-firmware/src/mic_driver.c` | `mic_task`: `i2s_read` of 256 × int32, queues the block (queue of 64, timeout 0). |
| `microcontroller-firmware/src/main.c` | `tcp_server_task`: takes from both queues, batches 20 IMU samples, **numbers packets here**, sends. IMU packet: `0xBB`, uint32 seq, 240 bytes. Audio: `0xAA`, uint32 seq, 1024 bytes. |
| `~/Documents/uni/thesis/thesis_data/main.py` | Receiver. Converts IMU to m/s² and rad/s, writes the CSV; peak-normalises the audio to int16 (`KNOWN_FACTS` §1.4). |

- The defect: numbering happens after the queues, so a full queue drops samples without a trace.
- Scale factors (from the receiver): acc 0.488 mg/LSB → × 0.488e-3 × 9.80665 m/s²;
  gyro 70 mdps/LSB → × 70e-3 × π/180 rad/s.
- WiFi power save is already off (`esp_wifi_set_ps(WIFI_PS_NONE)` in `wifi_connect.c`).
- Tools: PlatformIO (ESP-IDF), Python `struct`, numpy, soundfile, pytest.
- Datasheets: LSM6DS3TR-C (ST), ICS-43434 (TDK), ESP-IDF docs for `esp_timer`.

## 3. The math
**Counters.** Each producer keeps a running index of the samples it has read from its sensor:
i_imu (one per data-ready read), i_aud (256 per I2S block). A packet carries the index of its
first sample. For consecutive received packets p, p+1 with n samples each:

    missing(p) = first_idx[p+1] − first_idx[p] − n        (n = 20 IMU, 256 audio)

Exactly the samples dropped at the queue. Zero when nothing was lost.

**Clock.** Both producers read the same microsecond timer, t = `esp_timer_get_time()`.
- IMU packet: t_us = time of the data-ready interrupt of its first sample.
- Audio packet: t_us = time `i2s_read` returned, i.e. just after the block's last sample.

**Time of each sample.** With T_imu = 1/f_imu and f_aud = 16 kHz nominal:

    IMU,   sample m of packet p (m = 0 … 19):   t = t_us[p] + m · T_imu
    audio, sample m of block q (m = 0 … 255):   t = t_us[q] − (256 − m) / f_aud

**True sample rates.** Over a stretch with no loss, fit a line first_idx = f · t_us + c by least
squares; the slope f is the real rate. (In October the IMU rate could not be pinned down:
estimates scattered between 415 and 433 Hz. Now it can be measured.)

**Samples the sensor made but the board never read** (missed interrupts) do not advance the
counter. They show up as a jump in t_us with no jump in first_idx:

    hidden(p) = (t_us[p+1] − t_us[p]) · f − n − missing(p)

The firmware also counts "kicks" (100 ms time-outs), each of which marks such an episode.

**Tap test.** A pen tap on the airframe is an impulse seen by both sensors. For tap j, let
τ_imu and τ_aud be the first time the signal magnitude exceeds half of its local maximum
(acceleration magnitude minus its median; absolute audio). The offset is δ_j = τ_aud − τ_imu.
- The mic sits on the same PCB, so sound travel time is negligible (1 cm of air is 29 µs).
- Resolution is one IMU period, about 2.4 ms.
- A constant δ is fine (sensor filter delays); it is subtracted. Its **spread** is what matters.

## 4. Steps
### Part A: at home
1. **Datasheet check (LSM6DS3TR-C), 30 min.** Find the accelerometer and gyroscope filter-chain
   figures and the bits of `CTRL1_XL` (current value `0x64`), `CTRL2_G` (`0x6C`), `CTRL4_C`,
   `CTRL6_C`, `CTRL8_XL`. Write in `docs/KNOWN_FACTS.md` §1: the analog anti-aliasing bandwidth
   and the digital low-pass bandwidth of each sensor at these settings.
   **Rule:** keep 416 Hz and the current filters, so old and new data share one measurement
   chain. Exception: if the accelerometer path has no low-pass below 208 Hz at these settings,
   set both rates to 833 Hz and decimate by 2 offline (`scipy.signal.decimate(x, 2, ftype='fir')`),
   so the frozen pipeline still sees 416 Hz. Record the decision either way.
2. **Packet format v2** (little-endian, packed; write it in `docs/plan/PACKET_FORMAT.md`):

   | Packet | Bytes | Fields | `struct` format |
   |---|---|---|---|
   | IMU | 257 | `0xB2`, uint32 first_idx, int64 t_us, uint16 dropped, uint16 kicks, 20 × 6 × int16 | `<BIqHH120h` |
   | Audio | 1039 | `0xA2`, uint32 first_idx, int64 t_us, uint16 dropped, 256 × int32 | `<BIqH256i` |

   New header bytes, so a v1 stream can never be mistaken for v2. `dropped` = packets the
   producer failed to queue since boot. Sample order inside an IMU packet stays gyro x, y, z,
   acc x, y, z.
3. **Check in the ESP-IDF docs** whether `esp_timer_get_time()` may be called in an interrupt
   handler. If yes, take the IMU timestamp in the ISR. If not, take it in `imu_task` right after
   the semaphore (adds the task wake-up delay; note it).
4. **`parse_stream(data: bytes) -> dict`** in `tools/stream.py` (repo, tracked).
   - Loop: read 1 header byte; `0xB2` → `struct.unpack_from` 256 more bytes; `0xA2` → 1038 more.
   - Unknown header → raise an error with the byte offset. Incomplete last packet → ignore.
   - Output arrays: `imu_first_idx` (P,), `imu_t_us` (P,), `imu_dropped` (P,), `imu_kicks` (P,),
     `imu_raw` (P, 20, 6) int16; `aud_first_idx` (Q,), `aud_t_us` (Q,), `aud_dropped` (Q,),
     `aud_raw` (Q, 256) int32.
5. **`loss_report(parsed) -> dict`**: missing samples per stream (formula above), kicks, hidden
   samples, fitted rates, duration.
6. **`tap_offsets(parsed, tap_times) -> ndarray (J,)`**: the tap-test formula, in a ±0.25 s
   neighbourhood of each rough tap time.
7. **Receiver v2**, `tools/receiver.py`, two commands:
   - `record <ip> <seconds> <flight_id>`: connect, write **every received byte unchanged** to
     `data/campaign3/<flight_id>/stream.bin`, plus `meta.json` (laptop start time, firmware
     version string). No parsing while recording. (Socket code is boilerplate; reuse the old
     receiver's connection logic.)
   - `convert <flight_id>`: `parse_stream`, then save `imu.npz` (raw int16 + indices + t_us),
     `audio.wav` with `soundfile.write(..., subtype='PCM_32')` (raw, **no** mean removal, **no**
     normalisation), `audio_blocks.csv`, `loss_report.json`.

### Part B: at the lab, drone on a table
8. **Put the firmware under version control first.** Move the WiFi credentials into an untracked
   `secrets.h` (add it and `data-collection.ino` to `.gitignore`), check with
   `git diff --cached` that no credential is staged, commit the v1 firmware, then start v2.
   The v1 → v2 diff is what Opus reviews.
9. **Producers build the packets.**
   - `imu_task`: keep a local packet, a fill count n, a running index, `dropped`, `kicks`.
     Per data-ready read: if n = 0 store first_idx and t_us; append the sample; increment the
     index. When n = 20: queue the packet (timeout 0); if the queue is full, `dropped++`.
     On a kick: `kicks++` and throw away the partial packet (its samples are no longer
     consecutive with what follows).
   - `mic_task`: after each `i2s_read`: fill first_idx, t_us, `dropped`; advance the index by
     256 whether or not the queue accepts the block.
   - Queues now hold whole packets. Lengths: IMU 64 packets (about 3 s), audio 64 blocks (1 s),
     unless RAM forbids (report free heap at boot).
10. **`tcp_server_task` only forwards**: header byte + struct, no numbering, no batching.
11. **Forced-drop test.** Temporary build with both queue lengths set to 2. Record 60 s.
    Expect many drops. Check: `dropped` increases, `missing` computed from first_idx agrees with
    it (20 or 256 samples per dropped packet), and duration from t_us ≈ 60 s.
12. **Bench run.** Normal build, WiFi set up as it will be at the cage (a laptop hotspot or a
    dedicated router rather than the phone, if possible). Record 5 min, drone on the table,
    motors off. Then 1 min with the wings flapping if the drone can be held or clamped safely.
13. **Tap test.** One 30-s recording, 10 pen taps on the frame about 2 s apart. Compute δ_j.
14. **Write the numbers** in `docs/reports/` and `docs/KNOWN_FACTS.md` (new section "Firmware v2").

## 5. Tests to write first (`tests/test_stream.py`)
Synthetic byte streams built with `struct.pack`:
- 3 IMU packets with first_idx 0, 20, 40 → `missing` = [0, 0]; raw array shape (3, 20, 6); the
  values put in come back unchanged.
- first_idx 0, 20, 80 → `missing` = [0, 40].
- IMU and audio packets interleaved → both parsed, order kept within each stream.
- A stream cut in the middle of the last packet → that packet ignored, no error.
- A wrong header byte at a known offset → error naming that offset.
- Rates: first_idx = 0, 20, 40, … with t_us spaced 20/416 s → fitted rate 416.0 ± 0.01.
- Hidden samples: one t_us jump of 0.1 s with no index jump → `hidden` ≈ 41.6.
- Tap test: synthetic impulses in both streams with a true offset of 7 ms → recovered within
  2.4 ms, for 10 taps.

Real data: the forced-drop test (step 11) is the real-data test of the counters.

## 6. Expected result
- Forced-drop build: counters and `missing` agree exactly.
- **Unknown until measured:** loss on the bench, loss in flight, the true IMU and audio rates,
  the constant tap offset and its spread. Record them; do not expect values.
- Old data for comparison: 0–7.3 s lost per one-minute flight (`KNOWN_FACTS` §3.2).
- Something is wrong if: first_idx is not a multiple of 20 (IMU) or 256 (audio) after a
  clean start, t_us ever decreases, `dropped` decreases, or the parser reports unknown headers
  (byte stream out of step: check packet sizes on both sides).

## 7. Pass checks (DP1; the two limits are proposals, to confirm with the supervisor)
- [ ] All parser tests pass.
- [ ] Forced-drop test: Σ missing = 20 × (increase of IMU `dropped`) and
      256 × (increase of audio `dropped`).
- [ ] Bench run: total loss (missing + hidden) ≤ 1 % of samples in each stream.
- [ ] Tap test: max δ − min δ ≤ 10 ms over 10 taps.
- [ ] True rates reported; step-1 datasheet decision recorded.
- [ ] No credential in any commit (`git log -p | grep -i <part of the SSID>` finds nothing).
- **DP1:** all boxes → record with v2. Loss above 1 % but fully counted → still record with v2
  (gaps are now exact segments), and try a better WiFi setup. Counters wrong or parser unstable
  after one more session of debugging → record with v1 firmware and the new design.

## 8. Pitfalls
- **Channel order:** the firmware struct is gyro then acc; the old CSV is acc then gyro. Convert
  once, in one function, and test it.
- **Struct padding:** without `__attribute__((packed))` the compiler inserts padding after the
  header fields and the Python format no longer matches.
- **Bench ≠ flight:** motors and distance can make WiFi worse. The first block of the campaign
  is also a loss check (`recording_protocol.md` §5).
- **ISR timestamp race:** the interrupt can fire again before the task copies the timestamp
  only if the task is 2.4 ms late; the kick counter and hidden-sample formula would show it.
- **Audio scale:** v2 audio is raw 24-bit data in int32; the old WAVs are peak-normalised
  int16. Their amplitudes are not comparable. Audio levels are only meaningful in new data.
- **Don't change sensor settings silently.** Any change breaks comparability with the pilot.

## 9. Reviewer checklist
- Counters advance for every sample read from the sensor, whether or not it is queued.
- Timestamps are taken before the queue, in the producer.
- The consumer adds no numbering and reorders nothing.
- Packet structs are packed and their sizes (256 and 1038 without the header byte) are asserted.
- The receiver's `record` path writes bytes untouched; all interpretation is in `convert`.
- No normalisation, mean removal or cropping anywhere in the receiver.
- Credentials are not in the repository history.

## 10. Quiz
1. *Why number samples before the queue?* The queue is where data is lost. A number given after
   it only counts what survived, so the sequence looks perfect whatever was dropped.
2. *Why is no sync pulse needed?* Both sensors are read by the same microcontroller, which
   stamps both with the same timer. The tap test checks this instead of assuming it.
3. *What can still be lost without a counter jump?* Samples the sensor produced but the board
   never read (a missed interrupt). They appear as a timestamp jump, and as "kicks".

## 11. Output and commit
- Code: firmware changes, `tools/stream.py`, `tools/receiver.py`, `tests/test_stream.py`.
- Docs: `docs/plan/PACKET_FORMAT.md`, `docs/KNOWN_FACTS.md` (filter settings, firmware v2 numbers).
- Commits: `Firmware v1 under version control (credentials split out)`, then
  `M02: source counters and shared timestamps; raw receiver; bench results`.
