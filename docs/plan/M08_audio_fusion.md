# M08: audio features and fusion (short form)

Needs: M06. Time: about 6 h (**guess**). First to cut after M09.

1. **Goal and why.** Does the microphone add anything to the IMU? Sensor comparison: IMU,
   audio, both.
2. **Ingredients.** Raw `audio.wav` (int32, 16 kHz) and `audio_blocks.csv` of each flight;
   IMU flight scores of M06.
3. **The math.** Audio windows of 3 s on the audio's own segments. Log-mel band levels
   (Hann, 64 ms frames, 40 mel bands 50 Hz–8 kHz), median over frames, then median over windows
   → 40 numbers per flight. Same logistic model and splits as M06. Fusion: mean of the two
   standardised flight scores (decision-level fusion; Li et al. 2022 average probabilities).
   No sample-level alignment is needed for this.
4. **Steps.** `librosa.feature.melspectrogram` or scipy; flight vectors; evaluate audio alone;
   fuse; one table with IMU, audio, fusion.
5. **Tests first.** A pure tone lands in the right mel band; scaling the signal by 10 raises
   every level by 20 dB; a window crossing an audio gap is never produced.
6. **Expected.** Unknown. Legacy audio-only was weak (AUC 0.58–0.76), on peak-normalised,
   misaligned audio: not comparable.
7. **Pass checks.** Same flights and splits as M06; equal fusion weights (nothing fitted).
8. **Pitfalls.** Audio parameters were not piloted on old data (old WAVs are peak-normalised):
   they are fixed here on paper, before listening to any new flight. The room and the motors
   are in the signal; the loss % of the audio stream is a nuisance row.
9. **Reviewer checklist.** Parameters match this file; no level normalisation per flight.
10. **Quiz.** Why fuse scores instead of features? Why can the old audio not be used for levels?
11. **Output.** `src/audio_features.py`, `scripts/m08_audio.py`. Commit: `M08: audio features
    and decision-level fusion`.

**Fill-in rule.** Optional extra, only with time left: frozen pre-trained audio embedding
(AST or PANNs) in place of the 40 mel levels, same model on top.
