# Fused Hindi + English Parkinson's speech dataset

44 speakers, one recording each: 26 PD, 18 HC.

| Language | PD | HC | Source |
|---|---|---|---|
| Hindi (hospital, read speech) | 13 | 9 | voiceSampleParkinson's/, healthyVoiceSamples/ |
| English (MDVR-KCL, spontaneous dialogue) | 13 | 9 | SpontaneousDialogue/ |

English speakers were matched to the Hindi class counts, so the PD:HC ratio is the same in both
languages (13:9) and language does not predict the label.

## Format (all files)
16 kHz, mono, 16-bit PCM WAV; leading/trailing silence trimmed (35 dB below peak); static gain to
-23 LUFS, peak capped at -1 dBFS (no compression, no denoising, so jitter/shimmer/HNR/intensity
are untouched). Exception: en_pd_ID13 is at -25.3 LUFS because of the peak cap.

## Exclusions
- Hindi 13.wav: same recording as 1.wav (differs in 85 bytes only, re-encoded).
- English Hoarsy.wav: byte-identical to ID06_pd_3_1_1.wav.
- English ID31_hc_0_1_1: healthy control with non-zero UPDRS speech scores (ambiguous control).
- English ID32, ID33 (PD): no 8 s stretch with >=80% speech activity (too little continuous speech).
- English HC: 9 of the 20 remaining chosen at random (random.seed(42)).

## English clips
Each English file is one 8 s window cut from a 1.5-3.5 min dialogue: the window (outside the
first/last 10 s) with the most speech activity and no large transients. Start time is in
metadata.csv (clip_start_s). Only one clip per speaker, so English does not outweigh Hindi.

## metadata.csv
file, speaker_id, language, label (PD/HC), label_int, source_file, clip_start_s, duration_s,
loudness_lufs, peak_dbfs, and for English: hoehn_yahr, updrs_ii5, updrs_iii18 (from the KCL
file names), speech_activity.

## Use it correctly
- Evaluate on Hindi speakers only (leave-one-speaker-out); English stays in every training fold.
- Group splits by speaker_id.
- Normalise features per language (z-score within language, or by that language's HC) before pooling.
- Hindi PD vs HC still differ in duration (7.8-15.5 s vs 5.9-7.8 s) and noise floor
  (median -38 vs -45 dBFS); keep the existing duration/noise mitigation. English PD and HC are
  matched (all ~8 s, noise floor -44 vs -43 dBFS).
- Task mismatch: Hindi is read speech, English is spontaneous conversation. Prefer voice-quality
  features (jitter, shimmer, HNR, CPPS, F0 variability) over pause/rate features when pooling.
