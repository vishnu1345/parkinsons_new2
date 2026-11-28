# Parkinson's speech screening — fused Hindi + English dataset

Stages: **audio preprocessing and feature extraction** → **questionnaire** → **training and
evaluation of five models** (speech-only and fused speech + questionnaire) → **screening app**.

## Setup

```bash
/opt/anaconda3/bin/python3 -m venv .venv      # any Python 3.12
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

| What | Command |
|---|---|
| Preprocess + extract features (uses cache if present) | `python scripts/preprocess_all.py` |
| Recompute everything from audio | `python scripts/preprocess_all.py --no-cache` |
| Build the questionnaire file (real Hindi + synthetic English, 200 replicates) | `python scripts/generate_questionnaire.py` |
| Train + evaluate all models (≈2.6 h; resumes from `results/cache/runs/`) | `python scripts/train_all.py` |
| Quick check run | `python scripts/train_all.py --n-perm 50 --n-repeats 3` |
| Screening app (http://localhost:8502) | `streamlit run app/streamlit_app.py --server.port 8502` |
| Tests | `pytest` |

Output: `results/preprocessing_report.md` (all tables and figures) and `features/`.

## Data

`fused_dataset/` — 44 speakers, one recording each (see `fused_dataset/README.md`):

| Language | PD | HC | Recordings |
|---|---|---|---|
| Hindi | 13 | 9 | hospital, read speech, 5.9–15.5 s |
| English (MDVR-KCL) | 13 | 9 | 8 s clips from spontaneous dialogue |

The PD:HC ratio is the same in both languages, so language alone does not predict the label.

## What the preprocessing does

1. **Validation** of `metadata.csv` against the audio: columns, unique IDs, label ↔ folder,
   language ↔ file name, every file present, 16 kHz mono 16-bit, durations, duplicate audio.
   Any problem stops the run with a full list instead of guessing.
2. **Quality checks** per recording (length, silence, clipping, SNR, voiced fraction).
3. **Preprocessing**: trim silence → central 6 s → −23 LUFS → 3 windows of 3 s. Every speaker
   contributes the same amount of audio, which removes the Hindi duration difference
   (PD recordings are longer).
4. **Noise-floor matching (Hindi only)**: Hindi PD recordings are noisier. Background noise from
   Hindi PD pauses is added to Hindi HC recordings until the noise floors match. One version per
   PD donor is stored, so training can use only donors from its own training fold.
5. **Augmentation**: two extra copies of every recording with pink noise at 15–35 dB SNR.
6. **Features** per window: pitch variation, jitter (3), shimmer (4), HNR, CPPS, loudness variation,
   pause ratio, voiced-segment rate, 13 MFCC means and SDs; plus duration / noise floor / loudness
   as recording-condition variables (never model inputs).
7. **Confound checks**: duration and noise floor before vs after mitigation; a Hindi noise audit
   that flags features whose value tracks the background noise (|r| > 0.6 within class).
8. **Language/task check**: Hindi vs English differences in healthy speakers; features are
   z-scored *within each language* before pooling (`src/normalize.py`).

## Questionnaire

`data/questionnaire.csv`: 10 items (0–4) for all 44 speakers, with `data_type` on every row.
Details and checks are in [data/QUESTIONNAIRE.md](data/QUESTIONNAIRE.md).

| | Hindi (22) | English (22) |
|---|---|---|
| Source | **real** answers | **synthetic** (KCL has no questionnaire) |
| Mean total PD / HC | 9.0 / 2.9 | 9.8 / 4.7 |
| AUC of total | 0.87 | 0.76 (median over 200 replicates 0.69) |

Synthetic answers copy the real Hindi answer patterns per class, and follow each English PD
speaker's Hoehn & Yahr stage and UPDRS speech scores. They never use acoustic features. Results
that use English questionnaire answers are a pipeline demonstration; report Hindi results separately.

## Outputs for training

| File | Content |
|---|---|
| `features/window_features.csv` | every window × processing condition |
| `features/speaker_features.csv` | one row per speaker (mean of the 3 clean windows) |
| `features/feature_sets.json` | candidate feature sets fixed before training + usage rules |

Training rules (from the dataset README): evaluate leave-one-Hindi-speaker-out with all English
speakers in every training fold; fit normalisation, scaling, tuning and noise donors on the
training fold only.

## Training results

Full report: `results/training_report.md`. Leave-one-Hindi-speaker-out (22 test speakers, English
always in training), 1000 permutations (RF and ensembles 200), bootstrap 95% CIs. The two
soft-vote ensembles (average calibrated P(PD)) were added after the first five-model run.

| Model | Speech BA [95% CI] | perm p | Fused BA [95% CI] | Fused AUC | perm p |
|---|---|---|---|---|---|
| Logistic regression | **0.57 [0.36, 0.77]** | 0.29 | 0.92 [0.82, 1.00] | 0.98 | 0.001 |
| SVM (RBF) | 0.62 [0.41, 0.82] | 0.15 | 0.92 [0.82, 1.00] | 0.99 | 0.001 |
| Random forest | 0.68 [0.46, 0.87] | 0.11 | 0.77 [0.58, 0.94] | 0.91 | 0.030 |
| k-NN | 0.53 [0.32, 0.74] | 0.39 | 0.83 [0.68, 0.96] | 0.91 | 0.005 |
| Gaussian NB | 0.68 [0.46, 0.87] | 0.07 | 0.81 [0.62, 0.96] | 0.90 | 0.014 |
| Ensemble: top 2 (per fold) | 0.57 [0.36, 0.77] | 0.30 | 0.92 [0.82, 1.00] | 0.98 | 0.005 |
| Ensemble: all 5 (soft vote) | 0.62 [0.41, 0.82] | 0.20 | **0.96 [0.88, 1.00]** | 0.97 | 0.005 |

Recording-conditions baseline: BA 0.79 before mitigation → 0.44 after.

- **Speech only:** no model reaches p < 0.05, so by the pre-set rule logistic regression is kept as
  the fallback. Speech alone is not distinguishable from chance on 22 test speakers.
- **Fused:** the all-five soft-vote ensemble is chosen (highest BA, p < 0.05). It classifies one
  more of the 22 test speakers correctly than LR/SVM (sensitivity 0.92 vs 0.85, specificity 1.00
  for all three); the CIs overlap, so this is a small gain, not a clear win. 20×5-fold BA: 0.94
  (ensemble) vs 0.94 (SVM) vs 0.91 (LR).
- **Caveats:** regenerating the synthetic English answers per fold lowers the fused ensemble to
  BA 0.91 / AUC 0.97; questionnaire sub-scores alone give BA 0.87 / AUC 0.94, so most of the fused
  signal comes from the questionnaire; Hindi-only training gives BA 0.80. Without mitigation, speech AUC rises to 0.85 — that is the room
  effect, not PD.

Saved: `models/speech_model.joblib`, `models/fused_model.joblib`, `models/model_card.json`.

## Screening app

`app/streamlit_app.py` loads the saved models (it never trains). The user picks the language of the
recording (Hindi or English), because the models z-score voice features per language. Then they
record or upload 6–10 s of reading and/or answer the 10 questions.

| Inputs given | Score used | Yes if |
|---|---|---|
| Recording + questionnaire | fused soft-vote ensemble (all five models), P(PD) | ≥ 0.50 |
| Recording only | speech-only logistic regression, P(PD) | ≥ 0.50 (with a warning that this model was not better than chance) |
| Questionnaire only, or the recording fails quality checks | total / 40 | ≥ 0.25 |

0.50 is the cut-off at which both models were evaluated (they are calibrated to equal class
priors); 0.25 is the fixed questionnaire rule from the evaluation. The result page shows quality
checks, waveform and pitch, the voice features against healthy speakers of the same language,
and a downloadable PDF (`src/report.py`). Recordings are deleted right after analysis.

## Layout

```
fused_dataset/   audio + metadata.csv
src/             config, dataset (validation), audio_io, qc, preprocess, features, confounds,
                 bank (feature cache), normalize (per-language z-score),
                 questionnaire (scoring), synth_questionnaire (generator),
                 train (models, tuning, calibration), evaluate (LOHO, metrics, permutation), final, inference (app entry point), report (PDF)
app/             streamlit_app.py
data/            questionnaire.csv, QUESTIONNAIRE.md, questionnaire_replicates/, real Hindi source
scripts/generate_questionnaire.py
scripts/preprocess_all.py
scripts/train_all.py
models/          final speech and fused models + model_card.json
features/        outputs for the training stage
results/         preprocessing_report.md, training_report.md, metrics.csv, oof_predictions.csv, confound_audit.csv, language_task_check.csv, figures/
tests/
```
