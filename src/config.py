"""Central configuration for the fused Hindi + English pipeline.

All parameters are fixed a priori (chosen before looking at any model results).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "fused_dataset"          # audio paths in metadata.csv are relative to this
METADATA_CSV = DATA_ROOT / "metadata.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"
FEATURES_DIR = ROOT / "features"             # final preprocessing outputs used for training

SEED = 42

# ---- dataset expectations (from fused_dataset/README.md) ----
EXPECTED_COUNTS = {("hindi", 1): 13, ("hindi", 0): 9, ("english", 1): 13, ("english", 0): 9}
LANGUAGES = ("hindi", "english")
EVAL_LANGUAGE = "hindi"   # evaluation is on Hindi speakers; English stays in every training fold
NOISE_MATCH_LANGUAGES = ("hindi",)  # Hindi PD/HC differ in noise floor; English is already matched

# ---- audio / preprocessing ----
SR = 16000
TARGET_LUFS = -23.0
PEAK_LIMIT = 0.99
TRIM_TOP_DB = 35.0          # librosa trim threshold for leading/trailing silence
CROP_SECONDS = 6.0          # central crop: shortest Hindi file is 5.9 s, English clips are 8 s
WIN_SECONDS = 3.0
HOP_SECONDS = 1.5
N_WINDOWS = 3               # every speaker contributes exactly 3 windows

# ---- QC ----
QC_MIN_DURATION = 3.0
QC_CLIP_WARN = 0.001
QC_CLIP_FAIL = 0.01
QC_SNR_WARN = 15.0
QC_SNR_FAIL = 6.0
QC_VOICED_WARN = 0.20
QC_VOICED_FAIL = 0.08
QC_SILENCE_DBFS = -60.0

# ---- confound mitigation ----
AUG_SNR_RANGE = (15.0, 35.0)  # random-SNR pink-noise augmentation (dB)
N_VERSIONS = 3                # versions per training speaker (k = 0 clean/matched, 1, 2 augmented)
CONFOUND_R_THRESHOLD = 0.6    # |within-class r with noise floor| above this -> feature flagged

# ---- features ----
PITCH_FLOOR = 60.0
PITCH_CEILING = 600.0

ACOUSTIC_FEATURES = [
    "f0_median_hz", "f0_sd_st", "f0_range_st",
    "jitter_local", "jitter_rap", "jitter_ppq5",
    "shimmer_local", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11",
    "hnr", "cpps", "pause_ratio", "voiced_seg_rate", "intensity_sd",
]
MFCC_FEATURES = [f"mfcc{i}_{s}" for i in range(1, 14) for s in ("mean", "sd")]
NUISANCE_FEATURES = ["duration", "noise_floor_db", "mean_loudness"]

# Feature groups (a priori, from the dataset README and the PD speech literature)
VOICE_QUALITY_FEATURES = [
    "f0_sd_st", "f0_range_st", "jitter_local", "jitter_rap", "jitter_ppq5",
    "shimmer_local", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11", "hnr", "cpps", "intensity_sd",
]
# Read (Hindi) vs spontaneous (English) speech: these differ by task, not only by disease
TASK_SENSITIVE_FEATURES = ["pause_ratio", "voiced_seg_rate"]
# f0 level mostly reflects sex/age, which are unknown here -> never a model feature
DESCRIPTIVE_ONLY = ["f0_median_hz"]

# ---- questionnaire ----
QUESTION_ITEMS = [
    "Thinking_Memory", "Mood", "Motivation", "Saliva", "Swallowing",
    "Walking_Balance", "Breath_While_Talking", "Voice_Quality",
    "Effort_in_Speaking", "Communication_Impact",
]
VOICE_ITEMS = ["Breath_While_Talking", "Voice_Quality", "Effort_in_Speaking", "Communication_Impact"]
QUESTIONNAIRE_SOURCE = ROOT / "data" / "questionnaire_hindi_source.csv"  # real Hindi answers (copied in)
QUESTIONNAIRE_CSV = ROOT / "data" / "questionnaire.csv"                  # 44 speakers, real + synthetic
QUESTIONNAIRE_REPLICATES_DIR = ROOT / "data" / "questionnaire_replicates"
# synthetic generator (fixed a priori)
Q_N_REPLICATES = 200
Q_LATENT_RHO = 0.5        # how strongly items follow the speaker's latent severity
Q_DIRICHLET_PRIOR = 0.5   # smoothing of the empirical answer distributions (per answer level)

# ---- training / evaluation (fixed before training) ----
MODELS = ("lr", "svm", "rf", "knn", "nb")
MODEL_NAMES = {"lr": "Logistic regression (L2)", "svm": "SVM (RBF kernel)",
               "rf": "Random forest (depth ≤ 3)", "knn": "k-nearest neighbours", "nb": "Gaussian Naive Bayes",
               "ens_top2": "Ensemble: top 2 (chosen in each fold)", "ens_all": "Ensemble: all 5 (soft vote)"}
# plain-language model names for the app, PDF and sidebar
PLAIN_NAMES = {"lr": "logistic regression", "svm": "SVM", "rf": "random forest", "knn": "k-NN",
               "nb": "Naive Bayes", "ens_top2": "soft-vote ensemble of the top 2 models",
               "ens_all": "soft-vote ensemble of all five models (LR, SVM, RF, k-NN, NB)"}
# soft-voting ensembles, added after the first five-model results (reported as extra comparisons)
ENSEMBLES = ("ens_top2", "ens_all")
PARAM_GRIDS = {
    "lr": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "svm": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01, 0.1]},
    "rf": {"clf__max_depth": [2, 3], "clf__min_samples_leaf": [3, 5]},
    # rows are windows (~9 per speaker), so k = 9/15/27 ≈ 1/2/3 speakers' worth of neighbours
    "knn": {"clf__n_neighbors": [9, 15, 27]},
    "nb": {"clf__var_smoothing": [1e-9, 1e-3, 1e-1]},
}
INNER_FOLDS = 4
MFCC_PCA_COMPONENTS = 5
N_BOOT = 1000
N_PERM = 1000
N_PERM_RF = 200   # random forest is ~20x slower; 200 shuffles still resolve p in steps of 0.005
N_REPEATS_KFOLD = 20
DECISION_THRESHOLD = 0.5
FUSION_W_SPEECH = 0.5
FUSED_YES_THRESHOLD = 0.25         # fixed late-fusion cut-off (kept from the first project)
QUESTIONNAIRE_FEATURES = ["q_non_motor", "q_motor_autonomic", "q_voice"]
MODELS_DIR = ROOT / "models"

# ------------------------------------------------------------------ app / inference
SPEECH_MODEL_PATH = MODELS_DIR / "speech_model.joblib"
FUSED_MODEL_PATH = MODELS_DIR / "fused_model.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
Q_ONLY_THRESHOLD = FUSED_YES_THRESHOLD   # questionnaire alone: total/40 >= 0.25 (fixed rule)
RECOMMENDATIONS = {
    "No": "No signs of Parkinson's found. Re-screen if symptoms appear.",
    "Yes": "Some signs of Parkinson's found. Please see a neurologist for a proper check-up "
           "(this is not a diagnosis).",
}
DISCLAIMER = (
    "This is a screening aid, not a diagnosis. The models were trained on only 44 speakers "
    "(22 Hindi, 22 English) and tested on 22 Hindi speakers; the speech-only model was not "
    "better than chance and the English questionnaire answers used in training were generated. "
    "Please consult a doctor for any health concern."
)
FEATURE_INFO = {   # label, unit (for the app / PDF)
    "jitter_local": ("Jitter (local)", ""), "jitter_rap": ("Jitter (RAP)", ""),
    "jitter_ppq5": ("Jitter (PPQ5)", ""), "cpps": ("Cepstral peak prominence (CPPS)", "dB"),
    "intensity_sd": ("Loudness variation (intensity SD)", "dB"),
    "hnr": ("Harmonics-to-noise ratio", "dB"), "shimmer_local": ("Shimmer (local)", ""),
    "f0_sd_st": ("Pitch variation (F0 SD)", "semitones"), "pause_ratio": ("Pause ratio", ""),
}
INFO_ONLY_FEATURES = ["hnr", "shimmer_local", "f0_sd_st", "pause_ratio"]
