"""Stage 1: audio preprocessing + feature extraction for the fused Hindi + English dataset.

    python scripts/preprocess_all.py            # uses the cached feature bank if present
    python scripts/preprocess_all.py --no-cache # recompute every feature from audio

Steps
  1. validate fused_dataset/metadata.csv against the audio files (stops with a full error list)
  2. per-recording quality checks
  3. preprocessing: trim -> central 6 s crop -> -23 LUFS -> 3 windows of 3 s
  4. Hindi noise-floor matching (HC + Hindi PD background noise) and pink-noise augmentation
  5. feature extraction for every condition -> cached window-level feature bank
  6. confound checks: duration / noise floor before vs after mitigation, Hindi noise audit
  7. language/task check and per-language normalisation
  8. outputs in features/ for the training stage + results/preprocessing_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.audio_io import ffmpeg_status  # noqa: E402
from src.bank import build_bank  # noqa: E402
from src.confounds import confound_audit  # noqa: E402
from src.dataset import ValidationError, load_metadata, validate  # noqa: E402
from src.normalize import LanguageZScore  # noqa: E402

T0 = time.time()
LOG = []


def log(msg):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    LOG.append(line)


def md_table(df: pd.DataFrame, floatfmt=".2f") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("–" if not np.isfinite(v) else format(v, floatfmt))
            else:
                cells.append(str(v).replace("|", "\\|"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    for d in (config.FIG_DIR, config.CACHE_DIR, config.FEATURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    ok, msg = ffmpeg_status()
    log(msg)

    # ------------------------------------------------------------ 1. validation
    meta = load_metadata()
    try:
        info = validate(meta)
    except ValidationError as e:
        print(f"\n{e}\n\nPlease fix fused_dataset/ or tell me how to resolve it; nothing was guessed.")
        sys.exit(1)
    log(f"Dataset OK: {info}")

    # ------------------------------------------------------------ 2-5. QC, preprocessing, features
    bank, spk = build_bank(meta, n_jobs=args.n_jobs, cache=not args.no_cache, log=log)
    log(f"Feature bank: {len(bank)} windows "
        f"({bank.groupby('cond').size().to_dict()})")
    feats = config.ACOUSTIC_FEATURES + config.MFCC_FEATURES
    nan_rate = bank[feats].isna().mean()
    if (nan_rate > 0).any():
        log(f"Features with missing values: {nan_rate[nan_rate > 0].round(3).to_dict()}")
    qc_counts = spk.qc_status.value_counts().to_dict()
    log(f"QC: {qc_counts}")
    if (spk.qc_status == "fail").any():
        log(f"QC FAIL (excluded from training): {spk.pid[spk.qc_status == 'fail'].tolist()}")

    # ------------------------------------------------------------ 6. confound checks
    orig = bank[bank.cond == "orig"].groupby("pid")[feats + config.NUISANCE_FEATURES].mean()
    matched = (bank[bank.cond == "matched"].groupby(["pid", "donor"])[feats + config.NUISANCE_FEATURES]
               .mean().groupby("pid").mean())
    full = bank[bank.cond == "full"].groupby("pid")[feats].mean()
    s = spk.set_index("pid")

    rows = []
    for lang in config.LANGUAGES:
        for lab, name in ((1, "PD"), (0, "HC")):
            ids = s.index[(s.language == lang) & (s.y == lab)]
            nf_after = (matched.loc[ids, "noise_floor_db"] if (lang in config.NOISE_MATCH_LANGUAGES and lab == 0)
                        else orig.loc[ids, "noise_floor_db"])
            rows.append({"language": lang, "group": name, "n": len(ids),
                         "duration before (s)": f"{s.loc[ids, 'raw_duration'].min():.1f}–{s.loc[ids, 'raw_duration'].max():.1f}",
                         "duration after (s)": f"{s.loc[ids, 'proc_duration'].min():.1f}–{s.loc[ids, 'proc_duration'].max():.1f}",
                         "noise floor before (dB, median)": s.loc[ids, "raw_noise_floor_db"].median(),
                         "noise floor after (dB, median)": nf_after.median()})
    mit = pd.DataFrame(rows)
    log("Mitigation table built")

    def gap_p(lang, before):
        sub = s[s.language == lang]
        pdv = sub[sub.y == 1]
        hcv = sub[sub.y == 0]
        if before:
            a, b = pdv.raw_noise_floor_db, hcv.raw_noise_floor_db
        else:
            a = orig.loc[pdv.index, "noise_floor_db"]
            b = (matched.loc[hcv.index, "noise_floor_db"] if lang in config.NOISE_MATCH_LANGUAGES
                 else orig.loc[hcv.index, "noise_floor_db"])
        return a.median() - b.median(), stats.mannwhitneyu(a, b).pvalue
    gaps = {lang: {"before": gap_p(lang, True), "after": gap_p(lang, False)} for lang in config.LANGUAGES}
    dur_p = {lang: stats.mannwhitneyu(s[(s.language == lang) & (s.y == 1)].raw_duration,
                                      s[(s.language == lang) & (s.y == 0)].raw_duration).pvalue
             for lang in config.LANGUAGES}

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j, (col_b, col_a, lab) in enumerate([("raw_duration", "proc_duration", "Duration (s)"),
                                             ("raw_noise_floor_db", None, "Noise floor (dB)")]):
        data, labels = [], []
        for lang in config.LANGUAGES:
            for y_, nm in ((1, "PD"), (0, "HC")):
                ids = s.index[(s.language == lang) & (s.y == y_)]
                data.append(s.loc[ids, col_b]); labels.append(f"{lang[:2]} {nm}\nbefore")
                if col_a:
                    after = s.loc[ids, col_a]
                elif lang in config.NOISE_MATCH_LANGUAGES and y_ == 0:
                    after = matched.loc[ids, "noise_floor_db"]
                else:
                    after = orig.loc[ids, "noise_floor_db"]
                data.append(after); labels.append(f"{lang[:2]} {nm}\nafter")
        bp = ax[j].boxplot(data, tick_labels=labels, patch_artist=True)
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor("#ef9a9a" if "PD" in labels[i] else "#90caf9")
            b.set_alpha(.5 if "before" in labels[i] else 1)
        ax[j].set_ylabel(lab); ax[j].tick_params(axis="x", labelsize=7)
    fig.suptitle("Recording-condition confounds before vs after mitigation (hi = Hindi, en = English)")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "confounds_before_after.png", dpi=130); plt.close(fig)

    # Hindi noise audit: within-class correlation with noise floor (only Hindi has the confound)
    hi = s.index[s.language == "hindi"]
    aud_df = orig.loc[hi].join(s.loc[hi, ["y"]])
    audit = confound_audit(aud_df, config.ACOUSTIC_FEATURES + config.MFCC_FEATURES)
    hc_hi = s.index[(s.language == "hindi") & (s.y == 0)]
    shift = {}
    for f in feats:
        c, n = orig.loc[hc_hi, f], matched.loc[hc_hi, f]
        sd = np.nanstd(np.concatenate([c, n])) + 1e-12
        shift[f] = float(np.nanmean(n.values - c.values) / sd)
    audit["noise_shift_sd"] = audit.feature.map(shift)
    flagged = audit.feature[audit.flagged].tolist()
    audit.to_csv(config.RESULTS_DIR / "confound_audit.csv", index=False)
    log(f"Hindi noise audit flagged: {flagged}")

    # ------------------------------------------------------------ 7. language / task check
    spk_feat = orig.join(s[["language", "y"]])
    lang_rows = []
    for f in config.ACOUSTIC_FEATURES:
        hc = spk_feat[spk_feat.y == 0]
        d_lang = cohen_d(hc[hc.language == "hindi"][f], hc[hc.language == "english"][f])
        lang_rows.append({"feature": f, "Hindi HC vs English HC (d)": d_lang,
                          "PD vs HC, Hindi (d)": cohen_d(spk_feat[(spk_feat.language == "hindi") & (spk_feat.y == 1)][f],
                                                         spk_feat[(spk_feat.language == "hindi") & (spk_feat.y == 0)][f]),
                          "PD vs HC, English (d)": cohen_d(spk_feat[(spk_feat.language == "english") & (spk_feat.y == 1)][f],
                                                           spk_feat[(spk_feat.language == "english") & (spk_feat.y == 0)][f]),
                          "noise flagged": f in flagged,
                          "task-sensitive": f in config.TASK_SENSITIVE_FEATURES})
    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(config.RESULTS_DIR / "language_task_check.csv", index=False)

    z = LanguageZScore(config.ACOUSTIC_FEATURES).fit_transform(spk_feat.reset_index())
    show = [f for f in config.VOICE_QUALITY_FEATURES + config.TASK_SENSITIVE_FEATURES]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax_, df_, ttl in ((axes[0], spk_feat.reset_index(), "raw (z-scored over all speakers)"),
                          (axes[1], z, "after per-language z-scoring")):
        if ttl.startswith("raw"):
            df_ = df_.copy()
            df_[show] = (df_[show] - df_[show].mean()) / df_[show].std(ddof=0)
        for i, f in enumerate(show):
            for j, (lang, y_, col, mk) in enumerate([("hindi", 0, "#1565c0", "o"), ("hindi", 1, "#c62828", "o"),
                                                     ("english", 0, "#1565c0", "^"), ("english", 1, "#c62828", "^")]):
                v = df_[(df_.language == lang) & (df_.y == y_)][f]
                ax_.scatter(np.full(len(v), i + (j - 1.5) * 0.17), v, s=10, c=col, marker=mk, alpha=.7,
                            label=f"{lang} {'PD' if y_ else 'HC'}" if i == 0 else None)
        ax_.axhline(0, color="grey", lw=.5); ax_.set_ylabel("z"); ax_.set_title(ttl, fontsize=10)
    axes[0].legend(fontsize=7, ncol=4)
    axes[1].set_xticks(range(len(show)), show, rotation=45, ha="right", fontsize=8)
    fig.suptitle("Speaker-level features by language and group (o Hindi, ^ English; blue HC, red PD)")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "features_by_language.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------ 8. outputs for training
    keep_ids = s.index[s.qc_status != "fail"]
    out = spk_feat.loc[keep_ids].join(s[["file", "qc_status"]]).reset_index().rename(columns={"index": "pid"})
    out.to_csv(config.FEATURES_DIR / "speaker_features.csv", index=False)
    bank[bank.pid.isin(keep_ids)].to_csv(config.FEATURES_DIR / "window_features.csv", index=False)
    voice = [f for f in config.VOICE_QUALITY_FEATURES if f not in flagged]
    mfcc = [f for f in config.MFCC_FEATURES if f not in flagged]
    sets = {
        "voice_quality": voice,
        "voice_quality_plus_task": voice + [f for f in config.TASK_SENSITIVE_FEATURES if f not in flagged],
        "voice_quality_plus_mfcc": {"main": voice, "mfcc": mfcc},
        "all_unaudited": [f for f in config.ACOUSTIC_FEATURES if f not in config.DESCRIPTIVE_ONLY],
        "nuisance": config.NUISANCE_FEATURES,
        "noise_flagged": flagged,
        "notes": {
            "normalisation": "z-score each feature within language, fitted on training speakers only "
                             "(src/normalize.py, LanguageZScore)",
            "evaluation": "leave-one-Hindi-speaker-out; all English speakers in every training fold",
            "noise_matching": "Hindi HC rows: use cond in {matched, matched_aug} with donors from the "
                              "training fold only; test Hindi HC = mean over training-PD donors",
            "conditions": "orig/orig_aug for PD and English HC; matched/matched_aug for Hindi HC; "
                          "full = no-mitigation comparison only",
        },
    }
    (config.FEATURES_DIR / "feature_sets.json").write_text(json.dumps(sets, indent=2))
    log(f"Wrote features/ (speakers kept: {len(keep_ids)} of {len(s)})")

    # ------------------------------------------------------------ report
    data_tbl = s.reset_index()[["pid", "language", "y", "qc_status", "qc_snr_db", "qc_voiced_fraction",
                                "raw_duration", "raw_noise_floor_db"]].rename(
        columns={"y": "label", "qc_snr_db": "SNR (dB)", "qc_voiced_fraction": "voiced",
                 "raw_duration": "duration (s)", "raw_noise_floor_db": "noise floor (dB)"})
    data_tbl["label"] = data_tbl.label.map({1: "PD", 0: "HC"})
    aud_show = audit.assign(**{"|r| max": audit[["r_healthy", "r_pd"]].abs().max(axis=1)})
    aud_show = aud_show[aud_show.feature.isin(config.ACOUSTIC_FEATURES) | aud_show.flagged][
        ["feature", "r_healthy", "r_pd", "noise_shift_sd", "flagged"]]

    R = ["# Preprocessing report — fused Hindi + English dataset\n",
         f"Generated by `python scripts/preprocess_all.py` in {time.time() - T0:.0f} s (seed {config.SEED}).\n",
         "## 1. Data\n",
         f"{info['n_speakers']} speakers, one recording each: {info['counts']}. All files 16 kHz mono 16-bit "
         "WAV. Validation checked: required columns, unique speaker IDs, label ↔ folder ↔ label_int, language ↔ "
         "file prefix, every file listed and present, sample format, duration vs metadata, and identical audio "
         "(PCM hash). All passed.\n",
         f"Quality checks: {qc_counts}. A `fail` would exclude the speaker; `warn` is kept.\n",
         md_table(data_tbl, ".1f") + "\n",
         "## 2. Preprocessing\n",
         "| Step | Setting | Why |\n|---|---|---|\n"
         "| Silence trim | 35 dB below peak | Remove leading/trailing silence |\n"
         f"| Central crop | {config.CROP_SECONDS:.0f} s | Same amount of audio per speaker: removes the Hindi duration confound |\n"
         f"| Loudness | {config.TARGET_LUFS:.0f} LUFS, peak ≤ {config.PEAK_LIMIT} | Same level for all recordings |\n"
         f"| Windows | {config.N_WINDOWS} × {config.WIN_SECONDS:.0f} s | Every speaker contributes exactly 3 windows |\n"
         "| Noise-floor matching | Hindi HC + background noise from Hindi PD pauses, gain set so floors match | Removes the Hindi noise confound; donors restricted to the training fold at training time |\n"
         f"| Augmentation | 2 extra copies with pink noise at {config.AUG_SNR_RANGE[0]:.0f}–{config.AUG_SNR_RANGE[1]:.0f} dB SNR | Robustness to recording noise |\n"
         "| Denoising | MFCC path only | Spectral denoising distorts jitter/shimmer/HNR/CPPS |\n",
         f"Feature bank: {len(bank)} windows — " + ", ".join(f"{k}: {v}" for k, v in bank.groupby('cond').size().items()) + ".\n",
         "## 3. Features (per 3 s window, then averaged per speaker)\n",
         "| Group | Features |\n|---|---|\n"
         f"| Pitch variation | f0_sd_st, f0_range_st (semitones) |\n"
         f"| Jitter | jitter_local, jitter_rap, jitter_ppq5 |\n"
         f"| Shimmer | shimmer_local, shimmer_apq3, shimmer_apq5, shimmer_apq11 |\n"
         f"| Noise / periodicity | hnr, cpps |\n"
         f"| Loudness variation | intensity_sd |\n"
         f"| Timing (task-sensitive) | pause_ratio, voiced_seg_rate |\n"
         f"| Spectral | MFCC 1–13 mean and SD (26) |\n"
         f"| Recording conditions (never model inputs) | duration, noise_floor_db, mean_loudness |\n"
         "f0_median_hz is kept for description only (it mostly reflects sex/age, which are unknown).\n",
         "## 4. Confounds before vs after mitigation\n",
         md_table(mit, ".1f") + "\n",
         "Median noise-floor gap PD − HC (Mann-Whitney p): " + "; ".join(
             f"{lang}: before {g['before'][0]:+.1f} dB (p={g['before'][1]:.3f}), after {g['after'][0]:+.1f} dB "
             f"(p={g['after'][1]:.3f})" for lang, g in gaps.items()) + ".\n",
         "Duration PD vs HC before cropping (Mann-Whitney p): " + "; ".join(
             f"{lang}: p={p:.3f}" for lang, p in dur_p.items()) + ". After cropping every speaker has 6 s "
         "(except the one 5.9 s Hindi HC file).\n",
         "![](figures/confounds_before_after.png)\n",
         "## 5. Hindi noise audit\n",
         "Within-class Pearson r of each feature with the noise floor, Hindi speakers only (English PD and HC "
         f"already share a noise floor). |r| > {config.CONFOUND_R_THRESHOLD} → flagged and excluded from the "
         "main feature sets. `noise_shift_sd` = how much adding PD-room noise moves Hindi HC values (SD units).\n",
         md_table(aud_show, ".2f") + "\n",
         f"**Flagged:** {', '.join(flagged) if flagged else 'none'}.\n",
         "## 6. Language and task\n",
         "Cohen's d between groups (speaker means). Large Hindi-HC vs English-HC differences are corpus/task "
         "effects (language, read vs spontaneous speech, microphone), not disease. This is why features are "
         "z-scored within language before pooling. The PD-vs-HC columns are descriptive only and were **not** "
         "used to choose features.\n",
         md_table(lang_df, ".2f") + "\n",
         "![](figures/features_by_language.png)\n",
         "## 7. Outputs for the training stage\n",
         "| File | Content |\n|---|---|\n"
         "| `features/window_features.csv` | every window × condition (orig, orig_aug, matched, matched_aug, full) with pid, language, y, donor, k |\n"
         "| `features/speaker_features.csv` | one row per speaker: mean of the 3 clean windows (cond = orig) |\n"
         "| `features/feature_sets.json` | a-priori candidate feature sets after the noise audit + usage notes |\n"
         "| `results/confound_audit.csv`, `results/language_task_check.csv` | the tables above |\n",
         "Candidate feature sets:\n",
         "\n".join(f"- **{k}**: {', '.join(v) if isinstance(v, list) else ', '.join(v['main']) + ' + ' + str(len(v['mfcc'])) + ' MFCC values'}"
                   for k, v in sets.items() if k not in ("notes", "noise_flagged")) + "\n",
         "Rules for training (from the dataset README): evaluate leave-one-Hindi-speaker-out with every English "
         "speaker in each training fold; fit the per-language z-scoring, scaling, tuning and noise donors on the "
         "training fold only; never use duration/noise_floor/mean_loudness/language as model inputs.\n",
         "## Log\n", "```\n" + "\n".join(LOG) + "\n```\n"]
    (config.RESULTS_DIR / "preprocessing_report.md").write_text("\n".join(R))
    log("Wrote results/preprocessing_report.md — done.")


if __name__ == "__main__":
    main()
