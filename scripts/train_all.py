"""Stage 2: train and compare 5 models (speech-only and fused with the questionnaire).

    python scripts/train_all.py                       # full run (1000 permutations, 1000 bootstrap)
    python scripts/train_all.py --n-perm 50 --n-repeats 3   # quick check

Rules fixed BEFORE training (also printed in the report):
  * Evaluation: leave-one-Hindi-speaker-out (22 folds), all English speakers in every training fold.
  * Speech model selection: highest LOHO balanced accuracy among the 5 models that (a) beat the
    post-mitigation recording-conditions baseline and (b) have permutation p < 0.05.
    Ties -> simpler model (order: nb, lr, knn, svm, rf). None qualifies -> logistic regression.
  * Fused model selection: same rule over the 5 fused (speech + questionnaire) models. None
    qualifies -> fixed late fusion 0.5 x P(speech) + 0.5 x questionnaire total / 40.
  * Two soft-voting ensembles were added after the first five-model results and are reported as
    extra comparisons under the same rule: all five models, and the top two by inner-CV balanced
    accuracy (picked inside each fold from training speakers only). On a tie the simpler model wins,
    and ensembles count as more complex than any single model.
Every configuration is checkpointed in results/cache/runs/, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.evaluate import (Data, bootstrap_ci, cv_predict, loho_splits, metrics,  # noqa: E402
                          permutation_test, repeated_kfold)
from src.dataset import load_metadata  # noqa: E402
from src.final import fit_final  # noqa: E402
from src.synth_questionnaire import build, load_real_hindi  # noqa: E402

T0 = time.time()
LOG = []
SIMPLICITY = ["nb", "lr", "knn", "svm", "rf", "ens_top2", "ens_all"]


def log(msg):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    LOG.append(line)


def md_table(df, floatfmt=".2f"):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=config.N_PERM)
    ap.add_argument("--n-boot", type=int, default=config.N_BOOT)
    ap.add_argument("--n-repeats", type=int, default=config.N_REPEATS_KFOLD)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--reuse-hash", default="",
                    help="also accept single-model checkpoints saved under this earlier code hash "
                         "(only after checking that the code change does not affect single models)")
    args = ap.parse_args()
    for d in (config.FIG_DIR, config.MODELS_DIR, config.CACHE_DIR / "runs"):
        d.mkdir(parents=True, exist_ok=True)

    bank = pd.read_csv(config.CACHE_DIR / "feature_bank.csv").fillna({"donor": ""})
    spk = pd.read_csv(config.CACHE_DIR / "speakers.csv")
    quest = pd.read_csv(config.QUESTIONNAIRE_CSV)
    sets = json.loads((config.FEATURES_DIR / "feature_sets.json").read_text())
    data = Data(bank, spk, quest)
    VQ = sets["voice_quality"]
    QF = config.QUESTIONNAIRE_FEATURES
    hy = np.array([data.status[p] for p in data.hindi])
    log(f"Data: {len(data.pids)} speakers ({len(data.hindi)} Hindi test speakers), {len(bank)} windows; "
        f"main features {VQ}")

    src_hash = hashlib.sha256(b"".join((ROOT / "src" / f).read_bytes() for f in
                                       ("bank.py", "evaluate.py", "train.py", "normalize.py", "confounds.py"))
                              + (config.CACHE_DIR / "feature_bank.csv").read_bytes()
                              + config.QUESTIONNAIRE_CSV.read_bytes()
                              + json.dumps([config.PARAM_GRIDS, config.INNER_FOLDS, config.N_VERSIONS,
                                            config.DECISION_THRESHOLD, config.SEED]).encode()).hexdigest()[:16]
    results = {}

    def run(name, main, mfcc, model, mode="mitigated", perm=True, kfold=False, group="", with_english=True,
            q_fn=None):
        key = hashlib.sha256(repr((name, list(main), list(mfcc), model, mode, perm, kfold, with_english, q_fn is None,
                                   args.n_perm, args.n_boot, args.n_repeats, src_hash)).encode()).hexdigest()[:20]
        ck = config.CACHE_DIR / "runs" / f"{key}.joblib"
        if not ck.exists() and args.reuse_hash and model not in config.ENSEMBLES:
            old = hashlib.sha256(repr((name, list(main), list(mfcc), model, mode, perm, kfold, with_english,
                                       q_fn is None, args.n_perm, args.n_boot, args.n_repeats,
                                       args.reuse_hash)).encode()).hexdigest()[:20]
            old_ck = config.CACHE_DIR / "runs" / f"{old}.joblib"
            if old_ck.exists():
                joblib.dump(joblib.load(old_ck), ck)
        if ck.exists():
            results[name] = joblib.load(ck)
            r = results[name]["row"]
            log(f"{name:46s} BA={r['balanced_accuracy']:.3f} AUC={r['auc']:.3f} p={r['perm_p']:.4f} (checkpoint)")
            return r
        tt = time.time()
        members = None
        if model == "ens_top2":
            p, folds = cv_predict(data, main, mfcc, model, loho_splits(data, with_english), mode, q_fn=q_fn,
                                  return_folds=True)
            members = pd.Series([" + ".join(f["model"].names) for f in folds]).value_counts().to_dict()
        else:
            p = cv_predict(data, main, mfcc, model, loho_splits(data, with_english), mode, q_fn=q_fn)
        y = np.array([data.status[i] for i in p.index])
        m, c = metrics(y, p.values), bootstrap_ci(y, p.values, n=args.n_boot)
        row = {"config": name, "group": group, "model": model, "mode": mode, **m,
               "ba_ci_lo": c["ba_ci"][0], "ba_ci_hi": c["ba_ci"][1],
               "auc_ci_lo": c["auc_ci"][0], "auc_ci_hi": c["auc_ci"][1], "perm_p": np.nan,
               "members_per_fold": json.dumps(members) if members else ""}
        null = None
        slow = model == "rf" or model in config.ENSEMBLES      # ensembles contain a random forest
        n_perm = min(args.n_perm, config.N_PERM_RF) if slow else args.n_perm
        row["n_perm"] = n_perm if perm else 0
        if perm and n_perm > 0:
            row["perm_p"], null = permutation_test(data, main, mfcc, model, mode, m["balanced_accuracy"],
                                                   n_perm=n_perm, n_jobs=args.n_jobs, with_english=with_english)
        if kfold and args.n_repeats > 0:
            row.update(repeated_kfold(data, main, mfcc, model, mode, n_rep=args.n_repeats, n_jobs=args.n_jobs))
        results[name] = {"row": row, "probs": p, "null": null}
        joblib.dump(results[name], ck)
        log(f"{name:46s} BA={row['balanced_accuracy']:.3f} [{row['ba_ci_lo']:.2f}, {row['ba_ci_hi']:.2f}] "
            f"AUC={row['auc']:.3f} p={row['perm_p']:.4f} ({time.time() - tt:.0f}s)")
        return row

    # ------------------------------------------------------------ 1. baselines
    nuis = config.NUISANCE_FEATURES
    run("Recording conditions | before mitigation", nuis, [], "lr", mode="raw", group="baseline")
    run("Recording conditions | after mitigation", nuis, [], "lr", group="baseline")
    base_after = results["Recording conditions | after mitigation"]["row"]["balanced_accuracy"]

    # ------------------------------------------------------------ 2. five speech models
    for m in config.MODELS + config.ENSEMBLES:
        run(f"Speech | {config.MODEL_NAMES[m]}", VQ, [], m, kfold=True, group="speech")

    def choose(group, fallback):
        rows = [results[k]["row"] for k in results if results[k]["row"]["group"] == group]
        ok = [r for r in rows if r["balanced_accuracy"] > base_after and r["perm_p"] < 0.05]
        if not ok:
            return fallback, False, rows
        best = max(r["balanced_accuracy"] for r in ok)
        top = [r for r in ok if abs(r["balanced_accuracy"] - best) < 1e-9]
        top.sort(key=lambda r: SIMPLICITY.index(r["model"]))
        return top[0]["config"], True, rows

    chosen, chosen_ok, _ = choose("speech", f"Speech | {config.MODEL_NAMES['lr']}")
    cm = results[chosen]["row"]["model"]
    log(f"Chosen speech model: {chosen} (rule satisfied: {chosen_ok})")

    # ------------------------------------------------------------ 3. sensitivity (chosen model)
    sens = [
        ("without intensity_sd", [f for f in VQ if f != "intensity_sd"], [], "mitigated", True),
        ("without cpps", [f for f in VQ if f != "cpps"], [], "mitigated", True),
        ("+ pause_ratio (task-sensitive)", sets["voice_quality_plus_task"], [], "mitigated", True),
        ("+ MFCC (PCA 5)", VQ, sets["voice_quality_plus_mfcc"]["mfcc"], "mitigated", True),
        ("all features, no noise audit", sets["all_unaudited"], [], "mitigated", True),
        ("healthy Hindi tested on clean audio", VQ, [], "mitigated_cleantest", True),
        ("crop only (no noise matching)", VQ, [], "crop_only", True),
        ("NO mitigation (full files)", VQ, [], "none", True),
        ("Hindi-only training (no English)", VQ, [], "mitigated", False),
    ]
    for lab, main_, mfcc_, mode_, eng in sens:
        run(f"Sensitivity | {lab}", main_, mfcc_, cm, mode=mode_, perm=False, group="sensitivity", with_english=eng)

    # ------------------------------------------------------------ 4. questionnaire + fusion
    qh = data.q.loc[data.hindi, "q_total"].to_numpy() / 40
    p_speech = results[chosen]["probs"].loc[data.hindi].to_numpy()
    late = config.FUSION_W_SPEECH * p_speech + (1 - config.FUSION_W_SPEECH) * qh
    simple = {}
    for name, s, thr in [("Questionnaire only (total/40 ≥ 0.25)", qh, config.FUSED_YES_THRESHOLD),
                         ("Late fusion 0.5·P + 0.5·Q (≥ 0.25)", late, config.FUSED_YES_THRESHOLD)]:
        m_, c_ = metrics(hy, s, thr), bootstrap_ci(hy, s, n=args.n_boot, thr=thr)
        simple[name] = {"row": {"config": name, "group": "fusion_rule", "model": "rule", **m_,
                                "ba_ci_lo": c_["ba_ci"][0], "ba_ci_hi": c_["ba_ci"][1],
                                "auc_ci_lo": c_["auc_ci"][0], "auc_ci_hi": c_["auc_ci"][1], "perm_p": np.nan},
                        "probs": pd.Series(s, index=data.hindi)}
        log(f"{name:46s} BA={m_['balanced_accuracy']:.3f} AUC={m_['auc']:.3f}")
    results.update(simple)

    for m in config.MODELS + config.ENSEMBLES:
        run(f"Fused | {config.MODEL_NAMES[m]}", VQ + QF, [], m, kfold=True, group="fused")
    fused_fallback = "Late fusion 0.5·P + 0.5·Q (≥ 0.25)"
    chosen_f, fused_ok, _ = choose("fused", fused_fallback)
    log(f"Chosen fused model: {chosen_f} (rule satisfied: {fused_ok})")

    # fused sensitivity: synthetic English answers regenerated per fold from training Hindi speakers only
    meta = load_metadata()
    real_q = load_real_hindi(meta)

    def q_fold(train):
        qq = build(meta, config.SEED, hindi_ref=real_q[real_q.speaker_id.isin(train)]).set_index("speaker_id")
        return pd.DataFrame({"q_non_motor": qq[config.QUESTION_ITEMS[0:3]].sum(axis=1),
                             "q_motor_autonomic": qq[config.QUESTION_ITEMS[3:6]].sum(axis=1),
                             "q_voice": qq[config.QUESTION_ITEMS[6:10]].sum(axis=1)})
    fm0 = results[chosen_f]["row"]["model"] if fused_ok else "lr"
    run(f"Fused sensitivity | {config.MODEL_NAMES[fm0]}, English answers regenerated per fold",
        VQ + QF, [], fm0, perm=False, group="fused_sensitivity", q_fn=q_fold)
    run(f"Fused sensitivity | {config.MODEL_NAMES[fm0]}, questionnaire sub-scores only",
        QF, [], fm0, perm=False, group="fused_sensitivity")
    run(f"Fused sensitivity | {config.MODEL_NAMES[fm0]}, Hindi-only training",
        VQ + QF, [], fm0, perm=False, group="fused_sensitivity", with_english=False)

    # ------------------------------------------------------------ 5. final models
    sp_bundle = fit_final(data, VQ, [], cm, chosen, save_path=config.MODELS_DIR / "speech_model.joblib",
                          extra={"threshold": config.DECISION_THRESHOLD})
    if fused_ok:
        fm = results[chosen_f]["row"]["model"]
        fu_bundle = fit_final(data, VQ + QF, [], fm, chosen_f, save_path=config.MODELS_DIR / "fused_model.joblib",
                              extra={"threshold": config.DECISION_THRESHOLD, "kind": "learned"})
    else:
        fu_bundle = {"name": fused_fallback, "kind": "late_rule", "w_speech": config.FUSION_W_SPEECH,
                     "threshold": config.FUSED_YES_THRESHOLD}
        joblib.dump(fu_bundle, config.MODELS_DIR / "fused_model.joblib")
    log("Saved models/speech_model.joblib and models/fused_model.joblib")

    # ------------------------------------------------------------ 6. tables, figures
    allrows = pd.DataFrame([v["row"] for v in results.values()])
    allrows.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    oof = pd.DataFrame({"speaker": data.hindi, "y": hy,
                        **{k: results[k]["probs"].loc[data.hindi].to_numpy() for k in results
                           if results[k]["row"]["group"] in ("speech", "fused", "fusion_rule")}})
    oof.to_csv(config.RESULTS_DIR / "oof_predictions.csv", index=False)

    def comp_fig(group, fname, title):
        rows = allrows[allrows.group == group].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        x = np.arange(len(rows))
        for j, (col, lo, hi, lab, off) in enumerate([("balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "Balanced accuracy", -.18),
                                                     ("auc", "auc_ci_lo", "auc_ci_hi", "AUC", .18)]):
            ax.bar(x + off, rows[col], .34, label=lab, color=["#5c6bc0", "#26a69a"][j])
            ax.errorbar(x + off, rows[col], yerr=[rows[col] - rows[lo], rows[hi] - rows[col]], fmt="none", c="k", lw=1)
        ax.axhline(.5, ls="--", c="grey", lw=.8, label="chance")
        ax.axhline(base_after, ls=":", c="#c62828", lw=1, label="recording-conditions baseline (BA)")
        ax.set_xticks(x, [c.split("| ")[1] for c in rows.config], fontsize=8)
        for i, r in rows.iterrows():
            ax.text(i, 1.02, f"p={r.perm_p:.3f}" if np.isfinite(r.perm_p) else "", ha="center", fontsize=7)
        ax.set_ylim(0, 1.08); ax.set_title(title, fontsize=10); ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout(); fig.savefig(config.FIG_DIR / fname, dpi=130); plt.close(fig)
    comp_fig("speech", "model_comparison_speech.png", "Speech-only models (LOHO, 22 Hindi speakers, 95% CI)")
    comp_fig("fused", "model_comparison_fused.png", "Speech + questionnaire models (LOHO, 95% CI)")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for k in [k for k in results if results[k]["row"]["group"] == "speech"]:
        fpr, tpr, _ = roc_curve(hy, results[k]["probs"].loc[data.hindi])
        ax[0].plot(fpr, tpr, label=f"{k.split('| ')[1]} ({results[k]['row']['auc']:.2f})")
    for k in [chosen_f if fused_ok else fused_fallback, "Questionnaire only (total/40 ≥ 0.25)", chosen]:
        fpr, tpr, _ = roc_curve(hy, results[k]["probs"].loc[data.hindi])
        ax[1].plot(fpr, tpr, label=f"{k} ({results[k]['row']['auc']:.2f})")
    for a, t in zip(ax, ("Speech-only models", "Speech vs questionnaire vs fused")):
        a.plot([0, 1], [0, 1], "--", c="grey"); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
        a.set_title(t, fontsize=10); a.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "roc_curves.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, k in zip(axes, (chosen, chosen_f if fused_ok else chosen)):
        if results[k]["null"] is not None:
            a.hist(results[k]["null"], bins=20, color="grey")
            a.axvline(results[k]["row"]["balanced_accuracy"], c="r", label="observed")
            a.set_title(f"{k}\np = {results[k]['row']['perm_p']:.3f}", fontsize=8)
            a.set_xlabel("LOHO balanced accuracy under shuffled labels"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "permutation_null.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for k in (chosen, chosen_f if fused_ok else None):
        if k:
            pt, pp = calibration_curve(hy, results[k]["probs"].loc[data.hindi], n_bins=4, strategy="quantile")
            ax.plot(pp, pt, "o-", label=k.split("| ")[0] + "| " + k.split("| ")[1])
    ax.plot([0, 1], [0, 1], "--", c="grey"); ax.set_xlabel("Predicted P(PD)"); ax.set_ylabel("Observed PD fraction")
    ax.legend(fontsize=7); ax.set_title("Calibration (22 Hindi speakers)", fontsize=10)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "reliability.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------ 7. model card + report
    def row_dict(k):
        r = results[k]["row"]
        return {k2: (float(v) if isinstance(v, (float, np.floating)) else v) for k2, v in r.items()}
    card = {"speech_model": row_dict(chosen), "speech_rule_satisfied": chosen_ok,
            "fused_model": row_dict(chosen_f if fused_ok else fused_fallback), "fused_rule_satisfied": fused_ok,
            "questionnaire_only": row_dict("Questionnaire only (total/40 ≥ 0.25)"),
            "baseline_before": row_dict("Recording conditions | before mitigation"),
            "baseline_after": row_dict("Recording conditions | after mitigation"),
            "features": VQ, "fused_features": VQ + QF, "best_params_speech": sp_bundle["best_params"],
            "importance_speech": sp_bundle["importance"],
            "evaluation": "leave-one-Hindi-speaker-out (22 folds), English in every training fold",
            "trained": sp_bundle["trained"]}
    (config.MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2, default=str))

    show_cols = ["config", "balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "auc", "auc_ci_lo", "auc_ci_hi",
                 "sensitivity", "specificity", "f1", "perm_p"]

    def tbl(group, extra=()):
        d = allrows[allrows.group == group].copy()
        d["BA [95% CI]"] = [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(d.balanced_accuracy, d.ba_ci_lo, d.ba_ci_hi)]
        d["AUC [95% CI]"] = [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(d.auc, d.auc_ci_lo, d.auc_ci_hi)]
        d["CM (tp/fn/tn/fp)"] = [f"{a}/{b}/{c}/{e}" for a, b, c, e in zip(d.tp, d.fn, d.tn, d.fp)]
        cols = ["config", "BA [95% CI]", "AUC [95% CI]", "sensitivity", "specificity", "f1", "CM (tp/fn/tn/fp)", "perm_p", *extra]
        if "k5_ba_mean" in d and d.k5_ba_mean.notna().any():
            d["5-fold×20 BA"] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(d.k5_ba_mean, d.k5_ba_sd)]
            cols.append("5-fold×20 BA")
        return md_table(d[cols].rename(columns={"perm_p": "perm p"}), ".3f")

    def pairs(group):
        d = allrows[(allrows.group == group) & (allrows.model == "ens_top2")]
        if d.empty or not isinstance(d.iloc[0].get("members_per_fold"), str) or not d.iloc[0]["members_per_fold"]:
            return ""
        cnt = json.loads(d.iloc[0]["members_per_fold"])
        return ("Pairs picked by *Top 2* across the 22 folds: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])) + ".\n")

    R = ["# Training report — speech and fused models\n",
         f"Generated by `python scripts/train_all.py` ({args.n_perm} permutations, {args.n_boot} bootstrap resamples, "
         f"{args.n_repeats}×5-fold repeats, seed {config.SEED}). Runtime {time.time() - T0:.0f} s.\n",
         "## Setup\n",
         f"- **Data:** 44 speakers (Hindi 13 PD / 9 HC, English 13 PD / 9 HC). Questionnaire: `data/questionnaire.csv` "
         f"(Hindi answers collected; English answers generated, see `data/QUESTIONNAIRE.md`).\n"
         "- **Evaluation:** leave-one-Hindi-speaker-out (22 folds). The 22 English speakers are in every training fold "
         "and never tested. All metrics are over the 22 Hindi speakers.\n"
         "- **Inside every fold, on training speakers only:** per-language z-scoring, imputation, scaling, "
         "hyper-parameter search (grouped 4-fold, AUC), sigmoid calibration, choice of noise donors for Hindi HC.\n"
         f"- **Speech features (fixed before training):** {', '.join(VQ)}. Fused models add the questionnaire "
         "sub-scores (non-motor, motor/autonomic, voice), also z-scored per language.\n"
         f"- **Decision threshold:** P(PD) ≥ {config.DECISION_THRESHOLD} (rule-based questionnaire and late fusion: ≥ 0.25).\n"
         "- **Statistics:** bootstrap 95% CIs over speakers; permutation test = labels shuffled within each language, "
         f"full LOHO (incl. tuning + calibration) repeated each time ({args.n_perm} shuffles; random forest "
         f"{min(args.n_perm, config.N_PERM_RF)} because it is ~20× slower; the ensembles also use "
         f"{min(args.n_perm, config.N_PERM_RF)} because they contain a random forest).\n",
         "| Model | Hyper-parameters searched in each fold |\n|---|---|\n" + "\n".join(
             f"| {config.MODEL_NAMES[m]} | {', '.join(f'{k.split('__')[1]} ∈ {v}' for k, v in config.PARAM_GRIDS[m].items())} |"
             for m in config.MODELS) + "\n",
         "## 1. Recording-conditions baseline\n",
         "A model that only sees duration, noise floor and loudness. Before mitigation it shows how much the "
         "recording setup alone gives away; after mitigation it should be near chance.\n",
         tbl("baseline") + "\n",
         "## 2. Speech-only: five models and two ensembles\n",
         "The two soft-voting ensembles average the calibrated P(PD) of their members. *Top 2* ranks the five "
         "models by inner-CV balanced accuracy on the training speakers of each fold and keeps the best two, so "
         "the pair can change between folds (counts below). They were added after the five single models had "
         "been run, so they are extra comparisons; with seven models tested, one passing p < 0.05 by luck is "
         "more likely than with five.\n",
         tbl("speech") + "\n", pairs("speech"),
         "![](figures/model_comparison_speech.png)\n",
         f"**Selection rule (fixed in advance):** highest balanced accuracy among models that beat the post-mitigation "
         f"baseline (BA {base_after:.2f}) and have permutation p < 0.05; ties → simpler model; otherwise logistic regression.\n",
         f"**Chosen speech model: {chosen}** — " + ("meets the rule." if chosen_ok else
                                                   "**no model met the rule**, so the fallback (logistic regression) is used. "
                                                   "The speech-only result is not distinguishable from chance at p < 0.05.") + "\n",
         f"Final model hyper-parameters (refit on all 44 speakers): {sp_bundle['best_params']}. "
         + (f"Standardised weights / importances: {sp_bundle['importance']}." if sp_bundle['importance'] else "") + "\n",
         "## 3. Sensitivity checks (chosen speech model)\n", tbl("sensitivity") + "\n",
         "## 4. Questionnaire and fusion\n",
         "Rule-based (no training): questionnaire only, and late fusion 0.5·P(speech) + 0.5·total/40 with the fixed "
         "0.25 cut-off. Learned fusion: the five models trained on speech features + questionnaire sub-scores.\n",
         tbl("fusion_rule") + "\n", tbl("fused") + "\n", pairs("fused"),
         "**Fused sensitivity checks.** The English questionnaire answers were generated from the answer patterns "
         "of all 22 Hindi speakers, so in each fold the training data partly reflect the held-out speaker's own "
         "answers. Regenerating them per fold from the training Hindi speakers only removes that; the gap between "
         "the two rows is the size of the effect.\n",
         tbl("fused_sensitivity") + "\n",
         "![](figures/model_comparison_fused.png)\n",
         f"**Chosen fused model: {chosen_f if fused_ok else fused_fallback}** — " +
         ("meets the rule." if fused_ok else "no learned fused model met the rule; the fixed late fusion is used.") + "\n",
         "![](figures/roc_curves.png) ![](figures/permutation_null.png) ![](figures/reliability.png)\n",
         "## 5. Saved models\n",
         "| File | Content |\n|---|---|\n"
         f"| `models/speech_model.joblib` | {chosen}, refit on all 44 speakers (per-language z-score + calibrated model) |\n"
         f"| `models/fused_model.joblib` | {chosen_f if fused_ok else fused_fallback} |\n"
         "| `models/model_card.json` | metrics, features, hyper-parameters |\n"
         "| `results/metrics.csv`, `results/oof_predictions.csv` | every configuration; out-of-fold probabilities |\n",
         "## Log\n", "```\n" + "\n".join(LOG) + "\n```\n"]
    (config.RESULTS_DIR / "training_report.md").write_text("\n".join(R))
    log("Wrote results/training_report.md — done.")


if __name__ == "__main__":
    main()
