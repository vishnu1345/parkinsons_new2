"""Build data/questionnaire.csv: real Hindi answers + synthetic English answers (+ 200 replicates).

    python scripts/generate_questionnaire.py                  # real Hindi + synthetic English
    python scripts/generate_questionnaire.py --all-synthetic  # synthesise Hindi too (demo only)

Every row carries data_type = real | synthetic. See src/synth_questionnaire.py for the method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.dataset import load_metadata  # noqa: E402
from src.synth_questionnaire import build, load_real_hindi  # noqa: E402


def check(q: pd.DataFrame, meta: pd.DataFrame, real: pd.DataFrame, all_syn: bool):
    errs = []
    if len(q) != len(meta) or set(q.speaker_id) != set(meta.speaker_id):
        errs.append("questionnaire does not cover exactly the 44 speakers")
    if not q[config.QUESTION_ITEMS].isin(range(5)).all().all():
        errs.append("answer outside 0-4")
    if (q[config.QUESTION_ITEMS].sum(axis=1) != q.questionnaire_total).any():
        errs.append("totals do not match item sums")
    if not all_syn:
        r = q[q.data_type == "real"].set_index("speaker_id")[config.QUESTION_ITEMS]
        if not r.equals(real.set_index("speaker_id").loc[r.index, config.QUESTION_ITEMS]):
            errs.append("real Hindi answers were changed")
    if (q.y != q.label.map({"PD": 1, "HC": 0})).any():
        errs.append("y does not match label")
    if errs:
        raise SystemExit("Questionnaire check failed: " + "; ".join(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-synthetic", action="store_true")
    ap.add_argument("--replicates", type=int, default=config.Q_N_REPLICATES)
    args = ap.parse_args()
    meta = load_metadata()
    real = load_real_hindi(meta)

    q = build(meta, config.SEED, all_synthetic=args.all_synthetic)
    check(q, meta, real, args.all_synthetic)
    config.QUESTIONNAIRE_CSV.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(config.QUESTIONNAIRE_CSV, index=False)

    rep_dir = config.QUESTIONNAIRE_REPLICATES_DIR
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_stats = []
    for r in range(args.replicates):
        qr = build(meta, config.SEED + 1 + r, all_synthetic=args.all_synthetic)
        check(qr, meta, real, args.all_synthetic)
        qr.to_csv(rep_dir / f"questionnaire_rep{r:03d}.csv", index=False)
        en = qr[qr.language == "english"]
        rep_stats.append({"auc_english": roc_auc_score(en.y, en.questionnaire_total),
                          "mean_total_en_pd": en[en.y == 1].questionnaire_total.mean(),
                          "mean_total_en_hc": en[en.y == 0].questionnaire_total.mean()})
    rs = pd.DataFrame(rep_stats)

    # ---- summary
    grp = (q.groupby(["language", "label", "data_type"]).questionnaire_total
           .agg(n="size", mean="mean", median="median", min="min", max="max").reset_index())
    grp["share Q≥0.25"] = q.groupby(["language", "label", "data_type"]).questionnaire_total.apply(
        lambda t: (t >= 10).mean()).to_numpy()
    aucs = {lang: roc_auc_score(g.y, g.questionnaire_total) for lang, g in q.groupby("language")}
    item_tbl = q.groupby(["language", "label"])[config.QUESTION_ITEMS].mean().T.round(2)
    en_pd = q[(q.language == "english") & (q.y == 1)].merge(
        meta[["speaker_id", "hoehn_yahr", "updrs_ii5", "updrs_iii18"]], on="speaker_id")
    voice = en_pd[config.VOICE_ITEMS].sum(axis=1)
    rho_speech = stats.spearmanr(voice, en_pd.updrs_ii5 + en_pd.updrs_iii18).correlation
    rho_hy = stats.spearmanr(en_pd.questionnaire_total, en_pd.hoehn_yahr).correlation

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = [("hindi", "PD"), ("hindi", "HC"), ("english", "PD"), ("english", "HC")]
    data = [q[(q.language == l) & (q.label == b)].questionnaire_total for l, b in groups]
    bp = ax.boxplot(data, tick_labels=[f"{l}\n{b} ({'real' if (l == 'hindi' and not args.all_synthetic) else 'synthetic'})"
                                       for l, b in groups], patch_artist=True)
    for b, (_, lab) in zip(bp["boxes"], groups):
        b.set_facecolor("#ef9a9a" if lab == "PD" else "#90caf9")
    for i, d in enumerate(data):
        ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-.12, .12, len(d)), d, s=12, c="k", zorder=3)
    ax.axhline(10, ls="--", c="grey", lw=.8)
    ax.set_ylabel("Questionnaire total (0–40)"); ax.set_title("Questionnaire totals by language and group")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "questionnaire_totals.png", dpi=130); plt.close(fig)

    def md(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    R = ["# Questionnaire dataset\n",
         "`data/questionnaire.csv` — 44 speakers × 10 items (0–4), total 0–40. Column `data_type` says "
         "whether each row is **real** or **synthetic**.\n",
         ("All rows are SYNTHETIC (--all-synthetic)." if args.all_synthetic else
          "**Hindi (22): real answers** (from `data/questionnaire_hindi_source.csv`, matched by source file). "
          "**English (22): synthetic** — the KCL dataset has no questionnaire.") + "\n",
         "## How the synthetic answers were made\n",
         "1. For each item, the answer distribution of real Hindi PD (or HC) speakers, lightly smoothed "
         f"(+{config.Q_DIRICHLET_PRIOR} per answer level), is the target distribution for synthetic PD (or HC). So the "
         "synthetic groups are only as separable as the real ones.\n"
         "2. Each English PD speaker's answers follow a latent severity built from their Hoehn & Yahr stage "
         "(all items) and UPDRS speech scores II-5 + III-18 (voice items: breath, voice quality, effort, "
         f"communication). Healthy speakers get a random latent. Item–latent correlation ρ = {config.Q_LATENT_RHO}.\n"
         f"3. Fixed seed {config.SEED}; {args.replicates} replicates with other seeds in "
         "`data/questionnaire_replicates/` to measure how much results depend on the random draw.\n",
         "Nothing about the recordings' acoustic features was used, so the questionnaire cannot leak "
         "speech-model information. For cross-validated fusion, regenerate the synthetic rows per fold "
         "from the training fold's Hindi speakers only (`src/synth_questionnaire.build(..., hindi_ref=...)`).\n",
         "## Totals\n", md(grp), "",
         "AUC of the questionnaire total (PD vs HC): " + ", ".join(f"{k} {v:.2f}" for k, v in aucs.items()) +
         f". Across {args.replicates} replicates, English AUC median {rs.auc_english.median():.2f} "
         f"[5–95%: {rs.auc_english.quantile(.05):.2f}–{rs.auc_english.quantile(.95):.2f}].\n",
         f"English PD sanity checks (Spearman): voice sub-score vs UPDRS speech {rho_speech:.2f}; "
         f"total vs Hoehn & Yahr {rho_hy:.2f}.\n",
         "![](../results/figures/questionnaire_totals.png)\n",
         "## Mean answer per item\n", md(item_tbl.reset_index().rename(columns={"index": "item"})), "",
         "## Caveats\n",
         "- English answers are **synthetic**. Any result using them shows that the pipeline works, not "
         "real-world questionnaire accuracy. Report Hindi (real) results separately.\n"
         "- The Hindi PD participants most likely knew their diagnosis when answering, so even the real "
         "answers may separate PD from HC better than they would in new people.\n"
         "- The synthetic answers copy the Hindi answer patterns (Indian hospital setting) onto UK English "
         "speakers; cultural differences in how people rate symptoms are not modelled.\n"]
    (ROOT / "data" / "QUESTIONNAIRE.md").write_text("\n".join(R))
    print("\n".join(R[6:9]))
    print(grp.to_string(index=False))


if __name__ == "__main__":
    main()
