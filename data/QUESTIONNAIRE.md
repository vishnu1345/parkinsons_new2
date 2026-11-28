# Questionnaire dataset

`data/questionnaire.csv` — 44 speakers × 10 items (0–4), total 0–40. Column `data_type` says whether each row is **real** or **synthetic**.

**Hindi (22): real answers** (from `data/questionnaire_hindi_source.csv`, matched by source file). **English (22): synthetic** — the KCL dataset has no questionnaire.

## How the synthetic answers were made

1. For each item, the answer distribution of real Hindi PD (or HC) speakers, lightly smoothed (+0.5 per answer level), is the target distribution for synthetic PD (or HC). So the synthetic groups are only as separable as the real ones.
2. Each English PD speaker's answers follow a latent severity built from their Hoehn & Yahr stage (all items) and UPDRS speech scores II-5 + III-18 (voice items: breath, voice quality, effort, communication). Healthy speakers get a random latent. Item–latent correlation ρ = 0.5.
3. Fixed seed 42; 200 replicates with other seeds in `data/questionnaire_replicates/` to measure how much results depend on the random draw.

Nothing about the recordings' acoustic features was used, so the questionnaire cannot leak speech-model information. For cross-validated fusion, regenerate the synthetic rows per fold from the training fold's Hindi speakers only (`src/synth_questionnaire.build(..., hindi_ref=...)`).

## Totals

| language | label | data_type | n | mean | median | min | max | share Q≥0.25 |
|---|---|---|---|---|---|---|---|---|
| english | HC | synthetic | 9 | 4.67 | 3.00 | 0 | 12 | 0.11 |
| english | PD | synthetic | 13 | 9.77 | 11.00 | 1 | 20 | 0.54 |
| hindi | HC | real | 9 | 2.89 | 2.00 | 0 | 10 | 0.11 |
| hindi | PD | real | 13 | 9.00 | 7.00 | 4 | 21 | 0.38 |

AUC of the questionnaire total (PD vs HC): english 0.76, hindi 0.87. Across 200 replicates, English AUC median 0.69 [5–95%: 0.57–0.82].

English PD sanity checks (Spearman): voice sub-score vs UPDRS speech 0.54; total vs Hoehn & Yahr 0.85.

![](../results/figures/questionnaire_totals.png)

## Mean answer per item

| ('item', '') | ('english', 'HC') | ('english', 'PD') | ('hindi', 'HC') | ('hindi', 'PD') |
|---|---|---|---|---|
| Thinking_Memory | 0.89 | 1.62 | 0.11 | 1.77 |
| Mood | 0.44 | 0.77 | 0.67 | 0.85 |
| Motivation | 0.89 | 0.31 | 0.67 | 0.46 |
| Saliva | 1.22 | 1.31 | 0.78 | 1.38 |
| Swallowing | 0.33 | 0.92 | 0.33 | 0.77 |
| Walking_Balance | 0.11 | 0.92 | 0.22 | 0.54 |
| Breath_While_Talking | 0.78 | 1.23 | 0.00 | 1.08 |
| Voice_Quality | 0.00 | 0.62 | 0.00 | 0.69 |
| Effort_in_Speaking | 0.00 | 0.77 | 0.11 | 0.69 |
| Communication_Impact | 0.00 | 1.31 | 0.00 | 0.77 |

## Caveats

- English answers are **synthetic**. Any result using them shows that the pipeline works, not real-world questionnaire accuracy. Report Hindi (real) results separately.
- The Hindi PD participants most likely knew their diagnosis when answering, so even the real answers may separate PD from HC better than they would in new people.
- The synthetic answers copy the Hindi answer patterns (Indian hospital setting) onto UK English speakers; cultural differences in how people rate symptoms are not modelled.
