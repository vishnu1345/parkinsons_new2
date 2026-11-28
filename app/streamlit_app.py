"""Streamlit app: voice + questionnaire Parkinson's screening (Hindi / English).

    streamlit run app/streamlit_app.py

Nothing is stored: uploads/recordings are written to a temporary directory only for decoding and
deleted immediately after analysis. The models are loaded, never trained.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.audio_io import ffmpeg_status  # noqa: E402
from src.inference import COLORS, load_card, load_models, run_screening  # noqa: E402
from src.questionnaire import OPTIONS, OPTIONS_HI, QUESTIONS  # noqa: E402

st.set_page_config(page_title="PD voice screening", page_icon="🎙️", layout="wide")

READ_SENTENCE = {
    "english": "Today the weather is pleasant. In the morning I went for a walk in the park, "
               "and then I had tea with my family.",
    "hindi": "आज मौसम सुहावना है। सुबह मैं पार्क में टहलने गया, और फिर मैंने अपने परिवार के साथ चाय पी।",
}


@st.cache_resource
def get_models():
    return load_models()


def _metric_line(name, m, p=True):
    s = (f"- **{name}:** BA **{m['balanced_accuracy']:.2f}** ({m['ba_ci_lo']:.2f}–{m['ba_ci_hi']:.2f}), "
         f"AUC {m['auc']:.2f}")
    if p and m.get("perm_p") == m.get("perm_p"):   # not NaN
        s += f", permutation p = {m['perm_p']:.3f}"
    return s


def _plain(m):
    return config.PLAIN_NAMES.get(m.get("model"), m.get("model", "?"))


def about_sidebar(card):
    st.sidebar.header("About the models")
    if not card:
        st.sidebar.warning("models/model_card.json not found. Run `python scripts/train_all.py`.")
        return
    st.sidebar.markdown(
        f"Five models and two soft-vote ensembles compared (logistic regression, SVM, random forest, "
        f"k-NN, Naive Bayes; all five averaged; top two averaged). "
        f"Chosen: **{_plain(card['fused_model'])}** for speech + questionnaire, "
        f"**{_plain(card['speech_model'])}** for speech only.\n\n"
        f"Voice features: {', '.join(card['features'])}. The fused model adds the three "
        f"questionnaire sub-scores.\n\n"
        f"Tested {card['evaluation']} — 22 Hindi test speakers:")
    st.sidebar.markdown("\n".join([
        _metric_line("Fused (speech + questionnaire)", card["fused_model"]),
        _metric_line("Speech only", card["speech_model"]),
        _metric_line("Questionnaire only", card["questionnaire_only"], p=False)]))
    if not card.get("speech_rule_satisfied"):
        st.sidebar.warning("The speech-only model was **not** better than chance (p ≥ 0.05). "
                           "Answer the questionnaire for a meaningful result.")
    st.sidebar.caption(
        f"Recording-conditions-only baseline: BA {card['baseline_before']['balanced_accuracy']:.2f} "
        f"before vs {card['baseline_after']['balanced_accuracy']:.2f} after noise matching.")
    with st.sidebar.expander("Known limitations"):
        st.markdown(
            "- Only 44 training speakers; results are tested on 22 Hindi speakers.\n"
            "- English questionnaire answers used in training were generated, not collected.\n"
            "- Most of the fused model's accuracy comes from the questionnaire (voice sub-score).\n"
            "- Hindi recordings came from a hospital, English from a different corpus and task; "
            "a new microphone or room can shift the voice features.\n"
            "- Not validated for diagnosis.")
    st.sidebar.caption(f"Trained {card['trained']}.")


def plot_wave_pitch(sp):
    fig, ax = plt.subplots(2, 1, figsize=(8, 3.6))
    w = np.asarray(sp["waveform"])
    ax[0].plot(np.linspace(0, sp["duration"], len(w)), w, lw=.5)
    ax[0].set_title("Waveform (full recording)", fontsize=9)
    ax[0].set_yticks([])
    if sp.get("pitch_t"):
        ax[1].plot(sp["pitch_t"], sp["pitch_f0"], ".", ms=2)
        ax[1].set_ylabel("F0 (Hz)", fontsize=8)
        ax[1].set_title("Pitch contour (central 6 s analysed)", fontsize=9)
    ax[1].set_xlabel("Time (s)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_gauge(score, t):
    fig, ax = plt.subplots(figsize=(8, 1.2))
    for (b0, b1), name in zip([(0, t), (t, 1)], ("No", "Yes")):
        ax.barh(0, b1 - b0, left=b0, color=COLORS[name], alpha=.85)
        ax.text((b0 + b1) / 2, 0, name, ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.plot([score], [0.55], marker="v", ms=14, color="black")
    ax.set_xlim(0, 1); ax.set_ylim(-.5, .8); ax.set_yticks([])
    ax.set_xticks(sorted({0, t, 1}))
    fig.tight_layout()
    return fig


def main():
    st.title("🎙️ Parkinson's voice & questionnaire screening")
    st.error("**Screening aid, not a diagnosis.** Trained on 44 speakers. "
             "Always consult a doctor about health concerns.", icon="⚠️")
    ok, msg = ffmpeg_status()
    if not ok:
        st.warning(msg + " WAV and FLAC files will still work.")
    about_sidebar(load_card())
    try:
        models = get_models()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    c1, c2 = st.columns(2)
    pid = c1.text_input("Participant ID (optional)", max_chars=40)
    language = c2.radio("Language of the recording", ["hindi", "english"], horizontal=True,
                        format_func=lambda s: {"hindi": "Hindi / हिंदी", "english": "English"}[s],
                        help="The voice features are compared with training speakers of the same language.")

    st.header("1 · Speech recording")
    st.markdown("- Sit in a **quiet room**; hold the phone **15–20 cm** from your mouth.\n"
                "- Read the sentence below **naturally** for **6–10 seconds**.")
    st.info(READ_SENTENCE[language])
    tab_rec, tab_up = st.tabs(["Record in browser", "Upload a file"])
    with tab_rec:
        rec = st.audio_input("Record your voice")
    with tab_up:
        up = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "opus", "ogg", "flac", "webm"])
    audio = up if up is not None else rec

    st.header("2 · Questionnaire")
    skip_q = st.checkbox("Skip the questionnaire")
    answers = {}
    if not skip_q:
        st.caption("0 = Never/Normal · 1 = Slight · 2 = Mild · 3 = Moderate · 4 = Severe.")
        for i, (key, title, en, hi) in enumerate(QUESTIONS, 1):
            st.markdown(f"**{i}. {title}** — {en}  \n<span style='color:gray'>{hi}</span>",
                        unsafe_allow_html=True)
            answers[key] = st.radio(title, options=list(OPTIONS), index=0, horizontal=True, key=key,
                                    format_func=lambda v: f"{v} · {OPTIONS[v]} / {OPTIONS_HI[v]}",
                                    label_visibility="collapsed")

    if st.button("Analyse", type="primary"):
        if audio is None and skip_q:
            st.warning("Please provide a recording, the questionnaire, or both.")
            st.stop()
        with st.spinner("Analysing…"):
            with tempfile.TemporaryDirectory() as td:  # deleted on exit: nothing is stored
                path = None
                if audio is not None:
                    suffix = Path(getattr(audio, "name", "rec.wav")).suffix or ".wav"
                    path = Path(td) / f"input{suffix}"
                    path.write_bytes(audio.getvalue())
                try:
                    st.session_state["result"] = run_screening(path, None if skip_q else answers,
                                                               language, models, pid)
                except Exception as e:  # noqa: BLE001
                    st.session_state.pop("result", None)
                    st.error(f"Analysis failed: {e}")
    res = st.session_state.get("result")
    if res:
        show_result(res)


def show_result(res):
    st.header("3 · Result")
    d = res["decision"]
    st.markdown(f"<div style='background:{d['color']};color:white;padding:14px;border-radius:8px;"
                f"font-size:1.4em'><b>Signs of Parkinson's: {d['band']}</b> &nbsp;·&nbsp; "
                f"score {d['score']:.2f} (cut-off {d['threshold']:.2f})</div>", unsafe_allow_html=True)
    st.pyplot(plot_gauge(d["score"], d["threshold"]))
    st.markdown(f"**Recommendation:** {d['recommendation']}  \n**Inputs used:** {d['inputs_used']}  \n"
                f"**Method:** {d['method']}")
    for n in res["notes"]:
        st.warning(n)
    c1, c2 = st.columns(2)
    sp = res.get("speech")
    with c1:
        st.subheader("Speech")
        if sp:
            qc = sp["qc"]
            {"pass": st.success, "warn": st.warning, "fail": st.error}[qc["status"]](
                f"Quality check: {qc['status'].upper()} — " + " ".join(qc["reasons"]))
            if sp.get("p_speech") is not None:
                m1, m2 = st.columns(2)
                m1.metric("Speech-only P(PD)", f"{sp['p_speech']:.2f}")
                if res.get("p_fused") is not None:
                    m2.metric("Fused P(PD)", f"{res['p_fused']:.2f}")
            st.pyplot(plot_wave_pitch(sp))
        else:
            st.write("No recording provided.")
    with c2:
        st.subheader("Questionnaire")
        q = res.get("questionnaire")
        if q:
            st.metric("Total", f"{q['total']} / 40", help=f"Q = {q['Q']:.2f}")
            st.table(pd.DataFrame([{"Sub-score": {"non_motor": "non-motor", "motor_autonomic": "motor / autonomic"}.get(k, k), "Score": f"{v['score']} / {v['max']}"}
                                   for k, v in q["subscores"].items()]))
        else:
            st.write("Skipped.")
    if sp and sp.get("feature_summary"):
        st.subheader(f"Voice features vs. healthy {res['language'].capitalize()} speakers")
        st.dataframe(pd.DataFrame([{"Feature": f["label"], "Yours": round(f["value"], 3),
                                    "Healthy 10th–90th pct": f"{f['p10']:.3g} – {f['p90']:.3g}",
                                    "Position": f["position"],
                                    "Used by model": "yes" if f["used_by_model"] else "info only"}
                                   for f in sp["feature_summary"]]), hide_index=True)
    st.download_button("Download PDF report", data=res["pdf"], file_name="pd_screening_report.pdf",
                       mime="application/pdf")
    st.caption(res["disclaimer"])


main()
