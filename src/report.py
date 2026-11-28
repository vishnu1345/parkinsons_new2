"""PDF risk report (ReportLab)."""
from __future__ import annotations

import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SUB_LABELS = {"non_motor": "Non-motor (items 1–3)", "motor_autonomic": "Motor / autonomic (items 4–6)",
              "voice": "Voice (items 7–10)"}


def build_pdf(r: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Parkinson's voice screening report")
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8.5, leading=11)
    fu = r["decision"]
    el = [Paragraph("Parkinson's Disease Voice &amp; Questionnaire Screening Report", ss["Title"]),
          Paragraph(f"Date: {r['date']}" + (f" &nbsp;&nbsp; Participant ID: {r['participant_id']}"
                                            if r.get("participant_id") else ""), ss["BodyText"]),
          Spacer(1, 6)]
    risk = Table([[f"Signs of Parkinson's: {fu['band'].upper()}", f"Score: {fu['score']:.2f} (cut-off {fu['threshold']:.2f})"]],
                 colWidths=[95 * mm, 75 * mm])
    risk.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fu["color"])),
                              ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                              ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                              ("FONTSIZE", (0, 0), (-1, -1), 14), ("LEADING", (0, 0), (-1, -1), 18),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                              ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    el += [risk, Spacer(1, 6),
           Paragraph(f"<b>Recommendation:</b> {fu['recommendation']}", ss["BodyText"]),
           Paragraph(f"<b>Inputs used:</b> {fu['inputs_used']}", ss["BodyText"]),
           Paragraph(f"<b>Language:</b> {r['language'].capitalize()} &nbsp;&nbsp; <b>Method:</b> {fu['method']}",
                     ss["BodyText"]),
           Paragraph("Result: Yes if score ≥ cut-off, otherwise No. With a recording the score is the "
                     "model's probability of PD (cut-off 0.50); with the questionnaire alone it is "
                     "total / 40 (cut-off 0.25).", small),
           Spacer(1, 8)]

    rows = [["Component", "Value"]]
    sp = r.get("speech")
    if sp and sp.get("p_speech") is not None:
        rows.append(["Speech model P(PD)", f"{sp['p_speech']:.2f} (mean of {sp['n_windows']} windows)"])
    else:
        rows.append(["Speech model P(PD)", "not available"])
    if r.get("p_fused") is not None:
        rows.append(["Fused model P(PD)", f"{r['p_fused']:.2f}"])
    q = r.get("questionnaire")
    if q:
        rows.append(["Questionnaire total", f"{q['total']} / 40 (Q = {q['Q']:.2f})"])
        for k, v in q["subscores"].items():
            rows.append([f"  {SUB_LABELS[k]}", f"{v['score']} / {v['max']}"])
    else:
        rows.append(["Questionnaire", "skipped"])
    t = Table(rows, colWidths=[85 * mm, 85 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    el += [t, Spacer(1, 8)]

    if sp:
        el.append(Paragraph("<b>Recording quality checks</b>", ss["Heading4"]))
        el.append(Paragraph(f"Status: {sp['qc']['status'].upper()} — " + " ".join(sp["qc"]["reasons"]), small))
        if sp.get("feature_summary"):
            el.append(Paragraph("<b>Voice features compared with the healthy training range</b>", ss["Heading4"]))
            for f in sp["feature_summary"]:
                tag = "" if f["used_by_model"] else " <i>(information only, not used by the model)</i>"
                el.append(Paragraph("• " + f["text"] + tag, small))
            el.append(Paragraph(f"Typical range = 10th–90th percentile of the 9 healthy {r['language'].capitalize()} training speakers. "
                                "Values outside it are common in healthy people too.", small))
    if r.get("notes"):
        el.append(Paragraph("<b>Notes</b>", ss["Heading4"]))
        for n in r["notes"]:
            el.append(Paragraph("• " + n, small))
    el += [Spacer(1, 10), Paragraph("<b>Disclaimer:</b> " + r["disclaimer"], small)]
    doc.build(el)
    return buf.getvalue()
