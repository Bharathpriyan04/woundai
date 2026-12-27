"""
Automated PDF Report Generator using ReportLab (Phase 1 Day 6 upgrade).

Clinician report (generate_clinical_pdf, 5 pages):
  Page 1: Patient/report identification, urgency + infection-risk banner,
          SurgWound differential (top-3, calibrated), QR code, honesty line
  Page 2: Image analysis (original + overlay + Grad-CAM), image-quality
          score, per-head attributes with reliability status
  Page 3: Longitudinal progress (comparison images, area chart, history)
  Page 4: Monitoring summary, patient-reported symptoms & education
  Page 5: Clinical communication & clinician notes space

Patient summary (generate_patient_summary_pdf, 1 page, additive):
  Plain-language traffic-light summary in English / Tamil / Hindi.

Day 6 notes:
- Differential data is read from record.ood_details_json["_surgwound"]
  (persisted Day 5, no schema change). Legacy records without it render
  gracefully with an explicit "unavailable" note.
- Weak heads (exudate/edema/closure/location) are NEVER labelled
  confident: status is forced to low_reliability/uncertain here too.
- QR uses ReportLab's built-in widget (no new dependency). It encodes
  WOUNDAI_PUBLIC_BASE_URL + record path when that env var is set (no such
  config existed before Day 6); otherwise it encodes the record ID only.
- Tamil/Hindi: ReportLab cannot shape complex scripts (vowel signs land
  in the wrong place), so those lines are rendered as images with
  Pillow + libraqm shaping when a suitable system font is present.
  If shaping/font is unavailable the summary falls back to English with
  a clear note -- never broken glyphs. Translations are simple,
  machine-assisted, and flagged for clinician review.
- Includes the mandatory medical disclaimer on every page footer.
"""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from xml.sax.saxutils import escape as _xml_escape

# matplotlib imported lazily in _make_area_chart_png: importing it at
# module load costs tens of MB RSS on a 512MB host even for analyze calls.
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

MANDATORY_DISCLAIMER = (
    "IMPORTANT MEDICAL DISCLAIMER: This document contains AI-generated image-analysis "
    "information for educational and monitoring support. It is not a medical diagnosis, "
    "prescription or confirmation of wound healing. AI predictions may be inaccurate. "
    "Please consult your treating doctor for medical interpretation, treatment and "
    "medication decisions. Do not change any prescribed treatment based on this report."
)

# Honesty line required on every SurgWound-backed report (Day 6).
HONESTY_LINE = (
    "Model surgwound-v1, trained on SurgWound (686 real images; 480 train + 69 val, "
    "CC-BY-SA 4.0) — decision-support, not diagnosis."
)
HONESTY_LINE_TYPED = (
    "Models surgwound-v1 + wound_type_probe_v1 (frozen-backbone probe; "
    "5,070-image multi-source manifest). In-distribution test macro-F1 0.800; "
    "source-held-out much weaker; normal low-reliability. Not a diagnosis."
)
WOUND_TYPE_LABELS = {
    "surgical": "Surgical wound", "diabetic_foot_ulcer": "Diabetic foot ulcer",
    "pressure_injury": "Pressure injury", "venous_leg_ulcer": "Venous leg ulcer",
    "normal_no_wound": "Normal / no wound seen",
    "related_skin_condition": "Related skin condition (not a wound)",
    "uncertain": "Uncertain wound type",
}


def _honesty_line(surg: dict) -> str:
    return HONESTY_LINE_TYPED if (surg or {}).get("wound_type") else HONESTY_LINE


def _wound_type_line(surg: dict) -> str:
    wt = (surg or {}).get("wound_type") or {}
    if not wt:
        return ""
    if wt.get("abstained"):
        top = (wt.get("top3") or [{}])[0]
        return (f"Wound type: <b>uncertain (abstained)</b> — top guess "
                f"{_esc(WOUND_TYPE_LABELS.get(top.get('label'), top.get('label', '')))} "
                f"({_pct(top.get('confidence'))}). Surgical heads not applicable.")
    label = WOUND_TYPE_LABELS.get(wt.get("label"), wt.get("label", ""))
    top3 = ", ".join(
        f"{WOUND_TYPE_LABELS.get(d.get('label'), d.get('label', ''))} {_pct(d.get('confidence'))}"
        for d in (wt.get("top3") or [])[:3])
    low = " [low reliability]" if wt.get("low_reliability") or wt.get("status") == "low_reliability" else ""
    return (f"Wound type: <b>{_esc(label)}</b> ({_pct(wt.get('confidence'))} "
            f"calibrated{low}; top-3: {_esc(top3)}) — probe, not a diagnosis.")

WEAK_HEADS = {"exudate", "edema", "closure", "location"}

NAVY = colors.HexColor("#0B1120")
SLATE = colors.HexColor("#1E293B")
CYAN = colors.HexColor("#0284C7")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F1F5F9")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_BORDER = colors.HexColor("#D97706")
RED_BG = colors.HexColor("#FEE2E2")
RED_TEXT = colors.HexColor("#991B1B")
MUTED = colors.HexColor("#64748B")

URGENCY_STYLE = {
    "green": (colors.HexColor("#DCFCE7"), colors.HexColor("#166534"), "GREEN"),
    "yellow": (colors.HexColor("#FEF9C3"), colors.HexColor("#854D0E"), "YELLOW"),
    "red": (colors.HexColor("#FEE2E2"), colors.HexColor("#991B1B"), "RED"),
    "uncertain": (colors.HexColor("#E2E8F0"), colors.HexColor("#334155"), "UNCERTAIN"),
}


def _esc(value) -> str:
    return _xml_escape(str(value if value is not None else ""))


def _pct(value) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _surgwound(record) -> dict:
    """Day 5 differential payload persisted inside ood_details_json."""
    details = getattr(record, "ood_details_json", None) or {}
    payload = details.get("_surgwound") or {}
    # A payload of all-None (legacy/fallback analyze) counts as absent.
    if not any(payload.get(k) for k in ("differential", "infection_risk",
                                        "urgency", "wound_type", "remedies")):
        return {}
    return payload


def _status_label(head: str, info: dict) -> str:
    """Per-head reliability label; weak heads are never 'Confident'."""
    status = (info or {}).get("status")
    abstained = bool((info or {}).get("abstained"))
    if head in WEAK_HEADS:
        return "Uncertain (low reliability)" if abstained else "Low reliability"
    if status == "not_applicable":
        return "Not applicable (non-surgical type)"
    if abstained or status == "uncertain":
        return "Uncertain — needs review"
    if status == "confident":
        return "Confident"
    if status == "low_reliability":
        return "Low reliability"
    return "—"  # legacy attribute shape without status


def _draw_chrome(canvas, page: int, total: int, header: str):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 14 * mm, w, 14 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#38BDF8"))
    canvas.rect(0, h - 15 * mm, w, 1 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(16 * mm, h - 9.5 * mm, header)
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(w - 16 * mm, h - 9.5 * mm, f"Page {page} of {total}")
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(16 * mm, 22 * mm, w - 16 * mm, 22 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 6.2)
    text_obj = canvas.beginText(16 * mm, 18.5 * mm)
    text_obj.setLeading(7.8)
    line = ""
    for word in MANDATORY_DISCLAIMER.split():
        if len(line) + len(word) + 1 > 130:
            text_obj.textLine(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        text_obj.textLine(line)
    canvas.drawText(text_obj)
    canvas.restoreState()


def _numbered_canvas(header: str):
    """Canvas that stamps 'Page X of Y' with the real total (Day 6)."""

    class _Canvas(pdf_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                _draw_chrome(self, self._pageNumber, total, header)
                super().showPage()
            super().save()

    return _Canvas


def _qr_flowable(record, report_uid: str):
    """QR linking to the record if a public base URL is configured,
    else encoding the record ID only (with an explanatory caption)."""
    record_uid = getattr(record, "record_uid", "") or report_uid
    base = (os.environ.get("WOUNDAI_PUBLIC_BASE_URL") or "").rstrip("/")
    if base:
        payload = f"{base}/records/{record_uid}"
        caption = "Scan to open this record"
    else:
        payload = f"WOUNDAI-RECORD:{record_uid}"
        caption = f"Record ID: {_esc(record_uid)}<br/>(no public URL configured)"
    size = 3.1 * cm
    drawing = Drawing(size, size)
    widget = QrCodeWidget(payload)
    bounds = widget.getBounds()
    widget.barWidth = size
    widget.barHeight = size
    widget.x = -bounds[0] * size / max(bounds[2] - bounds[0], 1)
    widget.y = -bounds[1] * size / max(bounds[3] - bounds[1], 1)
    drawing.add(widget)
    small = ParagraphStyle("qr_cap", parent=getSampleStyleSheet()["Normal"],
                           fontSize=7.2, leading=9, alignment=1, textColor=MUTED)
    return [drawing, Paragraph(caption, small)]


def _make_area_chart_png(history_records: list) -> io.BytesIO:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dates = [r.photo_date for r in history_records]
    areas = [float(r.wound_area_percentage or 0.0) for r in history_records]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    ax.plot(range(len(dates)), areas, marker="o", linewidth=2.2, color="#0284C7", markersize=6)
    ax.fill_between(range(len(dates)), areas, color="#38BDF8", alpha=0.18)
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels(dates, rotation=15, fontsize=8)
    ax.set_ylabel("Visible Area (% of image)", fontsize=8.5)
    ax.set_title("Image-Based Segmented Area Over Time (Not Physically Calibrated)", fontsize=9.5, color="#0F172A")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return buf


def _safe_img(path: Optional[Path], width_cm: float, height_cm: float):
    if path and path.exists():
        return RLImage(str(path), width=width_cm * cm, height=height_cm * cm, kind="proportional")
    return Paragraph("<i>Image artifact unavailable</i>", getSampleStyleSheet()["Normal"])


def generate_clinical_pdf(
    output_pdf_path: Path,
    report_uid: str,
    record,
    patient_profile,
    patient_user,
    doctor_profile,
    doctor_user,
    history_records: List,
    compared_record,
    questionnaire,
    outputs_dir: Path,
) -> Path:
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=22 * mm,
        bottomMargin=26 * mm,
        title=f"WoundAI Report {report_uid}",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("title_s", parent=styles["Heading1"], fontSize=20, textColor=NAVY, spaceAfter=4)
    sub_s = ParagraphStyle("sub_s", parent=styles["Normal"], fontSize=10, textColor=CYAN, spaceAfter=10)
    h2_s = ParagraphStyle("h2_s", parent=styles["Heading2"], fontSize=13, textColor=NAVY, spaceBefore=8, spaceAfter=6)
    body_s = ParagraphStyle("body_s", parent=styles["Normal"], fontSize=9.3, textColor=SLATE, leading=13, spaceAfter=5)
    small_s = ParagraphStyle("small_s", parent=styles["Normal"], fontSize=8.0, textColor=MUTED, leading=10.5)
    warn_s = ParagraphStyle("warn_s", parent=styles["Normal"], fontSize=8.8, textColor=RED_TEXT, leading=12)

    surg = _surgwound(record)
    story = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ================= PAGE 1: PATIENT & REPORT INFORMATION =================
    story.append(Paragraph("Surgical Wound Monitoring Report", title_s))
    story.append(Paragraph("Deep Learning-Based Intelligent Surgical Wound Monitoring &amp; Healing Progress Assessment System", sub_s))

    meta_rows = [
        ["Report Identifier", report_uid],
        ["Record Identifier", getattr(record, "record_uid", "N/A")],
        ["Analysis Generated", now_str],
        ["Patient ID (Pseudonymous)", patient_profile.patient_code if patient_profile else "N/A"],
        ["Patient Name", patient_user.full_name if patient_user else "Not supplied"],
        ["Date of Photograph", record.photo_date],
        ["Surgery Type (if supplied)", (patient_profile.surgery_type or "Not supplied") if patient_profile else "Not supplied"],
        ["Surgery Date (if supplied)", (patient_profile.surgery_date or "Not supplied") if patient_profile else "Not supplied"],
        ["Treating Doctor (if supplied)", doctor_user.full_name if doctor_user else "Not supplied"],
        ["Model Version", record.model_version],
        ["Analysis Status", record.analysis_status.replace("_", " ").title()],
        ["Clinician Review Status", record.review_status.replace("_", " ").title()],
    ]
    # QR code sits beside the metadata table (Day 6).
    meta_data = [[r[0], r[1], _qr_flowable(record, report_uid) if i == 0 else ""]
                 for i, r in enumerate(meta_rows)]
    t = Table(meta_data, colWidths=[5.0 * cm, 8.4 * cm, 4.2 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (1, -1), 9.0),
        ("GRID", (0, 0), (1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("SPAN", (2, 0), (2, -1)),
        ("VALIGN", (2, 0), (2, -1), "TOP"),
        ("ALIGN", (2, 0), (2, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.35 * cm))

    # ---- Day 6: urgency + infection-risk banner (prominent) ----
    if surg:
        urg = surg.get("urgency") or {}
        inf = surg.get("infection_risk") or {}
        displayed = (urg.get("displayed_urgency") or urg.get("label") or "uncertain").lower()
        if urg.get("abstained") and urg.get("source", "model") == "model":
            displayed = "uncertain"
        bg, fg, label = URGENCY_STYLE.get(displayed, URGENCY_STYLE["uncertain"])
        source = urg.get("source", "model")
        source_text = {
            "symptoms": "symptoms (symptom override — patient-reported symptoms "
                        f"raised this above the model estimate: {urg.get('predicted_label', '?')})",
            "both": "model + symptoms (both agree)",
            "model": "model",
        }.get(source, source)
        applicable = surg.get("surgical_heads_applicable", True)
        wt_line = _wound_type_line(surg)
        if applicable:
            inf_text = (
                f"Infection risk: <b>{_esc(inf.get('label', 'uncertain'))}</b> "
                f"({_pct(inf.get('confidence'))} calibrated"
                f"{', abstained — uncertain' if inf.get('abstained') else ''})"
            )
        else:
            inf_text = ("Surgical infection/urgency heads <b>not applicable</b> "
                        "to this wound type (suppressed; raw audit values in record)")
        banner_s = ParagraphStyle("banner_s", parent=body_s, fontSize=11, leading=15, textColor=fg)
        banner = Table([[Paragraph(
            (f"{wt_line}<br/>" if wt_line else "")
            + f"<b>URGENCY: {label}</b> — {_esc(urg.get('guidance', ''))}<br/>"
            f"{inf_text} &nbsp;|&nbsp; Urgency source: {_esc(source_text)}",
            banner_s)]], colWidths=[17.6 * cm])
        banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 1.2, fg),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]))
        story.append(banner)
        story.append(Spacer(1, 0.3 * cm))

        # ---- Day 6: differential top-3 with calibrated % ----
        if applicable:
            story.append(Paragraph("Differential — Signs Consistent With (rule-composed, calibrated)", h2_s))
            diff_items = surg.get("differential") or []
        else:
            story.append(Paragraph("Wound-Type Possibilities (probe top-3, calibrated)", h2_s))
            wt = surg.get("wound_type") or {}
            diff_items = [{"condition": WOUND_TYPE_LABELS.get(d.get("label"), d.get("label", "")),
                           "confidence": d.get("confidence"),
                           "supporting": ["wound_type_probe_v1 (frozen-backbone linear probe)"]}
                          for d in (wt.get("top3") or [])[:3]]
        diff_rows = [["#", "Condition", "Calibrated", "Supporting signs"]]
        for i, d in enumerate(diff_items[:3], start=1):
            diff_rows.append([
                str(i),
                _esc(d.get("condition", "")),
                _pct(d.get("confidence")),
                _esc("; ".join(d.get("supporting") or [])),
            ])
        dtbl = Table(diff_rows, colWidths=[0.9 * cm, 6.4 * cm, 2.4 * cm, 7.9 * cm])
        dtbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5.5),
        ]))
        # Paragraph-wrap long cells so they cannot overflow.
        wrapped = [diff_rows[0]] + [
            [r[0], Paragraph(r[1], body_s), r[2], Paragraph(r[3], small_s)]
            for r in diff_rows[1:]
        ]
        dtbl = Table(wrapped, colWidths=[0.9 * cm, 6.4 * cm, 2.4 * cm, 7.9 * cm])
        dtbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5.5),
        ]))
        story.append(dtbl)
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph(f"<b>{_esc(_honesty_line(surg))}</b>", body_s))
        if surg.get("plain_language_summary"):
            story.append(Paragraph(_esc(surg["plain_language_summary"]), small_s))
    else:
        legacy_box = Table([[Paragraph(
            "<b>Differential unavailable for this record.</b> It was analyzed before the "
            "SurgWound differential was integrated (or with the legacy synthetic model), so no "
            "infection-risk / urgency / differential estimate is shown. Re-analyze the photo "
            "with the current model to populate these fields.",
            body_s)]], colWidths=[17.6 * cm])
        legacy_box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
            ("BOX", (0, 0), (-1, -1), 0.8, MUTED),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]))
        story.append(legacy_box)
        story.append(Spacer(1, 0.3 * cm))

    disc_box = Table([[Paragraph(f"<b>IMPORTANT NOTICE</b><br/>{MANDATORY_DISCLAIMER}", body_s)]], colWidths=[17.6 * cm])
    disc_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
        ("BOX", (0, 0), (-1, -1), 1.0, AMBER_BORDER),
        ("PADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(disc_box)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Model &amp; Dataset Limitations", h2_s))
    lim_text = (
        "This educational research prototype analyzes 2D photographs only and may not identify every "
        "postoperative complication, deep-tissue issue, or clinical infection. "
    )
    if surg and surg.get("wound_type"):
        lim_text += (
            "Wound type is a frozen-backbone linear probe (5,070-image multi-source manifest); "
            "0.800 test macro-F1 is in-distribution and source-held-out performance is much "
            "weaker (AZH 0.33), so new-photo accuracy will be lower. normal_no_wound is "
            "low-reliability (F1 0.533); the probe abstains below 0.60. Surgical heads are "
            "suppressed for non-surgical/uncertain types. Care guidance is static, draft "
            "pending clinician review, safety-gated. External validation pending."
        )
    elif surg:
        lim_text += (
            "The SurgWound model was trained on a small public dataset (686 real images) with "
            "temperature-calibrated probabilities and abstention when confidence is low; weak "
            "signs (exudate, edema, closure, location) are labelled low-reliability and must not "
            "drive decisions alone. Segmentation/Grad-CAM overlays remain synthetic-trained and "
            "assistive only. External clinical validation is pending."
        )
    elif record.is_synthetic_checkpoint:
        lim_text += (
            "The currently active model checkpoint was trained on the local synthetic verification benchmark "
            "for pipeline validation, NOT on real clinical patient wounds. Real clinical deployment requires "
            "institutional ethics approval, expert validation, and licensed datasets (e.g., SurgWound, REDSCAR)."
        )
    story.append(Paragraph(lim_text, body_s))
    story.append(PageBreak())

    # ================= PAGE 2: IMAGE ANALYSIS =================
    story.append(Paragraph("Page 2 — Automated Image Analysis &amp; Explainability", h2_s))
    story.append(Paragraph(f"Status: <b>{_esc(record.analysis_status.replace('_', ' ').title())}</b> — {_esc(record.status_message)}", body_s))

    orig_p = outputs_dir / record.original_file if record.original_file else None
    ov_p = outputs_dir / record.overlay_file if record.overlay_file else None
    cam_p = outputs_dir / record.gradcam_file if record.gradcam_file else None

    img_tbl = Table(
        [
            [_safe_img(orig_p, 5.5, 5.2), _safe_img(ov_p, 5.5, 5.2), _safe_img(cam_p, 5.5, 5.2)],
            [
                Paragraph("<b>Original (EXIF Stripped)</b>", small_s),
                Paragraph("<b>Predicted Segmentation Overlay</b>", small_s),
                Paragraph("<b>Grad-CAM Attention Heatmap</b><br/>(Interpretability only, not diagnostic)", small_s),
            ],
        ],
        colWidths=[5.85 * cm, 5.85 * cm, 5.85 * cm],
    )
    img_tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, 0), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(img_tbl)
    story.append(Spacer(1, 0.35 * cm))

    # ---- Day 6: image-quality score + retake issues ----
    quality = getattr(record, "quality_json", None) or {}
    q_score = quality.get("quality_score")
    story.append(Paragraph("Image Quality", h2_s))
    if q_score is not None:
        story.append(Paragraph(
            f"Image-quality score: <b>{float(q_score):.2f} / 1.00</b> "
            f"({float(q_score) * 100:.0f}%) — heuristic composite of resolution, sharpness, "
            "lighting and contrast. Low scores reduce prediction reliability.",
            body_s))
    else:
        story.append(Paragraph("Image-quality score: not recorded for this record.", body_s))
    for issue in (surg.get("retake_issues") or []):
        story.append(Paragraph(
            f"• Retake issue [{_esc(issue.get('code', ''))}, {_esc(issue.get('severity', ''))}]: "
            f"{_esc(issue.get('message', ''))}", small_s))

    story.append(Paragraph("Segmentation Measurements (Not Physically Calibrated)", h2_s))
    seg_rows = [
        ["Metric", "Value", "Notes"],
        ["Segmented Wound Pixel Area", f"{record.wound_pixel_area:,} px" if record.wound_pixel_area is not None else "N/A (OOD/Rejected)", "Depends on camera distance"],
        ["Visible Area % of Frame", f"{record.wound_area_percentage:.2f}%" if record.wound_area_percentage is not None else "N/A", "2D image ratio only"],
        ["Segmentation Confidence", f"{(record.segmentation_confidence or 0) * 100:.1f}%" if record.segmentation_confidence is not None else "N/A", "Mean foreground mask prob."],
    ]
    st = Table(seg_rows, colWidths=[5.8 * cm, 4.8 * cm, 7.0 * cm])
    st.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(st)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Supported Visual Attribute Predictions", h2_s))
    attrs = dict(record.attributes_json or {})
    wt_attr = surg.get("wound_type") or {}
    if wt_attr and "wound_type" not in attrs:
        attrs = {"wound_type": {"predicted": wt_attr.get("label"),
                                "confidence": wt_attr.get("confidence"),
                                "status": wt_attr.get("status"),
                                "abstained": wt_attr.get("abstained"),
                                "top3": wt_attr.get("top3")}, **attrs}
    if surg.get("surgical_heads_applicable", True) is False:
        attrs = {k: v for k, v in attrs.items() if k == "wound_type"}
    if attrs:
        attr_rows = [["Attribute", "Model Prediction", "Calibrated", "Status"]]
        for k, v in attrs.items():
            v = v or {}
            pred = str(v.get("predicted", "uncertain")).replace("_", " ").title()
            if v.get("abstained"):
                top3 = v.get("top3") or []
                top = str(top3[0].get("label", "")).replace("_", " ").title() if top3 else ""
                pred = f"Uncertain (top guess: {top})" if top else "Uncertain"
            attr_rows.append([
                k.replace("_", " ").title(),
                pred,
                _pct(v.get("confidence")),
                _status_label(k, v),
            ])
        at = Table(attr_rows, colWidths=[4.6 * cm, 6.2 * cm, 2.6 * cm, 4.2 * cm])
        at.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 5.5),
        ]))
        story.append(at)
        story.append(Spacer(1, 0.2 * cm))
        if surg.get("surgical_heads_applicable", True) is False:
            story.append(Paragraph(
                "Surgical heads (infection/urgency/healing/signs) are not applicable to this "
                "wound type and are suppressed here; raw audit values remain in the record payload.",
                small_s))
        story.append(Paragraph(
            "Exudate, edema, closure and location are weak heads: shown only as assistive "
            "signs and always labelled low-reliability/uncertain, never confident. "
            "Infection risk, urgency and healing status are the decision-support heads.",
            small_s))
    else:
        story.append(Paragraph("No attribute predictions generated because the image was flagged as uncertain, out-of-distribution, or low quality.", body_s))

    if record.uncertainty_warnings_json:
        story.append(Spacer(1, 0.25 * cm))
        story.append(Paragraph("<b>Uncertainty &amp; Safety Warnings:</b>", body_s))
        for w in record.uncertainty_warnings_json:
            story.append(Paragraph(f"• {_esc(w)}", small_s))
    story.append(PageBreak())

    # ================= PAGE 3: LONGITUDINAL PROGRESS =================
    story.append(Paragraph("Page 3 — Longitudinal Progress Comparison", h2_s))
    story.append(Paragraph(
        "The chart and table below summarize visible segmented pixel-area measurements across dated photographs. "
        "Because images may differ in camera distance, angle, and lighting, these values are <b>image-based "
        "measurements only</b> and do not confirm medical healing or predict a recovery date.",
        body_s,
    ))

    if compared_record:
        cp_tbl = Table(
            [
                [
                    _safe_img(outputs_dir / compared_record.overlay_file if compared_record.overlay_file else None, 7.2, 5.5),
                    _safe_img(ov_p, 7.2, 5.5),
                ],
                [
                    Paragraph(f"<b>Previous ({_esc(compared_record.photo_date)})</b> — Area: {compared_record.wound_area_percentage or 0:.2f}%", small_s),
                    Paragraph(f"<b>Latest ({_esc(record.photo_date)})</b> — Area: {record.wound_area_percentage or 0:.2f}%", small_s),
                ],
            ],
            colWidths=[8.8 * cm, 8.8 * cm],
        )
        cp_tbl.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOX", (0, 0), (-1, 0), 0.5, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(cp_tbl)
        story.append(Spacer(1, 0.35 * cm))

    valid_hist = [r for r in sorted(history_records, key=lambda x: x.photo_date) if r.wound_area_percentage is not None]
    if len(valid_hist) >= 1:
        chart_buf = _make_area_chart_png(valid_hist)
        story.append(RLImage(chart_buf, width=16.5 * cm, height=6.4 * cm))
        story.append(Spacer(1, 0.3 * cm))

    hist_rows = [["Date", "Record ID", "Status", "Area %", "Pixel Area", "Confidence"]]
    for r in sorted(history_records, key=lambda x: x.photo_date):
        hist_rows.append([
            r.photo_date,
            r.record_uid[:12],
            r.analysis_status.replace("_", " ").title(),
            f"{r.wound_area_percentage:.2f}%" if r.wound_area_percentage is not None else "—",
            f"{r.wound_pixel_area:,}" if r.wound_pixel_area is not None else "—",
            f"{r.segmentation_confidence * 100:.0f}%" if r.segmentation_confidence is not None else "—",
        ])
    ht = Table(hist_rows, colWidths=[2.6 * cm, 3.0 * cm, 3.6 * cm, 2.5 * cm, 3.1 * cm, 2.8 * cm])
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ht)
    story.append(PageBreak())

    # ================= PAGE 4: MONITORING SUMMARY & EDUCATION =================
    story.append(Paragraph("Page 4 — Monitoring Summary, Symptoms &amp; General Education", h2_s))
    story.append(Paragraph("Patient-Reported Observations (Self-Reported, Not Confirmed Medical Findings)", h2_s))
    if questionnaire:
        q_rows = [
            ["Discomfort Level (0–10)", str(questionnaire.discomfort_level)],
            ["Changes Noticed", questionnaire.changes_noticed or "None reported"],
            ["Fever / Feeling Unwell", f"Fever: {'Yes' if questionnaire.fever else 'No'} | Unwell: {'Yes' if questionnaire.feeling_unwell else 'No'}"],
            ["Pain / Redness / Swelling", f"Increasing pain: {'Yes' if questionnaire.increasing_pain else 'No'} | Spreading redness: {'Yes' if questionnaire.spreading_redness else 'No'} | Swelling: {'Yes' if questionnaire.increasing_swelling else 'No'}"],
            ["Discharge / Bleeding / Opening", f"Pus: {'Yes' if questionnaire.pus_discharge else 'No'} | Odour: {'Yes' if questionnaire.unpleasant_odour else 'No'} | Opening: {'Yes' if questionnaire.wound_opening else 'No'} | Bleeding: {'Yes' if questionnaire.significant_bleeding else 'No'}"],
        ]
        qt = Table(q_rows, colWidths=[5.8 * cm, 11.8 * cm])
        qt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.6),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(qt)
        if questionnaire.red_flag_triggered or questionnaire.urgent_flag_triggered:
            story.append(Spacer(1, 0.3 * cm))
            alert_tbl = Table(
                [[Paragraph(
                    "<b>PROFESSIONAL REVIEW RECOMMENDED:</b> One or more patient-reported concerning symptoms were selected. "
                    "A reassuring AI image output must NEVER override symptoms. Please contact your treating healthcare "
                    "professional promptly (or urgent/emergency services for severe symptoms).",
                    warn_s,
                )]],
                colWidths=[17.6 * cm],
            )
            alert_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), RED_BG),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#DC2626")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(alert_tbl)
    else:
        story.append(Paragraph("No patient questionnaire was attached to this observation.", body_s))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("General Recovery &amp; Hygiene Education (Non-Prescriptive)", h2_s))
    edu_points = [
        "Follow the specific wound-care instructions provided by your treating doctor or nursing team.",
        "Keep scheduled postoperative follow-up appointments so a clinician can examine the wound directly.",
        "Maintain appropriate hand hygiene before and after handling any outer dressing materials as advised.",
        "Stay adequately hydrated and eat balanced meals containing protein sources, fruits, and vegetables—remembering individual nutrition needs vary by medical condition, allergies, and dietary restrictions.",
        "Do NOT start, stop, or alter any medication, antibiotic, painkiller, or topical product based on this AI report.",
    ]
    for p in edu_points:
        story.append(Paragraph(f"• {p}", body_s))

    remedies = surg.get("remedies") or {}
    entry = remedies.get("entry") or {}
    if entry:
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph(
            "Care Guidance — Food, Lifestyle &amp; Daily Care (educational, safety-gated)", h2_s))
        if remedies.get("review_flag") or remedies.get("content_status") == "draft_for_clinician_review":
            story.append(Paragraph(
                "<b>Draft content pending clinician review</b> — educational guidance only, "
                "not a prescription; follow the treating team's advice.", small_s))
        gated = bool(entry.get("gated_seek_care_only") or remedies.get("gated_reason"))
        if gated:
            story.append(Paragraph(
                "<b>Seek-care guidance only</b> for this result (red urgency / OOD / "
                "uncertain type): no food/lifestyle remedies are shown.", body_s))
        remedy_s = ParagraphStyle("remedy_s", parent=body_s, fontSize=8.4, leading=11, spaceAfter=2)
        sections = []
        if not gated:
            sections += [("Food habits", entry.get("food_habits")),
                         ("Lifestyle", entry.get("lifestyle")),
                         ("Do's", entry.get("dos")), ("Don'ts", entry.get("donts"))]
        sections += [("Red flags — same day", entry.get("red_flags_same_day")),
                     ("Red flags — emergency", entry.get("red_flags_emergency"))]
        for title, items in sections:
            if items:
                shown = items if title.startswith("Red flags") else items[:3]
                story.append(Paragraph(f"<b>{_esc(title)}:</b> " + " ".join(
                    f"• {_esc(i)}" for i in shown), remedy_s))
        if not gated:
            story.append(Paragraph(
                "Top guidance items shown; the full snapshot is in the app record.", small_s))
        if entry.get("see_doctor"):
            story.append(Paragraph(f"<b>When to see a doctor:</b> {_esc(entry['see_doctor'])}", remedy_s))
        if entry.get("disclaimer"):
            story.append(Paragraph(_esc(entry["disclaimer"]), small_s))
        if entry.get("citation_ids"):
            story.append(Paragraph(
                "Guidance sources (citation ids): " + _esc(", ".join(entry["citation_ids"])), small_s))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("When to Contact a Healthcare Professional Promptly", h2_s))
    story.append(Paragraph(
        "Fever, worsening pain, spreading redness, increasing swelling, pus-like discharge, unpleasant odour, "
        "wound edges opening, significant bleeding, or feeling unusually unwell warrant timely clinical evaluation. "
        "For severe or rapidly worsening symptoms, seek urgent medical care or local emergency services immediately.",
        body_s,
    ))
    story.append(PageBreak())

    # ================= PAGE 5: CLINICAL COMMUNICATION =================
    story.append(Paragraph("Page 5 — Clinical Communication &amp; Professional Observations", h2_s))
    doc_rows = [
        ["Treating Doctor", doctor_user.full_name if doctor_user else "Not supplied"],
        ["Hospital / Clinic", (doctor_profile.hospital_name or "Not supplied") if doctor_profile else "Not supplied"],
        ["Contact Email", (doctor_profile.contact_email or "Not supplied") if doctor_profile else "Not supplied"],
        ["Contact Phone", (doctor_profile.contact_phone or "Not supplied") if doctor_profile else "Not supplied"],
        ["Current Review Status", record.review_status.replace("_", " ").title()],
        ["Clinician Observations", record.clinician_notes or "(Pending clinician review)"],
    ]
    dt = Table(doc_rows, colWidths=[5.4 * cm, 12.2 * cm])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.2),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(dt)
    story.append(Spacer(1, 0.7 * cm))

    story.append(Paragraph("Space for Written Clinician Notes / Follow-Up Plan", h2_s))
    notes_box = Table([[""]], colWidths=[17.6 * cm], rowHeights=[7.0 * cm])
    notes_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, SLATE),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAFA")),
    ]))
    story.append(notes_box)
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph(
        "<b>Instructions for Patient:</b> Please share this PDF with your treating healthcare professional during your "
        "follow-up visit or approved clinic portal communication. Keep original copies private and do not post patient "
        "images publicly.",
        body_s,
    ))

    doc.build(story, canvasmaker=_numbered_canvas(
        "WOUNDAI  |  INTELLIGENT SURGICAL WOUND MONITORING REPORT"))
    return output_pdf_path


# ================= Patient one-page summary (Day 6, additive) =================
# EN strings are canonical. TA/HI are simple machine-assisted translations
# (disclaimer lines reused from frontend/src/i18n/translations.ts) and are
# flagged for Bharath/clinician review -- not verified medical translation.
PATIENT_STRINGS = {
    "en": {
        "title": "Your wound check — summary",
        "photo_date": "Photo date",
        "record": "Record",
        "urgency": {
            "green": "GREEN — Keep caring for it at home",
            "yellow": "YELLOW — Visit a clinic within 48 hours",
            "red": "RED — Get urgent medical help now",
            "uncertain": "UNCERTAIN — We could not assess this photo reliably",
        },
        "next_heading": "What to do next",
        "next": {
            "green": "Look at the wound every day. Take another photo in 2 days. "
                     "Keep following your doctor's wound-care instructions.",
            "yellow": "Contact your doctor or clinic soon and visit within 48 hours. "
                      "Do not wait if it gets worse.",
            "red": "Do not wait. Go to a hospital now or call your local emergency number.",
            "uncertain": "Take a new photo in good light, or contact your clinician.",
        },
        "infection": {"low": "Infection risk: low", "medium": "Infection risk: medium",
                      "high": "Infection risk: high", "uncertain": "Infection risk: uncertain"},
        "wound_type_heading": "Wound type (not a diagnosis)",
        "wound_type": {
            "surgical": "Surgical wound", "diabetic_foot_ulcer": "Diabetic foot ulcer",
            "pressure_injury": "Pressure injury", "venous_leg_ulcer": "Venous leg ulcer",
            "normal_no_wound": "Normal / no wound seen (low reliability — can be wrong)",
            "related_skin_condition": "Related skin condition (not a wound) — see a doctor / dermatologist",
            "uncertain": "Uncertain — please ask your clinician",
        },
        "remedies_heading": "Daily care guidance (educational only)",
        "remedies_review": "Draft guidance pending clinician review. Follow your treating team.",
        "diff_heading": "What the photo suggests (this is not a diagnosis)",
        "simple": {
            "infection": "Possible signs of infection",
            "normal": "Healing looks normal",
            "delayed": "Healing may be slow",
            "other": "Other / uncertain — please ask your clinician",
        },
        "redflags_heading": "Get help quickly if you notice any of these:",
        "redflags": ["Fever", "Pain getting worse", "Redness spreading",
                     "Swelling increasing", "Pus or a bad smell",
                     "Wound opening or heavy bleeding"],
        "disclaimer": "Not a diagnosis. Consult your treating doctor for medical decisions "
                      "and never change prescribed medication based on AI output.",
        "legacy": "This record was analyzed with an older model, so no infection-risk or "
                  "urgency estimate is available. Please ask your clinician, or re-analyze "
                  "the photo with the current model.",
    },
    "ta": {
        "title": "உங்கள் காயப் பரிசோதனை — சுருக்கம்",
        "photo_date": "புகைப்பட தேதி",
        "record": "பதிவு",
        "urgency": {
            "green": "பச்சை — வீட்டில் கவனித்து வரவும்",
            "yellow": "மஞ்சள் — 48 மணி நேரத்திற்குள் மருத்துவமனைக்குச் செல்லவும்",
            "red": "சிவப்பு — உடனே அவசர மருத்துவ உதவி பெறவும்",
            "uncertain": "உறுதியாகச் சொல்ல முடியவில்லை — இந்தப் புகைப்படத்தை நம்பகமாக மதிப்பிட முடியவில்லை",
        },
        "next_heading": "அடுத்து என்ன செய்ய வேண்டும்",
        "next": {
            "green": "காயத்தை தினமும் பார்க்கவும். 2 நாட்களில் மீண்டும் புகைப்படம் எடுக்கவும். "
                     "மருத்துவரின் காயப் பராமரிப்பு அறிவுரைகளைத் தொடர்ந்து பின்பற்றவும்.",
            "yellow": "உங்கள் மருத்துவரை அல்லது மருத்துவமனையை விரைவில் அணுகவும்; 48 மணி "
                      "நேரத்திற்குள் செல்லவும். மோசமானால் காத்திருக்க வேண்டாம்.",
            "red": "காத்திருக்க வேண்டாம். உடனே மருத்துவமனைக்குச் செல்லவும் அல்லது அவசர எண்ணை அழைக்கவும்.",
            "uncertain": "நல்ல வெளிச்சத்தில் மீண்டும் புகைப்படம் எடுக்கவும் அல்லது மருத்துவரை அணுகவும்.",
        },
        "infection": {"low": "தொற்று அபாயம்: குறைவு", "medium": "தொற்று அபாயம்: நடுத்தரம்",
                      "high": "தொற்று அபாயம்: அதிகம்", "uncertain": "தொற்று அபாயம்: உறுதியில்லை"},
        # machine-assisted, pending clinician review
        "wound_type_heading": "காயத்தின் வகை (இது நோய் கண்டறிதல் அல்ல)",
        "wound_type": {
            "surgical": "அறுவை சிகிச்சை காயம்", "diabetic_foot_ulcer": "நீரிழிவு கால் புண்",
            "pressure_injury": "அழுத்தப் புண்", "venous_leg_ulcer": "சிரை கால் புண்",
            "normal_no_wound": "இயல்பான / காயம் தெரியவில்லை (குறைந்த நம்பகத்தன்மை)",
            "related_skin_condition": "தொடர்புடைய தோல் நிலை (காயம் அல்ல) — மருத்துவரை அணுகவும்",
            "uncertain": "நிச்சயமற்றது — மருத்துவரைக் கேட்கவும்",
        },
        "remedies_heading": "தினசரி பராமரிப்பு வழிகாட்டுதல் (கல்வி மட்டுமே)",
        "remedies_review": "மருத்துவர் மதிப்பாய்வுக்காகக் காத்திருக்கும் வரைவு வழிகாட்டுதல்.",
        "diff_heading": "புகைப்படம் என்ன சொல்கிறது (இது நோய் கண்டறிதல் அல்ல)",
        "simple": {
            "infection": "தொற்று அறிகுறிகள் இருக்கலாம்",
            "normal": "காயம் சாதாரணமாக ஆறி வருகிறது",
            "delayed": "காயம் ஆறுவது தாமதமாகலாம்",
            "other": "மற்றவை / உறுதியில்லை — மருத்துவரைக் கேட்கவும்",
        },
        "redflags_heading": "இவற்றில் ஏதாவது இருந்தால் உடனே உதவி பெறவும்:",
        "redflags": ["காய்ச்சல்", "வலி அதிகமாவது", "சிவப்பு பரவுவது",
                     "வீக்கம் அதிகமாவது", "சீழ் அல்லது கெட்ட வாசனை",
                     "காயம் திறப்பது அல்லது அதிக இரத்தப்போக்கு"],
        # Reused from frontend/src/i18n/translations.ts (disclaimerShort).
        "disclaimer": "இது நோய் கண்டறிதல் அல்ல. மருத்துவ முடிவுகளுக்கு உங்கள் மருத்துவரை அணுகவும்; "
                      "மருந்துகளைத் தானாக மாற்ற வேண்டாம்.",
        "legacy": "இந்தப் பதிவு பழைய மாதிரியால் பகுப்பாய்வு செய்யப்பட்டது; தொற்று அபாயம் அல்லது "
                  "அவசர மதிப்பீடு இல்லை. மருத்துவரைக் கேட்கவும் அல்லது மீண்டும் பகுப்பாய்வு செய்யவும்.",
    },
    "hi": {
        "title": "आपके घाव की जांच — सारांश",
        "photo_date": "फोटो की तारीख",
        "record": "रिकॉर्ड",
        "urgency": {
            "green": "हरा — घर पर देखभाल जारी रखें",
            "yellow": "पीला — 48 घंटे के अंदर क्लीनिक जाएँ",
            "red": "लाल — तुरंत आपातकालीन चिकित्सा मदद लें",
            "uncertain": "अनिश्चित — इस फोटो का विश्वसनीय आकलन नहीं हो सका",
        },
        "next_heading": "आगे क्या करें",
        "next": {
            "green": "रोज़ घाव देखें। 2 दिन बाद फिर फोटो लें। डॉक्टर के घाव-देखभाल "
                     "निर्देशों का पालन जारी रखें।",
            "yellow": "अपने डॉक्टर या क्लीनिक से जल्द संपर्क करें और 48 घंटे के अंदर जाएँ। "
                      "हालत बिगड़े तो इंतज़ार न करें।",
            "red": "इंतज़ार न करें। तुरंत अस्पताल जाएँ या स्थानीय आपातकालीन नंबर पर कॉल करें।",
            "uncertain": "अच्छी रोशनी में फिर फोटो लें या अपने डॉक्टर से संपर्क करें।",
        },
        "infection": {"low": "संक्रमण का खतरा: कम", "medium": "संक्रमण का खतरा: मध्यम",
                      "high": "संक्रमण का खतरा: अधिक", "uncertain": "संक्रमण का खतरा: अनिश्चित"},
        # machine-assisted, pending clinician review
        "wound_type_heading": "घाव का प्रकार (यह निदान नहीं है)",
        "wound_type": {
            "surgical": "सर्जिकल घाव", "diabetic_foot_ulcer": "मधुमेह संबंधी पैर का घाव",
            "pressure_injury": "दबाव से हुआ घाव", "venous_leg_ulcer": "शिरा संबंधी पैर का घाव",
            "normal_no_wound": "सामान्य / कोई घाव नहीं दिखा (कम विश्वसनीयता)",
            "related_skin_condition": "संबंधित त्वचा स्थिति (घाव नहीं) — डॉक्टर से मिलें",
            "uncertain": "अनिश्चित — कृपया डॉक्टर से पूछें",
        },
        "remedies_heading": "दैनिक देखभाल मार्गदर्शन (केवल शैक्षणिक)",
        "remedies_review": "चिकित्सक समीक्षा के लिए प्रतीक्षित ड्राफ्ट मार्गदर्शन।",
        "diff_heading": "फोटो से क्या पता चलता है (यह निदान नहीं है)",
        "simple": {
            "infection": "संक्रमण के संकेत हो सकते हैं",
            "normal": "घाव सामान्य रूप से भर रहा है",
            "delayed": "घाव भरने में देर हो सकती है",
            "other": "अन्य / अनिश्चित — कृपया डॉक्टर से पूछें",
        },
        "redflags_heading": "इनमें से कुछ भी हो तो तुरंत मदद लें:",
        "redflags": ["बुखार", "बढ़ता दर्द", "फैलती लालिमा",
                     "बढ़ती सूजन", "मवाद या बदबू",
                     "घाव खुलना या अधिक रक्तस्राव"],
        # Reused from frontend/src/i18n/translations.ts (disclaimerShort).
        "disclaimer": "यह निदान नहीं है। उपचार या दवा में कोई भी बदलाव केवल अपने डॉक्टर की "
                      "सलाह पर करें।",
        "legacy": "यह रिकॉर्ड पुराने मॉडल से जांचा गया था, इसलिए संक्रमण या तात्कालिकता का "
                  "आकलन उपलब्ध नहीं है। कृपया डॉक्टर से पूछें या फोटो की फिर जांच करें।",
    },
}

_FONT_CANDIDATES = {
    "ta": [
        os.environ.get("WOUNDAI_TAMIL_FONT", ""),
        "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
        r"C:\Windows\Fonts\Nirmala.ttc",
        r"C:\Windows\Fonts\latha.ttf",
    ],
    "hi": [
        os.environ.get("WOUNDAI_HINDI_FONT", ""),
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        r"C:\Windows\Fonts\Nirmala.ttc",
        r"C:\Windows\Fonts\mangal.ttf",
    ],
}
_FONT_BOLD_CANDIDATES = {
    "ta": ["/usr/share/fonts/truetype/noto/NotoSansTamil-Bold.ttf",
           r"C:\Windows\Fonts\Nirmalab.ttc", r"C:\Windows\Fonts\lathab.ttf"],
    "hi": ["/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
           r"C:\Windows\Fonts\Nirmalab.ttc", r"C:\Windows\Fonts\mangalb.ttf"],
}


def _find_font(lang: str, bold: bool = False) -> Optional[str]:
    candidates = (_FONT_BOLD_CANDIDATES.get(lang, []) if bold else []) \
        + _FONT_CANDIDATES.get(lang, [])
    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def _shaped_text_image(text: str, lang: str, font_pt: float = 11,
                       bold: bool = False, color=(30, 41, 59),
                       width_cm: float = 17.6):
    """Render Tamil/Hindi text as a PNG flowable with correct shaping
    (Pillow + libraqm). Returns None if shaping/font is unavailable, so
    the caller can fall back to English instead of broken glyphs."""
    try:
        from PIL import Image, ImageDraw, ImageFont, features
        if not features.check("raqm"):
            return None
    except Exception:
        return None
    font_path = _find_font(lang, bold=bold)
    if not font_path:
        return None
    scale = 4  # render at 4x for print sharpness
    font = ImageFont.truetype(font_path, int(font_pt * scale))
    width_px = int(width_cm / 2.54 * 72 * scale)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if probe.textlength(trial, font=font) > width_px and line:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    line_h = int(font_pt * 1.45 * scale)
    img = Image.new("RGBA", (width_px, line_h * len(lines)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        draw.text((0, i * line_h), ln, font=font, fill=color + (255,))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    height_cm = width_cm * img.height / img.width
    return RLImage(buf, width=width_cm * cm, height=height_cm * cm)


def _simple_condition_key(condition: str) -> str:
    """Map a differential condition to a plain-language patient key.

    Unknown/new conditions (e.g. future wound-type or related-condition
    entries) must fall back to "other" (uncertain), NEVER "normal":
    silently rendering an unrecognised condition as "Healing looks
    normal" would be false reassurance. "normal" requires an explicit
    normal-healing match.
    """
    c = (condition or "").lower()
    if "infection" in c:
        return "infection"
    if "delayed" in c or "dehiscence" in c:
        return "delayed"
    if "normal" in c:
        return "normal"
    return "other"


def generate_patient_summary_pdf(
    output_pdf_path: Path,
    report_uid: str,
    record,
    patient_profile=None,
    patient_user=None,
    language: str = "en",
) -> Path:
    """One-page plain-language summary (EN/TA/HI). Additive Day 6."""
    lang = language if language in PATIENT_STRINGS else "en"
    s = PATIENT_STRINGS[lang]
    surg = _surgwound(record)

    # Decide rendering mode: native text for EN; shaped images for TA/HI
    # when possible; otherwise English fallback with a clear note.
    shaped = lang != "en" and _shaped_text_image("test", lang) is not None
    fallback_note = None
    if lang != "en" and not shaped:
        fallback_note = (
            f"Note: {'Tamil' if lang == 'ta' else 'Hindi'} text could not be rendered on "
            "this system (no suitable font / text-shaping support), so this summary is "
            "shown in English. TODO: install a Tamil/Devanagari font (e.g. Noto Sans) "
            "on the server."
        )
        lang, s = "en", PATIENT_STRINGS["en"]

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path), pagesize=A4,
        leftMargin=16 * mm, rightMargin=16 * mm,
        topMargin=22 * mm, bottomMargin=26 * mm,
        title=f"WoundAI Patient Summary {report_uid}",
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("p_title", parent=styles["Heading1"], fontSize=19,
                             textColor=NAVY, spaceAfter=4)
    h2_s = ParagraphStyle("p_h2", parent=styles["Heading2"], fontSize=13,
                          textColor=NAVY, spaceBefore=10, spaceAfter=5)
    body_s = ParagraphStyle("p_body", parent=styles["Normal"], fontSize=11,
                           textColor=SLATE, leading=15, spaceAfter=4)
    small_s = ParagraphStyle("p_small", parent=styles["Normal"], fontSize=8.5,
                             textColor=MUTED, leading=11.5)

    def text_flowable(text, pt=11, bold=False, color=(30, 41, 59), style=None):
        if shaped:
            img = _shaped_text_image(text, lang, font_pt=pt, bold=bold, color=color)
            if img is not None:
                return img
        return Paragraph(f"<b>{_esc(text)}</b>" if bold else _esc(text),
                         style or body_s)

    story = [text_flowable(s["title"], pt=19, bold=True, color=(11, 17, 32), style=title_s)]
    # Record IDs are Latin text; script fonts may lack Latin glyphs, so
    # the ID line always renders in Helvetica (never tofu boxes).
    story.append(text_flowable(f"{s['photo_date']}: {record.photo_date}",
                               pt=9.5, color=(100, 116, 139), style=small_s))
    story.append(Paragraph(
        f"Record: {_esc(getattr(record, 'record_uid', report_uid))}", small_s))
    story.append(Spacer(1, 0.35 * cm))
    if fallback_note:
        story.append(Paragraph(f"<b>{_esc(fallback_note)}</b>", body_s))
        story.append(Spacer(1, 0.2 * cm))

    if not surg:
        story.append(text_flowable(s["legacy"], pt=11, style=body_s))
    else:
        urg = surg.get("urgency") or {}
        inf = surg.get("infection_risk") or {}
        displayed = (urg.get("displayed_urgency") or urg.get("label") or "uncertain").lower()
        if urg.get("abstained") and urg.get("source", "model") == "model":
            displayed = "uncertain"
        bg, fg, _label = URGENCY_STYLE.get(displayed, URGENCY_STYLE["uncertain"])
        fg_rgb = (int(fg.red * 255), int(fg.green * 255), int(fg.blue * 255))

        # Traffic-light banner.
        banner = Table([[text_flowable(s["urgency"][displayed], pt=15, bold=True,
                                       color=fg_rgb,
                                       style=ParagraphStyle(
                                           "p_banner", parent=body_s, fontSize=15,
                                           leading=19, textColor=fg))]],
                       colWidths=[17.6 * cm])
        banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 1.4, fg),
            ("PADDING", (0, 0), (-1, -1), 12),
        ]))
        story.append(banner)
        # Traffic-light strip: GREEN / YELLOW / RED, active one highlighted.
        cells, strip_style = [], [
            ("GRID", (0, 0), (-1, -1), 0.6, MUTED),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]
        for i, key in enumerate(("green", "yellow", "red")):
            c_bg, c_fg, c_label = URGENCY_STYLE[key]
            active = key == displayed
            cells.append(Paragraph(
                f"<b>{c_label}</b>" if active else c_label,
                ParagraphStyle(f"strip_{key}", parent=body_s, fontSize=10,
                               textColor=c_fg if active else MUTED, alignment=1)))
            if active:
                strip_style.append(("BACKGROUND", (i, 0), (i, 0), c_bg))
                strip_style.append(("BOX", (i, 0), (i, 0), 1.6, c_fg))
        strip = Table([cells], colWidths=[5.85 * cm, 5.85 * cm, 5.85 * cm])
        strip.setStyle(TableStyle(strip_style))
        story.append(Spacer(1, 0.25 * cm))
        story.append(strip)
        story.append(Spacer(1, 0.3 * cm))

        applicable = surg.get("surgical_heads_applicable", True)
        wt = surg.get("wound_type") or {}
        if wt:
            wt_key = "uncertain" if wt.get("abstained") else (wt.get("label") or "uncertain")
            wt_text = s["wound_type"].get(wt_key, s["wound_type"]["uncertain"])
            story.append(text_flowable(
                f"{s['wound_type_heading']}: {wt_text} ({_pct(wt.get('confidence'))})",
                pt=12, bold=True, style=body_s))
        if applicable and inf:
            inf_key = (inf.get("label") or "uncertain").lower()
            story.append(text_flowable(
                f"{s['infection'].get(inf_key, s['infection']['uncertain'])} "
                f"({_pct(inf.get('confidence'))})",
                pt=12, bold=True, style=body_s))

        story.append(text_flowable(s["next_heading"], pt=13, bold=True,
                                   color=(11, 17, 32), style=h2_s))
        story.append(text_flowable(s["next"][displayed], pt=11.5, style=body_s))
        if urg.get("source") == "symptoms":
            story.append(Paragraph(
                "(Urgency was raised because of symptoms you reported — symptoms "
                "always come before the photo result.)", small_s))

        story.append(text_flowable(s["diff_heading"], pt=13, bold=True,
                                   color=(11, 17, 32), style=h2_s))
        if applicable:
            for d in (surg.get("differential") or [])[:3]:
                simple = s["simple"].get(_simple_condition_key(d.get("condition", "")),
                                         s["simple"]["other"])
                story.append(text_flowable(
                    f"{'•' if not shaped else '-'} {simple} — {_pct(d.get('confidence'))}", pt=11.5, style=body_s))
        else:
            for d in (wt.get("top3") or [])[:3]:
                name = s["wound_type"].get(d.get("label"), s["wound_type"]["uncertain"])
                story.append(text_flowable(
                    f"{'•' if not shaped else '-'} {name} — {_pct(d.get('confidence'))}", pt=11.5, style=body_s))

        # Remedies: at most 4 short bullets to keep the 1-page limit.
        remedies = surg.get("remedies") or {}
        entry = remedies.get("entry") or {}
        if entry:
            gated = bool(entry.get("gated_seek_care_only") or remedies.get("gated_reason"))
            bullets = []
            if gated:
                if entry.get("see_doctor"):
                    bullets.append(entry["see_doctor"])
            else:
                for field in ("food_habits", "lifestyle", "dos", "donts"):
                    if entry.get(field):
                        bullets.append(entry[field][0])
                if entry.get("see_doctor") and len(bullets) < 4:
                    bullets.append(entry["see_doctor"])
            bullets = bullets[:4]
            if bullets:
                story.append(text_flowable(s["remedies_heading"], pt=13, bold=True,
                                           color=(11, 17, 32), style=h2_s))
                for b in bullets:
                    # Guidance body is English pending TA/HI clinician review.
                    story.append(Paragraph(f"• {_esc(b)}", ParagraphStyle(
                        "p_remedy", parent=body_s, fontSize=10, leading=13)))
                if remedies.get("review_flag") or remedies.get("content_status") == "draft_for_clinician_review":
                    story.append(text_flowable(s["remedies_review"], pt=9, style=small_s))

    story.append(text_flowable(s["redflags_heading"], pt=13, bold=True,
                               color=(153, 27, 27), style=h2_s))
    for flag in s["redflags"]:
        story.append(text_flowable(f"[ ]  {flag}" if not shaped else f"- {flag}",
                                   pt=11.5, style=body_s))

    story.append(Spacer(1, 0.4 * cm))
    disc = Table([[text_flowable(s["disclaimer"], pt=10.5, style=body_s)]],
                 colWidths=[17.6 * cm])
    disc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
        ("BOX", (0, 0), (-1, -1), 1.0, AMBER_BORDER),
        ("PADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(disc)
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph(f"<b>{_esc(_honesty_line(surg))}</b>", small_s))
    if lang != "en":
        story.append(Paragraph(
            "Translation: machine-assisted, pending clinician review.", small_s))

    doc.build(story, canvasmaker=_numbered_canvas(
        "WOUNDAI  |  PATIENT SUMMARY"))
    return output_pdf_path
