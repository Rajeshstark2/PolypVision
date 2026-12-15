"""PDF and CSV report generation for PolypVision AI."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.inference.predictor import PredictionResult
from src.visualization.heatmaps import (
    render_binary_mask_rgb,
    render_probability_heatmap,
    render_segmentation_overlay,
)


def _numpy_to_rl_image(arr_rgb: np.ndarray, width_mm: float = 78.0) -> RLImage:
    h, w = arr_rgb.shape[:2]
    aspect = h / max(1, w)
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width_mm * mm, height=(width_mm * aspect) * mm)


def generate_analysis_pdf(
    prediction: PredictionResult,
    image_filename: str = "uploaded_image",
    overlay_alpha: float = 0.45,
    heatmap_alpha: float = 0.55,
    cmap_name: str = "turbo",
) -> bytes:
    """Generate a structured PDF report for a single analyzed colonoscopy image."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="PolypVision AI - Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PVTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.HexColor("#1D1D1F"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "PVSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#6E6E73"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "PVSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#1D1D1F"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PVBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1D1D1F"),
    )
    caption_style = ParagraphStyle(
        "PVCaption",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        textColor=colors.HexColor("#424245"),
        alignment=1,
    )
    disclaimer_style = ParagraphStyle(
        "PVDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#424245"),
        backColor=colors.HexColor("#F5F5F7"),
        borderPadding=8,
    )

    story = []
    story.append(Paragraph("PolypVision AI — Colorectal Polyp Segmentation Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; Input: {image_filename}",
            subtitle_style,
        )
    )

    # Metadata summary table
    meta_rows = [
        ["Model Architecture", prediction.architecture, "Checkpoint", prediction.checkpoint_name],
        ["Loss Function", prediction.loss_function, "Compute Device", prediction.device.upper()],
        ["Input Size (Model)", f"{prediction.image_size} x {prediction.image_size}", "Processing Time", f"{prediction.processing_time_ms:.1f} ms"],
        ["Predicted Polyp Area", f"{prediction.polyp_area_pct:.2f}%", "Threshold", f"{prediction.threshold:.2f}"],
    ]
    meta_table = Table(meta_rows, colWidths=[38 * mm, 50 * mm, 36 * mm, 54 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1D1D1F")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F5F7")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F5F5F7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D2D2D7")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Visualizations grid (2 x 2)
    story.append(Paragraph("Segmentation & Probability Visualizations", section_style))

    mask_rgb = render_binary_mask_rgb(prediction.pred_mask)
    overlay_rgb = render_segmentation_overlay(
        prediction.original_rgb, prediction.pred_mask, alpha=overlay_alpha
    )
    heatmap_rgb = render_probability_heatmap(
        prediction.original_rgb,
        prediction.prob_map,
        alpha=heatmap_alpha,
        cmap_name=cmap_name,
        blend_with_image=True,
    )

    vis_table = Table(
        [
            [_numpy_to_rl_image(prediction.original_rgb, 78), _numpy_to_rl_image(mask_rgb, 78)],
            [Paragraph("Original Image", caption_style), Paragraph("Predicted Binary Mask", caption_style)],
            [_numpy_to_rl_image(overlay_rgb, 78), _numpy_to_rl_image(heatmap_rgb, 78)],
            [
                Paragraph(f"Segmentation Overlay (alpha={overlay_alpha:.2f})", caption_style),
                Paragraph(f"Probability Heatmap (0.0 to 1.0, {cmap_name})", caption_style),
            ],
        ],
        colWidths=[88 * mm, 88 * mm],
    )
    vis_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(vis_table)

    # Optional Ground-Truth comparison & metrics
    story.append(Paragraph("Quantitative Evaluation", section_style))
    if prediction.metrics is not None and prediction.gt_mask is not None:
        m = prediction.metrics
        hd95_val = m.get("hd95", float("nan"))
        hd95_str = f"{hd95_val:.2f} px" if not np.isnan(hd95_val) else "N/A (empty mask)"
        metric_rows = [
            ["Metric", "Value", "Metric", "Value"],
            ["Dice Coefficient", f"{m['dice']:.4f}", "Precision", f"{m['precision']:.4f}"],
            ["Intersection over Union (IoU)", f"{m['iou']:.4f}", "Recall / Sensitivity", f"{m['recall']:.4f}"],
            ["Specificity", f"{m['specificity']:.4f}", "HD95", hd95_str],
        ]
        m_table = Table(metric_rows, colWidths=[52 * mm, 36 * mm, 52 * mm, 38 * mm])
        m_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F5F5F7")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D2D2D7")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(m_table)
    else:
        story.append(
            Paragraph(
                "No ground-truth segmentation mask was supplied for this image; "
                "Dice, IoU, and boundary evaluation metrics were not computed.",
                body_style,
            )
        )

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<b>Academic Research Disclaimer:</b> PolypVision AI is an academic research prototype "
            "developed for educational evaluation on colonoscopy segmentation benchmarks (Kvasir-SEG). "
            "It is not a certified medical device and must never be used to diagnose colorectal cancer, "
            "guide clinical interventions, or replace a qualified medical professional.",
            disclaimer_style,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
