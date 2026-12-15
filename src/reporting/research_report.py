"""Judge-ready academic research report PDF generator for PolypVision AI."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _draw_flow_diagram(
    title: str,
    boxes: List[Tuple[str, str]],
    accent_idx: int = -1,
) -> bytes:
    """Render a clean, minimalist left-to-right pipeline diagram as high-DPI PNG bytes."""
    n = len(boxes)
    fig, ax = plt.subplots(figsize=(8.2, 2.05), dpi=180)
    ax.set_xlim(0, n * 2.4)
    ax.set_ylim(0, 2.0)
    ax.axis("off")

    ax.text(0.05, 1.82, title, fontsize=10, fontweight="bold", color="#1D1D1F")

    box_w = 1.85
    box_h = 1.05
    y0 = 0.38

    for idx, (head, sub) in enumerate(boxes):
        x0 = idx * 2.4 + 0.12
        is_acc = idx == accent_idx
        facecolor = "#EEF5FD" if is_acc else "#FAFAFC"
        edgecolor = "#0071E3" if is_acc else "#D2D2D7"
        rect = patches.FancyBboxPatch(
            (x0, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            linewidth=1.2,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + box_w / 2.0,
            y0 + box_h * 0.65,
            head,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#005BBF" if is_acc else "#1D1D1F",
        )
        ax.text(
            x0 + box_w / 2.0,
            y0 + box_h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#424245",
        )
        if idx < n - 1:
            ax.annotate(
                "",
                xy=((idx + 1) * 2.4 + 0.06, y0 + box_h / 2.0),
                xytext=(x0 + box_w + 0.06, y0 + box_h / 2.0),
                arrowprops=dict(arrowstyle="->", color="#6E6E73", lw=1.2),
            )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _png_to_rl(png_bytes: bytes, width_mm: float = 174.0) -> RLImage:
    buf = io.BytesIO(png_bytes)
    return RLImage(buf, width=width_mm * mm, height=(width_mm * 0.25) * mm)


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
        if f != f:
            return "—"
        return f"{f:.{digits}f}"
    except Exception:
        return str(v)


def generate_research_report_pdf(
    dataset_info: Dict[str, Any],
    experiments: List[Dict[str, Any]],
    evaluations: List[Dict[str, Any]],
    small_polyp_rows: Optional[List[Dict[str, Any]]] = None,
    robustness_payload: Optional[Dict[str, Any]] = None,
    external_evaluations: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Build a 12-section judge-ready academic research PDF from real project records."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="PolypVision AI — Research Report",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle(
        "RTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#1D1D1F"),
        spaceAfter=4,
    )
    sub_st = ParagraphStyle(
        "RSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#6E6E73"),
        spaceAfter=10,
    )
    h2_st = ParagraphStyle(
        "RH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=colors.HexColor("#1D1D1F"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_st = ParagraphStyle(
        "RBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.2,
        textColor=colors.HexColor("#1D1D1F"),
        spaceAfter=5,
    )
    note_st = ParagraphStyle(
        "RNote",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#424245"),
        backColor=colors.HexColor("#F5F5F7"),
        borderPadding=7,
    )

    def _tbl_style(header_bg: str = "#F5F5F7") -> TableStyle:
        return TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1D1D1F")),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D2D2D7")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )

    story: List[Any] = []
    story.append(
        Paragraph(
            "PolypVision: An Intelligent Deep Learning Framework for Colorectal Polyp Segmentation Using Pixel-Wise Modulated Dice Loss",
            title_st,
        )
    )
    story.append(
        Paragraph(
            f"Research Evaluation &amp; System Report &nbsp;|&nbsp; Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; Academic Prototype",
            sub_st,
        )
    )

    # 1. Problem Statement
    story.append(Paragraph("1. Problem Statement", h2_st))
    story.append(
        Paragraph(
            "Automated colorectal polyp segmentation in colonoscopy frames suffers from two coupled challenges: "
            "(a) <b>class imbalance</b>, where polyp regions occupy a small fraction of the frame relative to mucosal background, and "
            "(b) <b>difficulty imbalance</b>, where easily classified background and interior pixels dominate training gradients over ambiguous polyp borders and flat/small lesions.",
            body_st,
        )
    )

    # 2. Base Paper & Contribution
    story.append(Paragraph("2. Base Research Paper and Contribution", h2_st))
    story.append(
        Paragraph(
            "Base paper: S. M. Hosseini, <i>\"Pixel-wise Modulated Dice Loss for Medical Image Segmentation\"</i>, "
            "IEEE Access, 2026 (DOI: 10.1109/ACCESS.2026.3683817; preprint arXiv:2506.15744). "
            "The paper introduces a lightweight pixel-level modulating factor m_{c,i} = |y_{c,i} - stop_grad(p_{c,i})|^{gamma_c} "
            "inside the squared-denominator Dice formulation so that hard boundary and misclassified pixels receive amplified gradient emphasis without breaking Dice optimization.",
            body_st,
        )
    )

    # 3. Existing Methods & Limitations
    story.append(Paragraph("3. Existing Methods and Limitations", h2_st))
    story.append(
        Paragraph(
            "Standard Binary Cross Entropy (BCE) treats all pixels independently and can under-segment small polyps under strong class imbalance. "
            "Standard region-based Dice Loss addresses class imbalance at the image level, but easy true-positive interior pixels still dilute gradients around thin or ambiguous polyp margins. "
            "Compound BCE + Dice helps stabilize training but does not explicitly modulate difficulty per pixel.",
            body_st,
        )
    )

    # 4. Proposed PolypVision System & Attribution
    story.append(Paragraph("4. Proposed PolypVision System &amp; Attribution", h2_st))
    story.append(
        Paragraph(
            "<b>Base Paper Contribution:</b> Pixel-Wise Modulated Dice Loss (PM Dice) formulation and focusing parameter design.<br/>"
            "<b>Existing Research Practice:</b> U-Net encoder-decoder architecture, standard segmentation augmentations, Dice/IoU/HD95 evaluation, and Monte Carlo Dropout uncertainty estimation.<br/>"
            "<b>Integrated System &amp; Extensions:</b> End-to-end FastAPI + React + PyTorch + SQLite research workbench integrating PM Dice with Boundary F1 error overlays, MC Dropout predictive entropy maps, ground-truth-stratified small-polyp analysis, controlled perturbation robustness testing, reproducible split/experiment tracking, and optional external dataset evaluation.",
            body_st,
        )
    )

    # 5. System Architecture + Diagram
    story.append(Paragraph("5. System Architecture", h2_st))
    arch_png = _draw_flow_diagram(
        "Figure 1. PolypVision End-to-End System Architecture",
        [
            ("React + TS UI", "Analysis, Dataset,\nModel Lab, Evaluation"),
            ("FastAPI REST API", "Inference, Async Jobs,\nPDF/CSV Export"),
            ("PyTorch Engine", "U-Net + PM Dice,\nMC Dropout"),
            ("Evaluation Suite", "Boundary F1, HD95,\nSmall-Polyp, Robustness"),
            ("SQLite + Disk", "Checkpoints (.pth),\nRegistry & History"),
        ],
        accent_idx=2,
    )
    story.append(_png_to_rl(arch_png))
    story.append(Spacer(1, 4))

    # 6. Dataset & Split Methodology + Training Pipeline Diagram
    story.append(Paragraph("6. Dataset and Split Methodology", h2_st))
    splits = dataset_info.get("splits", {})
    story.append(
        Paragraph(
            f"Dataset: Kvasir-SEG (Jha et al., 2020) comprising {dataset_info.get('valid_pairs', 0)} validated colonoscopy image-mask pairs "
            f"({dataset_info.get('dataset_size_mb', 0):.2f} MB raw). Images are deduplicated by SHA-256 hash and stratified by polyp area ratio into "
            f"<b>Train: {splits.get('train', 0)}</b> (70%), <b>Validation: {splits.get('val', 0)}</b> (15%), and <b>Held-Out Test: {splits.get('test', 0)}</b> (15%). "
            "Test images are strictly excluded from training and early-stopping checkpoint selection.",
            body_st,
        )
    )
    train_png = _draw_flow_diagram(
        "Figure 2. Reproducible Training Pipeline",
        [
            ("Kvasir-SEG Split", "700 Train / 150 Val\n(SHA-256 isolated)"),
            ("Preprocessing", "Resize + Normalize\nTrain-only Augs"),
            ("U-Net Forward", "4-stage Encoder-\nDecoder + Dropout2d"),
            ("Loss Optimization", "PM Dice / Dice / BCE\n(Adam Optimizer)"),
            ("Checkpointing", "Best Val Dice saved;\nHeld-Out Test Eval"),
        ],
        accent_idx=3,
    )
    story.append(_png_to_rl(train_png))
    story.append(Spacer(1, 4))

    # 7. U-Net & PM Dice Methodology + Inference Diagram
    story.append(Paragraph("7. U-Net and PM Dice Methodology", h2_st))
    story.append(
        Paragraph(
            "The U-Net architecture uses 4 downsampling blocks (Conv3x3-BN-ReLU-Dropout2d-Conv3x3-BN-ReLU + MaxPool2d), skip concatenations, and 4 upsampling decoder stages. "
            "For PM Dice (Eq. 5, Hosseini 2026), binary foreground (c=1) and background (c=0) classes are averaged with modulating term "
            "m_{c,i} = |y_{c,i} - p_{c,i}.detach()|^{gamma_c} and smoothing eps = 1e-4, preserving gradient flow solely through p_{c,i}.",
            body_st,
        )
    )
    inf_png = _draw_flow_diagram(
        "Figure 3. Inference, Probability & Uncertainty Pipeline",
        [
            ("Input Image", "JPG/PNG decoded\n& resized to SxS"),
            ("U-Net Sigmoid", "1 pass (eval) or\nT MC Dropout passes"),
            ("Alignment", "Bilinear resize back\nto original HxW"),
            ("Mask & Boundary", "Threshold -> Binary\n& Contour Overlay"),
            ("Calibrated Maps", "Probability [0,1] &\nPredictive Entropy"),
        ],
        accent_idx=1,
    )
    story.append(_png_to_rl(inf_png))

    story.append(PageBreak())

    # 8. Additional Research Modules + Evaluation Diagram
    story.append(Paragraph("8. Additional Research Modules", h2_st))
    story.append(
        Paragraph(
            "<b>Boundary Quality:</b> Extracts 1-px contours and computes HD95 and Boundary F1 at 3 px tolerance, visualizing TP overlap, missed GT (FN), and extra predictions (FP).<br/>"
            "<b>MC Dropout Uncertainty:</b> Keeps BatchNorm frozen while enabling Dropout2d over T stochastic passes to compute predictive entropy (model variability, not clinical certainty).<br/>"
            "<b>Small-Polyp Analysis:</b> Stratifies test images by ground-truth polyp area percentage (&lt;5%, 5–20%, &gt;20%).<br/>"
            "<b>Robustness Testing:</b> Evaluates checkpoints on controlled synthetic brightness, contrast, Gaussian noise, and Gaussian blur copies without altering stored data.<br/>"
            "<b>External Generalization:</b> Evaluates user-supplied external datasets zero-shot without mixing them into Kvasir-SEG.",
            body_st,
        )
    )
    eval_png = _draw_flow_diagram(
        "Figure 4. Research Evaluation Pipeline",
        [
            ("Held-Out Test", "150 unseen images\nat native HxW"),
            ("Region Metrics", "Dice, IoU, Prec,\nRec, Spec"),
            ("Boundary Metrics", "HD95 & Boundary F1\n(3 px tolerance)"),
            ("Stratification", "Small / Medium /\nLarge GT Groups"),
            ("Stress & External", "Perturbations &\nZero-Shot Datasets"),
        ],
        accent_idx=2,
    )
    story.append(_png_to_rl(eval_png))
    story.append(Spacer(1, 6))

    # 9. Experimental Settings
    story.append(Paragraph("9. Experimental Settings (Recorded)", h2_st))
    if experiments:
        exp_rows = [["Experiment", "Arch", "Loss", "Seed", "Epochs", "Batch", "LR", "Res", "Params"]]
        for e in experiments:
            exp_rows.append(
                [
                    str(e.get("experiment_name", "")),
                    str(e.get("architecture", "UNet")),
                    str(e.get("loss_function", "")),
                    str(e.get("seed", 42)),
                    f"{e.get('epochs_completed', 0)}/{e.get('epochs_planned', 0)}",
                    str(e.get("batch_size", "")),
                    str(e.get("learning_rate", "")),
                    f"{e.get('image_size', 256)}",
                    str(e.get("parameter_count") or "—"),
                ]
            )
        t_exp = Table(exp_rows, colWidths=[33 * mm, 30 * mm, 16 * mm, 10 * mm, 14 * mm, 12 * mm, 14 * mm, 12 * mm, 20 * mm])
        t_exp.setStyle(_tbl_style())
        story.append(t_exp)
    else:
        story.append(Paragraph("No training experiments have been recorded yet.", body_st))

    # 10. Actual Measured Results
    story.append(Paragraph("10. Actual Measured Results", h2_st))
    if experiments:
        res_rows = [["Experiment", "Best Val Dice", "Test Dice", "Test IoU", "Precision", "Recall", "Spec.", "BF1", "HD95 (px)"]]
        for e in experiments:
            res_rows.append(
                [
                    str(e.get("experiment_name", "")),
                    _fmt(e.get("best_val_dice")),
                    _fmt(e.get("test_dice")),
                    _fmt(e.get("test_iou")),
                    _fmt(e.get("test_precision")),
                    _fmt(e.get("test_recall")),
                    _fmt(e.get("test_specificity")),
                    _fmt(e.get("test_boundary_f1")),
                    _fmt(e.get("test_hd95"), 2),
                ]
            )
        t_res = Table(res_rows, colWidths=[32 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 16 * mm, 16 * mm, 16 * mm, 18 * mm])
        t_res.setStyle(_tbl_style())
        story.append(t_res)
    else:
        story.append(Paragraph("No measured test results available yet.", body_st))

    # 11. Ablation, Small-Polyp & Robustness Analysis
    story.append(Paragraph("11. Comparison, Small-Polyp &amp; Robustness Analysis", h2_st))
    if small_polyp_rows:
        sp_rows = [["GT Size Group", "Rule", "Count", "Dice (Mean±SD)", "IoU (Mean±SD)", "Boundary F1", "HD95 (px)"]]
        for r in small_polyp_rows:
            sp_rows.append(
                [
                    str(r.get("group")),
                    str(r.get("rule")),
                    str(r.get("count")),
                    f"{_fmt(r.get('dice_mean'))} ± {_fmt(r.get('dice_std'))}",
                    f"{_fmt(r.get('iou_mean'))} ± {_fmt(r.get('iou_std'))}",
                    _fmt(r.get("boundary_f1_mean")),
                    _fmt(r.get("hd95_mean"), 2),
                ]
            )
        t_sp = Table(sp_rows, colWidths=[24 * mm, 32 * mm, 14 * mm, 30 * mm, 30 * mm, 20 * mm, 20 * mm])
        t_sp.setStyle(_tbl_style())
        story.append(t_sp)
        story.append(Spacer(1, 5))
    else:
        story.append(Paragraph("Small-polyp breakdown: Run evaluation to populate per-image size groups.", body_st))

    if robustness_payload and robustness_payload.get("results"):
        rb_rows = [["Perturbation", "Strength", "Dice Mean", "Delta vs Clean", "IoU Mean", "Boundary F1"]]
        for r in robustness_payload["results"]:
            rb_rows.append(
                [
                    str(r.get("label")),
                    str(r.get("strength")),
                    _fmt(r.get("dice_mean")),
                    _fmt(r.get("dice_delta")),
                    _fmt(r.get("iou_mean")),
                    _fmt(r.get("boundary_f1_mean")),
                ]
            )
        t_rb = Table(rb_rows, colWidths=[44 * mm, 20 * mm, 25 * mm, 28 * mm, 25 * mm, 28 * mm])
        t_rb.setStyle(_tbl_style())
        story.append(t_rb)
    else:
        story.append(
            Paragraph(
                "Robustness testing: Not yet executed in the Evaluation workspace.",
                body_st,
            )
        )

    if external_evaluations:
        story.append(Spacer(1, 5))
        ext_rows = [["External Dataset", "Images", "Checkpoint", "Dice", "IoU", "Boundary F1", "HD95 (px)"]]
        for item in external_evaluations:
            s = item.get("summary", {})
            ext_rows.append(
                [
                    str(s.get("dataset_name", "")),
                    str(s.get("num_images", 0)),
                    str(s.get("experiment_name", "")),
                    _fmt(s.get("dice_mean")),
                    _fmt(s.get("iou_mean")),
                    _fmt(s.get("boundary_f1_mean")),
                    _fmt(s.get("hd95_mean"), 2),
                ]
            )
        t_ext = Table(ext_rows, colWidths=[34 * mm, 16 * mm, 36 * mm, 20 * mm, 20 * mm, 22 * mm, 22 * mm])
        t_ext.setStyle(_tbl_style())
        story.append(t_ext)

    # 12. Limitations & Future Work
    story.append(Paragraph("12. Limitations, Academic Disclaimer &amp; Future Work", h2_st))
    story.append(
        Paragraph(
            "• Current training runs were executed on CPU (~2.5 min/epoch for base=32 at 256x256); longer multi-seed 20+ epoch schedules and GPU acceleration are recommended before drawing final comparative conclusions between Dice and PM Dice.<br/>"
            "• Synthetic robustness perturbations test controlled sensitivity and do not replace multi-center clinical validation.<br/>"
            "• <b>Academic Disclaimer:</b> PolypVision AI is an educational research prototype and must never be used for cancer diagnosis or clinical decision-making.",
            note_st,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
