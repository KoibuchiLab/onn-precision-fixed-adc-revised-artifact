#!/usr/bin/env python3
"""Build the four-page coauthor/referee report from completed measurements.

Run analyze_results.py first. This generator refuses to run until all six
required conditions for both architectures, their prediction files, and paired
statistics are complete and mutually consistent. It performs no evaluation or
calibration and never substitutes expected accuracies for missing results.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from html import escape
import json
import math
from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)


MODELS = ("resnet20", "resnet56")
MODES = (
    "fp32", "weight6_only", "direct_q4", "proposed_q4_s2", "direct_q5", "direct_q6",
)
NAMES = {"resnet20": "ResNet-20", "resnet56": "ResNet-56"}
EXPECTED_MODELS = {
    "resnet20": {"nparams": 272474, "nconv": 21, "nlinear": 1},
    "resnet56": {"nparams": 855770, "nconv": 57, "nlinear": 1},
}
PRIMARY_PAIR = "q4_two_vs_one"
Q5_PAIR = "q4_two_vs_direct_q5"
INK = colors.HexColor("#18323E")
MUTED = colors.HexColor("#526874")
TEAL = colors.HexColor("#007F82")
ORANGE = colors.HexColor("#B96C34")
PALE = colors.HexColor("#EDF5F5")
LIGHT = colors.HexColor("#F3F6F8")
RULE = colors.HexColor("#D6E0E4")
WHITE = colors.white


def read_json(path: Path):
    if not path.is_file():
        raise RuntimeError(f"Required completed input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def close(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def load_inputs(root: Path, results: Path):
    """Require 12 completed records and current, verified paired analysis."""
    stats = read_json(results / "paired_statistics.json")
    manifest = read_json(results / "analysis_manifest.json")
    if not stats.get("all_primary_conditions_complete") or not manifest.get("all_primary_conditions_complete"):
        raise RuntimeError("The 12 required full-test records are not marked complete by the analysis.")
    if stats.get("bootstrap_draws") != 20000:
        raise RuntimeError("This report requires the specified 20,000-draw paired bootstrap.")
    audit_inputs = {(item["architecture"], item["condition"]): item for item in manifest["inputs"]}
    pairs = {(item["architecture"], item["comparison"]): item for item in stats["comparisons"]}
    records = {}
    configs = {}
    calibrations = {}
    for architecture in MODELS:
        folder = results / architecture
        configs[architecture] = read_json(folder / "configuration.json")
        calibrations[architecture] = read_json(folder / "calibration.json")
        config = configs[architecture]
        cal = calibrations[architecture]
        for key, expected in EXPECTED_MODELS[architecture].items():
            if config.get(key) != expected:
                raise RuntimeError(f"Unexpected {architecture} {key}; report specification needs review.")
        if config.get("test_n") != 10000 or config.get("calibration_n") != 2048:
            raise RuntimeError("Report requires 10,000 test and 2,048 calibration images per model.")
        if not (cal.get("training_count") == 2048 and cal.get("training_indices") == [0, 2047]
                and close(cal.get("percentile", 0), 99.9) and cal.get("qx") == 6
                and cal.get("qw") == 6 and cal.get("sx") == 2):
            raise RuntimeError("Calibration contract differs from the report specification.")
        if len(cal["layers"]) != config["nconv"] + config["nlinear"]:
            raise RuntimeError("Calibrated operator count differs from the full-network operator count.")
        records[architecture] = {}
        for mode in MODES:
            result_path = folder / f"result_{mode}.json"
            prediction_path = folder / f"predictions_{mode}.npz"
            row = read_json(result_path)
            if (row.get("mode") != mode or row.get("test_n") != 10000
                    or row.get("all_conv_and_fc") is not True
                    or not 0 <= int(row["correct"]) <= 10000
                    or not close(row["accuracy"], row["correct"] / 10000)):
                raise RuntimeError(f"Invalid or incomplete full-test result: {result_path}")
            evidence = audit_inputs.get((architecture, mode))
            if evidence is None or not prediction_path.is_file():
                raise RuntimeError(f"Missing prediction/audit evidence for {architecture}/{mode}.")
            if (sha256(result_path) != evidence["result_sha256"]
                    or sha256(prediction_path) != evidence["prediction_sha256"]):
                raise RuntimeError("Analysis is stale relative to measured inputs; rerun analyze_results.py.")
            records[architecture][mode] = row
        for pair_name, left, right in (
            (PRIMARY_PAIR, "proposed_q4_s2", "direct_q4"),
            (Q5_PAIR, "proposed_q4_s2", "direct_q5"),
        ):
            pair = pairs.get((architecture, pair_name))
            if pair is None or pair.get("test_n") != 10000 or pair.get("bootstrap_draws") != 20000:
                raise RuntimeError(f"Missing complete paired statistics: {architecture}/{pair_name}")
            expected_delta = 100 * (records[architecture][left]["accuracy"] - records[architecture][right]["accuracy"])
            if (pair.get("lhs") != left or pair.get("rhs") != right
                    or not close(pair["delta_pp"], expected_delta)
                    or not close(pair["lhs_accuracy_percent"], 100 * records[architecture][left]["accuracy"])
                    or not close(pair["rhs_accuracy_percent"], 100 * records[architecture][right]["accuracy"])):
                raise RuntimeError("Paired comparison does not match the completed accuracy records.")
            if pair["paired_bootstrap95_low_pp"] > pair["paired_bootstrap95_high_pp"]:
                raise RuntimeError("Invalid paired confidence interval.")
    figure = results / "accuracy_resnet.png"
    if not figure.is_file():
        raise RuntimeError("Required results/accuracy_resnet.png is missing; run analyze_results.py first.")
    return records, configs, calibrations, pairs, stats, manifest, figure


def register_fonts():
    folder = Path("/usr/share/fonts/truetype/dejavu")
    candidates = [("ReportSans", "DejaVuSans.ttf"), ("ReportSans-Bold", "DejaVuSans-Bold.ttf"),
                  ("ReportSans-Oblique", "DejaVuSans-Oblique.ttf")]
    if all((folder / filename).is_file() for _, filename in candidates):
        for name, filename in candidates:
            pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
        pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSans-Bold", italic="ReportSans-Oblique", boldItalic="ReportSans-Bold")
        return "ReportSans", "ReportSans-Bold"
    return "Helvetica", "Helvetica-Bold"


def make_styles(regular: str, bold: str):
    base = dict(fontName=regular, textColor=INK, fontSize=9.2, leading=13.2, spaceAfter=7)
    return {
        "body": ParagraphStyle("Body", **base),
        "small": ParagraphStyle("Small", **{**base, "fontSize": 8, "leading": 11, "textColor": MUTED, "spaceAfter": 5}),
        "tiny": ParagraphStyle("Tiny", **{**base, "fontSize": 7.3, "leading": 9.7, "textColor": MUTED, "spaceAfter": 3}),
        "title": ParagraphStyle("Title", fontName=bold, fontSize=22, leading=26, textColor=INK, spaceAfter=5),
        "page_title": ParagraphStyle("PageTitle", fontName=bold, fontSize=19, leading=24, textColor=INK, spaceAfter=10),
        "subtitle": ParagraphStyle("Subtitle", fontName=regular, fontSize=10.4, leading=14, textColor=MUTED, spaceAfter=10),
        "heading": ParagraphStyle("Heading", fontName=bold, fontSize=11.5, leading=15, textColor=INK, spaceBefore=10, spaceAfter=6),
        "cell": ParagraphStyle("Cell", fontName=regular, fontSize=8.7, leading=11.7, textColor=INK, spaceAfter=0),
        "cell_small": ParagraphStyle("CellSmall", fontName=regular, fontSize=8, leading=10.7, textColor=INK, spaceAfter=0),
        "head_cell": ParagraphStyle("HeadCell", fontName=bold, fontSize=8.5, leading=11, textColor=WHITE, spaceAfter=0),
        "number": ParagraphStyle("Number", fontName=bold, fontSize=23, leading=29, textColor=TEAL, spaceAfter=1),
        "card_head": ParagraphStyle("CardHead", fontName=bold, fontSize=10, leading=13, textColor=INK, spaceAfter=1),
        "equation": ParagraphStyle("Equation", fontName=regular, fontSize=9.5, leading=16, textColor=INK, spaceAfter=5),
    }


def build_report(root: Path, results: Path, output: Path):
    records, configs, calibrations, pairs, stats, manifest, figure = load_inputs(root, results)
    regular, bold = register_fonts()
    styles = make_styles(regular, bold)
    rl_config.invariant = 1
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=45, rightMargin=45, topMargin=52,
        bottomMargin=43, title="Additional CIFAR-10 / ResNet Evaluation",
        author="Fixed-range precision recovery research artifact",
        subject="Full-test, paired evaluation of stationary input decomposition on ResNet-20 and ResNet-56",
    )
    # SimpleDocTemplate's default Frame has 6 pt padding on each side.
    # Fit tables and figures to that usable width rather than the outer frame.
    width = doc.width - 12
    story = []

    def p(text, style="body"):
        return Paragraph(text, styles[style])

    def add(text, style="body"):
        story.append(p(text, style))

    def table(rows, widths, highlight=(), small=False):
        body_style = "cell_small" if small else "cell"
        cells = [[p(str(cell), "head_cell" if r == 0 else body_style) for cell in row]
                 for r, row in enumerate(rows)]
        obj = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LINEBELOW", (0, 0), (-1, 0), .5, INK),
            ("LINEBELOW", (0, 1), (-1, -1), .35, RULE),
        ]
        for r in range(1, len(rows)):
            if r in highlight:
                commands.append(("BACKGROUND", (0, r), (-1, r), PALE))
            elif r % 2 == 0:
                commands.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
        obj.setStyle(TableStyle(commands))
        return obj

    def acc(architecture, mode):
        return 100.0 * records[architecture][mode]["accuracy"]

    def signed(value, digits=2):
        return f"{value:+.{digits}f}"

    def ci(pair):
        return f"[{signed(pair['paired_bootstrap95_low_pp'])}, {signed(pair['paired_bootstrap95_high_pp'])}]"

    def page_break(title, subtitle):
        story.append(PageBreak())
        add(title, "page_title")
        add(subtitle, "subtitle")

    def page_art(canvas, document):
        canvas.saveState()
        page_w, page_h = A4
        canvas.setFillColor(MUTED)
        canvas.setFont(regular, 7)
        canvas.drawString(45, page_h - 25, "FIXED-RANGE PRECISION RECOVERY  /  ADDITIONAL EVALUATION")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(.45)
        canvas.line(45, page_h - 33, page_w - 45, page_h - 33)
        canvas.line(45, 33, page_w - 45, 33)
        canvas.setFont(regular, 7)
        canvas.drawString(45, 21, "CIFAR-10  |  one pretrained checkpoint per architecture  |  29 November 2026")
        canvas.drawRightString(page_w - 45, 21, f"{document.page} / 4")
        canvas.restoreState()

    # PAGE 1 - actual results first.
    add("CIFAR-10: deep ResNet evaluation", "title")
    add("Fixed-range precision recovery with stationary 6-bit weights", "subtitle")
    add("All convolution and classifier operators; all <b>10,000 official test images</b>. The primary comparison adds a residual pass with the same 4-bit input and ADC interfaces.")
    cards = []
    for architecture in MODELS:
        pair = pairs[architecture, PRIMARY_PAIR]
        cards.append([
            p(NAMES[architecture], "card_head"),
            p(f"{signed(pair['delta_pp'])} pp", "number"),
            p(f"Paired 95% CI {ci(pair)} pp", "small"),
        ])
    card_table = Table([[cards[0], "", cards[1]]], colWidths=[(width - 12) / 2, 12, (width - 12) / 2])
    card_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), PALE), ("BACKGROUND", (2, 0), (2, 0), PALE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(card_table)
    story.append(Spacer(1, 9))
    rows = [["Condition", "Input / ADC bits", "Passes", "ResNet-20", "ResNet-56"]]
    labels = {
        "fp32": ("Original FP32", "FP32 / FP32", "1"),
        "weight6_only": ("6-bit weights only", "FP32 / FP32", "1"),
        "direct_q4": ("Direct, q = 4", "4 / 4", "1"),
        "proposed_q4_s2": ("Input decomposition, q = 4", "4 / 4", "2"),
        "direct_q5": ("Direct, q = 5", "5 / 5", "1"),
        "direct_q6": ("Direct, q = 6", "6 / 6", "1"),
    }
    for mode in MODES:
        label, bit_label, passes = labels[mode]
        rows.append([label, bit_label, passes, f"{acc('resnet20', mode):.2f}%", f"{acc('resnet56', mode):.2f}%"])
    story.append(table(rows, [176, 101, 54, (width - 331) / 2, (width - 331) / 2], highlight=(4,), small=True))
    story.append(Spacer(1, 6))
    add("All conditions except original FP32 retain the same quantized 6-bit weights. The measured FP32 baselines reproduce the checkpoint source's reported 92.60% and 94.37%.", "small")
    image_width, image_height = ImageReader(str(figure)).getSize()
    image_print_width = min(500, width)
    # Supply dimensions at construction. Reading lazy image dimensions after
    # assigning drawWidth can reset drawWidth to the source pixel width.
    img = Image(str(figure), width=image_print_width,
                height=image_height * image_print_width / image_width)
    story.append(img)
    add("Figure 1. Completed full-test results. Bars show accuracy; error bars are Wilson 95% intervals. Primary effect intervals above use paired comparisons, detailed on page 3.", "tiny")

    # PAGE 2 - exact experimental contract.
    page_break("What was evaluated", "Two checkpoints, shared ranges, and paired full-test inference.")
    model_rows = [["Architecture", "Parameters", "Conv. operators", "Classifier", "Test images"]]
    for architecture in MODELS:
        c = configs[architecture]
        model_rows.append([NAMES[architecture], f"{c['nparams']:,}", str(c["nconv"]), str(c["nlinear"]), "10,000"])
    story.append(table(model_rows, [89, 85, 165, 76, width - 415], small=True))
    add("The names 20 and 56 describe main-path depth. The selected implementation also has two learned 1 x 1 projection shortcuts; these are included in the simulation [1, 3].", "small")
    add("Shared experimental conditions", "heading")
    protocol_rows = [
        ["Element", "Implemented contract"],
        ["Weights", "One pretrained checkpoint per architecture; no retraining, fine-tuning, or quantization-aware training. Symmetric entrywise q<sub>w</sub> = 6 quantization uses one global absolute-maximum scale for each layer. The resulting weight matrix is identical across passes and compared low-bit modes."],
        ["Inputs", "Each full unfolded convolution patch is one logical input vector. Every residual pass computes a power-of-two BFP scale from that digitally available vector. The final classifier uses the same vector rule."],
        ["ADC calibration", "Use the first 2,048 official training images in order, without augmentation. Observe two passes at q<sub>x</sub> = q<sub>w</sub> = 6, with ADC quantization bypassed during observation, following the original materialized artifact. Compute the exact 99.9th percentile of absolute pre-ADC components using streaming upper-tail order statistics."],
        ["Frozen readout", "Freeze one ADC full scale for each layer. Reuse it for all test images, interface precisions, and passes. Digitize and clip every partial output separately before rescaling and accumulation. Test images do not set the ranges."],
        ["Electronic operations", "FP32 accumulation, a single post-accumulation bias, batch normalization in evaluation mode, residual addition, ReLU, and pooling. Batch normalization is not fused into the weight matrix."],
        ["Dataset / preprocessing", "All 10,000 test images in identical order. Divide RGB pixels by 255; use channel mean (0.4914, 0.4822, 0.4465) and standard deviation (0.2023, 0.1994, 0.2010). Keep 32 x 32 resolution without augmentation [2, 3]."],
    ]
    story.append(table(protocol_rows, [99, width - 99], small=True))
    add("Layer computation", "heading")
    equations = [
        "B<sub>q</sub> = 2<super>q-1</super> - 1;  alpha<sub>i</sub> = 2<super>ceil(log<sub>2</sub> ||r<sub>i</sub>||<sub>infinity</sub>)</super>",
        "m<sub>i</sub> = Q<sub>q</sub>(r<sub>i</sub> / alpha<sub>i</sub>; 1);  r<sub>i+1</sub> = r<sub>i</sub> - alpha<sub>i</sub> m<sub>i</sub>",
        "y = sum<sub>i</sub> alpha<sub>i</sub> Q<sub>q</sub>(W<sub>6</sub> m<sub>i</sub>; A<sub>layer</sub>) + bias",
    ]
    equation_box = Table([[[p(x, "equation") for x in equations]]], colWidths=[width])
    equation_box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(equation_box)
    add("Q is the signed uniform round-and-clip quantizer with the indicated full scale. The zero residual uses alpha = 1 and maps to zero. Direct inference is the same procedure with one pass.", "small")

    # PAGE 3 - paired evidence and comparator interpretation.
    page_break("Effect size and interpretation", "Percentage-point differences are paired on the same 10,000 test images.")
    comparison_rows = [["Model", "Contrast (left minus right)", "Difference", "Paired 95% CI"]]
    for architecture in MODELS:
        for name, label in [(PRIMARY_PAIR, "2-pass q4 minus Direct q4"), (Q5_PAIR, "2-pass q4 minus Direct q5")]:
            pair = pairs[architecture, name]
            comparison_rows.append([NAMES[architecture], label, f"{signed(pair['delta_pp'])} pp", ci(pair) + " pp"])
    story.append(table(comparison_rows, [81, 181, 78, width - 340], highlight=(1, 3), small=True))
    story.append(Spacer(1, 8))
    primary = [pairs[architecture, PRIMARY_PAIR] for architecture in MODELS]
    if all(pair["delta_pp"] > 0 for pair in primary):
        add("<b>Both architectures gain accuracy from the second 4-bit pass.</b> The treatment changes the pass count while preserving each model's weights, ADC ranges, test images, and digital operations.")
    elif all(pair["delta_pp"] < 0 for pair in primary):
        add("<b>Both architectures lose accuracy with the second 4-bit pass under this protocol.</b> This measured outcome is retained; no accuracy improvement is assumed by the report.")
    else:
        add("<b>The primary effects differ across architectures.</b> Interpret the signed differences and their paired intervals directly; the report does not assume that an additional pass must improve task accuracy.")
    q5_messages = []
    for architecture in MODELS:
        pair = pairs[architecture, Q5_PAIR]
        delta = pair["delta_pp"]
        relation = "above" if delta > 0 else "below" if delta < 0 else "equal to"
        amount = f"{abs(delta):.2f} pp " if delta else ""
        q5_messages.append(f"{NAMES[architecture]}: two-pass q4 is {amount}{relation} Direct q5")
    add("<b>Comparison with a wider interface.</b> " + "; ".join(q5_messages) + ". Two 4-bit passes and one 5-bit pass are distinct operating points; accuracy comparisons do not establish their system energy or latency ranking.")
    add("Recovery relative to the measured references", "heading")
    gap_rows = [["Metric", "ResNet-20", "ResNet-56"]]
    metric_rows = []
    for architecture in MODELS:
        d4, s2, d5 = (acc(architecture, m) for m in ("direct_q4", "proposed_q4_s2", "direct_q5"))
        denominator = d5 - d4
        recovery = f"{100 * (s2 - d4) / denominator:.1f}%" if denominator > 0 else "Not defined"
        metric_rows.append([
            f"{denominator:.2f} pp", recovery,
            f"{acc(architecture, 'fp32') - acc(architecture, 'weight6_only'):.2f} pp",
            f"{acc(architecture, 'weight6_only') - s2:.2f} pp",
        ])
    for i, label in enumerate([
        "Direct q5 minus Direct q4",
        "Fraction of that gap recovered by two-pass q4",
        "FP32 minus 6-bit-weights-only reference",
        "6-bit-weights-only reference minus two-pass q4",
    ]):
        gap_rows.append([label, metric_rows[0][i], metric_rows[1][i]])
    story.append(table(gap_rows, [294, (width - 294) / 2, (width - 294) / 2], small=True))
    add("Recovery fraction = (two-pass q4 - Direct q4) / (Direct q5 - Direct q4), reported only when the denominator is positive and not capped at 100%. The weights-only condition is a measured reference for remaining interface loss, not a rigorous accuracy upper bound or an additive error decomposition.", "small")
    add("Paired evidence and uncertainty", "heading")
    discordant_rows = [["Model", "Corrected errors (2-pass correct, Direct q4 wrong)", "New errors (2-pass wrong, Direct q4 correct)"]]
    for architecture in MODELS:
        pair = pairs[architecture, PRIMARY_PAIR]
        discordant_rows.append([NAMES[architecture], str(pair["n10_lhs_correct_rhs_wrong"]), str(pair["n01_lhs_wrong_rhs_correct"])])
    story.append(table(discordant_rows, [81, (width - 81) / 2, (width - 81) / 2], small=True))
    story.append(Spacer(1, 7))
    add("Intervals use 20,000 nonparametric paired-bootstrap draws, seed 20261129, resampling the joint correctness outcomes. The 2.5th and 97.5th percentiles describe test-image sampling uncertainty <b>conditional on the single checkpoint and frozen calibration</b>. They do not estimate training-seed or calibration-set variation. Exact McNemar statistics are retained in paired_statistics.json; optional comparisons are not used to redefine the primary outcome.", "small")

    # PAGE 4 - claims, sources, and reusable artifact map.
    page_break("Scope, provenance, and reproduction", "Evidence suitable for a revision: actual full-test inference with a traceable checkpoint and calibration contract.")
    add("What the additional evidence addresses", "heading")
    add("Natural color images and 20-/56-layer residual networks extend the shallow-workload evidence. Every convolution and classifier, including learned shortcut projections, encounters the modeled interfaces. The two depths provide a reproducible deep-CNN comparison [1-3].")
    add("This is an <b>algorithm-level effective-matrix simulation</b>. It does not include MZI phase compilation, finite optical tiles, receiver noise, or physical photonic latency/energy. BERT was not evaluated. The accuracy conclusions remain conditional on the tested checkpoints and calibration.")
    add("Primary sources", "heading")
    sources = [
        ("[1] ResNet architecture", "K. He et al. Deep Residual Learning for Image Recognition. CVPR 2016, pp. 770-778.", "https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html"),
        ("[2] CIFAR-10 dataset", "A. Krizhevsky. Learning Multiple Layers of Features from Tiny Images. University of Toronto, 2009. Official 50,000/10,000 train/test split.", "https://www.cs.toronto.edu/~kriz/cifar.html"),
        ("[3] Pretrained implementation", "Y. Chen. PyTorch CIFAR Models. Source commit 786c16252c0f; full commit, checkpoints, preprocessing source, and hashes are retained in assets/source_manifest.json.", "https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a"),
    ]
    for title, detail, url in sources:
        add(f"<b>{escape(title)}.</b> {escape(detail)}", "small")
        add(f'<link href="{escape(url, quote=True)}" color="#007F82">{escape(url)}</link>', "tiny")
    add("Evidence and reproduction files", "heading")
    files = [
        ["Files", "Purpose"],
        ["results/combined_results.csv;<br/>paired_statistics.json", "Completed accuracy records, paired differences, confidence intervals, and joint correctness counts."],
        ["results/resnet20/; results/resnet56/", "Predictions/logits, raw results, frozen ranges, and layer/pass clipping and SQNR."],
        ["fixed_adc.py; evaluate_resnet.py;<br/>validation.py", "Operators, calibration/inference, and independent numerical checks recorded in results/validation.json."],
        ["assets/; prepare_data.py", "Pinned source/checkpoints and license; verified official dataset acquisition."],
        ["analyze_results.py; make_report.py", "Regenerate statistics, figure, and report from measured inputs."],
        ["README.txt; run_windows.ps1", "Environment and reproduction instructions for Windows or Python."],
    ]
    story.append(table(files, [239, width - 239], small=True))
    story.append(Spacer(1, 8))
    add("<b>Report integrity.</b> Generation requires all twelve full-test result/prediction pairs and completed paired statistics. Source checksums are matched against the analysis manifest before numbers are typeset. The code retains optional three-pass, q3, and ideal-ADC extensions; no numerical outcome is claimed for absent optional runs.", "small")

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=page_art, onLaterPages=page_art)
    if doc.page != 4:
        raise RuntimeError(f"Report layout produced {doc.page} pages rather than four; inspect and revise spacing.")
    # Page count is a layout gate, not a substitute for the final visual QA.
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    if pymupdf is not None:
        with pymupdf.open(output) as pdf:
            if len(pdf) != 4:
                raise RuntimeError(f"Report layout produced {len(pdf)} pages rather than four; inspect and revise spacing.")
    evidence = {
        "report": output.name, "report_sha256": sha256(output),
        "generator_sha256": sha256(Path(__file__)),
        "analysis_manifest_sha256": sha256(results / "analysis_manifest.json"),
        "paired_statistics_sha256": sha256(results / "paired_statistics.json"),
        "figure_sha256": sha256(figure), "required_records": len(MODELS) * len(MODES),
        "scope": "six completed conditions per architecture; full test; one checkpoint each",
        "visual_qa_required": True,
    }
    (output.with_suffix(".provenance.json")).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "sha256": evidence["report_sha256"], "required_records": 12}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "additional_evaluation_report.pdf")
    args = parser.parse_args()
    build_report(Path(__file__).resolve().parent, args.results.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
