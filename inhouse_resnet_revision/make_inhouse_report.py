#!/usr/bin/env python3
"""Create a four-page report only from complete native-MZI full-test results.

No pilot or partial result is accepted. Run analyze_inhouse_results.py after
all ten conditions for both architectures finish, then run this generator.
The generator performs no inference and invents no missing measurements.
Render the resulting PDF to PNG and inspect all four pages before delivery.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path

import numpy as np
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


MODELS = ("resnet20", "resnet56")
NAMES = {"resnet20": "ResNet-20", "resnet56": "ResNet-56"}
EXPECTED = {"resnet20": (272474, 21, 1, 284, 568), "resnet56": (855770, 57, 1, 884, 1768)}
CONDITIONS = (
    "fp32", "compiled_ideal", "phase6_only", "phase6_directq4", "phase6_twoq4",
    "phase6_directq5", "phase6_directq6", "phase12_only", "phase12_directq4", "phase12_twoq4",
)
REQUIRED_PAIRS = (
    ("phase6_twoq4", "phase6_directq4"),
    ("phase12_twoq4", "phase12_directq4"),
    ("phase6_twoq4", "phase6_directq5"),
)
INK = colors.HexColor("#17323F")
MUTED = colors.HexColor("#526977")
TEAL = colors.HexColor("#007F82")
ORANGE = colors.HexColor("#B36832")
PALE = colors.HexColor("#EAF4F3")
LIGHT = colors.HexColor("#F2F5F7")
RULE = colors.HexColor("#D3DFE4")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    if not Path(path).is_file():
        raise RuntimeError(f"Required completed input is missing: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=0)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_inputs(root, results):
    """Require real full-test native records, current hashes and paired analysis."""
    protocol = read_json(root / "protocol.json")
    specs = protocol["primary_conditions"] + protocol["predeclared_diagnostic_conditions"]
    require(tuple(s["id"] for s in specs) == CONDITIONS, "Protocol conditions differ from this report.")
    protocol_models = {x["name"]: x for x in protocol["models"]}
    records, configs, compiled, calibrations, gates = {}, {}, {}, {}, {}
    paths = [root / "protocol.json"]
    common_labels = None
    for model in MODELS:
        folder = results / model
        status = read_json(folder / "run_status.json")
        require(status.get("all_ten_conditions_complete") is True and status.get("full_test") is True,
                f"All ten full-test conditions must be complete for {model}; pilot results are rejected.")
        require(set(status["completed"]) == set(CONDITIONS), "Completed-condition list differs from protocol.")
        config = read_json(folder / "configuration.json")
        require(config.get("test_n") == 10000 and config.get("calibration_n") == 2048,
                "Report requires 10,000 test and 2,048 training-calibration examples.")
        require(config.get("inference_engine") == "native", "The reported evaluation requires the native C engine.")
        require(config["protocol_sha256"] == sha256(root / "protocol.json"), "Protocol changed after inference.")
        for key, filename in (("core_source_sha256", "inhouse_layers.py"),
                              ("runner_source_sha256", "evaluate_inhouse.py"),
                              ("data_helper_sha256", "common.py"),
                              ("calibration_observer_sha256", "reference_fixed_adc.py"),
                              ("fast_native_source_sha256", "fast_native.c"),
                              ("fast_native_binding_sha256", "fast_native.py")):
            require(config[key] == sha256(root / filename), f"Inference source changed: {filename}")
        manifest_path = root / "compiled" / model / "manifest.json"
        manifest = read_json(manifest_path)
        require(config["compiled_manifest_sha256"] == sha256(manifest_path), "Compiled manifest changed after inference.")
        nparams, nconv, nfc, ntiles, nmeshes = EXPECTED[model]
        pm = protocol_models[model]
        require((pm["parameters"], pm["convolution_operators"], pm["fully_connected_operators"])
                == (nparams, nconv, nfc), "Unexpected model architecture.")
        require(manifest["tile_size"] == 32 and manifest["tile_count"] == ntiles
                and manifest["unitary_mesh_count"] == nmeshes, "Unexpected optical tiling.")
        require(len(manifest["layers"]) == nconv + nfc and len(config["quantized_operators"]) == nconv + nfc,
                "Not every convolution and classifier has been evaluated.")
        require(set(config["quantized_operators"]) == {v["name"] for v in manifest["layers"]},
                "Compiled and evaluated operator lists differ.")
        require(config["checkpoint_sha256"] == manifest["checkpoint_sha256"] == pm["checkpoint_sha256"],
                "Checkpoint provenance differs across protocol and inference.")
        for layer in manifest["layers"]:
            archive = manifest_path.parent / layer["file"]
            require(sha256(archive) == layer["sha256"], f"Compiled tile cache changed: {archive}")
        gate = read_json(folder / "ideal_reconstruction_gate.json")
        require(gate.get("status") == "passed" and gate.get("test_images") == 10000
                and gate.get("prediction_disagreements") == 0 and gate["max_logit_abs_error"] <= 1e-3,
                "Full-test ideal compiled reconstruction gate did not pass.")
        calibrations[model] = {}
        for bits in (6, 12):
            cp = folder / f"calibration_phase{bits}.json"
            cal = read_json(cp)
            require(cal.get("phase_bits") == bits and cal.get("training_count") == 2048
                    and cal.get("training_indices") == [0, 2047] and cal.get("qx") == 6
                    and cal.get("sx") == 2 and close(cal.get("percentile", 0), 99.9)
                    and cal.get("adc_during_observation") == "bypassed", "Calibration protocol mismatch.")
            require(set(cal["layers"]) == set(config["quantized_operators"]), "Calibration operator mismatch.")
            require(all(math.isfinite(v["range"]) and v["range"] > 0 for v in cal["layers"].values()),
                    "A fixed ADC range is invalid.")
            calibrations[model][bits] = cal
            paths.append(cp)
        records[model] = {}
        for spec in specs:
            name = spec["id"]
            rp, pp = folder / f"result_{name}.json", folder / f"predictions_{name}.npz"
            row = read_json(rp)
            require(row.get("condition") == name and row.get("test_n") == 10000
                    and row.get("all_conv_and_fc") is True and row.get("entrywise_weight_quantization") is False
                    and row.get("ideal_singular_attenuation") is True, f"Invalid measured result {rp}")
            for key in ("phase_bits", "input_bits", "adc_bits", "passes"):
                require(row[key] == spec[key], f"Measured condition differs from protocol: {name}/{key}")
            require(0 <= row["correct"] <= 10000 and close(row["accuracy"], row["correct"] / 10000),
                    "Accuracy/count mismatch.")
            require(sha256(pp) == row["predictions_sha256"], f"Prediction hash mismatch: {pp}")
            with np.load(pp, allow_pickle=False) as prediction:
                require(np.array_equal(prediction["index"], np.arange(10000)), "Test index order differs.")
                require(prediction["logits"].shape == (10000, 10) and np.isfinite(prediction["logits"]).all(),
                        "Missing or nonfinite complete logits.")
                require(np.array_equal(prediction["predictions"], prediction["logits"].argmax(axis=1)),
                        "Predictions disagree with logits.")
                require(int((prediction["predictions"] == prediction["labels"]).sum()) == row["correct"],
                        "Predicted correctness differs from result JSON.")
                if common_labels is None:
                    common_labels = prediction["labels"].copy()
                require(np.array_equal(common_labels, prediction["labels"]), "Pairing labels differ.")
            records[model][name] = row
            paths.extend((rp, pp))
        configs[model], compiled[model], gates[model] = config, manifest, gate
        paths.extend((folder / "configuration.json", folder / "run_status.json", manifest_path,
                      folder / "ideal_reconstruction_gate.json"))

    layers_validation = read_json(results / "validation_layers.json")
    require(layers_validation.get("status") == "passed", "Layer/native engine verification did not pass.")
    require("fast_engine_full_layer_parity" in layers_validation["checks"], "Native engine verification is missing.")
    for name, value in layers_validation["source_hashes"].items():
        require(sha256(root / name) == value, f"Validation is stale relative to {name}")
    primitive_validation = read_json(root / "validation_native" / "validation_native.json")
    require(primitive_validation.get("status") == "passed", "Native primitive verification did not pass.")
    compiler_validation = read_json(root / "prototypes" / "compiler_validation.json")
    require(compiler_validation.get("all_pass") is True and compiler_validation["max_error"] <= 1e-10,
            "Compiler reconstruction validation did not pass.")
    require(compiler_validation["source_sha256"] == sha256(root / "prototypes" / "native_clements.py"),
            "Compiler verification is stale.")
    paths.extend((results / "validation_layers.json", root / "validation_native" / "validation_native.json",
                  root / "prototypes" / "compiler_validation.json"))

    # Analysis schema is shared with analyze_inhouse_results.py. Any schema
    # or completeness change must be reviewed, never silently guessed.
    analysis = read_json(results / "analysis_manifest.json")
    stats = read_json(results / "paired_statistics.json")
    require(analysis.get("all_conditions_complete") is True and stats.get("all_conditions_complete") is True,
            "Completed paired statistical analysis is required.")
    require(stats.get("bootstrap_draws") == 20000, "Expected 20,000 paired bootstrap draws.")
    evidence = {(x["architecture"], x["condition"]): x for x in analysis["inputs"]}
    for model in MODELS:
        for name in CONDITIONS:
            entry = evidence.get((model, name))
            require(entry is not None, "Analysis manifest lacks a required measured result.")
            require(entry["result_sha256"] == sha256(results / model / f"result_{name}.json")
                    and entry["prediction_sha256"] == sha256(results / model / f"predictions_{name}.npz"),
                    "Statistical analysis is stale relative to inference records.")
    pairs = {(x["architecture"], x["lhs"], x["rhs"]): x for x in stats["comparisons"]}
    for model in MODELS:
        for lhs, rhs in REQUIRED_PAIRS:
            pair = pairs.get((model, lhs, rhs))
            require(pair is not None and pair.get("test_n") == 10000, "A required paired comparison is missing.")
            expected = 100 * (records[model][lhs]["accuracy"] - records[model][rhs]["accuracy"])
            require(close(pair["delta_pp"], expected), "Paired effect differs from the measured accuracies.")
            require(pair["paired_bootstrap95_low_pp"] <= pair["paired_bootstrap95_high_pp"], "Invalid paired interval.")
    figure = results / "accuracy_inhouse.png"
    require(figure.is_file(), "The completed analysis accuracy figure is missing.")
    paths.extend((results / "analysis_manifest.json", results / "paired_statistics.json", figure))
    return dict(protocol=protocol, records=records, configs=configs, compiled=compiled,
                calibrations=calibrations, gates=gates, pairs=pairs, stats=stats,
                validation=layers_validation, compiler_validation=compiler_validation,
                primitive_validation=primitive_validation, figure=figure, paths=paths)


def fonts():
    directory = Path("/usr/share/fonts/truetype/dejavu")
    names = (("InhouseSans", "DejaVuSans.ttf"), ("InhouseSans-Bold", "DejaVuSans-Bold.ttf"))
    if all((directory / filename).is_file() for _, filename in names):
        for name, filename in names:
            pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
        pdfmetrics.registerFontFamily("InhouseSans", normal="InhouseSans", bold="InhouseSans-Bold",
                                      italic="InhouseSans", boldItalic="InhouseSans-Bold")
        return "InhouseSans", "InhouseSans-Bold"
    return "Helvetica", "Helvetica-Bold"


def make_styles(regular, bold):
    base = dict(fontName=regular, fontSize=9, leading=12.4, textColor=INK, spaceAfter=6)
    return {
        "body": ParagraphStyle("Body", **base),
        "small": ParagraphStyle("Small", **{**base, "fontSize": 7.8, "leading": 10.4, "textColor": MUTED, "spaceAfter": 5}),
        "tiny": ParagraphStyle("Tiny", **{**base, "fontSize": 7, "leading": 9.2, "textColor": MUTED, "spaceAfter": 4}),
        "title": ParagraphStyle("Title", fontName=bold, fontSize=22, leading=26, textColor=INK, spaceAfter=6),
        "page_title": ParagraphStyle("PageTitle", fontName=bold, fontSize=18.5, leading=23, textColor=INK, spaceAfter=8),
        "subtitle": ParagraphStyle("Subtitle", fontName=regular, fontSize=10, leading=14, textColor=MUTED, spaceAfter=10),
        "heading": ParagraphStyle("Heading", fontName=bold, fontSize=11.1, leading=14, textColor=INK, spaceBefore=9, spaceAfter=6),
        "cell": ParagraphStyle("Cell", fontName=regular, fontSize=7.8, leading=10.5, textColor=INK, spaceAfter=0),
        "head_cell": ParagraphStyle("HeadCell", fontName=bold, fontSize=7.8, leading=10.5, textColor=colors.white, spaceAfter=0),
        "card_head": ParagraphStyle("CardHead", fontName=bold, fontSize=10, leading=13, textColor=INK, spaceAfter=2),
        "number": ParagraphStyle("Number", fontName=bold, fontSize=24, leading=29, textColor=TEAL, spaceAfter=2),
    }


def build_report(root, results, output):
    data = load_inputs(root, results)
    records, pairs = data["records"], data["pairs"]
    regular, bold = fonts()
    styles = make_styles(regular, bold)
    rl_config.invariant = 1
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=45, rightMargin=45,
                            topMargin=52, bottomMargin=43, title="Native-MZI CIFAR-10 ResNet Evaluation",
                            author="Fixed-range precision recovery research artifact")
    width = doc.width - 12  # Default frame has 6-point inner padding on each side.
    story = []

    def p(text, style="body"):
        return Paragraph(text, styles[style])

    def add(text, style="body"):
        story.append(p(text, style))

    def table(rows, widths, highlighted=()):
        cells = [[p(str(value), "head_cell" if index == 0 else "cell") for value in row]
                 for index, row in enumerate(rows)]
        obj = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        commands = [("BACKGROUND", (0,0), (-1,0), INK), ("VALIGN", (0,0), (-1,-1), "TOP"),
                    ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
                    ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
                    ("LINEBELOW", (0,1), (-1,-1), .35, RULE)]
        for index in range(1, len(rows)):
            if index in highlighted:
                commands.append(("BACKGROUND", (0,index), (-1,index), PALE))
            elif index % 2 == 0:
                commands.append(("BACKGROUND", (0,index), (-1,index), LIGHT))
        obj.setStyle(TableStyle(commands))
        return obj

    def next_page(title, subtitle):
        story.append(PageBreak())
        add(title, "page_title")
        add(subtitle, "subtitle")

    def acc(model, condition):
        return 100 * records[model][condition]["accuracy"]

    def pair(model, lhs="phase6_twoq4", rhs="phase6_directq4"):
        return pairs[model, lhs, rhs]

    def interval(row):
        return f"[{row['paired_bootstrap95_low_pp']:+.2f}, {row['paired_bootstrap95_high_pp']:+.2f}]"

    def change_word(delta):
        return "increased" if delta > 0 else "decreased" if delta < 0 else "did not change"

    # PAGE 1: Complete measurements, with the primary contrast unmistakable.
    add("Native MZI: deeper CIFAR-10 evaluation", "title")
    add("Phase-compiled ResNet-20 and ResNet-56; all 10,000 official test images", "subtitle")
    add("<b>Primary question:</b> does a second 4-bit input residual pass improve accuracy when the same 6-bit phase configuration and fixed ADC ranges are reused?")
    cards = []
    for model in MODELS:
        row = pair(model)
        color = TEAL if row["delta_pp"] >= 0 else ORANGE
        number = f'<font color="{color.hexval()}">{row["delta_pp"]:+.2f} pp</font>'
        cards.append([p(NAMES[model], "card_head"), p(number, "number"),
                      p(f"Paired 95% CI {interval(row)} pp", "small")])
    cards_table = Table([[cards[0], "", cards[1]]], colWidths=[(width-12)/2, 12, (width-12)/2])
    cards_table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,0), PALE),
                                     ("BACKGROUND", (2,0), (2,0), PALE),
                                     ("VALIGN", (0,0), (-1,-1), "TOP"),
                                     ("TOPPADDING", (0,0), (-1,-1), 7),
                                     ("BOTTOMPADDING", (0,0), (-1,-1), 6),
                                     ("LEFTPADDING", (0,0), (-1,-1), 9)]))
    story.append(cards_table)
    story.append(Spacer(1, 9))
    labels = {
        "fp32": ("Original digital FP32", "--", "FP32", "1"),
        "compiled_ideal": ("Ideal compiled MZI", "off", "FP32", "1"),
        "phase6_only": ("Phase quantization only", "6", "FP32", "1"),
        "phase6_directq4": ("Direct q = 4", "6", "4 / 4", "1"),
        "phase6_twoq4": ("Input decomposition q = 4", "6", "4 / 4", "2"),
        "phase6_directq5": ("Direct q = 5", "6", "5 / 5", "1"),
        "phase6_directq6": ("Direct q = 6", "6", "6 / 6", "1"),
        "phase12_only": ("Diagnostic: phase only", "12", "FP32", "1"),
        "phase12_directq4": ("Diagnostic: Direct q = 4", "12", "4 / 4", "1"),
        "phase12_twoq4": ("Diagnostic: two-pass q = 4", "12", "4 / 4", "2"),
    }
    rows = [["Condition", "Phase bits", "Input / ADC", "Passes", "ResNet-20", "ResNet-56"]]
    for condition in CONDITIONS:
        rows.append([*labels[condition], f"{acc('resnet20',condition):.2f}%", f"{acc('resnet56',condition):.2f}%"])
    story.append(table(rows, [160, 52, 75, 48, 79, width-414], highlighted=(5, 10)))
    story.append(Spacer(1, 7))
    add("Phase bits apply to native MZI controls and the added input phase screens. Singular-value attenuation and digital tile gain remain ideal. The three 12-bit rows are predeclared diagnostics; they do not replace the primary six-bit comparison.", "small")
    add("What the primary result says", "heading")
    sentences = []
    for model in MODELS:
        r = pair(model)
        if r["delta_pp"] == 0:
            sentences.append(f"{NAMES[model]} accuracy did not change ({acc(model,'phase6_twoq4'):.2f}%).")
        else:
            sentences.append(f"{NAMES[model]} accuracy {change_word(r['delta_pp'])} from {acc(model,'phase6_directq4'):.2f}% to {acc(model,'phase6_twoq4'):.2f}%.")
    add(" ".join(sentences))
    add("Every learned convolution, shortcut projection and final classifier encounters the phase-compiled optical operator. No retraining or quantization-aware fine-tuning is used. This is a numerical SVD-tile extension of the in-house MZI primitive with electronic ResNet nonlinear operations.", "small")

    # PAGE 2: Precisely what is native, added and calibrated.
    next_page("Optical mapping and fixed-range protocol", "The original native C primitive is retained; arbitrary real weights use an explicit USV extension.")
    rows = [["Architecture", "Parameters", "Conv. / FC", "Logical tiles", "Unitary meshes"]]
    for model in MODELS:
        params, conv, fc, tiles, meshes = EXPECTED[model]
        rows.append([NAMES[model], f"{params:,}", f"{conv} / {fc}", str(tiles), f"{meshes:,}"])
    story.append(table(rows, [90, 94, 83, 98, width-365]))
    add("Each 32-mode unitary has 496 active MZIs. Counts sum logical compiled blocks; they do not specify simultaneous physical hardware or per-image invocation counts. The two learned shortcut projections are included.", "small")
    add("W<sub>tile</sub> = g U diag(s/g) V<super>T</super>;  U = M<sub>native</sub>(theta, phi) D<sub>input</sub>", "body")
    rows = [
        ["Element", "Implemented contract"],
        ["Compilation", "Fixed 32 x 32 contiguous tiles, zero-padded at edges. Both unitary factors use the original even-first alternating mesh. An explicit input phase screen is necessary for the native external-output-phase convention."],
        ["Phase controls", "Original C signed uniform quantizer on theta and phi with one maximum-absolute scale per mesh. Added screens use the same phase bit width and their own scale. Principal-phase gauge [-pi,pi) is fixed before inference."],
        ["Static optical transfer", "The original C mesh propagates basis vectors to construct cached complex transfers. This is the same stationary linear map. No entrywise effective-weight quantization replaces phase quantization. No intermediate ADC occurs inside each USV cascade."],
        ["Input and readout", "Each full unfolded convolution patch is one BFP vector, shared across its input tiles. Every tile/pass is digitized before BFP and tile-gain restoration. Both quadratures and all 32 output ports, including padding, are counted. Select the real part after accumulation."],
        ["ADC calibration", "First 2,048 training images; q_input=6 and two passes; ADC bypassed during observation. Exact 99.9th percentile of all absolute pre-ADC components, then stored as float32. One range per layer, shared by all tiles/ports/passes. Calibrate phase6 and phase12 separately."],
        ["Native inference", "Reported runs use native C scalar quantization and BFP functions, with fused electronic gain restoration and accumulation. Cached-transfer matrix products evaluate linear propagation. The independent Python reference checks the interface implementation."],
        ["Digital network", "FP32 bias once, BatchNorm in evaluation mode, ReLU, pooling, residual additions and accumulation. No BatchNorm folding. Published checkpoint preprocessing and all 10,000 test images are unchanged across conditions."],
    ]
    story.append(table(rows, [95, width-95]))
    add("Stationarity is per logical tile: its two meshes, screens, attenuation and gain are unchanged across residual passes. A time-multiplexed device must retain a tile's configuration while executing those passes; this experiment does not remove reprogramming between different tiles or layers.", "small")

    # PAGE 3: Paired evidence and the diagnostic interpretation.
    next_page("Paired effects and phase diagnostics", "Percentage-point differences use the same ordered test images within each comparison.")
    rows = [["Model", "Contrast (left minus right)", "Difference", "Paired 95% CI"]]
    for model in MODELS:
        for lhs, rhs, label in (
            ("phase6_twoq4", "phase6_directq4", "Phase6: 2-pass q4 - Direct q4"),
            ("phase6_twoq4", "phase6_directq5", "Phase6: 2-pass q4 - Direct q5"),
            ("phase12_twoq4", "phase12_directq4", "Phase12 diagnostic: 2-pass - 1-pass"),
        ):
            row = pair(model, lhs, rhs)
            rows.append([NAMES[model], label, f"{row['delta_pp']:+.2f} pp", interval(row)])
    story.append(table(rows, [76, 204, 78, width-358], highlighted=(1, 4)))
    story.append(Spacer(1, 7))
    fw, fh = ImageReader(str(data["figure"])).getSize()
    ratio = min(width/fw, 235/fh)
    story.append(Image(str(data["figure"]), width=fw*ratio, height=fh*ratio))
    add("Figure 1. Completed full-test measurements from the same native-MZI compilation. Phase-only references isolate static mapping error with FP32 interfaces; finite-interface comparisons additionally include fixed-range DAC/ADC effects.", "tiny")
    add("What the diagnostic can establish", "heading")
    gaps = []
    for model in MODELS:
        gaps.append(f"{NAMES[model]}: FP32 minus phase6-only = {acc(model,'fp32')-acc(model,'phase6_only'):.2f} pp; phase6-only minus two-pass q4 = {acc(model,'phase6_only')-acc(model,'phase6_twoq4'):.2f} pp.")
    add(" ".join(gaps), "small")
    add("Input residuals leave the static phase-compiled operator unchanged. Phase12 changes that operator and uses a separate training-only calibration, so its finite-interface results are a diagnostic family. A phase-only accuracy is a measured reference, not a rigorous upper bound or an additive error decomposition.", "small")
    add("Intervals use 20,000 nonparametric paired-bootstrap draws (seed 20261129), resampling joint correctness categories. They describe test-image uncertainty conditional on one checkpoint, compiler/gauge and frozen calibration. They do not measure training-seed variability. Exact McNemar evidence is retained in the paired-statistics file.", "small")

    # PAGE 4: Validation, limits, primary sources, usable reproduction entry points.
    next_page("Validation, scope and reproduction", "The evidence chain runs from unchanged C source to complete paired test predictions.")
    v = data["validation"]["checks"]
    native_cases = v["cached_vs_staged_native_USV"]["cases"]
    max_native = max(x["max_complex_error"] for x in native_cases)
    parity = v["fast_engine_full_layer_parity"]
    parity_max = max(row["max_python_difference"] for row in parity)
    rows = [["Numerical gate", "Observed evidence"]]
    rows.append(["Float64 Clements compilation", f"Maximum absolute reconstruction error {data['compiler_validation']['max_error']:.3g}; required tolerance 1e-10."])
    rows.append(["Native gates versus cached USV", f"Maximum complex discrepancy {max_native:.3g} over {len(native_cases)} selected staged-propagation cases."])
    rows.append(["Native interface versus Python", f"Maximum full-layer difference {parity_max:.3g} over {len(parity)} cases; original quantizer/BFP, ADC order, gain accumulation, bias and padded/IQ counts checked."])
    for model in MODELS:
        gate = data["gates"][model]
        rows.append([f"{NAMES[model]} ideal reconstruction", f"10,000 images; zero class disagreements; maximum logit difference {gate['max_logit_abs_error']:.3g} (limit 1e-3)."])
    story.append(table(rows, [176, width-176]))
    add("Supported scope", "heading")
    add("This is an end-to-end, phase-quantized in-house MZI-primitive extension for natural-image residual CNNs. The original simulator's three-layer complex-activation/power-readout architecture is extended with USV cascades, input screens, tiling, ideal attenuation and digital ResNet operations. Six phase bits do not imply six-bit attenuation or effective weights.", "small")
    add("No fabricated device, receiver noise, propagation loss, thermal drift, laser power, physical latency or total energy advantage is measured. BERT is not evaluated. Two passes increase tile invocations and conversions; accuracy comparisons with wider interfaces do not establish a hardware cost ranking.", "small")
    add("Primary sources", "heading")
    sources = [
        ("Architecture and data", "He et al., CVPR 2016, pp. 770-778; Krizhevsky, University of Toronto technical report, 2009.", "https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html", "https://www.cs.toronto.edu/~kriz/cifar.html"),
        ("Optical realization", "Clements et al., Optica 3, 1460-1465 (2016); Shen et al., Nature Photonics 11, 441-446 (2017).", "https://doi.org/10.1364/OPTICA.3.001460", "https://doi.org/10.1038/nphoton.2017.93"),
        ("Pinned software", "Native artifact 4f25499b4ff5; pretrained models 786c16252c0f; Strawberry Fields decomposition 162125d8ad5f. Full commits, licenses and hashes are retained in source_notes.txt.", "https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact", "https://github.com/chenyaofo/pytorch-cifar-models"),
    ]
    for title, description, url1, url2 in sources:
        add(f"<b>{title}.</b> {description}", "tiny")
        add(f'<link href="{escape(url1)}" color="#007F82">{escape(url1)}</link><br/><link href="{escape(url2)}" color="#007F82">{escape(url2)}</link>', "tiny")
    add("Reproduce and audit", "heading")
    add("README.txt contains exact data, compilation, validation and full-test commands. evaluate_inhouse.py --engine native is the reported Linux/WSL GCC path; --engine python is the slower portable cached-transfer reference. compiled/ retains every phase/gain/transfer and manifest; results/ retains predictions, calibration, ADC counts and paired evidence. make_inhouse_report.py regenerates this report only after all 20 complete records and analysis hashes pass.", "small")

    def decorate(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(.5)
        canvas.line(45, A4[1]-33, A4[0]-45, A4[1]-33)
        canvas.line(45, 32, A4[0]-45, 32)
        canvas.setFont(regular, 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(45, A4[1]-25, "FIXED-RANGE PRECISION RECOVERY  /  NATIVE-MZI RESNET EVALUATION")
        canvas.drawString(45, 20, "CIFAR-10  |  one checkpoint per architecture  |  native C engine  |  29 November 2026")
        canvas.drawRightString(A4[0]-45, 20, f"{document.page} / 4")
        canvas.restoreState()

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    require(doc.page == 4, f"Report produced {doc.page} pages; revise layout before delivery.")
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    if pymupdf is not None:
        with pymupdf.open(output) as pdf:
            require(len(pdf) == 4, "PDF page-count check failed.")
    provenance = dict(report=output.name, report_sha256=sha256(output),
                      generator_sha256=sha256(Path(__file__)), required_records=20,
                      scope="ten completed native full-test conditions per architecture; phase6 primary and phase12 diagnostic",
                      inputs=[dict(path=str(path.relative_to(root)), sha256=sha256(path)) for path in data["paths"]],
                      visual_qa_required=True)
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps({"report": str(output), "sha256": provenance["report_sha256"], "pages": 4, "required_records": 20}))


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--output", type=Path, default=root / "additional_inhouse_evaluation_report.pdf")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        data = load_inputs(root, args.results.resolve())
        print(json.dumps({"all_inputs_valid": True, "records": 20, "input_files": len(data["paths"])}))
        return
    build_report(root, args.results.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
