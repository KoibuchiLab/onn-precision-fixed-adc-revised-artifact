#!/usr/bin/env python3
"""Audited full-test analysis for the native MZI SVD-tile ResNet extension.

Partial execution is supported only when each included condition already has
all 10,000 official test examples. Pilot results are never accepted. Use
--require-complete before final manuscript/report generation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import binomtest, norm


ROOT = Path(__file__).resolve().parent
ARCHITECTURES = ("resnet20", "resnet56")
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261129
MAPPING_ERROR_DOMAIN = (
    "Full padded 32x32 complex tile arrays after fixed gain restoration; "
    "the denominator is the Frobenius norm of the original unpadded real layer. "
    "The derived real-only error retains this padded domain and is not the "
    "trimmed real network-operator error."
)
PRIMARY = ("fp32", "compiled_ideal", "phase6_only", "phase6_directq4", "phase6_twoq4", "phase6_directq5", "phase6_directq6")
DIAGNOSTIC = ("phase12_only", "phase12_directq4", "phase12_twoq4")
CONDITIONS = PRIMARY + DIAGNOSTIC
COMPARISONS = (
    ("phase6_two_vs_one", "phase6_twoq4", "phase6_directq4", "primary"),
    ("phase12_two_vs_one", "phase12_twoq4", "phase12_directq4", "predeclared diagnostic"),
    ("phase6_two_vs_directq5", "phase6_twoq4", "phase6_directq5", "higher-interface comparator"),
)
PRIMARY_FIGURE = (
    ("fp32", "Digital\nFP32", "#384C59"),
    ("compiled_ideal", "MZI\nideal", "#718390"),
    ("phase6_only", "Phase 6\nonly", "#A6B4BD"),
    ("phase6_directq4", "q = 4\n1 pass", "#C47A44"),
    ("phase6_twoq4", "q = 4\n2 passes", "#007E82"),
    ("phase6_directq5", "q = 5\n1 pass", "#648C9F"),
    ("phase6_directq6", "q = 6\n1 pass", "#9DB8C4"),
)
DIAGNOSTIC_FIGURE = (
    ("phase12_only", "Phase 12 only\nideal interfaces", "#718390"),
    ("phase12_directq4", "q = 4\n1 pass", "#C47A44"),
    ("phase12_twoq4", "q = 4\n2 passes", "#007E82"),
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean(rows))
    temp.replace(path)


def wilson(correct, n):
    z = float(norm.ppf(.975))
    p = correct / n
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0., center-half), min(1., center+half)


def required(condition, message):
    if not condition:
        raise RuntimeError(message)


def output_positions(name):
    if name == "fc":
        return 1
    if name == "conv1" or name.startswith("layer1."):
        return 32*32
    if name.startswith("layer2."):
        return 16*16
    if name.startswith("layer3."):
        return 8*8
    raise RuntimeError(f"Unknown operator spatial geometry: {name}")


def verify_compilation(architecture, config, protocol, bundle):
    folder = bundle / "compiled" / architecture
    path = folder / "manifest.json"
    compiled = read_json(path)
    required(sha256(path) == config["compiled_manifest_sha256"], f"Stale compilation manifest: {architecture}")
    required(compiled["model"] == architecture, "Compiled architecture mismatch")
    required(compiled["checkpoint_sha256"] == config["checkpoint_sha256"], "Checkpoint/compiler mismatch")
    required(compiled["native_source_sha256"] == protocol["native_reference"]["sha256"], "Compiler did not use the declared native source")
    required(compiled["tile_size"] == 32 and sorted(compiled["phase_bits"]) == [0, 6, 12], "Unexpected tile/phase contract")
    names = [entry["name"] for entry in compiled["layers"]]
    required(set(names) == set(config["quantized_operators"]), "Configuration and compiled operator lists disagree")
    required(len(names) == (22 if architecture == "resnet20" else 58), "Incomplete Conv/FC coverage")
    mapping = []
    for entry in compiled["layers"]:
        required(sha256(folder / entry["file"]) == entry["sha256"], f"Compiled tile archive changed: {entry['name']}")
        required(entry["compiler_max_abs_error"] <= 1e-9 and entry["native_ideal_tile_max_abs_error"] <= 2e-4,
                 f"Compiler's prespecified reconstruction gate failed: {entry['name']}")
        for phase in (0, 6, 12):
            complex_error = float(entry["complex_relative_frobenius_error"][str(phase)])
            imaginary_error = float(entry["imaginary_relative_frobenius_norm"][str(phase)])
            mapping.append(dict(architecture=architecture, layer=entry["name"], phase_bits=phase,
                                rows=entry["rows"], cols=entry["cols"], tiles=entry["tiles"],
                                mapping_error_domain=MAPPING_ERROR_DOMAIN,
                                complex_relative_frobenius_error=complex_error,
                                imaginary_relative_frobenius_norm=imaginary_error,
                                real_relative_frobenius_error_from_orthogonal_components=math.sqrt(max(0., complex_error**2-imaginary_error**2)),
                                compiler_max_abs_error=entry["compiler_max_abs_error"],
                                native_ideal_tile_max_abs_error=entry["native_ideal_tile_max_abs_error"]))
    return compiled, mapping


def verify_calibration(path, bits, compiled):
    cal = read_json(path)
    required(cal["phase_bits"] == bits and cal["training_count"] == 2048 and cal["training_indices"] == [0, 2047], f"Invalid training calibration: {path}")
    required(cal["qx"] == 6 and cal["sx"] == 2 and cal["percentile"] == 99.9 and cal["adc_during_observation"] == "bypassed", "Calibration protocol mismatch")
    entries = {entry["name"]: entry for entry in compiled["layers"]}
    required(set(cal["layers"]) == set(entries), "Calibration layer coverage mismatch")
    for name, item in cal["layers"].items():
        entry = entries[name]
        components = output_positions(name)*entry["input_tiles"]*entry["output_tiles"]*32*2
        required(item["components_per_image_per_pass"] == components, f"Calibration did not include all physical ports/quadratures: {name}")
        required(item["observed_partial_components"] == 2048*2*components, f"Truncated calibration count: {name}")
        expected_range = float(np.float32(max(1e-8, item["exact_percentile_before_float32"])))
        required(math.isfinite(expected_range) and expected_range > 0 and item["range"] == expected_range, f"ADC full-scale storage mismatch: {name}")
    return cal


def audit_adc(path, spec, cal, architecture):
    payload = read_json(path)
    required(set(payload) == set(cal["layers"]), "ADC statistic layer coverage mismatch")
    rows = []
    for name, stat in payload.items():
        calibration = cal["layers"][name]
        per_pass = 10000*calibration["components_per_image_per_pass"]
        required(stat["phase_bits"] == spec["phase_bits"] and stat["range"] == calibration["range"], f"Test ADC configuration differs from frozen calibration: {name}")
        required(stat["total"] == per_pass*spec["passes"], f"Incorrect ADC conversion count: {name}")
        required(len(stat["by_pass"]) == spec["passes"], "Wrong residual-pass statistic count")
        for index, part in enumerate(stat["by_pass"], start=1):
            required(part["pass_index"] == index and part["total"] == per_pass, "Incorrect per-pass ADC accounting")
        for pass_index, part in [("all", stat)] + [(str(p["pass_index"]), p) for p in stat["by_pass"]]:
            required(0 <= part["clipped"] <= part["total"], "Invalid clipping count")
            required(math.isclose(part["clip_rate"], part["clipped"]/part["total"], rel_tol=0., abs_tol=1e-12), "Clipping ratio inconsistent with counts")
            rows.append(dict(architecture=architecture, condition=spec["id"], phase_bits=spec["phase_bits"],
                             interface_bits=spec["input_bits"], layer=name, pass_index=pass_index,
                             adc_range=stat["range"], input_tiles=stat["input_tiles"], output_tiles=stat["output_tiles"], tile_size=32,
                             total_values=part["total"], clipped_values=part["clipped"],
                             clip_rate=part["clip_rate"], clip_rate_percent=100*part["clip_rate"],
                             sqnr_db=part["sqnr_db"], signal_sq_sum=part["signal_sq_sum"], error_sq_sum=part["error_sq_sum"]))
    return rows


def verify_ideal(folder, predictions):
    if "fp32" not in predictions or "compiled_ideal" not in predictions:
        return {"status": "pending", "reason": "full-test baseline pair not yet available"}
    reference, compiled = predictions["fp32"], predictions["compiled_ideal"]
    error = float(np.max(np.abs(reference["logits"]-compiled["logits"])))
    disagreements = int(np.count_nonzero(reference["predictions"] != compiled["predictions"]))
    required(error <= 1e-3 and disagreements == 0, "Full-test ideal native compilation does not reproduce FP32")
    gate_path = folder / "ideal_reconstruction_gate.json"
    if not gate_path.exists():
        return {"status": "pending", "reason": "runner gate receipt not yet available", "observed_max_logit_abs_error": error}
    gate = read_json(gate_path)
    required(gate["status"] == "passed" and gate["test_images"] == 10000, "Ideal reconstruction receipt is not a full-test pass")
    required(gate["max_logit_abs_tolerance"] == 1e-3 and gate["permitted_prediction_disagreements"] == 0, "Ideal gate thresholds changed")
    required(gate["prediction_disagreements"] == disagreements and math.isclose(gate["max_logit_abs_error"], error, rel_tol=0., abs_tol=1e-12), "Ideal reconstruction receipt disagrees with predictions")
    return {**gate, "independently_recomputed": True, "gate_sha256": sha256(gate_path)}


def load_full_results(results, bundle):
    protocol = read_json(bundle / "protocol.json")
    specs = {spec["id"]: spec for spec in protocol["primary_conditions"] + protocol["predeclared_diagnostic_conditions"]}
    required(set(specs) == set(CONDITIONS), "Protocol conditions changed; update analyzer explicitly")
    validation_path = results / "validation_layers.json"
    validation = read_json(validation_path)
    required(validation["status"] == "passed", "Native layer validation has not passed")
    native_validation_path = bundle / "validation_native" / "validation_native.json"
    native_validation = read_json(native_validation_path)
    required(native_validation["status"] == "passed" and native_validation["source_sha256"] == protocol["native_reference"]["sha256"], "Native primitive validation failed")
    rows, inputs, adc_rows, mapping_rows = [], [], [], []
    configurations, compiled_manifests, predictions, availability, gates, calibrations = {}, {}, {}, {}, {}, {}
    global_labels = None
    for architecture in ARCHITECTURES:
        folder = results / architecture
        predictions[architecture] = {}
        status = dict(available=[], missing=[], incomplete=[], adc_stats_missing=[], calibration_missing=[])
        availability[architecture] = status
        config_path = folder / "configuration.json"
        if not config_path.exists():
            status["missing"] = list(CONDITIONS)
            status["run_status_complete"] = False
            gates[architecture] = {"status": "pending", "reason": "configuration missing"}
            continue
        config = read_json(config_path)
        required(config["model"] == architecture and config["test_n"] == 10000 and config["calibration_n"] == 2048, f"Pilot or nonstandard configuration rejected: {folder}")
        required(config["inference_engine"] == "native", "Published analysis requires the native engine")
        required(config["protocol_sha256"] == sha256(bundle / "protocol.json"), "Evaluation protocol has changed")
        source_keys = {"core_source_sha256": "inhouse_layers.py", "runner_source_sha256": "evaluate_inhouse.py",
                       "data_helper_sha256": "common.py", "calibration_observer_sha256": "reference_fixed_adc.py",
                       "fast_native_source_sha256": "fast_native.c", "fast_native_binding_sha256": "fast_native.py"}
        for key, filename in source_keys.items():
            required(config[key] == sha256(bundle / filename), f"Source file changed after evaluation: {filename}")
        for filename in ("inhouse_layers.py", "fast_native.c", "fast_native.py"):
            required(validation["source_hashes"][filename] == sha256(bundle / filename), f"Native layer validation is stale: {filename}")
        compiled, mapping = verify_compilation(architecture, config, protocol, bundle)
        configurations[architecture] = config
        compiled_manifests[architecture] = compiled
        mapping_rows.extend(mapping)
        cal_by_phase = {}
        for bits in (6, 12):
            path = folder / f"calibration_phase{bits}.json"
            if path.exists():
                cal_by_phase[bits] = verify_calibration(path, bits, compiled)
            else:
                status["calibration_missing"].append(bits)
        calibrations[architecture] = cal_by_phase
        for condition in CONDITIONS:
            spec = specs[condition]
            result_path = folder / f"result_{condition}.json"
            prediction_path = folder / f"predictions_{condition}.npz"
            if not result_path.exists():
                status["missing"].append(condition)
                continue
            if not prediction_path.exists():
                status["incomplete"].append({"condition": condition, "reason": "prediction file missing"})
                continue
            result = read_json(result_path)
            required(result["test_n"] == 10000 and result["condition"] == condition, f"Pilot/condition mismatch rejected: {result_path}")
            for key in ("phase_bits", "input_bits", "adc_bits", "passes"):
                required(result[key] == spec[key], f"Condition specification mismatch: {condition}/{key}")
            required(result["all_conv_and_fc"] is True and result["ideal_singular_attenuation"] is True and result["entrywise_weight_quantization"] is False, "Physical evaluation scope mismatch")
            prediction_hash = sha256(prediction_path)
            required(prediction_hash == result["predictions_sha256"], f"Prediction file checksum mismatch: {condition}")
            with np.load(prediction_path, allow_pickle=False) as data:
                record = {key: np.asarray(data[key]).copy() for key in ("index", "labels", "predictions", "logits")}
            required(np.array_equal(record["index"], np.arange(10000)), "Test indices are not the complete ordered official set")
            required(record["labels"].shape == record["predictions"].shape == (10000,) and record["logits"].shape == (10000, 10), "Prediction/logit shape mismatch")
            required(np.isfinite(record["logits"]).all() and np.array_equal(record["predictions"], record["logits"].argmax(1)), "Stored predictions do not match finite logits")
            if global_labels is None:
                global_labels = record["labels"]
            required(np.array_equal(global_labels, record["labels"]), "Labels differ across evaluated conditions/architectures")
            record["correct"] = record["predictions"] == record["labels"]
            correct = int(record["correct"].sum())
            required(correct == result["correct"] and math.isclose(correct/10000, result["accuracy"], abs_tol=1e-12, rel_tol=0.), "Accuracy inconsistent with per-image outcomes")
            low, high = wilson(correct, 10000)
            rows.append(dict(architecture=architecture, condition=condition, role="primary" if condition in PRIMARY else "diagnostic",
                             mode=result["mode"], phase_bits=spec["phase_bits"], input_bits=spec["input_bits"], adc_bits=spec["adc_bits"],
                             passes=spec["passes"], test_n=10000, correct=correct, accuracy=correct/10000, accuracy_percent=correct/100,
                             wilson95_low_percent=100*low, wilson95_high_percent=100*high,
                             cross_entropy=result["cross_entropy"], elapsed_software_seconds=result["elapsed_seconds"],
                             tile_count=compiled["tile_count"], unitary_mesh_count=compiled["unitary_mesh_count"],
                             operator_count=len(compiled["layers"]), checkpoint_sha256=config["checkpoint_sha256"],
                             ideal_singular_attenuation=True, entrywise_weight_quantization=False, inference_engine="native"))
            predictions[architecture][condition] = record
            status["available"].append(condition)
            receipt = dict(architecture=architecture, condition=condition,
                           result_file=str(result_path), result_sha256=sha256(result_path),
                           prediction_file=str(prediction_path), prediction_sha256=prediction_hash)
            if spec["adc_bits"] is not None:
                required(spec["phase_bits"] in cal_by_phase, f"Completed fixed-ADC result lacks calibration: {condition}")
                adc_path = folder / f"adc_stats_{condition}.json"
                if adc_path.exists():
                    adc_rows.extend(audit_adc(adc_path, spec, cal_by_phase[spec["phase_bits"]], architecture))
                    receipt["adc_statistics_sha256"] = sha256(adc_path)
                else:
                    status["adc_stats_missing"].append(condition)
                receipt["calibration_sha256"] = sha256(folder / f"calibration_phase{spec['phase_bits']}.json")
            inputs.append(receipt)
        gates[architecture] = verify_ideal(folder, predictions[architecture])
        if any(condition not in ("fp32", "compiled_ideal") for condition in status["available"]):
            required(gates[architecture]["status"] == "passed", "Phase-quantized results cannot precede a verified full ideal reconstruction gate")
        run_path = folder / "run_status.json"
        run = read_json(run_path) if run_path.exists() else {}
        status["run_status_complete"] = bool(run.get("all_ten_conditions_complete") and run.get("full_test") and set(run.get("completed", [])) == set(CONDITIONS))
    for architecture, status in availability.items():
        status["primary_complete"] = all(condition in status["available"] for condition in PRIMARY) and not any(condition in PRIMARY for condition in status["adc_stats_missing"]) and gates[architecture]["status"] == "passed"
        status["diagnostic_complete"] = all(condition in status["available"] for condition in DIAGNOSTIC) and not any(condition in DIAGNOSTIC for condition in status["adc_stats_missing"]) and gates[architecture]["status"] == "passed"
        status["all_conditions_complete"] = status["primary_complete"] and status["diagnostic_complete"] and not status["calibration_missing"] and status["run_status_complete"]
    return dict(rows=rows, predictions=predictions, inputs=inputs, layer_adc_rows=adc_rows, mapping_rows=mapping_rows,
                configurations=configurations, compiled_manifests=compiled_manifests, availability=availability,
                ideal_reconstruction_gates=gates, calibrations=calibrations,
                validation=dict(layer_validation_sha256=sha256(validation_path), native_validation_sha256=sha256(native_validation_path)),
                all_conditions_complete=all(status["all_conditions_complete"] for status in availability.values()),
                all_primary_conditions_complete=all(status["primary_complete"] for status in availability.values()))


def paired(architecture, name, lhs_name, rhs_name, role, lhs, rhs):
    required(np.array_equal(lhs["index"], rhs["index"]) and np.array_equal(lhs["labels"], rhs["labels"]), "Unpaired test records")
    a, b = lhs["correct"], rhs["correct"]
    n00, n01 = int((~a & ~b).sum()), int((~a & b).sum())
    n10, n11 = int((a & ~b).sum()), int((a & b).sum())
    n = len(a)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.multinomial(n, np.array([n00, n01, n10, n11])/n, size=BOOTSTRAP_DRAWS)
    differences = (samples[:, 2]-samples[:, 1])/n
    low, high = np.quantile(differences, [.025, .975], method="linear")
    discordant = n01+n10
    p = float(binomtest(n10, discordant, .5).pvalue) if discordant else 1.
    if discordant:
        k = np.arange(min(n01, n10)+1, dtype=np.float64)
        logp = min(0., math.log(2)+float(logsumexp(gammaln(discordant+1)-gammaln(k+1)-gammaln(discordant-k+1)-discordant*math.log(2))))
    else:
        logp = 0.
    return dict(architecture=architecture, comparison=name, role=role, lhs=lhs_name, rhs=rhs_name, test_n=n,
                lhs_correct=int(a.sum()), rhs_correct=int(b.sum()), lhs_accuracy_percent=100*float(a.mean()), rhs_accuracy_percent=100*float(b.mean()),
                n00_neither_correct=n00, n01_lhs_wrong_rhs_correct=n01, n10_lhs_correct_rhs_wrong=n10, n11_both_correct=n11,
                discordant=discordant, delta_pp=100*(n10-n01)/n,
                paired_bootstrap95_low_pp=100*float(low), paired_bootstrap95_high_pp=100*float(high),
                paired_bootstrap_se_pp=100*float(differences.std(ddof=1)), bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
                mcnemar_exact_two_sided_p=p, mcnemar_log10_two_sided_p=logp/math.log(10),
                mcnemar_p_underflows_float64=p == 0., multiple_comparison_adjusted=False,
                uncertainty_scope="paired test-image resampling conditional on one checkpoint, compiler and phase-specific frozen calibration")


def figure(rows, categories, output, stem, phase_bits, complete):
    lookup = {(row["architecture"], row["condition"]): row for row in rows}
    if not any((architecture, key) in lookup for architecture in ARCHITECTURES for key, _, _ in categories):
        return []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2, "axes.labelsize": 8.8,
                         "axes.titlesize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    for panel, (architecture, ax) in enumerate(zip(ARCHITECTURES, axes)):
        for position, (condition, label, color) in enumerate(categories):
            row = lookup.get((architecture, condition))
            if row is None:
                ax.text(position, 4, "pending", ha="center", fontsize=6.8, color="#7C8B92", rotation=90)
                continue
            value = row["accuracy_percent"]
            error = np.array([[value-row["wilson95_low_percent"]], [row["wilson95_high_percent"]-value]])
            ax.bar(position, value, width=.72, color=color, edgecolor="white", linewidth=.4,
                   yerr=error, error_kw=dict(elinewidth=.8, capsize=1.8, ecolor="#253C49"), zorder=3)
            ax.text(position, min(98.4, value+1.7), f"{value:.2f}", ha="center", va="bottom", fontsize=7.6, color="#1D3441")
        ax.set_title(f"({chr(97+panel)}) ResNet-{20 if architecture == 'resnet20' else 56}", loc="left", fontweight="bold", pad=8)
        ax.set_xlim(-.6, len(categories)-.4)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_xticks(np.arange(len(categories)), [label for _, label, _ in categories])
        ax.tick_params(axis="x", length=0, labelsize=7.8 if len(categories)>3 else 8.5, pad=6)
        ax.tick_params(axis="y", length=0, colors="#52656F")
        ax.yaxis.grid(True, color="#DFE7EB", linewidth=.65, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9CAEB7")
    axes[0].set_ylabel("CIFAR-10 accuracy (%)")
    title = "In-house MZI SVD tiles: 6-bit phase settings" if phase_bits == 6 else "Predeclared diagnostic: 12-bit phase settings"
    if not complete:
        title += " (in progress)"
    fig.suptitle(title, x=.085, y=.975, ha="left", fontsize=11, fontweight="bold", color="#173A4A")
    fig.text(.085, .071, "q denotes input/ADC bits; singular attenuation is ideal. Phase-only modes use ideal interfaces.", fontsize=7.3, color="#52656F")
    fig.text(.085, .032, "Error bars: 95% Wilson intervals over 10,000 test images; one checkpoint per architecture.", fontsize=7.3, color="#52656F")
    fig.subplots_adjust(left=.085, right=.99, top=.81, bottom=.25, wspace=.11)
    paths = [output/f"{stem}.pdf", output/f"{stem}.png"]
    fig.savefig(paths[0], metadata={"Title": title, "CreationDate": None})
    fig.savefig(paths[1], dpi=240)
    plt.close(fig)
    return [str(path) for path in paths]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    results, bundle = args.results.resolve(), args.bundle.resolve()
    output = (args.output or args.results).resolve()
    loaded = load_full_results(results, bundle)
    required(bool(loaded["rows"]), "No completed full-test conditions available; nothing written")
    if args.require_complete:
        required(loaded["all_conditions_complete"], "Both native full-test ten-condition studies are not complete; no analysis output was written")
    pairs, missing = [], []
    for architecture in ARCHITECTURES:
        available = loaded["predictions"][architecture]
        for name, lhs, rhs, role in COMPARISONS:
            if lhs in available and rhs in available:
                pairs.append(paired(architecture, name, lhs, rhs, role, available[lhs], available[rhs]))
            else:
                missing.append(dict(architecture=architecture, comparison=name, missing_conditions=[key for key in (lhs, rhs) if key not in available]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"combined_results.csv", loaded["rows"])
    pair_fields = None if pairs else ["architecture", "comparison", "lhs", "rhs", "test_n", "delta_pp", "paired_bootstrap95_low_pp", "paired_bootstrap95_high_pp"]
    write_csv(output/"paired_comparisons.csv", pairs, pair_fields)
    write_csv(output/"paired_statistics.csv", pairs, pair_fields)
    write_csv(output/"layer_adc_summary.csv", loaded["layer_adc_rows"], None if loaded["layer_adc_rows"] else ["architecture", "condition", "phase_bits", "layer", "pass_index", "total_values", "clipped_values"])
    write_csv(output/"mapping_summary.csv", loaded["mapping_rows"])
    stats = dict(all_conditions_complete=loaded["all_conditions_complete"], all_primary_conditions_complete=loaded["all_primary_conditions_complete"],
                 bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
                 method="Paired nonparametric bootstrap via multinomial resampling of four joint correctness categories; 95% percentile interval",
                 joint_count_convention="n10: LHS correct/RHS wrong; n01: LHS wrong/RHS correct; delta=(n10-n01)/n",
                 significance_test="Exact two-sided McNemar binomial test, unadjusted for multiple comparisons",
                 uncertainty_scope="Test-image variation conditional on one checkpoint, fixed compiler/gauge and phase-specific frozen calibration; not training-seed variability",
                 cross_phase_caveat="Phase6 and phase12 ranges were calibrated separately. Finite-ADC cross-phase differences also change these ranges; phase-only controls isolate the static mapping floor.",
                 comparisons=pairs, missing_comparisons=missing, condition_availability=loaded["availability"],
                 ideal_reconstruction_gates=loaded["ideal_reconstruction_gates"])
    write_json(output/"paired_statistics.json", stats)
    figures = figure(loaded["rows"], PRIMARY_FIGURE, output, "accuracy_inhouse", 6, loaded["all_conditions_complete"])
    figures += figure(loaded["rows"], DIAGNOSTIC_FIGURE, output, "accuracy_inhouse_phase12", 12, loaded["all_conditions_complete"])
    manifest = dict(generated_utc=datetime.now(timezone.utc).isoformat(), analysis_script_sha256=sha256(Path(__file__)),
                    all_conditions_complete=loaded["all_conditions_complete"], all_primary_conditions_complete=loaded["all_primary_conditions_complete"],
                    complete_condition_count=len(loaded["rows"]), required_condition_count=20, paired_comparison_count=len(pairs),
                    primary_conditions=PRIMARY, diagnostic_conditions=DIAGNOSTIC, availability=loaded["availability"],
                    inputs=loaded["inputs"], ideal_reconstruction_gates=loaded["ideal_reconstruction_gates"],
                    configurations=loaded["configurations"], compiled_manifests=loaded["compiled_manifests"],
                    validation=loaded["validation"], figures=figures, missing_comparisons=missing,
                    published_test_n=10000, calibration_n=2048, inference_engine="native", pilot_results_accepted=False,
                    mapping_error_domain=MAPPING_ERROR_DOMAIN,
                    precision_scope="Phase bits quantize native theta/phi and added input phase screens; ideal singular attenuation and digital gains are not claimed to have this bit width.",
                    physical_scope="In-house MZI-primitive SVD tile extension with complex ADCs and digital ResNet operations, not the unchanged trained partial-unitary ONN and not measured photonic hardware")
    write_json(output/"analysis_manifest.json", manifest)
    print(json.dumps(dict(all_conditions_complete=loaded["all_conditions_complete"], full_test_conditions=len(loaded["rows"]),
                          comparisons=len(pairs), figures=figures, output=str(output))), flush=True)


if __name__ == "__main__":
    main()
