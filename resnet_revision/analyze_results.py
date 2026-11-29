#!/usr/bin/env python3
"""Audit and summarize completed CIFAR-10 ResNet evaluation conditions.

Only completed result JSON files with matching per-image predictions enter the
analysis. Missing conditions are recorded explicitly. Paired confidence
intervals resample the four joint correctness categories, never independent
accuracies. This script does not train, calibrate, evaluate, or tune a model.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, norm
from scipy.special import gammaln, logsumexp


ARCHITECTURES = ("resnet20", "resnet56")
CONDITIONS = (
    "fp32", "weight6_only", "direct_q4", "proposed_q4_s2", "direct_q5",
    "direct_q6", "proposed_q4_s3", "direct_q3", "proposed_q3_s2",
    "proposed_q3_s3", "ideal_adc_q4_s1", "ideal_adc_q4_s2",
)
REQUIRED_CONDITIONS = (
    "fp32", "weight6_only", "direct_q4", "proposed_q4_s2", "direct_q5", "direct_q6",
)
OPTIONAL_CONDITIONS = tuple(condition for condition in CONDITIONS if condition not in REQUIRED_CONDITIONS)
DELIVERY_SCOPE = (
    "The final delivery comprises six conditions for each architecture on the full 10,000-image test set: "
    "FP32, 6-bit weights only, Direct q4, two-pass q4, Direct q5, and Direct q6. "
    "Three-pass, q3, and ideal-ADC diagnostic modes remain supported optional extensions outside this delivery. "
    "Their absence does not make the six-condition primary study incomplete."
)
PRIMARY_FIGURE = (
    ("fp32", "FP32", "#374956"),
    ("weight6_only", "W6\nonly", "#6E8391"),
    ("direct_q6", "Direct\nq = 6", "#A0B3BE"),
    ("direct_q5", "Direct\nq = 5", "#718FA2"),
    ("direct_q4", "1 pass\nq = 4", "#C97B42"),
    ("proposed_q4_s2", "2 passes\nq = 4", "#007F82"),
)
STRESS_FIGURE = (
    ("direct_q3", "1 pass\nq = 3", "#C97B42"),
    ("proposed_q3_s2", "2 passes\nq = 3", "#007F82"),
    ("proposed_q3_s3", "3 passes\nq = 3", "#76ACA8"),
)
COMPARISONS = (
    ("q4_two_vs_one", "proposed_q4_s2", "direct_q4", "primary"),
    ("q4_three_vs_two", "proposed_q4_s3", "proposed_q4_s2", "secondary"),
    ("q3_two_vs_one", "proposed_q3_s2", "direct_q3", "stress"),
    ("q3_three_vs_two", "proposed_q3_s3", "proposed_q3_s2", "stress"),
    ("q4_two_vs_direct_q5", "proposed_q4_s2", "direct_q5", "comparator"),
    ("ideal_adc_two_vs_one", "ideal_adc_q4_s2", "ideal_adc_q4_s1", "diagnostic"),
)
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 20_261_129


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(clean_json(row))
    temporary.replace(path)


def wilson_interval(correct: int, n: int, confidence: float = .95) -> tuple[float, float]:
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError("invalid binomial count")
    z = float(norm.ppf(.5 + confidence / 2.0))
    p = correct / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def load_completed(results: Path):
    rows: list[dict[str, Any]] = []
    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    availability: dict[str, Any] = {}
    inputs: list[dict[str, Any]] = []
    configurations: dict[str, Any] = {}
    for architecture in ARCHITECTURES:
        folder = results / architecture
        config_path = folder / "configuration.json"
        config = read_json(config_path) if config_path.exists() else {}
        configurations[architecture] = config
        predictions[architecture] = {}
        availability[architecture] = {"available": [], "missing": [], "incomplete": [], "adc_stats_missing": []}
        reference_index = reference_labels = None
        for condition in CONDITIONS:
            result_path = folder / f"result_{condition}.json"
            prediction_path = folder / f"predictions_{condition}.npz"
            if not result_path.exists():
                availability[architecture]["missing"].append(condition)
                continue
            if not prediction_path.exists():
                availability[architecture]["incomplete"].append({"condition": condition, "reason": "prediction file missing"})
                continue
            result = read_json(result_path)
            if result.get("mode") != condition:
                raise ValueError(f"mode mismatch in {result_path}")
            with np.load(prediction_path, allow_pickle=False) as archive:
                index = np.asarray(archive["index"]).copy()
                labels = np.asarray(archive["labels"]).copy()
                predicted = np.asarray(archive["predictions"]).copy()
            n = int(result["test_n"])
            if not (index.ndim == labels.ndim == predicted.ndim == 1 and len(index) == len(labels) == len(predicted) == n):
                raise ValueError(f"prediction shape/count mismatch in {prediction_path}")
            if len(np.unique(index)) != n:
                raise ValueError(f"duplicated test indices in {prediction_path}")
            if reference_index is None:
                reference_index, reference_labels = index, labels
            elif not np.array_equal(index, reference_index) or not np.array_equal(labels, reference_labels):
                raise ValueError(f"test indices or labels differ across conditions in {folder}")
            correct_vector = predicted == labels
            correct = int(correct_vector.sum())
            if correct != int(result["correct"]) or not math.isclose(correct / n, float(result["accuracy"]), abs_tol=1e-12, rel_tol=0.0):
                raise ValueError(f"result accuracy inconsistent with predictions: {result_path}")
            low, high = wilson_interval(correct, n)
            row = {
                "architecture": architecture, "condition": condition,
                "path": result.get("path"), "test_n": n, "correct": correct,
                "accuracy": correct / n, "accuracy_percent": 100 * correct / n,
                "wilson95_low_percent": 100 * low, "wilson95_high_percent": 100 * high,
                "qx": result.get("qx"), "qw": result.get("qw"), "qy": result.get("qy"),
                "passes": result.get("sx"), "cross_entropy": result.get("cross_entropy"),
                "elapsed_seconds": result.get("elapsed_seconds"),
                "nparams": config.get("nparams"), "convolutions": config.get("nconv"),
                "fully_connected": config.get("nlinear"),
                "checkpoint_sha256": config.get("checkpoint_sha256"),
                "single_pretrained_checkpoint": True,
            }
            rows.append(row)
            predictions[architecture][condition] = {"index": index, "labels": labels, "predictions": predicted, "correct": correct_vector}
            availability[architecture]["available"].append(condition)
            if result.get("path") == "fixed" and not (folder / f"adc_stats_{condition}.json").exists():
                availability[architecture]["adc_stats_missing"].append(condition)
            inputs.append({"architecture": architecture, "condition": condition,
                           "result_file": str(result_path), "result_sha256": sha256(result_path),
                           "prediction_file": str(prediction_path), "prediction_sha256": sha256(prediction_path)})
    return rows, predictions, availability, inputs, configurations


def paired_comparison(architecture: str, name: str, lhs_name: str, rhs_name: str, role: str, lhs, rhs):
    if not np.array_equal(lhs["index"], rhs["index"]) or not np.array_equal(lhs["labels"], rhs["labels"]):
        raise ValueError("paired comparison requires identical ordered indices and labels")
    a, b = np.asarray(lhs["correct"], dtype=bool), np.asarray(rhs["correct"], dtype=bool)
    n = int(a.size)
    # First digit is LHS correctness, second digit is RHS correctness.
    n00 = int((~a & ~b).sum())
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n11 = int((a & b).sum())
    counts = np.array([n00, n01, n10, n11], dtype=np.int64)
    assert int(counts.sum()) == n
    probabilities = counts.astype(np.float64) / n
    # Resampling empirical joint categories is exactly equivalent to drawing n
    # paired test examples with replacement, without constructing giant arrays.
    # Resetting the documented seed for each comparison makes incremental
    # reruns independent of which other conditions have finished.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.multinomial(n, probabilities, size=BOOTSTRAP_DRAWS)
    deltas = (samples[:, 2] - samples[:, 1]).astype(np.float64) / n
    low, high = np.quantile(deltas, [.025, .975], method="linear")
    discordant = n01 + n10
    pvalue = float(binomtest(n10, discordant, .5, alternative="two-sided").pvalue) if discordant else 1.0
    if discordant:
        # Preserve a readable significance magnitude even if the exact
        # binomial p-value underflows the representable float64 range.
        k = np.arange(min(n01, n10) + 1, dtype=np.float64)
        log_terms = gammaln(discordant + 1) - gammaln(k + 1) - gammaln(discordant - k + 1) - discordant * math.log(2.0)
        logp = min(0.0, math.log(2.0) + float(logsumexp(log_terms)))
    else:
        logp = 0.0
    return {
        "architecture": architecture, "comparison": name, "role": role,
        "lhs": lhs_name, "rhs": rhs_name, "test_n": n,
        "lhs_correct": int(a.sum()), "rhs_correct": int(b.sum()),
        "lhs_accuracy_percent": 100 * float(a.mean()),
        "rhs_accuracy_percent": 100 * float(b.mean()),
        "n00_neither_correct": n00, "n01_lhs_wrong_rhs_correct": n01,
        "n10_lhs_correct_rhs_wrong": n10, "n11_both_correct": n11,
        "discordant": discordant, "delta_pp": 100 * (n10 - n01) / n,
        "paired_bootstrap95_low_pp": 100 * float(low),
        "paired_bootstrap95_high_pp": 100 * float(high),
        "paired_bootstrap_se_pp": 100 * float(deltas.std(ddof=1)),
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "mcnemar_exact_two_sided_p": pvalue,
        "mcnemar_log10_two_sided_p": logp / math.log(10.0),
        "mcnemar_p_underflows_float64": pvalue == 0.0,
        "multiple_comparison_adjusted": False,
        "uncertainty_scope": "paired test-example resampling, conditional on one checkpoint and fixed calibration",
    }


def read_layer_stats(results: Path, availability: dict[str, Any]):
    rows = []
    for architecture in ARCHITECTURES:
        for condition in availability[architecture]["available"]:
            path = results / architecture / f"adc_stats_{condition}.json"
            if not path.exists():
                continue
            payload = read_json(path)
            for layer, stats in payload.items():
                common = {"architecture": architecture, "condition": condition, "layer": layer, "adc_range": stats.get("range")}
                scopes = [("all", stats)] + [(str(p["pass_index"]), p) for p in stats.get("by_pass", [])]
                for pass_index, values in scopes:
                    rows.append({**common, "pass_index": pass_index,
                                 "total_values": values.get("total"), "clipped_values": values.get("clipped"),
                                 "clip_rate": values.get("clip_rate"),
                                 "clip_rate_percent": 100 * values["clip_rate"] if values.get("clip_rate") is not None else None,
                                 "sqnr_db": values.get("sqnr_db"),
                                 "signal_sq_sum": values.get("signal_sq_sum"), "error_sq_sum": values.get("error_sq_sum")})
    return rows


def make_figure(rows: list[dict[str, Any]], categories, output: Path, stem: str, title: str):
    selected = {(row["architecture"], row["condition"]): row for row in rows}
    if not any((arch, mode) in selected for arch in ARCHITECTURES for mode, _, _ in categories):
        return []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.labelsize": 9, "axes.titlesize": 9.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
    for panel, (ax, architecture) in enumerate(zip(axes, ARCHITECTURES)):
        for position, (condition, label, color) in enumerate(categories):
            row = selected.get((architecture, condition))
            if row is None:
                ax.text(position, 4.0, "not yet\navailable", ha="center", va="bottom", fontsize=7, color="#7B858B", rotation=0)
                continue
            accuracy = row["accuracy_percent"]
            errors = np.array([[accuracy - row["wilson95_low_percent"]], [row["wilson95_high_percent"] - accuracy]])
            ax.bar(position, accuracy, width=.73, color=color, edgecolor="white", linewidth=.5,
                   yerr=errors, error_kw={"elinewidth": .9, "capsize": 2.2, "ecolor": "#243239"}, zorder=3)
            ax.text(position, min(98.7, accuracy + 1.6), f"{accuracy:.2f}", ha="center", va="bottom", fontsize=8.3, color="#20323C")
        depth = "20" if architecture == "resnet20" else "56"
        ax.set_title(f"({chr(97 + panel)}) ResNet-{depth}", loc="left", fontweight="bold", pad=9)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_xlim(-.65, len(categories) - .35)
        ax.set_xticks(np.arange(len(categories)), [label for _, label, _ in categories])
        ax.tick_params(axis="x", length=0, pad=7, labelsize=8.5)
        ax.tick_params(axis="y", colors="#52636C", length=0)
        ax.yaxis.grid(True, color="#E2E8EB", linewidth=.7, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9DADB5")
    axes[0].set_ylabel("CIFAR-10 test accuracy (%)", labelpad=7)
    fig.suptitle(title, x=.09, y=.975, ha="left", fontsize=11.5, fontweight="bold", color="#172F3C")
    fig.text(.09, .06, "Error bars: 95% Wilson intervals over test images; one checkpoint per architecture.", fontsize=7.5, color="#52636C")
    if stem == "accuracy_resnet":
        fig.text(.09, .025, "W6 only: FP32 interfaces. Quantized modes reuse 6-bit weights and fixed ADC ranges.", fontsize=7.5, color="#52636C")
    fig.subplots_adjust(left=.09, right=.985, top=.82, bottom=.23, wspace=.12)
    paths = [output / f"{stem}.pdf", output / f"{stem}.png"]
    fig.savefig(paths[0], metadata={"Title": title, "Author": "CIFAR-10 fixed-ADC evaluation", "CreationDate": None})
    fig.savefig(paths[1], dpi=220)
    plt.close(fig)
    return [str(path) for path in paths]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    results = args.results.resolve()
    output = (args.output or args.results).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, predictions, availability, inputs, configurations = load_completed(results)
    if not rows:
        raise SystemExit("No completed result/prediction pairs found. No analysis outputs were written.")
    for architecture in ARCHITECTURES:
        status = availability[architecture]
        status["required_available"] = [mode for mode in REQUIRED_CONDITIONS if mode in status["available"]]
        status["required_missing_or_incomplete"] = [mode for mode in REQUIRED_CONDITIONS if mode not in status["available"]]
        status["optional_available"] = [mode for mode in OPTIONAL_CONDITIONS if mode in status["available"]]
        status["optional_not_run"] = [mode for mode in OPTIONAL_CONDITIONS if mode not in status["available"]]
        status["required_complete"] = (
            not status["required_missing_or_incomplete"]
            and not any(mode in REQUIRED_CONDITIONS for mode in status["adc_stats_missing"])
            and all(row["test_n"] == 10000 for row in rows if row["architecture"] == architecture and row["condition"] in REQUIRED_CONDITIONS)
        )
    all_primary_complete = all(status["required_complete"] for status in availability.values())
    pairs = []
    missing_pairs = []
    for architecture in ARCHITECTURES:
        for name, lhs_name, rhs_name, role in COMPARISONS:
            found = predictions[architecture]
            if lhs_name not in found or rhs_name not in found:
                missing_pairs.append({"architecture": architecture, "comparison": name,
                                      "missing_conditions": [mode for mode in (lhs_name, rhs_name) if mode not in found]})
                continue
            pairs.append(paired_comparison(architecture, name, lhs_name, rhs_name, role, found[lhs_name], found[rhs_name]))
    layer_rows = read_layer_stats(results, availability)
    write_csv(output / "combined_results.csv", rows)
    write_csv(output / "paired_comparisons.csv", pairs,
              None if pairs else ["architecture", "comparison", "lhs", "rhs", "test_n", "delta_pp", "paired_bootstrap95_low_pp", "paired_bootstrap95_high_pp", "mcnemar_exact_two_sided_p"])
    write_csv(output / "layer_adc_summary.csv", layer_rows,
              None if layer_rows else ["architecture", "condition", "layer", "pass_index", "total_values", "clipped_values", "clip_rate", "sqnr_db"])
    statistics = {"method": "paired nonparametric percentile bootstrap via exact multinomial sampling of joint correctness categories",
                  "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                  "joint_count_convention": "n10: LHS correct/RHS wrong; n01: LHS wrong/RHS correct; difference=(n10-n01)/n",
                  "confidence_interval": "2.5th and 97.5th linear-interpolated percentiles of paired accuracy differences",
                  "significance_test": "exact two-sided McNemar: Binomial(n10+n01, 0.5)",
                  "multiplicity": "unadjusted p-values; q4_two_vs_one is the prespecified primary comparison within each architecture",
                  "uncertainty_scope": "test-image sampling conditional on one pretrained checkpoint, preprocessing and fixed calibration; excludes training-seed or calibration-set variability",
                  "delivery_scope": DELIVERY_SCOPE,
                  "required_conditions": REQUIRED_CONDITIONS,
                  "optional_conditions": OPTIONAL_CONDITIONS,
                  "all_primary_conditions_complete": all_primary_complete,
                  "comparisons": pairs, "missing_comparisons": missing_pairs,
                  "condition_availability": availability}
    write_json(output / "paired_statistics.json", statistics)
    figures = []
    figures += make_figure(rows, PRIMARY_FIGURE, output, "accuracy_resnet", "Fixed-range precision recovery on CIFAR-10")
    figures += make_figure(rows, STRESS_FIGURE, output, "accuracy_q3_stress", "Three-bit interface stress test on CIFAR-10")
    write_json(output / "analysis_manifest.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_script_sha256": sha256(Path(__file__)),
        "results_directory": str(results), "complete_condition_count": len(rows),
        "paired_comparison_count": len(pairs), "layer_statistic_rows": len(layer_rows),
        "delivery_scope": DELIVERY_SCOPE,
        "required_conditions": REQUIRED_CONDITIONS, "optional_conditions": OPTIONAL_CONDITIONS,
        "all_primary_conditions_complete": all_primary_complete,
        "all_supported_conditions_complete": all(not x["missing"] and not x["incomplete"] and not x["adc_stats_missing"] for x in availability.values()),
        "availability": availability, "missing_comparisons": missing_pairs,
        "inputs": inputs, "figures": figures,
        "checkpoint_count_per_architecture": 1,
        "configurations": configurations,
    })
    (output / "analysis_notes.txt").write_text(
        DELIVERY_SCOPE + "\n\n"
        + f"All required six-condition, full-test evaluations complete: {all_primary_complete}.\n"
        + "Uncertainty intervals describe test-image sampling conditional on one pretrained checkpoint and fixed calibration; they do not estimate training-seed or calibration-set variation.\n"
        + "Optional modes absent from the delivered results have no reported numerical outcome.\n",
        encoding="utf-8",
    )
    print(json.dumps({"conditions": len(rows), "paired_comparisons": len(pairs), "layer_rows": len(layer_rows),
                      "all_primary_conditions_complete": all_primary_complete,
                      "figures": figures, "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
