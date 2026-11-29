#!/usr/bin/env python3
"""Build Figures 2/3, a q=3 appendix figure and Table II from complete results.

No pilot or placeholder figures are produced. All 504 native and 504 audited
prior TorchONN records, 240 summaries and 180 paired gains must be complete.
The raw records independently reproduce every displayed mean and sample SD.
Figure 2 separately includes 12 completed CIFAR-10 ResNet Direct results at
q=4,5,6 in the clean panels. They do not extend the 1008-record noise study.

Required fraction-based CSV schemas (additional columns are allowed):
  combined_raw_results.csv:
    simulator,environment,dataset,model_seed,noise_seed,mode,accuracy,correct,test_n
  combined_summary.csv:
    simulator,environment,dataset,mode,mean_accuracy,std_accuracy,n_replicates
  combined_paired_gains.csv:
    simulator,environment,dataset,q,gain_mode,mean_gain,std_gain,n_replicates

Simulator IDs are inhouse and torchonn; environments are clean, stanford and
mit_ntt. gain_mode is headroom6, sx2 or sx3. Summary and paired CSV means/SDs
are fractions; figures display percentages or percentage points.

After analyze_empirical_results.py has passed its complete-study gate::

    python build_combined_figures.py --validate-only
    python build_combined_figures.py
    python build_combined_figures.py --fig2-only

This script writes only its requested output directory, default manuscript/.
It never edits a manuscript, original archive, inference code or raw results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
SIMULATORS = ("inhouse", "torchonn")
ENVIRONMENTS = ("clean", "stanford", "mit_ntt")
DATASETS = ("mnist", "fashionmnist", "radchar-small", "har", "isolet")
RESNET_ARCHITECTURES = ("resnet20", "resnet56")
RESNET_BITS = (4, 5, 6)
RESNET_LABEL = {"resnet20": "CIFAR-10 ResNet-20", "resnet56": "CIFAR-10 ResNet-56"}
MODEL_SEEDS = {
    "inhouse": {d: ((0, 1, 2) if d in ("har", "isolet") else (0,)) for d in DATASETS},
    "torchonn": {"mnist": (0,), "fashionmnist": (1,), "radchar-small": (3,), "har": (0, 1, 2), "isolet": (0, 1, 2)},
}
TEST_N = {"mnist": 10000, "fashionmnist": 10000, "radchar-small": 10000, "har": 2947, "isolet": 1559}
MODES = tuple(f"fixed_direct_q{q}" for q in (3, 4, 5, 6)) + tuple(f"fixed_sx{s}_q{q}" for q in (3, 4) for s in (2, 3))
GAIN_MODES = ("headroom6", "sx2", "sx3")
SIMULATOR_LABEL = {"inhouse": "In-house", "torchonn": "TorchONN"}
ENVIRONMENT_LABEL = {"clean": "Clean", "stanford": "Stanford", "mit_ntt": "MIT/NTT"}
DATASET_LABEL = {"mnist": "MNIST", "fashionmnist": "Fashion-MNIST", "radchar-small": "RadChar-Small", "har": "UCI HAR", "isolet": "ISOLET"}
TICK_LABEL = {"mnist": "MNIST", "fashionmnist": "Fashion\nMNIST", "radchar-small": "RadChar\nSmall", "har": "UCI\nHAR", "isolet": "ISOLET"}
TOLERANCE = 5e-12


class InputError(ValueError):
    """Missing, incomplete, stale or inconsistent scientific input."""


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
    n: int


@dataclass
class FigureData:
    accuracy: dict[tuple[str, str, str, str], Estimate]
    gains: dict[tuple[str, str, str, int, str], Estimate]
    input_hashes: dict[str, str]
    analysis_manifest: dict


@dataclass(frozen=True)
class ResNetPoint:
    accuracy: float
    correct: int
    test_n: int
    checkpoint_sha256: str
    condition: str
    source_csv: str


@dataclass
class ResNetData:
    accuracy: dict[tuple[str, str, int], ResNetPoint]
    input_hashes: dict[str, str]


def sha256(path: Path) -> str:
    if not path.is_file():
        raise InputError(f"Required file missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError(f"Expected JSON object: {path}")
    return value


def read_rows(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise InputError(f"Duplicate CSV headers: {path}")
            if set(required) - set(fields):
                raise InputError(f"Missing CSV fields in {path}: {sorted(set(required) - set(fields))}")
            rows = list(reader)
    except OSError as exc:
        raise InputError(f"Cannot read {path}: {exc}") from exc
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise InputError(f"Empty or malformed CSV: {path}")
    return rows


def numeric(value: str, name: str, low: float = -math.inf, high: float = math.inf) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Invalid number for {name}: {value!r}") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise InputError(f"Out-of-range/nonfinite {name}: {value!r}")
    return result


def integer(value: str | int, name: str, low: int, high: int) -> int:
    result = numeric(str(value), name, low, high)
    if not result.is_integer():
        raise InputError(f"Noninteger {name}: {value!r}")
    return int(result)


def close(actual: float, expected: float, name: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE):
        raise InputError(f"Inconsistent {name}: {actual:.15g} != {expected:.15g}")


def require_keys(mapping: dict, expected: set[tuple], name: str) -> None:
    missing, extra = expected - set(mapping), set(mapping) - expected
    if missing or extra:
        raise InputError(f"{name}: missing={len(missing)} {sorted(missing)[:3]}, extra={len(extra)} {sorted(extra)[:3]}")


def noise_seeds(environment: str) -> tuple[int, ...]:
    return (-1,) if environment == "clean" else (0, 1, 2)


def n_replicates(simulator: str, environment: str, dataset: str) -> int:
    return len(noise_seeds(environment)) * len(MODEL_SEEDS[simulator][dataset])


def make_estimate(values: list[float]) -> Estimate:
    return Estimate(statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0, len(values))


def manifest_output_hash(manifest: dict, name: str) -> str:
    """Read the analyzer's explicit output hash map (no implicit trust)."""
    output_hashes = manifest.get("output_sha256", {})
    digest = output_hashes.get(name) if isinstance(output_hashes, dict) else None
    if not isinstance(digest, str) or len(digest) != 64:
        raise InputError(f"Analysis manifest lacks output_sha256[{name!r}]")
    return digest


def checked_audit(path: Path, digest: str, name: str) -> dict:
    if not isinstance(digest, str) or len(digest) != 64 or sha256(path) != digest:
        raise InputError(f"Missing/stale {name} hash: {path}")
    result = read_json(path)
    if result.get("status") != "passed":
        raise InputError(f"{name} has not passed: {path}")
    return result


def load_data(results: Path) -> FigureData:
    manifest_path = results / "combined_analysis_manifest.json"
    manifest = read_json(manifest_path)
    expected_counts = {"prior_conditions": 504, "native_conditions": 504, "total_conditions": 1008}
    if manifest.get("status") != "passed" or manifest.get("all_conditions_complete") is not True:
        raise InputError("Combined analysis is incomplete; no figures/table may be produced")
    for key, expected in expected_counts.items():
        if manifest.get(key) != expected:
            raise InputError(f"Combined manifest {key} is not {expected}")
    if manifest.get("negative_outcomes_retained") is not True:
        raise InputError("Manifest must confirm that negative/zero outcomes were retained")

    prior_path = results / "prior_torchonn_audit.json"
    validation_name = manifest.get("validation_file")
    if not isinstance(validation_name, str) or not validation_name:
        raise InputError("Manifest must identify validation_file relative to the result directory")
    validation_path = Path(validation_name)
    if not validation_path.is_absolute():
        validation_path = results / validation_path
    prior_audit = checked_audit(prior_path, manifest.get("prior_audit_sha256"), "prior TorchONN audit")
    if prior_audit.get("verified_conditions") != 504 or prior_audit.get("all_ordered_predictions_verified") is not True:
        raise InputError("Prior audit did not verify all 504 stored prediction records")
    checked_audit(validation_path, manifest.get("validation_sha256"), "native validation")

    inputs = {str(manifest_path): sha256(manifest_path), str(prior_path): sha256(prior_path), str(validation_path): sha256(validation_path)}
    for name in ("combined_raw_results.csv", "combined_summary.csv", "combined_paired_gains.csv"):
        path = results / name
        digest = sha256(path)
        if digest != manifest_output_hash(manifest, name):
            raise InputError(f"Stale combined CSV hash: {path}")
        inputs[str(path)] = digest

    raw_path = results / "combined_raw_results.csv"
    raw_rows = read_rows(raw_path, ("simulator", "environment", "dataset", "model_seed", "noise_seed", "mode", "accuracy", "correct", "test_n"))
    raw = {}
    for row in raw_rows:
        sim, env, dataset, mode = (row[k] for k in ("simulator", "environment", "dataset", "mode"))
        if sim not in SIMULATORS or env not in ENVIRONMENTS or dataset not in DATASETS or mode not in MODES:
            raise InputError(f"Unexpected raw condition: {(sim, env, dataset, mode)}")
        ms = integer(row["model_seed"], "model_seed", 0, 3)
        ns = integer(row["noise_seed"], "noise_seed", -1, 2)
        key = (sim, env, dataset, ms, ns, mode)
        if key in raw:
            raise InputError(f"Duplicate raw condition {key}")
        test_n = integer(row["test_n"], "test_n", 1, 1000000)
        correct = integer(row["correct"], "correct", 0, test_n)
        if test_n != TEST_N[dataset]:
            raise InputError(f"Wrong full test-set size for {key}: {test_n}")
        accuracy = numeric(row["accuracy"], "raw accuracy", 0, 1)
        close(accuracy, correct / test_n, f"raw correct-count accuracy {key}")
        raw[key] = accuracy
    expected_raw = {(s, e, d, ms, ns, m) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e) for m in MODES}
    require_keys(raw, expected_raw, "raw records")
    if len(raw) != 1008:
        raise InputError(f"Expected 1008 raw records, received {len(raw)}")

    accuracy = {}
    summary_path = results / "combined_summary.csv"
    for row in read_rows(summary_path, ("simulator", "environment", "dataset", "mode", "mean_accuracy", "std_accuracy", "n_replicates")):
        key = tuple(row[k] for k in ("simulator", "environment", "dataset", "mode"))
        if key in accuracy:
            raise InputError(f"Duplicate summary key {key}")
        s, e, d, m = key
        if s not in SIMULATORS or e not in ENVIRONMENTS or d not in DATASETS or m not in MODES:
            raise InputError(f"Unexpected summary key {key}")
        estimate = Estimate(numeric(row["mean_accuracy"], "mean accuracy", 0, 1), numeric(row["std_accuracy"], "accuracy SD", 0, 1), integer(row["n_replicates"], "n_replicates", 1, 9))
        recomputed = make_estimate([raw[s, e, d, ms, ns, m] for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e)])
        if estimate.n != recomputed.n:
            raise InputError(f"Wrong replication count: {key}")
        close(estimate.mean, recomputed.mean, f"summary mean {key}")
        close(estimate.sd, recomputed.sd, f"sample SD {key}")
        accuracy[key] = estimate
    require_keys(accuracy, {(s, e, d, m) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for m in MODES}, "240 summaries")

    gains = {}
    gain_path = results / "combined_paired_gains.csv"
    for row in read_rows(gain_path, ("simulator", "environment", "dataset", "q", "gain_mode", "mean_gain", "std_gain", "n_replicates")):
        s, e, d, gain_mode = (row[k] for k in ("simulator", "environment", "dataset", "gain_mode"))
        q = integer(row["q"], "q", 3, 4)
        key = (s, e, d, q, gain_mode)
        if key in gains:
            raise InputError(f"Duplicate paired-gain key {key}")
        if s not in SIMULATORS or e not in ENVIRONMENTS or d not in DATASETS or gain_mode not in GAIN_MODES:
            raise InputError(f"Unexpected paired-gain key {key}")
        lhs = "fixed_direct_q6" if gain_mode == "headroom6" else f"fixed_{gain_mode}_q{q}"
        rhs = f"fixed_direct_q{q}"
        values = [raw[s, e, d, ms, ns, lhs] - raw[s, e, d, ms, ns, rhs] for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e)]
        recomputed = make_estimate(values)
        estimate = Estimate(numeric(row["mean_gain"], "mean gain", -1, 1), numeric(row["std_gain"], "gain SD", 0, 2), integer(row["n_replicates"], "paired n", 1, 9))
        if estimate.n != recomputed.n:
            raise InputError(f"Wrong paired replication count {key}")
        close(estimate.mean, recomputed.mean, f"paired mean {key}")
        close(estimate.sd, recomputed.sd, f"paired sample SD {key}")
        close(estimate.mean, accuracy[s, e, d, lhs].mean - accuracy[s, e, d, rhs].mean, f"gain vs accuracy difference {key}")
        gains[key] = estimate
    require_keys(gains, {(s, e, d, q, g) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for q in (3, 4) for g in GAIN_MODES}, "180 paired gains")
    return FigureData(accuracy, gains, inputs, manifest)


def load_resnet_data(torchonn_csv: Path, inhouse_csv: Path) -> ResNetData:
    """Validate the separate clean ResNet results without inventing replication.

    These source CSVs contain additional baselines/diagnostics. Only the
    six-bit, one-pass, q=4/5/6 primary conditions enter Figure 2. In particular,
    native phase-12 diagnostics and two-pass gains never enter Direct curves.
    """
    paths = {"torchonn": torchonn_csv.resolve(), "inhouse": inhouse_csv.resolve()}
    points = {}
    input_hashes = {}
    for simulator, path in paths.items():
        required = ["architecture", "condition", "test_n", "correct", "accuracy", "accuracy_percent", "passes", "checkpoint_sha256"]
        if simulator == "torchonn":
            required += ["path", "qx", "qw", "qy", "single_pretrained_checkpoint"]
        else:
            required += ["role", "mode", "phase_bits", "input_bits", "adc_bits", "inference_engine", "entrywise_weight_quantization"]
        rows = read_rows(path, required)
        input_hashes[str(path)] = sha256(path)
        seen = set()
        for row in rows:
            architecture, condition = row["architecture"], row["condition"]
            if architecture not in RESNET_ARCHITECTURES:
                raise InputError(f"Unexpected ResNet architecture: {architecture}")
            key = (architecture, condition)
            if key in seen:
                raise InputError(f"Duplicate ResNet condition in {path}: {key}")
            seen.add(key)
            test_n = integer(row["test_n"], "ResNet test_n", 10000, 10000)
            correct = integer(row["correct"], "ResNet correct", 0, test_n)
            accuracy = numeric(row["accuracy"], "ResNet accuracy", 0, 1)
            close(accuracy, correct / test_n, f"ResNet integer-count accuracy {key}")
            close(numeric(row["accuracy_percent"], "ResNet percent", 0, 100) / 100,
                  accuracy, f"ResNet percent {key}")
            digest = row["checkpoint_sha256"]
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise InputError(f"Invalid ResNet checkpoint hash: {key}")
            if condition in ("direct_q3", "phase6_directq3"):
                raise InputError("ResNet q=3 data are now present; revise the explicit Figure 2 coverage before plotting")
            expected_conditions = {
                (f"direct_q{q}" if simulator == "torchonn" else f"phase6_directq{q}"): q
                for q in RESNET_BITS
            }
            if condition not in expected_conditions:
                continue
            q = expected_conditions[condition]
            integer(row["passes"], "ResNet Direct passes", 1, 1)
            if simulator == "torchonn":
                if row["path"] != "fixed" or row["single_pretrained_checkpoint"].lower() != "true":
                    raise InputError(f"Wrong ResNet effective-matrix path or replication: {key}")
                integer(row["qw"], "ResNet materialized weight precision", 6, 6)
                integer(row["qx"], "ResNet input precision", q, q)
                integer(row["qy"], "ResNet ADC precision", q, q)
            else:
                if (row["role"] != "primary" or row["mode"] != "fixed"
                        or row["inference_engine"] != "native"
                        or row["entrywise_weight_quantization"].lower() != "false"):
                    raise InputError(f"Wrong native MZI ResNet path: {key}")
                integer(row["phase_bits"], "ResNet native phase precision", 6, 6)
                integer(row["input_bits"], "ResNet input precision", q, q)
                integer(row["adc_bits"], "ResNet ADC precision", q, q)
            points[simulator, architecture, q] = ResNetPoint(
                accuracy, correct, test_n, digest, condition, str(path))
    require_keys(points, {(s, a, q) for s in SIMULATORS for a in RESNET_ARCHITECTURES for q in RESNET_BITS}, "12 clean ResNet Direct points")
    for architecture in RESNET_ARCHITECTURES:
        digests = {points[s, architecture, q].checkpoint_sha256 for s in SIMULATORS for q in RESNET_BITS}
        if len(digests) != 1:
            raise InputError(f"ResNet checkpoint differs across precision or simulator: {architecture}")
    return ResNetData(points, input_hashes)


def configure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.1,
        "axes.titlesize": 8.0, "axes.labelsize": 8.3,
        "xtick.labelsize": 7.1, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.8, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "hatch.linewidth": 0.5,
    })
    return plt


def panel_title(simulator: str, environment: str, index: int) -> str:
    family = ENVIRONMENT_LABEL[environment]
    if environment == "stanford":
        family += " (complex)" if simulator == "inhouse" else " (real)"
    return f"({chr(97 + index)}) {SIMULATOR_LABEL[simulator]} · {family}"


def save_figure(figure, stem: Path, dpi: int) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in (".pdf", ".png"):
        path = stem.with_suffix(suffix)
        figure.savefig(path, dpi=dpi, facecolor="white")
        paths.append(path)
    return paths


def sensitivity_figure(data: FigureData, resnet: ResNetData, out_root: Path, dpi: int) -> list[Path]:
    plt = configure_style()
    import numpy as np
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#5B4C96")
    markers = ("o", "s", "^", "D", "v")
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.15), sharex=True, sharey=True)
    # A shared scale includes all uncertainty bars rather than silently clipping
    # sample SD at the physical point-estimate limits of zero and 100 percent.
    estimates = [data.accuracy[s, e, d, f"fixed_direct_q{q}"] for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for q in (3, 4, 5, 6)]
    ymin = min(0.0, *(100 * (v.mean - v.sd) for v in estimates))
    ymax = max(100.0, *(100 * (v.mean + v.sd) for v in estimates))
    ymin, ymax = ymin - 1.5, ymax + 2.0
    for row, simulator in enumerate(SIMULATORS):
        for col, environment in enumerate(ENVIRONMENTS):
            ax = axes[row, col]
            for dataset, color, marker in zip(DATASETS, colors, markers):
                estimates = [data.accuracy[simulator, environment, dataset, f"fixed_direct_q{q}"] for q in (3, 4, 5, 6)]
                ax.errorbar((3, 4, 5, 6), [v.mean * 100 for v in estimates], yerr=[v.sd * 100 for v in estimates],
                            color=color, marker=marker, markersize=3.7, linewidth=1.15,
                            elinewidth=0.65, capsize=1.5, capthick=0.65,
                            label=DATASET_LABEL[dataset])
            if environment == "clean":
                for architecture, color, marker in zip(RESNET_ARCHITECTURES, ("#222222", "#B88B00"), ("P", "X")):
                    # One pretrained checkpoint per architecture: plot points,
                    # not an assumed zero-SD measurement or a copied noisy curve.
                    values = [resnet.accuracy[simulator, architecture, q].accuracy * 100 for q in RESNET_BITS]
                    ax.plot(RESNET_BITS, values, color=color, marker=marker,
                            markersize=4.5, linewidth=1.3, linestyle="--",
                            markerfacecolor="white", markeredgewidth=1.1,
                            label=RESNET_LABEL[architecture], zorder=4)
            ax.set_title(panel_title(simulator, environment, row * 3 + col), loc="left", pad=6)
            ax.set_xlim(2.85, 6.15)
            ax.set_ylim(ymin, ymax)
            ax.set_xticks((3, 4, 5, 6))
            ax.set_yticks(np.arange(0, 101, 20))
            ax.grid(axis="y", color="#DCE1E6", linewidth=0.5)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel("Test accuracy (%)")
            if row == 1:
                ax.set_xlabel("Input/output precision q (bits)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.53, 0.997), columnspacing=1.15, handlelength=1.6,
               fontsize=7.4)
    fig.text(0.53, 0.038,
             "ResNet-20/56: q=4-6, clean panels only.\n"
             "ResNet q=3 and measurement-informed noise conditions were not evaluated.",
             ha="center", va="center", fontsize=7.3)
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.16, top=0.85, wspace=0.18, hspace=0.39)
    paths = save_figure(fig, out_root / "fig/sensitivity/fixed_adc_direct_sensitivity", dpi)
    plt.close(fig)
    return paths


def write_sensitivity_points(data: FigureData, resnet: ResNetData, out_root: Path,
                             summary_path: Path) -> Path:
    """Write exactly the 120 existing and 12 added Direct-accuracy points."""
    rows = []
    summary_path = summary_path.resolve()
    summary_digest = data.input_hashes[str(summary_path)]
    for simulator in SIMULATORS:
        for environment in ENVIRONMENTS:
            for dataset in DATASETS:
                for q in (3, 4, 5, 6):
                    value = data.accuracy[simulator, environment, dataset, f"fixed_direct_q{q}"]
                    rows.append({
                        "simulator": simulator, "environment": environment,
                        "workload": dataset, "dataset": dataset, "architecture": "",
                        "q": q, "condition": f"fixed_direct_q{q}",
                        "mean_accuracy": value.mean, "mean_accuracy_percent": value.mean * 100,
                        "sample_sd": value.sd if value.n > 1 else "",
                        "sample_sd_percent": value.sd * 100 if value.n > 1 else "",
                        "n_replicates": value.n, "test_n_per_replicate": TEST_N[dataset],
                        "correct_single_checkpoint": round(value.mean * TEST_N[dataset]) if value.n == 1 else "",
                        "checkpoint_sha256": "", "source_csv": str(summary_path),
                        "source_sha256": summary_digest,
                    })
    for simulator in SIMULATORS:
        for architecture in RESNET_ARCHITECTURES:
            for q in RESNET_BITS:
                value = resnet.accuracy[simulator, architecture, q]
                rows.append({
                    "simulator": simulator, "environment": "clean",
                    "workload": "cifar10_" + architecture, "dataset": "cifar10", "architecture": architecture,
                    "q": q, "condition": value.condition,
                    "mean_accuracy": value.accuracy, "mean_accuracy_percent": value.accuracy * 100,
                    "sample_sd": "", "sample_sd_percent": "", "n_replicates": 1,
                    "test_n_per_replicate": value.test_n,
                    "correct_single_checkpoint": value.correct,
                    "checkpoint_sha256": value.checkpoint_sha256,
                    "source_csv": value.source_csv,
                    "source_sha256": resnet.input_hashes[value.source_csv],
                })
    if len(rows) != 132:
        raise InputError(f"Figure 2 requires 132 displayed points, found {len(rows)}")
    path = out_root / "fig/sensitivity/fig2_direct_accuracy_points.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def recovery_figure(data: FigureData, out_root: Path, dpi: int, q: int) -> list[Path]:
    plt = configure_style()
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.9), sharey=True)
    estimates = [data.gains[s, e, d, q, g] for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for g in GAIN_MODES]
    low = min(0.0, *(100 * (v.mean - v.sd) for v in estimates))
    high = max(0.0, *(100 * (v.mean + v.sd) for v in estimates))
    padding = max(0.45, 0.08 * (high - low))
    x, width = np.arange(len(DATASETS)), 0.235
    styles = (
        ("headroom6", -width, "#A7ADB4", "..", "Direct q=6 headroom"),
        ("sx2", 0, "#1689B8", "//", f"2-pass gain (q={q})"),
        ("sx3", width, "#EEB23A", "\\\\", f"3-pass gain (q={q})"),
    )
    for row, simulator in enumerate(SIMULATORS):
        for col, environment in enumerate(ENVIRONMENTS):
            ax = axes[row, col]
            for mode, offset, color, hatch, label in styles:
                estimates = [data.gains[simulator, environment, d, q, mode] for d in DATASETS]
                ax.bar(x + offset, [v.mean * 100 for v in estimates], width,
                       yerr=[v.sd * 100 for v in estimates], color=color, edgecolor="#25313B",
                       linewidth=0.45, hatch=hatch, capsize=1.3,
                       error_kw={"elinewidth": 0.6, "capthick": 0.6}, label=label)
            ax.axhline(0, color="#29323A", linewidth=0.7)
            ax.set_title(panel_title(simulator, environment, row * 3 + col), loc="left", pad=6)
            ax.set_ylim(low - padding, high + padding)
            ax.set_xlim(-0.52, 4.52)
            ax.set_xticks(x)
            ax.set_xticklabels([TICK_LABEL[d] for d in DATASETS], fontsize=6.9)
            ax.tick_params(axis="x", length=0, pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y", color="#DCE1E6", linewidth=0.5)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.54, 0.993), columnspacing=1.6, handlelength=1.8)
    fig.supylabel(f"Change from Direct q={q} (percentage points)", x=0.012, fontsize=8.3)
    fig.subplots_adjust(left=0.078, right=0.989, bottom=0.095, top=0.88, wspace=0.18, hspace=0.43)
    filename = "fixed_adc_five_app_recovery" if q == 4 else "fixed_adc_q3_stress_recovery"
    paths = save_figure(fig, out_root / "fig/recovery" / filename, dpi)
    plt.close(fig)
    return paths


def tex_estimate(estimate: Estimate, signed: bool = False) -> str:
    mean = format(100 * estimate.mean, "+.2f" if signed else ".2f")
    if estimate.n == 1:
        return "$" + mean + "$"
    return "$" + mean + r" \pm " + f"{100 * estimate.sd:.2f}" + "$"


def build_table(data: FigureData, out_root: Path) -> list[Path]:
    folder = out_root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    tex_path, csv_path = folder / "fixed_adc_noise_table.tex", folder / "fixed_adc_noise_table.csv"
    lines = [
        r"\begin{table*}[!t]", r"  \centering",
        r"  \caption{Fixed-range test accuracy (\%) and paired two-pass gain (percentage points).",
        r"  Each entry is the mean $\pm$ sample SD over $n$ evaluated checkpoint/perturbation",
        r"  combinations; $n=1$ entries are point estimates. The gain SD is computed from",
        r"  matched differences. Clean HAR/ISOLET use three checkpoints; their perturbed",
        r"  scenarios use three checkpoints times three realizations, not nine independently",
        r"  trained networks. Other workloads use one checkpoint and, when perturbed, three",
        r"  realizations. Stanford uses joint complex residuals in-house and their real",
        r"  projection in TorchONN. MIT/NTT uses a static diagonal amplitude proxy.}",
        r"  \label{tab:fixed_adc_accuracy}", r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}", r"  \renewcommand{\arraystretch}{1.06}",
        r"  \begin{tabular}{lrccccc}", r"    \hline",
        r"    Workload & $n$ & Direct $q=4$ & 2-pass $q=4$ & Paired gain & Direct $q=5$ & Direct $q=6$ \\",
        r"    \hline",
    ]
    rows = []
    for simulator in SIMULATORS:
        for environment in ENVIRONMENTS:
            label = f"{SIMULATOR_LABEL[simulator]}: {ENVIRONMENT_LABEL[environment]}"
            if environment == "stanford":
                label += " complex mismatch" if simulator == "inhouse" else " real mismatch"
            elif environment == "mit_ntt":
                label += " static amplitude proxy"
            lines.append(r"    \multicolumn{7}{l}{\textbf{" + label + r"}} \\")
            for dataset in DATASETS:
                estimates = (
                    data.accuracy[simulator, environment, dataset, "fixed_direct_q4"],
                    data.accuracy[simulator, environment, dataset, "fixed_sx2_q4"],
                    data.gains[simulator, environment, dataset, 4, "sx2"],
                    data.accuracy[simulator, environment, dataset, "fixed_direct_q5"],
                    data.accuracy[simulator, environment, dataset, "fixed_direct_q6"],
                )
                n = estimates[0].n
                lines.append("    " + DATASET_LABEL[dataset] + f" & {n} & " + " & ".join(tex_estimate(e, signed=(i == 2)) for i, e in enumerate(estimates)) + r" \\")
                record = {"simulator": simulator, "environment": environment, "dataset": dataset,
                          "n": n, "checkpoint_count": len(MODEL_SEEDS[simulator][dataset]),
                          "realizations_per_checkpoint": len(noise_seeds(environment)), "test_n": TEST_N[dataset]}
                for name, estimate in zip(("direct_q4", "sx2_q4", "gain_q4", "direct_q5", "direct_q6"), estimates):
                    units = "pp" if name == "gain_q4" else "pct"
                    record[f"{name}_mean_{units}"] = 100 * estimate.mean
                    record[f"{name}_sample_sd_{units}"] = 100 * estimate.sd if n > 1 else ""
                rows.append(record)
            lines.append(r"    \hline")
    lines += [r"  \end{tabular}", r"\end{table*}", ""]
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return [tex_path, csv_path]


def build_caption_fragment(out_root: Path) -> Path:
    path = out_root / "combined_figure_fragments.tex"
    text = r"""% Generated fragments. Replace the corresponding original figure blocks;
% do not add duplicate figure labels. The q=3 figure is intended for an appendix.
\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/sensitivity/fixed_adc_direct_sensitivity.pdf}
  \caption{Direct inference with fixed ADC ranges. Columns show clean, Stanford
  measured-mismatch, and MIT/NTT static-amplitude scenarios; rows show the
  in-house and TorchONN-compatible effective-matrix paths. Curves report input/output
  precision $q=3$--$6$ for the five original workloads. CIFAR-10 ResNet-20/56
  are additionally shown at $q=4,5,6$ in the clean panels, using one checkpoint
  and all 10,000 test images per architecture. ResNet $q=3$ and
  measurement-informed noise scenarios were not evaluated. Native MZI phases
  remain at six bits; the TorchONN-compatible effective-matrix path
  retains six-bit quantization of its materialized effective matrices.
  Error bars show sample SD over the explicitly counted combinations
  in Table~\ref{tab:fixed_adc_accuracy}; $n=1$ is a point estimate. Stanford
  perturbations retain joint complex residuals in-house and their real projection
  in TorchONN, so identical perturbation strength between paths is not assumed.}
  \label{fig:fixed_qw_sensitivity}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/recovery/fixed_adc_five_app_recovery.pdf}
  \caption{Primary $q=4$ recovery under the same six simulator/scenario
  combinations. Bars show Direct $q=6$ minus Direct $q=4$ (headroom reference),
  two-pass minus Direct $q=4$, and three-pass minus Direct $q=4$.
  Error bars are sample SDs of paired differences within the same checkpoint
  and perturbation realization. Negative gains are retained; the Direct $q=6$
  difference is a reference, not an assumed nonnegative upper bound.
  The source-derived scenarios are sensitivity transfers with frozen ADC ranges,
  rather than calibrated reproductions of the source hardware.}
  \label{fig:aligned_recovery}
\end{figure*}

% Appendix stress test; kept separate so the primary q=4 panels remain readable.
\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/recovery/fixed_adc_q3_stress_recovery.pdf}
  \caption{Prespecified $q=3$ stress test in the same six simulator/scenario
  combinations. Bars show Direct $q=6$ headroom and two-/three-pass gains relative
  to Direct $q=3$. Error bars use matched sample SDs and all negative outcomes
  are retained. The ordinate is shared within this figure; its range can differ
  from the primary $q=4$ figure.}
  \label{fig:empirical_q3_stress}
\end{figure*}
"""
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out-root", type=Path, default=ROOT / "manuscript")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--torchonn-resnet-csv", type=Path, default=ROOT.parent / "resnet_revision/results/combined_results.csv")
    parser.add_argument("--inhouse-resnet-csv", type=Path, default=ROOT.parent / "inhouse_resnet_revision/results/combined_results.csv")
    parser.add_argument("--fig2-only", action="store_true", help="Update Figure 2 and its caption/receipt; preserve Figure 3, appendix and Table II bytes")
    parser.add_argument("--validate-only", action="store_true", help="Require complete real data, but write no outputs")
    args = parser.parse_args(argv)
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    try:
        data = load_data(args.results.resolve())
        resnet = load_resnet_data(args.torchonn_resnet_csv, args.inhouse_resnet_csv)
        print("Validated 1008 complete records, 240 summaries and 180 paired gains; all displayed statistics match raw integer-count accuracies.")
        print("Validated 12 clean ResNet Direct points at q=4,5,6; q=3 and noisy ResNet are explicitly unavailable.")
        if args.validate_only:
            return 0
        preserved = []
        if args.fig2_only:
            previous = read_json(args.out_root / "combined_figure_manifest.json")
            for entry in previous.get("outputs", []):
                relative = Path(entry["path"])
                if relative.parts[:2] == ("fig", "recovery") or relative.parts[0] == "tables":
                    path = args.out_root / relative
                    if sha256(path) != entry["sha256"]:
                        raise InputError(f"Untouched Figure 3/appendix/Table II hash is stale: {path}")
                    preserved.append(path)
            if len(preserved) != 6:
                raise InputError("Figure-2-only update requires four preserved recovery figure files and two Table II files")
        outputs = sensitivity_figure(data, resnet, args.out_root, args.dpi)
        outputs.append(write_sensitivity_points(data, resnet, args.out_root, args.results / "combined_summary.csv"))
        if args.fig2_only:
            outputs += preserved
        else:
            outputs += recovery_figure(data, args.out_root, args.dpi, q=4)
            outputs += recovery_figure(data, args.out_root, args.dpi, q=3)
            outputs += build_table(data, args.out_root)
        outputs.append(build_caption_fragment(args.out_root))
        receipt = {
            "status": "complete", "all_conditions_complete": True,
            "source_conditions": 1008, "summary_rows": 240, "paired_gain_rows": 180, "table_rows": 30,
            "generator_sha256": sha256(Path(__file__).resolve()), "inputs": data.input_hashes,
            "resnet_inputs": resnet.input_hashes,
            "fig2_points_rows": 132, "fig2_legacy_points": 120, "fig2_resnet_points": 12,
            "resnet_coverage": "Two CIFAR-10 architectures, Direct q=4,5,6, both clean paths; q=3 and noisy ResNet not evaluated",
            "resnet_uncertainty": "One checkpoint per architecture; point estimates without SD bars",
            "fig2_only_update": args.fig2_only,
            "layout": "2 rows (in-house/TorchONN) x 3 columns (clean/Stanford/MIT-NTT); primary q4 and appendix q3 are separate figures",
            "uncertainty": "Sample SD across specified combinations; paired SD from matched differences; n1 is a point estimate",
            "output_units": "Accuracy percent and gain percentage points; source CSV units are fractions",
            "negative_outcomes_retained": True,
            "outputs": [{"path": str(p.relative_to(args.out_root)), "sha256": sha256(p), "bytes": p.stat().st_size} for p in outputs],
        }
        receipt_path = args.out_root / "combined_figure_manifest.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        for path in outputs + [receipt_path]:
            print(path)
        return 0
    except (InputError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
