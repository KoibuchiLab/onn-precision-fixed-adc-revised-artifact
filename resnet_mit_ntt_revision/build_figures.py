#!/usr/bin/env python3
"""Publication figures and Table II for the complete seven-workload study.

All outputs require the verified 128-condition ResNet study: 112 new full-test
runs and 16 archived clean runs.  These are combined with the 576 existing
five-workload clean/MIT-NTT runs.  No pilot, incomplete curve, interpolated
condition or provisional numerical chart is accepted.

The public load_data(analysis_dir) function returns accuracy and paired-gain
Estimate mappings for manuscript integration without importing Matplotlib.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Iterable


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT.parent
LEGACY = BUNDLE / "inhouse_empirical_revision/results"
SIMULATORS = ("inhouse", "torchonn")
PLOT_SIMULATORS = ("torchonn", "inhouse")
ENVIRONMENTS = ("clean", "mit_ntt")
LEGACY_DATASETS = ("mnist", "fashionmnist", "radchar-small", "har", "isolet")
RESNET_DATASETS = ("cifar10_resnet20", "cifar10_resnet56")
DATASETS = LEGACY_DATASETS + RESNET_DATASETS
MODES = tuple(f"fixed_direct_q{q}" for q in (3, 4, 5, 6)) + tuple(
    f"fixed_sx{s}_q{q}" for q in (3, 4) for s in (2, 3))
GAIN_MODES = ("headroom6", "sx2", "sx3")
SIMULATOR_LABEL = {"inhouse": "In-house MZI", "torchonn": "TorchONN-compatible"}
ENVIRONMENT_LABEL = {"clean": "Clean", "mit_ntt": "MIT/NTT"}
DATASET_LABEL = {
    "mnist": "MNIST", "fashionmnist": "Fashion-MNIST",
    "radchar-small": "RadChar-Small", "har": "UCI HAR", "isolet": "ISOLET",
    "cifar10_resnet20": "CIFAR-10 ResNet-20", "cifar10_resnet56": "CIFAR-10 ResNet-56",
}
TICK_LABEL = {
    "mnist": "MNIST", "fashionmnist": "Fashion\nMNIST", "radchar-small": "RadChar\nSmall",
    "har": "UCI\nHAR", "isolet": "ISOLET",
    "cifar10_resnet20": "ResNet\n20", "cifar10_resnet56": "ResNet\n56",
}
TEST_N = {"mnist": 10000, "fashionmnist": 10000, "radchar-small": 10000,
          "har": 2947, "isolet": 1559, "cifar10_resnet20": 10000, "cifar10_resnet56": 10000}
MODEL_SEEDS = {
    "inhouse": {d: ((0, 1, 2) if d in ("har", "isolet") else (0,)) for d in DATASETS},
    "torchonn": {"mnist": (0,), "fashionmnist": (1,), "radchar-small": (3,),
                "har": (0, 1, 2), "isolet": (0, 1, 2),
                "cifar10_resnet20": (0,), "cifar10_resnet56": (0,)},
}
TOLERANCE = 5e-12


class InputError(ValueError):
    """Incomplete, stale or inconsistent scientific input."""


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
    n: int
    checkpoint_n: int
    realizations: int


@dataclass
class FigureData:
    accuracy: dict[tuple[str, str, str, str], Estimate]
    gains: dict[tuple[str, str, str, int, str], Estimate]
    input_hashes: dict[str, str]
    analysis_manifest: dict
    raw_condition_count: int


def sha256(path: Path) -> str:
    if not path.is_file():
        raise InputError(f"Required file missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise InputError(f"Expected JSON object: {path}")
    return result


def read_rows(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or set(required) - set(fields):
                raise InputError(f"Missing/duplicate CSV fields in {path}")
            rows = list(reader)
    except OSError as exc:
        raise InputError(f"Cannot read CSV {path}: {exc}") from exc
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise InputError(f"Empty or malformed CSV: {path}")
    return rows


def number(value, name: str, low=-math.inf, high=math.inf) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Invalid {name}: {value!r}") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise InputError(f"Out-of-range/nonfinite {name}: {value!r}")
    return result


def integer(value, name: str, low=0, high=2**63-1) -> int:
    result = number(value, name, low, high)
    if not result.is_integer():
        raise InputError(f"Noninteger {name}: {value!r}")
    return int(result)


def close(actual, expected, name: str):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE):
        raise InputError(f"Inconsistent {name}: {actual:.15g} != {expected:.15g}")


def require_keys(mapping, expected, name: str):
    missing, extra = expected - set(mapping), set(mapping) - expected
    if missing or extra:
        raise InputError(f"{name}: missing={len(missing)} {sorted(missing)[:3]}, extra={len(extra)} {sorted(extra)[:3]}")


def noise_seeds(environment: str, dataset: str) -> tuple[int, ...]:
    if dataset in RESNET_DATASETS:
        return (0,) if environment == "clean" else (2026112901, 2026112902, 2026112903)
    return (-1,) if environment == "clean" else (0, 1, 2)


def estimate(values, simulator, environment, dataset) -> Estimate:
    return Estimate(statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0,
                    len(values), len(MODEL_SEEDS[simulator][dataset]), len(noise_seeds(environment, dataset)))


def bundle_relative(path: Path) -> str:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(BUNDLE.resolve()):
        raise InputError(f"Scientific input is outside the reproducible bundle: {path}")
    return resolved.relative_to(BUNDLE.resolve()).as_posix()


def pinned_file(path, expected, inputs):
    if not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
        raise InputError(f"Missing/stale scientific input hash: {path}")
    inputs[bundle_relative(path)] = expected


def load_data(analysis: Path = ROOT / "analysis") -> FigureData:
    """Validate complete full-test evidence, then reconstruct all shown moments."""
    analysis = Path(analysis).resolve()
    manifest_path = analysis / "analysis_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "passed" or manifest.get("all_conditions_complete") is not True:
        raise InputError("The full ResNet study is incomplete; no figures/table may be produced")
    for key, expected in {
        "total_resnet_conditions": 128, "newly_executed_conditions": 112,
        "reused_clean_conditions": 16, "new_mit_ntt_conditions": 96,
        "new_clean_conditions": 16, "combined_primary_summary_rows": 224,
        "combined_primary_paired_gain_rows": 168, "test_images_per_condition": 10000,
    }.items():
        if manifest.get(key) != expected:
            raise InputError(f"Analysis manifest {key} must be {expected}")
    for key in ("all_full_test_predictions_verified", "all_fixed_gain_draws_reconstructed",
                "original_calibration_reused", "negative_outcomes_retained",
                "gain_shapes_checked_against_archived_model_geometry",
                "official_test_batch_identity_verified", "compiled_manifest_and_cache_hashes_verified",
                "all_result_model_path_phase_weight_identities_verified"):
        if manifest.get(key) is not True:
            raise InputError(f"Required analysis gate did not pass: {key}")
    inputs = {bundle_relative(manifest_path): sha256(manifest_path)}
    pinned_file(ROOT / "protocol.json", manifest.get("protocol_sha256"), inputs)
    pinned_file(ROOT / "analyze_results.py", manifest.get("analyzer_sha256"), inputs)
    for relative, expected in manifest.get("input_sha256", {}).items():
        path = Path(relative)
        pinned_file(path if path.is_absolute() else BUNDLE / path, expected, inputs)
    if not manifest.get("input_sha256"):
        raise InputError("The analysis receipt has no input evidence hashes")
    output_hashes = manifest.get("output_sha256", {})
    for name in ("resnet_raw_results.csv", "combined_primary_summary.csv", "combined_primary_paired_gains.csv"):
        pinned_file(analysis / name, output_hashes.get(name), inputs)

    legacy_manifest_path = LEGACY / "combined_analysis_manifest.json"
    legacy_manifest = read_json(legacy_manifest_path)
    if (legacy_manifest.get("status") != "passed" or legacy_manifest.get("all_conditions_complete") is not True
            or legacy_manifest.get("total_conditions") != 1008):
        raise InputError("Archived five-workload study lacks its complete audit")
    inputs[bundle_relative(legacy_manifest_path)] = sha256(legacy_manifest_path)
    legacy_raw_path = LEGACY / "combined_raw_results.csv"
    pinned_file(legacy_raw_path, legacy_manifest.get("output_sha256", {}).get(legacy_raw_path.name), inputs)
    raw_fields = ("simulator", "environment", "dataset", "model_seed", "noise_seed", "mode", "accuracy", "correct", "test_n")
    old_rows = [r for r in read_rows(legacy_raw_path, raw_fields) if r["environment"] in ENVIRONMENTS]
    new_rows = read_rows(analysis / "resnet_raw_results.csv", raw_fields)
    if len(old_rows) != 576 or len(new_rows) != 128:
        raise InputError("Expected 576 archived primary records and 128 complete ResNet records")
    raw = {}
    for row in old_rows + new_rows:
        s, e, d, m = (row[k] for k in ("simulator", "environment", "dataset", "mode"))
        if s not in SIMULATORS or e not in ENVIRONMENTS or d not in DATASETS or m not in MODES:
            raise InputError(f"Unexpected raw condition: {(s,e,d,m)}")
        ms = integer(row["model_seed"], "model_seed")
        ns = integer(row["noise_seed"], "noise_seed", -1)
        key = (s, e, d, ms, ns, m)
        if key in raw: raise InputError(f"Duplicate raw condition: {key}")
        n = integer(row["test_n"], "test_n", 1)
        correct = integer(row["correct"], "correct", 0, n)
        if n != TEST_N[d]: raise InputError(f"Wrong full test size for {key}: {n}")
        accuracy = number(row["accuracy"], "accuracy", 0, 1)
        close(accuracy, correct/n, f"integer-count accuracy {key}")
        raw[key] = accuracy
    expected_raw = {(s,e,d,ms,ns,m) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS
                    for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e,d) for m in MODES}
    require_keys(raw, expected_raw, "704 raw records")
    if len(raw) != 704: raise InputError("The primary study must contain exactly 704 records")

    accuracy = {}
    for row in read_rows(analysis / "combined_primary_summary.csv",
                        ("simulator", "environment", "dataset", "mode", "mean_accuracy", "std_accuracy",
                         "n_replicates", "checkpoint_n", "perturbation_realizations_per_checkpoint")):
        key = tuple(row[k] for k in ("simulator", "environment", "dataset", "mode"))
        if key in accuracy: raise InputError(f"Duplicate summary: {key}")
        s,e,d,m = key
        if s not in SIMULATORS or e not in ENVIRONMENTS or d not in DATASETS or m not in MODES:
            raise InputError(f"Unexpected summary: {key}")
        observed = Estimate(number(row["mean_accuracy"], "mean", 0, 1),
                            number(row["std_accuracy"], "SD", 0, 1),
                            integer(row["n_replicates"], "n", 1, 9),
                            integer(row["checkpoint_n"], "checkpoint_n", 1, 3),
                            integer(row["perturbation_realizations_per_checkpoint"], "realizations", 1, 3))
        expected = estimate([raw[s,e,d,ms,ns,m] for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e,d)],s,e,d)
        close(observed.mean, expected.mean, f"summary mean {key}")
        close(observed.sd, expected.sd, f"sample SD {key}")
        if (observed.n, observed.checkpoint_n, observed.realizations) != (expected.n, expected.checkpoint_n, expected.realizations):
            raise InputError(f"Incorrect replication semantics: {key}")
        accuracy[key] = observed
    require_keys(accuracy, {(s,e,d,m) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for m in MODES}, "224 summaries")

    gains = {}
    for row in read_rows(analysis / "combined_primary_paired_gains.csv",
                        ("simulator", "environment", "dataset", "q", "gain_mode", "lhs_mode", "rhs_mode",
                         "mean_gain", "std_gain", "n_replicates", "checkpoint_n", "perturbation_realizations_per_checkpoint")):
        s,e,d,g = (row[k] for k in ("simulator", "environment", "dataset", "gain_mode"))
        q = integer(row["q"], "q", 3, 4)
        key = (s,e,d,q,g)
        if key in gains: raise InputError(f"Duplicate paired gain: {key}")
        if s not in SIMULATORS or e not in ENVIRONMENTS or d not in DATASETS or g not in GAIN_MODES:
            raise InputError(f"Unexpected paired gain: {key}")
        lhs = "fixed_direct_q6" if g == "headroom6" else f"fixed_{g}_q{q}"
        rhs = f"fixed_direct_q{q}"
        if (row["lhs_mode"],row["rhs_mode"]) != (lhs,rhs):
            raise InputError(f"Wrong paired contrast: {key}")
        observed = Estimate(number(row["mean_gain"], "mean gain", -1, 1),
                            number(row["std_gain"], "gain SD", 0, 2),
                            integer(row["n_replicates"], "paired n", 1, 9),
                            integer(row["checkpoint_n"], "checkpoint_n", 1, 3),
                            integer(row["perturbation_realizations_per_checkpoint"], "realizations", 1, 3))
        expected = estimate([raw[s,e,d,ms,ns,lhs]-raw[s,e,d,ms,ns,rhs]
                             for ms in MODEL_SEEDS[s][d] for ns in noise_seeds(e,d)],s,e,d)
        close(observed.mean, expected.mean, f"paired mean {key}")
        close(observed.sd, expected.sd, f"paired sample SD {key}")
        close(observed.mean, accuracy[s,e,d,lhs].mean-accuracy[s,e,d,rhs].mean, f"paired vs mean difference {key}")
        if (observed.n, observed.checkpoint_n, observed.realizations) != (expected.n, expected.checkpoint_n, expected.realizations):
            raise InputError(f"Wrong paired replication semantics: {key}")
        gains[key] = observed
    require_keys(gains, {(s,e,d,q,g) for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for q in (3,4) for g in GAIN_MODES}, "168 paired gains")
    return FigureData(accuracy, gains, inputs, manifest, len(raw))


def configure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.1,
        "axes.titlesize": 8.0, "axes.labelsize": 8.3,
        "xtick.labelsize": 7.1, "ytick.labelsize": 7.5, "legend.fontsize": 7.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    return plt


def save_figure(fig, base: Path, dpi: int) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = base.with_suffix(".pdf"), base.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=.035,
                metadata={"Creator": "Verified seven-workload figure generator", "CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=.035)
    return [pdf,png]


def panel_title(simulator, environment, index):
    return f"({chr(97+index)}) {SIMULATOR_LABEL[simulator]} · {ENVIRONMENT_LABEL[environment]}"


def sensitivity_figure(data: FigureData, out: Path, dpi: int) -> list[Path]:
    plt = configure_style()
    import numpy as np
    fig, axes = plt.subplots(2,2,figsize=(7.6,4.85),sharey=True)
    all_points=[data.accuracy[s,e,d,f"fixed_direct_q{q}"] for s in SIMULATORS
                for e in ENVIRONMENTS for d in DATASETS for q in (3,4,5,6)]
    ymin=min(0.,*(100*(v.mean-v.sd) for v in all_points))-1.5
    ymax=max(100.,*(100*(v.mean+v.sd) for v in all_points))+1.5
    styles = {
        "mnist": ("#007CB9","o","-"), "fashionmnist": ("#D76800","s","-"),
        "radchar-small": ("#00A581","^","-"), "har": ("#CF78AC","D","-"),
        "isolet": ("#6053A7","v","-"), "cifar10_resnet20": ("#252525","P","--"),
        "cifar10_resnet56": ("#BA8B00","X","--"),
    }
    for row,s in enumerate(PLOT_SIMULATORS):
        for col,e in enumerate(ENVIRONMENTS):
            ax=axes[row,col]
            for d in DATASETS:
                points=[data.accuracy[s,e,d,f"fixed_direct_q{q}"] for q in (3,4,5,6)]
                color,marker,linestyle=styles[d]
                ax.errorbar((3,4,5,6),[v.mean*100 for v in points],
                    yerr=None if points[0].n==1 else [v.sd*100 for v in points],
                    color=color,marker=marker,linestyle=linestyle,linewidth=1.25,
                    markersize=4.0,markeredgewidth=.7,capsize=1.6,
                    elinewidth=.65,capthick=.65,label=DATASET_LABEL[d],zorder=3)
            ax.set_title(panel_title(s,e,row*2+col),loc="left",pad=6)
            ax.set_xlim(2.86,6.14);ax.set_ylim(ymin,ymax)
            ax.set_xticks((3,4,5,6));ax.set_yticks(np.arange(0,101,20))
            ax.grid(axis="y",color="#DCE1E6",linewidth=.5);ax.set_axisbelow(True)
            if col==0:ax.set_ylabel("Test accuracy (%)")
            if row==1:ax.set_xlabel("Input/output precision q (bits)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False,
        bbox_to_anchor=(.53,.998),columnspacing=1.1,handlelength=1.6,fontsize=7.2)
    fig.subplots_adjust(left=.078,right=.989,bottom=.10,top=.845,wspace=.18,hspace=.34)
    paths=save_figure(fig,out/"fig/sensitivity/fixed_adc_direct_sensitivity",dpi)
    plt.close(fig)
    return paths


def recovery_figure(data: FigureData, out: Path, dpi: int, q: int) -> list[Path]:
    plt=configure_style()
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(7.6,4.95),sharey=True)
    points=[data.gains[s,e,d,q,g] for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS for g in GAIN_MODES]
    low=min(0.,*(100*(v.mean-v.sd) for v in points))
    high=max(0.,*(100*(v.mean+v.sd) for v in points))
    padding=max(.45,.075*(high-low))
    x,width=np.arange(len(DATASETS)),.235
    styles=(("headroom6",-width,"#A7ADB4","..","Direct q=6 headroom"),
            ("sx2",0,"#1689B8","//",f"2-pass gain (q={q})"),
            ("sx3",width,"#EEB23A","\\\\",f"3-pass gain (q={q})"))
    for row,s in enumerate(PLOT_SIMULATORS):
        for col,e in enumerate(ENVIRONMENTS):
            ax=axes[row,col]
            for g,offset,color,hatch,label in styles:
                values=[data.gains[s,e,d,q,g] for d in DATASETS]
                ax.bar(x+offset,[v.mean*100 for v in values],width,color=color,
                       edgecolor="#25313B",linewidth=.45,hatch=hatch,label=label)
                replicated=[i for i,v in enumerate(values) if v.n>1]
                if replicated:
                    ax.errorbar(x[replicated]+offset,[values[i].mean*100 for i in replicated],
                        yerr=[values[i].sd*100 for i in replicated],fmt="none",
                        ecolor="#25313B",capsize=1.2,elinewidth=.6,capthick=.6,zorder=4)
            ax.axhline(0,color="#29323A",linewidth=.7)
            ax.set_title(panel_title(s,e,row*2+col),loc="left",pad=6)
            ax.set_ylim(low-padding,high+padding);ax.set_xlim(-.55,len(DATASETS)-.45)
            ax.set_xticks(x);ax.set_xticklabels([TICK_LABEL[d] for d in DATASETS],fontsize=6.8)
            ax.tick_params(axis="x",length=0,pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y",color="#DCE1E6",linewidth=.5);ax.set_axisbelow(True)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,
               bbox_to_anchor=(.54,.997),columnspacing=1.6,handlelength=1.8)
    fig.supylabel(f"Change from Direct q={q} (percentage points)",x=.012,fontsize=8.3)
    fig.subplots_adjust(left=.078,right=.989,bottom=.105,top=.885,wspace=.18,hspace=.45)
    name="fixed_adc_five_app_recovery" if q==4 else "fixed_adc_q3_stress_recovery"
    paths=save_figure(fig,out/"fig/recovery"/name,dpi)
    plt.close(fig)
    return paths


def write_csv(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return path


def write_plot_points(data: FigureData, analysis: Path, out: Path) -> list[Path]:
    accuracy_source=analysis/"combined_primary_summary.csv"
    gain_source=analysis/"combined_primary_paired_gains.csv"
    points=[]
    for s in PLOT_SIMULATORS:
        for e in ENVIRONMENTS:
            for d in DATASETS:
                for q in (3,4,5,6):
                    v=data.accuracy[s,e,d,f"fixed_direct_q{q}"]
                    points.append(dict(simulator=s,environment=e,dataset=d,label=DATASET_LABEL[d],q=q,
                        mode=f"fixed_direct_q{q}",mean_accuracy=v.mean,mean_accuracy_percent=100*v.mean,
                        sample_sd=v.sd if v.n>1 else "",sample_sd_percent=100*v.sd if v.n>1 else "",
                        n_replicates=v.n,checkpoint_n=v.checkpoint_n,
                        perturbation_realizations_per_checkpoint=v.realizations,test_n=TEST_N[d],
                        source_csv=accuracy_source.relative_to(BUNDLE).as_posix(),
                        source_sha256=data.input_hashes[bundle_relative(accuracy_source)]))
    if len(points)!=112:raise InputError("Figure 2 must contain112 Direct points")
    files=[write_csv(out/"fig/sensitivity/fig2_direct_accuracy_points.csv",points)]
    for q in (4,3):
        points=[]
        for s in PLOT_SIMULATORS:
            for e in ENVIRONMENTS:
                for d in DATASETS:
                    for g in GAIN_MODES:
                        v=data.gains[s,e,d,q,g]
                        points.append(dict(simulator=s,environment=e,dataset=d,label=DATASET_LABEL[d],
                            q=q,gain_mode=g,mean_gain=v.mean,mean_gain_pp=100*v.mean,
                            sample_sd=v.sd if v.n>1 else "",sample_sd_pp=100*v.sd if v.n>1 else "",
                            n_replicates=v.n,checkpoint_n=v.checkpoint_n,
                            perturbation_realizations_per_checkpoint=v.realizations,test_n=TEST_N[d],
                            source_csv=gain_source.relative_to(BUNDLE).as_posix(),
                            source_sha256=data.input_hashes[bundle_relative(gain_source)]))
        if len(points)!=84:raise InputError("Each recovery figure must contain84 paired points")
        name="fig3_recovery_points.csv" if q==4 else "appendix_q3_recovery_points.csv"
        files.append(write_csv(out/"fig/recovery"/name,points))
    return files


def tex_estimate(value: Estimate, signed=False):
    mean=format(100*value.mean,"+.2f" if signed else ".2f")
    return "$"+mean+(r" \pm "+f"{100*value.sd:.2f}" if value.n>1 else "")+"$"


def build_table(data: FigureData, out: Path) -> list[Path]:
    folder=out/"tables";folder.mkdir(parents=True,exist_ok=True)
    lines=[
        r"\begin{table*}[!t]",r"  \centering",
        r"  \caption{Fixed-range test accuracy (\%) and paired two-pass gain (percentage points)",
        r"  for all seven workloads. Values are means $\pm$ sample SD over $n$ specified",
        r"  checkpoint/error-realization combinations; $n=1$ is a point estimate.",
        r"  Gain SDs use matched differences. Clean HAR/ISOLET use three checkpoints;",
        r"  their MIT/NTT entries use three checkpoints times three static-gain realizations,",
        r"  not nine independently trained networks. All other workloads, including each",
        r"  CIFAR-10 ResNet, use one checkpoint and three static-gain realizations when perturbed.",
        r"  Each ResNet condition uses all 10,000 test images. The same weight settings,",
        r"  fixed ADC ranges and gain realization are shared across compared modes.",
        r"  The MIT/NTT condition is an intensity-derived static amplitude-error proxy.}",
        r"  \label{tab:fixed_adc_accuracy}",r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",r"  \renewcommand{\arraystretch}{1.06}",
        r"  \begin{tabular}{lrccccc}",r"    \hline",
        r"    Workload & $n$ & Direct $q=4$ & 2-pass $q=4$ & Paired gain & Direct $q=5$ & Direct $q=6$ \\",
        r"    \hline",
    ]
    rows=[]
    for s in SIMULATORS:
        for e in ENVIRONMENTS:
            label=f"{SIMULATOR_LABEL[s]}: {ENVIRONMENT_LABEL[e]}"
            if e=="mit_ntt":label+=" static amplitude error"
            lines.append(r"    \multicolumn{7}{l}{\textbf{"+label+r"}} \\")
            for d in DATASETS:
                values=(data.accuracy[s,e,d,"fixed_direct_q4"],data.accuracy[s,e,d,"fixed_sx2_q4"],
                        data.gains[s,e,d,4,"sx2"],data.accuracy[s,e,d,"fixed_direct_q5"],data.accuracy[s,e,d,"fixed_direct_q6"])
                v=values[0]
                lines.append("    "+DATASET_LABEL[d]+f" & {v.n} & "+" & ".join(tex_estimate(x,signed=(i==2)) for i,x in enumerate(values))+r" \\")
                row=dict(simulator=s,environment=e,dataset=d,n=v.n,checkpoint_count=v.checkpoint_n,
                         realizations_per_checkpoint=v.realizations,test_n=TEST_N[d])
                for name,x in zip(("direct_q4","sx2_q4","gain_q4","direct_q5","direct_q6"),values):
                    unit="pp" if name=="gain_q4" else "pct"
                    row[f"{name}_mean_{unit}"]=100*x.mean
                    row[f"{name}_sample_sd_{unit}"]=100*x.sd if x.n>1 else ""
                rows.append(row)
            lines.append(r"    \hline")
    lines += [r"  \end{tabular}",r"\end{table*}",""]
    if len(rows)!=28:raise InputError("Table II must contain28 workload/scenario rows")
    tex=folder/"fixed_adc_noise_table.tex";tex.write_text("\n".join(lines),encoding="utf-8")
    return [tex,write_csv(folder/"fixed_adc_noise_table.csv",rows)]


def build_caption_fragment(out: Path) -> Path:
    path=out/"combined_figure_fragments.tex"
    content=r"""% Generated complete-study fragments; replace original blocks without duplicate labels.
\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/sensitivity/fixed_adc_direct_sensitivity.pdf}
  \caption{Direct inference with fixed ADC ranges for seven workloads, including
  CIFAR-10 ResNet-20 and ResNet-56. Columns show clean and MIT/NTT static
  amplitude-error conditions; the top row (a,b) shows the TorchONN-compatible
  effective-matrix path, and the bottom row (c,d) shows the in-house MZI path.
  All curves include input/output precision $q=3$--$6$.
  Native MZI phases and materialized effective weights retain their respective
  six-bit settings. Static measurement-derived gains are applied before each
  ADC and remain fixed across inputs, bit widths and residual passes.
  ResNet results use all 10,000 test images per condition and one pretrained
  checkpoint per architecture. Error bars show sample SD over the combinations
  counted in Table~\ref{tab:fixed_adc_accuracy}; $n=1$ is a point estimate.
  The two paths have different optical/readout mappings; identical physical
  error strength between paths is not assumed.}
  \label{fig:fixed_qw_sensitivity}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/recovery/fixed_adc_five_app_recovery.pdf}
  \caption{Primary $q=4$ recovery for all seven workloads under the same
  four simulator/scenario combinations, with the TorchONN-compatible path in
  (a,b) and the in-house MZI path in (c,d). Bars show Direct $q=6$ minus Direct
  $q=4$ (headroom reference), two-pass minus Direct $q=4$, and three-pass minus
  Direct $q=4$. ResNet-20/56 use CIFAR-10. Error bars show sample SDs of paired
  differences within the same checkpoint and static-gain realization; clean
  single-checkpoint entries have no SD bar. Negative gains are retained.
  Direct $q=6$ is a reference, not an assumed nonnegative upper bound.
  The MIT/NTT condition is a measurement-informed static-error sensitivity
  model with frozen ADC ranges, not a calibrated reproduction of source hardware.}
  \label{fig:aligned_recovery}
\end{figure*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/recovery/fixed_adc_q3_stress_recovery.pdf}
  \caption{Declared $q=3$ stress evaluation for the same seven workloads and
  four simulator/scenario combinations. Bars show Direct $q=6$ headroom and
  two-/three-pass gains relative to Direct $q=3$. ResNet-20/56 use CIFAR-10.
  Error bars are matched sample SDs; all negative outcomes are retained.
  The ordinate is shared within this figure and may differ from the primary
  $q=4$ figure.}
  \label{fig:empirical_q3_stress}
\end{figure*}
"""
    path.write_text(content,encoding="utf-8")
    return path


def numeric_summary(data: FigureData) -> dict:
    """Descriptive quantities for prose; condition means are not pooled accuracy."""
    groups=[]
    for s in SIMULATORS:
        for e in ENVIRONMENTS:
            for cohort,datasets in (("all_seven",DATASETS),("legacy_five",LEGACY_DATASETS),("resnet_two",RESNET_DATASETS)):
                for q in (3,4):
                    for g in ("sx2","sx3"):
                        values=[data.gains[s,e,d,q,g].mean*100 for d in datasets]
                        tol_pp=100*TOLERANCE
                        groups.append(dict(simulator=s,environment=e,cohort=cohort,q=q,gain_mode=g,
                            workloads=len(values),positive=sum(v>tol_pp for v in values),
                            zero=sum(abs(v)<=tol_pp for v in values),negative=sum(v<-tol_pp for v in values),
                            min_gain_pp=min(values),max_gain_pp=max(values),unweighted_mean_gain_pp=statistics.fmean(values)))
    comparisons=[]
    for s in SIMULATORS:
        for e in ENVIRONMENTS:
            for d in DATASETS:
                comparisons.append(dict(simulator=s,environment=e,dataset=d,
                    sx2_q4_minus_direct_q5_pp=100*(data.accuracy[s,e,d,"fixed_sx2_q4"].mean-data.accuracy[s,e,d,"fixed_direct_q5"].mean)))
    return dict(status="complete",primary_raw_conditions=704,table_rows=28,
        aggregation_note="Descriptive equal-workload summaries; not pooled accuracy or a significance test.",
        paired_gain_groups=groups,two_pass_q4_vs_direct_q5=comparisons)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,default=ROOT/"analysis")
    parser.add_argument("--out-root",type=Path,default=ROOT/"manuscript")
    parser.add_argument("--dpi",type=int,default=300)
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args(argv)
    if args.dpi<72:parser.error("--dpi must be at least72")
    try:
        analysis=args.analysis.resolve();out=args.out_root.resolve()
        data=load_data(analysis)
        if args.validate_only:
            print(json.dumps(dict(status="passed",raw_conditions=data.raw_condition_count,
                summary_rows=len(data.accuracy),paired_gain_rows=len(data.gains),outputs_written=False)))
            return 0
        out.mkdir(parents=True,exist_ok=True)
        outputs=sensitivity_figure(data,out,args.dpi)
        outputs+=recovery_figure(data,out,args.dpi,4)
        outputs+=recovery_figure(data,out,args.dpi,3)
        outputs+=write_plot_points(data,analysis,out)
        outputs+=build_table(data,out)
        outputs.append(build_caption_fragment(out))
        summary_path=out/"figure_numeric_summary.json"
        summary_path.write_text(json.dumps(numeric_summary(data),indent=2)+"\n",encoding="utf-8")
        outputs.append(summary_path)
        receipt=dict(status="complete",all_conditions_complete=True,source_conditions=704,
            legacy_primary_conditions=576,resnet_source_conditions=128,newly_executed_resnet_conditions=112,
            reused_clean_resnet_conditions=16,summary_rows=224,paired_gain_rows=168,table_rows=28,
            generator_sha256=sha256(Path(__file__).resolve()),inputs=data.input_hashes,
            fig2_points_rows=112,fig3_points_rows=84,appendix_q3_points_rows=84,
            layout="2 rows (TorchONN-compatible/in-house MZI) x 2 columns (clean/MIT-NTT)",
            figure_row_order=list(PLOT_SIMULATORS),
            resnet_coverage="Both CIFAR-10 ResNets; clean and3static-error realizations; Directq3-6 and2/3passes atq3/4; all10000testimages.",
            uncertainty="Sample SD across specified checkpoint/error realizations; paired SD from matched contrasts; n1point estimates.",
            output_units="Accuracy percent and gain percentage points; source data fractions",
            negative_outcomes_retained=True,
            outputs=[dict(path=p.relative_to(out).as_posix(),sha256=sha256(p),bytes=p.stat().st_size) for p in outputs])
        receipt_path=out/"combined_figure_manifest.json"
        receipt_path.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(dict(status="complete",source_conditions=704,table_rows=28,
            outputs=[p.relative_to(out).as_posix() for p in outputs]+[receipt_path.name]),indent=2))
        return 0
    except (InputError,OSError,ImportError,ValueError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
