#!/usr/bin/env python3
"""Audit and combine the complete native and recovered empirical-error studies.

This program runs no inference. It checks stored, full-test predictions and
their provenance before computing descriptive summaries and paired gains.
Partial output is allowed for monitoring, but --require-complete writes
nothing unless all 504 native and 504 prior conditions pass their gates.

CSV accuracies, gains and sample SDs are fractions, not percentages. Model
seed IDs are preserved; the two simulator paths do not use the same legacy
checkpoint seeds. Negative outcomes are retained without exception.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np

import audit_prior_torchonn as prior_audit_module


ROOT = Path(__file__).resolve().parent
DATASETS = ("mnist", "fashionmnist", "radchar-small", "har", "isolet")
ENVIRONMENTS = ("clean", "stanford", "mit_ntt")
MODES = dict(prior_audit_module.MODES)
NATIVE_SPECS = {
    "mnist": ((0,), 10000, 10, (392, 32, 32), 10),
    "fashionmnist": ((0,), 10000, 10, (392, 32, 32), 10),
    "radchar-small": ((0,), 10000, 5, (392, 32, 32), 10),
    "har": ((0, 1, 2), 2947, 6, (32, 32, 32), 10),
    "isolet": ((0, 1, 2), 1559, 26, (32, 32, 32), 32),
}
MODEL_SEEDS = {
    "inhouse": {d: spec[0] for d, spec in NATIVE_SPECS.items()},
    "torchonn": {d: tuple(spec[0]) for d, spec in prior_audit_module.SPECS.items()},
}
POOL_FILES = {
    "stanford": "noise_sources/stanford/residual_complex_fraction.npy",
    "mit_ntt": "noise_sources/mit_ntt/diagonal_amplitude_retention.npy",
}
POOL_HASHES = {
    "stanford": "5e19cc236540ffc4c3d4152265510ac3d66d77e5b5a16c835d1ab3aae4504c5e",
    "mit_ntt": "954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0",
}
RUN_SOURCES = (
    "native_model.py", "native_backend.py", "native_ops.c", "inputs.py", "run_empirical.py",
    "native/native_mzi.c", "native/native_reference.py", "native/onn_snapshot.c",
)
RAW_FIELDS = (
    "simulator", "environment", "dataset", "model_seed", "noise_seed", "mode",
    "qx", "qw", "qy", "sx", "test_n", "correct", "accuracy", "checkpoint_sha256",
    "source_residual_sha256", "result_file", "result_sha256", "prediction_file", "prediction_sha256",
)
SUMMARY_FIELDS = (
    "simulator", "environment", "dataset", "mode", "mean_accuracy", "std_accuracy",
    "n_replicates", "checkpoint_n", "perturbation_realizations_per_checkpoint",
)
GAIN_FIELDS = (
    "simulator", "environment", "dataset", "q", "gain_mode", "lhs_mode", "rhs_mode",
    "mean_gain", "std_gain", "n_replicates", "checkpoint_n", "perturbation_realizations_per_checkpoint",
)
LAYER_FIELDS = (
    "simulator", "environment", "dataset", "model_seed", "noise_seed", "mode", "layer",
    "qy", "sx", "test_n", "ports", "scalar_components_per_port", "adc_full_scale",
    "values", "expected_values", "clipped", "clip_rate", "zero_input_passes", "vector_passes",
    "clean_signal_sq", "analog_error_sq", "adc_error_sq", "total_error_sq", "adc_sqnr_db",
)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return prior_audit_module.digest(path)


def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes(order="C")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative(path, base):
    return os.path.relpath(Path(path).resolve(), Path(base).resolve())


def close(actual, expected, name, atol=1e-12):
    check(math.isfinite(float(actual)) and math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=atol),
          f"Inconsistent {name}: {actual!r} versus {expected!r}")


def noise_seeds(environment):
    return (-1,) if environment == "clean" else (0, 1, 2)


def condition_key(row):
    return (row["dataset"], int(row["model_seed"]), row["environment"], int(row["noise_seed"]), row["mode"])


def expected_keys(simulator):
    return {(d, ms, e, ns, mode) for d in DATASETS for ms in MODEL_SEEDS[simulator][d]
            for e in ENVIRONMENTS for ns in noise_seeds(e) for mode in MODES}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, rows, fields):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def verify_source_package():
    folder = ROOT / "noise_sources"
    manifest_path = folder / "source_manifest.json"
    manifest = read_json(manifest_path)
    seen = set()
    for item in manifest["files"]:
        path = (folder / item["path"]).resolve()
        check(path.is_relative_to(folder.resolve()) and item["path"] not in seen, "Unsafe/duplicate source manifest path")
        seen.add(item["path"])
        check(path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"],
              f"Measured-source package changed: {item['path']}")
    check(len(seen) >= 20, "Incomplete measured-source provenance package")
    raw_hashes = {}
    for environment, name in POOL_FILES.items():
        path = ROOT / name
        check(sha256(path) == POOL_HASHES[environment], f"Pinned {environment} pool changed")
        pool = np.load(path, allow_pickle=False)
        expected_shape = (4004,) if environment == "stanford" else (15000,)
        expected_dtype = np.complex128 if environment == "stanford" else np.float64
        check(pool.shape == expected_shape and pool.dtype == expected_dtype and np.isfinite(pool).all(),
              f"Invalid {environment} pool schema")
        raw_hashes[environment] = array_sha256(pool)
    pool = np.load(ROOT / POOL_FILES["stanford"], allow_pickle=False)
    check(np.array_equal(pool.real, np.load(folder / "stanford/residual_real_fraction.npy", allow_pickle=False)),
          "Native complex source does not preserve the prior real projection")
    return {"file": str(manifest_path), "sha256": sha256(manifest_path), "verified_files": len(seen)}, raw_hashes


def verify_validation(validation_path):
    validation = read_json(validation_path)
    check(validation.get("status") == "passed", "Native independent validation did not pass")
    for name, digest in validation["source_hashes"].items():
        check(sha256(ROOT / name) == digest, f"Native numerical validation is stale: {name}")
    check(validation["validation_source_sha256"] == sha256(ROOT / "validate_empirical.py"),
          "Independent validation implementation changed since its receipt")
    check(validation["source_pools"] == POOL_HASHES, "Native validation used different source pools")
    return validation


def verify_inputs():
    manifest_path = ROOT / "data/input_manifest.json"
    manifest = read_json(manifest_path)
    labels, data_hashes, checkpoints = {}, {}, {}
    for dataset, spec in NATIVE_SPECS.items():
        entry = manifest["datasets"][dataset]
        path = ROOT / "data" / (dataset + ".npz")
        digest = sha256(path)
        check(digest == entry["prepared_file_sha256"], f"Prepared {dataset} input archive changed")
        with np.load(path, allow_pickle=False) as arrays:
            x, y = arrays["test_x"], arrays["test_y"]
            check(x.shape == (spec[1], spec[3][0] * 2) and y.shape == (spec[1],), "Full native test input shape changed")
            check(x.dtype == np.float32 and y.dtype == np.int64 and np.isfinite(x).all(), "Native input dtype/finiteness changed")
            check(array_sha256(x) == entry["native_test_array_sha256"] and array_sha256(y) == entry["labels_sha256"],
                  f"Prepared {dataset} arrays changed")
            check(np.all((y >= 0) & (y < spec[2])), "Invalid native test labels")
            labels[dataset] = y.copy()
        data_hashes[dataset] = digest
    for entry in manifest["checkpoints"]:
        k = entry["dataset"], entry["model_seed"]
        check(k not in checkpoints and sha256(ROOT / entry["path"]) == entry["sha256"], "Native checkpoint provenance mismatch")
        checkpoints[k] = entry["sha256"]
    check(set(checkpoints) == {(d, s) for d, spec in NATIVE_SPECS.items() for s in spec[0]}, "Wrong native checkpoint set")
    range_path = ROOT / "assets/frozen_ranges.json"
    range_document = read_json(range_path)
    ranges = {(r["dataset"], r["model_seed"]): tuple(float(v) for v in np.asarray(r["ranges"], dtype=np.float32))
              for r in range_document["records"]}
    check(set(ranges) == set(checkpoints) and all(len(r) == 3 and min(r) > 0 for r in ranges.values()),
          "Invalid native frozen-range set")
    return manifest, labels, data_hashes, checkpoints, ranges


def check_cache(dataset, seed, checkpoints, sources, output):
    spec = NATIVE_SPECS[dataset]
    stem = f"{dataset}_{checkpoints[dataset, seed][:16]}_phase6"
    metadata_path, cache_path = (ROOT / "compiled" / (stem + suffix) for suffix in (".json", ".npz"))
    metadata = read_json(metadata_path)
    expected = dict(checkpoint_sha256=checkpoints[dataset, seed], phase_bits=6,
                    original_c_sha256=sources["native/onn_snapshot.c"],
                    mesh_adapter_sha256=sources["native/native_mzi.c"],
                    widths=list(spec[3]), output_dim=spec[4])
    check(metadata["contract"] == expected and sha256(cache_path) == metadata["cache_sha256"],
          f"Stale cached native transfer: {dataset}, seed{seed}")
    with np.load(cache_path, allow_pickle=False) as arrays:
        check(set(arrays.files) == {"matrix0", "matrix1", "matrix2"}, "Unexpected native transfer array keys")
        for layer, width in enumerate(spec[3]):
            a = arrays[f"matrix{layer}"]
            check(a.shape == (width, width) and a.dtype == np.complex64 and np.isfinite(a).all(), "Invalid native transfer array")
    return dict(dataset=dataset, model_seed=seed, manifest_file=relative(metadata_path, output),
                manifest_sha256=sha256(metadata_path), cache_file=relative(cache_path, output), cache_sha256=sha256(cache_path))


def verify_bank(bank, environment, raw_pool_hash):
    if environment == "clean":
        check(bank == {"environment": "clean"}, "Clean condition contains a perturbation bank")
        return
    check(bank["environment"] == environment and bank["source_array_sha256"] == raw_pool_hash[environment],
          "Noise-bank source or environment differs")
    check(bank["source_dtype"] == ("complex128" if environment == "stanford" else "float64")
          and bank["target_dtype"] == ("complex64" if environment == "stanford" else "float32"), "Noise-bank dtype differs")
    expected = ({f"layer{layer}_pass{p}" for layer in range(3) for p in range(3)} if environment == "stanford"
                else {f"layer{layer}" for layer in range(3)})
    hashes = bank["sampled_array_sha256"]
    check(set(hashes) == expected and all(isinstance(h, str) and len(h) == 64 for h in hashes.values()),
          "Missing pre-generated full-port/three-pass bank fingerprints")


def layer_rows(row, simulator):
    dataset, _, _, _, mode = condition_key(row)
    q, passes = MODES[mode]
    n, classes = NATIVE_SPECS[dataset][1:3]
    widths = NATIVE_SPECS[dataset][3] if simulator == "inhouse" else (256, classes)
    components = 2 if simulator == "inhouse" else 1
    check(len(row["layer_stats"]) == len(widths), "Incorrect recorded layer count")
    result = []
    for layer, (stat, width) in enumerate(zip(row["layer_stats"], widths)):
        expected = n * width * components * passes
        check(stat["values"] == expected and 0 <= stat["clipped"] <= expected, "Incorrect full-port scalar ADC count")
        close(stat["clip_rate"], stat["clipped"] / expected, "ADC clipping fraction")
        for name in ("clean_signal_sq", "analog_error_sq", "adc_error_sq", "total_error_sq"):
            check(math.isfinite(stat[name]) and stat[name] >= 0, "Invalid analog/ADC energy statistic")
        check(0 <= stat["zero_input_passes"] <= n * passes, "Invalid scheduled zero-input pass count")
        full_scale = row[f"adc_range_l{layer + 1}"]
        sqnr = (10 * math.log10(stat["clean_signal_sq"] / stat["adc_error_sq"])
                if stat["clean_signal_sq"] > 0 and stat["adc_error_sq"] > 0 else None)
        if simulator == "inhouse":
            check(stat["vector_passes"] == n * passes and stat["layer"] == layer and stat["ports"] == width,
                  "A native residual pass/port was omitted")
            check(stat["full_scale"] == full_scale, "Native ADC statistics use a different range")
            if sqnr is None:
                check(stat["adc_sqnr_db"] is None, "Unexpected finite native SQNR")
            else:
                close(stat["adc_sqnr_db"], sqnr, "Native SQNR")
        if row["environment"] == "clean":
            check(stat["analog_error_sq"] == 0, "Clean condition contains analog error")
            close(stat["total_error_sq"], stat["adc_error_sq"], "Clean total/ADC error", atol=1e-7)
        result.append(dict(simulator=simulator, **{k: row[k] for k in ("environment", "dataset", "model_seed", "noise_seed", "mode")},
                           layer=layer, qy=q, sx=passes, test_n=n, ports=width, scalar_components_per_port=components,
                           adc_full_scale=full_scale, expected_values=expected, vector_passes=n * passes,
                           **{k: stat[k] for k in ("values", "clipped", "clip_rate", "zero_input_passes", "clean_signal_sq",
                                                    "analog_error_sq", "adc_error_sq", "total_error_sq")}, adc_sqnr_db=sqnr))
    return result


def raw_row(row, simulator, result_file, prediction_file, output):
    selected = {k: row[k] for k in RAW_FIELDS if k in row}
    selected.update(simulator=simulator, result_file=relative(result_file, output), result_sha256=sha256(result_file),
                    prediction_file=relative(prediction_file, output), prediction_sha256=sha256(prediction_file))
    return selected


def load_prior(prior, receipt_path, archive, output):
    receipt = read_json(receipt_path)
    check(receipt.get("status") == "passed" and receipt.get("recovered_zip_sha256") == prior_audit_module.ZIP_SHA256,
          "The recovered prior bundle lacks its pinned-archive audit receipt")
    current = prior_audit_module.audit(prior, archive)
    for key in ("audit_source_sha256", "verified_conditions", "all_ordered_predictions_verified", "conditions",
                "packaged_test_data", "checkpoints", "source_pools"):
        check(current[key] == receipt[key], f"Prior audit receipt is stale: {key}")
    # The original audit verified the source ZIP; extracted files are fully
    # re-audited here even when the ZIP is not present in a portable package.
    current["recovered_zip_sha256"] = receipt["recovered_zip_sha256"]
    rows, layers = [], []
    for item in current["conditions"]:
        result_file, prediction_file = prior / item["result_file"], prior / item["prediction_file"]
        row = read_json(result_file)
        rows.append(raw_row(row, "torchonn", result_file, prediction_file, output))
        layers.extend(layer_rows(row, "torchonn"))
    check({condition_key(r) for r in rows} == expected_keys("torchonn") and len(rows) == 504, "Prior expected key set differs")
    return rows, layers, current


def load_native(folders, validation_path, raw_pool_hash, output):
    input_manifest, labels, data_hashes, checkpoints, ranges = verify_inputs()
    sources = {name: sha256(ROOT / name) for name in RUN_SOURCES}
    protocol_hash = sha256(ROOT / "protocol.json")
    range_hash = sha256(ROOT / "assets/frozen_ranges.json")
    validation_hash = sha256(validation_path)
    input_hash = sha256(ROOT / "data/input_manifest.json")
    rows, layers, sweeps, cache_receipts = [], [], [], []
    checked_caches, seen, banks = set(), set(), {}
    complete_sweeps = True
    for folder in folders:
        folder = folder.resolve()
        config_path, status_path = folder / "configuration.json", folder / "run_status.json"
        if not config_path.is_file():
            check(not folder.exists() or not any(folder.glob("conditions/*.json")), "Native conditions lack a configuration")
            complete_sweeps = False
            sweeps.append(dict(folder=relative(folder, output), status="not_started", conditions=0))
            continue
        config = read_json(config_path)
        check(config["full_test"] is True and config["test_limit"] == 0, f"Partial correctness fixture cannot enter analysis: {folder}")
        check(config["protocol_sha256"] == protocol_hash and config["source_hashes"] == sources,
              f"Native execution source/protocol changed: {folder}")
        check(config["validation_sha256"] == validation_hash and config["frozen_ranges_sha256"] == range_hash
              and config["input_manifest_sha256"] == input_hash, "Native validated input/range contract changed")
        check(config["native_c_phase_bits"] == 6 and config["range_recalibration_under_noise"] is False
              and config["fixed_full_port_ADC_before_BFP_alignment"] is True and config["zero_residual_passes_skipped"] is False,
              "Native inference protocol flags differ")
        check(set(config["datasets"]) <= set(DATASETS) and set(config["environments"]) <= set(ENVIRONMENTS)
              and set(config["noise_seeds"]) <= {0, 1, 2}, "Native selected sweep is outside the protocol")
        modes = set()
        for condition in config["conditions"]:
            mode = condition["mode"]
            check(mode in MODES, "Unknown selected native condition")
            q, passes = MODES[mode]
            check(condition == dict(mode=mode, qx=q, qw=6, qy=q, sx=passes), "Native selected mode differs")
            check(mode not in modes, "Duplicate selected native mode")
            modes.add(mode)
        selected = {(d, s, e, ns, mode) for d in config["datasets"] for s in config["model_seeds"][d]
                    for e in config["environments"] for ns in ((-1,) if e == "clean" else config["noise_seeds"])
                    for mode in modes}
        check(selected and selected <= expected_keys("inhouse"), "Invalid native selected key set")
        status = read_json(status_path)
        check(status.get("status") in ("running", "complete") and status.get("full_test") is True,
              f"Native sweep is blocked or not a full-test run: {folder}")
        check(status["expected_conditions"] == len(selected), "Native sweep declared count differs from selected keys")
        local_keys = set()
        for result_file in sorted((folder / "conditions").glob("*.json")):
            row = read_json(result_file)
            k = condition_key(row)
            check(k in selected and k not in seen, f"Unexpected or duplicate native result: {k}")
            ds, seed, environment, noise_seed, mode = k
            q, passes = MODES[mode]
            n, classes = NATIVE_SPECS[ds][1:3]
            check(row["simulator"] == "In-house" and row["full_test"] is True and row["test_n"] == n,
                  "Incomplete native condition cannot enter analysis")
            check(row["qx"] == row["qy"] == q and row["qw"] == 6 and row["sx"] == passes, "Native condition bit/pass settings differ")
            pool_hash = "" if environment == "clean" else POOL_HASHES[environment]
            contract = dict(protocol_sha256=protocol_hash, source_hashes=sources, checkpoint_sha256=checkpoints[ds, seed],
                            data_sha256=data_hashes[ds], frozen_ranges_sha256=range_hash,
                            source_residual_sha256=pool_hash, full_test=True, test_n=n)
            check(row["contract"] == contract and row["checkpoint_sha256"] == checkpoints[ds, seed]
                  and row["source_residual_sha256"] == pool_hash, "Native per-condition input/source contract differs")
            check(row["adc_range_mode"] == "original-frozen-training-calibration", "Native range mode changed")
            for layer, full_scale in enumerate(ranges[ds, seed], 1):
                check(row[f"adc_range_l{layer}"] == full_scale, "Native fixed ADC range changed across modes or noise")
            expected_kind = {"clean": "none", "stanford": "joint_complex_additive_empirical", "mit_ntt": "static_real_amplitude_gain"}[environment]
            check(row["perturbation_kind"] == expected_kind, "Native perturbation kind changed")
            verify_bank(row["bank_manifest"], environment, raw_pool_hash)
            bank_key = ds, seed, environment, noise_seed
            if bank_key in banks:
                check(banks[bank_key] == row["bank_manifest"], f"Corresponding noise/gain draws differ across q/sx modes: {bank_key}")
            else:
                banks[bank_key] = row["bank_manifest"]
            tag = f"{ds}_m{seed}_{environment}_n{noise_seed}_{mode}"
            check(result_file.name == tag + ".json", "Native result filename and identity differ")
            prediction_file = folder / "predictions" / (tag + ".npz")
            check(sha256(prediction_file) == row["prediction_sha256"], "Native prediction archive changed")
            with np.load(prediction_file, allow_pickle=False) as arrays:
                check(set(arrays.files) == {"prediction", "target", "correct", "index", "power_scores"}, "Unexpected native prediction schema")
                pred, target, correct, index, scores = (arrays[name] for name in ("prediction", "target", "correct", "index", "power_scores"))
                check(pred.shape == target.shape == correct.shape == index.shape == (n,) and scores.shape == (n, classes),
                      "Native prediction shape is not the full official test set")
                check(np.array_equal(index, np.arange(n)) and np.array_equal(target, labels[ds]), "Native test order/target alignment changed")
                check(np.isfinite(scores).all() and np.all(scores >= 0), "Native power scores are not finite nonnegative values")
                check(np.array_equal(pred, scores.argmax(axis=1)) and np.array_equal(correct, pred == target),
                      "Native stored prediction disagrees with power readout")
                check(int(correct.sum()) == row["correct"], "Native correct count disagrees with stored predictions")
                onehot = np.zeros_like(scores)
                onehot[np.arange(n), target] = 1
                mse = float(np.square(scores.astype(np.float64) - onehot).sum() / n)
                close(row["power_mse_loss"], mse, "Native power MSE", atol=max(1e-10, abs(mse) * 2e-15))
            close(row["accuracy"], row["correct"] / n, "Native accuracy from integer correct count")
            if (ds, seed) not in checked_caches:
                cache_receipts.append(check_cache(ds, seed, checkpoints, sources, output))
                checked_caches.add((ds, seed))
            rows.append(raw_row(row, "inhouse", result_file, prediction_file, output))
            layers.extend(layer_rows(row, "inhouse"))
            seen.add(k)
            local_keys.add(k)
        if status["status"] == "complete":
            check(local_keys == selected and status["completed_conditions"] == len(selected)
                  and status["all_selected_conditions_complete"] is True
                  and status["configuration_sha256"] == sha256(config_path), "Native completed sweep is incomplete or stale")
            check(status["all_504_conditions_complete"] == (local_keys == expected_keys("inhouse")), "Native all-504 completion flag is incorrect")
        else:
            complete_sweeps = False
        sweeps.append(dict(folder=relative(folder, output), status=status["status"], conditions=len(local_keys),
                           expected_conditions=len(selected), configuration_sha256=sha256(config_path), run_status_sha256=sha256(status_path)))
    fingerprints = []
    archived = {(r["dataset"], r["model_seed"], r["mode"]): r for r in read_json(ROOT / "assets/archived_clean_counts.json")}
    for row in rows:
        if row["environment"] == "clean":
            reference = archived[row["dataset"], row["model_seed"], row["mode"]]
            fingerprints.append(dict(dataset=row["dataset"], model_seed=row["model_seed"], mode=row["mode"], test_n=row["test_n"],
                                     actual_correct=row["correct"], archived_correct=reference["correct"],
                                     delta_correct=row["correct"] - reference["correct"],
                                     exact_match=row["correct"] == reference["correct"] and row["test_n"] == reference["test_n"],
                                     documented_input_file_version_differs=input_manifest["datasets"][row["dataset"]].get("fixed_adc_archive_input_file_version_differs", False)))
    common = dict(source_hashes=sources, protocol_sha256=protocol_hash, input_manifest_sha256=input_hash,
                  frozen_ranges_sha256=range_hash, data_sha256=data_hashes, compiled_native_transfers=cache_receipts,
                  common_draw_groups_verified=len(banks), common_draw_verification="Source-validated seed implementation plus identical full-bank hashes across corresponding q/sx conditions; no inference or random-bank regeneration during analysis.")
    return rows, layers, sweeps, complete_sweeps, fingerprints, common


def describe(values):
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(rows):
    grouped = defaultdict(list)
    indexed = {}
    for row in rows:
        sim, env, ds, mode = (row[name] for name in ("simulator", "environment", "dataset", "mode"))
        grouped[sim, env, ds, mode].append(row)
        key = (sim,) + condition_key(row)
        check(key not in indexed, f"Duplicate combined condition: {key}")
        indexed[key] = row
    summary = []
    for (sim, env, ds, mode), group in sorted(grouped.items()):
        mean, sd = describe([r["accuracy"] for r in group])
        summary.append(dict(simulator=sim, environment=env, dataset=ds, mode=mode,
                            mean_accuracy=mean, std_accuracy=sd, n_replicates=len(group),
                            checkpoint_n=len({r["model_seed"] for r in group}),
                            perturbation_realizations_per_checkpoint=len(noise_seeds(env))))
    gains, extra, replicates = [], [], []
    for sim in MODEL_SEEDS:
        for env in ENVIRONMENTS:
            for ds in DATASETS:
                comparisons = [(q, name, "fixed_direct_q6" if name == "headroom6" else f"fixed_{name}_q{q}", f"fixed_direct_q{q}")
                               for q in (3, 4) for name in ("headroom6", "sx2", "sx3")]
                comparisons.append((4, "sx2_vs_direct5", "fixed_sx2_q4", "fixed_direct_q5"))
                for q, name, lhs, rhs in comparisons:
                    paired = []
                    paired_seeds = set()
                    for ms in MODEL_SEEDS[sim][ds]:
                        for ns in noise_seeds(env):
                            left, right = indexed.get((sim, ds, ms, env, ns, lhs)), indexed.get((sim, ds, ms, env, ns, rhs))
                            if left is None or right is None:
                                continue
                            check(left["test_n"] == right["test_n"] and left["checkpoint_sha256"] == right["checkpoint_sha256"],
                                  "Paired gain joins different test sets/checkpoints")
                            delta = left["accuracy"] - right["accuracy"]
                            paired.append(delta)
                            paired_seeds.add(ms)
                            replicates.append(dict(simulator=sim, environment=env, dataset=ds, model_seed=ms, noise_seed=ns,
                                                   q=q, gain_mode=name, lhs_mode=lhs, rhs_mode=rhs, test_n=left["test_n"],
                                                   lhs_correct=left["correct"], rhs_correct=right["correct"], gain=delta))
                    if not paired:
                        continue
                    mean, sd = describe(paired)
                    record = dict(simulator=sim, environment=env, dataset=ds, q=q, gain_mode=name, lhs_mode=lhs, rhs_mode=rhs,
                                  mean_gain=mean, std_gain=sd, n_replicates=len(paired), checkpoint_n=len(paired_seeds),
                                  perturbation_realizations_per_checkpoint=len(noise_seeds(env)))
                    (extra if name == "sx2_vs_direct5" else gains).append(record)
    return summary, gains, extra, replicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    packaged_prior = ROOT / "prior_torchonn"
    parser.add_argument("--prior", type=Path, default=packaged_prior if packaged_prior.is_dir() else prior_audit_module.DEFAULT_PRIOR)
    parser.add_argument("--prior-audit", type=Path, default=ROOT / "results/prior_torchonn_audit.json")
    parser.add_argument("--archive", type=Path, help="Optional recovered ZIP; if supplied, verify its pinned SHA256 again")
    parser.add_argument("--validation", type=Path, default=ROOT / "results/validation_empirical.json")
    parser.add_argument("--native-results", nargs="+", type=Path, default=[ROOT / "results/empirical"], help="One full sweep or non-overlapping full-test shards")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Run the same audits without writing any output")
    args = parser.parse_args()
    output, prior = args.output.resolve(), args.prior.resolve()
    check(len({p.resolve() for p in args.native_results}) == len(args.native_results), "Duplicate native result folders")
    source_package, raw_pool_hashes = verify_source_package()
    source_package["file"] = relative(source_package["file"], output)
    verify_validation(args.validation)
    old_rows, old_layers, prior_receipt = load_prior(prior, args.prior_audit, args.archive, output)
    native_rows, native_layers, sweeps, sweep_complete, fingerprints, common = load_native(args.native_results, args.validation, raw_pool_hashes, output)
    found = {condition_key(r) for r in native_rows}
    missing = sorted(expected_keys("inhouse") - found)
    check(found <= expected_keys("inhouse"), "Unprescribed native condition entered analysis")
    complete = not missing and len(native_rows) == 504 and sweep_complete
    if args.require_complete:
        check(complete, f"Combined study incomplete: native {len(native_rows)}/504; {len(missing)} missing conditions; all sweeps complete={sweep_complete}. No analysis outputs written.")
    rows = sorted(native_rows + old_rows, key=lambda r: (r["simulator"], r["environment"], r["dataset"], r["model_seed"], r["noise_seed"], r["mode"]))
    summary, gains, extra, replicates = summarize(rows)
    if complete:
        check(len(rows) == 1008 and len(summary) == 240 and len(gains) == 180 and len(extra) == 30, "Combined final summary counts differ")
        check(len(fingerprints) == 72 and sum(r["test_n"] for r in native_rows) == 2437008, "Native full computational scope differs")
        check(sum(r["values"] for r in native_layers) == 2935634688, "Native full ADC computational scope differs")
        for row in summary + gains + extra:
            expected_n = len(MODEL_SEEDS[row["simulator"]][row["dataset"]]) * len(noise_seeds(row["environment"]))
            check(row["n_replicates"] == expected_n, "A complete summary has a missing paired checkpoint/realization")
    manifest = dict(
        schema_version=1, status="passed" if complete else "partial", all_conditions_complete=complete,
        prior_conditions=len(old_rows), native_conditions=len(native_rows), total_conditions=len(rows),
        expected_prior_conditions=504, expected_native_conditions=504, expected_total_conditions=1008,
        summary_rows=len(summary), paired_gain_rows=len(gains), q4_vs_direct5_rows=len(extra),
        missing_native_conditions=[dict(zip(("dataset", "model_seed", "environment", "noise_seed", "mode"), k)) for k in missing],
        negative_outcomes_retained=True, full_test_predictions_only=True, all_ordered_predictions_verified=True,
        native_power_argmax_verified=True, all_full_port_adc_counts_verified=True,
        prior_audit_file="prior_torchonn_audit.json", prior_audit_sha256=sha256(args.prior_audit),
        validation_file=relative(args.validation, output), validation_sha256=sha256(args.validation),
        analyzer_source_sha256=sha256(__file__), recovered_zip_sha256=prior_receipt["recovered_zip_sha256"],
        prior_root=relative(prior, output), native_sweeps=sweeps, source_package=source_package,
        native_contract=common, model_seeds=MODEL_SEEDS,
        native_clean_comparison=dict(checked=len(fingerprints), exact_matches=sum(r["exact_match"] for r in fingerprints),
                                     mismatches=sum(not r["exact_match"] for r in fingerprints),
                                     interpretation="All differences from archived clean counts are retained; documented input-file version differences are indicated per checkpoint/mode."),
        statistics=dict(units="Accuracies, gains and sample SDs in CSV files are fractions.",
                        center="Unweighted arithmetic mean over the prescribed checkpoint/perturbation combinations.",
                        dispersion="Sample SD (ddof=1); singleton descriptive SD is0. This is not a confidence interval.",
                        paired_gain="Difference within the same simulator, ordered test split, checkpoint and perturbation realization, before computing mean and sample SD.",
                        replication="Legacy clean1, HAR/ISOLET clean3; legacy empirical3, HAR/ISOLET empirical9. Nine combinations are not nine independent training runs.",
                        no_cross_simulator_pairing=True, no_independent_accuracy_bootstrap=True),
        physical_scope=[
            "Native path uses the original trained complex phase meshes, original AIST activations and power readout; deterministic native-C basis transfers are cached after numerical validation.",
            "TorchONN records use the audited real effective-matrix path; q_w=6 is simulator-local and is not a claim of identical physical quantization.",
            "Stanford complex residuals preserve each sampled I/Q pair and source bias. Independent marginal-entry transfer scaled by the frozen ADC range is a disclosed stress assumption, not measured iid temporal receiver noise.",
            "MIT/NTT positive real gains approximate normalized diagonal amplitude retention. Unknown phase, off-diagonal leakage and absolute insertion loss are not reconstructed.",
            "The empirical scenarios apply to the original five workloads. They are not noisy CIFAR-10/ResNet or BERT measurements.",
            "Published legacy ADC ranges are reused; the original observer cap/race limitation is not silently replaced by a new calibration. Newly reported scalar counts include all native I/Q ports safely.",
        ], inference_rerun=False, recovered_prior_files_modified=False, output_sha256={},
    )
    if args.validate_only:
        print(json.dumps({k: manifest[k] for k in ("status", "all_conditions_complete", "prior_conditions", "native_conditions", "total_conditions", "summary_rows", "paired_gain_rows")}))
        return
    output.mkdir(parents=True, exist_ok=True)
    # Figure consumers expect this receipt adjacent to the combined CSV files.
    target_receipt = output / "prior_torchonn_audit.json"
    if target_receipt.resolve() != args.prior_audit.resolve():
        target_receipt.write_bytes(args.prior_audit.read_bytes())
    files = [
        ("combined_raw_results.csv", rows, RAW_FIELDS),
        ("combined_summary.csv", summary, SUMMARY_FIELDS),
        ("combined_paired_gains.csv", gains, GAIN_FIELDS),
        ("combined_q4_vs_direct5.csv", extra, GAIN_FIELDS),
        ("combined_paired_replicates.csv", replicates, ("simulator", "environment", "dataset", "model_seed", "noise_seed", "q", "gain_mode", "lhs_mode", "rhs_mode", "test_n", "lhs_correct", "rhs_correct", "gain")),
        ("combined_layer_adc_summary.csv", native_layers + old_layers, LAYER_FIELDS),
        ("native_clean_archive_comparison.csv", fingerprints, ("dataset", "model_seed", "mode", "test_n", "actual_correct", "archived_correct", "delta_correct", "exact_match", "documented_input_file_version_differs")),
    ]
    for filename, records, fields in files:
        atomic_csv(output / filename, records, fields)
        manifest["output_sha256"][filename] = sha256(output / filename)
    atomic_json(output / "combined_analysis_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "all_conditions_complete", "prior_conditions", "native_conditions", "total_conditions", "summary_rows", "paired_gain_rows")}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Analysis blocked: {exc}", file=sys.stderr)
        raise SystemExit(2)
