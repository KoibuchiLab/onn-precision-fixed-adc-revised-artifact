#!/usr/bin/env python3
"""Full-test MIT/NTT static-gain sensitivity in the materialized ResNet path.

The independent effective-matrix implementation follows the earlier
TorchONN-compatible protocol; this is not a new execution of TorchONN itself.
All archived sources, calibration and clean results are read-only inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
BUNDLE = EXPERIMENT.parent
BASE = BUNDLE / "resnet_revision"
sys.path.insert(0, str(EXPERIMENT))
from gain_common import sample_gains, POOL_SHA256, REALIZATION_SEEDS, SAMPLER_VERSION
from core_mit_ntt import replace_layers

CONDITIONS = (
    ("direct_q3", 3, 1), ("proposed_q3_s2", 3, 2), ("proposed_q3_s3", 3, 3),
    ("direct_q4", 4, 1), ("proposed_q4_s2", 4, 2), ("proposed_q4_s3", 4, 3),
    ("direct_q5", 5, 1), ("direct_q6", 6, 1),
)
CHECKPOINTS = {"resnet20": "cifar10_resnet20-4118986f.pt", "resnet56": "cifar10_resnet56-187c023a.pt"}
TEST_SHA = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    def clean(item):
        if isinstance(item, dict): return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)): return [clean(v) for v in item]
        if isinstance(item, Path): return str(item)
        if isinstance(item, np.generic): item = item.item()
        if isinstance(item, float) and not math.isfinite(item): return None
        return item
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_protocol():
    protocol = json.loads((EXPERIMENT / "protocol.json").read_text())
    expected = [(s["id"], s["input_bits"], s["passes"]) for s in protocol["conditions"]]
    if expected != list(CONDITIONS): raise RuntimeError("Runner conditions differ from frozen protocol")
    error = protocol["error_model"]
    if (error["pool_sha256"] != POOL_SHA256 or tuple(error["realization_seeds"]) != REALIZATION_SEEDS
            or protocol["sampler_version"] != SAMPLER_VERSION):
        raise RuntimeError("Sampler differs from frozen protocol")
    return protocol


def load_model(model_name):
    source = BASE / "assets/resnet.py"
    checkpoint = BASE / "assets" / CHECKPOINTS[model_name]
    old = json.loads((BASE / "results" / model_name / "configuration.json").read_text())
    for path, key in ((source, "model_source_sha256"), (checkpoint, "checkpoint_sha256")):
        if sha256(path) != old[key]: raise RuntimeError(f"Archived model changed: {path}")
    if sha256(BASE / "fixed_adc.py") != old["core_source_sha256"]:
        raise RuntimeError("Archived clean core changed")
    if sha256(checkpoint) != load_protocol()["weights"]["checkpoints"][model_name]:
        raise RuntimeError("Checkpoint differs from frozen extension protocol")
    module = module_from(source, "pinned_materialized_resnet")
    model = getattr(module, "cifar10_" + model_name)(pretrained=False).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model, checkpoint, old


def load_images(data, count):
    if not 1 <= count <= 10000: raise ValueError("test-n must be in [1,10000]")
    raw = data / "cifar-10-batches-py/test_batch"
    if sha256(raw) != TEST_SHA: raise RuntimeError("CIFAR-10 test_batch SHA256 mismatch")
    ds = CIFAR10(root=str(data), train=False, download=False)
    x = torch.from_numpy(np.asarray(ds.data[:count]).copy()).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor([.4914, .4822, .4465]).view(1, 3, 1, 1)
    std = torch.tensor([.2023, .1994, .2010]).view(1, 3, 1, 1)
    return (x - mean).div_(std).contiguous(), torch.tensor(ds.targets[:count], dtype=torch.long)


def set_fixed_ranges(layers, model_name):
    path = BASE / "results" / model_name / "calibration.json"
    pinned = [r for r in load_protocol()["reused_clean_evidence"]
              if r["model"] == model_name and r["simulator"] == "torchonn_compatible"]
    if len(pinned) != 4 or any(r["calibration_sha256"] != sha256(path) for r in pinned):
        raise RuntimeError("Archived calibration differs from frozen protocol")
    calibration = json.loads(path.read_text())
    if calibration["training_count"] != 2048 or calibration["percentile"] != 99.9:
        raise RuntimeError("Unexpected archived training-only calibration")
    if set(layers) != set(calibration["layers"]): raise RuntimeError("Calibration layer mismatch")
    for name, layer in layers.items():
        value = calibration["layers"][name]["range"]
        if not math.isfinite(value) or value <= 0: raise RuntimeError("Invalid ADC range")
        layer.adc_range = value
        layer.observer = None
    return path


def install_gains(layers, model_name, environment, seed, out):
    arrays = {}
    details = {}
    for name, layer in layers.items():
        values, meta = sample_gains(shape=(layer.weight.shape[0],), model=model_name,
            simulator="torchonn_compatible", layer=name, seed=seed, environment=environment)
        layer.set_static_gain(values)
        arrays[name] = values
        details[name] = meta
    archive = out / "output_gains.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as prior:
            if set(prior.files) != set(arrays) or any(not np.array_equal(prior[k], v) for k, v in arrays.items()):
                raise RuntimeError("Existing gain archive differs from deterministic realization")
    else:
        with archive.with_suffix(".npz.tmp").open("wb") as stream: np.savez_compressed(stream, **arrays)
        archive.with_suffix(".npz.tmp").replace(archive)
    metadata = {"simulator": "torchonn_compatible", "environment": environment,
                "model": model_name, "seed": seed, "archive_sha256": sha256(archive),
                "placement": "per layer/output channel, after each fixed-weight matmul and before each ADC",
                "shared_across": ["inputs", "spatial patches", "q", "residual passes", "methods"],
                "layers": details}
    manifest = out / "gain_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata: raise RuntimeError("Gain metadata changed")
    else: write_json(manifest, metadata)
    return archive, manifest


def completed_result(out, condition, configuration_sha256, labels):
    path = out / f"result_{condition}.json"
    if not path.exists(): return None
    row = json.loads(path.read_text())
    if row["configuration_sha256"] != configuration_sha256: raise RuntimeError("Completed result configuration mismatch")
    if sha256(out / f"adc_stats_{condition}.json") != row["adc_stats_sha256"]:
        raise RuntimeError("ADC statistics hash mismatch")
    pred = out / row["predictions_file"]
    if sha256(pred) != row["predictions_sha256"]: raise RuntimeError("Prediction archive hash mismatch")
    with np.load(pred, allow_pickle=False) as values:
        if not np.array_equal(values["index"], np.arange(len(labels))): raise RuntimeError("Prediction index mismatch")
        if not np.array_equal(values["labels"], labels.numpy()): raise RuntimeError("Prediction labels mismatch")
        if values["logits"].shape != (len(labels), 10) or not np.isfinite(values["logits"]).all():
            raise RuntimeError("Invalid prediction logits")
        if not np.array_equal(values["predictions"], values["logits"].argmax(1)): raise RuntimeError("Prediction/logit mismatch")
        correct = int(np.sum(values["predictions"] == values["labels"]))
    if correct != row["correct"] or row["accuracy"] != correct / len(labels):
        raise RuntimeError("Completed accuracy mismatch")
    if row["test_n"] != len(labels): raise RuntimeError("Completed test size mismatch")
    if row["full_test"] != (len(labels) == 10000): raise RuntimeError("Completed full-test flag mismatch")
    return row


@torch.inference_mode()
def evaluate(model, layers, x, y, spec, args, configuration_sha256):
    label, q, sx = spec
    for layer in layers.values(): layer.set_mode("fixed", q=q, sx=sx, qw=6)
    started = time.perf_counter()
    correct, loss, outputs = 0, 0.0, []
    for offset in range(0, len(x), args.batch_size):
        logits = model(x[offset:offset + args.batch_size])
        if not bool(torch.isfinite(logits).all()): raise FloatingPointError(f"Nonfinite logits in {label} at {offset}")
        target = y[offset:offset + args.batch_size]
        correct += int((logits.argmax(1) == target).sum())
        loss += float(F.cross_entropy(logits, target, reduction="sum"))
        outputs.append(logits.cpu().numpy())
        processed = min(offset + args.batch_size, len(x))
        if processed % 1024 == 0 or processed == len(x):
            print(f"EVAL {args.model} {args.environment} seed={args.seed} {label} n={processed}/{len(x)} correct={correct} accuracy={100*correct/processed:.3f} seconds={time.perf_counter()-started:.1f}", flush=True)
    logits = np.concatenate(outputs)
    pred = args.out / f"predictions_{label}.npz"
    tmp = pred.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, index=np.arange(len(x)), labels=y.numpy(),
                            predictions=logits.argmax(1), logits=logits)
    tmp.replace(pred)
    stats = args.out / f"adc_stats_{label}.json"
    write_json(stats, {name: layer.stats_dict() for name, layer in layers.items()})
    row = dict(simulator="torchonn_compatible", environment=args.environment, model=args.model,
        seed=args.seed, condition=label, mode=label, input_bits=q, adc_bits=q, weight_bits=6,
        passes=sx, qx=q, qy=q, qw=6, sx=sx, test_n=len(x), correct=correct,
        accuracy=correct/len(x), accuracy_percent=100*correct/len(x), cross_entropy=loss/len(x),
        elapsed_seconds=time.perf_counter()-started, full_test=len(x)==10000,
        predictions_file=pred.name, predictions_sha256=sha256(pred), adc_stats_sha256=sha256(stats),
        configuration_sha256=configuration_sha256, all_conv_and_fc=True,
        noise_model="static amplitude retention before each ADC; no temporal-noise claim")
    write_json(args.out / f"result_{label}.json", row)
    print(f"COMPLETE {args.model} {args.environment} seed={args.seed} {label}: {correct}/{len(x)} = {100*correct/len(x):.3f}%", flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=CHECKPOINTS, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--environment", choices=["clean", "mit_ntt"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--test-n", type=int, default=10000)
    p.add_argument("--conditions", nargs="+", choices=[v[0] for v in CONDITIONS], default=[v[0] for v in CONDITIONS])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1: p.error("batch size and threads must be positive")
    if len(set(args.conditions)) != len(args.conditions): p.error("duplicate conditions are not allowed")
    if args.environment == "clean": args.seed = 0
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    torch.manual_seed(20261129); np.random.seed(20261129)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "configuration.json").exists() and not args.resume:
        raise RuntimeError("Existing experiment requires --resume; outputs will not be overwritten")
    model, checkpoint, old = load_model(args.model)
    layers = replace_layers(model); model.eval()
    if list(layers) != old["quantized_operators"]: raise RuntimeError("Model operator coverage changed")
    calibration = set_fixed_ranges(layers, args.model)
    x, y = load_images(args.data, args.test_n)
    archive, gain_manifest = install_gains(layers, args.model, args.environment, args.seed, args.out)
    source_paths = {"core": HERE / "core_mit_ntt.py", "runner": Path(__file__),
                    "gain_sampler": EXPERIMENT / "gain_common.py", "original_core": BASE / "fixed_adc.py",
                    "original_runner": BASE / "evaluate_resnet.py", "model_source": BASE / "assets/resnet.py",
                    "protocol": EXPERIMENT / "protocol.json"}
    config = dict(schema_version=1, simulator="torchonn_compatible", model=args.model,
        environment=args.environment, seed=args.seed, test_n=args.test_n,
        source_sha256={k: sha256(v) for k, v in source_paths.items()},
        checkpoint_sha256=sha256(checkpoint), calibration_sha256=sha256(calibration),
        calibration_source=calibration.relative_to(BUNDLE).as_posix(),
        output_gains_sha256=sha256(archive), gain_manifest_sha256=sha256(gain_manifest),
        test_batch_sha256=TEST_SHA, labels_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(),
        quantized_operators=list(layers), conditions=[dict(id=n, q=q, passes=s) for n,q,s in CONDITIONS],
        weight_bits=6, preprocessing=old["preprocessing"], batch_size=args.batch_size, threads=args.threads,
        torch_version=torch.__version__, numpy_version=np.__version__, python_version=platform.python_version(),
        mapping="logical full convolution matrix, one static gain per layer/output channel before ADC",
        calibration_policy="Reuse original clean training-only frozen ADC ranges; no new calibration",
        temporal_noise=False, actual_torchonn_framework_execution=False)
    configfile = args.out / "configuration.json"
    if configfile.exists():
        if json.loads(configfile.read_text()) != config: raise RuntimeError("Resume scientific/runtime configuration mismatch")
    else: write_json(configfile, config)
    config_hash = sha256(configfile)
    by_name = {s[0]: s for s in CONDITIONS}
    selected = [by_name[name] for name in args.conditions]
    rows = []
    print(f"MODEL {args.model} environment={args.environment} seed={args.seed} operators={len(layers)} fulltest={len(x)} threads={args.threads}", flush=True)
    for spec in selected:
        row = completed_result(args.out, spec[0], config_hash, y)
        if row is None: row = evaluate(model, layers, x, y, spec, args, config_hash)
        else: print(f"SKIP verified {spec[0]}", flush=True)
        rows.append(row)
        all_rows = [completed_result(args.out, s[0], config_hash, y) for s in CONDITIONS]
        all_rows = [r for r in all_rows if r is not None]
        with (args.out / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
        write_json(args.out / "run_status.json", dict(model=args.model, simulator="torchonn_compatible",
            environment=args.environment, seed=args.seed, completed=[r["condition"] for r in all_rows],
            selected=[s[0] for s in selected], all_selected_conditions_complete=all(any(r["condition"]==s[0] for r in all_rows) for s in selected),
            all_eight_conditions_complete=len(all_rows)==len(CONDITIONS), full_test=len(x)==10000,
            configuration_sha256=config_hash))


if __name__ == "__main__": main()
