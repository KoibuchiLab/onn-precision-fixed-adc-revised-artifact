#!/usr/bin/env python3
"""CIFAR-10 ResNet extension of the manuscript's fixed-ADC protocol.

All convolution operators (including projection shortcuts) and the classifier
are evaluated. Batch norm, residual additions, activation and pooling remain
digital FP32. No training, fine-tuning or test-time calibration is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

from fixed_adc import FixedADC, TailQuantile, replace_layers

CONDITIONS = [
    ("fp32", "fp32", 0, 1),
    ("weight6_only", "weight_only", 0, 1),
    ("direct_q4", "fixed", 4, 1),
    ("proposed_q4_s2", "fixed", 4, 2),
    ("direct_q5", "fixed", 5, 1),
    ("direct_q6", "fixed", 6, 1),
    ("proposed_q4_s3", "fixed", 4, 3),
    ("direct_q3", "fixed", 3, 1),
    ("proposed_q3_s2", "fixed", 3, 2),
    ("proposed_q3_s3", "fixed", 3, 3),
    ("ideal_adc_q4_s1", "ideal_adc", 4, 1),
    ("ideal_adc_q4_s2", "ideal_adc", 4, 2),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return None if isinstance(v, float) and not math.isfinite(v) else v
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + "\n")
    temp.replace(p)


def module_from(p: Path):
    spec = importlib.util.spec_from_file_location("upstream_cifar_resnet", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_images(root: Path, train: bool, limit: int):
    ds = CIFAR10(root=str(root), train=train, download=False)
    arr = np.asarray(ds.data[:limit])
    targets = torch.tensor(ds.targets[:limit], dtype=torch.long)
    x = torch.from_numpy(arr.copy()).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    return (x - mean).div_(std).contiguous(), targets


def configure(layers, mode, q, sx):
    for layer in layers.values():
        layer.set_mode(mode, q=max(2, q), sx=sx, qw=6)


@torch.inference_mode()
def calibrate(model, layers, x, batch_size, out):
    configure(layers, "observe", 6, 2)
    for layer in layers.values():
        layer.observer = TailQuantile(total_images=len(x), passes=2, quantile=0.999)
    started = time.perf_counter()
    for i in range(0, len(x), batch_size):
        model(x[i:i + batch_size])
        if (i + batch_size) % 512 == 0 or i + batch_size >= len(x):
            print(f"CALIBRATE n={min(len(x), i + batch_size)}/{len(x)} seconds={time.perf_counter() - started:.1f}", flush=True)
    ranges = {}
    for name, layer in layers.items():
        value = float(layer.observer.value())
        layer.adc_range = max(1e-8, value)
        ranges[name] = {"range": layer.adc_range, "observed_partial_components": int(layer.observer.count)}
        layer.observer = None
    payload = {"training_indices": [0, len(x) - 1], "training_count": len(x),
               "percentile": 99.9, "qx": 6, "qw": 6, "sx": 2,
               "adc_during_observation": "bypassed, as in original artifact",
               "order_statistic": "exact linear quantile using streaming upper tail",
               "elapsed_seconds": time.perf_counter() - started, "layers": ranges}
    write_json(out / "calibration.json", payload)
    return payload


@torch.inference_mode()
def evaluate(model, layers, x, y, batch_size, spec, out):
    label, mode, q, sx = spec
    configure(layers, mode, q, sx)
    started = time.perf_counter()
    logits_list = []
    count = 0
    loss = 0.0
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size])
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError(f"Nonfinite logits in {label}, batch {i}")
        labels = y[i:i + batch_size]
        count += int((logits.argmax(1) == labels).sum())
        loss += float(F.cross_entropy(logits, labels, reduction="sum"))
        logits_list.append(logits.cpu().numpy())
        if (i + batch_size) % 1024 == 0 or i + batch_size >= len(x):
            n = min(len(x), i + batch_size)
            print(f"EVAL {label} n={n}/{len(x)} correct={count} accuracy={100 * count / n:.3f} seconds={time.perf_counter() - started:.1f}", flush=True)
    logits = np.concatenate(logits_list)
    predictions = logits.argmax(1)
    np.savez_compressed(out / f"predictions_{label}.npz", index=np.arange(len(x)),
                        labels=y.numpy(), predictions=predictions, logits=logits)
    row = {"mode": label, "path": mode, "qx": q if mode != "weight_only" else 0,
           "qw": 0 if mode == "fp32" else 6,
           "qy": q if mode == "fixed" else 0, "sx": sx,
           "test_n": len(x), "correct": count, "accuracy": count / len(x),
           "cross_entropy": loss / len(x), "elapsed_seconds": time.perf_counter() - started,
           "all_conv_and_fc": True}
    write_json(out / f"result_{label}.json", row)
    if mode == "fixed":
        write_json(out / f"adc_stats_{label}.json", {name: l.stats_dict() for name, l in layers.items()})
    print(f"COMPLETE {label}: {count}/{len(x)} = {100 * count / len(x):.3f}%", flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["resnet20", "resnet56"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-source", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--test-n", type=int, default=10000)
    p.add_argument("--calibration-n", type=int, default=2048)
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261129)
    np.random.seed(20261129)
    args.out.mkdir(parents=True, exist_ok=True)
    source = module_from(args.model_source.resolve())
    model = getattr(source, "cifar10_" + args.model)(pretrained=False).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    nparams = sum(t.numel() for t in model.parameters())
    nconv = sum(isinstance(m, torch.nn.Conv2d) for m in model.modules())
    nlinear = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    layers = replace_layers(model)
    model.eval()
    print(f"MODEL {args.model} params={nparams} conv={nconv} linear={nlinear} wrappers={len(layers)} torch={torch.__version__}", flush=True)
    specs = [s for s in CONDITIONS if args.conditions is None or s[0] in args.conditions]
    assert len(specs) > 0
    config = {"model": args.model, "nparams": nparams, "nconv": nconv, "nlinear": nlinear,
              "quantized_operators": list(layers), "checkpoint_sha256": sha256(args.checkpoint),
              "model_source_sha256": sha256(args.model_source),
              "core_source_sha256": sha256(Path(__file__).with_name("fixed_adc.py")),
              "runner_source_sha256": sha256(Path(__file__)),
              "data": "CIFAR-10 official Python archive", "test_n": args.test_n,
              "calibration_n": args.calibration_n, "batch_size": args.batch_size,
              "threads": args.threads, "torch": torch.__version__, "python": platform.python_version(),
              "numpy": np.__version__, "platform": platform.platform(),
              "conditions": CONDITIONS, "primary_comparison": ["proposed_q4_s2", "direct_q4"],
              "preprocessing": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.2023, 0.1994, 0.2010],
                                "uint8_divisor": 255, "augmentation": False},
              "mapping": "one logical matrix per full convolution patch; no K tiling or phase compilation",
              "adc_calibration": "training-only exact 99.9th percentile, qx=qw6 sx2, ADC bypass during observation",
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    config_file = args.out / "configuration.json"
    if args.resume and config_file.exists():
        old = json.loads(config_file.read_text())
        for key in ["checkpoint_sha256", "model_source_sha256", "core_source_sha256", "test_n", "calibration_n"]:
            if old[key] != config[key]:
                raise RuntimeError(f"Resume configuration mismatch: {key}")
    else:
        write_json(config_file, config)
    need_quant = any(s[1] in ("fixed", "ideal_adc") for s in specs)
    if need_quant:
        if args.resume and (args.out / "calibration.json").exists():
            cal = json.loads((args.out / "calibration.json").read_text())
            for name, layer in layers.items():
                layer.adc_range = cal["layers"][name]["range"]
        else:
            cal_x, _ = load_images(args.data, True, args.calibration_n)
            calibrate(model, layers, cal_x, args.batch_size, args.out)
            del cal_x
    test_x, test_y = load_images(args.data, False, args.test_n)
    for spec in specs:
        if args.resume and (args.out / f"result_{spec[0]}.json").exists():
            print(f"SKIP completed {spec[0]}", flush=True)
            continue
        evaluate(model, layers, test_x, test_y, args.batch_size, spec, args.out)
    rows = [json.loads((args.out / f"result_{s[0]}.json").read_text()) for s in CONDITIONS
            if (args.out / f"result_{s[0]}.json").exists()]
    with (args.out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
