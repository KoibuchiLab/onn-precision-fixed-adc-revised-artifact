#!/usr/bin/env python3
"""Independent gain-placement and archived-clean equivalence checks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import BASE, EXPERIMENT, HERE, load_images, load_model, module_from, set_fixed_ranges, sha256, write_json
from core_mit_ntt import FixedADC, replace_layers
from gain_common import sample_gains


@torch.inference_mode()
def unit_checks():
    original = module_from(BASE / "fixed_adc.py", "archived_clean_fixed_adc")
    torch.manual_seed(20261129)
    source = nn.Linear(7, 5, bias=True).eval()
    vectors = torch.randn(3, 11, 7) * 2
    vectors[0, 0] = 0.0
    clean = original.FixedADC(copy.deepcopy(source), "test")
    extended = FixedADC(copy.deepcopy(source), "test")
    clean.adc_range = extended.adc_range = .19
    gain1_errors = []
    for q in (3, 4, 5, 6):
        for sx in (1, 2, 3):
            clean.set_mode("fixed", q=q, sx=sx, qw=6)
            extended.set_mode("fixed", q=q, sx=sx, qw=6)
            a, b = clean(vectors), extended(vectors)
            if not torch.equal(a, b): raise AssertionError("gain=1 does not reproduce the archived arithmetic")
            gain1_errors.append(float(torch.max(torch.abs(a-b))))
    gain = torch.tensor([.8, .91, .97, .84, .99], dtype=torch.float32)
    extended.set_static_gain(gain)
    before = extended._output_gain.clone()
    placement_checks = []
    for q, sx in ((3, 1), (4, 2), (4, 3)):
        extended.set_mode("fixed", q=q, sx=sx, qw=6)
        output = extended(vectors)
        residual = vectors.clone()
        expected = torch.zeros_like(output)
        wrong_after_adc = torch.zeros_like(output)
        for _ in range(sx):
            scale = original.bfp_scale(residual)
            mantissa = original.quantize_unit(residual/scale, q)
            residual = residual - scale*mantissa
            partial = F.linear(mantissa, clean._weight_q, None)
            expected += scale*original.signed_quantize(partial*gain, q, extended.adc_range)
            wrong_after_adc += scale*original.signed_quantize(partial, q, extended.adc_range)*gain
        expected += source.bias
        wrong_after_adc += source.bias
        if not torch.equal(output, expected): raise AssertionError("Pre-ADC independent reference mismatch")
        if torch.allclose(output, wrong_after_adc, atol=1e-7, rtol=0):
            raise AssertionError("The test does not distinguish pre-ADC from post-ADC gain")
        if extended.stats_dict()["clipped"] <= 0: raise AssertionError("Clipping boundary was not exercised")
        if not torch.equal(before, extended._output_gain): raise AssertionError("Gain changed across modes")
        placement_checks.append(dict(q=q, passes=sx, max_reference_error=0.0,
            wrong_post_adc_max_error=float(torch.max(torch.abs(output-wrong_after_adc))),
            clipped=extended.stats_dict()["clipped"]))
    conv = nn.Conv2d(3, 5, kernel_size=3, stride=2, padding=1, bias=True).eval()
    old_conv = original.FixedADC(copy.deepcopy(conv), "conv")
    new_conv = FixedADC(copy.deepcopy(conv), "conv")
    old_conv.adc_range = new_conv.adc_range = .4
    old_conv.set_mode("fixed", q=4, sx=2, qw=6)
    new_conv.set_mode("fixed", q=4, sx=2, qw=6)
    images = torch.randn(2, 3, 8, 8)
    if not torch.equal(old_conv(images), new_conv(images)): raise AssertionError("Convolution clean mismatch")
    values, metadata = sample_gains((5,), "resnet20", "torchonn_compatible", "conv1", 2026112901, "mit_ntt")
    again, _ = sample_gains((5,), "resnet20", "torchonn_compatible", "conv1", 2026112901, "mit_ntt")
    if not np.array_equal(values, again): raise AssertionError("Static sampler not reproducible")
    return dict(status="passed", exact_gain_one_linear_checks=len(gain1_errors),
        gain_one_max_error=max(gain1_errors), convolution_gain_one_exact=True,
        pre_adc_gain_checks=placement_checks, gain_unchanged_across_q_passes=True,
        includes_zero_residual_vectors=True, deterministic_gain_redraw_exact=True,
        sampled_gain_sha256=metadata["inference_gain_le_float32_sha256"])


@torch.inference_mode()
def prefix_checks(data, count):
    if count > 64: raise ValueError("This validation is restricted to at most 64 images")
    x, y = load_images(data, count)
    rows = []
    for model_name in ("resnet20", "resnet56"):
        model, _, _ = load_model(model_name)
        layers = replace_layers(model); model.eval(); set_fixed_ranges(layers, model_name)
        for mode, passes in (("direct_q4", 1), ("proposed_q4_s2", 2)):
            original = BASE / "results" / model_name / f"predictions_{mode}.npz"
            with np.load(original, allow_pickle=False) as prior:
                if not np.array_equal(prior["labels"][:count], y.numpy()): raise AssertionError("Archived labels mismatch")
                expected = prior["logits"][:count]
                old_predictions = prior["predictions"][:count]
            for threads in (1, 4):
                torch.set_num_threads(threads)
                for layer in layers.values(): layer.set_mode("fixed", q=4, sx=passes, qw=6)
                start = time.perf_counter()
                logits = model(x).numpy()
                seconds = time.perf_counter()-start
                difference = float(np.max(np.abs(expected-logits)))
                disagreements = int(np.sum(old_predictions != logits.argmax(1)))
                if disagreements or difference > 5e-4:
                    raise AssertionError(f"Archived prefix mismatch {model_name} {mode}: max={difference} pred={disagreements}")
                rows.append(dict(model=model_name, condition=mode, images=count, threads=threads,
                    max_abs_logit_error=difference, max_abs_logit_tolerance=5e-4,
                    prediction_disagreements=disagreements, elapsed_seconds=seconds,
                    prefix_correct=int(np.sum(logits.argmax(1)==y.numpy())),
                    archive_predictions_sha256=sha256(original)))
    return rows


@torch.inference_mode()
def timing_checks(data):
    x, _ = load_images(data, 16)
    rows = []
    for model_name in ("resnet20", "resnet56"):
        model, _, _ = load_model(model_name)
        layers = replace_layers(model); model.eval(); set_fixed_ranges(layers, model_name)
        for layer in layers.values(): layer.set_mode("fixed", q=4, sx=1, qw=6)
        baseline = None
        for threads in (1, 4):
            torch.set_num_threads(threads)
            start = time.perf_counter(); logits = model(x).numpy(); elapsed = time.perf_counter()-start
            if baseline is None: baseline = logits
            pred_disagreement = int(np.sum(logits.argmax(1)!=baseline.argmax(1)))
            rows.append(dict(model=model_name, threads=threads, images=16,
                condition="direct_q4", elapsed_seconds=elapsed,
                prediction_disagreements_vs_one_thread=pred_disagreement,
                interpretation="single short host-CPU pilot; not hardware latency"))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--prefix-n", type=int, default=64)
    p.add_argument("--benchmark", action="store_true")
    args=p.parse_args()
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    report=dict(status="passed", framework="TorchONN-compatible effective-matrix path",
        torch=torch.__version__, numpy=np.__version__,
        source_sha256={p.name:sha256(p) for p in (HERE/"core_mit_ntt.py", HERE/"evaluate.py", Path(__file__), EXPERIMENT/"gain_common.py")},
        unit_checks=unit_checks(), full_inference_performed=False)
    if args.data is not None:
        report["archived_prefix_checks"]=prefix_checks(args.data,args.prefix_n)
        if args.benchmark: report["host_timing_pilots"]=timing_checks(args.data)
    write_json(args.out, report)
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
