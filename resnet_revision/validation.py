#!/usr/bin/env python3
"""Independent numerical validation of the fixed-ADC ResNet extension.

The small scalar-loop oracle below is deliberately independent of the vectorized
implementation. These tests verify scientific semantics, not benchmark accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fixed_adc import FixedADC, TailQuantile, quantized_weight


def assert_close(actual, expected, *, atol=3e-6, label="comparison"):
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    if isinstance(expected, torch.Tensor):
        expected = expected.detach().cpu().numpy()
    actual, expected = np.asarray(actual), np.asarray(expected)
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    if not np.allclose(actual, expected, rtol=0.0, atol=atol):
        raise AssertionError(f"{label}: maximum absolute error {error} > {atol}")
    return error


def scalar_quantize(value: float, bits: int, full_scale: float) -> float:
    b = 2 ** (bits - 1) - 1
    code = np.rint(b * value / full_scale)
    return float(full_scale * min(b, max(-b, code)) / b)


def scalar_weight(weight: np.ndarray, bits: int) -> np.ndarray:
    a = max(1e-8, float(np.max(np.abs(weight))))
    result = np.empty(weight.shape, dtype=np.float64)
    for index in np.ndindex(weight.shape):
        result[index] = scalar_quantize(float(weight[index]), bits, a)
    return result


def scalar_layer(vector, weight, bias, *, q, qw, sx, adc_range):
    """One input vector, explicit loops, ADC before pass accumulation."""
    weight = scalar_weight(np.asarray(weight), qw)
    residual = np.asarray(vector, dtype=np.float64).copy()
    y = np.zeros(weight.shape[0], dtype=np.float64)
    for _ in range(sx):
        maximum = max(abs(float(v)) for v in residual)
        alpha = 2.0 ** math.ceil(math.log2(maximum)) if maximum > 1e-12 else 1.0
        mantissa = np.array([scalar_quantize(float(v) / alpha, q, 1.0) for v in residual])
        residual = residual - alpha * mantissa
        for output in range(weight.shape[0]):
            partial = sum(float(weight[output, k]) * float(mantissa[k]) for k in range(len(mantissa)))
            y[output] += alpha * scalar_quantize(partial, q, adc_range)
    if bias is not None:
        y += np.asarray(bias, dtype=np.float64)
    return y


def scalar_conv(x, conv, *, q, qw, sx, adc_range):
    x = x.detach().numpy()
    weight = conv.weight.detach().numpy()
    bias = None if conv.bias is None else conv.bias.detach().numpy()
    sy, sx_stride = conv.stride
    py, px = conv.padding
    ky, kx = conv.kernel_size
    assert conv.groups == 1 and conv.dilation == (1, 1)
    padded = np.pad(x, ((0, 0), (0, 0), (py, py), (px, px)))
    height = (x.shape[2] + 2 * py - ky) // sy + 1
    width = (x.shape[3] + 2 * px - kx) // sx_stride + 1
    result = np.empty((x.shape[0], conv.out_channels, height, width), dtype=np.float64)
    matrix = weight.reshape(conv.out_channels, -1)
    for batch in range(x.shape[0]):
        for row in range(height):
            for col in range(width):
                vector = padded[batch, :, row * sy:row * sy + ky, col * sx_stride:col * sx_stride + kx].reshape(-1)
                result[batch, :, row, col] = scalar_layer(vector, matrix, bias, q=q, qw=qw, sx=sx, adc_range=adc_range)
    return result


def check_fp32_convolution():
    errors = []
    for kernel, stride, padding in [(3, 1, 1), (3, 2, 1), (1, 2, 0)]:
        conv = nn.Conv2d(2, 3, kernel, stride=stride, padding=padding, bias=True)
        x = torch.randn(3, 2, 7, 8)
        expected = conv(x)
        wrapper = FixedADC(conv, f"fp32_k{kernel}_s{stride}")
        wrapper.set_mode("fp32")
        errors.append(assert_close(wrapper(x), expected, label="wrapped FP32 Conv"))
        patches = F.unfold(x, kernel, padding=padding, stride=stride)
        unfolded = torch.matmul(conv.weight.reshape(3, -1), patches)
        unfolded = unfolded + conv.bias.reshape(1, -1, 1)
        unfolded = unfolded.reshape_as(expected)
        errors.append(assert_close(unfolded, expected, label="unfolded FP32 Conv"))
        wrapper.set_mode("weight_only", qw=6)
        expected_qw = F.conv2d(x, quantized_weight(conv.weight, 6), conv.bias, stride=stride, padding=padding)
        errors.append(assert_close(wrapper(x), expected_qw, label="weight-only Conv"))
    return {"max_abs_error": max(errors), "configurations": 3}


def check_scalar_linear_and_adc_order():
    linear = nn.Linear(4, 3, bias=True)
    x = torch.tensor([[0.12, -0.73, 1.8, 0.03], [-0.71, 0.23, 0.01, 0.68]])
    wrapper = FixedADC(linear, "scalar_linear")
    wrapper.adc_range = 0.37
    wrapper.set_mode("fixed", q=4, sx=3, qw=6)
    actual = wrapper(x)
    expected = np.stack([scalar_layer(row, linear.weight.detach().numpy(), linear.bias.detach().numpy(), q=4, qw=6, sx=3, adc_range=.37) for row in x.numpy()])
    error = assert_close(actual, expected, label="independent scalar Linear")
    assert wrapper.stats_dict()["total"] == 2 * 3 * 3

    # Construct a counterexample that distinguishes ADC-per-pass from quantizing
    # once after accumulation. W=1 and a tight range produce different values.
    one = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        one.weight.fill_(1.0)
    specific = FixedADC(one, "adc_order")
    specific.adc_range = .4
    specific.set_mode("fixed", q=4, sx=2, qw=6)
    actual_scalar = float(specific(torch.tensor([[.14]])).item())
    expected_scalar = float(scalar_layer([.14], [[1.0]], None, q=4, qw=6, sx=2, adc_range=.4)[0])
    assert abs(actual_scalar - expected_scalar) < 1e-7
    collapsed_adc = scalar_quantize(.14, 4, .4)
    assert abs(actual_scalar - collapsed_adc) > 0.01
    return {"max_abs_error": error, "adc_per_pass_counterexample": actual_scalar, "incorrect_single_adc": collapsed_adc, "adc_value_count": wrapper.stats_dict()["total"]}


def check_scalar_convolution():
    errors = []
    counts = []
    for kernel, stride, padding in [(3, 1, 1), (3, 2, 1), (1, 2, 0)]:
        conv = nn.Conv2d(2, 3, kernel, stride=stride, padding=padding, bias=True)
        x = torch.randn(2, 2, 5, 6) * .73
        wrapper = FixedADC(conv, f"scalar_conv_k{kernel}_s{stride}")
        wrapper.adc_range = .43
        wrapper.set_mode("fixed", q=4, sx=2, qw=6)
        actual = wrapper(x)
        expected = scalar_conv(x, conv, q=4, qw=6, sx=2, adc_range=.43)
        errors.append(assert_close(actual, expected, label="independent scalar Conv"))
        count = int(wrapper.stats_dict()["total"])
        assert count == actual.numel() * 2
        counts.append(count)
    return {"max_abs_error": max(errors), "configurations": 3, "adc_value_counts": counts}


def check_bias_once_and_zero_input():
    linear = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.copy_(torch.tensor([.25, -.5]))
    wrapper = FixedADC(linear, "zero_weight_bias")
    wrapper.adc_range = 1.0
    wrapper.set_mode("fixed", q=4, sx=3, qw=6)
    actual = wrapper(torch.randn(6, 4))
    expected = linear.bias.expand(6, 2)
    assert_close(actual, expected, atol=0.0, label="bias added exactly once")
    zeros = wrapper(torch.zeros(2, 4))
    assert_close(zeros, linear.bias.expand(2, 2), atol=0.0, label="all-zero inputs")
    return {"bias_exact": True, "zero_input_finite": bool(torch.isfinite(zeros).all())}


def check_batch_invariance():
    errors = []
    for original, first, others in [
        (nn.Linear(4, 3), torch.randn(1, 4), torch.randn(7, 4) * 100),
        (nn.Conv2d(2, 3, 3, padding=1), torch.randn(1, 2, 5, 6), torch.randn(7, 2, 5, 6) * 100),
    ]:
        wrapper = FixedADC(original, "batch_invariant")
        wrapper.adc_range = .53
        wrapper.set_mode("fixed", q=4, sx=2, qw=6)
        alone = wrapper(first)
        batch = wrapper(torch.cat([first, others], dim=0))[:1]
        errors.append(assert_close(alone, batch, atol=1e-6, label="batch invariance"))
    return {"max_abs_error": max(errors), "linear_and_conv": True}


def check_tail_quantile():
    rng = np.random.default_rng(14)
    cases = []
    for q in [.5, .9, .999, 1.0]:
        for tied in [False, True]:
            values = rng.normal(size=(2, 17, 3, 4)).astype(np.float32)
            if tied:
                values = np.round(values * 2) / 2
            absolute = np.abs(values)
            observer = TailQuantile(total_images=17, passes=2, quantile=q)
            for start, stop in [(0, 3), (3, 10), (10, 17)]:
                for pass_index in range(2):
                    observer.update(torch.from_numpy(values[pass_index, start:stop]))
            actual = float(observer.value())
            expected = float(np.quantile(absolute.reshape(-1).astype(np.float64), q, method="linear"))
            assert abs(actual - expected) < 2e-7, (q, tied, actual, expected)
            cases.append({"quantile": q, "ties": tied, "actual": actual, "reference": expected, "absolute_error": abs(actual - expected)})
    return {"cases": cases, "max_abs_error": max(case["absolute_error"] for case in cases)}


def check_upstream_linear(upstream: Path):
    path = upstream / "code" / "torchonn" / "Torchonn_fixed_adc_materialized.py"
    spec = importlib.util.spec_from_file_location("upstream_fixed_adc_validation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    linear = nn.Linear(7, 5, bias=True)
    x = torch.randn(9, 7)
    wrapper = FixedADC(linear, "upstream_linear")
    wrapper.adc_range = .83
    layer = module.MaterializedLayer(linear.weight.detach(), linear.bias.detach(), 3.0, 6.0)
    errors = []
    for q, sx in [(3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (6, 1)]:
        wrapper.set_mode("fixed", q=q, sx=sx, qw=6)
        actual = wrapper(x)
        expected = module.layer_bfp(x, layer, q, 6, q, sx, adc=module.ADCStats(.83))
        errors.append(assert_close(actual, expected, atol=2e-6, label="upstream materialized Linear"))
    return {"configurations": 7, "max_abs_error": max(errors), "source": str(path)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=Path(__file__).resolve().parent / "reference-artifact")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "validation.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(127)
    checks = {}
    for function in [check_fp32_convolution, check_scalar_linear_and_adc_order, check_scalar_convolution, check_bias_once_and_zero_input, check_batch_invariance, check_tail_quantile]:
        checks[function.__name__] = function()
        print(f"PASS {function.__name__}", flush=True)
    checks["check_upstream_linear"] = check_upstream_linear(args.upstream)
    print("PASS check_upstream_linear", flush=True)
    result = {"status": "passed", "torch_version": torch.__version__, "numpy_version": np.__version__, "seed": 127, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "output": str(args.output), "checks": len(checks)}), flush=True)


if __name__ == "__main__":
    main()
