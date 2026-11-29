"""MIT/NTT static-gain extension of the fixed-range BFP Conv2d/Linear core.

This is an inference-only algebraic extension of the paper artifact's
``Torchonn_fixed_adc_materialized.layer_bfp``.  A convolution patch is one
input vector.  Its full reduction dimension is processed in one matrix
operation; no device tile size or MZI phase model is implied. A fixed real
output-channel gain multiplies every partial output before ADC quantization.
Its value is unchanged across inputs, spatial patches, modes and passes.
Every residual pass reuses one quantized weight matrix and one frozen ADC
range.  Bias is added digitally once, after scale-aligned accumulation.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def signed_quantize(x: torch.Tensor, q: int, scale: float | torch.Tensor) -> torch.Tensor:
    """Symmetric signed quantization with 2**q - 1 levels and full scale A.

    The arithmetic order (round(x / (A/B)) * (A/B)) matches the artifact's
    ADC and materialized-weight quantizers.  Values outside [-A, A] clip.
    """
    if q <= 1:
        return x
    qmax = 2 ** (q - 1) - 1
    full_scale = torch.as_tensor(scale, dtype=x.dtype, device=x.device).clamp_min(1e-12)
    step = full_scale / qmax
    return torch.round(x / step).clamp(-qmax, qmax) * step


def quantize_unit(x: torch.Tensor, q: int) -> torch.Tensor:
    """Quantize normalized input mantissas exactly as in the paper artifact."""
    if q <= 1:
        return x
    qmax = 2 ** (q - 1) - 1
    return torch.round(x.clamp(-1.0, 1.0) * qmax).clamp(-qmax, qmax) / qmax


def bfp_scale(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """One power-of-two scale per last-dimension input vector.

    For Conv2d the input has shape [image, spatial patch, reduction width].
    For Linear its final dimension is the input-feature dimension.  Scales
    therefore never depend on another image or another spatial patch.
    All-zero (or artifact-threshold tiny) vectors use scale one.
    """
    maximum = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(maximum.clamp_min(eps))))
    return torch.where(maximum > eps, scale, torch.ones_like(scale))


def quantized_weight(weight: torch.Tensor, qw: int = 6) -> torch.Tensor:
    """One global symmetric range for the entire layer's effective weight."""
    if qw <= 1:
        return weight
    # The 1e-8 floor matches quantize_dynamic(..., eps=1e-8) upstream.
    return signed_quantize(weight, qw, weight.abs().amax().clamp_min(1e-8))


class TailQuantile:
    """Exact streaming absolute-value quantile for a known evaluation size.

    Retains the largest K = N - floor((N - 1) * p) values, where N is the
    known total number of output values across all calibration images and
    residual passes.  These include both order statistics required for a
    linear-interpolated quantile.  This is not a sampled or histogram
    approximation.  ``value`` checks that the full declared calibration set
    was observed.  A changed non-batch shape is rejected.
    """

    def __init__(self, total_images: int = 2048, passes: int = 2, quantile: float = 0.999):
        if total_images <= 0 or passes <= 0 or not 0.0 < quantile <= 1.0:
            raise ValueError("positive image/pass counts and quantile in (0,1] are required")
        self.total_images = int(total_images)
        self.passes = int(passes)
        self.quantile = float(quantile)
        self.count = 0
        self.expected_count: int | None = None
        self.per_image: int | None = None
        self.tail_size: int | None = None
        self._shape: tuple[int, ...] | None = None
        self._tail: np.ndarray | None = None

    def update(self, partial: torch.Tensor | np.ndarray) -> None:
        if isinstance(partial, torch.Tensor):
            values = partial.detach().abs().cpu().numpy()
        else:
            values = np.abs(np.asarray(partial))
        if values.ndim < 2 or values.shape[0] <= 0:
            raise ValueError("observer input must have a nonempty batch dimension and output dimensions")
        shape = tuple(int(v) for v in values.shape[1:])
        if self._shape is None:
            self._shape = shape
            self.per_image = math.prod(shape)
            self.expected_count = self.total_images * self.passes * self.per_image
            rank = (self.expected_count - 1) * self.quantile
            self.tail_size = self.expected_count - math.floor(rank)
        elif self._shape != shape:
            raise ValueError(f"observer output shape changed: {self._shape} -> {shape}")
        assert self.expected_count is not None and self.tail_size is not None
        flat = values.reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError("nonfinite values in ADC calibration")
        if self.count + flat.size > self.expected_count:
            raise ValueError("more values observed than the declared calibration size")
        self.count += int(flat.size)
        # Trim the new chunk before concatenating: storage is bounded by one
        # incoming chunk plus two top-K arrays, independent of image count.
        if flat.size > self.tail_size:
            flat = np.partition(flat, flat.size - self.tail_size)[-self.tail_size:]
        combined = flat if self._tail is None else np.concatenate((self._tail, flat))
        if combined.size > self.tail_size:
            combined = np.partition(combined, combined.size - self.tail_size)[-self.tail_size:]
        self._tail = combined.copy()

    def value(self) -> float:
        if self.expected_count is None or self.count != self.expected_count:
            raise RuntimeError(f"incomplete ADC calibration: observed {self.count}, expected {self.expected_count}")
        assert self._tail is not None and self.tail_size is not None
        if self._tail.size != self.tail_size:
            raise RuntimeError("internal top-tail size mismatch")
        rank = (self.expected_count - 1) * self.quantile
        fraction = rank - math.floor(rank)
        if self.tail_size == 1 or fraction == 0.0:
            return float(self._tail.min())
        two = np.partition(self._tail, 1)[:2]
        return float(float(two[0]) + fraction * (float(two[1]) - float(two[0])))


class FixedADC(nn.Module):
    """Inference wrapper preserving a Conv2d/Linear's dimensions and bias."""

    MODES = frozenset({"fp32", "weight_only", "observe", "fixed", "ideal_adc"})

    def __init__(self, original: nn.Conv2d | nn.Linear, name: str):
        super().__init__()
        if not isinstance(original, (nn.Conv2d, nn.Linear)):
            raise TypeError("FixedADC requires a Conv2d or Linear")
        self.name = str(name)
        self.kind = "conv2d" if isinstance(original, nn.Conv2d) else "linear"
        self.weight = nn.Parameter(original.weight.detach().clone(), requires_grad=False)
        self.bias = None if original.bias is None else nn.Parameter(original.bias.detach().clone(), requires_grad=False)
        if self.kind == "conv2d":
            if original.groups != 1:
                raise ValueError("grouped convolution is not part of this evaluation")
            if isinstance(original.padding, str):
                raise ValueError("use explicit Conv2d padding in this evaluation")
            self.in_channels = original.in_channels
            self.out_channels = original.out_channels
            self.kernel_size = original.kernel_size
            self.stride = original.stride
            self.padding = original.padding
            self.dilation = original.dilation
            self.groups = original.groups
            self.padding_mode = original.padding_mode
            self._reversed_padding_repeated_twice = tuple(original._reversed_padding_repeated_twice)
        else:
            self.in_features = original.in_features
            self.out_features = original.out_features
        self.mode = "fp32"
        self.q = 4
        self.sx = 2
        self.qw = 6
        self.adc_range = float("nan")
        self.observer = TailQuantile()
        self.register_buffer("_weight_q", quantized_weight(self.weight.detach(), self.qw), persistent=False)
        self.register_buffer("_output_gain", torch.ones(self.weight.shape[0], dtype=self.weight.dtype), persistent=False)
        self._stats: list[dict[str, int | float]] = []
        self.reset_stats()
        self.train(original.training)

    def set_static_gain(self, gain: torch.Tensor | np.ndarray) -> "FixedADC":
        value = torch.as_tensor(gain, dtype=self.weight.dtype, device=self.weight.device).contiguous()
        if value.shape != (self.weight.shape[0],) or not bool(torch.isfinite(value).all()):
            raise ValueError("one finite static gain per output channel is required")
        if not bool(((value > 0.0) & (value <= 1.0)).all()):
            raise ValueError("MIT/NTT amplitude-retention gains must be in (0, 1]")
        self._output_gain = value.clone()
        return self

    def set_mode(self, mode: str, q: int = 4, sx: int = 2, qw: int = 6) -> "FixedADC":
        if mode not in self.MODES:
            raise ValueError(f"unknown evaluation mode {mode!r}")
        if q < 2 or qw < 2 or sx < 1:
            raise ValueError("q and qw must be at least two, and sx must be positive")
        self.mode, self.q, self.sx = mode, int(q), int(sx)
        if self.qw != int(qw):
            self.qw = int(qw)
            self._weight_q = quantized_weight(self.weight.detach(), self.qw)
        # Observation is always the manuscript's qx=qw=6, sx=2 path.
        if mode == "observe":
            self.q, self.sx, self.qw = 6, 2, 6
            self._weight_q = quantized_weight(self.weight.detach(), 6)
        self.reset_stats()
        return self

    def reset_stats(self) -> None:
        self._stats = [dict(total=0, clipped=0, signal_sq_sum=0.0, error_sq_sum=0.0) for _ in range(self.sx)]

    def _adc(self, partial: torch.Tensor, pass_index: int) -> torch.Tensor:
        if not math.isfinite(self.adc_range) or self.adc_range <= 0.0:
            raise RuntimeError(f"{self.name}: set a finite positive frozen adc_range before fixed inference")
        quantized = signed_quantize(partial, self.q, self.adc_range)
        stat = self._stats[pass_index]
        stat["total"] += int(partial.numel())
        stat["clipped"] += int((partial.abs() > self.adc_range).sum().item())
        # Float64 reductions avoid summation loss without allocating a full
        # float64 activation copy; the squared values are computed in FP32.
        stat["signal_sq_sum"] += float(torch.sum(partial.square(), dtype=torch.float64).item())
        stat["error_sq_sum"] += float(torch.sum((quantized - partial).square(), dtype=torch.float64).item())
        return quantized

    def _linear_bfp(self, vectors: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        residual = vectors
        result = None
        for pass_index in range(self.sx):
            scale = bfp_scale(residual)
            mantissa = quantize_unit(residual / scale, self.q)
            residual = residual - scale * mantissa
            partial = F.linear(mantissa, weight, None)
            # The measurement-derived gain precedes the per-pass ADC. Bias
            # remains digital and is added once after pass accumulation.
            partial = partial * self._output_gain
            if self.mode == "observe":
                self.observer.update(partial)
                readout = partial
            elif self.mode == "fixed":
                readout = self._adc(partial, pass_index)
            else:
                readout = partial
            scaled = scale * readout
            result = scaled if result is None else result + scaled
        assert result is not None
        if self.bias is not None:
            result = result + self.bias
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "linear":
            if self.mode == "fp32":
                return F.linear(x, self.weight, self.bias)
            if self.mode == "weight_only":
                return F.linear(x, self._weight_q, self.bias)
            return self._linear_bfp(x, self._weight_q)
        padding = self.padding
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0, 0)
        if self.mode in {"fp32", "weight_only"}:
            weight = self.weight if self.mode == "fp32" else self._weight_q
            return F.conv2d(x, weight, self.bias, self.stride, padding, self.dilation, self.groups)
        patches = F.unfold(x, self.kernel_size, self.dilation, padding, self.stride).transpose(1, 2).contiguous()
        output = self._linear_bfp(patches, self._weight_q.reshape(self.out_channels, -1))
        out_h = (x.shape[-2] + 2 * padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
        out_w = (x.shape[-1] + 2 * padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
        return output.transpose(1, 2).reshape(x.shape[0], self.out_channels, out_h, out_w).contiguous()

    @staticmethod
    def _summarize(stat: dict[str, int | float]) -> dict[str, int | float]:
        total, clipped = int(stat["total"]), int(stat["clipped"])
        signal, error = float(stat["signal_sq_sum"]), float(stat["error_sq_sum"])
        sqnr = 10.0 * math.log10(signal / error) if signal > 0.0 and error > 0.0 else (float("inf") if error == 0.0 else float("nan"))
        return dict(total=total, clipped=clipped, clip_rate=clipped / total if total else 0.0,
                    signal_sq_sum=signal, error_sq_sum=error, sqnr_db=sqnr)

    def stats_dict(self) -> dict[str, Any]:
        total = {key: sum(stat[key] for stat in self._stats) for key in ("total", "clipped", "signal_sq_sum", "error_sq_sum")}
        return dict(name=self.name, range=self.adc_range, **self._summarize(total),
                    by_pass=[dict(pass_index=i + 1, **self._summarize(stat)) for i, stat in enumerate(self._stats)])


def replace_layers(model: nn.Module) -> OrderedDict[str, FixedADC]:
    """Replace all nested Conv2d/Linear modules, preserving qualified names."""
    layers: OrderedDict[str, FixedADC] = OrderedDict()

    def visit(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, (nn.Conv2d, nn.Linear)):
                wrapper = FixedADC(child, name)
                setattr(parent, child_name, wrapper)
                layers[name] = wrapper
            elif not isinstance(child, FixedADC):
                visit(child, name)

    visit(model, "")
    return layers
