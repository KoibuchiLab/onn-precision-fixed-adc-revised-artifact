#!/usr/bin/env python3
"""Reproduce the native complex-ONN empirical source pools, without inference.

Dependencies: NumPy and h5py. From the revision directory::

    python noise_sources/extract_noise_pools.py --raw-root noise_sources \
        --out-dir reextracted_noise_sources

Outputs are never replaced. Raw SHA-256 digests are verified before decoding;
the Stanford pickle accepts only required NumPy constructors and an inert
placeholder for unused Haiku parameters. No source-repository code is imported.
All four output digests are checked before any pool is written.

The complex pool preserves the paired real and imaginary residual and its bias.
Its real projection exactly reproduces the earlier real-valued pool. The NTT
corrected diagonal amplitude pool is byte-identical to the earlier extraction.
These are dimensionless measured mismatch pools, not identified stochastic
device-noise processes. See README.txt and noise_models.json for the declared
transfer to the native complex model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path

import h5py
import numpy as np


STANFORD_RAW_SHA256 = "755e4ba05a81939b53a03d976062edf07ff6183c0af1aab17a7fd0a75a13b079"
NTT_RAW_SHA256 = "f2b65e83b2a6c8f0df7af8322b290eb6ddf142471252ee60e4831b8ba068a7d5"
OUTPUT_SHA256 = {
    "stanford/residual_complex_fraction.npy": "5e19cc236540ffc4c3d4152265510ac3d66d77e5b5a16c835d1ab3aae4504c5e",
    "stanford/residual_complex_by_record.npy": "08dc5165a63e5e79a47fe60fbc8773ecb9d47bbed439862d14a0de614315e285",
    "stanford/residual_real_fraction.npy": "3a907179304d12edb273b32d212cb9d58fbb6a247d44c7f75cc6ca3f831c0ff9",
    "mit_ntt/diagonal_amplitude_retention.npy": "954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0",
}


class _UnusedFlatMapping:
    """Inert holder for unused Haiku parameters in the pinned source pickle."""

    def __init__(self, *args, **kwargs):
        pass


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name in ("_reconstruct", "scalar"):
                core = np._core if hasattr(np, "_core") else np.core
                return getattr(core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module == "haiku._src.data_structures" and name == "FlatMapping":
            return _UnusedFlatMapping
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Source SHA-256 mismatch for {path}: {actual}; expected {expected}. Source not decoded.")
    return data


def real_statistics(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd_population": float(values.std(ddof=0)),
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "min": float(values.min()),
        "max": float(values.max()),
        "quantile_probabilities": [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999],
        "quantiles": np.quantile(values, [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).tolist(),
    }


def stanford_arrays(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    source = _RestrictedNumpyUnpickler(io.BytesIO(verified_bytes(path, STANFORD_RAW_SHA256))).load()
    records = source["experiment"]
    if len(records) != 1001:
        raise ValueError(f"Unexpected Stanford iteration count: {len(records)}")
    alignment = []
    for layer in (1, 2, 3):
        differences = [
            np.abs(np.asarray(r["meas"][f"input_{layer}"]) - np.asarray(r["pred"][f"input_{layer}"]))
            for r in records
        ]
        exact = sum(np.array_equal(r["meas"][f"input_{layer}"], r["pred"][f"input_{layer}"]) for r in records)
        alignment.append({
            "layer": layer, "records": len(records), "input_exact_match_records": int(exact),
            "max_input_difference": float(max(float(d.max()) for d in differences)),
        })
    if alignment[0]["input_exact_match_records"] != 1001:
        raise ValueError("Stanford first-layer measured and predicted inputs are not exactly paired")

    inputs = np.stack([r["pred"]["input_1"][0, :] for r in records])
    expected = np.stack([r["pred"]["forward_1"][-1, 0, :] for r in records])
    measured = np.stack([r["meas"]["forward_out_1"][0, :] for r in records])
    if not (inputs.shape == expected.shape == measured.shape == (1001, 4)):
        raise ValueError("Unexpected Stanford paired-array shapes")
    if (inputs.dtype, expected.dtype, measured.dtype) != (np.dtype("complex64"), np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("Unexpected Stanford source dtypes")
    if not all(np.all(np.isfinite(a)) for a in (inputs, expected, measured)):
        raise ValueError("Nonfinite Stanford source values")

    # Preserve the original vectorized complex64 norm calculation, then promote.
    # Casting input before its norm, or computing individual row norms, changes
    # floating-point rounding and fails the prior real-projection byte gate.
    norms = np.linalg.norm(inputs, axis=1).astype(np.float64)
    if np.any(norms <= 0):
        raise ValueError("Nonpositive Stanford input norm")
    residual = np.ascontiguousarray((measured - expected) / norms[:, None], dtype=np.complex128)
    flat = np.ascontiguousarray(residual.reshape(-1), dtype=np.complex128)
    real = np.ascontiguousarray(flat.real, dtype=np.float64)
    iq = np.stack((flat.real, flat.imag))
    arrays = {
        "stanford/residual_complex_fraction.npy": flat,
        "stanford/residual_complex_by_record.npy": residual,
        "stanford/residual_real_fraction.npy": real,
    }
    report = {
        "raw_sha256": STANFORD_RAW_SHA256,
        "first_layer_shape": [1001, 4],
        "input_dtype": str(inputs.dtype), "expected_dtype": str(expected.dtype), "measured_dtype": str(measured.dtype),
        "input_norm_min": float(norms.min()), "input_norm_max": float(norms.max()),
        "input_alignment_all_layers": alignment,
        "normalization": "(measured - expected) / norm(input, axis=1), with source complex64 norm before float64 promotion",
        "real": real_statistics(flat.real), "imaginary": real_statistics(flat.imag),
        "complex_rms": float(np.sqrt(np.mean(np.abs(flat) ** 2))),
        "iq_covariance_population": np.cov(iq, bias=True).tolist(),
        "iq_correlation": float(np.corrcoef(iq)[0, 1]),
        "bias_removed": False, "extra_global_phase_alignment_applied": False,
        "real_projection_matches_prior_digest": True,
    }
    return arrays, report


def ntt_array(path: Path) -> tuple[np.ndarray, dict]:
    data = verified_bytes(path, NTT_RAW_SHA256)
    with h5py.File(io.BytesIO(data), "r") as source:
        raw_current = source["Corrected matrices"][...]
    if raw_current.shape != (2500, 6, 6) or raw_current.dtype != np.float64:
        raise ValueError("Unexpected MIT/NTT corrected current array")
    if not np.all(np.isfinite(raw_current)):
        raise ValueError("Nonfinite MIT/NTT source currents")
    current = np.maximum(raw_current, 0)
    totals = current.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Nonpositive MIT/NTT column total")
    power = current / totals
    amplitude = np.sqrt(power)
    gains = np.ascontiguousarray(np.diagonal(amplitude, axis1=1, axis2=2).reshape(-1), dtype=np.float64)
    report = {
        "raw_sha256": NTT_RAW_SHA256, "selected_array": "Corrected matrices", "raw_shape": [2500, 6, 6],
        "normalization": "J = max(raw_current, 0); P = J / sum(J, axis=1, keepdims=True); g = diagonal(sqrt(P))",
        "raw_negative_fraction": float(np.mean(raw_current < 0)),
        "diagonal_amplitude_retention": real_statistics(gains),
        "matches_prior_pool_digest": True, "mean_normalized_to_one": False,
    }
    return gains, report


def encoded_array(array: np.ndarray, expected: str) -> bytes:
    if not np.all(np.isfinite(array)):
        raise ValueError("Nonfinite extracted pool")
    output = io.BytesIO()
    np.save(output, array, allow_pickle=False)
    data = output.getvalue()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Extracted array SHA-256 mismatch: {actual}; expected {expected}. No output written; check numeric environment.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out-dir", type=Path, required=True, help="Fresh destination; existing outputs are never replaced")
    args = parser.parse_args()
    arrays, stanford_report = stanford_arrays(args.raw_root / "stanford" / "moon_experiment_fig3_meas.p")
    arrays["mit_ntt/diagonal_amplitude_retention.npy"], ntt_report = ntt_array(args.raw_root / "mit_ntt" / "Fig2.h5")
    report = {
        "status": "passed", "numpy_version": np.__version__, "h5py_version": h5py.__version__,
        "stanford": stanford_report, "mit_ntt": ntt_report, "outputs": [],
    }
    prepared = []
    for name, array in arrays.items():
        destination = args.out_dir / name
        if destination.exists():
            raise FileExistsError(f"Refusing to replace existing output: {destination}")
        data = encoded_array(array, OUTPUT_SHA256[name])
        prepared.append((destination, data))
        report["outputs"].append({"path": name, "sha256": OUTPUT_SHA256[name], "bytes": len(data), "dtype": str(array.dtype), "shape": list(array.shape)})
    report_path = args.out_dir / "extraction_report.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to replace existing output: {report_path}")
    prepared.append((report_path, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()))
    for destination, data in prepared:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
    print(json.dumps({"status": "passed", "out_dir": str(args.out_dir), "outputs": report["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
