#!/usr/bin/env python3
"""Clements compilation for the original in-house MZI primitive.

Column-vector convention:
    target = native_mesh(phases) @ diag(exp(1j * input_phase)).

``phases`` is [n/2, n, 2] with theta then phi. Its alternating column
ordering is exactly that used by onn.c: even columns pair (0,1),(2,3),...;
odd columns pair (1,2),(3,4),.... The unused final row in odd columns is
zero and mask=False. Both n and the primary tile size must be even.

The terminal phase screen is on the INPUT side because the native cell
places its external phi on the output. This screen and the singular-value
modulation are explicit additions to the original partial-unitary model.

The elimination and standard-MZI diagonal-pushing algorithm is adapted
from Strawberry Fields, Copyright 2019 Xanadu Quantum Technologies Inc.,
Apache License 2.0. See STRAWBERRYFIELDS_LICENSE.txt and the pinned source
manifest beside this file. Adaptations: sparse two-mode updates; analytical
MZI coefficients without reference-code rounding; native phase-gauge
conversion; exact alternating-column scheduling; SVD tile helpers.
The original research source is Clements et al., Optica 3, 1460 (2016),
https://doi.org/10.1364/OPTICA.3.001460.

Only decomposition is implemented here. No weight-entry quantization,
ADC model, test-data calibration, or accuracy claims are included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

TWO_PI = 2.0 * np.pi


def wrap_phase(value):
    """Equivalent principal phase in [-pi, pi); policy fixed before inference."""
    return (np.asarray(value) + np.pi) % TWO_PI - np.pi


def native_cell(theta: float, phi: float) -> np.ndarray:
    """Exact float64 analogue of precompute_mzi_plan's 2x2 transfer."""
    h = 0.5 * theta
    sh, ch = np.sin(h), np.cos(h)
    ieh = -sh + 1j * ch
    ep = np.exp(1j * phi)
    return ieh * np.array([[sh * ep, ch * ep], [ch, -sh]], dtype=np.complex128)


def full_mask(n: int) -> np.ndarray:
    if n < 2 or n % 2:
        raise ValueError("native full mesh requires an even n >= 2")
    mask = np.ones((n // 2, n), dtype=bool)
    mask[-1, 1::2] = False
    return mask


def native_mesh_matrix(phases: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    phases = np.asarray(phases, dtype=np.float64)
    n = phases.shape[1]
    if phases.shape != (n // 2, n, 2):
        raise ValueError("expected phases[n/2,n,2]")
    expected_mask = full_mask(n)
    if mask is None:
        mask = expected_mask
    if not np.array_equal(mask, expected_mask):
        raise ValueError("this compiler uses the full native alternating mesh")
    result = np.eye(n, dtype=np.complex128)
    for col in range(n):
        for row in range(n // 2 - col % 2):
            a = 2 * row + col % 2
            result[a:a+2, :] = native_cell(*phases[row, col]) @ result[a:a+2, :]
    return result


def _standard_symmetric_cells(target: np.ndarray):
    """Adapted Clements MZ elimination, then output-diagonal normalization.

    Returns cells in propagation order and output diagonal, such that
    target = diag(d) @ S_last @ ... @ S_first. S is native_cell.T.
    """
    n = target.shape[0]
    local = np.array(target, dtype=np.complex128, copy=True)
    right, left = [], []
    for k, diagonal in enumerate(range(n - 2, -1, -1)):
        if k % 2 == 0:
            for j in reversed(range(n - 1 - diagonal)):
                row, a = diagonal + j + 1, j
                x, y = local[row, a], local[row, a+1]
                if x == 0:
                    theta, phi = np.pi, 0.0
                elif y == 0:
                    theta, phi = 0.0, 0.0
                else:
                    theta = 2 * np.arctan2(abs(y), abs(x))
                    phi = np.angle(x) - np.angle(-y)
                right.append((a, float(theta), float(phi)))
                standard = native_cell(theta, phi).T
                local[:, a:a+2] = local[:, a:a+2] @ standard.conj().T
        else:
            for j in range(n - 1 - diagonal):
                b, col = diagonal + j + 1, j
                a = b - 1
                x, y = local[a, col], local[b, col]
                if y == 0:
                    theta, phi = np.pi, 0.0
                elif x == 0:
                    theta, phi = 0.0, 0.0
                else:
                    theta = 2 * np.arctan2(abs(x), abs(y))
                    phi = np.angle(y) - np.angle(x)
                left.append((a, float(theta), float(phi)))
                standard = native_cell(theta, phi).T
                local[a:a+2, :] = standard @ local[a:a+2, :]

    d = np.diag(local).copy()
    offdiagonal = local - np.diag(d)
    if np.max(np.abs(offdiagonal)) > 1e-10:
        raise RuntimeError("Clements nullification did not reach a diagonal")
    cells = list(right)
    for a, theta, phi in reversed(left):
        alpha, beta = np.angle(d[a]), np.angle(d[a+1])
        cells.append((a, theta, float(alpha - beta)))
        d[a] = np.exp(1j * (beta - phi - theta + np.pi))
        d[a+1] = np.exp(1j * (beta - theta + np.pi))
    return cells, d


def compile_unitary(target: np.ndarray, verify: bool = True) -> dict:
    """Compile a square unitary to native phases and an input phase screen.

    Principal-phase wrapping is deterministic and occurs before any later
    quantization. The caller should preserve this policy across conditions.
    No test or calibration information participates in compilation.
    """
    target = np.asarray(target, dtype=np.complex128)
    if target.ndim != 2 or target.shape[0] != target.shape[1]:
        raise ValueError("expected a square unitary")
    n = target.shape[0]
    mask = full_mask(n)
    unitary_error = float(np.max(np.abs(target @ target.conj().T - np.eye(n))))
    if unitary_error > 1e-10:
        raise ValueError(f"target is not unitary: {unitary_error:g}")
    cells, d = _standard_symmetric_cells(target)

    # Native external phase is on the output, standard external phase on
    # the input. For each pair, D_left S(theta,phi) = N(theta,phi') D_right,
    # phi'=arg(d_a/d_b), d'_a=d_b exp(i phi), d'_b=d_b.
    native = [None] * len(cells)
    for index in range(len(cells)-1, -1, -1):
        a, theta, phi = cells[index]
        da, db = d[a], d[a+1]
        native[index] = (a, theta, float(np.angle(da) - np.angle(db)))
        d[a], d[a+1] = db * np.exp(1j * phi), db

    phases = np.zeros((n // 2, n, 2), dtype=np.float64)
    used = np.zeros_like(mask)
    last_column = np.full(n, -1, dtype=int)
    for a, theta, phi in native:
        col = max(last_column[a], last_column[a+1]) + 1
        if col % 2 != a % 2:
            col += 1
        row = a // 2
        if col >= n or not mask[row, col] or used[row, col]:
            raise RuntimeError("decomposition cannot fit the native alternating layout")
        phases[row, col] = wrap_phase([theta, phi])
        used[row, col] = True
        last_column[a:a+2] = col
    if not np.array_equal(used, mask):
        raise RuntimeError("compiler did not fill each active native MZI exactly once")
    result = {
        "phases": phases,
        "input_phase": np.angle(d),
        "mask": mask,
        "unitary_error": unitary_error,
        "orientation": "target = native_mesh(phases) @ diag(exp(1j*input_phase))",
    }
    if verify:
        matrix = reconstruct_unitary(result)
        error = float(np.max(np.abs(matrix - target)))
        result["reconstruction_error"] = error
        if error > 1e-10:
            raise RuntimeError(f"native phase reconstruction failed: {error:g}")
    return result


def reconstruct_unitary(compiled: dict) -> np.ndarray:
    return native_mesh_matrix(compiled["phases"], compiled["mask"]) * np.exp(
        1j * compiled["input_phase"])[None, :]


def compile_real_tile(weight: np.ndarray, tile_size: int = 32) -> dict:
    """Compile one <=tile_size square-padded real matrix via U Sigma Vt.

    ``sigma`` is a passive amplitude vector in [0,1]; ``gain`` is the
    common electronic gain restoring the original matrix magnitude.
    Returned U and Vt each follow compile_unitary's input-screen convention.
    """
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 2 or max(weight.shape) > tile_size:
        raise ValueError("weight must be a real matrix tile no larger than tile_size")
    full_mask(tile_size)
    padded = np.zeros((tile_size, tile_size), dtype=np.float64)
    padded[:weight.shape[0], :weight.shape[1]] = weight
    u, singular, vt = np.linalg.svd(padded, full_matrices=True)
    gain = float(singular[0]) if singular[0] > 0 else 1.0
    result = {
        "u": compile_unitary(u),
        "vt": compile_unitary(vt),
        "sigma": singular / gain,
        "gain": gain,
        "original_shape": tuple(weight.shape),
        "tile_size": tile_size,
    }
    reconstructed = reconstruct_real_tile(result)
    error = float(np.max(np.abs(reconstructed - weight)))
    result["reconstruction_error"] = error
    if error > 1e-10 * max(1.0, float(np.max(np.abs(weight)))):
        raise RuntimeError(f"SVD tile reconstruction failed: {error:g}")
    return result


def reconstruct_real_tile(compiled: dict) -> np.ndarray:
    u = reconstruct_unitary(compiled["u"])
    vt = reconstruct_unitary(compiled["vt"])
    result = compiled["gain"] * (u * compiled["sigma"][None, :]) @ vt
    rows, cols = compiled["original_shape"]
    return result[:rows, :cols]


def _verify_random() -> dict:
    rng = np.random.default_rng(20261129)
    records = []
    for n in (2, 4, 8, 16, 32):
        for kind in ("identity", "orthogonal", "complex_unitary"):
            for seed in range(3):
                if kind == "identity":
                    q = np.eye(n)
                else:
                    raw = rng.normal(size=(n, n))
                    if kind == "complex_unitary":
                        raw = raw + 1j * rng.normal(size=(n, n))
                    q, _ = np.linalg.qr(raw)
                compiled = compile_unitary(q)
                records.append({"n": n, "kind": kind, "repeat": seed,
                                "max_error": compiled["reconstruction_error"],
                                "active_cells": int(compiled["mask"].sum())})
    for shape in ((32,32), (16,27), (10,32), (32,16), (1,1)):
        for kind in ("random", "zero", "rank_one"):
            w = rng.normal(size=shape)
            if kind == "zero":
                w[:] = 0
            elif kind == "rank_one":
                w = w[:, :1] @ w[:1, :]
            compiled = compile_real_tile(w)
            records.append({"shape": shape, "kind": kind,
                            "max_error": compiled["reconstruction_error"],
                            "gain": compiled["gain"]})
    return {"seed": 20261129, "cases": records,
            "all_pass": all(x["max_error"] <= 1e-10 for x in records),
            "max_error": max(x["max_error"] for x in records),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-json", type=Path, default=Path(__file__).with_name("compiler_validation.json"))
    args = parser.parse_args()
    start = time.time()
    result = _verify_random()
    result["elapsed_sec"] = time.time() - start
    args.validation_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))
