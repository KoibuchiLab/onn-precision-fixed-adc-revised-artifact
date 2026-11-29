"""Independent native-C gates for topology, phases, complex propagation and ADC.

These gates are intentionally separate from the network compiler.  NumPy is
used for an independent reconstruction; no C-produced block matrices are used
to generate its expected forward values.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from native_reference import NativeMZI, ROOT, SOURCE_SHA256


def scalar_quantizer_array(values, scale, bits):
    values = np.asarray(values, dtype=np.float32)
    scale = np.float32(scale)
    if bits <= 0:
        return values.copy()
    if scale < np.float32(1e-12):
        return np.zeros_like(values)
    limit = float(2 ** (min(bits, 32) - 1) - 1)
    code = np.clip(np.rint(values.astype(np.float64) / float(scale) * limit), -limit, limit)
    return (float(scale) * code / limit).astype(np.float32)


def python_forward(phases, mask, x, bits):
    n = phases.shape[1]
    scale = np.max(np.abs(phases[mask != 0])) if np.any(mask) else np.float32(0)
    qp = scalar_quantizer_array(phases, scale, bits)
    y = np.asarray(x, dtype=np.complex64).copy()
    for column in range(n):
        for row in range(n // 2 - (column % 2)):
            if not mask[row, column]:
                continue
            theta, phi = qp[row, column]
            half = np.float32(theta * np.float32(.5))
            sh, ch = np.sin(half), np.cos(half)
            ieh = np.complex64(complex(-float(sh), float(ch)))
            phasor = np.complex64(complex(float(np.cos(phi)), float(np.sin(phi))))
            a = np.complex64(ieh * sh)
            b = np.complex64(ieh * ch)
            if abs(phi) > np.float32(1e-12):
                a, b = np.complex64(a * phasor), np.complex64(b * phasor)
            c, d = np.complex64(ieh * ch), np.complex64(-ieh * sh)
            j = 2 * row + (column % 2)
            x0, x1 = y[:, j].copy(), y[:, j + 1].copy()
            y[:, j], y[:, j + 1] = a * x0 + b * x1, c * x0 + d * x1
    return y


def main():
    native = NativeMZI()
    rng = np.random.default_rng(20261129)
    phase_cases = []
    for bits in (0, 6, 12, 32):
        scale = np.float32(31 if bits == 6 else 7.123)
        if bits:
            limit = 2 ** (bits - 1) - 1
            raw = ((np.arange(-20, 21, dtype=np.float64) + .5) * float(scale) / limit).astype(np.float32)
        else:
            raw = rng.normal(size=41).astype(np.float32)
        values = np.concatenate((raw, np.nextafter(raw, np.float32(np.inf)), np.nextafter(raw, np.float32(-np.inf)),
                                 np.array([-100, -scale, 0, scale, 100], dtype=np.float32)))
        actual = native.quantize(values, scale, bits)
        expected = scalar_quantizer_array(values, scale, bits)
        assert np.array_equal(actual, expected), f"phase rounding differs at q={bits}"
        phase_cases.append({"bits": bits, "boundary_and_neighbor_values": int(values.size), "bitwise_equal": True})
    # Exactly representable half-integer codes confirm default ties-to-even.
    ties = np.array([-.5, .5, 1.5, 2.5, -1.5, -2.5], dtype=np.float32)
    assert np.array_equal(native.quantize(ties, 31, 6), np.array([0, 0, 2, 2, -2, -2], dtype=np.float32))

    mesh_cases = []
    for n in (2, 4, 8, 32):
        phases = rng.uniform(-6.2, 6.2, (n // 2, n, 2)).astype(np.float32)
        for n1 in sorted(set((n, max(1, n // 2)))):
            mask = native.mask(n, n0=n, n1=n1)
            assert not mask[-1, 1::2].any()
            expected_topology = []
            for col in range(n):
                for row in range(n // 2 - col % 2):
                    if mask[row, col]:
                        expected_topology.append([row, col, 2 * row + col % 2, 2 * row + col % 2 + 1])
            x = (rng.normal(size=(7, n)) + 1j * rng.normal(size=(7, n))).astype(np.complex64)
            # Inactive oversized phases must not change the global active scale.
            phases_test = phases.copy()
            phases_test[mask == 0] = 2000
            for bits in (0, 6, 12, 32):
                info = native.plan(phases_test, bits=bits, mask=mask)
                assert np.array_equal(info["topology"], np.array(expected_topology, dtype=np.int32))
                if n1 == n:
                    assert info["active"] == n * (n - 1) // 2
                assert info["scale"] == float(np.abs(phases_test[mask != 0]).max())
                expected_q = scalar_quantizer_array(phases_test, info["scale"], bits)
                assert np.array_equal(info["quantized_phases"][mask != 0], expected_q[mask != 0])
                actual = native.forward(phases_test, x, bits=bits, mask=mask)
                expected = python_forward(phases_test, mask, x, bits)
                error = float(np.max(np.abs(actual - expected)))
                assert error < 2e-5, (n, n1, bits, error)
                matrix = native.matrix(phases_test, bits=bits, mask=mask)
                matrix_error = float(np.max(np.abs(actual - x @ matrix.T)))
                assert matrix_error < 2e-5
                unitary_error = float(np.max(np.abs(matrix.conj().T @ matrix - np.eye(n))))
                assert unitary_error < 2e-5
                mesh_cases.append({"n": n, "n1": n1, "bits": bits, "active_cells": info["active"],
                                   "max_complex_error": error, "basis_matrix_error": matrix_error,
                                   "unitarity_error": unitary_error})

    # Output-row phase orientation: theta=0, phi=pi/2 sends first input to
    # second output with i, while second input to first output becomes -1.
    phases = np.zeros((1, 2, 2), dtype=np.float32)
    phases[0, 0, 1] = np.float32(np.pi / 2)
    oriented = native.matrix(phases, bits=0)
    assert np.max(np.abs(oriented - np.array([[0, -1], [1j, 0]]))) < 2e-7

    # Native ADC's complex components, clipping counts, and double statistics.
    x = (rng.normal(size=(11, 17)) + 1j * rng.normal(size=(11, 17))).astype(np.complex64)
    adc_cases = []
    for bits in (4, 6, 12, 32):
        scale = np.float32(.73)
        actual, stats = native.adc(x, float(scale), bits)
        expected = scalar_quantizer_array(x.real, scale, bits) + 1j * scalar_quantizer_array(x.imag, scale, bits)
        assert np.array_equal(actual, expected)
        assert stats["total"] == x.size * 2
        assert stats["clipped"] == int((np.abs(x.real) > scale).sum() + (np.abs(x.imag) > scale).sum())
        signal = float(np.square(x.real.astype(np.float64)).sum() + np.square(x.imag.astype(np.float64)).sum())
        er = (actual.real - x.real).astype(np.float64)
        ei = (actual.imag - x.imag).astype(np.float64)
        error = float(np.square(er).sum() + np.square(ei).sum())
        assert abs(stats["signal_sq_sum"] - signal) < 1e-10
        assert abs(stats["error_sq_sum"] - error) < 1e-10
        adc_cases.append({"bits": bits, "bitwise_equal": True, **stats})

    maxima = np.array([0, 1e-13, 1e-12, .125, .126, .999, 1, 1.001, 3.9, 4, 4.001], dtype=np.float32)
    bfp = native.bfp_scale(maxima)
    expected_bfp = np.ones_like(maxima)
    nonzero = maxima >= np.float32(1e-12)
    expected_bfp[nonzero] = np.exp2(np.ceil(np.log2(maxima[nonzero])))
    assert np.array_equal(bfp, expected_bfp)
    result = {"status": "passed", "source_sha256": SOURCE_SHA256, "seed": 20261129,
              "quantization_cases": phase_cases, "mesh_cases": mesh_cases, "adc_cases": adc_cases,
              "bfp_scale_bitwise_equal": True, "output_row_phase_orientation_confirmed": True,
              "scope": "Native primitive and interfaces, not classifier accuracy or compiler reconstruction."}
    (ROOT / "validation_native.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "mesh_cases": len(mesh_cases),
                      "maximum_mesh_error": max(row["max_complex_error"] for row in mesh_cases),
                      "phase_quantization_and_ADC_bitwise_equal": True}))


if __name__ == "__main__":
    main()
