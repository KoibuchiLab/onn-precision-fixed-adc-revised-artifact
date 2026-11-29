"""ctypes access to the actual in-house onn.c mesh and phase quantizer.

Only marshaling/build logic is implemented here.  The original C snapshot is
included without alteration by native_mzi.c.  Calls mutate the original phase
precision global and are therefore intentionally not thread-safe.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "a0ab835f0e9bbdcc7c4690964bdc9f6a28f6a7f1bba6c74f3603cd94a7b56818"


def build() -> Path:
    source = ROOT / "onn_snapshot.c"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Original C snapshot hash mismatch")
    library = ROOT / "libnative_mzi.so"
    temporary_library = ROOT / "libnative_mzi.build.so"
    command = ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", "-fopenmp",
               "-fno-fast-math", "native_mzi.c", "-lm", "-o", temporary_library.name]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    (ROOT / "build.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Native C build failed; see {ROOT / 'build.log'}")
    temporary_library.replace(library)
    manifest = {
        "source_repository": "https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact",
        "source_commit": "4f25499b4ff59964d05cd26442b6a28cad693ec9",
        "source_path": "code/inhouse/onn.c",
        "source_sha256": SOURCE_SHA256,
        "snapshot_unmodified": True,
        "wrapper_sha256": hashlib.sha256((ROOT / "native_mzi.c").read_bytes()).hexdigest(),
        "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "command": command,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "scope": "Native phase quantizer, native mask, native 2x2 transfers and complex forward only; DAC/ADC, noise and activation bypassed.",
    }
    (ROOT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return library


class NativeMZI:
    def __init__(self, rebuild: bool = False, library_override: Path | None = None):
        library = library_override or (ROOT / "libnative_mzi.so")
        if library_override is None and (rebuild or not library.exists()):
            library = build()
        if hashlib.sha256((ROOT / "onn_snapshot.c").read_bytes()).hexdigest() != SOURCE_SHA256:
            raise RuntimeError("Original C source changed")
        self.lib = C.CDLL(str(library))
        self.fp = C.POINTER(C.c_float)
        self.ip = C.POINTER(C.c_int)
        for name, args in {
            "native_mzi_set_threads": [C.c_int],
            "native_mzi_mask": [C.c_int, C.c_int, C.c_int, self.ip],
            "native_mzi_quantize": [C.c_int, self.fp, C.c_float, C.c_int, self.fp],
            "native_mzi_bfp_scale": [C.c_int, self.fp, self.fp],
            "native_mzi_adc": [C.c_int, C.c_int, self.fp, C.c_float, C.c_int, self.fp, C.POINTER(C.c_double)],
            "native_mzi_quantized_phases": [C.c_int, C.c_int, self.fp, self.ip, self.fp],
            "native_mzi_plan": [C.c_int, C.c_int, self.fp, self.ip, self.ip, self.fp],
            "native_mzi_forward": [C.c_int, C.c_int, C.c_int, self.fp, self.ip, self.fp, self.fp],
        }.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, C.c_int
        self.lib.native_mzi_phase_scale.argtypes = [C.c_int, self.fp, self.ip]
        self.lib.native_mzi_phase_scale.restype = C.c_float
        self.lib.native_mzi_set_threads(1)

    def _float(self, array):
        return array.ctypes.data_as(self.fp)

    def _int(self, array):
        return array.ctypes.data_as(self.ip)

    def mask(self, n: int, n0: int | None = None, n1: int | None = None) -> np.ndarray:
        if n < 2 or n % 2:
            raise ValueError("Native topology requires even n >= 2")
        result = np.zeros((n // 2, n), dtype=np.int32)
        count = self.lib.native_mzi_mask(n, n0 or n, n1 or n, self._int(result))
        if count < 0:
            raise ValueError("Invalid native mask dimensions")
        return result

    def _inputs(self, phases, mask):
        phases = np.ascontiguousarray(phases, dtype=np.float32)
        if phases.ndim != 3 or phases.shape[-1] != 2:
            raise ValueError("phases must have shape [n/2,n,2], final order theta,phi")
        n = phases.shape[1]
        if n < 2 or n % 2 or phases.shape[0] != n // 2 or not np.isfinite(phases).all():
            raise ValueError("Invalid or nonfinite phase array")
        mask = self.mask(n) if mask is None else np.ascontiguousarray(mask, dtype=np.int32)
        if mask.shape != phases.shape[:2]:
            raise ValueError("Mask shape differs from phase shape")
        return phases, mask, n

    def quantize(self, values, scale: float, bits: int) -> np.ndarray:
        values = np.ascontiguousarray(values, dtype=np.float32)
        result = np.empty_like(values)
        code = self.lib.native_mzi_quantize(values.size, self._float(values), scale, bits, self._float(result))
        if code:
            raise ValueError(f"Native quantizer rejected arguments ({code})")
        return result

    def plan(self, phases, bits: int = 6, mask=None) -> dict:
        phases, mask, n = self._inputs(phases, mask)
        quantized = np.empty_like(phases)
        code = self.lib.native_mzi_quantized_phases(n, bits, self._float(phases), self._int(mask), self._float(quantized))
        if code:
            raise ValueError(f"Native phase quantizer rejected arguments ({code})")
        maximum = n * (n - 1) // 2
        topology = np.empty((maximum, 4), dtype=np.int32)
        blocks = np.empty((maximum, 2, 2), dtype=np.complex64)
        active = self.lib.native_mzi_plan(n, bits, self._float(phases), self._int(mask), self._int(topology), self._float(blocks.view(np.float32)))
        if active < 0:
            raise ValueError(f"Native plan rejected arguments ({active})")
        return {"scale": float(self.lib.native_mzi_phase_scale(n, self._float(phases), self._int(mask))),
                "quantized_phases": quantized, "mask": mask, "active": active,
                "topology": topology[:active].copy(), "blocks": blocks[:active].copy()}

    def bfp_scale(self, maximum) -> np.ndarray:
        maximum = np.ascontiguousarray(maximum, dtype=np.float32)
        if not np.isfinite(maximum).all() or (maximum < 0).any():
            raise ValueError("BFP maxima must be finite nonnegative numbers")
        result = np.empty_like(maximum)
        code = self.lib.native_mzi_bfp_scale(maximum.size, self._float(maximum), self._float(result))
        if code:
            raise ValueError(f"Native BFP scale rejected arguments ({code})")
        return result

    def adc(self, x, full_scale: float, bits: int) -> tuple[np.ndarray, dict]:
        x = np.ascontiguousarray(x, dtype=np.complex64)
        one_vector = x.ndim == 1
        if one_vector:
            x = x[None, :]
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("ADC inputs must be finite complex64 [batch,n] or [n]")
        result = np.empty_like(x)
        stats = np.zeros(4, dtype=np.float64)
        code = self.lib.native_mzi_adc(x.shape[1], len(x), self._float(x.view(np.float32)),
            full_scale, bits, self._float(result.view(np.float32)), stats.ctypes.data_as(C.POINTER(C.c_double)))
        if code:
            raise ValueError(f"Native ADC rejected arguments ({code})")
        counts = dict(total=int(stats[0]), clipped=int(stats[1]), signal_sq_sum=float(stats[2]), error_sq_sum=float(stats[3]))
        return (result[0] if one_vector else result), counts

    def forward(self, phases, x, bits: int = 6, mask=None) -> np.ndarray:
        phases, mask, n = self._inputs(phases, mask)
        x = np.ascontiguousarray(x, dtype=np.complex64)
        one_vector = x.ndim == 1
        if one_vector:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != n or not np.isfinite(x).all():
            raise ValueError("Inputs must be finite complex64 [batch,n] or [n]")
        result = np.empty_like(x)
        code = self.lib.native_mzi_forward(n, len(x), bits, self._float(phases), self._int(mask),
            self._float(x.view(np.float32)), self._float(result.view(np.float32)))
        if code:
            raise ValueError(f"Native forward rejected arguments ({code})")
        return result[0] if one_vector else result

    def matrix(self, phases, bits: int = 6, mask=None) -> np.ndarray:
        """Return native column-transfer matrix M for y_column = M @ x_column.

        External diagonal phase screens or gains are not included.  A compiled
        input phase screen is applied by multiplying M's columns by its phasors.
        """
        n = np.asarray(phases).shape[1]
        basis = np.eye(n, dtype=np.complex64)
        return self.forward(phases, basis, bits=bits, mask=mask).T.copy()


if __name__ == "__main__":
    print(build())
