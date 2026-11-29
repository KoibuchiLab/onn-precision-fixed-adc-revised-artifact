"""Frozen MIT/NTT static amplitude-gain sampler for the ResNet extension.

This module has no PyTorch dependency.  Draws depend only on the declared
physical/logical output identity and realization, never q, pass, image,
activation, prediction, accuracy, or execution batch size.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np


SAMPLER_VERSION = "mit_ntt_resnet_static_gain_v1"
POOL_SHA256 = "954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0"
POOL_SIZE = 15000
REALIZATION_SEEDS = (2026112901, 2026112902, 2026112903)
SIMULATORS = ("inhouse", "torchonn_compatible")
MODELS = ("resnet20", "resnet56")
DEFAULT_POOL = (Path(__file__).resolve().parent.parent
                / "inhouse_empirical_revision/noise_sources/mit_ntt/diagonal_amplitude_retention.npy")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(array: np.ndarray, dtype: str) -> str:
    """Hash canonical little-endian contiguous bytes, not an NPY container."""
    return hashlib.sha256(np.asarray(array, dtype=dtype, order="C").tobytes(order="C")).hexdigest()


def load_pool(pool_path: str | Path | None = None) -> np.ndarray:
    path = DEFAULT_POOL if pool_path is None else Path(pool_path)
    observed_hash = sha256_file(path)
    if observed_hash != POOL_SHA256:
        raise ValueError(f"MIT/NTT source pool SHA256 mismatch: {path}")
    pool = np.load(path, allow_pickle=False)
    if pool.dtype != np.dtype("float64") or pool.shape != (POOL_SIZE,):
        raise ValueError("Expected the frozen float64 MIT/NTT pool of 15000 gains")
    if not np.all(np.isfinite(pool)) or np.any(pool <= 0.0) or np.any(pool > 1.0):
        raise ValueError("Source gains must be finite and in (0,1]")
    return pool


def sample_gains(shape: Sequence[int], model: str, simulator: str, layer: str,
                 seed: int, environment: str, pool_path: str | Path | None = None
                 ) -> tuple[np.ndarray, dict]:
    """Return contiguous float32 gains and a fully reconstructible JSON record.

    Native shape is (input_tiles, output_tiles, 32), shared by I and Q.
    Materialized shape is (output_channels,).  Clean returns exact ones;
    its canonical seed is zero and it does not draw from the empirical pool.
    For mit_ntt the pool's float64 values are selected without rescaling or
    mean normalization, then cast exactly once to float32 for inference.
    """
    shape = tuple(int(v) for v in shape)
    if not shape or any(v <= 0 for v in shape):
        raise ValueError("Gain shape must contain positive dimensions")
    if model not in MODELS or simulator not in SIMULATORS:
        raise ValueError("Unknown model or simulator identity")
    if not isinstance(layer, str) or not layer:
        raise ValueError("A nonempty stable layer name is required")
    if simulator == "inhouse" and (len(shape) != 3 or shape[-1] != 32):
        raise ValueError("In-house gains require shape (input_tiles,output_tiles,32)")
    if simulator == "torchonn_compatible" and len(shape) != 1:
        raise ValueError("Materialized gains require shape (output_channels,)")
    if environment not in ("clean", "mit_ntt"):
        raise ValueError("Environment must be clean or mit_ntt")
    canonical_seed = 0 if environment == "clean" else int(seed)
    if environment == "mit_ntt" and canonical_seed not in REALIZATION_SEEDS:
        raise ValueError("The gain realization seed is outside the frozen three-seed protocol")
    identity = {
        "sampler_version": SAMPLER_VERSION,
        "environment": environment,
        "model": model,
        "simulator": simulator,
        "layer": layer,
        "shape": list(shape),
        "realization_seed": canonical_seed,
        "source_pool_sha256": POOL_SHA256 if environment == "mit_ntt" else None,
    }
    key = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    key_digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    # An explicitly ordered 128-bit integer seed avoids platform-dependent
    # Python hash randomization and np.random's implicit global state.
    pcg64_seed = int.from_bytes(bytes.fromhex(key_digest)[:16], byteorder="big")
    if environment == "mit_ntt":
        pool = load_pool(pool_path)
        rng = np.random.Generator(np.random.PCG64(pcg64_seed))
        indices = rng.integers(0, len(pool), size=shape, dtype=np.int64)
        selected64 = np.ascontiguousarray(pool[indices], dtype=np.float64)
    else:
        indices = None
        selected64 = np.ones(shape, dtype=np.float64)
    selected32 = np.ascontiguousarray(selected64.astype(np.float32))
    metadata = {
        **identity,
        "canonical_key_json": key,
        "identity_sha256": key_digest,
        "rng": "numpy.random.Generator(numpy.random.PCG64(seed128))" if environment == "mit_ntt" else "not used",
        "pcg64_seed128_hex": f"{pcg64_seed:032x}" if environment == "mit_ntt" else None,
        "numpy_version": np.__version__,
        "source_pool_size": POOL_SIZE if environment == "mit_ntt" else 0,
        "indices_c_order": indices.ravel(order="C").tolist() if indices is not None else None,
        "indices_le_int64_sha256": array_sha256(indices, "<i8") if indices is not None else None,
        "selected_gain_float64_c_order": selected64.ravel(order="C").tolist(),
        "selected_gain_le_float64_sha256": array_sha256(selected64, "<f8"),
        "inference_gain_le_float32_sha256": array_sha256(selected32, "<f4"),
        "inference_dtype": "float32",
        "scale_factor": 1.0,
        "mean_renormalization": False,
        "gain_count": int(selected32.size),
        "shared_across": ["images", "spatial_positions", "q", "residual_passes", "methods", "batch_size"],
        "native_same_gain_for_real_and_imaginary": simulator == "inhouse",
    }
    return selected32, metadata
