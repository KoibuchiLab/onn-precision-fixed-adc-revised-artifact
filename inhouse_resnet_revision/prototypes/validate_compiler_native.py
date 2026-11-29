#!/usr/bin/env python3
"""Independent float64 compiler/native-C checks, including pretrained tiles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from native_clements import compile_unitary, compile_real_tile, reconstruct_unitary

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "validation_native"))
from native_reference import NativeMZI


def main():
    native = NativeMZI()
    rng = np.random.default_rng(28112026)
    records = []
    for n in (2,4,8,16,32):
        for kind in ("identity", "real", "complex"):
            if kind == "identity":
                target = np.eye(n)
            else:
                a = rng.normal(size=(n,n))
                if kind == "complex":
                    a = a + 1j*rng.normal(size=(n,n))
                target, _ = np.linalg.qr(a)
            c = compile_unitary(target)
            assert np.array_equal(c["mask"], native.mask(n).astype(bool))
            for bits in (0, 6, 12, 32):
                matrix = native.matrix(c["phases"], bits=bits, mask=c["mask"])
                # The auxiliary screen is ideal here, isolating agreement of
                # exactly the original C primitive with the compiler.
                matrix = matrix * np.exp(1j*c["input_phase"])[None,:]
                plan = native.plan(c["phases"], bits=bits, mask=c["mask"])
                c_quant = {**c, "phases": plan["quantized_phases"]}
                quant_reference = reconstruct_unitary(c_quant)
                error_c_vs_reference = float(np.max(np.abs(matrix-quant_reference)))
                error_c_vs_target = float(np.max(np.abs(matrix-target)))
                if error_c_vs_reference > 1e-5:
                    raise AssertionError((n, kind, bits, error_c_vs_reference))
                if bits in (0, 32) and error_c_vs_target > 1e-5:
                    raise AssertionError((n, kind, bits, error_c_vs_target))
                records.append({"n":n,"kind":kind,"bits":bits,
                    "c_vs_float64_quantized_reference_max":error_c_vs_reference,
                    "c_vs_original_target_max":error_c_vs_target,
                    "active_cells":int(plan["active"]),"phase_scale":plan["scale"]})

    assets = ROOT.parent / "assets"
    actual = []
    for model, filename in (("resnet20", "cifar10_resnet20-4118986f.pt"),
                            ("resnet56", "cifar10_resnet56-187c023a.pt")):
        checkpoint = assets / filename
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        seen = set()
        for name, parameter in state.items():
            if parameter.ndim not in (2,4):
                continue
            w = parameter.detach().numpy().reshape(parameter.shape[0],-1).astype(np.float64)
            if w.shape in seen:
                continue
            seen.add(w.shape)
            starts = {(0,0), (((w.shape[0]-1)//32)*32, ((w.shape[1]-1)//32)*32)}
            for row,col in sorted(starts):
                tile = w[row:row+32,col:col+32]
                c = compile_real_tile(tile,32)
                mats = []
                for side in ("u","vt"):
                    cc = c[side]
                    mats.append(native.matrix(cc["phases"],bits=0,mask=cc["mask"])
                                *np.exp(1j*cc["input_phase"])[None,:])
                restored=c["gain"]*(mats[0]*c["sigma"][None,:])@mats[1]
                restored=restored[:tile.shape[0],:tile.shape[1]]
                error=float(np.max(np.abs(restored-tile)))
                if error>1e-5:
                    raise AssertionError((model,name,row,col,error))
                actual.append({"model":model,"layer":name,"weight_shape":list(w.shape),
                    "tile_start":[row,col],"tile_shape":list(tile.shape),
                    "float64_compilation_max":c["reconstruction_error"],
                    "native_float32_compilation_max":error,
                    "gain":c["gain"],"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
    result={"all_pass":True,"seed":28112026,"random_native_cases":records,
        "actual_pretrained_tile_cases":actual,
        "screen_treatment":"Ideal screen in validation only, to isolate native original MZI phase behavior.",
        "compiler_sha256":hashlib.sha256((ROOT/"native_clements.py").read_bytes()).hexdigest(),
        "validation_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "max_c_vs_float64_quantized_reference":max(r["c_vs_float64_quantized_reference_max"] for r in records),
        "max_actual_native_float32_compilation":max(r["native_float32_compilation_max"] for r in actual)}
    (ROOT/"compiler_native_validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("random_native_cases","actual_pretrained_tile_cases")},indent=2))
    print("native_cases",len(records),"actual_pretrained_tiles",len(actual))


if __name__=="__main__":
    main()
