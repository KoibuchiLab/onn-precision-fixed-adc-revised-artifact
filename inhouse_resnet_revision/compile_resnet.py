#!/usr/bin/env python3
"""Compile every real ResNet matrix tile into native-C in-house MZI meshes.

Each 32x32 tile is W=g U diag(s/g) V^T. U and V^T are synthesized into the
original alternating-column MZI primitive plus explicit input phase screens.
ALL mesh transfer matrices below are evaluated by the unmodified native C
source, not by entrywise weight quantization. Singular attenuation is ideal.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from common import ROOT, load_model, sha256, write_json
from prototypes.native_clements import compile_unitary
from validation_native.native_reference import NativeMZI

PHASE_BITS = (0, 6, 12)

def native_unitary(compiled, native, bits):
    phases = np.asarray(compiled['phases'], dtype=np.float32)
    screen = np.asarray(compiled['input_phase'], dtype=np.float32)
    screen_scale = float(np.max(np.abs(screen)))
    screen_q = native.quantize(screen, screen_scale, bits)
    # Rows of native.forward(I) are output vectors for basis INPUTS.
    transfer = native.forward(phases, np.eye(phases.shape[1], dtype=np.complex64),
                              bits=bits, mask=compiled['mask']).T
    return np.asarray(transfer * np.exp(1j * screen_q).astype(np.complex64)[None, :], dtype=np.complex64)

def compile_layer(layer, name, tile_size, native):
    weight = layer.weight.detach().cpu().numpy().reshape(layer.weight.shape[0], -1)
    rows, cols = weight.shape
    output_tiles, input_tiles = (rows+tile_size-1)//tile_size, (cols+tile_size-1)//tile_size
    shape = (output_tiles, input_tiles, tile_size, tile_size)
    optical = {bits: np.zeros(shape, dtype=np.complex64) for bits in PHASE_BITS}
    gains = np.zeros((output_tiles,input_tiles), dtype=np.float32)
    singular = np.zeros((output_tiles,input_tiles,tile_size), dtype=np.float32)
    phase_shape = (output_tiles,input_tiles,2,tile_size//2,tile_size,2)
    phases = np.zeros(phase_shape, dtype=np.float32)
    screens = np.zeros((output_tiles,input_tiles,2,tile_size), dtype=np.float32)
    matrix_errors = {bits: [] for bits in PHASE_BITS}
    max_compiler_error = 0.0
    max_unitary_native_error = 0.0
    max_ideal_tile_error = 0.0
    imag_power = {bits: 0.0 for bits in PHASE_BITS}
    target_power = float(np.sum(weight.astype(np.float64)**2))
    error_power = {bits: 0.0 for bits in PHASE_BITS}
    for ro in range(output_tiles):
        for ci in range(input_tiles):
            target = np.zeros((tile_size,tile_size), dtype=np.float64)
            block = weight[ro*tile_size:(ro+1)*tile_size, ci*tile_size:(ci+1)*tile_size]
            target[:block.shape[0],:block.shape[1]] = block
            u, s, vt = np.linalg.svd(target, full_matrices=True)
            gain = float(s[0]) if s.size and s[0] > 0 else 1.0
            normalized = np.asarray(s/gain, dtype=np.float32)
            gains[ro,ci] = gain; singular[ro,ci] = normalized
            us = compile_unitary(u); vs = compile_unitary(vt)
            max_compiler_error = max(max_compiler_error,float(us['reconstruction_error']),float(vs['reconstruction_error']))
            phases[ro,ci,0], phases[ro,ci,1] = us['phases'], vs['phases']
            screens[ro,ci,0], screens[ro,ci,1] = us['input_phase'], vs['input_phase']
            for bits in PHASE_BITS:
                uq, vq = native_unitary(us,native,bits), native_unitary(vs,native,bits)
                if bits == 0:
                    max_unitary_native_error = max(max_unitary_native_error,float(np.max(np.abs(uq-u))),float(np.max(np.abs(vq-vt))))
                op = np.asarray((uq * normalized[None,:]) @ vq, dtype=np.complex64)
                optical[bits][ro,ci] = op
                effective = op.astype(np.complex128) * float(gains[ro,ci])
                err = effective - target
                error_power[bits] += float(np.sum(np.abs(err)**2))
                imag_power[bits] += float(np.sum(effective.imag**2))
                if bits == 0: max_ideal_tile_error = max(max_ideal_tile_error,float(np.max(np.abs(err))))
    if max_compiler_error > 1e-9 or max_ideal_tile_error > 2e-4:
        raise RuntimeError(f'{name}: reconstruction failed: compiler={max_compiler_error}, native={max_ideal_tile_error}')
    payload = dict(gains=gains, singular_attenuation=singular, phases=phases, input_phases=screens,
                   mask=native.mask(tile_size), original_weight=weight,
                   **{f'optical_phase{bits}': value for bits,value in optical.items()})
    info = dict(name=name, rows=rows, cols=cols, output_tiles=output_tiles, input_tiles=input_tiles,
                tiles=output_tiles*input_tiles, unitary_meshes=2*output_tiles*input_tiles,
                phase_controls_per_mesh=tile_size*(tile_size-1), input_phase_controls_per_mesh=tile_size,
                compiler_max_abs_error=max_compiler_error, native_unitary_max_abs_error=max_unitary_native_error,
                native_ideal_tile_max_abs_error=max_ideal_tile_error,
                complex_relative_frobenius_error={str(bits): (error_power[bits]/max(target_power,1e-300))**.5 for bits in PHASE_BITS},
                imaginary_relative_frobenius_norm={str(bits): (imag_power[bits]/max(target_power,1e-300))**.5 for bits in PHASE_BITS})
    return payload, info

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['resnet20','resnet56'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tile-size',type=int,default=32)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.tile_size < 2 or args.tile_size%2: raise ValueError('tile must be positive even')
    torch.set_num_threads(args.threads)
    native=NativeMZI()
    model,checkpoint=load_model(args.model)
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter(); layers=[]
    for name, layer in model.named_modules():
        if not isinstance(layer,(nn.Conv2d,nn.Linear)): continue
        payload,info=compile_layer(layer,name,args.tile_size,native)
        file=args.out/(name.replace('.','__')+'.npz')
        np.savez_compressed(file,**payload)
        info.update(file=file.name,sha256=sha256(file))
        layers.append(info)
        print(f"COMPILE {args.model} {name} tiles={info['tiles']} ideal_max={info['native_ideal_tile_max_abs_error']:.3g} p6_rel={info['complex_relative_frobenius_error']['6']:.3g} elapsed={time.perf_counter()-start:.1f}s",flush=True)
    manifest=dict(model=args.model,tile_size=args.tile_size,phase_bits=list(PHASE_BITS),
                  checkpoint_sha256=sha256(checkpoint),model_source_sha256=sha256(ROOT/'assets/resnet.py'),
                  compiler_source_sha256=sha256(Path(__file__)),clements_source_sha256=sha256(ROOT/'prototypes/native_clements.py'),
                  native_source_sha256=sha256(ROOT/'validation_native/onn_snapshot.c'),
                  native_wrapper_sha256=sha256(ROOT/'validation_native/native_mzi.c'),
                  native_binding_sha256=sha256(ROOT/'validation_native/native_reference.py'),
                  native_library_sha256=sha256(ROOT/'validation_native/libnative_mzi.so'),
                  numpy_version=np.__version__,torch_version=torch.__version__,layers=layers,
                  tile_count=sum(x['tiles'] for x in layers),unitary_mesh_count=sum(x['unitary_meshes'] for x in layers),
                  elapsed_seconds=time.perf_counter()-start,
                  mapping='Wtile=g U diag(s/g) Vt; native-C full32port meshes plus quantized inputphase screens; ideal attenuation',
                  matrix_cache='Static quantized mesh transfer matrices are constructed by native C on basis vectors. No entrywise effective-weight quantization.')
    write_json(args.out/'manifest.json',manifest)
    print(f"COMPILATION COMPLETE {args.model} meshes={manifest['unitary_mesh_count']} seconds={manifest['elapsed_seconds']:.1f}",flush=True)

if __name__=='__main__': main()
