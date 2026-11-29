"""CPU buffers for fused calls to the original in-house quantizer/BFP scale."""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
from common import ROOT,sha256,write_json

def build():
    library=ROOT/'libfast_inhouse.so'
    command=['gcc','-O3','-std=gnu11','-shared','-fPIC','-fopenmp','-fno-fast-math','-ffp-contract=off',
             'fast_native.c','-lm','-o',library.name]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    (ROOT/'fast_native_build.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Native inference kernel build failed; use Linux/WSL with GCC or --engine python')
    write_json(ROOT/'fast_native_provenance.json',dict(command=command,source_sha256=sha256(ROOT/'fast_native.c'),
               original_c_sha256=sha256(ROOT/'validation_native/onn_snapshot.c'),
               library_sha256=sha256(library),compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
               scope='Original C scalar quantizer and BFP scale; fused newly specified digital tile gains and accumulation.'))
    return library

class FastNative:
    def __init__(self,threads=4,rebuild=False):
        self.threads=int(threads)
        library=ROOT/'libfast_inhouse.so'
        provenance=ROOT/'fast_native_provenance.json'
        rebuild=rebuild or not library.exists() or not provenance.exists()
        if not rebuild:
            p=json.loads(provenance.read_text())
            rebuild=p['source_sha256']!=sha256(ROOT/'fast_native.c') or p['original_c_sha256']!=sha256(ROOT/'validation_native/onn_snapshot.c')
        if rebuild:library=build()
        self.lib=C.CDLL(str(library))
        self.lib.fast_bfp_residual.argtypes=[C.c_int64,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
        self.lib.fast_bfp_residual.restype=C.c_int
        self.lib.fast_adc_accumulate.argtypes=[C.c_int64,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_float,C.c_int,C.c_int,C.c_int,C.c_void_p]
        self.lib.fast_adc_accumulate.restype=C.c_int

    @staticmethod
    def ptr(tensor):
        if tensor.dtype!=torch.float32 or tensor.device.type!='cpu' or not tensor.is_contiguous():
            raise ValueError('Native kernel requires contiguous CPU float32 tensors')
        return C.c_void_p(tensor.data_ptr())

    def residual(self,residual,bits):
        width=residual.shape[-1];vectors=residual.numel()//width
        mantissa=torch.empty_like(residual);alpha=torch.empty((*residual.shape[:-1],1),dtype=torch.float32)
        status=self.lib.fast_bfp_residual(vectors,width,bits,self.ptr(residual),self.ptr(mantissa),self.ptr(alpha),self.threads)
        if status:raise RuntimeError(f'native BFP kernel returned {status}')
        return mantissa,alpha

    def accumulate(self,raw,gains,alpha,out,tile_size,adc_range,bits,digitize):
        input_tiles,vectors,channels=raw.shape;output_tiles=gains.shape[0]
        if channels!=output_tiles*tile_size*2 or gains.shape[1]!=input_tiles or out.numel()!=vectors*channels:
            raise ValueError('Native tile shape mismatch')
        stats=np.zeros(4,dtype=np.float64)
        status=self.lib.fast_adc_accumulate(vectors,output_tiles,input_tiles,tile_size,self.ptr(raw),self.ptr(gains),
                self.ptr(alpha),self.ptr(out),adc_range if digitize else 1.,bits,int(digitize),self.threads,C.c_void_p(stats.ctypes.data))
        if status:raise RuntimeError(f'native ADC kernel returned {status}')
        return dict(total=int(stats[0]),clipped=int(stats[1]),signal_sq_sum=float(stats[2]),error_sq_sum=float(stats[3]))

if __name__=='__main__':print(build())
