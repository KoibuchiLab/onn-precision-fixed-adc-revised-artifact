"""Native fixed-gain extension; all build products stay in this directory."""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
from common import ROOT as BASE,sha256,write_json

HERE=Path(__file__).resolve().parent

def build_command():
    # CPU target selection permits hardware nearest-even instructions; no
    # fast-math reassociation or fused arithmetic is enabled.
    return ['gcc','-O3','-march=native','-std=gnu11','-shared','-fPIC','-fopenmp',
            '-fno-fast-math','-ffp-contract=off','native_gain_kernel.c','-lm',
            '-o','libnative_mit_ntt.so']

def source_hashes():
    return {'native_gain_kernel.c':sha256(HERE/'native_gain_kernel.c'),
            '../../inhouse_resnet_revision/fast_native.c':sha256(BASE/'fast_native.c'),
            '../../inhouse_resnet_revision/validation_native/onn_snapshot.c':sha256(BASE/'validation_native/onn_snapshot.c')}

def build():
    library=HERE/'libnative_mit_ntt.so'
    command=build_command()
    result=subprocess.run(command,cwd=HERE,capture_output=True,text=True)
    (HERE/'native_build.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Native gain kernel build failed; inspect native_build.log')
    write_json(HERE/'native_build_provenance.json',dict(command=command,source_sha256=source_hashes(),
               library_sha256=sha256(library),compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
               scope='Original native BFP and quantizer; one float32 gain per tile output port before ADC, shared on I/Q.'))
    return library

class FastNative:
    def __init__(self,threads=4,rebuild=False):
        self.threads=int(threads)
        library=HERE/'libnative_mit_ntt.so';provenance=HERE/'native_build_provenance.json'
        rebuild=rebuild or not library.exists() or not provenance.exists()
        if not rebuild:
            p=json.loads(provenance.read_text())
            rebuild=(p['source_sha256']!=source_hashes() or p['library_sha256']!=sha256(library)
                     or p['command']!=build_command())
        if rebuild:library=build()
        self.lib=C.CDLL(str(library))
        self.lib.fast_bfp_residual.argtypes=[C.c_int64,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
        self.lib.fast_bfp_residual.restype=C.c_int
        args=[C.c_int64,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_float,C.c_int,C.c_int,C.c_int]
        self.lib.fast_adc_accumulate.argtypes=args+[C.c_void_p]
        self.lib.fast_adc_accumulate.restype=C.c_int
        self.lib.fast_adc_gain_accumulate.argtypes=args+[C.c_void_p,C.c_void_p]
        self.lib.fast_adc_gain_accumulate.restype=C.c_int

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

    def accumulate(self,raw,gains,alpha,out,tile_size,adc_range,bits,digitize,measurement_gains=None):
        input_tiles,vectors,channels=raw.shape;output_tiles=gains.shape[0]
        if channels!=output_tiles*tile_size*2 or gains.shape[1]!=input_tiles or out.numel()!=vectors*channels:
            raise ValueError('Native tile shape mismatch')
        stats=np.zeros(4,dtype=np.float64)
        args=[vectors,output_tiles,input_tiles,tile_size,self.ptr(raw),self.ptr(gains),
              self.ptr(alpha),self.ptr(out),adc_range if digitize else 1.,bits,int(digitize),self.threads]
        if measurement_gains is None:
            status=self.lib.fast_adc_accumulate(*args,C.c_void_p(stats.ctypes.data))
        else:
            if tuple(measurement_gains.shape)!=(input_tiles,output_tiles,tile_size):
                raise ValueError('Measurement gain shape mismatch')
            status=self.lib.fast_adc_gain_accumulate(*args,self.ptr(measurement_gains),C.c_void_p(stats.ctypes.data))
        if status:raise RuntimeError(f'native ADC kernel returned {status}')
        return dict(total=int(stats[0]),clipped=int(stats[1]),signal_sq_sum=float(stats[2]),error_sq_sum=float(stats[3]))

if __name__=='__main__':print(build())
