"""Actual native C numerics for the original three-layer complex ONN.

The snapshot is unchanged. Added adapters expose its quantizer, BFP scale,
AIST activation and power readout, with explicit empirical pre-ADC hooks.
The wrapper has process-global native settings; do not call concurrently.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from native.native_reference import NativeMZI, SOURCE_SHA256

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build():
    inputs = {name:sha256(ROOT/name) for name in
              ('native_ops.c','native/native_mzi.c','native/onn_snapshot.c')}
    if inputs['native/onn_snapshot.c'] != SOURCE_SHA256:
        raise RuntimeError('Unmodified native C source hash mismatch')
    library = ROOT/'native/libempirical_native.so'
    provenance = ROOT/'native/empirical_build.json'
    if library.exists() and provenance.exists():
        old=json.loads(provenance.read_text())
        if old.get('inputs')==inputs and old.get('library_sha256')==sha256(library):
            return library
    temporary=library.with_suffix('.building.so')
    command=['gcc','-O3','-std=gnu11','-shared','-fPIC','-fopenmp',
             '-fno-fast-math','-ffp-contract=off','native_ops.c','-lm','-o',str(temporary)]
    proc=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    (ROOT/'native/build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode:
        raise RuntimeError('Native adapter compilation failed; see native/build.log')
    temporary.replace(library)
    provenance.write_text(json.dumps(dict(inputs=inputs,command=command,
        source_snapshot_unmodified=True,source_commit='4f25499b4ff59964d05cd26442b6a28cad693ec9',
        compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
        library_sha256=sha256(library)),indent=2)+'\n')
    return library


class NativeBackend(NativeMZI):
    def __init__(self,threads=1):
        super().__init__(library_override=build())
        self.threads=int(threads)
        self.lib.native_mzi_set_threads(self.threads)
        dp=C.POINTER(C.c_double)
        signatures={
            'empirical_bfp':[C.c_int,C.c_int,self.fp,C.c_int,self.fp,self.fp,self.ip],
            'empirical_adc_accumulate':[C.c_int,C.c_int,self.fp,self.fp,C.c_int,C.c_float,
                                       C.c_int,self.fp,self.fp,dp],
            'empirical_activate':[C.c_int,C.c_int,C.c_int,self.fp,C.c_float,C.c_float,self.fp,self.fp],
            'empirical_power':[C.c_int,C.c_int,C.c_int,self.fp,self.fp],
            'empirical_original_forward':[C.c_int,C.c_int,C.c_int,C.c_int,
                self.fp,self.fp,self.fp,self.ip,self.ip,self.ip,self.fp,self.fp,self.fp,
                C.c_int,C.c_int,C.c_int,C.c_int,self.fp,self.fp],
        }
        for name,args in signatures.items():
            function=getattr(self.lib,name)
            function.argtypes=args;function.restype=C.c_int

    @staticmethod
    def _check(code,operation):
        if code: raise RuntimeError(f'Native {operation} rejected inputs: {code}')

    def bfp(self,residual,bits):
        if residual.ndim!=2 or residual.dtype!=np.complex64 or not residual.flags.c_contiguous:
            raise ValueError('BFP residual must be contiguous complex64[batch,ports]')
        if not np.isfinite(residual).all(): raise ValueError('Nonfinite BFP input')
        mantissa=np.empty_like(residual)
        alpha=np.empty(len(residual),dtype=np.float32)
        zero=np.empty(len(residual),dtype=np.int32)
        self._check(self.lib.empirical_bfp(len(residual),residual.shape[1],
            self._float(residual.view(np.float32)),int(bits),
            self._float(mantissa.view(np.float32)),self._float(alpha),self._int(zero)),'BFP')
        return mantissa,alpha,zero

    def readout(self,clean,range,bits,alpha,output,perturb=None,environment='clean'):
        clean=np.ascontiguousarray(clean,dtype=np.complex64)
        alpha=np.ascontiguousarray(alpha,dtype=np.float32)
        if clean.ndim!=2 or output.shape!=clean.shape or output.dtype!=np.complex64 or not output.flags.c_contiguous:
            raise ValueError('Invalid accumulator shape or dtype')
        if alpha.shape!=(len(clean),) or not np.isfinite(clean).all():
            raise ValueError('Invalid scales or nonfinite optical output')
        mode={'clean':0,'stanford':1,'mit_ntt':2}[environment]
        pointer=C.cast(None,self.fp)
        if mode:
            perturb=np.ascontiguousarray(perturb,dtype=np.complex64 if mode==1 else np.float32)
            expected=clean.shape if mode==1 else (clean.shape[1],)
            if perturb.shape!=expected or not np.isfinite(perturb).all():
                raise ValueError('Invalid empirical perturbation shape/values')
            pointer=self._float(perturb.view(np.float32))
        stats=np.zeros(6,dtype=np.float64)
        self._check(self.lib.empirical_adc_accumulate(len(clean),clean.shape[1],
            self._float(clean.view(np.float32)),pointer,mode,float(range),int(bits),
            self._float(alpha),self._float(output.view(np.float32)),
            stats.ctypes.data_as(C.POINTER(C.c_double))),'ADC accumulation')
        return dict(values=int(stats[0]),clipped=int(stats[1]),clean_signal_sq=float(stats[2]),
                    analog_error_sq=float(stats[3]),adc_error_sq=float(stats[4]),total_error_sq=float(stats[5]))

    def activation(self,x,A,B,shift,retained=32):
        x=np.ascontiguousarray(x,dtype=np.complex64)
        shift=np.ascontiguousarray(shift,dtype=np.float32)
        if x.ndim!=2 or shift.shape!=(retained,): raise ValueError('Invalid activation shape')
        y=np.empty((len(x),retained),dtype=np.complex64)
        self._check(self.lib.empirical_activate(len(x),x.shape[1],retained,
            self._float(x.view(np.float32)),float(A),float(B),self._float(shift),
            self._float(y.view(np.float32))),'AIST activation')
        return y

    def power(self,x,classes):
        x=np.ascontiguousarray(x,dtype=np.complex64)
        y=np.empty((len(x),classes),dtype=np.float32)
        self._check(self.lib.empirical_power(len(x),x.shape[1],classes,
            self._float(x.view(np.float32)),self._float(y)),'power readout')
        return y

    def original_forward(self,checkpoint,masks,x,ranges,condition):
        """Small exact reference through the original full network routines."""
        x=np.ascontiguousarray(x,dtype=np.float32)
        ranges=np.ascontiguousarray(ranges,dtype=np.float32)
        scores=np.empty((len(x),checkpoint.classes),dtype=np.float32)
        self._check(self.lib.empirical_original_forward(len(x),checkpoint.widths[0],
            checkpoint.output_dim,checkpoint.classes,
            *[self._float(p) for p in checkpoint.phases],
            *[self._int(m) for m in masks],self._float(checkpoint.params),
            self._float(checkpoint.shifts),self._float(ranges),
            int(condition['qx']),int(condition['qw']),int(condition['qy']),int(condition['sx']),
            self._float(x),self._float(scores)),'original network reference')
        self.lib.native_mzi_set_threads(self.threads)
        return scores
