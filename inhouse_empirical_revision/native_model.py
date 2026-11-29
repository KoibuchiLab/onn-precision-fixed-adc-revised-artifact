"""Original in-house complex ONN with native static transfers and ADCs.

This is the original trained three-layer phase model, not the ResNet USV
extension. Full port vectors are propagated and converted before retained
ports enter the native complex activation/power path. Caching only replaces
deterministic linear gate propagation with its basis-derived transfer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from native_backend import NativeBackend, ROOT, SOURCE_SHA256, sha256

SPECS={
    'mnist':dict(seeds=[0],input_dim=784,classes=10,output_dim=10,test_n=10000),
    'fashionmnist':dict(seeds=[0],input_dim=784,classes=10,output_dim=10,test_n=10000),
    'radchar-small':dict(seeds=[0],input_dim=784,classes=5,output_dim=10,test_n=10000),
    'har':dict(seeds=[0,1,2],input_dim=64,classes=6,output_dim=10,test_n=2947),
    'isolet':dict(seeds=[0,1,2],input_dim=64,classes=26,output_dim=32,test_n=1559),
}
CONDITIONS=[dict(mode=mode,qx=q,qw=6,qy=q,sx=sx) for mode,q,sx in [
    ('fixed_direct_q6',6,1),('fixed_direct_q5',5,1),('fixed_direct_q4',4,1),
    ('fixed_sx2_q4',4,2),('fixed_sx3_q4',4,3),('fixed_direct_q3',3,1),
    ('fixed_sx2_q3',3,2),('fixed_sx3_q3',3,3)]]


def digest_seed(*parts):
    raw='|'.join(str(x) for x in parts).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'little')%(2**63-1)


@dataclass
class Checkpoint:
    path: Path
    dataset: str
    phases: list[np.ndarray]
    params: np.ndarray
    shifts: np.ndarray
    widths: tuple[int,int,int]
    output_dim: int
    classes: int
    sha256: str


def load_checkpoint(path,dataset):
    path=Path(path)
    spec=SPECS[dataset]
    widths=(spec['input_dim']//2,32,32)
    values=np.fromfile(path,dtype='<f4')
    expected=sum(n*n for n in widths)+4+64
    if len(values)!=expected or not np.isfinite(values).all():
        raise ValueError(f'Invalid native checkpoint size/values: {path}')
    phases=[];offset=0
    for n in widths:
        phases.append(np.ascontiguousarray(values[offset:offset+n*n].reshape(n//2,n,2)))
        offset+=n*n
    params=values[offset:offset+4].copy()
    shifts=values[offset+4:].copy().reshape(2,32)
    return Checkpoint(path,dataset,phases,params,shifts,widths,
                      spec['output_dim'],spec['classes'],sha256(path))


class EmpiricalBank:
    """Mode-independent common draws for all absolute image/layer/pass indices.

    Each Stanford draw preserves the measured real/imaginary pair. Source
    values retain their original dtype for provenance; sampled target values
    are rounded once to the native float32 complex or real representation.
    MIT/NTT gains are frozen for all images, q values and residual passes.
    """
    def __init__(self,pool,n,widths,*,dataset,model_seed,noise_seed,environment):
        self.environment=environment;self.n=int(n);self.widths=tuple(widths)
        source=np.asarray(pool)
        if source.ndim!=1 or len(source)<2 or not np.isfinite(source).all():
            raise ValueError('Empirical pool must be a finite one-dimensional array')
        if noise_seed not in (0,1,2): raise ValueError('Predeclared perturbation seeds are 0,1,2')
        self.source_dtype=str(source.dtype)
        self.source_array_sha256=hashlib.sha256(source.tobytes(order='C')).hexdigest()
        self.arrays={};self.gains=[]
        if environment=='stanford':
            if not np.iscomplexobj(source): raise ValueError('Stanford pool must preserve complex I/Q pairs')
            for layer,width in enumerate(widths):
                for p in range(3):
                    g=torch.Generator().manual_seed(digest_seed('inhouse-empirical-complex-v1',
                        dataset,model_seed,noise_seed,environment,layer,p))
                    indices=torch.randint(len(source),(n,width),generator=g).numpy()
                    self.arrays[layer,p]=np.ascontiguousarray(source[indices],dtype=np.complex64)
        elif environment=='mit_ntt':
            if np.iscomplexobj(source) or (source<0).any():
                raise ValueError('MIT/NTT pool must contain real nonnegative amplitude gains')
            for layer,width in enumerate(widths):
                g=torch.Generator().manual_seed(digest_seed('inhouse-empirical-gain-v1',
                    dataset,model_seed,noise_seed,environment,layer))
                indices=torch.randint(len(source),(width,),generator=g).numpy()
                self.gains.append(np.ascontiguousarray(source[indices],dtype=np.float32))
        else: raise ValueError('An empirical bank requires stanford or mit_ntt environment')

    def values(self,layer,p,start,stop):
        if not (0<=start<=stop<=self.n) or p not in (0,1,2):
            raise ValueError('Invalid absolute test/pass slice')
        if self.environment=='stanford':return self.arrays[layer,p][start:stop]
        return self.gains[layer]


class InhouseModel:
    def __init__(self,checkpoint,ranges,cache_dir,threads=1):
        self.checkpoint=checkpoint
        self.ranges=np.ascontiguousarray(ranges,dtype=np.float32)
        if self.ranges.shape!=(3,) or not np.isfinite(self.ranges).all() or (self.ranges<1e-12).any():
            raise ValueError('Three positive frozen native ADC ranges are required')
        self.backend=NativeBackend(threads=threads)
        torch.set_num_threads(int(threads))
        self.masks=[self.backend.mask(n,n,retained) for n,retained in
                    zip(checkpoint.widths,(32,32,checkpoint.output_dim))]
        self.cache_dir=Path(cache_dir);self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.transfers={};self.propagation='cached'
        self.reset_stats()

    def matrices(self,bits=6):
        if bits in self.transfers:return self.transfers[bits]
        key=f'{self.checkpoint.dataset}_{self.checkpoint.sha256[:16]}_phase{bits}'
        path=self.cache_dir/(key+'.npz');manifest_path=self.cache_dir/(key+'.json')
        expected=dict(checkpoint_sha256=self.checkpoint.sha256,phase_bits=int(bits),
                      original_c_sha256=SOURCE_SHA256,
                      mesh_adapter_sha256=sha256(ROOT/'native/native_mzi.c'),
                      widths=list(self.checkpoint.widths),output_dim=self.checkpoint.output_dim)
        valid=False
        if path.exists() and manifest_path.exists():
            meta=json.loads(manifest_path.read_text())
            valid=meta.get('contract')==expected and meta.get('cache_sha256')==sha256(path)
        if valid:
            with np.load(path,allow_pickle=False) as z:
                matrices=[np.ascontiguousarray(z[f'matrix{i}'],dtype=np.complex64) for i in range(3)]
        else:
            matrices=[self.backend.matrix(p,bits=bits,mask=m)
                      for p,m in zip(self.checkpoint.phases,self.masks)]
            np.savez_compressed(path,**{f'matrix{i}':a for i,a in enumerate(matrices)})
            manifest_path.write_text(json.dumps(dict(contract=expected,
                cache_sha256=sha256(path),active_cells=[int(m.sum()) for m in self.masks],
                orientation='column transfer y=M@x; row batches use x@M.T',
                cache_method='unmodified native C basis-vector gate propagation'),indent=2)+'\n')
        for a,n in zip(matrices,self.checkpoint.widths):
            if a.shape!=(n,n) or not np.isfinite(a).all(): raise ValueError('Invalid cached native transfer')
        self.transfers[bits]=matrices
        return matrices

    def reset_stats(self):
        self.stats=[dict(values=0,clipped=0,zero_input_passes=0,vector_passes=0,
            clean_signal_sq=0.0,analog_error_sq=0.0,adc_error_sq=0.0,total_error_sq=0.0) for _ in range(3)]

    def stats_dict(self):
        result=[]
        for layer,source in enumerate(self.stats):
            s=dict(source,layer=layer,full_scale=float(self.ranges[layer]),
                   ports=self.checkpoint.widths[layer])
            s['clip_rate']=s['clipped']/s['values'] if s['values'] else 0.0
            s['adc_sqnr_db']=(10*math.log10(s['clean_signal_sq']/s['adc_error_sq'])
                              if s['clean_signal_sq']>0 and s['adc_error_sq']>0 else None)
            result.append(s)
        return result

    def forward(self,x,condition,bank=None,start=0):
        x=np.ascontiguousarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=2*self.checkpoint.widths[0] or not np.isfinite(x).all():
            raise ValueError('Invalid real native network input')
        if not all(0<=int(condition[k])<=32 for k in ('qx','qw','qy')) or not 1<=int(condition['sx'])<=3:
            raise ValueError('Unsupported predeclared quantization/pass configuration')
        if bank is not None and (bank.widths!=self.checkpoint.widths or start+len(x)>bank.n):
            raise ValueError('Noise bank does not match full native ports or test indices')
        environment='clean' if bank is None else bank.environment
        matrices=self.matrices(int(condition['qw'])) if self.propagation=='cached' else None
        h=x.view(np.complex64).copy()
        for layer,n in enumerate(self.checkpoint.widths):
            residual=h.copy();accumulator=np.zeros_like(h)
            for p in range(int(condition['sx'])):
                if int(condition['qx'])>0:
                    mantissa,alpha,zero=self.backend.bfp(residual,int(condition['qx']))
                else:
                    mantissa=residual.copy();residual.fill(0)
                    alpha=np.ones(len(x),dtype=np.float32)
                    zero=np.all(mantissa==0,axis=1).astype(np.int32)
                if self.propagation=='cached':
                    clean=(torch.from_numpy(mantissa)@torch.from_numpy(matrices[layer].T.copy())).numpy()
                elif self.propagation=='staged':
                    clean=self.backend.forward(self.checkpoint.phases[layer],mantissa,
                        bits=int(condition['qw']),mask=self.masks[layer])
                else: raise ValueError('Propagation must be cached or staged')
                perturb=None if bank is None else bank.values(layer,p,start,start+len(x))
                update=self.backend.readout(clean,self.ranges[layer],condition['qy'],alpha,
                    accumulator,perturb,environment)
                for key,value in update.items():self.stats[layer][key]+=value
                self.stats[layer]['zero_input_passes']+=int(zero.sum())
                self.stats[layer]['vector_passes']+=len(x)
            if layer<2:
                h=self.backend.activation(accumulator,self.checkpoint.params[layer],
                    self.checkpoint.params[layer+2],self.checkpoint.shifts[layer],retained=32)
            else:
                return self.backend.power(accumulator,self.checkpoint.classes)
        raise AssertionError('Missing final layer')
