"""Native-MZI USV tiles with fixed pre-ADC empirical amplitude gains.

Derived from the unchanged inhouse_resnet_revision/inhouse_layers.py.
Only the declared real output gain is added before every tile ADC; gains
are held fixed across inputs, quadratures, interface bits and residual passes.

This module NEVER quantizes effective weight entries. All optical transfer
matrices are native-C propagation results loaded from the phase compiler.
The ideal singular-value diagonal and static digital tile gains are declared
extensions. Both quadratures and all padded output ports are digitized.
"""
from __future__ import annotations
from collections import OrderedDict
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import sha256
from common import ROOT
import sys
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))
from reference_fixed_adc import TailQuantile

def native_quantize(x, bits, scale):
    """Match onn.c's float inputs, double ratio/product, nearbyint, float output."""
    if bits <= 0: return x
    maximum = 2**(min(int(bits),32)-1)-1
    if maximum <= 0: return x
    scale = torch.as_tensor(scale,dtype=torch.float32,device=x.device)
    safe = scale.clamp_min(1e-12).double()
    levels = torch.round(x.double()/safe*maximum).clamp(-maximum,maximum)
    values = (safe*levels/maximum).to(torch.float32)
    return torch.where(scale < 1e-12, torch.zeros_like(values), values)

def native_bfp_scale(x):
    maximum = x.abs().amax(dim=-1,keepdim=True)
    return torch.where(maximum >= 1e-12,
        torch.exp2(torch.ceil(torch.log2(maximum.clamp_min(1e-12)))),torch.ones_like(maximum))

class InhouseMZI(nn.Module):
    MODES={'fp32','compiled_ideal','phase_only','observe','fixed'}
    def __init__(self, original, name, archive, tile_size, fast=None):
        super().__init__()
        self.name=name; self.kind='conv2d' if isinstance(original,nn.Conv2d) else 'linear'
        self.weight=nn.Parameter(original.weight.detach().clone(),requires_grad=False)
        self.bias=None if original.bias is None else nn.Parameter(original.bias.detach().clone(),requires_grad=False)
        self.tile_size=int(tile_size)
        self.fast=fast
        if self.kind=='conv2d':
            if original.groups!=1 or original.padding_mode!='zeros': raise ValueError('only ordinary zero-padded convolution is supported')
            for key in ('in_channels','out_channels','kernel_size','stride','padding','dilation','groups'):
                setattr(self,key,getattr(original,key))
        self.nout=int(self.weight.shape[0]); self.nin=int(self.weight.numel()//self.nout)
        self._optical={}; self._folded={}; self._bmm={}
        with np.load(archive,allow_pickle=False) as data:
            self.gains=torch.from_numpy(data['gains'].copy())
            self.ntout,self.ntin=self.gains.shape
            if not np.array_equal(data['original_weight'],self.weight.numpy().reshape(self.nout,self.nin)):
                raise ValueError(f'{name}: checkpoint and compiled tiles differ')
            for bits in (0,6,12):
                optical=torch.from_numpy(data[f'optical_phase{bits}'].copy())
                self._optical[bits]=optical
                effective=optical.real*self.gains[:,:,None,None]
                folded=effective.permute(0,2,1,3).reshape(self.ntout*self.tile_size,self.ntin*self.tile_size)
                self._folded[bits]=folded[:self.nout,:self.nin].reshape(self.weight.shape).contiguous()
                bmm=optical.permute(1,3,0,2).reshape(self.ntin,self.tile_size,self.ntout*self.tile_size)
                self._bmm[bits]=torch.stack((bmm.real,bmm.imag),dim=-1).reshape(self.ntin,self.tile_size,-1).contiguous()
        self.error_gains=torch.ones((self.ntin,self.ntout,self.tile_size),dtype=torch.float32)
        self.mode='fp32';self.phase_bits=6;self.q=4;self.sx=1
        self.adc_range=float('nan');self.observer=None
        self.reset_stats()
        self.train(original.training)

    def set_error_gains(self, values):
        gains=torch.as_tensor(values,dtype=torch.float32).contiguous()
        if tuple(gains.shape)!=(self.ntin,self.ntout,self.tile_size):
            raise ValueError(f"{self.name}: static gain shape mismatch")
        if not bool(torch.isfinite(gains).all()) or bool((gains<0).any()):
            raise ValueError("Static measurement gains must be finite and nonnegative")
        self.error_gains=gains

    def set_mode(self,mode,phase_bits=6,q=4,sx=1):
        if mode not in self.MODES or phase_bits not in (0,6,12) or q<2 or sx<1:
            raise ValueError('invalid optical condition')
        self.mode=mode;self.phase_bits=0 if mode=='compiled_ideal' else phase_bits
        self.q=int(q);self.sx=int(sx)
        if mode=='observe': self.q=6;self.sx=2
        self.reset_stats();return self

    def reset_stats(self):
        self._stats=[dict(total=0,clipped=0,signal_sq_sum=0.,error_sq_sum=0.) for _ in range(self.sx)]

    def tile_partial(self,mantissa):
        """Return [B,patch,outtile,intile,N,quadrature], including padding."""
        batch,patches,_=mantissa.shape
        padded=F.pad(mantissa,(0,self.ntin*self.tile_size-self.nin))
        vectors=padded.reshape(batch*patches,self.ntin,self.tile_size).permute(1,0,2).contiguous()
        partial=torch.bmm(vectors,self._bmm[self.phase_bits])
        return partial.reshape(self.ntin,batch,patches,self.ntout,self.tile_size,2).permute(1,2,3,0,4,5).contiguous()

    def _adc(self,partial,index):
        if not math.isfinite(self.adc_range) or self.adc_range<=0: raise RuntimeError(f'{self.name}: missing fixed ADC range')
        output=native_quantize(partial,self.q,self.adc_range)
        stat=self._stats[index]
        stat['total']+=partial.numel();stat['clipped']+=int((partial.abs()>self.adc_range).sum())
        stat['signal_sq_sum']+=float(torch.sum(partial.square(),dtype=torch.float64))
        stat['error_sq_sum']+=float(torch.sum((output-partial).square(),dtype=torch.float64))
        return output

    def _optical_bfp(self,vectors):
        if self.fast is not None:return self._optical_bfp_native(vectors)
        was_linear=vectors.ndim==2
        if was_linear: vectors=vectors[:,None,:]
        residual=vectors
        result=None
        for index in range(self.sx):
            alpha=native_bfp_scale(residual)
            mantissa=native_quantize(residual/alpha,self.q,1.)
            residual=residual-alpha*mantissa
            partial=self.tile_partial(mantissa)
            partial=partial*self.error_gains.permute(1,0,2)[None,None,:,:,:,None]
            if self.mode=='observe':
                self.observer.update(partial)
                readout=partial
            else:
                readout=self._adc(partial,index)
            # ADC follows the empirical gain and precedes the digital tile
            # gain and BFP exponent. Both quadratures are accumulated and
            # the real component is selected only after tile/pass summation.
            scaled=readout*self.gains[None,None,:,:,None,None]
            summed=scaled.sum(dim=3).reshape(vectors.shape[0],vectors.shape[1],self.ntout*self.tile_size,2)
            summed=summed[:,:,:self.nout,:]*alpha.unsqueeze(-1)
            result=summed if result is None else result+summed
        out=result[...,0]
        if self.bias is not None: out=out+self.bias
        return out[:,0,:] if was_linear else out

    def _optical_bfp_native(self,vectors):
        was_linear=vectors.ndim==2
        if was_linear:vectors=vectors[:,None,:]
        batch,patches,_=vectors.shape
        residual=vectors.contiguous().clone()
        result=torch.zeros((batch*patches,self.ntout*self.tile_size*2),dtype=torch.float32)
        for index in range(self.sx):
            mantissa,alpha=self.fast.residual(residual,self.q)
            padded=F.pad(mantissa,(0,self.ntin*self.tile_size-self.nin))
            prepared=padded.reshape(batch*patches,self.ntin,self.tile_size).permute(1,0,2).contiguous()
            raw=torch.bmm(prepared,self._bmm[self.phase_bits])
            if self.mode=='observe':
                # The observer pools all components. Reshaping into B rows
                # preserves every value and the exact per-image count; it is
                # not used for any image-dependent scaling or decision.
                self.observer.update(raw.reshape(batch,-1))
            stat=self.fast.accumulate(raw,self.gains,alpha,result,self.tile_size,self.adc_range,self.q,self.mode=='fixed',self.error_gains)
            if self.mode=='fixed':
                for key,value in stat.items():self._stats[index][key]+=value
        out=result.reshape(batch,patches,self.ntout*self.tile_size,2)[:,:,:self.nout,0]
        if self.bias is not None:out=out+self.bias
        return out[:,0,:] if was_linear else out

    def forward(self,x):
        if self.mode in ('fp32','compiled_ideal','phase_only'):
            weight=self.weight if self.mode=='fp32' else self._folded[self.phase_bits]
            if self.kind=='linear': return F.linear(x,weight,self.bias)
            return F.conv2d(x,weight,self.bias,self.stride,self.padding,self.dilation,self.groups)
        if self.kind=='linear': return self._optical_bfp(x)
        patches=F.unfold(x,self.kernel_size,self.dilation,self.padding,self.stride).transpose(1,2).contiguous()
        output=self._optical_bfp(patches)
        height=(x.shape[-2]+2*self.padding[0]-self.dilation[0]*(self.kernel_size[0]-1)-1)//self.stride[0]+1
        width=(x.shape[-1]+2*self.padding[1]-self.dilation[1]*(self.kernel_size[1]-1)-1)//self.stride[1]+1
        return output.transpose(1,2).reshape(x.shape[0],self.nout,height,width).contiguous()

    @staticmethod
    def summarize(stat):
        signal,error=float(stat['signal_sq_sum']),float(stat['error_sq_sum'])
        return dict(**stat,clip_rate=stat['clipped']/stat['total'] if stat['total'] else 0.,
                    sqnr_db=10*math.log10(signal/error) if signal>0 and error>0 else None)

    def stats_dict(self):
        overall={key:sum(s[key] for s in self._stats) for key in self._stats[0]}
        return dict(name=self.name,phase_bits=self.phase_bits,range=self.adc_range,
                    output_tiles=self.ntout,input_tiles=self.ntin,tile_size=self.tile_size,
                    **self.summarize(overall),by_pass=[dict(pass_index=i+1,**self.summarize(s)) for i,s in enumerate(self._stats)])

def replace_layers(model,compiled_dir,engine='python',threads=4):
    compiled_dir=Path(compiled_dir)
    manifest=json.loads((compiled_dir/'manifest.json').read_text())
    metadata={entry['name']:entry for entry in manifest['layers']}
    layers=OrderedDict()
    if engine not in ('python','native'):raise ValueError('Unknown inference engine')
    if engine=='native':
        from native_kernel import FastNative
        fast=FastNative(threads=threads)
    else:fast=None
    def visit(parent,prefix=''):
        for child_name,child in list(parent.named_children()):
            name=f'{prefix}.{child_name}' if prefix else child_name
            if isinstance(child,(nn.Conv2d,nn.Linear)):
                entry=metadata[name];archive=compiled_dir/entry['file']
                if sha256(archive)!=entry['sha256']: raise RuntimeError(f'{name}: compiled archive hash mismatch')
                wrapper=InhouseMZI(child,name,archive,manifest['tile_size'],fast=fast)
                setattr(parent,child_name,wrapper);layers[name]=wrapper
            elif not isinstance(child,InhouseMZI):visit(child,name)
    visit(model)
    if set(layers)!=set(metadata):raise RuntimeError('compiled operator list differs from model')
    return layers,manifest
