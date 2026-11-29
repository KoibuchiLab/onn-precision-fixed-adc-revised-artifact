#!/usr/bin/env python3
"""Independent pre-ADC gain, clean-engine, and archived-prefix checks."""
from __future__ import annotations
import argparse,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT as BASE,load_model,load_images,write_json,sha256
from inhouse_layers import replace_layers,native_quantize
from native_kernel import FastNative

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
if str(STUDY) not in sys.path:sys.path.insert(0,str(STUDY))
from gain_common import sample_gains

def scalar_reference(raw,tile_gains,alpha,initial,port_gains,scale,bits,digitize):
    kcount,vcount,channels=raw.shape;nout,nin=tile_gains.shape
    n=channels//nout//2
    out=initial.copy();signal=0.;error=0.;clipped=0;total=0
    b=2**(bits-1)-1
    for v in range(vcount):
        for c in range(channels):
            o=c//(n*2);s=np.float32(0)
            for k in range(kcount):
                value=np.float32(raw[k,v,c]*port_gains.reshape(kcount,-1)[k,c//2])
                if digitize:
                    level=np.clip(np.rint(float(value)/float(np.float32(scale))*b),-b,b)
                    quantized=np.float32(float(np.float32(scale))*float(level)/b)
                    delta=np.float32(quantized-value)
                    signal+=float(value)*float(value);error+=float(delta)*float(delta)
                    clipped+=abs(float(value))>float(np.float32(scale));total+=1
                else:quantized=value
                s=np.float32(s+np.float32(quantized*tile_gains[o,k]))
            out[v,c]=np.float32(out[v,c]+np.float32(alpha[v,0]*s))
    return out,dict(total=total,clipped=clipped,signal_sq_sum=signal,error_sq_sum=error)

def kernel_checks():
    rng=np.random.default_rng(2026112900);fast=FastNative(threads=1)
    cases=[]
    for n in (4,32):
        raw=torch.from_numpy(rng.normal(0,.5,(3,7,2*n*2)).astype(np.float32))
        tile=torch.from_numpy(rng.uniform(.1,2,(2,3)).astype(np.float32))
        alpha=torch.from_numpy(rng.choice(np.array([.125,1,4],np.float32),(7,1)))
        gain=torch.from_numpy(rng.uniform(.25,1,(3,2,n)).astype(np.float32))
        ones=torch.ones_like(gain)
        for q in (3,4,6):
            for digitize in (False,True):
                initial=torch.from_numpy(rng.normal(0,.1,(7,2*n*2)).astype(np.float32))
                actual=initial.clone();clean=initial.clone();legacy=initial.clone()
                stats=fast.accumulate(raw,tile,alpha,actual,n,.31,q,digitize,gain)
                reference,reference_stats=scalar_reference(raw.numpy(),tile.numpy(),alpha.numpy(),initial.numpy(),gain.numpy(),.31,q,digitize)
                if not np.array_equal(actual.numpy(),reference):
                    raise AssertionError('Fused gain kernel differs from independent scalar ADC-before-gain reference')
                for k in stats:
                    if k in ('total','clipped'):assert stats[k]==reference_stats[k]
                    else:assert np.isclose(stats[k],reference_stats[k],rtol=1e-12,atol=1e-12),(k,stats[k],reference_stats[k])
                clean_stats=fast.accumulate(raw,tile,alpha,clean,n,.31,q,digitize,ones)
                legacy_stats=fast.accumulate(raw,tile,alpha,legacy,n,.31,q,digitize,None)
                assert torch.equal(clean,legacy) and clean_stats==legacy_stats
                cases.append({'tile_size':n,'q':q,'digitize':digitize,'reference_max_error':0.,'clean_legacy_max_error':0.,'adc_components':stats['total'],'clipped_components':stats['clipped']})
    # Explicitly detect a wrong injection location: Q(g*y) generally differs
    # from g*Q(y), and a gain must not be restored digitally after conversion.
    values=torch.tensor([.18,.24,.28,.32],dtype=torch.float32)
    pre=native_quantize(values*.8,3,.3)
    post=native_quantize(values,3,.3)*.8
    assert not torch.equal(pre,post)
    # Real and imaginary channels of one physical output use the same gain.
    raw=torch.ones((1,1,64),dtype=torch.float32);gain=torch.linspace(.5,1,32).reshape(1,1,32)
    out=torch.zeros((1,64),dtype=torch.float32)
    fast.accumulate(raw,torch.ones((1,1)),torch.ones((1,1)),out,32,1.,4,False,gain)
    assert torch.equal(out[:,0::2],out[:,1::2]) and torch.equal(out[0,0::2],gain.reshape(-1))
    return {'status':'passed','cases':cases,'adc_before_gain_counterexample_verified':True,'same_physical_gain_on_IQ_verified':True}

@torch.inference_mode()
def network_checks(data,model_name,n,threads):
    spec=importlib.util.spec_from_file_location('unchanged_legacy_inhouse_layers',BASE/'inhouse_layers.py')
    legacy_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy_module)
    model,_=load_model(model_name);gold,_=load_model(model_name)
    compiled=BASE/'compiled'/model_name
    layers,_=replace_layers(model,compiled,engine='native',threads=threads)
    original_layers,_=legacy_module.replace_layers(gold,compiled,engine='python',threads=threads)
    # The exact original accumulation function was compiled into our extension
    # library, so checking it need not rebuild or write into the original study.
    fast=FastNative(threads=threads)
    for layer in original_layers.values():layer.fast=fast
    calibration=json.loads((BASE/'results'/model_name/'calibration_phase6.json').read_text())
    for name,layer in layers.items():
        layer.adc_range=calibration['layers'][name]['range']
        original_layers[name].adc_range=layer.adc_range
    x,y=load_images(data,False,n);model.eval();gold.eval();cases=[]
    for name,sx,archived in [('direct_q4',1,'phase6_directq4'),('proposed_q4_s2',2,'phase6_twoq4')]:
        for layer in layers.values():layer.set_mode('fixed',phase_bits=6,q=4,sx=sx)
        for layer in original_layers.values():layer.set_mode('fixed',phase_bits=6,q=4,sx=sx)
        t=time.perf_counter();actual=torch.cat([model(x[i:i+8]) for i in range(0,n,8)])
        seconds=time.perf_counter()-t
        reference=torch.cat([gold(x[i:i+8]) for i in range(0,n,8)])
        assert torch.equal(actual,reference),float((actual-reference).abs().max())
        with np.load(BASE/'results'/model_name/f'predictions_{archived}.npz',allow_pickle=False) as prior:
            assert np.array_equal(prior['index'][:n],np.arange(n))
            assert np.array_equal(prior['labels'][:n],y.numpy())
            diff=float(np.max(np.abs(actual.numpy()-prior['logits'][:n])))
            disagreement=int(np.sum(actual.argmax(1).numpy()!=prior['predictions'][:n]))
            # This is a clean-control gate with the exact stored checkpoint,
            # range and transfer cache. The bound is fixed before running.
            assert diff<=1e-3 and disagreement==0,(diff,disagreement)
        cases.append({'condition':name,'test_n':n,'old_engine_max_error':0.,'archived_max_logit_error':diff,
                      'archived_prediction_disagreements':disagreement,'seconds':seconds,
                      'correct':int((actual.argmax(1)==y).sum()),'batch_size':8,'threads':threads})
    # Identical deterministic sampler output must survive a mode change.
    for name,layer in layers.items():
        gain,meta=sample_gains((layer.ntin,layer.ntout,32),model_name,'inhouse',name,2026112901,'mit_ntt')
        layer.set_error_gains(gain);before=layer.error_gains.clone()
        layer.set_mode('fixed',phase_bits=6,q=3,sx=3)
        assert torch.equal(layer.error_gains,before)
    # Compare the actual-checkpoint Python tile path and the fused pre-ADC
    # kernel on one small independent activation tensor, including I/Q ports.
    first_name=next(iter(layers));actual_layer=layers[first_name]
    actual_layer.set_mode('fixed',phase_bits=6,q=4,sx=2)
    rng=torch.Generator().manual_seed(2026112904)
    sample=torch.randn((2,actual_layer.nin),generator=rng)
    actual_layer.fast=fast;actual=actual_layer._optical_bfp(sample)
    actual_layer.fast=None;reference=actual_layer._optical_bfp(sample)
    err=float((actual-reference).abs().max())
    assert torch.allclose(actual,reference,atol=1e-5,rtol=1e-5),err
    return {'status':'passed','model':model_name,'prefix_cases':cases,'gain_fixed_across_modes':True,
            'actual_layer_gain_reference_max_error':err,'logit_atol':1e-3,'permitted_prediction_disagreements':0}

def benchmark(data,model_name):
    x,_=load_images(data,False,16);measurements=[]
    for threads in (1,4,8):
        torch.set_num_threads(threads)
        model,_=load_model(model_name)
        layers,_=replace_layers(model,BASE/'compiled'/model_name,engine='native',threads=threads)
        calibration=json.loads((BASE/'results'/model_name/'calibration_phase6.json').read_text())
        for name,layer in layers.items():
            layer.adc_range=calibration['layers'][name]['range'];layer.set_mode('fixed',phase_bits=6,q=4,sx=2)
        model.eval()
        with torch.inference_mode():
            model(x[:2])
            start=time.perf_counter()
            for i in (0,8):model(x[i:i+8])
            seconds=time.perf_counter()-start
        measurements.append({'model':model_name,'threads':threads,'batch_size':8,'images':16,'passes':2,'seconds':seconds,'images_per_second':16/seconds})
    return measurements

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path)
    p.add_argument('--model',choices=['resnet20','resnet56'],default='resnet20')
    p.add_argument('--test-n',type=int,default=64);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',type=Path,default=HERE/'validation.json')
    p.add_argument('--benchmark',action='store_true');args=p.parse_args()
    if not 1<=args.test_n<=64:raise ValueError('Validation prefix must be at most 64 images')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    result={'status':'passed','torch':torch.__version__,'numpy':np.__version__,'kernel':kernel_checks()}
    if args.data:
        result['network']=network_checks(args.data,args.model,args.test_n,args.threads)
        if args.benchmark:result['benchmark']=benchmark(args.data,args.model)
    lineage=json.loads((HERE/'source_lineage.json').read_text())
    for name,digest in lineage['copied_sources'].items():assert sha256(BASE/name)==digest,name
    result['original_sources_unchanged']=True
    write_json(args.output,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
