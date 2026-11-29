#!/usr/bin/env python3
"""Full CIFAR-10 inference with cached native-C phase-compiled MZI USV tiles."""
from __future__ import annotations
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,load_model,load_images,sha256,write_json
from inhouse_layers import replace_layers
from reference_fixed_adc import TailQuantile

def specs():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    return protocol['primary_conditions']+protocol['predeclared_diagnostic_conditions']

def configure(layers,spec,observe=False):
    name=spec['id']
    if observe: mode='observe'
    elif name in ('fp32','compiled_ideal'): mode=name
    elif name.endswith('_only'): mode='phase_only'
    else: mode='fixed'
    for layer in layers.values():
        layer.set_mode(mode,phase_bits=spec['phase_bits'] or 0,q=spec['input_bits'] or 6,sx=spec['passes'])
    return mode

@torch.inference_mode()
def calibrate(model,layers,x,batch_size,bits,out):
    spec=dict(id=f'phase{bits}_observe',phase_bits=bits,input_bits=6,passes=2)
    configure(layers,spec,observe=True)
    for layer in layers.values():layer.observer=TailQuantile(total_images=len(x),passes=2,quantile=.999)
    start=time.perf_counter()
    for offset in range(0,len(x),batch_size):
        model(x[offset:offset+batch_size])
        if (offset+batch_size)%128==0 or offset+batch_size>=len(x):
            print(f'CALIBRATE phase{bits} n={min(offset+batch_size,len(x))}/{len(x)} seconds={time.perf_counter()-start:.1f}',flush=True)
    ranges={}
    for name,layer in layers.items():
        # Native ADC full-scale is stored as float, so round the exact percentile
        # once to float32 before reuse, independent of the tested qx/qy/sx.
        percentile=float(layer.observer.value())
        full_scale=float(np.float32(max(1e-8,percentile)))
        ranges[name]=dict(range=full_scale,exact_percentile_before_float32=percentile,
                          observed_partial_components=layer.observer.count,
                          components_per_image_per_pass=layer.observer.per_image,
                          input_tiles=layer.ntin,output_tiles=layer.ntout,tile_size=layer.tile_size)
        layer.adc_range=full_scale;layer.observer=None
    payload=dict(phase_bits=bits,training_indices=[0,len(x)-1],training_count=len(x),
                 qx=6,sx=2,percentile=99.9,adc_during_observation='bypassed',
                 includes='all tiles, all32 output ports, real and imaginary components, both residual passes; before gains',
                 shared_range='one per layer and phase configuration, frozen across tested interface bits and residual passes',
                 order_statistic='exact linear interpolation over all declared observations, streaming upper tail',
                 storage_dtype='float32 native ADC full-scale',elapsed_seconds=time.perf_counter()-start,layers=ranges)
    write_json(out/f'calibration_phase{bits}.json',payload)
    return payload

def set_ranges(layers,calibration):
    if set(layers)!=set(calibration['layers']):raise RuntimeError('calibration operator mismatch')
    for name,layer in layers.items():layer.adc_range=calibration['layers'][name]['range']

@torch.inference_mode()
def evaluate(model,layers,x,y,batch_size,spec,out):
    name=spec['id'];mode=configure(layers,spec)
    start=time.perf_counter();correct=0;loss=0.;outputs=[]
    for offset in range(0,len(x),batch_size):
        logits=model(x[offset:offset+batch_size])
        if not bool(torch.isfinite(logits).all()):raise FloatingPointError(f'{name}: nonfinite logits at {offset}')
        labels=y[offset:offset+batch_size]
        correct+=int((logits.argmax(1)==labels).sum())
        loss+=float(F.cross_entropy(logits,labels,reduction='sum'))
        outputs.append(logits.cpu().numpy())
        if (offset+batch_size)%1024==0 or offset+batch_size>=len(x):
            n=min(offset+batch_size,len(x))
            print(f'EVAL {name} n={n}/{len(x)} correct={correct} accuracy={100*correct/n:.3f} seconds={time.perf_counter()-start:.1f}',flush=True)
    logits=np.concatenate(outputs);predictions=logits.argmax(1)
    predfile=out/f'predictions_{name}.npz'
    np.savez_compressed(predfile,index=np.arange(len(x)),labels=y.numpy(),predictions=predictions,logits=logits)
    result=dict(condition=name,mode=mode,phase_bits=spec['phase_bits'],input_bits=spec['input_bits'],
                adc_bits=spec['adc_bits'],passes=spec['passes'],test_n=len(x),correct=correct,
                accuracy=correct/len(x),accuracy_percent=100*correct/len(x),cross_entropy=loss/len(x),
                elapsed_seconds=time.perf_counter()-start,predictions_sha256=sha256(predfile),
                all_conv_and_fc=True,ideal_singular_attenuation=True,entrywise_weight_quantization=False)
    write_json(out/f'result_{name}.json',result)
    if mode=='fixed':write_json(out/f'adc_stats_{name}.json',{k:v.stats_dict() for k,v in layers.items()})
    print(f'COMPLETE {name}: {correct}/{len(x)} = {100*correct/len(x):.3f}%',flush=True)
    return result

def verify_ideal(out):
    with np.load(out/'predictions_fp32.npz') as f, np.load(out/'predictions_compiled_ideal.npz') as c:
        assert np.array_equal(f['index'],c['index']) and np.array_equal(f['labels'],c['labels'])
        error=float(np.max(np.abs(f['logits']-c['logits'])))
        disagreements=int(np.sum(f['predictions']!=c['predictions']))
        gate=dict(status='passed' if error<=1e-3 and disagreements==0 else 'failed',
                  test_images=int(len(f['labels'])),max_logit_abs_error=error,prediction_disagreements=disagreements,
                  max_logit_abs_tolerance=1e-3,permitted_prediction_disagreements=0,
                  meaning='Native-C compiled unquantized USV plus ideal interfaces reproduces the pretrained digital model.')
    write_json(out/'ideal_reconstruction_gate.json',gate)
    if gate['status']!='passed':raise RuntimeError(f'Ideal compiled inference gate failed: {gate}')
    return gate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['resnet20','resnet56'],required=True)
    p.add_argument('--compiled',type=Path)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--engine',choices=['native','python'],default='native')
    p.add_argument('--test-n',type=int,default=10000)
    p.add_argument('--calibration-n',type=int,default=2048)
    p.add_argument('--conditions',nargs='*')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(20261129);np.random.seed(20261129)
    compiled=args.compiled or ROOT/'compiled'/args.model
    model,checkpoint=load_model(args.model)
    layers,manifest=replace_layers(model,compiled,engine=args.engine,threads=args.threads);model.eval()
    if manifest['checkpoint_sha256']!=sha256(checkpoint):raise RuntimeError('checkpoint/compiler mismatch')
    all_specs=specs();requested=set(args.conditions) if args.conditions else {s['id'] for s in all_specs}
    if requested-{s['id'] for s in all_specs}:raise ValueError('unrecognized condition')
    selected=[s for s in all_specs if s['id'] in requested]
    args.out.mkdir(parents=True,exist_ok=True)
    config=dict(model=args.model,checkpoint_sha256=sha256(checkpoint),test_n=args.test_n,calibration_n=args.calibration_n,
                compiled_manifest_sha256=sha256(compiled/'manifest.json'),protocol_sha256=sha256(ROOT/'protocol.json'),
                core_source_sha256=sha256(ROOT/'inhouse_layers.py'),runner_source_sha256=sha256(Path(__file__)),
                data_helper_sha256=sha256(ROOT/'common.py'),calibration_observer_sha256=sha256(ROOT/'reference_fixed_adc.py'),
                inference_engine=args.engine,fast_native_source_sha256=sha256(ROOT/'fast_native.c'),
                fast_native_binding_sha256=sha256(ROOT/'fast_native.py'),
                conditions=all_specs,selected_condition_ids=[s['id'] for s in selected],
                quantized_operators=list(layers),tile_size=manifest['tile_size'],tile_count=manifest['tile_count'],
                unitary_mesh_count=manifest['unitary_mesh_count'],batch_size=args.batch_size,threads=args.threads,
                torch_version=torch.__version__,numpy_version=np.__version__,python_version=platform.python_version(),
                timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                physical_scope='Native in-house phase-quantized MZI primitive in an explicitly extended tiled USV and real-ResNet pipeline; ideal singular attenuation.')
    configfile=args.out/'configuration.json'
    if args.resume and configfile.exists():
        previous=json.loads(configfile.read_text())
        for key in ('checkpoint_sha256','test_n','calibration_n','compiled_manifest_sha256','protocol_sha256','core_source_sha256','runner_source_sha256','data_helper_sha256','calibration_observer_sha256','inference_engine','fast_native_source_sha256','fast_native_binding_sha256'):
            if previous[key]!=config[key]:raise RuntimeError(f'Resume configuration mismatch: {key}')
    else:write_json(configfile,config)
    print(f'MODEL {args.model} operators={len(layers)} tiles={manifest["tile_count"]} meshes={manifest["unitary_mesh_count"]} fulltest={args.test_n} threads={torch.get_num_threads()}',flush=True)
    x,y=load_images(args.data,False,args.test_n);cal_x=None;calibrations={}
    for spec in selected:
        name=spec['id']
        if args.resume and (args.out/f'result_{name}.json').exists():
            print(f'SKIP {name}',flush=True);continue
        if name not in ('fp32','compiled_ideal'):
            # A complete digital+compiled baseline is required before any
            # scientific phase-quantized result is interpreted.
            verify_ideal(args.out)
        if spec['adc_bits'] is not None:
            bits=spec['phase_bits']
            if bits not in calibrations:
                calfile=args.out/f'calibration_phase{bits}.json'
                if args.resume and calfile.exists():calibrations[bits]=json.loads(calfile.read_text())
                else:
                    if cal_x is None:cal_x,_=load_images(args.data,True,args.calibration_n)
                    calibrations[bits]=calibrate(model,layers,cal_x,args.batch_size,bits,args.out)
            set_ranges(layers,calibrations[bits])
        evaluate(model,layers,x,y,args.batch_size,spec,args.out)
        if name=='compiled_ideal':verify_ideal(args.out)
        rows=[json.loads((args.out/f'result_{s["id"]}.json').read_text()) for s in all_specs if (args.out/f'result_{s["id"]}.json').exists()]
        with (args.out/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        write_json(args.out/'run_status.json',dict(model=args.model,completed=[r['condition'] for r in rows],
                   all_ten_conditions_complete=len(rows)==len(all_specs),full_test=args.test_n==10000,
                   batch_size=args.batch_size,threads=args.threads))

if __name__=='__main__':main()
