#!/usr/bin/env python3
"""Full-test phase6 ResNet inference with frozen pre-ADC MIT/NTT gains.

This runner reads the existing checkpoints, compiled transfers and calibration
without modifying them. It does not calibrate on the test data or tune gains.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT as BASE,load_model,load_images,sha256,write_json
from inhouse_layers import replace_layers

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=BASE.parent
if str(STUDY) not in sys.path:sys.path.insert(0,str(STUDY))
from gain_common import sample_gains

CONDITIONS={
    'direct_q3':(3,1),'proposed_q3_s2':(3,2),'proposed_q3_s3':(3,3),
    'direct_q4':(4,1),'proposed_q4_s2':(4,2),'proposed_q4_s3':(4,3),
    'direct_q5':(5,1),'direct_q6':(6,1)}
POOL=ROOT/'inhouse_empirical_revision/noise_sources/mit_ntt/diagonal_amplitude_retention.npy'
POOL_SHA='954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0'
MODEL_SHA={'resnet20':'4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8',
           'resnet56':'187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b'}

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def scientific_sources():
    paths=[HERE/'evaluate_native_noise.py',HERE/'inhouse_layers.py',HERE/'common.py',
           HERE/'native_kernel.py',HERE/'native_gain_kernel.c',STUDY/'gain_common.py',STUDY/'protocol.json',
           BASE/'reference_fixed_adc.py',BASE/'fast_native.c',BASE/'validation_native/onn_snapshot.c',
           BASE/'assets/resnet.py']
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in paths}

def set_ranges(layers,calibration):
    if set(layers)!=set(calibration['layers']):raise RuntimeError('Frozen calibration operator mismatch')
    if calibration['phase_bits']!=6 or calibration['training_count']!=2048:
        raise RuntimeError('Expected original phase6/2048 training-only calibration')
    for name,layer in layers.items():layer.adc_range=calibration['layers'][name]['range']

def install_gains(layers,model,seed,environment,out):
    if sha256(POOL)!=POOL_SHA:raise RuntimeError('Empirical pool hash mismatch')
    arrays={};metadata={}
    for name,layer in layers.items():
        values,meta=sample_gains((layer.ntin,layer.ntout,layer.tile_size),model=model,
             simulator='inhouse',layer=name,seed=seed,environment=environment,pool_path=POOL)
        values=np.ascontiguousarray(values,dtype=np.float32)
        layer.set_error_gains(values)
        arrays[name]=values
        metadata[name]={'sampling':meta,'shape':list(values.shape),'dtype':str(values.dtype),
                        'array_sha256':array_sha(values),'minimum':float(values.min()),
                        'maximum':float(values.max()),'mean':float(values.mean(dtype=np.float64))}
    path=out/'measurement_gains.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as prior:
            if set(prior.files)!=set(arrays):raise RuntimeError('Resume gain operator mismatch')
            for name,values in arrays.items():
                if not np.array_equal(prior[name],values):raise RuntimeError('Resume gain draw mismatch: '+name)
    else:
        tmp=out/'measurement_gains.tmp.npz'
        np.savez_compressed(tmp,**arrays);tmp.replace(path)
    report={'environment':environment,'seed':0 if environment=='clean' else seed,
            'model':model,'simulator':'inhouse','gain_pool_sha256':POOL_SHA,
            'npz_sha256':sha256(path),'layers':metadata,
            'layout':'[input_tile,output_tile,physical_output_port]; same gain on both quadratures',
            'held_fixed_across':['test inputs','spatial positions','q','residual passes','methods'],
            'injection':'After each complex tile linear operation and before the tile ADC; before digital SVD gain and BFP exponent restoration'}
    manifestpath=out/'measurement_gain_manifest.json'
    if manifestpath.exists():
        if json.loads(manifestpath.read_text())!=report:
            raise RuntimeError('Existing gain manifest differs from the deterministic current draw')
    else:write_json(manifestpath,report)
    return report

def validate_existing(out,name,expected_n,labels):
    resultpath=out/f'result_{name}.json';predpath=out/f'predictions_{name}.npz'
    if not resultpath.exists():return None
    r=json.loads(resultpath.read_text())
    if r['test_n']!=expected_n or r['condition']!=name or r['predictions_sha256']!=sha256(predpath):
        raise RuntimeError('Completed result is stale or corrupted: '+name)
    if r['adc_stats_sha256']!=sha256(out/f'adc_stats_{name}.json'):
        raise RuntimeError('Completed ADC statistics are stale or corrupted: '+name)
    if r['configuration_sha256']!=sha256(out/'configuration.json') or r['gain_manifest_sha256']!=sha256(out/'measurement_gain_manifest.json'):
        raise RuntimeError('Completed result belongs to a different scientific configuration or gain draw: '+name)
    config=json.loads((out/'configuration.json').read_text())
    for key in ('simulator','environment','seed'):
        if r[key]!=config[key]:raise RuntimeError('Completed result identity mismatch: '+key)
    q,sx=CONDITIONS[name]
    if (r['input_bits'],r['adc_bits'],r['passes'],r['phase_bits'])!=(q,q,sx,6):
        raise RuntimeError('Completed interface condition mismatch: '+name)
    if r['accuracy']!=r['correct']/expected_n or r['accuracy_percent']!=100*r['correct']/expected_n:
        raise RuntimeError('Completed accuracy scalar mismatch: '+name)
    with np.load(predpath,allow_pickle=False) as p:
        if p['logits'].shape!=(expected_n,10) or not np.isfinite(p['logits']).all():
            raise RuntimeError('Completed logits shape or finiteness mismatch: '+name)
        if not np.array_equal(p['index'],np.arange(expected_n)) or not np.array_equal(p['labels'],labels):
            raise RuntimeError('Completed predictions have wrong test ordering: '+name)
        if not np.array_equal(p['predictions'],p['logits'].argmax(1)):
            raise RuntimeError('Prediction/logit mismatch: '+name)
        if int(np.sum(p['predictions']==labels))!=r['correct']:
            raise RuntimeError('Completed accuracy mismatch: '+name)
    return r

@torch.inference_mode()
def evaluate(model,layers,x,y,batch_size,name,out,environment,seed):
    q,sx=CONDITIONS[name]
    for layer in layers.values():layer.set_mode('fixed',phase_bits=6,q=q,sx=sx)
    start=time.perf_counter();correct=0;loss=0.;outputs=[]
    for offset in range(0,len(x),batch_size):
        logits=model(x[offset:offset+batch_size])
        if not bool(torch.isfinite(logits).all()):raise FloatingPointError(f'{name}: nonfinite logits at {offset}')
        labels=y[offset:offset+batch_size]
        correct+=int((logits.argmax(1)==labels).sum())
        loss+=float(F.cross_entropy(logits,labels,reduction='sum'))
        outputs.append(logits.numpy())
        n=min(offset+batch_size,len(x))
        if n//512 != offset//512 or n==len(x):
            print(f'EVAL {environment} seed={seed} {name} n={n}/{len(x)} correct={correct} accuracy={100*correct/n:.3f} seconds={time.perf_counter()-start:.1f}',flush=True)
    logits=np.concatenate(outputs);predictions=logits.argmax(1)
    predfile=out/f'predictions_{name}.npz';temp=out/f'predictions_{name}.tmp.npz'
    np.savez_compressed(temp,index=np.arange(len(x)),labels=y.numpy(),predictions=predictions,logits=logits)
    temp.replace(predfile)
    result={'condition':name,'mode':'fixed','simulator':'inhouse','environment':environment,
            'seed':seed,'phase_bits':6,'input_bits':q,'adc_bits':q,'passes':sx,
            'test_n':len(x),'full_test':len(x)==10000,'correct':correct,'accuracy':correct/len(x),
            'accuracy_percent':100*correct/len(x),'cross_entropy':loss/len(x),
            'elapsed_seconds':time.perf_counter()-start,'predictions_sha256':sha256(predfile),
            'all_conv_and_fc':True,'ideal_singular_attenuation':True,'entrywise_weight_quantization':False,
            'fixed_pre_adc_amplitude_gains':True,'gain_manifest_sha256':sha256(out/'measurement_gain_manifest.json'),
            'configuration_sha256':sha256(out/'configuration.json')}
    write_json(out/f'adc_stats_{name}.json',{k:v.stats_dict() for k,v in layers.items()})
    result['adc_stats_sha256']=sha256(out/f'adc_stats_{name}.json')
    write_json(out/f'result_{name}.json',result)
    print(f'COMPLETE {environment} seed={seed} {name}: {correct}/{len(x)} = {100*correct/len(x):.3f}%',flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(MODEL_SHA),required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--environment',choices=['clean','mit_ntt'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--conditions',nargs='+',choices=list(CONDITIONS),default=list(CONDITIONS))
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--test-n',type=int,default=10000);p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.environment=='clean':args.seed=0
    elif args.seed not in (2026112901,2026112902,2026112903):raise ValueError('Use one of the three predeclared gain realization seeds')
    if args.batch_size<1 or args.threads<1 or not 1<=args.test_n<=10000:raise ValueError('Invalid execution sizes')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(20261129);np.random.seed(20261129)
    args.out.mkdir(parents=True,exist_ok=True)
    configfile=args.out/'configuration.json'
    if configfile.exists() and not args.resume:raise RuntimeError('Output already contains a configuration; use --resume or a new directory')
    model,checkpoint=load_model(args.model)
    if sha256(checkpoint)!=MODEL_SHA[args.model]:raise RuntimeError('Checkpoint hash mismatch')
    compiled=BASE/'compiled'/args.model
    layers,manifest=replace_layers(model,compiled,engine='native',threads=args.threads);model.eval()
    if manifest['checkpoint_sha256']!=sha256(checkpoint):raise RuntimeError('Checkpoint/compiler mismatch')
    calibrationfile=BASE/'results'/args.model/'calibration_phase6.json'
    protocol=json.loads((STUDY/'protocol.json').read_text())
    expected_calibration_hashes={r['calibration_sha256'] for r in protocol['reused_clean_evidence']
                                 if r['model']==args.model and r['simulator']=='inhouse'}
    if expected_calibration_hashes!={sha256(calibrationfile)}:
        raise RuntimeError('Frozen calibration differs from the protocol-pinned baseline')
    calibration=json.loads(calibrationfile.read_text());set_ranges(layers,calibration)
    baselinegate=BASE/'results'/args.model/'ideal_reconstruction_gate.json'
    if json.loads(baselinegate.read_text())['status']!='passed':raise RuntimeError('Original ideal reconstruction gate did not pass')
    x,y=load_images(args.data,False,args.test_n)
    gains=install_gains(layers,args.model,args.seed,args.environment,args.out)
    config={'model':args.model,'simulator':'inhouse','environment':args.environment,'seed':args.seed,
            'checkpoint_sha256':sha256(checkpoint),'test_n':args.test_n,'full_test':args.test_n==10000,
            'compiled_manifest_sha256':sha256(compiled/'manifest.json'),
            'frozen_calibration_sha256':sha256(calibrationfile),'baseline_ideal_gate_sha256':sha256(baselinegate),
            'sources_sha256':scientific_sources(),'gain_npz_sha256':gains['npz_sha256'],
            'gain_pool_sha256':POOL_SHA,'gain_manifest_sha256':sha256(args.out/'measurement_gain_manifest.json'),
            'test_batch_sha256':sha256(args.data/'cifar-10-batches-py/test_batch'),
            'normalized_input_sha256':array_sha(x.numpy()),'ordered_label_sha256':array_sha(y.numpy()),
            'allowed_conditions':{k:{'q':v[0],'passes':v[1]} for k,v in CONDITIONS.items()},
            'quantized_operators':list(layers),'tile_size':manifest['tile_size'],'tile_count':manifest['tile_count'],
            'torch_version':torch.__version__,'numpy_version':np.__version__,'python_version':platform.python_version(),
            'phase_bits':6,'calibration_reused':True,'training_or_test_tuning':False,
            'static_gain_note':'One measured intensity-derived amplitude gain per tile physical output port; the same value on I/Q and all inputs/q/passes.'}
    if configfile.exists():
        old=json.loads(configfile.read_text())
        if old!=config:
            changed=[k for k in set(old)|set(config) if old.get(k)!=config.get(k)]
            raise RuntimeError('Resume scientific configuration mismatch: '+', '.join(changed))
        if sha256(args.out/'frozen_calibration.json')!=sha256(calibrationfile):
            raise RuntimeError('Stored frozen calibration has changed')
    else:
        write_json(configfile,config)
        (args.out/'frozen_calibration.json').write_bytes(calibrationfile.read_bytes())
    invocation={'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                'requested_conditions':args.conditions,'batch_size':args.batch_size,'threads':args.threads,
                'test_n':args.test_n,'resume':args.resume}
    history=args.out/'execution_history.json'
    records=json.loads(history.read_text()) if history.exists() else []
    records.append(invocation);write_json(history,records)
    print(f'MODEL {args.model} environment={args.environment} seed={args.seed} operators={len(layers)} tiles={manifest["tile_count"]} test_n={len(x)} threads={args.threads} batch={args.batch_size}',flush=True)
    for name in args.conditions:
        if args.resume and validate_existing(args.out,name,len(x),y.numpy()) is not None:
            print('SKIP completed '+name,flush=True)
        else:evaluate(model,layers,x,y,args.batch_size,name,args.out,args.environment,args.seed)
        rows=[]
        for candidate in CONDITIONS:
            row=validate_existing(args.out,candidate,len(x),y.numpy())
            if row is not None:rows.append(row)
        with (args.out/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        completed={r['condition'] for r in rows}
        write_json(args.out/'run_status.json',{'model':args.model,'environment':args.environment,'seed':args.seed,
                   'completed':sorted(completed),'test_n':len(x),'full_test':len(x)==10000,
                   'all_eight_conditions_complete':len(x)==10000 and completed==set(CONDITIONS),
                   'requested_conditions_complete':set(args.conditions)<=completed,
                   'batch_size':args.batch_size,'threads':args.threads})

if __name__=='__main__':main()
