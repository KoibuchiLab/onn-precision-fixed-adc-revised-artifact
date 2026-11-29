#!/usr/bin/env python3
"""Evaluate the original in-house complex ONN with pinned empirical errors.

Full execution requires a current independent numerical-validation receipt.
Small --test-limit fixtures are explicitly marked incomplete and cannot be
reported as full-test results. No range calibration or checkpoint training
occurs in this runner. Prior evidence is read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from inputs import array_sha256,sha256
from native_model import CONDITIONS,SPECS,EmpiricalBank,InhouseModel,load_checkpoint

ROOT=Path(__file__).resolve().parent
POOL_FILES={'stanford':'noise_sources/stanford/residual_complex_fraction.npy',
            'mit_ntt':'noise_sources/mit_ntt/diagonal_amplitude_retention.npy'}
POOL_SHA256={'stanford':'5e19cc236540ffc4c3d4152265510ac3d66d77e5b5a16c835d1ab3aae4504c5e',
             'mit_ntt':'954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0'}
SOURCE_FILES=('native_model.py','native_backend.py','native_ops.c','inputs.py','run_empirical.py',
              'native/native_mzi.c','native/native_reference.py','native/onn_snapshot.c')


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def require_validation():
    path=ROOT/'results/validation_empirical.json'
    if not path.is_file():raise RuntimeError('Full inference requires results/validation_empirical.json')
    validation=json.loads(path.read_text())
    if validation.get('status')!='passed':raise RuntimeError('Independent native empirical validation did not pass')
    for name,digest in validation['source_hashes'].items():
        if sha256(ROOT/name)!=digest:raise RuntimeError(f'Numerical validation is stale: {name}')
    return sha256(path)


def evaluate(model,x,y,condition,bank,batch_size):
    model.reset_stats();scores=[]
    for start in range(0,len(y),batch_size):
        stop=min(start+batch_size,len(y))
        scores.append(model.forward(x[start:stop],condition,bank=bank,start=start))
    powers=np.concatenate(scores)
    if powers.shape!=(len(y),model.checkpoint.classes) or not np.isfinite(powers).all():
        raise RuntimeError('Native model returned invalid power scores')
    prediction=powers.argmax(axis=1).astype(np.int64)
    correct=int(np.count_nonzero(prediction==y))
    target=np.zeros_like(powers);target[np.arange(len(y)),y]=1
    mse=float(np.square(powers.astype(np.float64)-target).sum()/len(y))
    stats=model.stats_dict()
    for layer,n in enumerate(model.checkpoint.widths):
        expected=len(y)*n*2*int(condition['sx'])
        if stats[layer]['values']!=expected:
            raise RuntimeError(f'Full-port ADC accounting mismatch in layer {layer}')
        if stats[layer]['vector_passes']!=len(y)*int(condition['sx']):
            raise RuntimeError('A scheduled residual pass was skipped')
    return correct,prediction,powers,mse,stats


def bank_manifest(bank):
    if bank is None:return dict(environment='clean')
    if bank.environment=='stanford':
        hashes={f'layer{l}_pass{p}':array_sha256(a) for (l,p),a in bank.arrays.items()}
    else:hashes={f'layer{l}':array_sha256(a) for l,a in enumerate(bank.gains)}
    return dict(environment=bank.environment,source_dtype=bank.source_dtype,
                source_array_sha256=bank.source_array_sha256,target_dtype='complex64' if bank.environment=='stanford' else 'float32',
                sampled_array_sha256=hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=ROOT/'results/empirical')
    parser.add_argument('--datasets',nargs='+',choices=list(SPECS),default=list(SPECS))
    parser.add_argument('--model-seeds',nargs='+',type=int)
    parser.add_argument('--environments',nargs='+',choices=['clean','stanford','mit_ntt'],default=['clean'])
    parser.add_argument('--noise-seeds',nargs='+',type=int,choices=[0,1,2],default=[0,1,2])
    parser.add_argument('--modes',nargs='+',choices=[c['mode'] for c in CONDITIONS])
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--test-limit',type=int,default=0,
                        help='Small validation fixture only; zero means all official test examples')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--fingerprint-policy',choices=['strict','record'],default='record',
                        help='Record preserves all observed differences from the archived input-file version')
    args=parser.parse_args()
    for name in ('datasets','model_seeds','environments','noise_seeds','modes'):
        values=getattr(args,name)
        if values is not None and len(values)!=len(set(values)):
            raise ValueError(f'Duplicate --{name.replace("_","-")} values are not allowed')
    if args.batch_size<1 or args.threads<1 or args.test_limit<0:
        raise ValueError('Invalid batch/thread/fixture argument')
    if args.test_limit>64:raise ValueError('Partial execution is limited to at most 64 correctness-fixture examples')
    validation_hash=require_validation() if args.test_limit==0 else None
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    conditions=[c for c in CONDITIONS if args.modes is None or c['mode'] in args.modes]
    selected_seeds={d:[s for s in SPECS[d]['seeds'] if args.model_seeds is None or s in args.model_seeds]
                    for d in args.datasets}
    if any(not s for s in selected_seeds.values()):raise ValueError('A selected dataset has no matching trained seed')
    count=sum(len(s) for s in selected_seeds.values())*len(conditions)*sum(
        1 if e=='clean' else len(args.noise_seeds) for e in args.environments)
    protocol_hash=sha256(ROOT/'protocol.json')
    sources={name:sha256(ROOT/name) for name in SOURCE_FILES}
    input_manifest=json.loads((ROOT/'data/input_manifest.json').read_text())
    ranges={(r['dataset'],r['model_seed']):r['ranges']
            for r in json.loads((ROOT/'assets/frozen_ranges.json').read_text())['records']}
    expected={(r['dataset'],r['model_seed'],r['mode']):(r['correct'],r['test_n'])
              for r in json.loads((ROOT/'assets/archived_clean_counts.json').read_text())}
    common=dict(protocol_sha256=protocol_hash,source_hashes=sources,
        validation_sha256=validation_hash,frozen_ranges_sha256=sha256(ROOT/'assets/frozen_ranges.json'),
        input_manifest_sha256=sha256(ROOT/'data/input_manifest.json'),
        datasets=args.datasets,environments=args.environments,model_seeds=selected_seeds,
        noise_seeds=args.noise_seeds,conditions=conditions,batch_size=args.batch_size,threads=args.threads,
        full_test=args.test_limit==0,test_limit=args.test_limit,
        original_network='three-layer trained native complex MZI ONN with AIST and power readout',
        native_c_phase_bits=6,range_recalibration_under_noise=False,
        fixed_full_port_ADC_before_BFP_alignment=True,zero_residual_passes_skipped=False,
        torch_version=torch.__version__,numpy_version=np.__version__)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    config_path=args.out_dir/'configuration.json'
    if config_path.exists() and not args.resume:
        raise RuntimeError('Output already contains a run; use --resume or a separate output directory')
    if args.resume and config_path.exists():
        old=json.loads(config_path.read_text())
        if old!=common:raise RuntimeError('Resume configuration differs; use a separate output directory')
    atomic_json(config_path,common)
    rows=[];fingerprints=[];done=0
    atomic_json(args.out_dir/'run_status.json',dict(status='running',expected_conditions=count,
        completed_conditions=done,full_test=args.test_limit==0))
    for dataset in args.datasets:
        data_path=ROOT/'data'/(dataset+'.npz')
        if sha256(data_path)!=input_manifest['datasets'][dataset]['prepared_file_sha256']:
            raise RuntimeError('Prepared native test input changed')
        with np.load(data_path,allow_pickle=False) as z:
            x=np.ascontiguousarray(z['test_x'],dtype=np.float32)
            y=np.ascontiguousarray(z['test_y'],dtype=np.int64)
        spec=SPECS[dataset]
        if x.shape!=(spec['test_n'],spec['input_dim']) or y.shape!=(spec['test_n'],):
            raise RuntimeError('Prepared input does not contain the complete official test split')
        if not np.isfinite(x).all() or (y<0).any() or (y>=spec['classes']).any():
            raise RuntimeError('Invalid prepared native input or labels')
        if args.test_limit:x=x[:args.test_limit];y=y[:args.test_limit]
        for model_seed in selected_seeds[dataset]:
            cp=ROOT/'assets/checkpoints'/f'{dataset}_seed{model_seed}.bin'
            checkpoint=load_checkpoint(cp,dataset)
            manifest_cp=next(r for r in input_manifest['checkpoints']
                             if r['dataset']==dataset and r['model_seed']==model_seed)
            if checkpoint.sha256!=manifest_cp['sha256']:raise RuntimeError('Original native checkpoint changed')
            model=InhouseModel(checkpoint,ranges[dataset,model_seed],ROOT/'compiled',threads=args.threads)
            model.matrices(6)
            for environment in args.environments:
                for noise_seed in ([-1] if environment=='clean' else args.noise_seeds):
                    bank=None;pool_hash=''
                    if environment!='clean':
                        pool_path=ROOT/POOL_FILES[environment];pool_hash=sha256(pool_path)
                        if pool_hash!=POOL_SHA256[environment]:raise RuntimeError('Pinned measured source pool changed')
                        bank=EmpiricalBank(np.load(pool_path,allow_pickle=False),len(y),checkpoint.widths,
                            dataset=dataset,model_seed=model_seed,noise_seed=noise_seed,environment=environment)
                    sample_provenance=bank_manifest(bank)
                    for condition in conditions:
                        tag=f"{dataset}_m{model_seed}_{environment}_n{noise_seed}_{condition['mode']}"
                        result_path=args.out_dir/'conditions'/(tag+'.json')
                        prediction_path=args.out_dir/'predictions'/(tag+'.npz')
                        contract=dict(protocol_sha256=protocol_hash,source_hashes=sources,
                            checkpoint_sha256=checkpoint.sha256,data_sha256=sha256(data_path),
                            frozen_ranges_sha256=common['frozen_ranges_sha256'],
                            source_residual_sha256=pool_hash,full_test=args.test_limit==0,test_n=len(y))
                        if args.resume and result_path.exists() and prediction_path.exists():
                            row=json.loads(result_path.read_text())
                            if row.get('contract')!=contract or row['prediction_sha256']!=sha256(prediction_path):
                                raise RuntimeError(f'Stale resumed native result: {tag}')
                            identity=dict(dataset=dataset,model_seed=model_seed,environment=environment,
                                          noise_seed=noise_seed,**condition)
                            if any(row.get(k)!=v for k,v in identity.items()) or row.get('bank_manifest')!=sample_provenance:
                                raise RuntimeError(f'Resumed native condition identity or common draws differ: {tag}')
                        else:
                            begin=time.monotonic()
                            correct,pred,powers,mse,stats=evaluate(model,x,y,condition,bank,args.batch_size)
                            prediction_path.parent.mkdir(parents=True,exist_ok=True)
                            np.savez_compressed(prediction_path,prediction=pred,target=y,correct=pred==y,
                                                index=np.arange(len(y)),power_scores=powers)
                            row=dict(simulator='In-house',dataset=dataset,model_seed=model_seed,
                                environment=environment,noise_seed=noise_seed,**condition,
                                test_n=len(y),correct=correct,accuracy=correct/len(y),
                                power_mse_loss=mse,elapsed_seconds=time.monotonic()-begin,
                                adc_range_mode='original-frozen-training-calibration',
                                **{f'adc_range_l{i+1}':float(v) for i,v in enumerate(model.ranges)},
                                source_residual_sha256=pool_hash,checkpoint_sha256=checkpoint.sha256,
                                perturbation_kind={'clean':'none','stanford':'joint_complex_additive_empirical',
                                                   'mit_ntt':'static_real_amplitude_gain'}[environment],
                                layer_stats=stats,bank_manifest=sample_provenance,contract=contract,
                                prediction_sha256=sha256(prediction_path),full_test=args.test_limit==0)
                            atomic_json(result_path,row)
                        rows.append(row);done+=1
                        if environment=='clean' and args.test_limit==0:
                            ref=expected[dataset,model_seed,condition['mode']]
                            check=dict(dataset=dataset,model_seed=model_seed,mode=condition['mode'],
                                actual_correct=row['correct'],expected_correct=ref[0],test_n=len(y),
                                delta_correct=row['correct']-ref[0],passed=(row['correct'],len(y))==ref,
                                input_file_version_note=input_manifest['datasets'][dataset].get(
                                    'fixed_adc_archive_input_file_version_differs',False))
                            fingerprints.append(check)
                            atomic_json(args.out_dir/'clean_fingerprint.json',fingerprints)
                            if not check['passed'] and args.fingerprint_policy=='strict':
                                atomic_json(args.out_dir/'run_status.json',dict(status='blocked_clean_fingerprint_mismatch',
                                    condition=check,expected_conditions=count,completed_conditions=done,full_test=True))
                                raise RuntimeError(f'Observed native clean fingerprint difference: {check}')
                        print(f"{done}/{count} {tag}: {row['correct']}/{len(y)} = {100*row['accuracy']:.5f}%",flush=True)
                        atomic_json(args.out_dir/'run_status.json',dict(status='running',expected_conditions=count,
                            completed_conditions=done,latest=tag,full_test=args.test_limit==0))
    flat=[{k:v for k,v in r.items() if k not in ('layer_stats','bank_manifest','contract')} for r in rows]
    keys={(r['dataset'],r['model_seed'],r['environment'],r['noise_seed'],r['mode']) for r in rows}
    full_keys={(d,s,e,n,c['mode']) for d,spec in SPECS.items() for s in spec['seeds']
               for e in ('clean','stanford','mit_ntt') for n in ([-1] if e=='clean' else [0,1,2])
               for c in CONDITIONS}
    if len(keys)!=len(rows):raise RuntimeError('A duplicate condition reached final output')
    fields=list(flat[0])
    with (args.out_dir/'raw_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(flat)
    atomic_json(args.out_dir/'run_status.json',dict(status='complete',expected_conditions=count,
        completed_conditions=done,full_test=args.test_limit==0,datasets=args.datasets,
        environments=args.environments,noise_seeds=args.noise_seeds,conditions=conditions,
        all_selected_conditions_complete=done==count,
        all_504_conditions_complete=keys==full_keys and args.test_limit==0,
        all_clean_fingerprints_passed=all(r['passed'] for r in fingerprints) if fingerprints else None,
        clean_fingerprint_mismatches=sum(not r['passed'] for r in fingerprints),
        fingerprint_policy=args.fingerprint_policy,configuration_sha256=sha256(config_path)))


if __name__=='__main__':main()
