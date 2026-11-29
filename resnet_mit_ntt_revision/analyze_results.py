#!/usr/bin/env python3
"""Audit full ResNet predictions and combine the declared clean/MIT–NTT study.

Every final output requires all 112 newly executed and 16 archived conditions.
No partial accuracy, pilot, inferred point or missing-condition interpolation is
accepted. Existing five-workload source files remain read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
SIMS = ('inhouse', 'torchonn_compatible')
MODELS = ('resnet20', 'resnet56')
ENVS = ('clean', 'mit_ntt')
SEEDS = (2026112901, 2026112902, 2026112903)
LEGACY = BUNDLE/'inhouse_empirical_revision/results'
CIFAR_TEST_SHA256 = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'
SINGLE_REPLICATE_SD_POLICY = (
    'For n_replicates=1, std_accuracy/std_gain=0 is a schema-compatible numeric '
    'placeholder, not an estimated sample SD. Tables and plots must display a '
    'point estimate without an SD/error bar. Sample SD (ddof=1) is defined only '
    'for n_replicates>1.'
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def standard_mode(condition):
    if condition.startswith('direct_'):
        return 'fixed_'+condition
    _, q, passes = condition.split('_')
    return f'fixed_sx{passes[1:]}_{q}'


def moments(values):
    # The legacy CSV schema is numeric. Consumers must apply the explicit
    # single-replicate display policy rather than print mean +/- 0 for n=1.
    return statistics.fmean(values), statistics.stdev(values) if len(values)>1 else 0.0


def audit_predictions(path, result, labels):
    with np.load(path, allow_pickle=False) as data:
        n = int(result['test_n'])
        require(n==10000, f'Not a full test: {path}')
        require(np.array_equal(data['index'], np.arange(n)), f'Test order mismatch: {path}')
        require(data['labels'].shape==(n,), f'Label shape: {path}')
        require(data['labels'].dtype.kind in 'iu' and
                np.all((data['labels']>=0) & (data['labels']<10)), f'Invalid class labels: {path}')
        if labels is None:
            labels = data['labels'].copy()
        require(np.array_equal(data['labels'], labels), f'Ordered label mismatch: {path}')
        require(data['logits'].shape==(n,10) and np.isfinite(data['logits']).all(), f'Invalid logits: {path}')
        require(np.array_equal(data['predictions'], data['logits'].argmax(1)), f'Prediction/logit mismatch: {path}')
        correct_mask = data['predictions']==labels
        correct = int(correct_mask.sum())
        require(correct==result['correct'] and abs(correct/n-result['accuracy'])<1e-12, f'Accuracy mismatch: {path}')
    return labels, correct_mask


def audit_model_geometry(model, protocol, inputs):
    """Pin actual model/cache identities and derive gain shapes independently.

    Both paths use the same pretrained model, so the audited native manifest
    supplies layer output widths for the materialized path too. Gain archives
    never define their own expected dimensions.
    """
    native = BUNDLE/'inhouse_resnet_revision'
    materialized = BUNDLE/'resnet_revision'
    compiled = native/'compiled'/model
    manifest_path = compiled/'manifest.json'
    native_config_path = native/'results'/model/'configuration.json'
    materialized_config_path = materialized/'results'/model/'configuration.json'
    manifest, native_config, materialized_config = map(
        read_json, (manifest_path, native_config_path, materialized_config_path))
    manifest_hash = sha(manifest_path)
    checkpoint_hash = protocol['weights']['checkpoints'][model]
    require(manifest_hash==native_config['compiled_manifest_sha256'],
            f'Archived compiled manifest changed: {model}')
    require(manifest['model']==model and manifest['tile_size']==32 and
            6 in manifest['phase_bits'], f'Wrong native geometry: {model}')
    require(all(v['checkpoint_sha256']==checkpoint_hash for v in
                (manifest, native_config, materialized_config)), f'Archived checkpoint identity: {model}')
    for folder in (native, materialized):
        checkpoint = folder/'assets'/f'cifar10_{model}-{checkpoint_hash[:8]}.pt'
        require(sha(checkpoint)==checkpoint_hash, f'Checkpoint bytes changed: {checkpoint}')
        model_source = folder/'assets/resnet.py'
        require(sha(model_source)==manifest['model_source_sha256'] and
                sha(model_source)==materialized_config['model_source_sha256'],
                f'Archived model definition changed: {model_source}')
        for path in (checkpoint, model_source):
            inputs[path.relative_to(BUNDLE).as_posix()] = sha(path)
    entries = manifest['layers']
    names = [item['name'] for item in entries]
    require(len(names)==len(set(names)) and names==native_config['quantized_operators'] and
            names==materialized_config['quantized_operators'], f'Archived operator coverage: {model}')
    shapes = {'inhouse': {}, 'torchonn_compatible': {}}
    for item in entries:
        name, rows, cols = item['name'], item['rows'], item['cols']
        ntout, ntin = item['output_tiles'], item['input_tiles']
        require(rows>0 and cols>0 and ntout==(rows+31)//32 and ntin==(cols+31)//32,
                f'Invalid manifest dimensions: {model}/{name}')
        archive = compiled/item['file']
        require(sha(archive)==item['sha256'], f'Compiled tile bytes changed: {archive}')
        with np.load(archive, allow_pickle=False) as tile:
            require(tile['original_weight'].shape==(rows,cols) and
                    tile['gains'].shape==(ntout,ntin) and
                    tile['optical_phase6'].shape==(ntout,ntin,32,32),
                    f'Compiled tile shape differs from manifest: {archive}')
        shapes['inhouse'][name] = (ntin,ntout,32)
        shapes['torchonn_compatible'][name] = (rows,)
        inputs[archive.relative_to(BUNDLE).as_posix()] = sha(archive)
    require(sum(item['tiles'] for item in entries)==manifest['tile_count'],
            f'Compiled tile count mismatch: {model}')
    for path in (manifest_path, native_config_path, materialized_config_path):
        inputs[path.relative_to(BUNDLE).as_posix()] = sha(path)
    return dict(manifest_sha256=manifest_hash, operators=names, shapes=shapes,
                tile_count=manifest['tile_count'], tile_size=32)


def expected_sources(simulator):
    if simulator=='inhouse':
        relatives = ['resnet_mit_ntt_revision/native/'+n for n in
                     ('evaluate_native_noise.py','inhouse_layers.py','common.py','native_kernel.py','native_gain_kernel.c')]
        relatives += ['resnet_mit_ntt_revision/gain_common.py','resnet_mit_ntt_revision/protocol.json',
                      'inhouse_resnet_revision/reference_fixed_adc.py','inhouse_resnet_revision/fast_native.c',
                      'inhouse_resnet_revision/validation_native/onn_snapshot.c','inhouse_resnet_revision/assets/resnet.py']
        return {rel:sha(BUNDLE/rel) for rel in relatives}
    paths = {'core': HERE/'materialized/core_mit_ntt.py', 'runner': HERE/'materialized/evaluate.py',
             'gain_sampler': HERE/'gain_common.py', 'original_core': BUNDLE/'resnet_revision/fixed_adc.py',
             'original_runner': BUNDLE/'resnet_revision/evaluate_resnet.py',
             'model_source': BUNDLE/'resnet_revision/assets/resnet.py', 'protocol': HERE/'protocol.json'}
    return {key:sha(path) for key,path in paths.items()}


def load_complete(results):
    from gain_common import sample_gains, POOL_SHA256, REALIZATION_SEEDS, SAMPLER_VERSION
    protocol = read_json(HERE/'protocol.json')
    require(tuple(protocol['models'])==MODELS and tuple(protocol['simulators'])==SIMS and
            tuple(protocol['error_model']['realization_seeds'])==SEEDS==REALIZATION_SEEDS,
            'Protocol model/path/realization identities differ')
    require(protocol['sampler_version']==SAMPLER_VERSION and
            protocol['error_model']['pool_sha256']==POOL_SHA256 and
            protocol['shared_sampler_sha256']==sha(HERE/'gain_common.py'),
            'Protocol sampler or empirical source changed')
    conditions = {item['id']:item for item in protocol['conditions']}
    require(len(conditions)==8 and len(protocol['conditions'])==8, 'Duplicate/missing protocol conditions')
    reused = protocol['reused_clean_evidence']
    pins = {(item['simulator'],item['model']):item for item in reused}
    sources = {sim:expected_sources(sim) for sim in SIMS}
    rows, masks, labels, inputs = [], {}, None, {}
    geometries = {model:audit_model_geometry(model,protocol,inputs) for model in MODELS}
    normalized_input_hash = None
    inputs[(HERE/'protocol.json').relative_to(BUNDLE).as_posix()] = sha(HERE/'protocol.json')
    inputs[(HERE/'gain_common.py').relative_to(BUNDLE).as_posix()] = sha(HERE/'gain_common.py')
    pool = BUNDLE/protocol['error_model']['pool']
    require(sha(pool)==POOL_SHA256, 'Empirical source pool changed')
    inputs[pool.relative_to(BUNDLE).as_posix()] = sha(pool)

    def accept(sim,model,env,seed,condition,result,predpath,resultpath,origin,config_hash='',gain_hash=''):
        nonlocal labels
        key=(sim,model,env,seed,condition)
        require(key not in masks, f'Duplicate condition: {key}')
        labels, mask = audit_predictions(predpath,result,labels)
        masks[key]=mask
        q,passes=conditions[condition]['input_bits'],conditions[condition]['passes']
        rows.append(dict(simulator='torchonn' if sim=='torchonn_compatible' else sim,
             environment=env,dataset='cifar10_'+model,architecture=model,model_seed=0,
             noise_seed=seed,mode=standard_mode(condition),condition=condition,q=q,passes=passes,
             accuracy=float(result['accuracy']),correct=int(result['correct']),test_n=10000,
             checkpoint_sha256=protocol['weights']['checkpoints'][model],evidence_origin=origin,
             result_file=resultpath.relative_to(BUNDLE).as_posix(),result_sha256=sha(resultpath),
             prediction_file=predpath.relative_to(BUNDLE).as_posix(),prediction_sha256=sha(predpath),
             configuration_sha256=config_hash,gain_archive_sha256=gain_hash))
        inputs[resultpath.relative_to(BUNDLE).as_posix()]=sha(resultpath)
        inputs[predpath.relative_to(BUNDLE).as_posix()]=sha(predpath)

    for item in reused:
        for kind in ('result','predictions','calibration'):
            require(sha(BUNDLE/item[kind])==item[kind+'_sha256'], f'Archived evidence changed: {item[kind]}')
            inputs[item[kind]] = item[kind+'_sha256']
        result=read_json(BUNDLE/item['result'])
        spec=conditions[item['condition']]
        if item['simulator']=='inhouse':
            require(result['condition']==item['original_condition'] and result['phase_bits']==6 and
                    (result['input_bits'],result['adc_bits'],result['passes'])==
                    (spec['input_bits'],spec['adc_bits'],spec['passes']),
                    f'Archived native condition mapping differs: {item["result"]}')
        else:
            require(result['mode']==item['original_condition'] and result['qw']==6 and
                    (result['qx'],result['qy'],result['sx'])==
                    (spec['input_bits'],spec['adc_bits'],spec['passes']),
                    f'Archived materialized condition mapping differs: {item["result"]}')
        accept(item['simulator'],item['model'],'clean',0,item['condition'],result,
               BUNDLE/item['predictions'],BUNDLE/item['result'],'reused_clean')

    require(labels is not None, 'No archived full-test labels available')
    label_hash=hashlib.sha256(np.asarray(labels,dtype='<i8',order='C').tobytes()).hexdigest()

    for sim,model,env in itertools.product(SIMS,MODELS,ENVS):
        for seed in ((0,) if env=='clean' else SEEDS):
            folder=results/sim/model/env/f'seed_{seed}'
            config_path=folder/'configuration.json'
            require(config_path.is_file(),f'Missing full run configuration: {folder}')
            config=read_json(config_path)
            require((config['simulator'],config['model'],config['environment'],config['seed'],config['test_n'])
                    ==(sim,model,env,seed,10000), f'Wrong run identity: {folder}')
            require(config['test_batch_sha256']==CIFAR_TEST_SHA256, f'Wrong official CIFAR test bytes: {folder}')
            label_key='ordered_label_sha256' if sim=='inhouse' else 'labels_sha256'
            require(config[label_key]==label_hash, f'Wrong declared full-test labels: {folder}')
            source_map=config['sources_sha256'] if sim=='inhouse' else config['source_sha256']
            require(source_map==sources[sim],f'Changed run source: {folder}')
            require(config['checkpoint_sha256']==protocol['weights']['checkpoints'][model],f'Changed checkpoint: {folder}')
            geometry=geometries[model]
            require(config['quantized_operators']==geometry['operators'], f'Changed full operator coverage: {folder}')
            if sim=='inhouse':
                require(config['phase_bits']==6 and config['full_test'] is True and
                        config['compiled_manifest_sha256']==geometry['manifest_sha256'] and
                        config['tile_size']==geometry['tile_size'] and config['tile_count']==geometry['tile_count'],
                        f'Wrong frozen phase/cache/geometry identity: {folder}')
                require(config['gain_pool_sha256']==POOL_SHA256, f'Wrong native error source: {folder}')
                if normalized_input_hash is None:
                    normalized_input_hash=config['normalized_input_sha256']
                require(config['normalized_input_sha256']==normalized_input_hash,
                        f'Normalized native test inputs changed between runs: {folder}')
                baseline_gate=BUNDLE/'inhouse_resnet_revision/results'/model/'ideal_reconstruction_gate.json'
                require(sha(baseline_gate)==config['baseline_ideal_gate_sha256'] and
                        read_json(baseline_gate)['status']=='passed', f'Original ideal reconstruction gate changed: {folder}')
                inputs[baseline_gate.relative_to(BUNDLE).as_posix()]=sha(baseline_gate)
            else:
                require(config['weight_bits']==6 and config['actual_torchonn_framework_execution'] is False and
                        config['preprocessing']==protocol['data']['preprocessing'],
                        f'Wrong materialized weight/preprocessing/path identity: {folder}')
            calibration_key='frozen_calibration_sha256' if sim=='inhouse' else 'calibration_sha256'
            require(config[calibration_key]==pins[sim,model]['calibration_sha256'],f'Changed frozen calibration: {folder}')
            gainfile=folder/('measurement_gains.npz' if sim=='inhouse' else 'output_gains.npz')
            gain_key='gain_npz_sha256' if sim=='inhouse' else 'output_gains_sha256'
            require(sha(gainfile)==config[gain_key],f'Gain archive hash mismatch: {folder}')
            manifest=folder/('measurement_gain_manifest.json' if sim=='inhouse' else 'gain_manifest.json')
            require(sha(manifest)==config['gain_manifest_sha256'],f'Gain manifest mismatch: {folder}')
            gain_record=read_json(manifest)
            require((gain_record['simulator'],gain_record['model'],gain_record['environment'],gain_record['seed'])
                    ==(sim,model,env,seed), f'Gain manifest identity mismatch: {folder}')
            require(set(gain_record['layers'])==set(geometry['operators']), f'Gain manifest operator coverage: {folder}')
            with np.load(gainfile,allow_pickle=False) as gainarrays:
                require(set(gainarrays.files)==set(geometry['operators']),f'Gain operator coverage: {folder}')
                for layer in gainarrays.files:
                    actual=gainarrays[layer]
                    shape=geometry['shapes'][sim][layer]
                    require(actual.shape==shape, f'Gain shape differs from model geometry: {folder}/{layer}')
                    expected,metadata=sample_gains(shape,model=model,simulator=sim,layer=layer,seed=seed,environment=env)
                    require(actual.dtype==np.float32 and np.array_equal(actual,expected),f'Gain draw mismatch: {folder}/{layer}')
                    recorded=gain_record['layers'][layer]['sampling'] if sim=='inhouse' else gain_record['layers'][layer]
                    for field in ('canonical_key_json','identity_sha256','source_pool_sha256','shape',
                                  'indices_c_order','selected_gain_float64_c_order',
                                  'selected_gain_le_float64_sha256','inference_gain_le_float32_sha256'):
                        require(recorded[field]==metadata[field], f'Gain sampling metadata mismatch: {folder}/{layer}/{field}')
            config_hash=sha(config_path)
            expected_conditions=protocol['execution']['new_clean_condition_ids'] if env=='clean' else list(conditions)
            actual_conditions={p.stem.removeprefix('result_') for p in folder.glob('result_*.json')}
            require(actual_conditions==set(expected_conditions),f'Incomplete/unexpected conditions: {folder}: {sorted(actual_conditions)}')
            for condition in expected_conditions:
                resultpath=folder/f'result_{condition}.json'
                result=read_json(resultpath)
                require(result['configuration_sha256']==config_hash and result['full_test'] is True,f'Wrong result provenance: {resultpath}')
                require((result['simulator'],result['environment'],result['seed'],result['condition'])
                        ==(sim,env,seed,condition) and result['all_conv_and_fc'] is True,
                        f'Wrong result identity/operator scope: {resultpath}')
                require((result['input_bits'],result['adc_bits'],result['passes'])==
                        (conditions[condition]['input_bits'],conditions[condition]['adc_bits'],conditions[condition]['passes']),
                        f'Wrong interface condition: {resultpath}')
                if sim=='inhouse':
                    require(result['phase_bits']==6 and result['entrywise_weight_quantization'] is False and
                            result['ideal_singular_attenuation'] is True and
                            result['gain_manifest_sha256']==config['gain_manifest_sha256'],
                            f'Wrong native result phase/gain identity: {resultpath}')
                else:
                    require(result['model']==model and result['weight_bits']==result['qw']==6 and
                            (result['qx'],result['qy'],result['sx'])==
                            (conditions[condition]['input_bits'],conditions[condition]['adc_bits'],conditions[condition]['passes']),
                            f'Wrong materialized result model/weight identity: {resultpath}')
                predpath=folder/f'predictions_{condition}.npz'
                require(sha(predpath)==result['predictions_sha256'],f'Prediction file hash: {resultpath}')
                statspath=folder/f'adc_stats_{condition}.json'
                require(sha(statspath)==result['adc_stats_sha256'],f'ADC statistics hash: {resultpath}')
                inputs[statspath.relative_to(BUNDLE).as_posix()]=sha(statspath)
                accept(sim,model,env,seed,condition,result,predpath,resultpath,'new_execution',config_hash,sha(gainfile))
            for path in (config_path,gainfile,manifest):
                inputs[path.relative_to(BUNDLE).as_posix()]=sha(path)
    expected={(s,m,e,n,c) for s,m,e,c in itertools.product(SIMS,MODELS,ENVS,conditions)
              for n in ((0,) if e=='clean' else SEEDS)}
    require(set(masks)==expected and len(rows)==128,'Full 128-condition study incomplete')
    require(sum(r['evidence_origin']=='new_execution' for r in rows)==112,'New execution count differs')
    return protocol,rows,masks,inputs


def summarize(rows,masks):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ('simulator','environment','dataset','mode'))
        groups.setdefault(key,[]).append(row['accuracy'])
    summary=[]
    for (sim,env,dataset,mode),values in sorted(groups.items()):
        mean,sd=moments(values)
        summary.append(dict(simulator=sim,environment=env,dataset=dataset,mode=mode,
             mean_accuracy=mean,std_accuracy=sd,n_replicates=len(values),checkpoint_n=1,
             perturbation_realizations_per_checkpoint=1 if env=='clean' else 3))
    paired=[]
    contrasts=[]
    for sim,model,env,q in itertools.product(SIMS,MODELS,ENVS,(3,4)):
        seeds=(0,) if env=='clean' else SEEDS
        direct=f'direct_q{q}'
        for label,target in [('sx2',f'proposed_q{q}_s2'),('sx3',f'proposed_q{q}_s3'),('headroom6','direct_q6')]:
            gains=[]
            for seed in seeds:
                rhs=masks[sim,model,env,seed,direct]
                lhs=masks[sim,model,env,seed,target]
                gain=float(lhs.mean()-rhs.mean());gains.append(gain)
                contrasts.append(dict(simulator='torchonn' if sim=='torchonn_compatible' else sim,
                    environment=env,dataset='cifar10_'+model,q=q,gain_mode=label,noise_seed=seed,
                    gain=gain,changed_from_wrong_to_correct=int(np.sum(lhs & ~rhs)),
                    changed_from_correct_to_wrong=int(np.sum(~lhs & rhs)),test_n=10000))
            mean,sd=moments(gains)
            paired.append(dict(simulator='torchonn' if sim=='torchonn_compatible' else sim,
                  environment=env,dataset='cifar10_'+model,q=q,gain_mode=label,
                  lhs_mode=standard_mode(target),rhs_mode=standard_mode(direct),mean_gain=mean,std_gain=sd,
                  n_replicates=len(gains),checkpoint_n=1,perturbation_realizations_per_checkpoint=len(gains)))
    return summary,paired,contrasts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    parser.add_argument('--out',type=Path,default=HERE/'analysis')
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args()
    protocol,rows,masks,inputs=load_complete(args.results)
    summary,paired,contrasts=summarize(rows,masks)
    legacy_manifest=read_json(LEGACY/'combined_analysis_manifest.json')
    require(legacy_manifest['all_conditions_complete'] is True and legacy_manifest['total_conditions']==1008,'Legacy study incomplete')
    combined={}
    for name,extra in [('combined_summary.csv',summary),('combined_paired_gains.csv',paired)]:
        path=LEGACY/name
        require(sha(path)==legacy_manifest['output_sha256'][name],f'Legacy CSV changed: {name}')
        old=[r for r in read_csv(path) if r['environment'] in ENVS]
        combined[name]=old+extra
        inputs[path.relative_to(BUNDLE).as_posix()]=sha(path)
    require(len(summary)==64 and len(paired)==48 and len(combined['combined_summary.csv'])==224,'Summary coverage differs')
    require(len(combined['combined_paired_gains.csv'])==168,'Paired coverage differs')
    result=dict(status='passed',all_conditions_complete=True,total_resnet_conditions=128,
        newly_executed_conditions=112,reused_clean_conditions=16,new_mit_ntt_conditions=96,
        new_clean_conditions=16,resnet_summary_rows=64,resnet_paired_gain_rows=48,
        combined_primary_summary_rows=224,combined_primary_paired_gain_rows=168,
        all_full_test_predictions_verified=True,test_images_per_condition=10000,
        all_fixed_gain_draws_reconstructed=True,original_calibration_reused=True,
        gain_shapes_checked_against_archived_model_geometry=True,
        official_test_batch_identity_verified=True,compiled_manifest_and_cache_hashes_verified=True,
        all_result_model_path_phase_weight_identities_verified=True,
        single_replicate_sd_display_policy=SINGLE_REPLICATE_SD_POLICY,
        model_seed_column_policy='model_seed=0 identifies the sole supplied checkpoint, not a known training random seed.',
        negative_outcomes_retained=True,protocol_sha256=sha(HERE/'protocol.json'),
        analyzer_sha256=sha(Path(__file__)),input_sha256=inputs)
    if not args.validate_only:
        args.out.mkdir(parents=True,exist_ok=True)
        outputs={'resnet_raw_results.csv':rows,'resnet_summary.csv':summary,'resnet_paired_gains.csv':paired,
                 'resnet_paired_replicates.csv':contrasts,'combined_primary_summary.csv':combined['combined_summary.csv'],
                 'combined_primary_paired_gains.csv':combined['combined_paired_gains.csv']}
        for name,data in outputs.items():write_csv(args.out/name,data)
        result['output_sha256']={name:sha(args.out/name) for name in outputs}
        write_json(args.out/'analysis_manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_sha256','output_sha256')},indent=2))


if __name__=='__main__':
    main()
