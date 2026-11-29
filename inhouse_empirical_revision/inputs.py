"""Pinned original native checkpoints, saved ranges and verified test arrays.

No calibration, PCA refitting or new training is performed. The original
TorchONN-normalized MNIST/Fashion arrays are inverted to integer pixels;
an exact forward-normalization round trip proves that inverse is unambiguous.
Native inference then uses the original pixel/255 convention.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from native_model import CONDITIONS, SPECS

ROOT=Path(__file__).resolve().parent
ORIGINAL_COMMIT='4f25499b4ff59964d05cd26442b6a28cad693ec9'
RADCHAR_TEST_SHA256='ad541c19c3be5cc32c11d711f0c49514cc105a06cbbc6af25292bb7a231673aa'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order='C')).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def load_ranges(artifact):
    base=Path(artifact)/'results/fixed_adc_bfp_20260810'
    result={}
    for rel in ('legacy_three/inhouse/calibrated_ranges.csv','har_isolet/inhouse/calibrated_ranges.csv'):
        for row in read_csv(base/rel):
            result[row['dataset'],int(row['seed'])]=np.array(
                [float(row[f'layer{i}']) for i in (1,2,3)],dtype=np.float32)
    if len(result)!=9:raise ValueError('Expected nine native frozen range configurations')
    return result


def expected_clean(artifact):
    base=Path(artifact)/'results/fixed_adc_bfp_20260810'
    result={};modes={c['mode'] for c in CONDITIONS}
    for rel in ('legacy_three/inhouse/raw_results.csv','har_isolet/inhouse/raw_results.csv',
                'q3_sx3_extension_20260811/inhouse/raw_results.csv'):
        for row in read_csv(base/rel):
            if row['mode'] not in modes:continue
            key=(row['dataset'],int(row['seed']),row['mode'])
            n=int(row['test_n']);value=(round(float(row['accuracy'])*n),n)
            if key in result and result[key]!=value:raise ValueError(f'Conflicting original count: {key}')
            result[key]=value
    if len(result)!=72:raise ValueError(f'Expected 72 archived native finite-mode controls, got {len(result)}')
    return result


def verify_native_preprocessors(artifact,prior):
    prov=json.loads((Path(prior)/'data/provenance_original/har_isolet_provenance.json').read_text())
    checks=[]
    for dataset in ('har','isolet'):
        for seed in (0,1,2):
            path=Path(artifact)/'checkpoints/inhouse'/dataset/f'seed{seed}/preprocessor.npz'
            with np.load(path,allow_pickle=False) as z:
                comparison={key:array_sha256(z[key])==prov['arrays'][dataset+'_'+key]['sha256_c_order_bytes']
                            for key in z.files if dataset+'_'+key in prov['arrays']}
            if not comparison or not all(comparison.values()):
                raise ValueError(f'Native trained preprocessor differs from available test inputs: {path}')
            checks.append(dict(dataset=dataset,model_seed=seed,preprocessor_sha256=sha256(path),
                               arrays_byte_identical_to_original_shared_preprocessing=comparison))
    return checks


def load_prior_test(prior,dataset,radchar_csv=None):
    prior=Path(prior)
    filename='har_isolet_pca64.npz' if dataset in ('har','isolet') else dataset+'.npz'
    prefix=dataset+'_' if dataset in ('har','isolet') else ''
    path=prior/'data'/filename
    manifest=json.loads((prior/'data/test_only_manifest.json').read_text())
    item=next(x for x in manifest['files'] if x['filename']==filename)
    if sha256(path)!=item['packaged_npz_sha256']:raise ValueError('Prior packaged input hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        x=np.ascontiguousarray(z[prefix+'test_x'],dtype=np.float32)
        y=np.ascontiguousarray(z[prefix+'test_y'],dtype=np.int64)
    for key,a in ((prefix+'test_x',x),(prefix+'test_y',y)):
        record=next(r for r in item['arrays'] if r['key']==key)
        if array_sha256(a)!=record['packaged_sha256_c_order_bytes']:
            raise ValueError('Prior input array hash mismatch')
    notes=dict(source_filename=filename,source_packaged_sha256=sha256(path),
               source_original_npz_sha256=item['original_npz_sha256'],
               source_test_array_sha256=array_sha256(x),labels_sha256=array_sha256(y))
    if dataset in ('mnist','fashionmnist'):
        mean,std=(.1307,.3081) if dataset=='mnist' else (.2860,.3530)
        raw=np.rint((x.astype(np.float64)*np.float32(std)+np.float32(mean))*255)
        if raw.min()<0 or raw.max()>255:raise ValueError('Recovered pixels are out of uint8 range')
        pixels=raw.astype(np.uint8)
        native=pixels.astype(np.float32)/np.float32(255)
        reconstructed=(native-np.float32(mean))/np.float32(std)
        if not np.array_equal(reconstructed,x):raise ValueError('Pixel inverse normalization is not exact')
        x=native
        notes.update(native_transform='recover integer pixels then float32 pixels/255',
                     normalized_forward_roundtrip_bitwise_equal=True,pixels_sha256=array_sha256(pixels))
    elif dataset=='radchar-small':
        notes['native_transform']='unchanged original normalized real I/Q features, paired adjacently by C input'
        if radchar_csv is not None:
            radchar_csv=Path(radchar_csv)
            if sha256(radchar_csv)!=RADCHAR_TEST_SHA256:raise ValueError('RadChar CSV hash mismatch')
            original=np.loadtxt(radchar_csv,delimiter=',',dtype=np.float32)
            if not np.array_equal(original[:,1:],x) or not np.array_equal(original[:,0].astype(np.int64),y):
                raise ValueError('RadChar preserved test arrays differ from original CSV')
            notes['radchar_original_csv_sha256']=RADCHAR_TEST_SHA256
            notes['radchar_csv_values_bitwise_equal']=True
    else:
        notes['native_transform']='unchanged original train-fitted PCA64 arrays, paired adjacently by C input'
        notes['archived_fixed_adc_npz_sha256']='2cb5320ce341a32dde7f77f89c0a62f476aa4d4929d7c419974ab6fb6af6d84d'
        notes['fixed_adc_archive_input_file_version_differs']=True
    if x.shape!=(SPECS[dataset]['test_n'],SPECS[dataset]['input_dim']) or y.shape!=(len(x),):
        raise ValueError('Incomplete original held-out test set')
    if not np.isfinite(x).all() or y.min()<0 or y.max()>=SPECS[dataset]['classes']:
        raise ValueError('Invalid native test values or labels')
    notes.update(test_n=len(y),native_test_array_sha256=array_sha256(x))
    return x,y,notes


def prepare(artifact,prior,radchar_csv,output=ROOT):
    """Local packaging/preprocessing only; performs no inference."""
    artifact=Path(artifact);output=Path(output)
    (output/'data').mkdir(parents=True,exist_ok=True)
    (output/'assets/checkpoints').mkdir(parents=True,exist_ok=True)
    preprocessors=verify_native_preprocessors(artifact,prior)
    manifest=dict(original_artifact_commit=ORIGINAL_COMMIT,
                  inference_performed=False,preprocessor_checks=preprocessors,datasets={},checkpoints=[])
    inventory={r['path']:r for r in read_csv(artifact/'CHECKPOINT_INVENTORY.csv')}
    for dataset,spec in SPECS.items():
        x,y,notes=load_prior_test(prior,dataset,radchar_csv=radchar_csv if dataset=='radchar-small' else None)
        destination=output/'data'/(dataset+'.npz')
        np.savez_compressed(destination,test_x=x,test_y=y)
        notes['prepared_file_sha256']=sha256(destination)
        manifest['datasets'][dataset]=notes
        for seed in spec['seeds']:
            source=next((artifact/'checkpoints/inhouse'/dataset/f'seed{seed}').glob('*.bin'))
            rel=source.relative_to(artifact).as_posix()
            record=inventory[rel]
            if sha256(source)!=record['sha256'] or source.stat().st_size!=int(record['bytes']):
                raise ValueError('Native checkpoint differs from public inventory')
            target=output/'assets/checkpoints'/f'{dataset}_seed{seed}.bin'
            shutil.copy2(source,target)
            manifest['checkpoints'].append(dict(dataset=dataset,model_seed=seed,
                source_path=rel,path=target.relative_to(output).as_posix(),sha256=record['sha256']))
    ranges=load_ranges(artifact)
    records=[dict(dataset=d,model_seed=s,ranges=a.tolist()) for (d,s),a in ranges.items()]
    range_meta=dict(calibration='original saved fixed ADC ranges; no recalibration',records=records,
        sources={rel:sha256(artifact/rel) for rel in (
            'results/fixed_adc_bfp_20260810/legacy_three/inhouse/calibrated_ranges.csv',
            'results/fixed_adc_bfp_20260810/har_isolet/inhouse/calibrated_ranges.csv')})
    (output/'assets/frozen_ranges.json').write_text(json.dumps(range_meta,indent=2)+'\n')
    expected=[dict(dataset=d,model_seed=s,mode=m,correct=v[0],test_n=v[1])
              for (d,s,m),v in expected_clean(artifact).items()]
    (output/'assets/archived_clean_counts.json').write_text(json.dumps(expected,indent=2)+'\n')
    (output/'data/input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Prepare original native test inputs and fixed ranges; no inference')
    parser.add_argument('--artifact',type=Path,required=True)
    parser.add_argument('--prior-bundle',type=Path,required=True)
    parser.add_argument('--radchar-test',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    result=prepare(args.artifact,args.prior_bundle,args.radchar_test,args.output)
    print(json.dumps(dict(status='prepared',datasets=list(result['datasets']),checkpoints=len(result['checkpoints']))))
