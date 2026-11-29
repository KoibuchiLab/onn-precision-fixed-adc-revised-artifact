#!/usr/bin/env python3
"""Read-only watch and independent review of the complete 24-condition q4 subset.

No inference is imported or launched. No final analysis or figure is generated.
Both interim outputs are written only after all 24 official full-test records
pass independent prediction, count and provenance checks.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import statistics
import time

import numpy as np

from gain_common import sample_gains

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
SEEDS = (2026112901,2026112902,2026112903)
SIMULATORS = ('inhouse','torchonn_compatible')
MODELS = ('resnet20','resnet56')
CONDITIONS = ('direct_q4','proposed_q4_s2')
TEST_SHA = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'
PROTOCOL_SHA = 'bb6c2f09d59f5bbcc0e2643f42af46287055c38a64a4037b074e7c2dbb743016'
STARTUP_SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def required_paths():
    return {(s,m,n,c): HERE/'results'/s/m/'mit_ntt'/f'seed_{n}'/f'result_{c}.json'
            for s in SIMULATORS for m in MODELS for n in SEEDS for c in CONDITIONS}


def ready_paths(paths):
    ready = []
    for key, path in paths.items():
        try:
            row = json.loads(path.read_text())
            if row.get('test_n') == 10000 and row.get('full_test') is True:
                ready.append(key)
        except (OSError, ValueError):
            pass
    return ready


class Evidence:
    def __init__(self):
        self.payloads = {}

    def bytes(self, path):
        path = Path(path).resolve()
        if path not in self.payloads:
            self.payloads[path] = path.read_bytes()
        return self.payloads[path]

    def json(self, path):
        return json.loads(self.bytes(path))

    def sha(self, path):
        return digest_bytes(self.bytes(path))

    def unchanged(self):
        for path, value in self.payloads.items():
            require(digest_bytes(path.read_bytes()) == digest_bytes(value), f'Input changed during review: {path}')

    def bundle_hashes(self):
        return {p.relative_to(BUNDLE).as_posix():digest_bytes(v)
                for p,v in self.payloads.items() if p.is_relative_to(BUNDLE)}


def array_sha(value):
    return digest_bytes(np.ascontiguousarray(value).tobytes())


def validate_condition(key, path, evidence, labels, label_sha, protocol):
    sim, model, seed, condition = key
    native = sim == 'inhouse'
    folder = path.parent
    row = evidence.json(path)
    config_path = folder/'configuration.json'
    config = evidence.json(config_path)
    passes = 1 if condition == 'direct_q4' else 2
    require(row['full_test'] is True and row['test_n'] == 10000 and row['all_conv_and_fc'] is True,
            f'Not a completed full-test condition: {path}')
    require((row['simulator'],row['environment'],row['seed'],row['condition']) ==
            (sim,'mit_ntt',seed,condition), 'Result identity mismatch')
    require((row['input_bits'],row['adc_bits'],row['passes']) == (4,4,passes), 'Wrong q4 mode')
    require(row['configuration_sha256'] == evidence.sha(config_path), 'Configuration hash mismatch')
    require((config['simulator'],config['model'],config['environment'],config['seed'],config['test_n']) ==
            (sim,model,'mit_ntt',seed,10000), 'Configuration identity mismatch')
    require(config['test_batch_sha256'] == TEST_SHA and
            config['ordered_label_sha256' if native else 'labels_sha256'] == label_sha,
            'Official test bytes or ordered labels differ')
    require(config['checkpoint_sha256'] == protocol['weights']['checkpoints'][model], 'Checkpoint pin differs')
    if native:
        expected_names = {'resnet_mit_ntt_revision/native/'+name for name in
            ('evaluate_native_noise.py','inhouse_layers.py','common.py','native_kernel.py','native_gain_kernel.c')}
        expected_names.update(('resnet_mit_ntt_revision/gain_common.py','resnet_mit_ntt_revision/protocol.json',
            'inhouse_resnet_revision/reference_fixed_adc.py','inhouse_resnet_revision/fast_native.c',
            'inhouse_resnet_revision/validation_native/onn_snapshot.c','inhouse_resnet_revision/assets/resnet.py'))
        require(set(config['sources_sha256']) == expected_names, 'Native scientific source key set differs')
        sources = {name:BUNDLE/name for name in config['sources_sha256']}
        expected_sources = config['sources_sha256']
        require(row['phase_bits'] == 6 and row['ideal_singular_attenuation'] is True and
                row['entrywise_weight_quantization'] is False and row['fixed_pre_adc_amplitude_gains'] is True,
                'Native scientific declaration differs')
    else:
        sources = {'core':HERE/'materialized/core_mit_ntt.py','runner':HERE/'materialized/evaluate.py',
            'gain_sampler':HERE/'gain_common.py','original_core':BUNDLE/'resnet_revision/fixed_adc.py',
            'original_runner':BUNDLE/'resnet_revision/evaluate_resnet.py',
            'model_source':BUNDLE/'resnet_revision/assets/resnet.py','protocol':HERE/'protocol.json'}
        expected_sources = config['source_sha256']
        require(set(sources) == set(expected_sources), 'Materialized source key set differs')
        require(row['model'] == model and row['qw'] == row['weight_bits'] == 6 and
                (row['qx'],row['qy'],row['sx']) == (4,4,passes), 'Materialized q4 mode differs')
    for name, source in sources.items():
        require(evidence.sha(source) == expected_sources[name], f'Scientific source changed: {source}')
    pins = [p for p in protocol['reused_clean_evidence'] if p['simulator'] == sim and p['model'] == model]
    require(len(pins) == 4, 'Missing calibration pins')
    calibration_path = BUNDLE/pins[0]['calibration']
    calibration = evidence.json(calibration_path)
    cal_sha = config['frozen_calibration_sha256' if native else 'calibration_sha256']
    require({p['calibration_sha256'] for p in pins} == {cal_sha} == {evidence.sha(calibration_path)},
            'Calibration differs from the frozen clean baseline')
    geometry_path = BUNDLE/'inhouse_resnet_revision/compiled'/model/'manifest.json'
    geometry = {x['name']:x for x in evidence.json(geometry_path)['layers']}
    if native:
        require(config['compiled_manifest_sha256'] == evidence.sha(geometry_path), 'Native geometry manifest differs')
        require(evidence.sha(folder/'frozen_calibration.json') == cal_sha, 'Copied native calibration differs')
    gain_path = folder/('measurement_gains.npz' if native else 'output_gains.npz')
    gain_manifest_path = folder/('measurement_gain_manifest.json' if native else 'gain_manifest.json')
    gain_manifest = evidence.json(gain_manifest_path)
    gain_sha = evidence.sha(gain_path)
    gain_manifest_sha = evidence.sha(gain_manifest_path)
    require(gain_manifest_sha == config['gain_manifest_sha256'], 'Gain manifest hash differs')
    require(gain_sha == config['gain_npz_sha256' if native else 'output_gains_sha256'] ==
            gain_manifest['npz_sha256' if native else 'archive_sha256'], 'Gain archive hash differs')
    if native:
        require(row['gain_manifest_sha256'] == gain_manifest_sha, 'Native result gain link differs')
    with np.load(io.BytesIO(evidence.bytes(gain_path)), allow_pickle=False) as archive:
        require(set(archive.files) == set(config['quantized_operators']) == set(geometry), 'Gain coverage differs')
        for name in archive.files:
            values = archive[name]
            shape = (geometry[name]['input_tiles'],geometry[name]['output_tiles'],32) if native else (geometry[name]['rows'],)
            require(values.shape == shape and values.dtype == np.float32 and np.isfinite(values).all(),
                    'Gain shape/dtype/finiteness differs')
            layer = gain_manifest['layers'][name]
            recorded = layer['array_sha256'] if native else layer['inference_gain_le_float32_sha256']
            require(array_sha(values) == recorded, 'Gain element hash differs')
            regenerated, metadata = sample_gains(shape,model=model,simulator=sim,layer=name,seed=seed,
                environment='mit_ntt',pool_path=BUNDLE/protocol['error_model']['pool'])
            require(np.array_equal(values,regenerated), 'Gain draw does not match its declared realization seed')
            saved_sampling = layer['sampling'] if native else layer
            require(saved_sampling['identity_sha256'] == metadata['identity_sha256'] and
                    saved_sampling['indices_c_order'] == metadata['indices_c_order'], 'Gain sampling metadata differs')
    prediction_path = folder/f'predictions_{condition}.npz'
    adc_path = folder/f'adc_stats_{condition}.json'
    require(evidence.sha(prediction_path) == row['predictions_sha256'], 'Prediction archive hash differs')
    require(evidence.sha(adc_path) == row['adc_stats_sha256'], 'ADC statistics hash differs')
    with np.load(io.BytesIO(evidence.bytes(prediction_path)), allow_pickle=False) as prediction:
        require(set(prediction.files) == {'index','labels','predictions','logits'}, 'Unexpected prediction fields')
        require(prediction['index'].shape == (10000,) and prediction['index'].dtype.kind in 'iu' and
                np.array_equal(prediction['index'],np.arange(10000)), 'Incorrect ordered test indices')
        require(prediction['labels'].shape == (10000,) and prediction['labels'].dtype.kind in 'iu' and
                np.array_equal(prediction['labels'],labels), 'Incorrect official ordered labels')
        logits = prediction['logits']
        require(logits.shape == (10000,10) and logits.dtype == np.float32 and np.isfinite(logits).all(),
                'Invalid full-test logits')
        pred = prediction['predictions']
        require(pred.shape == (10000,) and pred.dtype.kind in 'iu' and np.array_equal(pred,logits.argmax(1)),
                'Saved predictions differ from argmax')
        correct = int(np.count_nonzero(pred == labels))
        require(type(row['correct']) is int and row['correct'] == correct and row['accuracy'] == correct/10000 and
                row['accuracy_percent'] == 100*correct/10000, 'Integer correct/accuracy mismatch')
    adc = evidence.json(adc_path)
    require(set(adc) == set(geometry) == set(calibration['layers']), 'ADC operator coverage differs')
    for name, stats in adc.items():
        if name == 'conv1' or name.startswith('layer1.'):
            patches = 1024
        elif name.startswith('layer2.'):
            patches = 256
        elif name.startswith('layer3.'):
            patches = 64
        elif name == 'fc':
            patches = 1
        else:
            raise RuntimeError('Unknown spatial mapping: ' + name)
        geom = geometry[name]
        per_pass = 10000*patches*(geom['input_tiles']*geom['output_tiles']*64 if native else geom['rows'])
        require(stats['range'] == calibration['layers'][name]['range'], 'ADC range differs')
        require(type(stats['total']) is int and stats['total'] == per_pass*passes, 'ADC geometric count differs')
        require(type(stats['clipped']) is int and 0 <= stats['clipped'] <= stats['total'], 'Invalid clipped count')
        require(math.isclose(stats['clip_rate'],stats['clipped']/stats['total'],abs_tol=1e-14,rel_tol=0),
                'Invalid clipping ratio')
        require(len(stats['by_pass']) == passes, 'Missing ADC pass')
        require(all(x['pass_index'] == i and x['total'] == per_pass for i,x in enumerate(stats['by_pass'],1)),
                'ADC per-pass index/count differs')
        require(sum(x['clipped'] for x in stats['by_pass']) == stats['clipped'], 'ADC clipped pass sum differs')
    return dict(simulator=sim,model=model,environment='mit_ntt',seed=seed,condition=condition,
        test_n=10000,correct=correct,accuracy=correct/10000,
        configuration_sha256=evidence.sha(config_path),gain_manifest_sha256=gain_manifest_sha,
        gain_archive_sha256=gain_sha,result_file=path.relative_to(BUNDLE).as_posix(),
        result_sha256=evidence.sha(path),predictions_file=prediction_path.relative_to(BUNDLE).as_posix(),
        predictions_sha256=evidence.sha(prediction_path),adc_stats_sha256=evidence.sha(adc_path),
        finite_logits=True,official_order_and_labels_match=True,argmax_and_integer_accuracy_match=True,
        frozen_input_and_gain_hashes_match=True,adc_geometry_verified=True)


def summarize(paths, data_root):
    started = datetime.now(timezone.utc).isoformat()
    evidence = Evidence()
    protocol_path = HERE/'protocol.json'
    require(evidence.sha(protocol_path) == PROTOCOL_SHA, 'Protocol changed')
    protocol = evidence.json(protocol_path)
    review = evidence.json(HERE/'independent_source_review.json')
    require(review['status'] == 'passed_source_and_prefix_review' and not review['runtime_gate_remaining'],
            'Independent frozen-source review has not passed')
    for name, expected in review['reviewed_source_sha256'].items():
        require(evidence.sha(HERE/name) == expected, 'Independently reviewed scientific source changed')
    data_path = data_root/'cifar-10-batches-py/test_batch'
    require(evidence.sha(data_path) == TEST_SHA, 'Official CIFAR test input changed')
    data = pickle.loads(evidence.bytes(data_path),encoding='bytes')
    labels = np.asarray(data[b'labels'],np.int64)
    require(labels.shape == (10000,), 'Official label count differs')
    label_sha = array_sha(labels)
    pool = BUNDLE/protocol['error_model']['pool']
    require(evidence.sha(pool) == protocol['error_model']['pool_sha256'], 'Measurement source pool changed')
    records = {key:validate_condition(key,path,evidence,labels,label_sha,protocol) for key,path in paths.items()}
    rows = []
    paired_records = []
    for sim in SIMULATORS:
        for model in MODELS:
            direct_values, two_values, gain_values = [], [], []
            for seed in SEEDS:
                direct = records[sim,model,seed,'direct_q4']
                two = records[sim,model,seed,'proposed_q4_s2']
                for field in ('configuration_sha256','gain_manifest_sha256','gain_archive_sha256'):
                    require(direct[field] == two[field], f'Compared modes do not share {field}')
                direct_value, two_value = 100*direct['accuracy'],100*two['accuracy']
                gain = 100*(two['correct']-direct['correct'])/10000
                direct_values.append(direct_value);two_values.append(two_value);gain_values.append(gain)
                paired_records.append(dict(simulator=sim,model=model,seed=seed,
                    direct_q4_correct=direct['correct'],two_pass_q4_correct=two['correct'],
                    direct_q4_accuracy_percent=direct_value,two_pass_q4_accuracy_percent=two_value,
                    paired_gain_percentage_points=gain))
            row = dict(simulator=sim,model=model,environment='mit_ntt',n_gain_realizations=3,
                checkpoint_count=1,test_images_per_condition=10000,
                direct_q4_mean_percent=statistics.mean(direct_values),
                direct_q4_sample_sd_percent=statistics.stdev(direct_values),
                two_pass_q4_mean_percent=statistics.mean(two_values),
                two_pass_q4_sample_sd_percent=statistics.stdev(two_values),
                paired_gain_mean_percentage_points=statistics.mean(gain_values),
                paired_gain_sample_sd_percentage_points=statistics.stdev(gain_values))
            require(math.isclose(row['two_pass_q4_mean_percent']-row['direct_q4_mean_percent'],
                    row['paired_gain_mean_percentage_points'],abs_tol=1e-12,rel_tol=0), 'Paired mean inconsistency')
            rows.append(row)
    evidence.unchanged()
    require(digest_bytes(Path(__file__).read_bytes()) == STARTUP_SOURCE_SHA,
            'The read-only watcher source changed during execution; restart it before generating outputs')
    csv_path = HERE/'interim_q4_summary.csv'
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    csv_bytes = buffer.getvalue().encode('utf-8')
    receipt = dict(status='complete_for_q4_comparison_only',full_112_condition_study_complete=False,
        full_128_condition_resnet_study_complete=False,final_analysis_generated=False,
        figures_or_tables_generated=False,additional_inference_performed=False,missing_values_imputed=False,
        production_files_modified=False,started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
        all_fixed_gain_draws_reconstructed=True,independent_frozen_source_review_matched=True,
        completed_q4_conditions=24,required_q4_conditions=24,summary_rows=4,paired_comparisons=12,
        gain_realization_seeds=list(SEEDS),input_bits=4,adc_bits=4,compared_passes=[1,2],
        statistics='Arithmetic mean and sample SD (ddof=1) across three fixed amplitude-gain realizations at one pretrained checkpoint. Gain SD uses matched within-realization differences. These are not confidence intervals or training-seed variation.',
        noise_scope='MIT/NTT intensity-derived static pre-ADC amplitude-error model, not a temporal noise law.',
        generator_sha256=STARTUP_SOURCE_SHA,protocol_sha256=PROTOCOL_SHA,
        official_test_labels_sha256=label_sha,input_sha256=evidence.bundle_hashes(),
        external_dataset_input_sha256={'cifar-10-batches-py/test_batch':TEST_SHA},
        external_dataset_path_resolution='Relative to the separately supplied CIFAR-10 data root.',
        summary=rows,paired_realizations=paired_records,conditions=list(records.values()),
        csv_file=csv_path.relative_to(BUNDLE).as_posix(),csv_sha256=digest_bytes(csv_bytes),
        limitations='This complete q4 subset does not certify the unfinished 112-condition sweep, q3/third-pass comparisons, or final figures. No missing condition was inferred or imputed.')
    csv_temp = csv_path.with_suffix('.csv.tmp')
    csv_temp.write_bytes(csv_bytes);csv_temp.replace(csv_path)
    json_path = HERE/'interim_q4_summary.json'
    json_temp = json_path.with_suffix('.json.tmp')
    json_temp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    json_temp.replace(json_path)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--poll-seconds',type=float,default=30)
    args = parser.parse_args()
    require(1 <= args.poll_seconds <= 60, 'Poll interval must be 1–60 seconds')
    paths = required_paths()
    previous = None
    while True:
        ready = ready_paths(paths)
        if len(ready) != previous:
            remaining = [paths[k].relative_to(HERE).as_posix() for k in paths if k not in ready]
            print(json.dumps(dict(q4_complete_markers=len(ready),required=24,missing=remaining)),flush=True)
            previous = len(ready)
        if len(ready) == 24:
            receipt = summarize(paths,args.data.resolve())
            print(json.dumps({k:receipt[k] for k in ('status','full_112_condition_study_complete','summary')},indent=2),flush=True)
            break
        if not args.watch:
            raise SystemExit('The 24-condition q4 subset is incomplete; no outputs written.')
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
