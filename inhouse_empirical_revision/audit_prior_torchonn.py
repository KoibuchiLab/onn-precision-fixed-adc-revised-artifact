#!/usr/bin/env python3
"""Read-only verification of the recovered 504-condition TorchONN study.

No inference is run and no recovered file is rewritten. The only output is a
new audit receipt outside the recovered bundle. Source data and test arrays
are checked against their packaged derivation hashes; every stored prediction
is checked against its condition record and the ordered packaged test labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_PRIOR = ROOT.parent / 'measured_noise_prior/extracted/torchonn_analog_noise_revision_20261129'
ZIP_SHA256 = 'a41d961c2d834720acf46406f544781bcc20e55f4be61740711ad4a57c26d17e'
SPECS = {
    'mnist': ([0], 10000, 10),
    'fashionmnist': ([1], 10000, 10),
    'radchar-small': ([3], 10000, 5),
    'har': ([0, 1, 2], 2947, 6),
    'isolet': ([0, 1, 2], 1559, 26),
}
MODES = {
    'fixed_direct_q6': (6, 1), 'fixed_direct_q5': (5, 1),
    'fixed_direct_q4': (4, 1), 'fixed_sx2_q4': (4, 2), 'fixed_sx3_q4': (4, 3),
    'fixed_direct_q3': (3, 1), 'fixed_sx2_q3': (3, 2), 'fixed_sx3_q3': (3, 3),
}
POOL_HASHES = {
    'stanford': '3a907179304d12edb273b32d212cb9d58fbb6a247d44c7f75cc6ca3f831c0ff9',
    'mit_ntt': '954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def near(a, b, message, atol=1e-12):
    check(math.isclose(float(a), float(b), rel_tol=0., abs_tol=atol), message)


def key(row):
    return (row['dataset'], int(row['model_seed']), row['environment'], int(row['noise_seed']), row['mode'])


def audit(prior, archive=None):
    prior = Path(prior).resolve()
    archive_hash = None
    if archive is not None:
        archive_hash = digest(archive)
        check(archive_hash == ZIP_SHA256, 'Recovered ZIP differs from the pinned source archive')

    analysis = read_json(prior/'results/analysis_manifest.json')
    check(analysis['status'] == 'passed' and analysis['total_conditions'] == 504, 'Prior study is not complete')
    validation = read_json(prior/'results/validation.json')
    check(validation['all_passed'] is True, 'Prior independent validation failed')
    for path, expected in validation['source_sha256'].items():
        check(digest(prior/'code'/Path(path).name) == expected, f'Validated prior source changed: {path}')

    model_spec = read_json(prior/'noise_sources/noise_models.json')
    check(model_spec['noise_seeds'] == [0, 1, 2], 'Prior perturbation realizations changed')
    stanford = model_spec['models']['stanford']
    check(stanford['kind'] == 'additive_empirical' and stanford['factor'] == 1.0
          and stanford['correlation'] == 'independent' and not stanford['bias_removed']
          and not stanford['phase_aligned'], 'Stanford transfer contract differs')
    ntt = model_spec['models']['mit_ntt']
    check(ntt['kind'] == 'static_gain', 'NTT transfer contract differs')
    source_receipts = []
    for environment, entry, filekey, count in (
        ('stanford', stanford, 'residuals_npy', 4004),
        ('mit_ntt', ntt, 'gains_npy', 15000),
    ):
        path = prior/'noise_sources'/entry[filekey]
        observed = digest(path)
        check(observed == entry['sha256'] == POOL_HASHES[environment], 'Source pool provenance mismatch')
        values = np.load(path, allow_pickle=False)
        check(values.shape == (count,) and values.dtype == np.float64 and np.isfinite(values).all(), 'Invalid adopted source pool')
        if environment == 'mit_ntt':
            check(np.all((values >= 0) & (values <= 1)), 'NTT amplitude retention outside [0,1]')
        source_receipts.append(dict(environment=environment, file=str(path.relative_to(prior)), sha256=observed,
                                    count=count, mean=float(values.mean()), sd_population=float(values.std())))

    packaged = read_json(prior/'data/test_only_manifest.json')
    original_by_name = {}
    labels = {}
    data_receipts = []
    for entry in packaged['files']:
        path = prior/'data'/entry['filename']
        check(digest(path) == entry['packaged_npz_sha256'], 'Packaged test-data archive hash mismatch')
        original_by_name[entry['filename']] = entry['original_npz_sha256']
        with np.load(path, allow_pickle=False) as data:
            check(set(data.files) == {a['key'] for a in entry['arrays']}, 'Unexpected packaged test arrays')
            for array in entry['arrays']:
                value = data[array['key']]
                rawhash = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                check(list(value.shape) == array['shape'] and str(value.dtype) == array['dtype'], 'Test-array schema changed')
                check(rawhash == array['original_sha256_c_order_bytes'] == array['packaged_sha256_c_order_bytes'], 'Test-array byte provenance mismatch')
            if entry['filename'] == 'har_isolet_pca64.npz':
                for dataset in ('har', 'isolet'):
                    labels[dataset] = data[f'{dataset}_test_y'].copy()
            else:
                labels[path.stem] = data['test_y'].copy()
        data_receipts.append(dict(filename=entry['filename'], packaged_sha256=entry['packaged_npz_sha256'],
                                  original_npz_sha256=entry['original_npz_sha256'], test_arrays_verified=True))

    input_manifest = read_json(prior/'results/clean/input_manifest.json')
    checkpoints, ranges = {}, {}
    checkpoint_receipts = []
    for entry in input_manifest:
        ds, seed = entry['dataset'], entry['model_seed']
        matches = list((prior/'upstream/checkpoints/torchonn'/ds/f'seed{seed}').glob('*.pt'))
        check(len(matches) == 1 and digest(matches[0]) == entry['checkpoint_sha256'], 'Checkpoint fingerprint mismatch')
        check(entry['data_sha256'] == original_by_name[Path(entry['data_path']).name], 'Evaluation/test-only derivation mismatch')
        check(entry['test_n'] == SPECS[ds][1], 'Wrong official test size')
        checkpoints[ds, seed] = entry['checkpoint_sha256']
        ranges[ds, seed] = tuple(entry['adc_full_scale'])
        checkpoint_receipts.append(dict(dataset=ds, model_seed=seed, sha256=entry['checkpoint_sha256'],
                                        file=str(matches[0].relative_to(prior))))
    check(len(checkpoints) == 9, 'Expected nine prior TorchONN checkpoints')
    for section in ('legacy_three', 'har_isolet'):
        for row in read_csv(prior/f'upstream/results/fixed_adc_bfp_20260810/{section}/torchonn/calibrated_ranges.csv'):
            dsseed = row['dataset'], int(row['seed'])
            check(ranges[dsseed] == (float(row['layer1']), float(row['layer2'])), 'Archived frozen ADC ranges differ')

    rows = read_csv(prior/'results/all_raw_results.csv')
    found = {key(row) for row in rows}
    expected = {(ds, seed, env, nseed, mode)
                for ds, (seeds, _, _) in SPECS.items() for seed in seeds
                for env in ('clean', 'stanford', 'mit_ntt')
                for nseed in ([-1] if env == 'clean' else [0, 1, 2]) for mode in MODES}
    check(len(rows) == len(found) == 504 and found == expected, 'Missing or duplicate prior conditions')
    for receipt in analysis['source_sweeps']:
        folder = prior/'results'/receipt['folder']
        status = read_json(folder/'run_status.json')
        check(status['status'] == 'complete' and status['completed_conditions'] == status['expected_conditions'] == receipt['rows'], 'Source sweep incomplete')
        check(digest(folder/'raw_results.csv') == receipt['sha256'], 'Source raw result CSV changed')

    predictions = []
    indexed = {}
    for row in rows:
        ds, seed, environment, nseed, mode = k = key(row)
        q, passes = MODES[mode]
        n, classes = SPECS[ds][1:]
        check(int(row['test_n']) == n and int(row['qx']) == int(row['qy']) == q
              and int(row['qw']) == 6 and int(row['sx']) == passes, 'Prior mode/count mismatch')
        check(row['checkpoint_sha256'] == checkpoints[ds, seed], 'Condition checkpoint differs')
        for layer, full_scale in enumerate(ranges[ds, seed], start=1):
            near(row[f'adc_range_l{layer}'], full_scale, 'Aggregated CSV ADC range differs')
        check(row['source_residual_sha256'] == ('' if environment == 'clean' else POOL_HASHES[environment]), 'Condition source pool differs')
        tag = f'{ds}_m{seed}_{environment}_n{nseed}_{mode}'
        folder = prior/'results'/row['source_folder']
        condition_file = folder/'conditions'/f'{tag}.json'
        prediction_file = folder/'predictions'/f'{tag}.npz'
        condition = read_json(condition_file)
        check(key(condition) == k, 'Per-condition identity mismatch')
        check((condition['adc_range_l1'], condition['adc_range_l2']) == ranges[ds, seed], 'Exact condition ADC ranges differ')
        for field in ('correct', 'test_n', 'qx', 'qw', 'qy', 'sx'):
            check(int(row[field]) == condition[field], f'CSV/condition mismatch: {field}')
        for field in ('accuracy', 'adc_range_l1', 'adc_range_l2', 'cross_entropy', 'clip_rate_l1', 'clip_rate_l2'):
            near(row[field], condition[field], f'CSV/condition mismatch: {field}')
        with np.load(prediction_file, allow_pickle=False) as record:
            pred, target, correct = record['prediction'], record['target'], record['correct']
            check(pred.shape == target.shape == correct.shape == (n,), 'Prior prediction shape mismatch')
            check(np.array_equal(target, labels[ds]), 'Predictions are not aligned with packaged test inputs')
            check(np.array_equal(correct, pred == target) and int(correct.sum()) == condition['correct'], 'Prediction/correct-count mismatch')
            check(np.all((pred >= 0) & (pred < classes)), 'Predicted class out of range')
        near(condition['accuracy'], condition['correct']/n, 'Prior accuracy not from integer counts')
        for layer, stat in enumerate(condition['layer_stats']):
            width = 256 if layer == 0 else classes
            check(stat['values'] == n*width*passes and 0 <= stat['clipped'] <= stat['values'], 'Prior ADC component count mismatch')
            near(stat['clip_rate'], stat['clipped']/stat['values'], 'Prior clipping count/rate mismatch')
            near(stat['clip_rate'], condition[f'clip_rate_l{layer+1}'], 'Prior clipping CSV/condition mismatch')
        indexed[k] = condition
        predictions.append(dict(dataset=ds, model_seed=seed, environment=environment, noise_seed=nseed, mode=mode,
                                result_file=str(condition_file.relative_to(prior)), result_sha256=digest(condition_file),
                                prediction_file=str(prediction_file.relative_to(prior)), prediction_sha256=digest(prediction_file)))

    summary_checks = 0
    for row in read_csv(prior/'results/summary.csv'):
        vals = [r['accuracy'] for k, r in indexed.items()
                if (k[2], k[0], k[4]) == (row['environment'], row['dataset'], row['mode'])]
        check(len(vals) == int(row['n_replicates']), 'Prior summary replicate count mismatch')
        near(row['mean_accuracy'], np.mean(vals), 'Prior mean summary mismatch')
        near(row['std_accuracy'], np.std(vals, ddof=1) if len(vals)>1 else 0., 'Prior descriptive SD mismatch')
        summary_checks += 1
    gain_checks = 0
    for row in read_csv(prior/'results/paired_gains.csv'):
        ds, environment, q = row['dataset'], row['environment'], int(row['q'])
        lhs = 'fixed_direct_q6' if row['gain_mode'] == 'headroom6' else f"fixed_{row['gain_mode']}_q{q}"
        rhs = f'fixed_direct_q{q}'
        vals = []
        for seed in SPECS[ds][0]:
            for nseed in ([-1] if environment == 'clean' else [0, 1, 2]):
                vals.append(indexed[ds, seed, environment, nseed, lhs]['accuracy'] - indexed[ds, seed, environment, nseed, rhs]['accuracy'])
        check(len(vals) == int(row['n_replicates']), 'Prior paired replicate count mismatch')
        near(row['mean_gain'], np.mean(vals), 'Prior paired mean mismatch')
        near(row['std_gain'], np.std(vals, ddof=1) if len(vals)>1 else 0., 'Prior paired SD mismatch')
        gain_checks += 1
    check(summary_checks == 120 and gain_checks == 90, 'Incomplete summary checks')

    return dict(status='passed', audit_source_sha256=digest(__file__), prior_root=str(prior),
                recovered_zip_sha256=archive_hash, verified_conditions=504, clean_conditions=72,
                empirical_conditions=432, all_ordered_predictions_verified=True, input_derivation_verified=True,
                checkpoint_and_frozen_ranges_verified=True, prior_validation_source_hashes_verified=True,
                summary_rows_recomputed=summary_checks, paired_gain_rows_recomputed=gain_checks,
                source_pools=source_receipts, packaged_test_data=data_receipts,
                checkpoints=checkpoint_receipts, conditions=predictions,
                retained_limitations=[
                    'Eight archived HAR/ISOLET clean correct counts differ by one or two examples; the prior report documents the source-data version mismatch.',
                    'Descriptive SDs mix the explicitly identified checkpoint/perturbation combinations; they are not confidence intervals or independent training runs.',
                    'Stanford residuals use a disclosed ADC-range scale transfer and marginal independence assumptions, not identified temporal receiver noise.',
                    'MIT/NTT gains are normalized diagonal amplitude-retention proxies; off-diagonal leakage, absolute loss and phase are not reconstructed.',
                    'The prior checkpoint path is a real effective-matrix model, not a phase-resolved MZI simulation.',
                ], inference_rerun=False, recovered_files_modified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=DEFAULT_PRIOR)
    parser.add_argument('--archive', type=Path, default=ROOT.parent/'measured_noise_prior/torchonn_analog_noise_revision_20261129.zip')
    parser.add_argument('--output', type=Path, default=ROOT/'results/prior_torchonn_audit.json')
    args = parser.parse_args()
    report = audit(args.prior, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(args.output)
    print(json.dumps({k: report[k] for k in ('status', 'verified_conditions', 'summary_rows_recomputed', 'paired_gain_rows_recomputed', 'inference_rerun')}))


if __name__ == '__main__':
    main()
