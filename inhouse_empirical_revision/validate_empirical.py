#!/usr/bin/env python3
"""Independent numerical gates for original-native empirical output errors.

Only small source/numerical fixtures are evaluated. This script does not run a
benchmark or select perturbation strength. The real quantizer and BFP/ADC
scalar loops below are independent of the production fused C implementation;
the original C network also supplies a separate clean reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from native_backend import NativeBackend, ROOT, sha256
from native_model import CONDITIONS, EmpiricalBank, InhouseModel, load_checkpoint


SOURCE_FILES = (
    'native_ops.c', 'native_backend.py', 'native_model.py', 'inputs.py',
    'native/onn_snapshot.c', 'native/native_mzi.c', 'native/native_reference.py',
    'protocol.json',
)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, tolerance, context):
    error = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    require(error <= tolerance, f'{context}: error {error} > {tolerance}')
    return error


def scalar_quantize(value, scale, bits):
    value, scale = np.float32(value), np.float32(scale)
    if bits <= 0:
        return value
    maximum = 2**(bits-1)-1
    if maximum <= 0:
        return value
    if scale < np.float32(1e-12):
        return np.float32(0.)
    integer = float(np.rint(float(value)/float(scale)*maximum))
    integer = min(float(maximum), max(-float(maximum), integer))
    return np.float32(float(scale)*integer/maximum)


def scalar_bfp(vector, bits):
    vector = np.asarray(vector, dtype=np.complex64)
    maximum = max(max(abs(float(v.real)), abs(float(v.imag))) for v in vector)
    alpha = np.float32(1. if maximum < np.float32(1e-12) else 2.**math.ceil(math.log2(maximum)))
    mantissa, residual = np.empty_like(vector), np.empty_like(vector)
    for index, value in enumerate(vector):
        re = scalar_quantize(np.float32(value.real/alpha), 1., bits)
        im = scalar_quantize(np.float32(value.imag/alpha), 1., bits)
        mantissa[index] = complex(re, im)
        residual[index] = complex(np.float32(value.real-np.float32(alpha*re)),
                                  np.float32(value.imag-np.float32(alpha*im)))
    return mantissa, alpha, residual


def scalar_readout(clean, adc_range, bits, alpha, perturb, environment, accumulator=None):
    clean = np.asarray(clean, dtype=np.complex64)
    adc_range = np.float32(adc_range)
    out = np.zeros_like(clean) if accumulator is None else accumulator.copy()
    stats = dict(values=0, clipped=0, clean_signal_sq=0., analog_error_sq=0., adc_error_sq=0., total_error_sq=0.)
    for b in range(len(clean)):
        for j in range(clean.shape[1]):
            components = []
            for quadrature in ('real', 'imag'):
                c = np.float32(getattr(clean[b, j], quadrature))
                if environment == 'stanford':
                    e = np.float32(getattr(perturb[b, j], quadrature))
                    observed = np.float32(c+np.float32(adc_range*e))
                elif environment == 'mit_ntt':
                    observed = np.float32(c*np.float32(perturb[j]))
                else:
                    observed = c
                q = scalar_quantize(observed, adc_range, bits)
                old = np.float32(getattr(out[b, j], quadrature))
                components.append(np.float32(old+np.float32(np.float32(alpha[b])*q)))
                ea, ed, et = (np.float32(observed-c), np.float32(q-observed), np.float32(q-c))
                stats['clean_signal_sq'] += float(c)**2
                stats['analog_error_sq'] += float(ea)**2
                stats['adc_error_sq'] += float(ed)**2
                stats['total_error_sq'] += float(et)**2
                if bits > 0:
                    stats['values'] += 1
                    stats['clipped'] += abs(float(observed)) > float(adc_range)
            out[b, j] = complex(*components)
    return out, stats


def scalar_network(model, real_inputs, condition, bank):
    """Explicit sample/layer/pass/component oracle using native mesh gates."""
    checkpoint = model.checkpoint
    results = []
    for sample, real in enumerate(real_inputs):
        h = np.ascontiguousarray(real, dtype=np.float32).view(np.complex64).copy()
        for layer, n in enumerate(checkpoint.widths):
            residual, result = h.copy(), np.zeros((1, n), dtype=np.complex64)
            for p in range(condition['sx']):
                mantissa, alpha, residual = scalar_bfp(residual, condition['qx'])
                clean = model.backend.forward(checkpoint.phases[layer], mantissa[None, :],
                    bits=condition['qw'], mask=model.masks[layer])
                perturb = None if bank is None else bank.values(layer, p, sample, sample+1)
                result, _ = scalar_readout(clean, model.ranges[layer], condition['qy'], [alpha],
                    perturb, 'clean' if bank is None else bank.environment, result)
            if layer < 2:
                h = model.backend.activation(result, checkpoint.params[layer], checkpoint.params[layer+2],
                    checkpoint.shifts[layer], retained=32)[0]
            else:
                results.append(model.backend.power(result, checkpoint.classes)[0])
    return np.asarray(results)


def check_sources():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    stanford = np.load(ROOT/protocol['environments']['stanford']['pool'], allow_pickle=False)
    ntt = np.load(ROOT/protocol['environments']['mit_ntt']['pool'], allow_pickle=False)
    for env, values in (('stanford', stanford), ('mit_ntt', ntt)):
        spec = protocol['environments'][env]
        require(sha256(ROOT/spec['pool']) == spec['pool_sha256'], f'{env} source checksum mismatch')
        require(list(values.shape) == spec['pool_shape'] and np.isfinite(values).all(), 'Invalid source pool')
    require(stanford.dtype == np.complex128 and ntt.dtype == np.float64, 'Source precision changed')
    real_path = ROOT/'noise_sources/stanford/residual_real_fraction.npy'
    require(real_path.exists(), 'Copied prior real-pool reference missing')
    real = np.load(real_path, allow_pickle=False)
    require(np.array_equal(stanford.real, real), 'Complex pool real projection differs from recovered prior model')
    require(np.all((ntt >= 0) & (ntt <= 1)), 'Invalid normalized NTT retention')
    return dict(stanford_count=len(stanford), ntt_count=len(ntt), real_projection_exact=True,
                joint_iq_population_covariance=np.cov(stanford.real, stanford.imag, ddof=0).tolist(),
                stanford_mean=[float(stanford.real.mean()), float(stanford.imag.mean())])


def check_banks():
    # Unique paired coordinates make broken I/Q marginal sampling observable.
    pool = np.array([1+101j, 2+202j, 3+303j, 4+404j, 5+505j], dtype=np.complex128)
    args = dict(n=9, widths=(4, 6, 8), dataset='fixture', model_seed=0, noise_seed=0, environment='stanford')
    bank, again = EmpiricalBank(pool, **args), EmpiricalBank(pool, **args)
    changed = EmpiricalBank(pool, **{**args, 'noise_seed': 1})
    for k, values in bank.arrays.items():
        require(np.array_equal(values, again.arrays[k]), 'Repeated seed changes empirical bank')
        require(np.array_equal(values.imag, values.real*101), 'Joint I/Q source pairing was lost')
        require(np.array_equal(np.concatenate([bank.values(*k, 0, 2), bank.values(*k, 2, 9)]), values), 'Absolute sample slicing changes draws')
    require(any(not np.array_equal(bank.arrays[k], changed.arrays[k]) for k in bank.arrays), 'Changing perturbation seed has no effect')
    require(any(not np.array_equal(bank.arrays[l, 0], bank.arrays[l, 1]) for l in range(3)), 'Primary pass draws are accidentally identical')
    gains = EmpiricalBank(np.array([.25, .5, .75, 1.]), **{**args, 'environment': 'mit_ntt'})
    for layer in range(3):
        for p in range(3):
            require(np.array_equal(gains.values(layer, p, 0, 1), gains.values(layer, 0, 4, 9)), 'Static gain changed with input/pass')
    rejected = []
    cases = [np.array([], dtype=np.complex128), np.array([1+1j]), np.array([1+1j, np.nan+1j]),
             np.array([1+1j, np.inf+1j]), np.array([1., 2.])]
    for i, invalid in enumerate(cases):
        try:
            EmpiricalBank(invalid, **args)
        except ValueError:
            rejected.append(i)
        else:
            raise AssertionError('Invalid Stanford source accepted')
    for invalid in (np.array([-.1, 1.]), np.array([0., np.inf]), np.array([1+1j, 2+2j])):
        try:
            EmpiricalBank(invalid, **{**args, 'environment': 'mit_ntt'})
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid NTT gain source accepted')
    return dict(joint_iq_indices_preserved=True, same_seed_identical=True, independent_pass_keys=True,
                static_gain_frozen=True, absolute_sample_slices_verified=True, rejected_invalid_cases=len(rejected)+3)


def check_native_scalars(backend):
    rows = np.array([[.75+.75j, 1+.5j, -.5-1j, 0j],
                     [0j, 0j, 0j, 0j],
                     [1e-15+1e-15j, 0j, -1e-15j, 0j],
                     [1.125+.25j, -.31+.8j, -.5-.875j, 0j]], dtype=np.complex64)
    records = []
    for bits in (3, 4, 6):
        residual = rows.copy()
        independent = rows.copy()
        for p in range(3):
            actual, scales, zero = backend.bfp(residual, bits)
            expected = [scalar_bfp(x, bits) for x in independent]
            mantissa = np.stack([a[0] for a in expected])
            alpha = np.array([a[1] for a in expected])
            independent = np.stack([a[2] for a in expected])
            require(np.array_equal(actual, mantissa) and np.array_equal(scales, alpha)
                    and np.array_equal(residual, independent), 'Native BFP differs from independent scalar oracle')
            require(np.array_equal(zero.astype(bool), np.all(mantissa == 0, axis=1)), 'Zero-mantissa flags wrong')
            records.append(dict(bits=bits, pass_index=p, bitwise_equal=True))
    special = np.array([[.75+.75j]], dtype=np.complex64)
    _, alpha, _ = backend.bfp(special, 4)
    require(alpha[0] == 1, 'BFP used complex modulus rather than per-quadrature maximum')
    return dict(cases=records, component_max_verified=True, zero_tiny_alpha_fallback_verified=True)


def check_readout(backend):
    clean = np.array([[.125+.125j, -.125-.5j, 1.25-2j], [.3-.2j, 0j, -.4+.6j]], dtype=np.complex64)
    noise = np.array([[1/6+1/6j, -.2+.4j, .8-.9j], [.5-.3j, -.25+.25j, .1+.2j]], dtype=np.complex64)
    gains = np.array([.5, .75, 1.], dtype=np.float32)
    alpha = np.array([2., .5], dtype=np.float32)
    records = []
    for environment, perturb in (('clean', None), ('stanford', noise), ('mit_ntt', gains)):
        for bits in (3, 4, 6):
            actual = np.zeros_like(clean)
            stats = backend.readout(clean, .75, bits, alpha, actual, perturb, environment)
            expected, oracle = scalar_readout(clean, .75, bits, alpha, perturb, environment)
            require(np.array_equal(actual, expected), 'Fused pre-ADC hook differs from independent complex scalar loop')
            for k in ('values', 'clipped'):
                require(stats[k] == oracle[k], f'ADC statistic mismatch: {k}')
            for k in ('clean_signal_sq', 'analog_error_sq', 'adc_error_sq', 'total_error_sq'):
                require(math.isclose(stats[k], oracle[k], rel_tol=1e-13, abs_tol=1e-13), f'Error-power accounting mismatch: {k}')
            records.append(dict(environment=environment, bits=bits, bitwise_equal=True, adc_values=stats['values']))
    before = np.zeros((1, 1), dtype=np.complex64)
    backend.readout(np.array([[.125+0j]], np.complex64), .75, 3, np.ones(1, np.float32),
                    before, np.array([[1/6+0j]], np.complex64), 'stanford')
    require(before[0, 0].real == .25 and before[0, 0].real != .125, 'Stanford error moved after ADC')
    before_gain = np.zeros((1, 1), dtype=np.complex64)
    backend.readout(np.array([[.25+0j]], np.complex64), .75, 3, np.ones(1, np.float32),
                    before_gain, np.array([.5], np.float32), 'mit_ntt')
    require(before_gain[0, 0] == 0 and before_gain[0, 0] != .125, 'Static gain moved after ADC')
    zero = np.zeros((2, 3), dtype=np.complex64)
    accumulated = zero.copy()
    total = 0
    for p in range(3):
        stats = backend.readout(zero, .75, 3, np.ones(2, np.float32), accumulated,
                                np.full_like(zero, .5+.25j), 'stanford')
        total += stats['values']
    require(total == 2*2*3*3 and np.all(accumulated != 0), 'Scheduled zero-input passes removed their noise/counts')
    return dict(cases=records, additive_before_adc_counterexample_passed=True,
                static_gain_before_adc_counterexample_passed=True, scheduled_zero_adc_components=total,
                zero_pass_noise_retained=True)


def fixture_models(cache):
    ranges = {(r['dataset'], r['model_seed']): r['ranges']
              for r in json.loads((ROOT/'assets/frozen_ranges.json').read_text())['records']}
    result = {}
    for dataset in ('mnist', 'har', 'isolet'):
        checkpoint = load_checkpoint(ROOT/f'assets/checkpoints/{dataset}_seed0.bin', dataset)
        result[dataset] = InhouseModel(checkpoint, ranges[dataset, 0], cache, threads=1)
    return result


def check_original_and_cache(models):
    rng = np.random.default_rng(20261129)
    records, transfer_checks = [], []
    for dataset, model in models.items():
        cp = model.checkpoint
        # Small source-independent inputs; no target-label performance selection.
        x = rng.uniform(-.4, .7, size=(3, cp.widths[0]*2)).astype(np.float32)
        matrices = model.matrices(6)
        for layer, n in enumerate(cp.widths):
            vectors = (rng.normal(size=(3, n))+1j*rng.normal(size=(3, n))).astype(np.complex64)
            cached = vectors @ matrices[layer].T
            staged = model.backend.forward(cp.phases[layer], vectors, bits=6, mask=model.masks[layer])
            transfer_checks.append(dict(dataset=dataset, layer=layer, ports=n,
                max_complex_error=close(cached, staged, 1e-4, 'Cached native transfer')))
        for condition in CONDITIONS:
            expected = model.backend.original_forward(cp, model.masks, x, model.ranges, condition)
            model.propagation = 'staged'; model.reset_stats()
            actual = model.forward(x, condition)
            error = close(actual, expected, 1e-5, 'Original C whole-network compatibility')
            for stat, n in zip(model.stats_dict(), cp.widths):
                require(stat['values'] == 2*len(x)*n*condition['sx'], 'Original native full-port ADC count wrong')
            model.propagation = 'cached'; model.reset_stats()
            cached = model.forward(x, condition)
            cache_error = close(cached, expected, 1e-4, 'Cached whole-network compatibility')
            require(np.array_equal(cached.argmax(1), expected.argmax(1)), 'Cache changes fixture predictions')
            records.append(dict(dataset=dataset, mode=condition['mode'], native_reference_max_score_error=error,
                                cached_max_score_error=cache_error, class_predictions_equal=True))
    return dict(transfer_checks=transfer_checks, whole_network_checks=records)


def check_complex_network(models):
    model = models['har']
    rng = np.random.default_rng(20261130)
    x = rng.normal(0, .3, size=(7, 64)).astype(np.float32)
    sources = {
        'stanford': np.load(ROOT/'noise_sources/stanford/residual_complex_fraction.npy', allow_pickle=False),
        'mit_ntt': np.load(ROOT/'noise_sources/mit_ntt/diagonal_amplitude_retention.npy', allow_pickle=False),
    }
    records = []
    for environment, pool in sources.items():
        bank = EmpiricalBank(pool, len(x), model.checkpoint.widths, dataset='har', model_seed=0,
                             noise_seed=0, environment=environment)
        before = [a.copy() for a in (list(bank.arrays.values()) if environment == 'stanford' else bank.gains)]
        for mode in ('fixed_direct_q4', 'fixed_sx2_q4', 'fixed_sx3_q3'):
            condition = next(c for c in CONDITIONS if c['mode'] == mode)
            model.propagation = 'staged'; model.reset_stats()
            actual = model.forward(x[:2], condition, bank)
            oracle = scalar_network(model, x[:2], condition, bank)
            error = close(actual, oracle, 1e-5, 'Independent complex noisy whole-network oracle')
            model.propagation = 'cached'; model.reset_stats()
            entire = model.forward(x, condition, bank)
            separated = []
            for start in range(0, len(x), 2):
                separated.append(model.forward(x[start:start+2], condition, bank, start=start))
            batch_error = close(entire, np.vstack(separated), 1e-4, 'Noisy batch slicing')
            require(np.array_equal(entire.argmax(1), np.vstack(separated).argmax(1)), 'Batching changes noisy fixture classes')
            records.append(dict(environment=environment, mode=mode, independent_oracle_max_error=error,
                                batch_max_score_error=batch_error, batch_predictions_equal=True))
        after = list(bank.arrays.values()) if environment == 'stanford' else bank.gains
        require(all(np.array_equal(a, b) for a, b in zip(before, after)), 'Inference mutates paired random bank')
    # Counterfactual controls check all pass counts without altering source models.
    controls = []
    for sx in (1, 2, 3):
        condition = dict(mode='fixture', qx=4, qw=6, qy=4, sx=sx)
        clean = model.forward(x, condition)
        empty = EmpiricalBank(np.zeros(2, np.complex128), len(x), model.checkpoint.widths,
            dataset='har', model_seed=0, noise_seed=0, environment='stanford')
        unity = EmpiricalBank(np.ones(2), len(x), model.checkpoint.widths,
            dataset='har', model_seed=0, noise_seed=0, environment='mit_ntt')
        require(np.array_equal(clean, model.forward(x, condition, empty)), 'Zero complex error does not recover clean model')
        require(np.array_equal(clean, model.forward(x, condition, unity)), 'Unity gain does not recover clean model')
        controls.append(dict(passes=sx, zero_error_bitwise_equal=True, unity_gain_bitwise_equal=True))
    return dict(noisy_checks=records, clean_controls=controls, paired_banks_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/validation_empirical.json')
    parser.add_argument('--cache', type=Path, default=ROOT/'validation_cache')
    args = parser.parse_args()
    initial = {name: sha256(ROOT/name) for name in SOURCE_FILES}
    checks = {}
    checks['source_pools'] = check_sources()
    checks['paired_noise_and_static_gain_banks'] = check_banks()
    backend = NativeBackend(threads=1)
    checks['independent_scalar_bfp'] = check_native_scalars(backend)
    checks['independent_complex_pre_adc_readout'] = check_readout(backend)
    models = fixture_models(args.cache)
    checks['native_whole_network_and_cached_transfers'] = check_original_and_cache(models)
    checks['independent_noisy_network_and_batching'] = check_complex_network(models)
    final = {name: sha256(ROOT/name) for name in SOURCE_FILES}
    require(initial == final, 'Implementation changed during validation')
    protocol = json.loads((ROOT/'protocol.json').read_text())
    report = dict(status='passed', seed=20261129, source_hashes=final,
                  validation_source_sha256=sha256(__file__), torch_version=torch.__version__, numpy_version=np.__version__,
                  source_pools={env: spec['pool_sha256'] for env, spec in protocol['environments'].items() if 'pool_sha256' in spec},
                  source_data_selection='fixed small numerical fixtures; no full benchmark or accuracy-based parameter selection',
                  checks=checks, full_inference_performed=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(args.output)
    print(json.dumps(dict(status='passed', groups=list(checks), output=str(args.output))))


if __name__ == '__main__':
    main()
