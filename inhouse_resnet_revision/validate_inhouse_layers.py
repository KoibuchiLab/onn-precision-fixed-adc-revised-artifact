#!/usr/bin/env python3
"""Independent gates for the native-MZI compiler cache and tiled interfaces.

Uses actual compiled ResNet-20 matrices, native C vector propagation, native
scalar/complex quantizers, and explicit NumPy tile/patch loops.  No training or
dataset inference is performed.  Compiled archives and implementation sources
are read-only inputs; only the requested validation JSON is written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import ROOT, load_model, sha256, write_json
from inhouse_layers import InhouseMZI, native_bfp_scale, native_quantize
from fast_native import FastNative
from reference_fixed_adc import TailQuantile
from validation_native.native_reference import NativeMZI


def close(actual, expected, tolerance=2e-5):
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if error > tolerance:
        raise AssertionError(f"maximum discrepancy {error} exceeds {tolerance}")
    return error


def staged_native(native, data, ro, ci, vectors, bits):
    phases = data['phases'][ro, ci]
    screens = data['input_phases'][ro, ci]
    screen_q = [native.quantize(s, float(np.abs(s).max()), bits) for s in screens]
    phasors = [np.exp(1j * s.astype(np.float64)).astype(np.complex64) for s in screen_q]
    # Physical execution is V^T input screen, V^T mesh, normalized Sigma,
    # U input screen, U mesh. The static digital gain is not applied here.
    after_v = native.forward(phases[1], vectors * phasors[1], bits=bits, mask=data['mask'])
    after_sigma = np.asarray(after_v * data['singular_attenuation'][ro, ci], dtype=np.complex64)
    return native.forward(phases[0], after_sigma * phasors[0], bits=bits, mask=data['mask'])


def loop_layer(native, data, vectors, bias, phase_bits, q, sx, adc_range,
               wrong_order=None, observe=False):
    """Explicit vector/tile oracle, independent of reshape/bmm implementation."""
    vectors = np.asarray(vectors, dtype=np.float32)
    original_shape = vectors.shape[:-1]
    flat = vectors.reshape(-1, vectors.shape[-1])
    output_count = data['original_weight'].shape[0]
    optical = data[f'optical_phase{phase_bits}']
    no, ni, n, _ = optical.shape
    result = np.zeros((len(flat), no * n), dtype=np.complex64)
    observed = []
    for sample, vector in enumerate(flat):
        residual = vector.copy()
        for pass_index in range(sx):
            alpha = native.bfp_scale(np.array([np.max(np.abs(residual))], dtype=np.float32))[0]
            mantissa = native.quantize(residual / alpha, 1.0, q)
            residual = np.asarray(residual - alpha * mantissa, dtype=np.float32)
            padded = np.zeros(ni * n, dtype=np.float32)
            padded[:len(vector)] = mantissa
            for ro in range(no):
                accumulated = np.zeros(n, dtype=np.complex64)
                for ci in range(ni):
                    x = padded[ci*n:(ci+1)*n]
                    # Double product accumulation is independent of Torch GEMM.
                    raw = (optical[ro, ci].astype(np.complex128) @ x.astype(np.float64)).astype(np.complex64)
                    gain = data['gains'][ro, ci]
                    if observe:
                        observed.extend((raw.real.copy(), raw.imag.copy()))
                        readout = raw
                    elif wrong_order == 'gain_before_adc':
                        readout, _ = native.adc(raw * gain, adc_range, q)
                        accumulated += readout
                        continue
                    elif wrong_order == 'sum_before_adc':
                        accumulated += raw * gain
                        continue
                    else:
                        readout, _ = native.adc(raw, adc_range, q)
                    accumulated += readout * gain
                if wrong_order == 'sum_before_adc':
                    accumulated, _ = native.adc(accumulated, adc_range, q)
                result[sample, ro*n:(ro+1)*n] += accumulated * alpha
    real = result[:, :output_count].real.copy()
    if bias is not None:
        real += np.asarray(bias, dtype=np.float32)
    output = real.reshape(*original_shape, output_count)
    return output, np.concatenate(observed) if observed else None


def manual_patches(x, conv):
    """Explicit NCHW convolution-patch packing; no torch unfold operation."""
    x = np.asarray(x, dtype=np.float32)
    ph, pw = conv.padding
    sh, sw = conv.stride
    dh, dw = conv.dilation
    kh, kw = conv.kernel_size
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    oh = (x.shape[2] + 2*ph - dh*(kh-1) - 1)//sh + 1
    ow = (x.shape[3] + 2*pw - dw*(kw-1) - 1)//sw + 1
    result = np.empty((x.shape[0], oh*ow, conv.in_channels*kh*kw), dtype=np.float32)
    for b in range(x.shape[0]):
        for h in range(oh):
            for w in range(ow):
                result[b, h*ow+w] = padded[b, :, h*sh:h*sh+dh*kh:dh, w*sw:w*sw+dw*kw:dw].reshape(-1)
    return result, oh, ow


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compiled', type=Path, default=ROOT/'compiled/resnet20')
    parser.add_argument('--output', type=Path, default=ROOT/'results/validation_layers.json')
    args = parser.parse_args()
    native = NativeMZI()
    torch.set_num_threads(2)
    torch.manual_seed(20261129)
    rng = np.random.default_rng(20261129)
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in (
        ROOT/'inhouse_layers.py', ROOT/'compile_resnet.py',
        ROOT/'validation_native/onn_snapshot.c', ROOT/'validation_native/native_mzi.c',
        ROOT/'fast_native.py', ROOT/'fast_native.c')}
    fast = FastNative(threads=2)
    model, _ = load_model('resnet20')
    original_layers = dict(model.named_modules())
    manifest = json.loads((args.compiled/'manifest.json').read_text())
    entries = {entry['name']: entry for entry in manifest['layers']}
    names = ('conv1', 'layer1.0.conv1', 'layer3.0.conv1', 'fc')
    datasets, wrappers = {}, {}
    for name in names:
        path = args.compiled/entries[name]['file']
        assert sha256(path) == entries[name]['sha256']
        with np.load(path, allow_pickle=False) as file:
            datasets[name] = {key: file[key].copy() for key in file.files}
        wrappers[name] = InhouseMZI(original_layers[name], name, path, 32)
    checks = {}

    # Quantization boundary and native BFP-threshold parity.
    boundary_count = 0
    for q in (4, 6, 12, 32):
        scale = np.float32(31 if q == 6 else .731)
        b = 2**(q-1)-1
        half = ((np.arange(-20, 21)+.5)*float(scale)/b).astype(np.float32)
        values = np.concatenate((half, np.nextafter(half, np.float32(np.inf)), np.nextafter(half, np.float32(-np.inf))))
        expected = native.quantize(values, float(scale), q)
        actual = native_quantize(torch.from_numpy(values), q, float(scale)).numpy()
        assert np.array_equal(actual, expected), f'Native scalar rounding differs q{q}'
        boundary_count += values.size
    threshold = np.float32(1e-12)
    maxima = np.array([0, np.nextafter(threshold, np.float32(0)), threshold,
                       np.nextafter(threshold, np.float32(np.inf)), .125, .126, 1, 1.001, 4], dtype=np.float32)
    assert np.array_equal(native_bfp_scale(torch.from_numpy(maxima[:, None])).numpy().ravel(), native.bfp_scale(maxima))
    checks['native_quantization_and_bfp'] = dict(boundary_values=int(boundary_count), bitwise_equal=True, equality_at_1e_minus12_verified=True)

    # The cache must be the two native meshes actually propagated in sequence.
    tile_records = []
    quantized_screen_changes = 0
    for name, data in datasets.items():
        no, ni = data['gains'].shape
        chosen = sorted({(0, 0), (no-1, ni-1)})
        for ro, ci in chosen:
            vectors = (rng.normal(size=(5, 32)) + 1j*rng.normal(size=(5, 32))).astype(np.complex64)
            for bits in (0, 6, 12):
                actual = staged_native(native, data, ro, ci, vectors, bits)
                cached = vectors @ data[f'optical_phase{bits}'][ro, ci].T
                err = close(cached, actual, 1e-5)
                tile_records.append(dict(layer=name, output_tile=ro, input_tile=ci, phase_bits=bits, max_complex_error=err))
            for screen in data['input_phases'][ro, ci]:
                qscreen = native.quantize(screen, float(np.abs(screen).max()), 6)
                quantized_screen_changes += int(np.count_nonzero(screen != qscreen))
    assert quantized_screen_changes > 0, 'Fixtures did not exercise phase-screen quantization'
    checks['cached_vs_staged_native_USV'] = dict(cases=tile_records, q6_screen_controls_changed=quantized_screen_changes)

    # Direct bmm/padding/row-column reconstruction checked against explicit loops.
    layout_records = []
    for name, wrapper in wrappers.items():
        data = datasets[name]
        vectors = rng.normal(size=(2, 3, wrapper.nin)).astype(np.float32)
        padded = np.pad(vectors, ((0,0),(0,0),(0,wrapper.ntin*32-wrapper.nin)))
        for bits in (0, 6, 12):
            wrapper.set_mode('fixed', phase_bits=bits, q=4, sx=2)
            actual = wrapper.tile_partial(torch.from_numpy(vectors)).numpy()
            expected = np.empty((2, 3, wrapper.ntout, wrapper.ntin, 32, 2), dtype=np.float32)
            for batch in range(2):
                for patch in range(3):
                    for ro in range(wrapper.ntout):
                        for ci in range(wrapper.ntin):
                            z = data[f'optical_phase{bits}'][ro, ci].astype(np.complex128) @ padded[batch, patch, ci*32:(ci+1)*32].astype(np.float64)
                            expected[batch, patch, ro, ci, :, 0] = z.real
                            expected[batch, patch, ro, ci, :, 1] = z.imag
            layout_records.append(dict(layer=name, phase_bits=bits, shape=list(actual.shape), max_error=close(actual, expected, 3e-6)))
    checks['tile_layout_and_padding'] = layout_records

    # Compare ADC on IDENTICAL raw partials, avoiding a GEMM-order ambiguity.
    wrapper = wrappers['layer3.0.conv1']
    raw = torch.from_numpy(rng.normal(size=(2, 3, wrapper.ntout, wrapper.ntin, 32, 2)).astype(np.float32))
    adc_records = []
    for q in (4, 6, 12):
        wrapper.set_mode('fixed', phase_bits=6, q=q, sx=2)
        wrapper.adc_range = .173
        actual = wrapper._adc(raw, 0).numpy()
        complex_raw = np.ascontiguousarray(raw.numpy()).view(np.complex64).reshape(-1, 32)
        expected_complex, expected_stats = native.adc(complex_raw, .173, q)
        expected = expected_complex.view(np.float32).reshape(raw.shape)
        assert np.array_equal(actual, expected)
        stats = wrapper.stats_dict()
        assert stats['total'] == expected_stats['total'] == raw.numel()
        assert stats['clipped'] == expected_stats['clipped']
        # The network core deliberately squares in FP32 then reduces in FP64;
        # native C squares promoted operands. Record this harmless diagnostic
        # rounding distinction without claiming bitwise equality of SQNR sums.
        signal_relative = abs(stats['signal_sq_sum']/expected_stats['signal_sq_sum']-1)
        error_relative = abs(stats['error_sq_sum']/expected_stats['error_sq_sum']-1)
        assert signal_relative < 2e-7 and error_relative < 2e-7
        adc_records.append(dict(bits=q, output_bitwise_equal=True, all_ports_and_quadratures_counted=True,
                                total=stats['total'], clipped=stats['clipped'],
                                signal_power_relative_rounding=signal_relative, error_power_relative_rounding=error_relative))
    checks['native_adc_identical_partials'] = adc_records

    # Explicit per-tile/pass ADC oracle, with padding and both quadratures.
    forward_records = []
    folded_records = []
    for name in ('conv1', 'layer3.0.conv1', 'fc'):
        wrapper, data = wrappers[name], datasets[name]
        if wrapper.kind == 'conv2d':
            x = rng.normal(size=(2, wrapper.in_channels, 3, 4)).astype(np.float32)
            vectors, oh, ow = manual_patches(x, original_layers[name])
        else:
            x = rng.normal(size=(2, wrapper.nin)).astype(np.float32)
            vectors = x
        bias = None if wrapper.bias is None else wrapper.bias.numpy()
        for bits in (0, 6, 12):
            wrapper.set_mode('compiled_ideal' if bits == 0 else 'phase_only', phase_bits=bits)
            actual_folded = wrapper(torch.from_numpy(x))
            expected_folded, _ = loop_layer(native, data, vectors, bias, bits, 0, 1, .173, observe=True)
            if wrapper.kind == 'conv2d':
                expected_folded = expected_folded.transpose(0, 2, 1).reshape(2, wrapper.nout, oh, ow)
            folded_error = close(actual_folded, expected_folded, 3e-5)
            record = dict(layer=name, phase_bits=bits, max_cached_sum_error=folded_error)
            if bits == 0:
                original_output = original_layers[name](torch.from_numpy(x))
                record['max_original_weight_error'] = close(actual_folded, original_output, 4e-5)
            folded_records.append(record)
        for bits, sx in ((0, 1), (6, 1), (6, 2), (12, 2)):
            wrapper.set_mode('fixed', phase_bits=bits, q=4, sx=sx)
            wrapper.adc_range = .173
            actual = wrapper(torch.from_numpy(x))
            expected, _ = loop_layer(native, data, vectors, bias, bits, 4, sx, .173)
            if wrapper.kind == 'conv2d':
                expected = expected.transpose(0, 2, 1).reshape(2, wrapper.nout, oh, ow)
            err = close(actual, expected, 3e-5)
            patch_count = vectors.shape[1] if vectors.ndim == 3 else 1
            assert wrapper.stats_dict()['total'] == 2*patch_count*wrapper.ntout*wrapper.ntin*32*2*sx
            forward_records.append(dict(layer=name, phase_bits=bits, sx=sx, max_error=err,
                                        adc_count=wrapper.stats_dict()['total']))
        wrapper.set_mode('fixed', phase_bits=6, q=4, sx=2)
        wrapper.adc_range = .173
        solo = wrapper(torch.from_numpy(x[:1])).clone()
        together = wrapper(torch.from_numpy(x))[:1]
        close(solo, together, 1e-6)
    checks['explicit_tile_and_convolution_oracle'] = forward_records
    checks['folded_phase_only_and_ideal_baselines'] = folded_records
    checks['batch_invariance'] = dict(layers=3, passed=True)

    wrapper, data = wrappers['fc'], datasets['fc']
    x = rng.normal(size=(2, wrapper.nin)).astype(np.float32)
    bias = wrapper.bias.numpy()
    correct, _ = loop_layer(native, data, x, bias, 6, 4, 2, .173)
    wrong_gain, _ = loop_layer(native, data, x, bias, 6, 4, 2, .173, wrong_order='gain_before_adc')
    wrong_sum, _ = loop_layer(native, data, x, bias, 6, 4, 2, .173, wrong_order='sum_before_adc')
    gain_discrepancy = float(np.max(np.abs(correct-wrong_gain)))
    sum_discrepancy = float(np.max(np.abs(correct-wrong_sum)))
    assert gain_discrepancy > .01 and sum_discrepancy > .01
    for sx in (1, 2, 3):
        wrapper.set_mode('fixed', phase_bits=6, q=4, sx=sx)
        wrapper.adc_range = .173
        zero = wrapper(torch.zeros(2, wrapper.nin)).numpy()
        assert np.array_equal(zero, np.broadcast_to(bias, zero.shape))
    checks['adc_order_and_bias'] = dict(wrong_gain_before_adc_max_discrepancy=gain_discrepancy,
                                      wrong_tile_sum_before_adc_max_discrepancy=sum_discrepancy,
                                      bias_once_verified_sx=[1,2,3])

    wrapper.set_mode('observe', phase_bits=6)
    wrapper.observer = TailQuantile(total_images=2, passes=2, quantile=.999)
    actual = wrapper(torch.from_numpy(x))
    expected, observed = loop_layer(native, data, x, bias, 6, 6, 2, .173, observe=True)
    close(actual, expected, 1e-5)
    assert wrapper.observer.count == 2*2*wrapper.ntout*wrapper.ntin*32*2
    observed_value = wrapper.observer.value()
    expected_value = float(np.quantile(np.abs(observed), .999))
    assert abs(observed_value-expected_value) < 2e-6
    checks['observation_scope'] = dict(total_components=wrapper.observer.count,
                                     all_padded_ports_both_quadratures=True,
                                     max_quantile_discrepancy=abs(observed_value-expected_value))

    # Fused BFP is the actual native scalar arithmetic, including exact ties,
    # tiny-threshold rows, power-of-two scaling, and in-place residual update.
    fast_bfp_cases = []
    for bits in (4,6,12,32):
        limit = 2**(bits-1)-1
        half = ((np.arange(-6,7)+.5)/limit).astype(np.float32)
        half = np.clip(half, -1, 1)
        rows = np.stack([np.r_[np.float32(1), half],
                         np.r_[np.float32(1), np.nextafter(half,np.float32(np.inf))],
                         np.r_[np.float32(1), np.nextafter(half,np.float32(-np.inf))]])
        tiny_rows = np.zeros((len(maxima),rows.shape[1]),dtype=np.float32)
        tiny_rows[:,0] = maxima
        tiny_rows[:,1] = -maxima/np.float32(2)
        values = np.concatenate((rows,tiny_rows))
        residual = torch.from_numpy(values.copy())
        expected_alpha = native.bfp_scale(np.max(np.abs(values),axis=1)).reshape(-1,1)
        expected_mantissa = native.quantize(values/expected_alpha,1.,bits)
        expected_residual = values-expected_alpha*expected_mantissa
        actual_mantissa, actual_alpha = fast.residual(residual,bits)
        assert np.array_equal(actual_alpha.numpy(),expected_alpha)
        assert np.array_equal(actual_mantissa.numpy(),expected_mantissa)
        assert np.array_equal(residual.numpy(),expected_residual)
        fast_bfp_cases.append(dict(bits=bits,rows=len(values),alpha_mantissa_residual_bitwise_equal=True))
    checks['fast_native_bfp'] = fast_bfp_cases

    # Identical raw partials establish fused ADC bitwise parity, independent
    # of any cached-matrix GEMM rounding. Both quadratures/all32 ports remain.
    fast_adc_records = []
    for bits in (4,6,12,32):
        single_raw = torch.from_numpy(rng.normal(size=(1,5,64)).astype(np.float32))
        out = torch.zeros(5,64)
        stats = fast.accumulate(single_raw,torch.ones(1,1),torch.ones(5,1),out,32,.173,bits,True)
        expected_complex, expected_stats = native.adc(single_raw.numpy().view(np.complex64).reshape(5,32),.173,bits)
        assert np.array_equal(out.numpy(),expected_complex.view(np.float32))
        assert stats['total']==expected_stats['total'] and stats['clipped']==expected_stats['clipped']
        assert abs(stats['signal_sq_sum']-expected_stats['signal_sq_sum']) < 1e-9
        assert abs(stats['error_sq_sum']-expected_stats['error_sq_sum']) < 1e-9
        fast_adc_records.append(dict(bits=bits,bitwise_adc_equal=True,total=stats['total'],clipped=stats['clipped']))
    # Fused accumulation explicitly checked for distinct tile gains, alpha,
    # both quadratures, all output tiles, and multiple additive passes.
    raw_multi = torch.from_numpy(rng.normal(size=(3,5,128)).astype(np.float32))
    gains = torch.tensor([[.2,1.,2.3],[0.,.7,1.7]],dtype=torch.float32)
    alpha = torch.tensor([[1.],[2.],[.25],[8.],[.0625]],dtype=torch.float32)
    accumulated = torch.zeros(5,128)
    q_complex,_ = native.adc(raw_multi.numpy().view(np.complex64).reshape(-1,32),.173,4)
    qraw = q_complex.view(np.float32).reshape(raw_multi.shape)
    expected_accumulated = np.zeros((5,128),dtype=np.float32)
    for iteration in range(2):
        stats = fast.accumulate(raw_multi,gains,alpha,accumulated,32,.173,4,True)
        for vector in range(5):
            for channel in range(128):
                output_tile = channel//64
                total = np.float32(0)
                for input_tile in range(3):
                    total = np.float32(total + np.float32(qraw[input_tile,vector,channel]*gains[output_tile,input_tile].item()))
                expected_accumulated[vector,channel] += np.float32(alpha[vector,0].item()*total)
        assert np.array_equal(accumulated.numpy(),expected_accumulated)
        assert stats['total']==raw_multi.numel()
    checks['fast_native_adc_and_accumulation'] = dict(adc_cases=fast_adc_records,
        separate_gains_alpha_quadratures_and_two_passes_bitwise_equal=True)

    # Full wrappers: fast-engine output, cumulative counters, bias and observer
    # must agree with the already independently validated Python reference.
    fast_layer_records = []
    for name in ('conv1','layer3.0.conv1','fc'):
        wrapper = wrappers[name]
        if wrapper.kind=='conv2d':
            x = torch.from_numpy(rng.normal(size=(3,wrapper.in_channels,3,4)).astype(np.float32))
        else:
            x = torch.from_numpy(rng.normal(size=(3,wrapper.nin)).astype(np.float32))
        input_copy = x.clone()
        for bits,q,sx in ((0,4,2),(6,4,1),(6,4,2),(6,5,1),(6,6,1),(12,4,2)):
            wrapper.fast=None
            wrapper.set_mode('fixed',phase_bits=bits,q=q,sx=sx);wrapper.adc_range=.173
            python_output = wrapper(x).clone()
            python_stats = wrapper.stats_dict()
            wrapper.fast=fast
            wrapper.set_mode('fixed',phase_bits=bits,q=q,sx=sx);wrapper.adc_range=.173
            native_output = wrapper(x).clone()
            native_stats = wrapper.stats_dict()
            error = close(native_output,python_output,3e-6)
            assert torch.equal(x,input_copy), 'Native residual update modified caller input'
            assert native_stats['total']==python_stats['total']
            assert native_stats['clipped']==python_stats['clipped']
            # Reset once and process two batches: counters must accumulate.
            wrapper.set_mode('fixed',phase_bits=bits,q=q,sx=sx)
            batch0=wrapper(x[:1]).clone();batch1=wrapper(x[1:]).clone()
            cumulative=wrapper.stats_dict()
            assert cumulative['total']==native_stats['total']
            assert cumulative['clipped']==native_stats['clipped']
            close(torch.cat((batch0,batch1)),native_output,3e-6)
            for pa,pb in zip(cumulative['by_pass'],native_stats['by_pass']):
                assert pa['total']==pb['total'] and pa['clipped']==pb['clipped']
            fast_layer_records.append(dict(layer=name,phase_bits=bits,q=q,sx=sx,max_python_difference=error,
                                            cumulative_total=native_stats['total'],clipped=native_stats['clipped']))
        wrapper.fast=None;wrapper.set_mode('observe',phase_bits=6)
        wrapper.observer=TailQuantile(total_images=3,passes=2,quantile=.999)
        python_observed_output=wrapper(x).clone()
        python_range=wrapper.observer.value();python_count=wrapper.observer.count
        wrapper.fast=fast;wrapper.set_mode('observe',phase_bits=6)
        wrapper.observer=TailQuantile(total_images=3,passes=2,quantile=.999)
        native_observed_output=wrapper(x)
        assert wrapper.observer.count==python_count
        assert wrapper.observer.value()==python_range
        close(native_observed_output,python_observed_output,3e-6)
        if wrapper.kind=='linear':
            for sx in (1,2,3):
                wrapper.set_mode('fixed',phase_bits=6,q=4,sx=sx);wrapper.adc_range=.173
                actual=wrapper(torch.zeros(2,wrapper.nin)).numpy()
                assert np.array_equal(actual,np.broadcast_to(wrapper.bias.numpy(),actual.shape))
        wrapper.fast=None
    checks['fast_engine_full_layer_parity'] = fast_layer_records
    checks['fast_engine_observer_bias_and_input_preservation'] = dict(passed=True,layers=3,
        exact_global_percentile_and_count=True,bias_once_sx=[1,2,3],caller_inputs_preserved=True)

    for relative, digest in source_hashes.items():
        assert sha256(ROOT/relative) == digest, f'Source changed during validation: {relative}'
    result = dict(status='passed', seed=20261129, source_hashes=source_hashes,
                  compiled_manifest_sha256=sha256(args.compiled/'manifest.json'),
                  fast_library_sha256=sha256(ROOT/'libfast_inhouse.so'),
                  validation_source_sha256=sha256(Path(__file__)), checks=checks,
                  scope='Actual compiled ResNet-20 tiles and small synthetic inputs; no dataset inference or training.')
    write_json(args.output, result)
    print(json.dumps(dict(status='passed', groups=len(checks), output=str(args.output),
                          max_cached_vs_staged_native_error=max(r['max_complex_error'] for r in tile_records),
                          max_end_to_end_layer_error=max(r['max_error'] for r in forward_records),
                          max_fast_engine_difference=max(r['max_python_difference'] for r in fast_layer_records))))


if __name__ == '__main__':
    main()
