#!/usr/bin/env python3
"""Independent, read-only scientific audit of the final complete ResNet extension.

This script does not run inference or call the analysis/figure/text generators.
It reconstructs exact means and paired sample variances from integer counts,
checks all ResNet prediction arrays against official labels, and verifies the
final text/plot/table claims. A passed receipt is written only after all final
evidence, including the compiled manuscript and standalone Table II, exists.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import pickle
import re
import statistics
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
SIMS = ('inhouse', 'torchonn_compatible')
PLOT_SIMS = ('torchonn', 'inhouse')
MODELS = ('resnet20', 'resnet56')
ENVS = ('clean', 'mit_ntt')
SEEDS = (2026112901, 2026112902, 2026112903)
LEGACY_DATASETS = ('mnist', 'fashionmnist', 'radchar-small', 'har', 'isolet')
DATASETS = LEGACY_DATASETS + ('cifar10_resnet20', 'cifar10_resnet56')
MODES = tuple(f'fixed_direct_q{q}' for q in (3, 4, 5, 6)) + tuple(
    f'fixed_sx{s}_q{q}' for q in (3, 4) for s in (2, 3))
CIFAR_SHA = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'
PROTOCOL_SHA = 'bb6c2f09d59f5bbcc0e2643f42af46287055c38a64a4037b074e7c2dbb743016'
FIGURE_SOURCE_SHA = '88f228fc72143301d2485ad5743380b4cd9426ede40e07ab2478e76187e7bd39'
TOL = 5e-12
SOURCE_AT_START = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class ReviewError(RuntimeError):
    pass


def require(value, message):
    if not value:
        raise ReviewError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def close(actual, expected, label, tol=TOL):
    require(math.isfinite(float(actual)) and abs(float(actual) - float(expected)) <= tol,
            f'Numeric mismatch {label}: {actual} != {expected}')


def mode(condition):
    if condition.startswith('direct_'):
        return 'fixed_' + condition
    _, q, s = condition.split('_')
    return f'fixed_sx{s[1:]}_{q}'


def exact_moments(values):
    n = len(values)
    mean = sum(values, Fraction()) / n
    variance = sum(((v - mean) ** 2 for v in values), Fraction()) / (n - 1) if n > 1 else Fraction()
    return mean, math.sqrt(float(variance)), variance


def sign_counts(values):
    return dict(positive=sum(v > TOL for v in values), negative=sum(v < -TOL for v in values),
                zero=sum(abs(v) <= TOL for v in values))


def strip_comments(text):
    text = re.sub(r'\\begin\{comment\}.*?\\end\{comment\}', '', text, flags=re.S)
    lines = []
    for line in text.splitlines():
        stop = len(line)
        for match in re.finditer('%', line):
            before = line[:match.start()]
            escapes = len(before) - len(before.rstrip('\\'))
            if escapes % 2 == 0:
                stop = match.start()
                break
        lines.append(line[:stop])
    return '\n'.join(lines)


def remove_tex_command(text, command, keep_body):
    pattern = re.compile(r'\\' + command + r'\s*\{')
    while match := pattern.search(text):
        begin, pos, depth = match.start(), match.end(), 1
        body_start = pos
        while pos < len(text) and depth:
            escapes = len(text[:pos]) - len(text[:pos].rstrip('\\')) if text[pos] in '{}' else 0
            if text[pos] in '{}' and escapes % 2 == 0:
                depth += 1 if text[pos] == '{' else -1
            pos += 1
        require(depth == 0, f'Unbalanced {command} command')
        replacement = text[body_start:pos - 1] if keep_body else ''
        text = text[:begin] + replacement + text[pos:]
    return text


def accepted_tex(text):
    return remove_tex_command(remove_tex_command(strip_comments(text), 'sout', False), 'textbf', True)


def normalized_body(text):
    require(text.count(r'\begin{document}') == 1, 'Expected one document body')
    text = accepted_tex(text.split(r'\begin{document}', 1)[1])
    text = re.sub(r'\\(?:sub)*section\*?\s*\{\s*\}', '', text)
    text = re.sub(r'\{\s*\\(?:large|Large|small|normalsize)\s*\}', '', text)
    return ' '.join(text.split())


class Audit:
    def __init__(self):
        self.inputs = {}
        self.checks = {}
        self.prediction_records = []
        self.adc_maximum = {(s, e): 0. for s in ('inhouse', 'torchonn') for e in ENVS}

    def read(self, path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(BUNDLE), f'Non-bundle audit input: {path}')
        require(path.is_file(), f'Required final evidence missing: {path}')
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected is not None:
            require(actual == expected, f'Changed evidence: {path}')
        name = path.relative_to(BUNDLE).as_posix()
        require(name not in self.inputs or self.inputs[name] == actual, f'Input changed during review: {name}')
        self.inputs[name] = actual
        return raw

    def pin(self, path, expected=None):
        self.read(path, expected)
        return self.inputs[Path(path).resolve().relative_to(BUNDLE).as_posix()]

    def js(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def rows(self, path, expected=None):
        return list(csv.DictReader(io.StringIO(self.read(path, expected).decode('utf-8-sig'))))

    def hash_map(self, mapping, base):
        require(isinstance(mapping, dict) and mapping, 'Missing provenance map')
        for name, value in mapping.items():
            p = Path(name)
            require(not p.is_absolute() and '..' not in p.parts, f'Nonportable provenance: {name}')
            self.pin(base / p, value)

    def receipts(self):
        # Import constants only; do not call or weaken the package completion gate.
        from package_revision import CRITICAL_SCIENTIFIC_FILES, ANALYSIS_COUNTS, ANALYSIS_FLAGS
        for name in sorted(CRITICAL_SCIENTIFIC_FILES):
            self.pin(HERE / name)
        protocol = self.js(HERE / 'protocol.json', PROTOCOL_SHA)
        self.pin(HERE / 'build_figures.py', FIGURE_SOURCE_SHA)
        analysis = self.js(HERE / 'analysis/analysis_manifest.json')
        require(analysis.get('status') == 'passed', 'Full analysis has not passed')
        for key, expected in ANALYSIS_COUNTS.items():
            require(analysis.get(key) == expected, f'Incomplete analysis count: {key}')
        for key in ANALYSIS_FLAGS:
            require(analysis.get(key) is True, f'Incomplete analysis gate: {key}')
        self.pin(HERE / 'analyze_results.py', analysis['analyzer_sha256'])
        self.hash_map(analysis['input_sha256'], BUNDLE)
        self.hash_map(analysis['output_sha256'], HERE / 'analysis')
        source_review = self.js(HERE / 'independent_source_review.json')
        require(source_review['status'] == 'passed_source_and_prefix_review' and
                source_review['runtime_gate_remaining'] == [] and
                source_review['unresolved_source_level_findings'] == [], 'Source/prefix review incomplete')
        self.hash_map(source_review['reviewed_source_sha256'], HERE)
        hardening = self.js(HERE / 'analyzer_hardening_review.json')
        require(hardening['status'] == 'hardening_review_passed_before_full_results' and
                hardening['analyzer_sha256'] == analysis['analyzer_sha256'], 'Analyzer review is stale')
        figures = self.js(HERE / 'manuscript/combined_figure_manifest.json')
        require(figures['status'] == 'complete' and figures['all_conditions_complete'] is True,
                'Full figures are incomplete')
        for key, value in {'source_conditions': 704, 'legacy_primary_conditions': 576,
                           'resnet_source_conditions': 128, 'newly_executed_resnet_conditions': 112,
                           'reused_clean_resnet_conditions': 16, 'summary_rows': 224,
                           'paired_gain_rows': 168, 'table_rows': 28, 'fig2_points_rows': 112,
                           'fig3_points_rows': 84, 'appendix_q3_points_rows': 84}.items():
            require(figures.get(key) == value, f'Incomplete figure count: {key}')
        require(figures.get('figure_row_order') == list(PLOT_SIMS), 'Figure row order differs')
        require(figures['generator_sha256'] == FIGURE_SOURCE_SHA, 'Unreviewed figure source')
        self.hash_map(figures['inputs'], BUNDLE)
        for item in figures['outputs']:
            self.pin(HERE / 'manuscript' / item['path'], item['sha256'])
        generation = self.js(HERE / 'manuscript/generation_provenance.json')
        require(generation['status'] == 'complete' and generation['all_conditions_complete'] is True,
                'Manuscript generation incomplete')
        require(generation['primary_conditions'] == 704 and generation['resnet_conditions'] == 128 and
                generation['newly_executed_resnet_conditions'] == 112 and
                generation['new_model_training'] is False and generation['adc_recalibration'] is False,
                'Manuscript cohort or calibration claim differs')
        self.pin(HERE / 'update_manuscript.py', generation['generator_sha256'])
        self.hash_map(generation['inputs'], BUNDLE)
        for item in generation['outputs']:
            self.pin(HERE / 'manuscript' / item['path'], item['sha256'])
        build = self.js(HERE / 'build_receipt.json')
        require(build['status'] == 'compiled' and len(build['commands']) == 4 and
                all(c['exit_code'] == 0 for c in build['commands']), 'Final manuscript not compiled')
        self.pin(HERE / 'manuscript/main.tex', build['source_sha256'])
        self.pin(HERE / 'manuscript/main.pdf', build['pdf_sha256'])
        self.pin(HERE / 'manuscript/generation_provenance.json', build['generation_provenance_sha256'])
        self.pin(HERE / 'analysis/analysis_manifest.json', build['analysis_manifest_sha256'])
        self.pin(HERE / 'manuscript/combined_figure_manifest.json', build['figure_manifest_sha256'])
        self.hash_map(build['input_sha256'], BUNDLE)
        layout = self.js(HERE / 'manuscript/editorial_layout_change_native_tiled_readout.json')
        require(layout['status'] == 'complete' and layout['ordered_mathematical_tokens_preserved'] is True and
                layout['equation_label_preserved'] is True and layout['equation_number_preserved'] == 17 and
                layout['sweep_analyzer_or_figure_generator_rerun'] is False,
                'Equation layout change lacks a completed mathematical identity check')
        self.pin(HERE / 'update_manuscript.py', layout['generator_after_sha256'])
        self.pin(HERE / 'manuscript/main.tex', layout['canonical_source_after_sha256'])
        self.pin(HERE / 'manuscript/main.pdf', layout['canonical_pdf_after_sha256'])
        self.hash_map(layout['frozen_artifact_sha256'], HERE)
        def equation_tokens(value):
            for token in (r'\begin{aligned}', r'\end{aligned}', r'\\', '&', '{}'):
                value = value.replace(token, '')
            value = re.sub(r'\\(?:left|right|Biggl|Biggr|Bigl|Bigr|qquad|quad|times|!)', '', value)
            return ''.join(value.split())
        source = self.read(HERE / 'manuscript/main.tex').decode()
        equation = [e for e in re.findall(r'\\begin\{equation\}.*?\\end\{equation\}', source, re.S)
                    if r'\label{eq:native_tiled_readout}' in e]
        require(len(equation) == 1 and equation[0] == layout['equation_after'] and
                equation_tokens(equation[0]) == equation_tokens(layout['equation_before']),
                'Equation layout changed ordered mathematical terms')
        self.checks['native_readout_equation_layout'] = dict(equation_number=17,
            ordered_mathematical_terms_and_factors_preserved=True,
            primary_data_and_standalone_figures_byte_identical=True, canonical_overfull_warnings=[])
        require(not any('Overfull' in item for item in build['warnings']), 'Canonical PDF still has an overfull equation')
        table_export = self.js(HERE / 'exports/table_export_receipt.json')
        require(table_export['status'] == 'complete' and table_export['table_rows'] == 28 and
                table_export['pdf_pages'] == 2 and table_export['complete_study_verified'] is True and
                table_export['primary_conditions'] == 704, 'Table II export is incomplete')
        self.pin(HERE / 'export_table.py', table_export['generator_sha256'])
        self.pin(HERE / 'build_figures.py', table_export['shared_helper_sha256'])
        self.hash_map(table_export['input_sha256'], BUNDLE)
        for item in table_export['outputs']:
            self.pin(HERE / 'exports' / item['path'], item['sha256'])
        helpers = self.js(HERE / 'scheduling/canonical_skip_proofs.json',
                          '83d4fa7bd71b470171715e5a183d7e1ac2b52fc76e13dfc183ccc66bfbecc403')
        require(helpers['status'] == 'passed' and helpers['helper_publication_count'] == 2 and
                helpers['helper_active_count'] == 0 and helpers['helper_owner_skip_verified'] is True and
                helpers['all_publications_before_predecessor_completion_certified'] is True and
                helpers['scientific_engine_or_protocol_modified'] is False and
                helpers['canonical_files_overwritten'] is False and helpers['remaining_blocking_findings'] == [],
                'Isolated-helper execution provenance is incomplete')
        self.hash_map(helpers['input_sha256'], BUNDLE)
        for item in helpers['helpers']:
            self.hash_map(item['canonical_output_sha256'], BUNDLE / item['stage'])
            self.hash_map(item['canonical_output_sha256'], BUNDLE / item['canonical'])
            log = self.read(BUNDLE / item['owner_log']['path'], item['owner_log']['sha256']).decode().splitlines()
            line = 'SKIP completed ' + item['condition']
            require(log.count(line) == 1 and log[item['owner_log']['skip_line_number'] - 1] == line and
                    not any(v.startswith('EVAL ') and item['condition'] in v for v in log),
                    'Canonical owner did not skip the helper-completed condition')
        self.checks['isolated_helpers'] = dict(publications=2, original_owners_skipped=2,
            identical_stage_and_canonical_payloads=6, scientific_conditions_added=0,
            scientific_engine_or_protocol_modified=False)
        self.checks['complete_final_receipt_chain'] = True
        return protocol

    def geometry(self, protocol):
        geometries = {}
        for model in MODELS:
            old = BUNDLE / 'inhouse_resnet_revision'
            manifest_path = old / 'compiled' / model / 'manifest.json'
            manifest = self.js(manifest_path)
            native_config = self.js(old / 'results' / model / 'configuration.json')
            materialized_config = self.js(BUNDLE / 'resnet_revision/results' / model / 'configuration.json')
            require(manifest['model'] == model and manifest['tile_size'] == 32 and 6 in manifest['phase_bits'],
                    'Wrong original model geometry')
            require(native_config['compiled_manifest_sha256'] == self.pin(manifest_path), 'Wrong compiled cache identity')
            checkpoint_sha = protocol['weights']['checkpoints'][model]
            require(all(v['checkpoint_sha256'] == checkpoint_sha for v in
                        (manifest, native_config, materialized_config)), 'Checkpoint identity mismatch')
            for path in (old, BUNDLE / 'resnet_revision'):
                self.pin(path / 'assets' / f'cifar10_{model}-{checkpoint_sha[:8]}.pt', checkpoint_sha)
                self.pin(path / 'assets/resnet.py', manifest['model_source_sha256'])
            layers = {row['name']: row for row in manifest['layers']}
            require(len(layers) == len(manifest['layers']) and list(layers) == native_config['quantized_operators'] ==
                    materialized_config['quantized_operators'], 'Original operator list mismatch')
            for layer, item in layers.items():
                rows, cols, no, ni = item['rows'], item['cols'], item['output_tiles'], item['input_tiles']
                require(no == (rows + 31) // 32 and ni == (cols + 31) // 32, f'Wrong tile dimensions: {layer}')
                raw = self.read(manifest_path.parent / item['file'], item['sha256'])
                with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                    require(arrays['original_weight'].shape == (rows, cols) and
                            arrays['gains'].shape == (no, ni) and
                            arrays['optical_phase6'].shape == (no, ni, 32, 32), f'Wrong phase cache shape: {layer}')
            require(sum(v['tiles'] for v in layers.values()) == manifest['tile_count'], 'Wrong total tile count')
            geometries[model] = (layers, manifest, self.pin(manifest_path))
        self.checks['checkpoint_operator_phase_cache_geometry'] = True
        return geometries

    def source_map(self, sim):
        if sim == 'inhouse':
            names = ['resnet_mit_ntt_revision/native/' + n for n in
                     ('evaluate_native_noise.py', 'inhouse_layers.py', 'common.py', 'native_kernel.py', 'native_gain_kernel.c')]
            names += ['resnet_mit_ntt_revision/gain_common.py', 'resnet_mit_ntt_revision/protocol.json',
                      'inhouse_resnet_revision/reference_fixed_adc.py', 'inhouse_resnet_revision/fast_native.c',
                      'inhouse_resnet_revision/validation_native/onn_snapshot.c', 'inhouse_resnet_revision/assets/resnet.py']
            return {name: self.pin(BUNDLE / name) for name in names}
        mapping = {'core': 'resnet_mit_ntt_revision/materialized/core_mit_ntt.py',
                   'runner': 'resnet_mit_ntt_revision/materialized/evaluate.py',
                   'gain_sampler': 'resnet_mit_ntt_revision/gain_common.py',
                   'original_core': 'resnet_revision/fixed_adc.py',
                   'original_runner': 'resnet_revision/evaluate_resnet.py',
                   'model_source': 'resnet_revision/assets/resnet.py', 'protocol': 'resnet_mit_ntt_revision/protocol.json'}
        return {key: self.pin(BUNDLE / value) for key, value in mapping.items()}

    def configurations(self, protocol, geometries, labels):
        from gain_common import sample_gains, POOL_SHA256, REALIZATION_SEEDS
        require(tuple(REALIZATION_SEEDS) == SEEDS, 'Sampler realization seeds changed')
        pool = np.load(io.BytesIO(self.read(BUNDLE / protocol['error_model']['pool'], POOL_SHA256)), allow_pickle=False)
        require(pool.shape == (15000,) and np.isfinite(pool).all() and (pool >= 0).all() and (pool <= 1).all(),
                'Empirical diagonal amplitude pool differs')
        require(f'{pool.mean():.5f}' == '0.98927' and f'{pool.std(ddof=0):.5f}' == '0.01736',
                'Reported empirical pool moments differ')
        self.checks['empirical_pool'] = dict(sha256=POOL_SHA256, values=15000,
            mean=float(pool.mean()), population_sd=float(pool.std(ddof=0)),
            minimum=float(pool.min()), maximum=float(pool.max()), fitted_or_renormalized=False)
        self.pin(HERE / 'gain_common.py', protocol['shared_sampler_sha256'])
        old_pins = {(p['simulator'], p['model']): p for p in protocol['reused_clean_evidence']}
        configs, normalized_input_hash = {}, None
        label_sha = hashlib.sha256(np.asarray(labels, dtype='<i8').tobytes()).hexdigest()
        for sim, model, env in itertools.product(SIMS, MODELS, ENVS):
            layers, compiled, compiled_sha = geometries[model]
            pin = old_pins[sim, model]
            calibration = self.js(BUNDLE / pin['calibration'], pin['calibration_sha256'])
            require(calibration['training_count'] == 2048, 'Calibration training count changed')
            for seed in ((0,) if env == 'clean' else SEEDS):
                folder = HERE / 'results' / sim / model / env / f'seed_{seed}'
                path = folder / 'configuration.json'
                config = self.js(path)
                require((config['simulator'], config['model'], config['environment'], config['seed'], config['test_n']) ==
                        (sim, model, env, seed, 10000), f'Configuration identity mismatch: {path}')
                require(config['test_batch_sha256'] == CIFAR_SHA and config['checkpoint_sha256'] ==
                        protocol['weights']['checkpoints'][model], 'Input/checkpoint changed')
                require(config['quantized_operators'] == list(layers), 'Operator coverage differs')
                if sim == 'inhouse':
                    require(config['sources_sha256'] == self.source_map(sim) and config['ordered_label_sha256'] == label_sha,
                            'Native source/label mismatch')
                    require(config['phase_bits'] == 6 and config['compiled_manifest_sha256'] == compiled_sha and
                            config['tile_count'] == compiled['tile_count'] and config['tile_size'] == 32,
                            'Native phase/cache identity mismatch')
                    require(config['frozen_calibration_sha256'] == pin['calibration_sha256'], 'Native calibration changed')
                    self.pin(folder / 'frozen_calibration.json', pin['calibration_sha256'])
                    if normalized_input_hash is None:
                        normalized_input_hash = config['normalized_input_sha256']
                    require(config['normalized_input_sha256'] == normalized_input_hash, 'Native input ordering changed')
                    gainpath, gainsha = folder / 'measurement_gains.npz', config['gain_npz_sha256']
                    manifestpath = folder / 'measurement_gain_manifest.json'
                else:
                    require(config['source_sha256'] == self.source_map(sim) and config['labels_sha256'] == label_sha,
                            'Effective-matrix source/label mismatch')
                    require(config['weight_bits'] == 6 and config['actual_torchonn_framework_execution'] is False and
                            config['preprocessing'] == protocol['data']['preprocessing'], 'Effective-matrix path mismatch')
                    require(config['calibration_sha256'] == pin['calibration_sha256'], 'Effective-matrix calibration changed')
                    gainpath, gainsha = folder / 'output_gains.npz', config['output_gains_sha256']
                    manifestpath = folder / 'gain_manifest.json'
                gainmeta = self.js(manifestpath, config['gain_manifest_sha256'])
                require((gainmeta['simulator'], gainmeta['model'], gainmeta['environment'], gainmeta['seed']) ==
                        (sim, model, env, seed), 'Gain-manifest identity mismatch')
                with np.load(io.BytesIO(self.read(gainpath, gainsha)), allow_pickle=False) as gains:
                    require(set(gains.files) == set(layers) == set(gainmeta['layers']), 'Gain layer coverage mismatch')
                    for layer, item in layers.items():
                        shape = (item['input_tiles'], item['output_tiles'], 32) if sim == 'inhouse' else (item['rows'],)
                        expected, metadata = sample_gains(shape, model=model, simulator=sim, layer=layer, seed=seed, environment=env)
                        actual = gains[layer]
                        require(actual.shape == shape and actual.dtype == np.float32 and np.array_equal(actual, expected),
                                f'Gain reconstruction differs: {folder}/{layer}')
                        recorded = gainmeta['layers'][layer]['sampling'] if sim == 'inhouse' else gainmeta['layers'][layer]
                        for key in ('canonical_key_json', 'identity_sha256', 'source_pool_sha256', 'shape', 'indices_c_order',
                                    'selected_gain_float64_c_order', 'selected_gain_le_float64_sha256', 'inference_gain_le_float32_sha256'):
                            require(recorded[key] == metadata[key], f'Gain metadata differs: {layer}/{key}')
                conditions = protocol['execution']['new_clean_condition_ids'] if env == 'clean' else [c['id'] for c in protocol['conditions']]
                observed = {p.stem.removeprefix('result_') for p in folder.glob('result_*.json')}
                require(observed == set(conditions), f'Incomplete or unexpected result set: {folder}')
                configs[sim, model, env, seed] = (config, self.pin(path), gainsha, calibration)
        require(len(configs) == 16, 'Wrong configuration count')
        self.checks['all_16_configuration_and_gain_archives_reconstructed'] = True
        return configs

    def predictions(self, path, saved, labels):
        raw = self.read(path)
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            require(set(('index', 'labels', 'logits', 'predictions')).issubset(arrays.files), 'Missing prediction array')
            require(arrays['index'].dtype.kind in 'iu' and np.array_equal(arrays['index'], np.arange(10000)), 'Wrong test indices')
            require(arrays['labels'].dtype.kind in 'iu' and np.array_equal(arrays['labels'], labels), 'Official ordered labels differ')
            logits, prediction = arrays['logits'], arrays['predictions']
            require(logits.shape == (10000, 10) and np.isfinite(logits).all(), 'Invalid logits')
            require(prediction.shape == (10000,) and prediction.dtype.kind in 'iu' and
                    np.array_equal(prediction, logits.argmax(1)), 'Prediction/argmax mismatch')
            mask = prediction == labels
            correct = int(mask.sum())
            require(saved['test_n'] == 10000 and saved['correct'] == correct, 'Integer correct count mismatch')
            close(saved['accuracy'], Fraction(correct, 10000), 'saved accuracy')
            if 'accuracy_percent' in saved:
                close(saved['accuracy_percent'], Fraction(correct, 100), 'saved accuracy percent')
        self.prediction_records.append(dict(path=path.relative_to(BUNDLE).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                                            test_n=10000, correct=correct))
        return correct, mask

    def adc(self, path, sim, model, env, condition, spec, layers, calibration, expected=None):
        stats = self.js(path, expected)
        require(set(stats) == set(layers), f'ADC operator coverage: {path}')
        for layer, item in layers.items():
            entry = stats[layer]
            spatial = 1024 if layer == 'conv1' or layer.startswith('layer1.') else 256 if layer.startswith('layer2.') else 64 if layer.startswith('layer3.') else 1
            ports = item['input_tiles'] * item['output_tiles'] * 32 * 2 if sim == 'inhouse' else item['rows']
            total = 10000 * spatial * ports
            require(entry['range'] == calibration['layers'][layer]['range'], f'ADC range changed: {layer}')
            require(len(entry['by_pass']) == spec['passes'] and entry['total'] == total * spec['passes'], 'Wrong ADC operation count')
            require(sum(v['clipped'] for v in entry['by_pass']) == entry['clipped'], 'ADC clipping count not additive')
            for index, part in enumerate(entry['by_pass'], 1):
                require(part['pass_index'] == index and part['total'] == total and 0 <= part['clipped'] <= total,
                        'Wrong per-pass ADC count')
                close(part['clip_rate'], Fraction(part['clipped'], total), 'pass clipping rate')
            close(entry['clip_rate'], Fraction(entry['clipped'], entry['total']), 'layer clipping rate')
            if condition == 'proposed_q4_s2':
                key = ('torchonn' if sim == 'torchonn_compatible' else sim, env)
                self.adc_maximum[key] = max(self.adc_maximum[key], entry['clip_rate'])

    def resnet(self, protocol, data_dir):
        label_path = data_dir / 'cifar-10-batches-py/test_batch'
        official = label_path.read_bytes()
        require(hashlib.sha256(official).hexdigest() == CIFAR_SHA, 'Official test_batch bytes differ')
        labels = np.asarray(pickle.loads(official, encoding='bytes')[b'labels'], dtype=np.int64)
        require(labels.shape == (10000,), 'Official label count differs')
        geometries = self.geometry(protocol)
        configs = self.configurations(protocol, geometries, labels)
        pins = {(p['simulator'], p['model'], p['condition']): p for p in protocol['reused_clean_evidence']}
        require(len(pins) == 16, 'Wrong archived clean evidence count')
        conditions = {s['id']: s for s in protocol['conditions']}
        rows, masks = [], {}
        for sim, model, env, condition in itertools.product(SIMS, MODELS, ENVS, conditions):
            spec = conditions[condition]
            layers = geometries[model][0]
            for seed in ((0,) if env == 'clean' else SEEDS):
                key = sim, model, env, seed, condition
                reused = env == 'clean' and (sim, model, condition) in pins
                config, configsha, gainsha, calibration = configs[sim, model, env, seed]
                if reused:
                    pin = pins[sim, model, condition]
                    resultpath, predpath = BUNDLE / pin['result'], BUNDLE / pin['predictions']
                    saved = self.js(resultpath, pin['result_sha256'])
                    self.pin(predpath, pin['predictions_sha256'])
                    actual_condition = saved['condition'] if sim == 'inhouse' else saved['mode']
                    require(actual_condition == pin['original_condition'], 'Archived condition mapping differs')
                    configsha, gainsha = '', ''
                else:
                    folder = HERE / 'results' / sim / model / env / f'seed_{seed}'
                    resultpath, predpath = folder / f'result_{condition}.json', folder / f'predictions_{condition}.npz'
                    saved = self.js(resultpath)
                    require(saved['configuration_sha256'] == configsha and saved['full_test'] is True and
                            saved['all_conv_and_fc'] is True, 'Result/configuration identity differs')
                    require((saved['simulator'], saved['environment'], saved['seed'], saved['condition']) ==
                            (sim, env, seed, condition), 'Result identity differs')
                    self.pin(predpath, saved['predictions_sha256'])
                    if sim == 'inhouse':
                        require(saved['fixed_pre_adc_amplitude_gains'] is True and saved['entrywise_weight_quantization'] is False and
                                saved['ideal_singular_attenuation'] is True and saved['gain_manifest_sha256'] == config['gain_manifest_sha256'],
                                'Native result transfer identity differs')
                    else:
                        require(saved['model'] == model and saved['weight_bits'] == 6, 'Materialized model/weight identity differs')
                if sim == 'inhouse':
                    require(saved['phase_bits'] == 6 and (saved['input_bits'], saved['adc_bits'], saved['passes']) ==
                            (spec['input_bits'], spec['adc_bits'], spec['passes']), 'Native condition differs')
                else:
                    require(saved['qw'] == 6 and (saved['qx'], saved['qy'], saved['sx']) ==
                            (spec['input_bits'], spec['adc_bits'], spec['passes']), 'Effective-matrix condition differs')
                correct, masks[key] = self.predictions(predpath, saved, labels)
                adcpath = resultpath.with_name(resultpath.name.replace('result_', 'adc_stats_', 1))
                self.adc(adcpath, sim, model, env, condition, spec, layers, calibration,
                         None if reused else saved['adc_stats_sha256'])
                rows.append(dict(simulator='torchonn' if sim == 'torchonn_compatible' else sim, environment=env,
                    dataset='cifar10_' + model, architecture=model, model_seed=0, noise_seed=seed, mode=mode(condition),
                    condition=condition, q=spec['input_bits'], passes=spec['passes'], accuracy=Fraction(correct, 10000),
                    correct=correct, test_n=10000, checkpoint_sha256=protocol['weights']['checkpoints'][model],
                    evidence_origin='reused_clean' if reused else 'new_execution', result_file=resultpath.relative_to(BUNDLE).as_posix(),
                    result_sha256=self.pin(resultpath), prediction_file=predpath.relative_to(BUNDLE).as_posix(),
                    prediction_sha256=self.pin(predpath), configuration_sha256=configsha, gain_archive_sha256=gainsha))
        require(len(rows) == 128 and sum(r['evidence_origin'] == 'new_execution' for r in rows) == 112, 'ResNet count differs')
        observed_raw = set()
        for saved in self.rows(HERE / 'analysis/resnet_raw_results.csv'):
            key = tuple(saved[k] for k in ('simulator', 'environment', 'dataset', 'noise_seed', 'condition'))
            require(key not in observed_raw, 'Duplicated ResNet raw row')
            observed_raw.add(key)
            candidates = [r for r in rows if tuple(str(r[k]) for k in ('simulator', 'environment', 'dataset', 'noise_seed', 'condition')) == key]
            require(len(candidates) == 1, 'Unknown or duplicated ResNet raw row')
            expected = candidates[0]
            for field, value in expected.items():
                if field == 'accuracy':
                    close(saved[field], value, field)
                else:
                    require(str(saved[field]) == str(value), f'ResNet raw identity mismatch: {field}')
        require(len(self.rows(HERE / 'analysis/resnet_raw_results.csv')) == 128, 'Missing ResNet raw rows')
        self.checks.update(all_128_resnet_predictions_independently_verified=True,
                           all_112_new_result_identities_verified=True, all_128_adc_geometries_verified=True,
                           official_test_batch_sha256=CIFAR_SHA)
        return rows, masks

    def legacy(self):
        root = BUNDLE / 'inhouse_empirical_revision/results'
        manifest = self.js(root / 'combined_analysis_manifest.json')
        require(manifest['all_conditions_complete'] is True and manifest['total_conditions'] == 1008,
                'Prior five-workload audit incomplete')
        raw = self.rows(root / 'combined_raw_results.csv', manifest['output_sha256']['combined_raw_results.csv'])
        require(len(raw) == 1008 and sum(r['environment'] == 'stanford' for r in raw) == 432, 'Archived prior scope differs')
        stanford = [r for r in raw if r['environment'] == 'stanford']
        stanford_raw, stanford_groups = {}, defaultdict(list)
        for row in stanford:
            group = row['simulator'], row['dataset'], row['mode']
            replicate = int(row['model_seed']), int(row['noise_seed'])
            value = Fraction(int(row['correct']), int(row['test_n']))
            require(group + replicate not in stanford_raw, 'Duplicate Stanford raw record')
            stanford_raw[group + replicate] = value
            stanford_groups[group].append((replicate, value))
        self.stanford_accuracy = {}
        for key, records in stanford_groups.items():
            mean, sd, _ = exact_moments([v for _, v in records])
            self.stanford_accuracy[key] = dict(mean=mean, sd=sd, n=len(records))
        self.stanford_gains = {}
        for sim, dataset, q, gain in itertools.product(('inhouse', 'torchonn'), LEGACY_DATASETS, (3, 4), ('sx2', 'sx3', 'headroom6')):
            lhs = 'fixed_direct_q6' if gain == 'headroom6' else f'fixed_{gain}_q{q}'
            baseline = stanford_groups[sim, dataset, f'fixed_direct_q{q}']
            changes = [stanford_raw[(sim, dataset, lhs) + rep] - value for rep, value in baseline]
            mean, sd, _ = exact_moments(changes)
            self.stanford_gains[sim, dataset, q, gain] = dict(mean=mean, sd=sd, n=len(changes))
        for name, expected, paired in [('combined_summary.csv', self.stanford_accuracy, False),
                                       ('combined_paired_gains.csv', self.stanford_gains, True)]:
            saved = [r for r in self.rows(root / name, manifest['output_sha256'][name]) if r['environment'] == 'stanford']
            seen = set()
            for row in saved:
                key = (row['simulator'], row['dataset']) + ((int(row['q']), row['gain_mode']) if paired else (row['mode'],))
                require(key in expected and key not in seen, 'Missing/duplicate Stanford summary')
                seen.add(key)
                close(row['mean_gain' if paired else 'mean_accuracy'], expected[key]['mean'], 'Stanford mean')
                close(row['std_gain' if paired else 'std_accuracy'], expected[key]['sd'], 'Stanford matched sample SD')
                require(int(row['n_replicates']) == expected[key]['n'], 'Stanford replication count differs')
            require(seen == set(expected), 'Stanford outcomes absent from archive')
        rows = [r for r in raw if r['environment'] in ENVS]
        require(len(rows) == 576, 'Wrong primary legacy count')
        for row in rows:
            close(row['accuracy'], Fraction(int(row['correct']), int(row['test_n'])), 'legacy count/accuracy')
            row['accuracy'] = Fraction(int(row['correct']), int(row['test_n']))
        for row in self.rows(root / 'combined_layer_adc_summary.csv', manifest['output_sha256']['combined_layer_adc_summary.csv']):
            if row['environment'] in ENVS and row['mode'] == 'fixed_sx2_q4':
                actual = Fraction(int(row['clipped']), int(row['values']))
                close(row['clip_rate'], actual, 'legacy clipping')
                key = row['simulator'], row['environment']
                self.adc_maximum[key] = max(self.adc_maximum[key], float(actual))
        self.checks['legacy_scope'] = dict(primary_records=576, archived_stanford_records=432,
            prior_full_prediction_audit_reused=True, new_legacy_inference_or_prediction_audit_performed=False,
            all_80_stanford_means_and_60_paired_statistics_independently_recomputed=True)
        return rows

    def statistics(self, rows, masks):
        require(len(rows) == 704, 'Primary raw record count differs')
        raw, accuracy = {}, {}
        groups = defaultdict(list)
        for row in rows:
            group = row['simulator'], row['environment'], row['dataset']
            rep = int(row['model_seed']), int(row['noise_seed'])
            key = group + rep + (row['mode'],)
            require(key not in raw, 'Duplicate raw condition')
            raw[key] = Fraction(int(row['correct']), int(row['test_n']))
            groups[group + (row['mode'],)].append((rep, raw[key]))
        require(set(groups) == set(itertools.product(('inhouse', 'torchonn'), ENVS, DATASETS, MODES)), 'Primary accuracy grid differs')
        for key, vals in groups.items():
            sim, env, dataset, _ = key
            modelseeds = (0, 1, 2) if dataset in ('har', 'isolet') else (1,) if sim == 'torchonn' and dataset == 'fashionmnist' else (3,) if sim == 'torchonn' and dataset == 'radchar-small' else (0,)
            gainseeds = ((0,) if dataset.startswith('cifar10_') else (-1,)) if env == 'clean' else SEEDS if dataset.startswith('cifar10_') else (0, 1, 2)
            require({r for r, _ in vals} == set(itertools.product(modelseeds, gainseeds)), 'Replication identity differs')
            mean, sd, var = exact_moments([v for _, v in vals])
            accuracy[key] = dict(mean=mean, sd=sd, variance=var, n=len(vals), checkpoints=len(modelseeds), realizations=len(gainseeds))
        gains = {}
        for sim, env, dataset, q, gain in itertools.product(('inhouse', 'torchonn'), ENVS, DATASETS, (3, 4), ('sx2', 'sx3', 'headroom6')):
            rhs, lhs = f'fixed_direct_q{q}', 'fixed_direct_q6' if gain == 'headroom6' else f'fixed_{gain}_q{q}'
            baseline = groups[sim, env, dataset, rhs]
            differences = [raw[sim, env, dataset, rep[0], rep[1], lhs] - value for rep, value in baseline]
            mean, sd, var = exact_moments(differences)
            meta = accuracy[sim, env, dataset, rhs]
            gains[sim, env, dataset, q, gain] = dict(mean=mean, sd=sd, variance=var, n=len(differences),
                checkpoints=meta['checkpoints'], realizations=meta['realizations'], lhs=lhs, rhs=rhs)
        for name, expected, paired in [('combined_primary_summary.csv', accuracy, False), ('combined_primary_paired_gains.csv', gains, True)]:
            saved_rows = self.rows(HERE / 'analysis' / name)
            observed = set()
            for row in saved_rows:
                key = (row['simulator'], row['environment'], row['dataset']) + ((int(row['q']), row['gain_mode']) if paired else (row['mode'],))
                require(key in expected and key not in observed, f'Unknown/duplicate summary: {key}')
                observed.add(key)
                v = expected[key]
                close(row['mean_gain' if paired else 'mean_accuracy'], v['mean'], f'{key}/mean')
                close(row['std_gain' if paired else 'std_accuracy'], v['sd'], f'{key}/sample SD')
                for field, target in [('n_replicates', 'n'), ('checkpoint_n', 'checkpoints'), ('perturbation_realizations_per_checkpoint', 'realizations')]:
                    require(int(row[field]) == v[target], f'Replicate metadata differs: {key}/{field}')
                if paired:
                    require(row['lhs_mode'] == v['lhs'] and row['rhs_mode'] == v['rhs'], 'Paired contrast identity differs')
            require(observed == set(expected), 'Missing mean/paired outcomes')
        contrasts = self.rows(HERE / 'analysis/resnet_paired_replicates.csv')
        expected_contrasts = set()
        for sim, model, env, q, g in itertools.product(SIMS, MODELS, ENVS, (3, 4), ('sx2', 'sx3', 'headroom6')):
            for seed in ((0,) if env == 'clean' else SEEDS):
                rhs = masks[sim, model, env, seed, f'direct_q{q}']
                target = 'direct_q6' if g == 'headroom6' else f'proposed_q{q}_s{g[-1]}'
                lhs = masks[sim, model, env, seed, target]
                key = ('torchonn' if sim == 'torchonn_compatible' else sim, 'cifar10_' + model, env, q, g, seed)
                expected_contrasts.add(key)
                match = [r for r in contrasts if (r['simulator'], r['dataset'], r['environment'], int(r['q']), r['gain_mode'], int(r['noise_seed'])) == key]
                require(len(match) == 1, 'Missing/duplicate per-realization contrast')
                row = match[0]
                require(int(row['changed_from_wrong_to_correct']) == int(np.sum(lhs & ~rhs)) and
                        int(row['changed_from_correct_to_wrong']) == int(np.sum(~lhs & rhs)), 'Paired prediction transitions differ')
                close(row['gain'], Fraction(int(lhs.sum()) - int(rhs.sum()), 10000), 'replicate paired gain')
        require(len(contrasts) == len(expected_contrasts), 'Extra paired replicate rows')
        self.checks['exact_statistics'] = dict(raw_conditions=704, mean_rows=len(accuracy), paired_rows=len(gains),
            paired_resnet_replicates=len(contrasts), method='Integer correct counts and Fraction means/sample variances; paired by checkpoint and gain realization',
            tolerance=TOL, n1_sd_policy='Numeric zero is a placeholder; figures/tables show no estimated SD for n=1')
        self.checks['negative_mean_outcomes'] = [dict(simulator=k[0], environment=k[1], dataset=k[2], q=k[3],
            gain_mode=k[4], gain_pp=100 * float(v['mean'])) for k, v in gains.items() if v['mean'] < -TOL]
        return accuracy, gains

    def plots_and_tables(self, accuracy, gains):
        for name, q, paired, count in [('fig/sensitivity/fig2_direct_accuracy_points.csv', None, False, 112),
                                      ('fig/recovery/fig3_recovery_points.csv', 4, True, 84),
                                      ('fig/recovery/appendix_q3_recovery_points.csv', 3, True, 84)]:
            rows = self.rows(HERE / 'manuscript' / name)
            require(len(rows) == count and rows[0]['simulator'] == 'torchonn', 'Plot count/order differs')
            expected = {k for k in gains if k[3] == q} if paired else {k for k in accuracy if k[-1].startswith('fixed_direct_')}
            seen = set()
            for row in rows:
                key = (row['simulator'], row['environment'], row['dataset']) + ((int(row['q']), row['gain_mode']) if paired else (row['mode'],))
                require(key in expected and key not in seen, 'Unknown/duplicate plotted point')
                seen.add(key)
                value = gains[key] if paired else accuracy[key]
                close(row['mean_gain' if paired else 'mean_accuracy'], value['mean'], 'plot mean')
                close(row['mean_gain_pp' if paired else 'mean_accuracy_percent'], 100 * value['mean'], 'plot ordinate')
                require(int(row['n_replicates']) == value['n'], 'Plot replicate count differs')
                if value['n'] == 1:
                    require(row['sample_sd'] == '' and row['sample_sd_pp' if paired else 'sample_sd_percent'] == '', 'n=1 erroneously displayed as an SD')
                else:
                    close(row['sample_sd'], value['sd'], 'plot SD')
                    close(row['sample_sd_pp' if paired else 'sample_sd_percent'], 100 * value['sd'], 'plot SD ordinate')
                self.pin(BUNDLE / row['source_csv'], row['source_sha256'])
            require(seen == expected, 'A positive, negative, or zero outcome is absent from plots')
        rows = self.rows(HERE / 'manuscript/tables/fixed_adc_noise_table.csv')
        require(len(rows) == 28, 'Wrong Table II row count')
        seen = set()
        expected_values = []
        for row in rows:
            key = row['simulator'], row['environment'], row['dataset']
            require(key not in seen, 'Duplicated Table II row')
            seen.add(key)
            values = [('direct_q4', accuracy[key + ('fixed_direct_q4',)]), ('sx2_q4', accuracy[key + ('fixed_sx2_q4',)]),
                      ('gain_q4', gains[key + (4, 'sx2')]), ('direct_q5', accuracy[key + ('fixed_direct_q5',)]),
                      ('direct_q6', accuracy[key + ('fixed_direct_q6',)])]
            for name, value in values:
                unit = 'pp' if name == 'gain_q4' else 'pct'
                close(row[f'{name}_mean_{unit}'], 100 * value['mean'], 'Table II mean')
                expected_values.append(f'{100 * float(value["mean"]):.2f}')
                if value['n'] > 1:
                    close(row[f'{name}_sample_sd_{unit}'], 100 * value['sd'], 'Table II sample SD')
                    expected_values.append(f'{100 * value["sd"]:.2f}')
                else:
                    require(row[f'{name}_sample_sd_{unit}'] == '', 'Table II n=1 SD shown')
            require(int(row['n']) == values[0][1]['n'] and int(row['checkpoint_count']) == values[0][1]['checkpoints'] and
                    int(row['realizations_per_checkpoint']) == values[0][1]['realizations'], 'Table II replication identity differs')
        require(seen == set(itertools.product(('inhouse', 'torchonn'), ENVS, DATASETS)), 'Table II scope differs')
        pdf = HERE / 'exports/TableII_accuracy.pdf'
        pdftext = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True).replace('−', '-')
        numbers = Counter(re.findall(r'(?<![\d.])-?\d+\.\d{2}(?!\d)', pdftext))
        expected_numbers = Counter(expected_values)
        require(all(numbers[n] >= count for n, count in expected_numbers.items()), 'Standalone Table II omits or changes a displayed mean/SD')
        numeric = self.js(HERE / 'manuscript/figure_numeric_summary.json')
        require(numeric['status'] == 'complete' and numeric['primary_raw_conditions'] == 704, 'Numeric summary scope differs')
        for row in numeric['paired_gain_groups']:
            cohort = DATASETS if row['cohort'] == 'all_seven' else LEGACY_DATASETS if row['cohort'] == 'legacy_five' else DATASETS[-2:]
            values = [gains[row['simulator'], row['environment'], d, row['q'], row['gain_mode']]['mean'] for d in cohort]
            signs = sign_counts(values)
            require(all(row[k] == v for k, v in signs.items()) and row['workloads'] == len(cohort), 'Numeric sign/count summary differs')
            close(row['min_gain_pp'], 100 * min(values), 'minimum gain')
            close(row['max_gain_pp'], 100 * max(values), 'maximum gain')
            close(row['unweighted_mean_gain_pp'], 100 * sum(values, Fraction()) / len(values), 'unweighted mean gain')
        require(len(numeric['paired_gain_groups']) == 48 and len(numeric['two_pass_q4_vs_direct_q5']) == 28, 'Numeric descriptive coverage differs')
        for row in numeric['two_pass_q4_vs_direct_q5']:
            key = row['simulator'], row['environment'], row['dataset']
            close(row['sx2_q4_minus_direct_q5_pp'], 100 * (accuracy[key + ('fixed_sx2_q4',)]['mean'] - accuracy[key + ('fixed_direct_q5',)]['mean']), 'q5 comparator')
        self.checks['all_figures_and_table_numbers'] = dict(fig2_points=112, fig3_points=84, appendix_q3_points=84,
            table_rows=28, standalone_table_pdf_values_verified=True, plot_row_order=list(PLOT_SIMS),
            negative_zero_and_positive_outcomes_retained=True)

    def manuscript(self, accuracy, gains):
        source = self.read(HERE / 'manuscript/main.tex').decode()
        accepted = accepted_tex(source)
        text = ' '.join(accepted.split())
        compact = ('The original in-house network uses bias-free partial-unitary layers and '
                   '32-mode hidden representations. This compact model tests complex-field '
                   'propagation and optical-power readout; the ResNet evaluations below cover larger networks.')
        require(len(compact.split()) == 28 and compact in text, 'Sec IV.A compact 28-word paragraph missing')
        require('The two original five-workload models also differ in capacity,' not in text, 'Superseded capacity paragraph remains accepted')
        scope_phrases = [
            '704 full-test condition records', '576 archived', '128 ResNet records',
            '96 newly executed perturbed conditions', '16 newly executed clean conditions', '16 reused clean',
            'all 10,000 official test images', '432 Stanford conditions outside the primary grid',
            'before each tile ADC', 'before logical output conversion', 'same gain to both I/Q components',
            'including padded ports', 'without recalibration', 'first 2,048 training images',
            'source cross-port/operator dependence is not reproduced by marginal gain sampling',
            'no Stanford ResNet experiment is claimed', 'not nine independently trained networks',
            'not a temporal noise model', 'physical error strengths are not matched',
            'does not establish a hardware energy advantage',
            'profile was chosen for the primary extension after the earlier five-workload comparison',
            'fixed before the additional full-test runs', 'TorchONN-compatible effective-matrix path',
            'not fabricated-device performance or universal robustness',
        ]
        for phrase in scope_phrases:
            require(phrase.lower() in text.lower(), f'Missing/changed scope qualification: {phrase}')
        for phrase in ('not to either ResNet study', 'ResNet q3/noise not evaluated', 'applied only to this original five-workload'):
            require(phrase not in text, f'Stale primary scope: {phrase}')
        require('preferable whenever it is available at the same rate' not in text,
                'Unqualified system-level preference for Direct q5 remains in accepted text')
        captions = {}
        for env in ('figure*', 'table*'):
            for block in re.findall(r'\\begin\{' + re.escape(env) + r'\}.*?\\end\{' + re.escape(env) + r'\}', accepted, re.S):
                labels = re.findall(r'\\label\{([^}]+)\}', block)
                for label in labels:
                    require(label not in captions, f'Duplicate figure/table label: {label}')
                    captions[label] = ' '.join(block.split())
        require('top row (a,b) shows the TorchONN-compatible' in captions['fig:fixed_qw_sensitivity'] and
                'bottom row (c,d) shows the in-house' in captions['fig:fixed_qw_sensitivity'], 'Figure 2 caption row order differs')
        require('TorchONN-compatible path in (a,b)' in captions['fig:aligned_recovery'] and
                'in-house MZI path in (c,d)' in captions['fig:aligned_recovery'], 'Figure 3 caption row order differs')
        require('Negative gains are retained' in captions['fig:aligned_recovery'] and
                'negative outcomes are retained' in captions['fig:empirical_q3_stress'], 'Negative outcome caption missing')
        require('$n=1$ is a point estimate' in captions['tab:fixed_adc_accuracy'] and
                'not nine independently trained networks' in captions['tab:fixed_adc_accuracy'], 'Table replication caption misleading')
        labels = {'inhouse': 'in-house MZI', 'torchonn': 'TorchONN-compatible'}
        def describe(values):
            c = sign_counts(values)
            return (f"{c['positive']} positive, {c['negative']} negative and {c['zero']} zero mean changes, "
                    f'ranging from {100 * float(min(values)):+.2f} to {100 * float(max(values)):+.2f} percentage points')
        dataset_labels = {'mnist': 'MNIST', 'fashionmnist': 'Fashion-MNIST', 'radchar-small': 'RadChar-Small',
                          'har': 'UCI HAR', 'isolet': 'ISOLET'}
        for sim, dataset in itertools.product(('inhouse', 'torchonn'), LEGACY_DATASETS):
            values = (self.stanford_accuracy[sim, dataset, 'fixed_direct_q4'],
                      self.stanford_accuracy[sim, dataset, 'fixed_sx2_q4'], self.stanford_gains[sim, dataset, 4, 'sx2'])
            formatted = []
            for index, value in enumerate(values):
                mean = format(100 * float(value['mean']), '+.2f' if index == 2 else '.2f')
                formatted.append('$' + mean + r' \pm ' + f"{100 * value['sd']:.2f}" + '$')
            expected_row = f"{labels[sim]} & {dataset_labels[dataset]} & {values[0]['n']} & " + ' & '.join(formatted)
            require(expected_row in captions['tab:stanford_supplement'], 'Archived Stanford table outcome changed or omitted')
        for sim in ('inhouse', 'torchonn'):
            values = [self.stanford_gains[sim, dataset, 4, 'sx2']['mean'] for dataset in LEGACY_DATASETS]
            require(f'The archived {labels[sim]} four-bit two-pass results give {describe(values)}' in text,
                    'Archived Stanford counterexample summary differs')
        metrics = {}
        for env in ENVS:
            values = [gains[s, env, d, 4, 'sx2']['mean'] for s in ('inhouse', 'torchonn') for d in DATASETS]
            metrics[env] = dict(**sign_counts(values), minimum_pp=100 * float(min(values)), maximum_pp=100 * float(max(values)))
            for sim in ('inhouse', 'torchonn'):
                vals = [gains[sim, env, d, 4, 'sx2']['mean'] for d in DATASETS]
                require(describe(vals) in text, 'Manuscript q4 sign/count/range claim differs')
        abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', accepted, re.S).group(1)
        abstract = ' '.join(abstract.split())
        clean, perturbed = metrics['clean'], metrics['mit_ntt']
        require(f"{clean['positive']} positive mean gains in 14 clean comparisons" in abstract,
                'Abstract clean success count differs')
        require(f"spanning {clean['minimum_pp']:+.2f} to {clean['maximum_pp']:+.2f} percentage points" in abstract,
                'Abstract clean range differs')
        require(f"{perturbed['positive']} of 14 mean gains are positive" in abstract and
                f"range is {perturbed['minimum_pp']:+.2f} to {perturbed['maximum_pp']:+.2f} points" in abstract,
                'Abstract perturbed count/range differs')
        for sim in ('inhouse', 'torchonn'):
            thirds = [accuracy[sim, e, d, 'fixed_sx3_q4']['mean'] - accuracy[sim, e, d, 'fixed_sx2_q4']['mean'] for e in ENVS for d in DATASETS]
            signs = sign_counts(thirds)
            phrase = f"adding a third pass changes the {labels[sim]} mean accuracy upward in {signs['positive']}, downward in {signs['negative']}, and by zero in {signs['zero']}"
            require(phrase in text, 'Third-pass count differs')
            for passes in (2, 3):
                values = [gains[sim, e, d, 3, f'sx{passes}']['mean'] for e in ENVS for d in DATASETS]
                require(f'Across the 14 {labels[sim]} stress combinations, {passes} passes give {describe(values)}' in text,
                        'q3 positive/negative/zero outcome prose differs')
            require(f'{100 * self.adc_maximum[sim, "clean"]:.3f}\\% and {100 * self.adc_maximum[sim, "mit_ntt"]:.3f}\\%' in text,
                    'Clipping maximum prose differs')
        q5 = [accuracy[s, e, d, 'fixed_sx2_q4']['mean'] - accuracy[s, e, d, 'fixed_direct_q5']['mean'] for s in ('inhouse', 'torchonn') for e in ENVS for d in DATASETS]
        q5signs = sign_counts(q5)
        require(f"below Direct $q=5$ in {q5signs['negative']} of the 28 mean comparisons, above it in {q5signs['positive']}, and equal in {q5signs['zero']}" in text,
                'Higher-bit comparator prose differs')
        rho = []
        for sim, dataset in itertools.product(('inhouse', 'torchonn'), DATASETS):
            gap = accuracy[sim, 'clean', dataset, 'fixed_direct_q5']['mean'] - accuracy[sim, 'clean', dataset, 'fixed_direct_q4']['mean']
            if gap > TOL:
                rho.append(gains[sim, 'clean', dataset, 4, 'sx2']['mean'] / gap)
        require(f'Across the {len(rho)} defined clean cases, this fraction ranges from {float(min(rho)):.3f} to {float(max(rho)):.3f}, with median {float(statistics.median(rho)):.3f} and mean {float(sum(rho, Fraction()) / len(rho)):.3f}' in text,
                'Recovery fraction prose differs')
        self.checks['manuscript'] = dict(accepted_content_excludes_preexisting_sout=True, sec_iva_compact_words=28,
            primary_noise_scope_static_amplitude_only=True, no_actual_torchonn_runtime_claim_for_resnets=True,
            source_selection_timing_disclosed=True, n1_and_single_checkpoint_sd_limits_disclosed=True,
            q4_counts_and_ranges=metrics, q4_sx2_vs_q5=q5signs,
            clean_recovery_fraction=dict(n=len(rho), minimum=float(min(rho)), maximum=float(max(rho)),
                median=float(statistics.median(rho)), mean=float(sum(rho, Fraction()) / len(rho))),
            q3_and_third_pass_outcomes_checked=True, manuscript_energy_advantage_not_claimed=True)

        declaration = r'\subsection*{Use of AI Tools}'
        author = r'\section*{AUTHOR DECLARATIONS}'
        require(accepted.count(declaration) == 1 and author in accepted and accepted.index(declaration) > accepted.index(author),
                'AI disclosure was not moved to Author Declarations')
        setting = accepted.split(r'\subsection{Setting}', 1)[1].split(r'\subsection{Direct Low-Bit Sensitivity', 1)[0]
        require('OpenAI Codex' not in setting and 'OpenAI ChatGPT' not in setting, 'AI disclosure remains in Sec IV.A')
        ai = accepted.split(declaration, 1)[1].split(r'\subsection*{Author Contributions}', 1)[0]
        for phrase in ('separately implemented reference quantizers', 'clean and unit-gain controls',
                       'recomputation of correct counts and paired', 'authors retain responsibility'):
            require(phrase in ' '.join(ai.split()), f'AI verification disclosure missing: {phrase}')
        response = self.read(HERE / 'manuscript/reviewer_response.txt').decode()
        headings = re.findall(r'^([1-7])\. ', response, flags=re.M)
        require(headings == list('1234567'), 'Reviewer response does not preserve all seven comments in order')
        require('no new fabricated-device demonstration' in response or 'a new fabricated-device demonstration' in response,
                'Reviewer response overstates experimental validation')
        require('replicated entries' in response and 'system cost' in response,
                'Reviewer response does not qualify SDs and the higher-bit alternative')
        for sim, model in itertools.product(('inhouse', 'torchonn'), MODELS):
            key = sim, 'mit_ntt', 'cifar10_' + model
            direct, second, gain = accuracy[key + ('fixed_direct_q4',)], accuracy[key + ('fixed_sx2_q4',)], gains[key + (4, 'sx2')]
            label = 'CIFAR-10 ResNet-' + model.removeprefix('resnet')
            row = (f"{labels[sim]}, {label}: Direct {100*float(direct['mean']):.2f} ± {100*direct['sd']:.2f}%; "
                   f"two-pass {100*float(second['mean']):.2f} ± {100*second['sd']:.2f}%; "
                   f"paired gain {100*float(gain['mean']):+.2f} ± {100*gain['sd']:.2f} percentage points.")
            require(row in response, 'Reviewer-response numerical result differs from exact count statistics')
        self.checks['manuscript']['ai_declaration_moved_and_computational_verification_described'] = True
        self.checks['manuscript']['seven_reviewer_points_retained_in_order'] = True

    def review_variants(self):
        folder = HERE / 'review_versions'
        receipt = self.js(folder / 'provenance.json')
        require(receipt['status'] == 'complete' and receipt['accepted_content_equivalence_passed'] is True,
                'Requested clean/marked manuscript variants are incomplete')
        canonical = self.read(HERE / 'manuscript/main.tex', receipt['canonical_source_sha256']).decode()
        self.pin(HERE / 'build_review_versions.py', receipt['generator_sha256'])
        self.pin(HERE / 'manuscript/generation_provenance.json', receipt['canonical_generation_provenance_sha256'])
        self.pin(HERE / 'build_receipt.json', receipt['canonical_build_receipt_sha256'])
        response = self.read(HERE / 'manuscript/reviewer_response.txt', receipt['reviewer_response_source_sha256']).decode()
        self.pin(BUNDLE / receipt['baseline'], receipt['baseline_sha256'])
        require(isinstance(receipt['dependencies'], dict) and receipt['dependencies'], 'Derivative dependencies are unrecorded')
        self.hash_map(receipt['dependencies'], folder)
        self.hash_map(receipt['dependencies'], HERE / 'manuscript')
        require({b['name'] for b in receipt['builds']} == {'main_clean', 'main_marked', 'reviewer_response_draft'},
                'A requested derivative was not compiled')
        for build in receipt['builds']:
            expected_steps = 3 if build['name'] == 'reviewer_response_draft' else 4
            require(len(build['commands']) == expected_steps and all(c['exit_code'] == 0 for c in build['commands']),
                    'A derivative compile stage did not complete')
        for item in receipt['outputs']:
            self.pin(folder / item['path'], item['sha256'])
        accepted = normalized_body(canonical)
        require(hashlib.sha256(accepted.encode()).hexdigest() == receipt['accepted_content_sha256'],
                'Derivative accepted-content hash differs from independent normalization')
        for name in ('main_clean.tex', 'main_marked.tex'):
            source = self.read(folder / name).decode()
            require(normalized_body(source) == accepted, f'{name} changes accepted scientific content')
        clean = strip_comments(self.read(folder / 'main_clean.tex').decode()).split(r'\begin{document}', 1)[1]
        marked = strip_comments(self.read(folder / 'main_marked.tex').decode()).split(r'\begin{document}', 1)[1]
        snippets = strip_comments(self.read(folder / 'manuscript_changes.tex').decode())
        require(r'\sout{' not in clean and r'\textbf{' not in clean, 'Clean variant retains revision markup')
        require(r'\sout{' in marked and r'\textbf{' in marked and r'\sout{' in snippets and r'\textbf{' in snippets,
                'Requested bold/strikeout proposal markup is missing')
        response_tex = self.read(folder / 'reviewer_response_draft.tex').decode()
        require(response_tex.count(r'\subsection*{') == 8, 'Response TeX headings differ')
        response_body = response_tex.split(r'\subsection*{General response}', 1)[1].split(r'\end{document}', 1)[0]
        response_body = remove_tex_command(response_body, r'subsection\*', True)
        response_body = re.sub(r'\{\\raggedright\s+(Evidence:.*?)\\par\}', r'\1', response_body, flags=re.S)
        decoded = response_body.replace(r'\ensuremath{\pm}', '±')
        for literal, value in [(r'\textbackslash{}', '\\'), (r'\textasciitilde{}', '~'),
                               (r'\textasciicircum{}', '^'), (r'\&', '&'), (r'\%', '%'),
                               (r'\#', '#'), (r'\_', '_'), (r'\$', '$'), (r'\{', '{'), (r'\}', '}')]:
            decoded = decoded.replace(literal, value)
        expected_response = response.split('General response', 1)[1].replace('–', '--').replace('—', '---').replace('−', '-')
        require(' '.join(decoded.split()) == ' '.join(expected_response.split()),
                'Response TeX changes or omits accepted response text')
        self.checks['author_review_variants'] = dict(independent_accepted_content_equivalence=True,
            clean_and_marked_match_canonical=True, bold_and_strikeout_proposals_present=True,
            reviewer_response_tex_matches_canonical_text=True)

    def finish(self, output):
        from package_revision import CRITICAL_SCIENTIFIC_FILES
        require(digest(Path(__file__)) == SOURCE_AT_START, 'Review script changed during execution')
        # Rehash every file actually used, catching a generator/rebuild race.
        for name, expected in self.inputs.items():
            require(digest(BUNDLE / name) == expected, f'Evidence changed while review ran: {name}')
        required = CRITICAL_SCIENTIFIC_FILES | {'exports/table_export_receipt.json',
            'review_versions/provenance.json', 'review_versions/main_clean.tex', 'review_versions/main_marked.tex',
            'review_versions/manuscript_changes.tex', 'review_versions/reviewer_response_draft.tex',
            'manuscript/reviewer_response.txt', 'scheduling/canonical_skip_proofs.json',
            'manuscript/editorial_layout_change_native_tiled_readout.json'}
        reviewed = {name: self.inputs[(HERE / name).relative_to(BUNDLE).as_posix()] for name in required}
        for name in ('manuscript/main.pdf', 'build_receipt.json', 'review_scientific_results.py'):
            reviewed[name] = digest(HERE / name)
        receipt = dict(schema_version=1, status='passed', all_scientific_checks_passed=True,
            reviewed_utc=datetime.now(timezone.utc).isoformat(),
            reviewer_role='AI-assisted scientific consistency review with a separate count/statistics implementation; no inference performed',
            source_sha256=reviewed['manuscript/main.tex'],
            analysis_manifest_sha256=reviewed['analysis/analysis_manifest.json'],
            figure_manifest_sha256=reviewed['manuscript/combined_figure_manifest.json'],
            reviewer_script_sha256=SOURCE_AT_START, reviewed_files=dict(sorted(reviewed.items())),
            input_sha256=dict(sorted(self.inputs.items())), checks=self.checks,
            full_112_condition_study_complete=True, new_conditions=112, resnet_conditions=128,
            primary_conditions=704, predictions_verified=self.prediction_records,
            inference_performed=False, human_author_verification_claimed=False,
            scientific_results_or_watched_sources_modified=False,
            remaining_blocking_findings=[],
            review_limits=['No new fabricated-hardware validation is implied.',
                          'Legacy five-workload prediction audit is reused with hash-pinned complete evidence; raw integer-count statistics are recomputed here.',
                          'Visual legibility and final TeX markup variants require their separate visual/editorial review.'])
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(output)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/workspace/scratch/2aa14655e9ef/resnet_cifar_parallel'))
    parser.add_argument('--out', type=Path, default=HERE / 'scientific_review.json')
    args = parser.parse_args()
    require(args.out.resolve() == (HERE / 'scientific_review.json').resolve(), 'Only the assigned final review receipt may be written')
    audit = Audit()
    protocol = audit.receipts()
    rows, masks = audit.resnet(protocol, args.data)
    accuracy, gains = audit.statistics(audit.legacy() + rows, masks)
    audit.plots_and_tables(accuracy, gains)
    audit.manuscript(accuracy, gains)
    audit.review_variants()
    receipt = audit.finish(args.out)
    print(json.dumps({key: receipt[key] for key in ('status', 'all_scientific_checks_passed', 'new_conditions', 'resnet_conditions', 'primary_conditions')}))


if __name__ == '__main__':
    try:
        main()
    except (ReviewError, OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'Scientific review not passed: {exc}', file=sys.stderr)
        sys.exit(2)
