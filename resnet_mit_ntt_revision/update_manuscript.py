#!/usr/bin/env python3
"""Stage the complete seven-workload manuscript from audited full-test results.

The original author source and all existing scientific inputs are read-only.
No text or numerical findings are published until the 112 new ResNet runs,
16 archived clean runs, primary analysis and generated figures are complete.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import sys

from build_figures import (DATASETS, DATASET_LABEL, ENVIRONMENTS, Estimate,
    FigureData, InputError, LEGACY_DATASETS, RESNET_DATASETS, SIMULATORS,
    load_data, read_json, sha256, tex_estimate)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / 'integrated_revision/manuscript'
OUT = HERE / 'manuscript'
BASE_SHA = 'fb366f6361e05a85c07e3d28bf86f031d498e8c870b3f0706db9ef43cef99ba4'
SIM_NAME = {'inhouse': 'in-house MZI', 'torchonn': 'TorchONN-compatible'}
EPS = 5e-12


def require(condition, message):
    if not condition:
        raise InputError(message)


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def replace_once(text, old, new):
    require(text.count(old) == 1, f'Expected one source anchor, got {text.count(old)}: {old[:90]!r}')
    return text.replace(old, new, 1)


def replace_between(text, start, end, new):
    require(text.count(start) == 1, f'Expected one start anchor: {start!r}')
    begin = text.index(start)
    finish = text.index(end, begin)
    return text[:begin] + new + text[finish:]


def render(template, **values):
    for key, value in values.items():
        template = template.replace('@@' + key + '@@', str(value))
    require(not re.search(r'@@[A-Z0-9_]+@@', template), 'Unresolved manuscript token')
    return template


def pp(value):
    return f'{100 * value:+.2f}'


def signs(values):
    return (sum(x > EPS for x in values), sum(x < -EPS for x in values),
            sum(abs(x) <= EPS for x in values))


def describe(values):
    p, n, z = signs(values)
    return f'{p} positive, {n} negative and {z} zero mean changes, ranging from {pp(min(values))} to {pp(max(values))} percentage points'


def compute_metrics(data):
    a, g = data.accuracy, data.gains
    q4 = {e: [g[s,e,d,4,'sx2'].mean for s in SIMULATORS for d in DATASETS]
          for e in ENVIRONMENTS}
    rho = []
    for s in SIMULATORS:
        for d in DATASETS:
            gap = a[s,'clean',d,'fixed_direct_q5'].mean - a[s,'clean',d,'fixed_direct_q4'].mean
            if gap > EPS:
                rho.append(g[s,'clean',d,4,'sx2'].mean / gap)
    require(rho, 'No clean positive Direct q5-q4 denominator')
    q5contrast = [a[s,e,d,'fixed_sx2_q4'].mean - a[s,e,d,'fixed_direct_q5'].mean
                  for s in SIMULATORS for e in ENVIRONMENTS for d in DATASETS]
    return dict(q4=q4, rho=rho, rho_n=len(rho), rho_median=statistics.median(rho),
                rho_mean=statistics.fmean(rho), q5contrast=q5contrast)


def whole_environment(source, environment, label):
    pattern = r'\\begin\{' + re.escape(environment) + r'\}.*?\\end\{' + re.escape(environment) + r'\}'
    candidates = [x for x in re.findall(pattern, source, re.S) if '\\label{' + label + '}' in x]
    require(len(candidates) == 1, f'Expected one {environment} with label {label}')
    return candidates[0]


def figure_blocks(data):
    path = OUT / 'combined_figure_manifest.json'
    receipt = read_json(path)
    for key, value in {'status':'complete', 'all_conditions_complete':True,
                       'source_conditions':704, 'table_rows':28,
                       'fig2_points_rows':112, 'fig3_points_rows':84,
                       'appendix_q3_points_rows':84}.items():
        require(receipt.get(key) == value, f'Incomplete figure receipt: {key}')
    require(receipt.get('generator_sha256') == sha256(HERE / 'build_figures.py'), 'Stale figure generator')
    require(receipt.get('inputs') == data.input_hashes, 'Figure data do not match audited manuscript data')
    inputs = {path.relative_to(ROOT).as_posix():sha256(path)}
    for item in receipt.get('outputs', []):
        candidate = OUT / item['path']
        require(candidate.resolve().is_relative_to(OUT.resolve()), 'Figure output escaped staged directory')
        require(sha256(candidate) == item['sha256'], f'Stale figure output: {candidate}')
        inputs[candidate.relative_to(ROOT).as_posix()] = item['sha256']
    require(len(receipt.get('outputs', [])) >= 12, 'Incomplete figure output list')
    fragments = (OUT / 'combined_figure_fragments.tex').read_text()
    table = (OUT / 'tables/fixed_adc_noise_table.tex').read_text()
    blocks = {label:whole_environment(fragments, 'figure*', label) for label in
              ('fig:fixed_qw_sensitivity','fig:aligned_recovery','fig:empirical_q3_stress')}
    blocks['tab:fixed_adc_accuracy'] = whole_environment(table, 'table*', 'tab:fixed_adc_accuracy')
    return blocks, inputs


def clipping_diagnostics(analysis):
    legacy = ROOT / 'inhouse_empirical_revision/results'
    manifest = read_json(legacy / 'combined_analysis_manifest.json')
    path = legacy / 'combined_layer_adc_summary.csv'
    require(sha256(path) == manifest['output_sha256'][path.name], 'Stale legacy ADC diagnostics')
    inputs = {path.relative_to(ROOT).as_posix():sha256(path)}
    maximum = {(s,e):0.0 for s in SIMULATORS for e in ENVIRONMENTS}
    for row in read_rows(path):
        if row['environment'] in ENVIRONMENTS and row['mode'] == 'fixed_sx2_q4':
            key = row['simulator'], row['environment']
            maximum[key] = max(maximum[key], float(row['clip_rate']))
    raw = read_rows(analysis / 'resnet_raw_results.csv')
    require(len(raw) == 128, 'Incomplete ResNet clipping cohort')
    for row in raw:
        if row['mode'] != 'fixed_sx2_q4':
            continue
        result = ROOT / row['result_file']
        saved = read_json(result)
        adc_path = result.with_name(result.name.replace('result_', 'adc_stats_', 1))
        require(adc_path != result, 'Unexpected result filename for ADC diagnostics')
        digest = sha256(adc_path)
        if row['evidence_origin'] == 'new_execution':
            require(saved.get('adc_stats_sha256') == digest, 'Changed ResNet ADC statistics')
        inputs[adc_path.relative_to(ROOT).as_posix()] = digest
        for layer, stats in read_json(adc_path).items():
            total, clipped = int(stats['total']), int(stats['clipped'])
            rate = float(stats['clip_rate'])
            require(total > 0 and 0 <= clipped <= total, f'Invalid ADC count in {layer}')
            require(abs(rate - clipped/total) < EPS, f'Invalid ADC fraction in {layer}')
            key = row['simulator'], row['environment']
            maximum[key] = max(maximum[key], rate)
    return maximum, inputs


def stanford_data():
    folder = ROOT / 'inhouse_empirical_revision/results'
    manifest = read_json(folder / 'combined_analysis_manifest.json')
    result, inputs = {}, {}
    for name in ('combined_summary.csv','combined_paired_gains.csv'):
        path = folder / name
        require(sha256(path) == manifest['output_sha256'][name], f'Stale supplementary source: {name}')
        result[name] = [r for r in read_rows(path) if r['environment'] == 'stanford']
        inputs[path.relative_to(ROOT).as_posix()] = sha256(path)
    return result, inputs


def validation_inputs():
    inputs = {}
    for model in ('resnet20','resnet56'):
        path = HERE / f'native/validation_{model}.json'
        receipt = read_json(path)
        require(receipt.get('status') == 'passed' and receipt.get('original_sources_unchanged') is True,
                f'Unverified native clean-prefix receipt: {model}')
        rows = receipt['network']['prefix_cases']
        require({r['condition'] for r in rows} == {'direct_q4','proposed_q4_s2'}, 'Missing native prefix modes')
        require(all(r['test_n'] == 64 and r['archived_max_logit_error'] == 0
                    and r['old_engine_max_error'] == 0 and r['archived_prediction_disagreements'] == 0 for r in rows),
                f'Native prefix is not exactly reproduced: {model}')
        inputs[path.relative_to(ROOT).as_posix()] = sha256(path)
    path = HERE / 'materialized/validation_prefix.json'
    receipt = read_json(path)
    require(receipt.get('status') == 'passed', 'Unverified effective-matrix validation')
    rows = receipt['archived_prefix_checks']
    require({(r['model'],r['condition']) for r in rows} ==
            {(m,c) for m in ('resnet20','resnet56') for c in ('direct_q4','proposed_q4_s2')},
            'Missing effective-matrix prefix modes')
    require(all(r['images'] == 64 and r['max_abs_logit_error'] == 0 and r['prediction_disagreements'] == 0
                for r in rows), 'Effective-matrix prefix is not exactly reproduced')
    inputs[path.relative_to(ROOT).as_posix()] = sha256(path)
    return inputs


def abstract_text(metrics):
    clean, noisy = metrics['q4']['clean'], metrics['q4']['mit_ntt']
    return render(r'''\begin{abstract}
Optical neural networks (ONNs) are attractive for low-power and low-latency
inference, but low-resolution electronic--photonic interfaces can reduce
classification accuracy. This paper presents an MZI-aware precision-recovery
method that keeps the calibrated optical operator fixed and decomposes only
the input or activation vector. The electronic processor forms normalized
block-floating-point residuals, reuses the same optical operator, and aligns
partial outputs from a fixed-range layer-shared ADC before activation.
The evaluation covers seven workloads, including full-network CIFAR-10
ResNet-20/56, through an in-house MZI path and a TorchONN-compatible
effective-matrix path. A second four-bit pass gives @@CLEAN_POS@@ positive mean
gains in 14 clean comparisons, spanning @@CLEAN_MIN@@ to @@CLEAN_MAX@@ percentage
points. Under a static amplitude-error model derived from public MIT/NTT
intensity measurements, @@NOISY_POS@@ of 14 mean gains are positive and the
range is @@NOISY_MIN@@ to @@NOISY_MAX@@ points. Native ResNet inference uses
32-port phase-compiled USV tiles, with the same sampled real gain on both
quadratures before each tile ADC; the effective-matrix path applies gains
before logical output conversion. Three fixed gain realizations are evaluated
without retuning the original clean ADC ranges. This intensity-derived model
does not identify temporal noise, phase drift or absolute insertion loss.
An error budget isolates input-side recovery from static operator and
per-pass readout errors. The method provides a configurable
accuracy--pass-count tradeoff for fixed interfaces; it does not establish
a hardware energy advantage.
\end{abstract}

''', CLEAN_POS=signs(clean)[0], CLEAN_MIN=pp(min(clean)), CLEAN_MAX=pp(max(clean)),
        NOISY_POS=signs(noisy)[0], NOISY_MIN=pp(min(noisy)), NOISY_MAX=pp(max(noisy)))


def settings_text(base):
    legacy_repro = base.split('The reused TorchONN study uses the available archived Windows-prepared',1)[1]
    legacy_repro = 'The reused TorchONN study uses the available archived Windows-prepared' + legacy_repro.split('The empirical sources are applied only to this original five-workload',1)[0]
    return r'''\paragraph{Static amplitude errors derived from public measurements.}
The primary perturbed condition uses the MIT/NTT measurements of
Bandyopadhyay \emph{et al.}~\cite{noise_bandy2024,noise_bandy_data} for all seven
workloads. The MIT/NTT profile was chosen for the primary extension after the
earlier five-workload comparison; this choice and the complete ResNet grid
were fixed before the additional full-test runs. We retain the same 2,500
corrected $6\times6$ basis-response records.
Following the author processing, negative currents are clipped to zero and
each input column is normalized over output ports, yielding $P$. The 15,000
diagonal amplitude-retention values $h=\sqrt{P_{jj}}$ have mean $0.98927$
and population standard deviation $0.01736$. Values are sampled directly
without fitting, centering or renormalization. A sampled real gain is applied
to the analog output before its fixed-range ADC:
\begin{equation}
 \widetilde u_{\ell j}=h_{\ell j}u_{\ell j}.
 \label{eq:empirical_static_gain}
\end{equation}
The gain remains fixed across test examples, spatial positions, input/output
bit widths, residual passes and compared methods. The native complex paths
apply the same gain to both I/Q components. The original five-workload native
path assigns gains to all physical output ports; the native ResNet path
assigns a separate vector to each logical input/output tile pair, including
padded ports, before tilewise conversion. The TorchONN-compatible path
assigns one gain per logical output channel before its ADC. Thus the common
operator is $\operatorname{diag}(h_\ell)W_{\ell,q_w}$ at the logical layer
in the effective-matrix path and at each optical tile in the native ResNet
path. The two readout mappings are distinct; identical physical error strength
between them is not assumed.

The ResNet study uses the declared gain seeds 2026112901, 2026112902 and
2026112903. Per-layer deterministic draws depend on simulator, architecture,
layer and gain seed, but not on interface precision or pass count. The gains
are unity in clean controls. Each ResNet retains its original checkpoint,
six-bit phases or effective weights, digital operations and clean calibration
from the first 2,048 training images. The same frozen ADC ranges are reused
without recalibration for the gain draws or the additional modes.

This diagonal-amplitude proxy does not infer phase, signed coherent leakage,
off-diagonal coupling, total insertion loss or temporal variation from
intensity data. Source cross-port/operator dependence is not reproduced by
marginal gain sampling. The separately archived Stanford complex-output
resampling study is retained for the original five workloads in
Appendix~\ref{app:stanford_sensitivity}; no Stanford ResNet experiment is claimed.

\paragraph{Complete comparisons and uncertainty.}
The primary analysis contains 704 full-test condition records: 576 archived
clean/MIT--NTT records for the original five workloads and 128 ResNet records.
The ResNet total comprises 96 newly executed perturbed conditions
(two architectures, two paths, eight modes and three gain realizations),
16 newly executed clean conditions (Direct three-bit, two-/three-pass
three-bit, and three-pass four-bit for each architecture/path), and 16 reused
clean Direct four-/five-/six-bit and two-pass four-bit conditions. Every
ResNet condition uses all 10,000 official test images. The primary grid is
seven workloads, two simulation paths, two environments and eight modes;
all prespecified outcomes, including negative and zero gains, are retained.
The complete earlier 1,008-record five-workload study remains archived,
including the 432 Stanford conditions outside the primary grid.

Means and sample SDs describe the specified checkpoint/realization
combinations: clean MNIST, Fashion-MNIST, RadChar-Small and each ResNet have
$n=1$; clean HAR/ISOLET have $n=3$. MIT/NTT entries have $n=3$ for a single
checkpoint and $n=9$ for HAR/ISOLET (three checkpoints times three gain
realizations). Gain SDs use matched differences. These are neither confidence
intervals nor nine independently trained networks. No new training,
test-dependent scale adjustment or outcome-based source fitting is performed.
The original five-workload native checkpoints are not replaced by the
separate ResNet USV compilation.

Both added ResNet implementations first reproduce the archived clean
four-bit Direct and two-pass logits exactly on the first 64 test images
of each architecture. Independent references verify gain placement before
ADC rounding/clipping, unit-gain equivalence and gain reuse across modes.
Complete results are accepted only after checking ordered test indices,
labels, predictions, accuracy counts, input/source hashes, frozen calibration,
gain arrays and per-layer conversion/clipping counts.

''' + legacy_repro


def results_text(data, metrics, clips, blocks):
    a, g = data.accuracy, data.gains
    text = r'''\subsection{Direct Low-Bit Sensitivity and Operating-Point Selection}

Figure~\ref{fig:fixed_qw_sensitivity} reports Direct $q=3$--$6$ for all seven
workloads in four simulator/scenario combinations. Rows distinguish the
in-house MZI and TorchONN-compatible effective-matrix paths; columns
distinguish clean and MIT/NTT static amplitude errors. Both CIFAR-10 ResNets
are evaluated in every panel. Native MZI phases and materialized effective
weights retain their respective six-bit settings throughout; these are
simulator-local controls, not matched physical operator precisions.
The fixed four-bit interface is the primary operating point, while the
three-bit results provide a separately displayed stress evaluation.

''' + blocks['fig:fixed_qw_sensitivity'] + r'''

\subsection{Accuracy Recovery with Fixed Interfaces}

Figure~\ref{fig:aligned_recovery} reports paired two-/three-pass gains relative
to Direct $q=4$. Direct $q=6$ minus Direct $q=4$ is a headroom reference,
not a presumed nonnegative upper bound. Table~\ref{tab:fixed_adc_accuracy}
gives all 28 workload/path/environment comparisons, including their
specified replication counts and paired gain SDs.

''' + blocks['fig:aligned_recovery'] + '\n\n' + blocks['tab:fixed_adc_accuracy']
    text += '\n\n' + r'\paragraph{Clean primary comparison.}' + '\n'
    for s in SIMULATORS:
        values = [g[s,'clean',d,4,'sx2'].mean for d in DATASETS]
        text += f'For {SIM_NAME[s]}, the seven two-pass four-bit comparisons give {describe(values)}.\n'
    text += r'''The two-pass mode uses one additional photonic pass. The error-scale
heuristic in Section~\ref{subsec:error_budget} motivates this comparison
but does not predict classification accuracy or select an optimal pass count.

\paragraph{MIT/NTT static-amplitude condition.}
'''
    for s in SIMULATORS:
        values = [g[s,'mit_ntt',d,4,'sx2'].mean for d in DATASETS]
        text += f'For {SIM_NAME[s]}, the seven perturbed comparisons give {describe(values)}.\n'
    for s in SIMULATORS:
        for d in RESNET_DATASETS:
            direct = a[s,'mit_ntt',d,'fixed_direct_q4']
            proposed = a[s,'mit_ntt',d,'fixed_sx2_q4']
            gain = g[s,'mit_ntt',d,4,'sx2']
            text += (f'With {SIM_NAME[s]}, {DATASET_LABEL[d]} changes from '
                     f'{tex_estimate(direct)}\\% to {tex_estimate(proposed)}\\%, '
                     f'a paired mean gain of {tex_estimate(gain, signed=True)} percentage points.\n')
    text += r'''These SDs describe three static gain realizations conditional on one
checkpoint. The gains characterize the specified transfer and fixed ranges;
they do not establish robustness to every physical noise mechanism or a
calibrated reconstruction of the source device.

\paragraph{Additional passes and three-bit stress.}
'''
    for s in SIMULATORS:
        values = [a[s,e,d,'fixed_sx3_q4'].mean - a[s,e,d,'fixed_sx2_q4'].mean
                  for e in ENVIRONMENTS for d in DATASETS]
        p,n,z = signs(values)
        text += f'At $q=4$, adding a third pass changes the {SIM_NAME[s]} mean accuracy upward in {p}, downward in {n}, and by zero in {z} of the 14 environment/workload combinations.\n'
    text += r'Appendix Figure~\ref{fig:empirical_q3_stress} reports every declared $q=3$ comparison.' + '\n'
    for s in SIMULATORS:
        for passes in (2,3):
            values = [g[s,e,d,3,f'sx{passes}'].mean for e in ENVIRONMENTS for d in DATASETS]
            text += f'Across the 14 {SIM_NAME[s]} stress combinations, {passes} passes give {describe(values)}.\n'
    p,n,z = signs(metrics['q5contrast'])
    text += render(r'''
\paragraph{Higher-bit Direct reference.}
Two-pass $q=4$ is below Direct $q=5$ in @@BELOW@@ of the 28 mean comparisons,
above it in @@ABOVE@@, and equal in @@ZERO@@. This is an observed ordering,
not a theoretical guarantee across error regimes.
For clean comparisons with positive Direct four-to-five-bit gaps, define
$\rho_5=(A_{4,2}-A_{4,1})/(A_{5,1}-A_{4,1})$.
Across the @@RHO_N@@ defined clean cases, this fraction ranges from @@RHO_MIN@@
to @@RHO_MAX@@, with median @@RHO_MEDIAN@@ and mean @@RHO_MEAN@@.
The fraction is not clipped to $[0,1]$. A second input pass and a finer ADC
grid change different error terms. Direct $q=5$ remains an available
alternative when its rate and system cost are acceptable; the method
targets hardware already constrained to four-bit interfaces and claims
no total-system energy dominance.

\paragraph{Clipping diagnostics.}
''', BELOW=n, ABOVE=p, ZERO=z, RHO_N=metrics['rho_n'],
        RHO_MIN=f"{min(metrics['rho']):.3f}", RHO_MAX=f"{max(metrics['rho']):.3f}",
        RHO_MEDIAN=f"{metrics['rho_median']:.3f}", RHO_MEAN=f"{metrics['rho_mean']:.3f}")
    for s in SIMULATORS:
        text += (f'The largest per-layer $q=4,s_x=2$ clipping fractions across all seven '
                 f'workloads in {SIM_NAME[s]} are {100*clips[s,"clean"]:.3f}\\% and '
                 f'{100*clips[s,"mit_ntt"]:.3f}\\% for clean and MIT/NTT conditions, respectively.\n')
    text += r'''These rates include all prescribed realizations and use each path's actual
conversion accounting; the native ResNet counts include both quadratures
and padded tile ports.

'''
    return text


def stanford_supplement(base, rows):
    old_method = base.split('For the Stanford experiment of Pai',1)[1].split('For the MIT/NTT measurements of Bandyopadhyay',1)[0]
    old_method = 'For the Stanford experiment of Pai' + old_method
    accuracy = {(r['simulator'],r['dataset'],r['mode']):r for r in rows['combined_summary.csv']}
    gains = {(r['simulator'],r['dataset'],int(r['q']),r['gain_mode']):r for r in rows['combined_paired_gains.csv']}
    require(len(accuracy) == 80 and len(gains) == 60, 'Incomplete archived Stanford summaries')

    def estimate_row(row, is_gain=False):
        return Estimate(float(row['mean_gain' if is_gain else 'mean_accuracy']),
                        float(row['std_gain' if is_gain else 'std_accuracy']),
                        int(row['n_replicates']), int(row['checkpoint_n']),
                        int(row['perturbation_realizations_per_checkpoint']))

    text = r'''\section{Archived Stanford Output-Error Sensitivity}
\label{app:stanford_sensitivity}

The earlier five-workload study also contains 432 complete Stanford-profile
conditions: two simulators, nine checkpoints per simulator, eight modes and
three error realizations. They remain archived and are summarized here to
retain the independently evaluated counterexamples. These conditions are
supplementary to the clean/MIT--NTT primary grid; no Stanford ResNet
experiment was performed. The source and transfer assumptions are as follows.

''' + old_method + r'''
\begin{table*}[!t]
 \centering
 \caption{Archived Stanford sensitivity for the original five workloads.
 Accuracy is in percent and paired gain is in percentage points; values are
 means $\pm$ sample SD. $n=3$ denotes one checkpoint with three error draws,
 and $n=9$ denotes three checkpoints with three draws each. These results
 were not recomputed or selected based on the new ResNet outcomes.}
 \label{tab:stanford_supplement}
 \footnotesize
 \begin{tabular}{llrccc}
 \hline
 Path & Workload & $n$ & Direct $q=4$ & Two-pass $q=4$ & Paired gain \\
 \hline
'''
    for s in SIMULATORS:
        for d in LEGACY_DATASETS:
            v = estimate_row(accuracy[s,d,'fixed_direct_q4'])
            w = estimate_row(accuracy[s,d,'fixed_sx2_q4'])
            g = estimate_row(gains[s,d,4,'sx2'], True)
            text += f' {SIM_NAME[s]} & {DATASET_LABEL[d]} & {v.n} & {tex_estimate(v)} & {tex_estimate(w)} & {tex_estimate(g, signed=True)} ' + r'\\' + '\n'
    text += r''' \hline
 \end{tabular}
\end{table*}

'''
    for s in SIMULATORS:
        values = [float(gains[s,d,4,'sx2']['mean_gain']) for d in LEGACY_DATASETS]
        text += f'The archived {SIM_NAME[s]} four-bit two-pass results give {describe(values)}.\n'
    text += r'''These outcomes show that extra passes need not improve accuracy under
biased output-error resampling. The complete archived Direct three-/four-/
five-/six-bit and two-/three-pass three-/four-bit results remain in the
reproducibility bundle, including every negative and zero mean change.

'''
    return text


def update_text(base, data, metrics, clips, blocks, stanford):
    text = replace_between(base, r'\begin{abstract}', r'\pacs{}', abstract_text(metrics))
    text = replace_once(text,
        'across five applications in a materialized TorchONN path and the original\nin-house complex model. The complete clean comparison has 10 positive\nworkload means out of ten; all six simulator/error-scenario combinations\nare reported with paired uncertainty and negative outcomes retained.',
        'across seven workloads in a TorchONN-compatible effective-matrix path\nand an in-house MZI path. The complete clean/MIT--NTT primary grid\ncontains 28 paired workload/path/environment comparisons, with all\nnegative and zero outcomes retained and uncertainty defined by the\nspecified checkpoint and static-gain realizations.')
    text = replace_once(text,
        'explicit compilation, calibration and reconstruction gates. The empirical\nStanford/MIT--NTT transfers remain confined to the original five workloads.',
        'explicit compilation, calibration and reconstruction gates. Both paths\ninclude three static amplitude-error realizations derived from MIT/NTT\nmeasurements, with the original clean ADC ranges frozen across all modes.')
    text = replace_once(text,
        'bits,} and explains why the two-pass mode remains below Direct five-bit\ninference.',
        'bits,} and explains why an additional input pass need not match\nDirect five-bit inference.')
    text = replace_once(text,
        'the original five workloads under clean and empirical scenarios, followed\nby separate materialized and phase-compiled CIFAR-10 ResNet studies.',
        'seven workloads under clean and MIT/NTT static-error conditions,\nfollowed by the materialized and phase-compiled CIFAR-10 ResNet mappings\nand their original clean diagnostic controls.')
    text = replace_once(text, r'\subsection{Setting}', r'''\subsection{Setting}

The primary evaluation includes MNIST, Fashion-MNIST, RadChar-Small,
UCI HAR, ISOLET, and CIFAR-10 ResNet-20/56 in two simulation paths.
Table~\ref{tab:evaluation_platforms} specifies the original five-workload
models. The two distinct full-network ResNet mappings are specified in
Sections~\ref{subsec:resnet_extension} and~\ref{subsec:resnet_inhouse}.''')
    text = replace_once(text,
        r'  \caption{Evaluation platforms and aligned application paths.}',
        r'  \caption{Evaluation platforms and aligned paths for the original five workloads.}')
    text = replace_once(text,
        'The two simulators serve complementary purposes. TorchONN~\\cite{TorchONN} provides',
        'In the original five-workload cohort, the two simulators serve complementary\npurposes. TorchONN~\\cite{TorchONN} provides')
    text = replace_between(text,
        r'\textbf{The two original five-workload models also differ in capacity,',
        r'MNIST~\cite{MNIST}, Fashion-MNIST',
        '''The original in-house network uses bias-free partial-unitary layers and
32-mode hidden representations. This compact model tests complex-field
propagation and optical-power readout; the ResNet evaluations below cover
larger networks.

''')
    text = replace_between(text, r'\paragraph{Sensitivity models derived from public measurements.}',
                           'OpenAI Codex (GPT-5.5', settings_text(base))
    text = replace_between(text, r'\subsection{Direct Low-Bit Sensitivity and Operating-Point Selection}',
                           r'\FloatBarrier', results_text(data, metrics, clips, blocks))
    text = replace_once(text,
        'Direct inference uses $s_x=1$ and the proposed mode uses $s_x=2$.',
        'Direct inference uses $s_x=1$; the primary recovery mode uses $s_x=2$,\nwith $s_x=3$ included as an additional-pass comparison.')
    text = replace_once(text,
        r'  \caption{CIFAR-10 top-1 test accuracy (\%) on all 10,000 test images.',
        r'  \caption{Clean CIFAR-10 mapping controls: top-1 test accuracy (\%) on all 10,000 test images.')
    text = replace_once(text,
        r'  \caption{CIFAR-10 accuracy of the deeper-network extension, with',
        r'  \caption{Clean CIFAR-10 mapping controls of the deeper-network extension, with')
    text = replace_once(text,
        r'Fig.~\ref{fig:cifar10_resnet_extension} report the six evaluated conditions.',
        r'''Fig.~\ref{fig:cifar10_resnet_extension} retain the six original clean
mapping controls, including FP32 and weight-only references. The complete
clean/MIT--NTT grid, including the new three-bit and third-pass modes, is
reported in Figs.~\ref{fig:fixed_qw_sensitivity}--\ref{fig:aligned_recovery}
and Table~\ref{tab:fixed_adc_accuracy}, with the three-bit recovery results
in Appendix Figure~\ref{fig:empirical_q3_stress}.''')
    text = replace_once(text,
        'The experiments in this subsection extend the materialized effective-matrix\nevidence to deeper convolutional and residual computation.',
        r'''For the MIT/NTT condition, each logical output channel has one fixed real
amplitude gain applied before the layer ADC. A convolution channel reuses
its gain at every spatial position and every residual pass. The unchanged
clean range is used for all three gain realizations.

The experiments in this subsection extend the materialized effective-matrix
evidence to deeper convolutional and residual computation.''')
    text = replace_once(text,
        'converted and counted, including padded ports. Conversion\nprecedes both gain restoration and summation across column tiles:',
        'converted and counted, including padded ports. The measurement-derived\namplitude gain acts before conversion; digital tile-gain and BFP scale\nrestoration and summation across column tiles follow conversion:')
    text = replace_once(text,
        r' Q_q\!\left(C_{\ell,rc}^{(p_\phi)}m_{\ell,c}^{(i)};',
        r' Q_q\!\left(D_{\ell,rc}C_{\ell,rc}^{(p_\phi)}m_{\ell,c}^{(i)};')
    text = replace_once(text,
        r'''\begin{equation}
 \widehat{y}_{\ell,r}=b_{\ell,r}+\operatorname{Re}\!\left[
 \sum_{i=0}^{s_x-1}\sum_c
 \alpha_{\ell}^{(i)}g_{\ell,rc}
 Q_q\!\left(D_{\ell,rc}C_{\ell,rc}^{(p_\phi)}m_{\ell,c}^{(i)};
 A_{\ell}^{(p_\phi)}\right)\right],
 \label{eq:native_tiled_readout}
\end{equation}''',
        r'''\begin{equation}
 \begin{aligned}
 \widehat{y}_{\ell,r}
 &=b_{\ell,r}+\operatorname{Re}\!\Biggl[
 \sum_{i=0}^{s_x-1}\sum_c
 \alpha_{\ell}^{(i)}g_{\ell,rc} \\
 &\qquad {}\times
 Q_q\!\Bigl(D_{\ell,rc}C_{\ell,rc}^{(p_\phi)}m_{\ell,c}^{(i)};
 A_{\ell}^{(p_\phi)}\Bigr)\Biggr],
 \end{aligned}
 \label{eq:native_tiled_readout}
\end{equation}''')
    text = replace_once(text,
        'optical cascade and $Q_q$ acts on the two quadratures separately.',
        r'''optical cascade and $Q_q$ acts on the two quadratures separately.
Here $D_{\ell,rc}$ is the identity for clean controls and phase-12 diagnostics;
in the MIT/NTT phase-6 study it is a fixed real diagonal matrix of sampled
amplitude gains $h$. The same diagonal applies to both quadratures and is
distinct from the digitally restored singular-value scale $g_{\ell,rc}$.''')
    text = replace_once(text,
        'of all pre-ADC tile outputs, both quadratures, all padded ports,\nall spatial positions, and both passes, before either gain is\nrestored.',
        'of all clean pre-ADC tile outputs, both quadratures, all padded ports,\nall spatial positions, and both passes, before digital tile-gain and\nBFP scale restoration.')
    text = replace_once(text,
        '\\paragraph{Full-test results and interpretation.}\nTable~\\ref{tab:inhouse_resnet_full} reports all ten predeclared\nconditions on the same complete 10,000-image test set for each\narchitecture. Figure~\\ref{fig:inhouse_resnet_primary} presents\nthe seven primary conditions.',
        r'''\paragraph{Static amplitude errors and clean mapping controls.}
The MIT/NTT extension assigns a fixed gain to every layer/input-tile/
output-tile/physical-port tuple, including zero-padded ports. The gains
multiply the complex cascade output immediately before each tile ADC,
remain fixed across inputs, spatial patches, bit widths and residual
passes, and are not absorbed into a new calibration. The primary
phase-6 clean/MIT--NTT results appear in
Figs.~\ref{fig:fixed_qw_sensitivity}--\ref{fig:aligned_recovery} and
Table~\ref{tab:fixed_adc_accuracy}.

Table~\ref{tab:inhouse_resnet_full} retains all ten original clean
mapping controls on the complete 10,000-image test set for each
architecture. Figure~\ref{fig:inhouse_resnet_primary} presents
the seven original clean controls without phase-12 diagnostics.''')
    text = replace_once(text,
        ' \\caption{Full-test CIFAR-10 accuracy (\\%) for the native MZI\n USV tile extension.',
        ' \\caption{Clean full-test CIFAR-10 mapping controls (\\%) for the native MZI\n USV tile extension.')
    text = replace_once(text,
        ' \\caption{Seven primary full-test conditions for the native\n phase-compiled tile extension.',
        ' \\caption{Seven original clean full-test mapping controls for the native\n phase-compiled tile extension.')
    text = replace_once(text,
        'propagation loss, detector/receiver noise, thermal drift, and\nlaser-power effects are not included.',
        'absolute propagation loss, detector/receiver noise, thermal drift,\nand laser-power fluctuations are not identified by the static amplitude proxy.')
    text = replace_once(text,
        'The empirical Stanford and MIT/NTT transfers are confined to the original\nfive-workload experiment above; neither ResNet extension applies them.',
        r'''The original FP32, phase-only and phase-12 controls remain clean.
The new MIT/NTT conditions extend the primary six-bit-phase evaluation
to static amplitude errors; the supplementary Stanford transfer remains
confined to the original five workloads.''')
    return update_discussion(text, base, data, metrics, blocks, stanford)


def update_discussion(text, base, data, metrics, blocks, stanford):
    text = replace_once(text,
        'We therefore claim no energy advantage: Direct $q=5$ is\npreferable whenever it is available at the same rate, and the two-pass mode\nis a run-time option for hardware whose interface resolution is already\nfixed at four bits.',
        'We therefore claim no energy advantage. Direct $q=5$ provides higher\naccuracy in the reported four-bit two-pass comparisons; whether it can be\nused depends on the available interface, operating rate and system cost.\nThe two-pass mode is a run-time option for hardware whose interface\nresolution is already fixed at four bits.')
    text = replace_once(text,
        'The revised fixed-range evaluation additionally includes the Stanford\noutput-error-resampling and MIT/NTT static-gain sensitivity scenarios of\nSection~\\ref{sec:eval}.  The static-gain scenario retains the common operator\n$\\operatorname{diag}(g)W_{q_w}$ across passes.  The Stanford pool has a',
        r'''The primary fixed-range evaluation includes the MIT/NTT static-gain
sensitivity scenario for all seven workloads (Section~\ref{sec:eval}).
It retains a common perturbed operator across passes: a diagonal gain
composed with each logical effective matrix, or with each native ResNet
optical tile before its ADC. The separately archived Stanford sensitivity
in Appendix~\ref{app:stanford_sensitivity} concerns the original five
workloads. The Stanford pool has a''')
    text = replace_once(text, 'The observed negative four-bit cases make this limitation explicit.',
        'The supplementary Stanford negative four-bit cases make this limitation explicit.')
    text = replace_once(text,
        'by workload, and the measurement-informed scenarios include negative\nsecond-pass gains.',
        'by workload, and the supplementary Stanford sensitivity includes negative\nsecond-pass gains.')
    text = replace_once(text,
        'bound.  The 10 clean comparisons with positive denominators have median\n$0.481$ and mean $0.553$.',
        f"bound. The {metrics['rho_n']} clean comparisons with positive denominators have median\n${metrics['rho_median']:.3f}$ and mean ${metrics['rho_mean']:.3f}$.")
    text = replace_once(text, 'The negative Stanford cases illustrate this distinction.',
        'The supplementary negative Stanford cases illustrate this distinction.')
    text = replace_once(text,
        'The Stanford and MIT/NTT empirical scenarios are applied only to the original\nfive workloads, not to either ResNet study. Their normalizations remove\nabsolute loss/common-gain information; the Stanford resampling independence\nis assumed, and intensity-only MIT/NTT data do not reconstruct phase or\noff-diagonal coherent error.',
        r'''The primary MIT/NTT condition covers all seven workloads in both paths.
Its normalization removes absolute loss/common-gain information; the
intensity-only data do not reconstruct phase or off-diagonal coherent error.
Static gain sampling is a sensitivity transfer, not a temporal noise model.
The logical effective-matrix and native tile mappings use different numbers
and locations of gain factors, so their physical error strengths are not
matched by using the same marginal source distribution. The supplementary
Stanford resampling remains confined to the original five workloads and
assumes independence not identified by the measurements.''')
    text = replace_once(text,
        'mapping and calibration. The phase-12 diagnostic uses its own frozen',
        'mapping and calibration. The MIT/NTT ResNet sample SDs instead describe\nthree static gain realizations at that single checkpoint; they are not\ntraining-seed or test-image confidence intervals. The phase-12 diagnostic uses its own frozen')
    conclusion = render(r'''The primary evaluation covers 704 full-test condition records across two
simulation paths, seven workloads and clean/MIT--NTT static-error conditions.
The clean four-bit two-pass comparison has @@CLEAN_POS@@ positive mean gains
out of 14; the MIT/NTT comparison has @@MIT_POS@@ out of 14. All outcomes are
reported with the specified checkpoint/realization replication and matched
gain SDs. Three-bit and third-pass conditions are retained as declared
comparisons, without an assumption that more passes always improve accuracy.

The deeper-network evaluation includes every convolution, learned shortcut
projection and classifier of pretrained CIFAR-10 ResNet-20/56 on the full
10,000-image test set, without further training. Its 128 primary conditions
include 96 new static-error runs, 16 new clean runs and 16 reused clean runs.
The same checkpoint and frozen clean ADC ranges are used across compared
modes. The native extension evaluates phase-compiled 32-port USV tiles;
the effective-matrix path uses logical layer readout. Original FP32 and
phase-12 controls remain separately identified clean mapping diagnostics.
The archived 1,008-condition five-workload study, including its Stanford
counterexamples, is preserved. These simulations establish sensitivity to
the stated error transfers, not fabricated-device performance or universal
robustness to analog nonidealities.

''', CLEAN_POS=signs(metrics['q4']['clean'])[0], MIT_POS=signs(metrics['q4']['mit_ntt'])[0])
    text = replace_between(text, 'The complete original-cohort evaluation covers 1,008 condition records',
                           'The contribution is a configurable accuracy--pass-count tradeoff', conclusion)
    text = replace_once(text,
        'The prespecified three-bit experiment retains all five workloads and six\nsimulator/scenario combinations.',
        'The declared three-bit experiment includes all seven workloads and four\nprimary simulator/scenario combinations.')
    old_q3 = whole_environment(text, 'figure*', 'fig:empirical_q3_stress')
    text = replace_once(text, old_q3, blocks['fig:empirical_q3_stress'])
    text = replace_once(text, r'\begin{acknowledgments}',
                        stanford_supplement(base, stanford) + r'\begin{acknowledgments}')
    text = replace_once(text,
        'full-test conditions, respectively. Data acquisition and preprocessing\ninstructions identify the public benchmark sources.',
        r'''original clean full-test conditions, respectively. The added MIT/NTT
ResNet bundle contains 128 primary condition records: 112 newly executed
full-test conditions and 16 hash-pinned archived clean controls. It combines
these with 576 archived five-workload clean/MIT--NTT conditions for the
704-record primary grid, while preserving the 432 Stanford conditions
separately. The bundle records actual fixed gain draws, pre-ADC placement,
per-image predictions/logits, per-layer clipping, complete-condition gates
and analysis-to-figure hashes. Data acquisition and preprocessing
instructions identify the public benchmark sources.''')
    # Reviewer 7 requests that the AI-use disclosure leave the evaluation
    # setting. This is an editorial move; all numerical inputs stay frozen.
    text = replace_between(text, 'OpenAI Codex (GPT-5.5',
        r'\subsection{Direct Low-Bit Sensitivity and Operating-Point Selection}', '')
    ai_declaration = r'''\subsection*{Use of AI Tools}

OpenAI Codex and ChatGPT (GPT-5.5, accessed May--August 2026) assisted with
code implementation and debugging, portions of simulation execution and
result aggregation, and manuscript drafting and restructuring. Additional
revision implementation and manuscript integration were assisted by OpenAI
ChatGPT/Codex in November 2026. AI outputs were treated as suggestions; the
authors retain responsibility for the manuscript and results.

Numerical verification uses separately implemented reference quantizers
and propagation checks, clean and unit-gain controls, reconstruction of
the fixed gain draws, and recomputation of correct counts and paired
statistics from stored per-image predictions. Input, calibration, source
and output hashes link the reported results to the supplied records.
These computational checks are documented in the reproducibility bundle.

'''
    text = replace_once(text, r'\subsection*{Author Contributions}',
        ai_declaration + r'\subsection*{Author Contributions}')
    return text


def response_text(data, metrics):
    text = '''REVIEWER RESPONSE DRAFT — verified completed study

General response

We thank the editor and reviewer for the careful assessment. We have revised
the related-work discussion and scope of the contribution, extended the
evaluation to full-network CIFAR-10 ResNet-20/56 with measurement-informed
static amplitude errors, and clarified the accuracy–pass-count tradeoff and
limitations. Figures 2 and 3 and Table II have been updated. Our responses
to the seven comments follow in their original order.

1. Prior work, novelty, Xiao et al., and our Ozaki-based studies

Response: Section II now distinguishes scaling and numerical representation
(including ABFP and AIHWKit), operand slicing and digital recombination
(including hybrid optical matrix multiplication and LightMat-HP), and
hardware iterative recovery by Xiao et al. We also distinguish our earlier
Ozaki-based operand decomposition and analog-error studies. Input
decomposition and the common-operator identity are established ideas. The
contribution here is their formulation and evaluation under the joint
constraints of an unchanged MZI operator, residual-dependent power-of-two
input scaling, and a training-calibrated ADC range fixed across passes.
The revision identifies what is inherited and what is specific to this
setting; it does not claim experimental superiority over those earlier
methods or a new fabricated-device demonstration.

2. Modest gains, extra passes, and system-level energy/latency/throughput

Response: We agree that the second pass has a real cost. Section V.A now
states that, relative to Direct q=4 on the same time-multiplexed core,
two passes double converter operations and optical-core occupancy and halve
core-limited throughput. We provide a conditional symbol-time estimate and
a normalized energy model, with their scheduling and component assumptions
stated explicitly; these are not measured end-to-end hardware results.
Direct q=5 provides higher accuracy in the reported q4/two-pass comparisons;
whether it can be used depends on the available interface, operating rate
and system cost.
The method is therefore positioned as a selectable accuracy–pass-count
tradeoff on hardware whose interface is fixed at four bits, without a claim
of energy advantage. The added ResNet and static-error evaluations expand
the accuracy evidence while preserving this limitation.

3. The evaluations are quite simple. MNIST, Fashion-MNIST, etc. are
small network-based tasks. Prior photonic systems have demonstrated ResNet,
BERT, CIFAR10. As this is simulation only, is there a limitation on running
this on more meaningful benchmarks?

Response: We have extended the evaluation to pretrained CIFAR-10 ResNet-20
and ResNet-56, including every convolution, learned shortcut and classifier,
on all 10,000 test images. Both the native phase-compiled MZI tile path and
the TorchONN-compatible effective-matrix path now cover clean and MIT/NTT
static amplitude-error conditions, Direct q=3–6, and two/three passes at
q=3/4, with the original checkpoints and frozen training-calibrated ADC
ranges. Figures 2 and 3, Table II and the three-bit appendix include both
ResNets throughout. Input decomposition has no restriction to shallow
networks; the mapping, limitations and original clean FP32/phase-12 controls
are documented in the two ResNet subsections. BERT and ImageNet-scale
experiments remain outside the present evaluation.

4. Accuracy with six-bit interfaces achieves only 83.57% on MNIST.
Network expressivity and architecture may be more limiting than interface
precision here.

Response: The original in-house network is a deliberately compact model
with 32-mode hidden layers, no bias, and partial-unitary operators without a
singular-value stage. The real-valued TorchONN model has a 256-unit hidden
layer and general effective weight matrices. We briefly clarify the scope
of the compact model in Sec. IV.A and add CIFAR-10 ResNet-20/56 evaluations
to assess larger networks. Precision recovery is assessed through paired
comparisons within each fixed model; we do not attribute the entire MNIST
accuracy gap to interface quantization or interpret absolute differences
between these architectures as precision-recovery gains.

5. The experiments are noise-free apart from quantization. They omit
detector/shot noise, insertion loss, thermal drift, phase instability,
crosstalk, and laser fluctuations, etc.

Response: We added a measurement-informed static amplitude-error evaluation
using the public MIT/NTT corrected intensity measurements across all seven
workloads and both simulation paths. For ResNet-20/56, three fixed gain
realizations are applied before each ADC and shared across inputs, interface
precisions and residual passes; the native path applies the same real gain
to both I/Q components of every tile port. The original clean ADC ranges
are retained without retuning. Figures 2 and 3 and Table II report the
matched primary comparisons, with sample SDs for replicated entries. We explicitly distinguish this
intensity-derived static-error proxy from a temporal noise model: it does
not separately identify shot noise, absolute insertion loss, phase drift,
crosstalk or laser fluctuations. These limits are now stated in the methods
and discussion, so we do not claim comprehensive device-level validation.
The earlier Stanford resampling study and its negative cases are retained
as supplementary evidence for the original five workloads.

6. The fixed perturbed-operator benefit follows from linearity; why MZI?

Response: We agree and now state this explicitly in Sections II and V.
The common-operator factorization is not unique to MZI meshes and does not
cancel a fixed operator error. Its architectural relevance is that an MZI
matrix is encoded jointly by many coupled phase settings; changing a
weight slice can require a different decomposition, programming and
calibration. Input-only slicing reuses that configured mesh across the
residual passes. This is an MZI-specific motivation for an otherwise
general linearity argument. Stationarity is assumed over the pass sequence;
drift, nonlinear effects, and programming between different ResNet tiles
are not eliminated by it.

7. Move the AI-use statement and clarify independent verification

Response: The AI-use statement has been moved from Sec. IV.A to a dedicated
Use of AI Tools subsection under Author Declarations. It identifies the
assistance with code, execution, aggregation and writing. We also describe
the computational verification: separately implemented reference checks,
clean/unit-gain controls, reconstruction of gain draws, and independent
recomputation of correct counts and paired statistics from saved predictions.
The supplied records link inputs, calibration, code and outputs by hashes.
These checks verify the numerical workflow; they are not an independent
experimental replication. The authors retain responsibility for the work.

Actual MIT/NTT four-bit ResNet results (mean ± sample SD over three static
gain realizations; paired gain uses matched differences):
'''
    for s in SIMULATORS:
        for d in RESNET_DATASETS:
            direct = data.accuracy[s,'mit_ntt',d,'fixed_direct_q4']
            proposed = data.accuracy[s,'mit_ntt',d,'fixed_sx2_q4']
            gain = data.gains[s,'mit_ntt',d,4,'sx2']
            text += (f"{SIM_NAME[s]}, {DATASET_LABEL[d]}: Direct {100*direct.mean:.2f} ± {100*direct.sd:.2f}%; "
                     f"two-pass {100*proposed.mean:.2f} ± {100*proposed.sd:.2f}%; "
                     f"paired gain {pp(gain.mean)} ± {100*gain.sd:.2f} percentage points.\n")
    text += '\nEvidence: analysis/analysis_manifest.json; analysis/combined_primary_summary.csv; analysis/combined_primary_paired_gains.csv.\n'
    return text


def japanese_text(data, metrics):
    text = '''追加実験の完了と原稿更新

ResNet-20/56 の不足条件を、in-house MZI と TorchONN-compatible の両経路で実行しました。
追加分は MIT/NTT 静的振幅誤差 96 条件と clean 16 条件です。既存 clean 16 条件と合わせた
ResNet 128 条件はすべて CIFAR-10 テスト 10,000 枚を対象としています。

Fig. 2、Fig. 3、Table II の主評価は 7 ワークロード × 2 経路 × clean/MIT–NTT に統一しました。
Direct q=3–6 と q=3/4 の 2・3 パスを掲載し、元のチェックポイントと clean 校正 ADC 範囲を再利用しています。

MIT/NTT 条件の q=4 結果（平均、標本 SD；改善量の SD は同じ実現間の対応差）：
'''
    for s in SIMULATORS:
        for d in RESNET_DATASETS:
            direct = data.accuracy[s,'mit_ntt',d,'fixed_direct_q4']
            proposed = data.accuracy[s,'mit_ntt',d,'fixed_sx2_q4']
            gain = data.gains[s,'mit_ntt',d,4,'sx2']
            text += (f'{SIM_NAME[s]} / {DATASET_LABEL[d]}: '
                     f'{100*direct.mean:.2f}±{100*direct.sd:.2f}% → '
                     f'{100*proposed.mean:.2f}±{100*proposed.sd:.2f}%；'
                     f'改善 {pp(gain.mean)}±{100*gain.sd:.2f} ポイント。\n')
    p,n,z = signs(metrics['q5contrast'])
    text += (f'\n全 28 比較における q4・2 パス対 Direct q5 は、下回る {n}、上回る {p}、同値 {z} です。\n'
             'この手法は固定された低ビット入出力でパス数と精度を交換するもので、エネルギー優位を示す結果ではありません。\n\n'
             'ノイズという呼び方には注意が必要です。今回は強度測定から得た静的な振幅誤差モデルであり、'
             '時間変動ノイズ、ショットノイズ、位相ドリフト、絶対挿入損失を個別に再現した実験ではありません。'
             'Stanford は従来 5 ワークロードの補足評価として保存し、ResNet で評価したとは書いていません。\n\n'
             '根拠：analysis/analysis_manifest.json、combined_primary_summary.csv、combined_primary_paired_gains.csv。\n')
    return text


def validate_text(text):
    require(not re.search(r'@@[A-Z0-9_]+@@', text), 'Unresolved output token')
    for phrase in (
        'These ResNet studies do not include',
        'neither ResNet extension applies them',
        'Neither CIFAR-10 ResNet study below includes',
        'measurement-informed perturbation conditions have not been evaluated',
        'The 10 clean comparisons',
        'all five workloads and six',
        'the same six simulator/scenario',
    ):
        require(phrase not in text, f'Obsolete scope statement: {phrase}')
    labels = re.findall(r'\\label\{([^}]+)\}', text)
    require(len(labels) == len(set(labels)), 'Duplicate TeX labels')
    refs = set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', text))
    require(not refs-set(labels), f'Unresolved TeX references: {sorted(refs-set(labels))}')
    require(text.count(r'\begin{document}') == text.count(r'\end{document}') == 1, 'Malformed document boundaries')


def copy_dependencies():
    outputs = []
    for source in BASE.iterdir():
        if source.suffix in ('.bib','.sty','.cls','.bst','.rtx') or source.name in ('build_portable.sh','build_manuscript.sh'):
            target = OUT / source.name
            shutil.copy2(source, target)
            outputs.append(target)
    excluded = {'fig/sensitivity/fixed_adc_direct_sensitivity.pdf',
                'fig/sensitivity/fixed_adc_direct_sensitivity.png',
                'fig/recovery/fixed_adc_five_app_recovery.pdf',
                'fig/recovery/fixed_adc_five_app_recovery.png',
                'fig/recovery/fixed_adc_q3_stress_recovery.pdf',
                'fig/recovery/fixed_adc_q3_stress_recovery.png'}
    for source in sorted((BASE / 'fig').rglob('*')):
        if source.is_file() and source.suffix.lower() in ('.pdf','.png','.jpg','.jpeg','.eps'):
            relative = source.relative_to(BASE)
            if relative.as_posix() in excluded:
                continue
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            outputs.append(target)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, default=HERE / 'analysis')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        require(sha256(BASE / 'main.tex') == BASE_SHA, 'Author source changed; review source anchors before integrating')
        snapshot = OUT / 'source_snapshot/main_before_resnet_mit_ntt.tex'
        require(sha256(snapshot) == BASE_SHA, 'Missing or changed immutable author-source snapshot')
        data = load_data(args.analysis)
        blocks, figure_inputs = figure_blocks(data)
        clips, clip_inputs = clipping_diagnostics(args.analysis)
        stanford, stanford_inputs = stanford_data()
        validation_hashes = validation_inputs()
        metrics = compute_metrics(data)
        base = (BASE / 'main.tex').read_text(encoding='utf-8')
        text = update_text(base, data, metrics, clips, blocks, stanford)
        validate_text(text)
        if args.validate_only:
            print(json.dumps(dict(status='passed', primary_conditions=704,
                manuscript_characters=len(text), outputs_written=False)))
            return 0
        OUT.mkdir(parents=True, exist_ok=True)
        outputs = copy_dependencies()
        content = {
            'main.tex':text,
            'reviewer_response.txt':response_text(data, metrics),
            'summary_ja.txt':japanese_text(data, metrics),
            'main_resnet_mit_ntt.patch':''.join(difflib.unified_diff(base.splitlines(True),
                text.splitlines(True), fromfile='author_source/main.tex', tofile='resnet_mit_ntt_revision/manuscript/main.tex')),
        }
        for name, body in content.items():
            path = OUT / name
            path.write_text(body, encoding='utf-8')
            outputs.append(path)
        inputs = dict(data.input_hashes)
        inputs.update(figure_inputs)
        inputs.update(clip_inputs)
        inputs.update(stanford_inputs)
        inputs.update(validation_hashes)
        inputs[(BASE / 'main.tex').relative_to(ROOT).as_posix()] = BASE_SHA
        inputs[snapshot.relative_to(ROOT).as_posix()] = BASE_SHA
        for copied in outputs:
            original = BASE / copied.relative_to(OUT)
            if original.is_file() and copied.name not in content:
                inputs[original.relative_to(ROOT).as_posix()] = sha256(original)
        require(all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in inputs),
                'All input hashes must use portable BUNDLE-relative paths')
        receipt = dict(status='complete', all_conditions_complete=True,
            author_source=(BASE / 'main.tex').relative_to(ROOT).as_posix(), author_source_sha256=BASE_SHA,
            generator_sha256=sha256(Path(__file__).resolve()),
            primary_conditions=704, legacy_primary_conditions=576, resnet_conditions=128,
            newly_executed_resnet_conditions=112, reused_clean_resnet_conditions=16,
            new_mit_ntt_conditions=96, new_clean_conditions=16,
            table_rows=28, summary_rows=224, paired_gain_rows=168,
            supplementary_stanford_conditions=432,
            original_author_revision_markup_preserved_outside_replaced_scientific_sections=True,
            new_model_training=False, adc_recalibration=False,
            original_sources_unchanged=sha256(BASE / 'main.tex') == BASE_SHA,
            figures_owned_by='build_figures.py', inputs=inputs,
            outputs=[dict(path=p.relative_to(OUT).as_posix(),sha256=sha256(p),bytes=p.stat().st_size) for p in outputs])
        (OUT / 'generation_provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(dict(status='complete', primary_conditions=704,
              output=str(OUT / 'main.tex'), table_rows=28), indent=2))
        return 0
    except (InputError,OSError,KeyError,ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
