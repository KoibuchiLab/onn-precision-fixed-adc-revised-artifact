#!/usr/bin/env python3
"""Create a standalone manuscript extension only after all 20 native runs finish.

The prior delivered materialized ResNet draft is a read-only input. Its measured
subsection is retained, and a distinct native-phase USV tile subsection is added.
The same strict evidence loader as the report checks full-test completeness,
source/cache hashes, ideal reconstruction, calibration and native-engine gates.
No pilot result, partial run, expected accuracy or manually supplied number is
accepted. The generator never modifies prior deliverables or original sources.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

from make_inhouse_report import CONDITIONS, MODELS, NAMES, load_inputs

ROOT = Path(__file__).resolve().parent
PREVIOUS_SOURCE_SHA256 = '390dca73f3e8c9b0759bd028e8f32432f6bce588b84d6e5a407b888f1da42685'
MATERIALIZED_SENTENCE = (
    'On CIFAR-10, two-pass four-bit inference improves Direct four-bit accuracy '
    'by 9.22 and 6.25 percentage points on ResNet-20 and ResNet-56, respectively.'
)
QUALIFIED_MATERIALIZED_SENTENCE = (
    'In the materialized effective-matrix ResNet evaluation, two-pass four-bit '
    'inference improves Direct four-bit accuracy by 9.22 and 6.25 percentage '
    'points on ResNet-20 and ResNet-56, respectively.'
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'Expected one {label} anchor, found {count}')
    return text.replace(old, new, 1)


def pct(data, model, condition):
    return 100.0 * data['records'][model][condition]['accuracy']


def pair(data, model, phase=6):
    return data['pairs'][(model, f'phase{phase}_twoq4', f'phase{phase}_directq4')]


def signed(number):
    return f'{number:+.2f}'


def scientific_tex(number):
    if number == 0:
        return '0'
    mantissa, exponent = f'{number:.2e}'.split('e')
    return rf'{mantissa}\times 10^{{{int(exponent)}}}'


def primary_sentence(data):
    changes = [pair(data, model)['delta_pp'] for model in MODELS]
    return (
        'A separate phase-compiled in-house MZI extension uses $32\\times32$ '
        'SVD tiles and six-bit phase controls; a second four-bit input pass '
        f'changes accuracy by {signed(changes[0])} and {signed(changes[1])} '
        'percentage points on the same two architectures, respectively.'
    )


def paired_text(data, model, phase, latex=True):
    p = pair(data, model, phase)
    direct = pct(data, model, f'phase{phase}_directq4')
    two = pct(data, model, f'phase{phase}_twoq4')
    percent = r'\%' if latex else '%'
    interval = (rf"[{p['paired_bootstrap95_low_pp']:.2f},\,{p['paired_bootstrap95_high_pp']:.2f}]"
                if latex else f"[{p['paired_bootstrap95_low_pp']:.2f}, {p['paired_bootstrap95_high_pp']:.2f}]")
    return (f"{NAMES[model]} changes from {direct:.2f}{percent} to {two:.2f}{percent}, "
            f"a paired difference of {signed(p['delta_pp'])} percentage points "
            f"(95{percent} paired bootstrap interval {interval}).")


def make_section(data):
    compiled = data['compiled']
    gates = data['gates']
    lines = [r'\subsection{Phase-Compiled In-House MZI Tile Evaluation}',
             r'\label{subsec:resnet_inhouse}', '',
             r'To evaluate the deeper networks with the in-house optical primitive,',
             r'we additionally compile the same CIFAR-10 checkpoints used in',
             r'Section~\ref{subsec:resnet_extension} into quantized MZI circuits.',
             r'This is an explicit extension of the native MZI primitive, rather',
             r'than a reuse of the original three-layer complex ONN architecture.',
             r'It retains the original two-mode transfer, alternating mesh',
             r'topology, and phase/DAC/ADC quantizer, while adding SVD cascades,',
             r'input phase screens, finite tiles, and the pretrained ResNet',
             r'digital nonlinearities. Every convolution, learned shortcut',
             r'projection, and classifier is included; no additional training or',
             r'quantization-aware fine-tuning is performed.', '',
             r'\paragraph{Native phase compilation and finite tiles.}',
             r'Each flattened real convolution or classifier matrix is divided',
             r'into contiguous $T\times T$ tiles, with $T=32$ and zero padding',
             r'of incomplete row and column tiles. For each padded tile,',
             r'\begin{equation}',
             r' W_{rc}=g_{rc}U_{rc}\operatorname{diag}(s_{rc}/g_{rc})V_{rc}^{\dagger},',
             r' \qquad g_{rc}=\max_j s_{rc,j},',
             r' \label{eq:native_usv_tile}',
             r'\end{equation}',
             r'with $g_{rc}=1$ for an all-zero tile. The normalized singular',
             r'values are fixed ideal amplitude attenuations in $[0,1]$. The',
             r'gain $g_{rc}$ is restored digitally after ADC conversion. These',
             r'attenuations and gains are not assigned the phase bit width.', '',
             r'Each unitary factor is compiled into the native 32-port mesh,',
             r'which has 32 alternating adjacent-pair stages and 496 MZI cells.',
             r'The Clements decomposition~\cite{clements2016optimal} is adapted',
             r'from a pinned decomposition implementation~\cite{xanadu2026clements_code}',
             r'to the native output-side external-phase convention. A required',
             r'diagonal input phase screen is retained explicitly for each mesh.',
             r'The principal-phase gauge is fixed before quantization and reused',
             r'across all conditions. The native signed quantizer with',
             r'$2^{p_\phi}-1$ levels quantizes $(\theta,\phi)$ using one',
             r'maximum-absolute-value scale per mesh. Each input phase screen',
             r'uses the same bit width and its own maximum-absolute-value scale.',
             r'The predeclared primary setting is $p_\phi=6$; $p_\phi=12$ is a',
             r'diagnostic setting. No entrywise quantization of the resulting',
             r'effective matrix replaces phase quantization.', '',
             f"ResNet-20 and ResNet-56 require {compiled['resnet20']['tile_count']} and "
             f"{compiled['resnet56']['tile_count']} logical tiles, or "
             f"{compiled['resnet20']['unitary_mesh_count']} and "
             f"{compiled['resnet56']['unitary_mesh_count']} logical unitary meshes, respectively.",
             r'These are logical mapping counts, not a claim that every mesh is',
             r'physically instantiated simultaneously. One real activation is',
             r'placed in each complex input mode with zero imaginary part.',
             r'There is no intermediate conversion between $V^{\dagger}$,',
             r'the singular-value attenuation, and $U$.', '',
             r'Each unitary transfer is constructed by propagating basis',
             r'vectors through the original, unmodified native C mesh functions.',
             r'The added phase screens and singular attenuation are composed',
             r'explicitly to obtain the complex tile transfer, which is cached',
             r'for inference. Independent staged native propagation on selected',
             r'tiles verifies the two-mesh cascade, phase screens,',
             r'and orientation; the fused inference path calls the original C',
             r'scalar quantizer and BFP scaling function. With unquantized',
             r'compiled phases and ideal interfaces, the full-test predictions',
             r'match the FP32 checkpoint for every image in both architectures.',
             rf"The maximum absolute logit differences are ${scientific_tex(gates['resnet20']['max_logit_abs_error'])}$",
             rf"and ${scientific_tex(gates['resnet56']['max_logit_abs_error'])}$, respectively,",
             r'within the predeclared $10^{-3}$ numerical tolerance.', '',
             r'\paragraph{Stationary tiles and fixed complex readout.}',
             r'BFP scaling is computed once per full unfolded convolution patch',
             r'or classifier vector and residual pass, then shared by its column',
             r'tiles. It is not recomputed separately for each tile. The same',
             r'quantized phases, screens, attenuations, and gains are reused by',
             r'every residual pass of each logical tile. A time-multiplexed',
             r'implementation must retain the tile configuration or execute its',
             r'residual passes consecutively; programming between distinct',
             r'tiles or layers is not assumed absent.', '',
             r'For each tile and each residual pass, the real and imaginary',
             r'output components are independently digitized with the same',
             r'layer range $A_{\ell}^{(p_\phi)}$. All 32 output ports are',
             r'converted and counted, including padded ports. Conversion',
             r'precedes both gain restoration and summation across column tiles:',
             r'\begin{equation}',
             r' \widehat{y}_{\ell,r}=b_{\ell,r}+\operatorname{Re}\!\left[',
             r' \sum_{i=0}^{s_x-1}\sum_c',
             r' \alpha_{\ell}^{(i)}g_{\ell,rc}',
             r' Q_q\!\left(C_{\ell,rc}^{(p_\phi)}m_{\ell,c}^{(i)};',
             r' A_{\ell}^{(p_\phi)}\right)\right],',
             r' \label{eq:native_tiled_readout}',
             r'\end{equation}',
             r'where $C_{\ell,rc}^{(p_\phi)}$ is the complex normalized',
             r'optical cascade and $Q_q$ acts on the two quadratures separately.',
             r'The real part is selected after complex tile/pass accumulation,',
             r'padded coordinates are discarded, and bias is added once.',
             r'Batch normalization, ReLU, residual additions, pooling, and',
             r'digital accumulation remain FP32. If a layer has $P_\ell$',
             r'output positions, $R_\ell$ row tiles, and $C_\ell$ column',
             r'tiles, its counted ADC components are',
             r'\begin{equation}',
             r' N_{\ell,\mathrm{ADC}}=2N_{\mathrm{test}}P_\ell R_\ell C_\ell T s_x.',
             r' \label{eq:native_adc_count}',
             r'\end{equation}', '',
             r'Ranges are calibrated separately for $p_\phi=6$ and 12 from the',
             r'same first 2,048 official training images. Observation uses',
             r'$q_x=6$ and $s_x=2$ with ADC quantization bypassed. The exact',
             r'linearly interpolated 99.9th percentile pools the absolute values',
             r'of all pre-ADC tile outputs, both quadratures, all padded ports,',
             r'all spatial positions, and both passes, before either gain is',
             r'restored. A streaming upper-tail order statistic includes the',
             r'complete observation set without a fixed-length truncation cap.',
             r'The range is rounded once to the native float32 representation',
             r'and frozen per layer and phase configuration. Direct and two-pass',
             r'comparisons within that configuration reuse the same range;',
             r'test images do not enter calibration.', '',
             r'\paragraph{Full-test results and interpretation.}',
             r'Table~\ref{tab:inhouse_resnet_full} reports all ten predeclared',
             r'conditions on the same complete 10,000-image test set for each',
             r'architecture. Figure~\ref{fig:inhouse_resnet_primary} presents',
             r'the seven primary conditions. Phase-only controls use ideal',
             r'input/readout interfaces to separate static phase-mapping error',
             r'from finite-interface effects.', '',
             r'\begin{table}[tb]',
             r' \centering',
             r' \caption{Full-test CIFAR-10 accuracy (\%) for the native MZI',
             r' USV tile extension. Phase precision $p_\phi$ applies to mesh',
             r' controls and input screens; singular attenuation and digital',
             r' gains remain ideal. Finite-interface rows have $q_x=q_y=q$.}',
             r' \label{tab:inhouse_resnet_full}',
             r' \setlength{\tabcolsep}{3pt}',
             r' \begin{tabular}{lrr}',
             r'  \hline',
             r'  Configuration & ResNet-20 & ResNet-56 \\',
             r'  \hline']
    table_rows = [
        ('FP32', 'fp32'),
        ('Compiled, ideal controls', 'compiled_ideal'),
        (r'Phase-only $p_\phi=6$', 'phase6_only'),
        (r'$p_\phi=6$, Direct $q=6$', 'phase6_directq6'),
        (r'$p_\phi=6$, Direct $q=5$', 'phase6_directq5'),
        (r'$p_\phi=6$, Direct $q=4$', 'phase6_directq4'),
        (r'$p_\phi=6$, two-pass $q=4$', 'phase6_twoq4'),
        (r'Phase-only $p_\phi=12$', 'phase12_only'),
        (r'$p_\phi=12$, Direct $q=4$', 'phase12_directq4'),
        (r'$p_\phi=12$, two-pass $q=4$', 'phase12_twoq4'),
    ]
    for i, (label, condition) in enumerate(table_rows):
        if i == 7:
            lines.append(r'  \hline')
        lines.append(f"  {label} & {pct(data,'resnet20',condition):.2f} & {pct(data,'resnet56',condition):.2f} " + r'\\')
    lines.extend([r'  \hline', r' \end{tabular}', r'\end{table}', '',
                  r'\begin{figure*}[tb]',
                  r' \centering',
                  r' \includegraphics[width=0.98\textwidth]{fig/inhouse/accuracy_inhouse.pdf}',
                  r' \caption{Seven primary full-test conditions for the native',
                  r' phase-compiled tile extension. Error bars are 95\% Wilson',
                  r' intervals over test images. The proposed versus Direct',
                  r' four-bit effect is assessed with the paired intervals in',
                  r' the text. The separately calibrated phase-12 diagnostic',
                  r' conditions are reported in Table~\ref{tab:inhouse_resnet_full}.}',
                  r' \label{fig:inhouse_resnet_primary}', r'\end{figure*}', '',
                  r'At the primary six-bit phase setting, ' + paired_text(data,'resnet20',6),
                  paired_text(data,'resnet56',6), '',
                  r'The predeclared phase-12 diagnostic uses a separately',
                  r'calibrated fixed optical configuration. Within this configuration,',
                  paired_text(data,'resnet20',12),
                  paired_text(data,'resnet56',12), '',
                  r'Intervals use 20,000 paired bootstrap resamples of the joint',
                  r'correctness outcomes (seed 20261129). They quantify image',
                  r'sampling uncertainty conditional on the checkpoint, fixed',
                  r'compiler gauge, and calibration; they do not measure training',
                  r'seed or calibration-set variability. Because finite-interface',
                  r'phase-6 and phase-12 rows also use separately calibrated',
                  r'ranges, their difference is not attributed solely to phase',
                  r'precision. The within-configuration one/two-pass contrasts',
                  r'are the controlled recovery comparisons.', ''])
    for model in MODELS:
        contrast = data['pairs'][(model,'phase6_twoq4','phase6_directq5')]
        lines.append(f"For {NAMES[model]}, the phase-6 two-pass four-bit minus Direct five-bit difference is "
                     f"{signed(contrast['delta_pp'])} percentage points "
                     rf"(paired 95\% interval [{contrast['paired_bootstrap95_low_pp']:.2f},\,{contrast['paired_bootstrap95_high_pp']:.2f}]).")
    lines.extend(['',
                  r'This extension adds phase compilation and a finite 32-port',
                  r'tile model to the earlier effective-matrix evidence. It does',
                  r'not establish fabricated-device performance. Singular-value',
                  r'attenuation, digital gains, coherent I/Q receiver operation,',
                  r'and their physical implementation costs remain uncalibrated;',
                  r'propagation loss, detector/receiver noise, thermal drift, and',
                  r'laser-power effects are not included. Six-bit phase control',
                  r'is not six-bit precision for the complete optical weight',
                  r'operator. The original partial-unitary ONN nonlinearities',
                  r'and optical-power readout are replaced by the explicitly',
                  r'specified real ResNet digital path. ImageNet-scale and',
                  r'Transformer workloads, including BERT, remain untested.', ''])
    return '\n'.join(lines)


def make_main(original, section, data):
    if original.count(MATERIALIZED_SENTENCE) != 3:
        raise RuntimeError('Expected three materialized ResNet headline statements')
    revised = original.replace(MATERIALIZED_SENTENCE, QUALIFIED_MATERIALIZED_SENTENCE)
    revised = replace_once(revised,
        QUALIFIED_MATERIALIZED_SENTENCE+'\nAn error budget',
        QUALIFIED_MATERIALIZED_SENTENCE+'\n'+primary_sentence(data)+'\nAn error budget', 'abstract native evidence')
    old_contribution = '''    \\item We extend the effective-matrix evaluation to all convolution
    and classifier operators in CIFAR-10 ResNet-20 and ResNet-56,
    using one pretrained checkpoint per architecture and the full
    10,000-image test set with training-calibrated fixed ADC ranges.
    '''+QUALIFIED_MATERIALIZED_SENTENCE
    new_contribution = old_contribution+'''

    \\item We separately compile every ResNet convolution and classifier
    into $32\\times32$ USV tiles using the native in-house C MZI primitive,
    with phase quantization, explicit input phase screens, ideal singular
    attenuation, and per-tile/pass complex ADCs. Full-test ideal reconstruction
    and independent native propagation on selected tiles validate this mapping.
    '''+primary_sentence(data)
    revised = replace_once(revised,old_contribution,new_contribution,'native contribution')
    revised = replace_once(revised,
        '    two-pass operating point, and explains why the two-pass mode remains below\n    Direct five-bit inference.',
        '    two-pass operating point in the original five-workload evaluation,\n    and explains the remaining gap to Direct five-bit inference in that setting.',
        'scope of pass-count contribution')
    revised = replace_once(revised,
        r'''\textbf{They also operate at a scale, and on workloads, well beyond the
small networks simulated in this paper; the scope of our evaluation is
discussed in Section~\ref{sec:discuss}.}''',
        r'''\textbf{These demonstrations include workloads and hardware scales beyond
the original shallow networks considered here. Sections~\ref{subsec:resnet_extension}
and \ref{subsec:resnet_inhouse} add two CIFAR-10 ResNet checkpoints;
ImageNet-scale models, BERT, and total-system hardware validation remain
outside the evaluation. The scope is discussed in Section~\ref{sec:discuss}.}''',
        'related-work benchmark scope')
    revised = replace_once(revised,
        r'''Moreover, when the phase shifters are
thermo-optic, a new configuration settles on a time scale that is orders of
magnitude longer than the symbol period of the input
modulators~\cite{ADD_thermo_optic}.''',
        r'''Moreover, thermo-optic phase control can be much slower than high-speed
input modulation: a silicon thermo-optic phase shifter has been measured
with a $-3$~dB bandwidth of 130~kHz~\cite{harris2014thermo}, whereas
photonic computing inputs have been demonstrated at
50~GBaud~\cite{xing2025opticalcloud}.''',
        'verified thermal-bandwidth citation')
    revised = replace_once(revised,
        r'''given sampling rate~\cite{Walden1999}; photonic computing systems clocked
above 10~GS/s have accordingly been reported to reach only about three to
five bits of accuracy~\cite{ADD_highspeed_bits}.  A deployed accelerator
therefore offers a fixed, low interface resolution, and further precision
must be obtained at run time by spending additional passes through the same
hardware.''',
        r'''given sampling rate~\cite{Walden1999}.
For example, a photonic tensor processor reported 4.1--4.8 equivalent
computation bits, derived from output-error standard deviations, at
tested symbol rates of 10--30~GBaud with a fixed four-channel weight
configuration~\cite{wu2026photonic3d}.
We consider a deployed accelerator with a fixed, low interface resolution
and seek additional precision at run time through repeated passes using
the same hardware.''',
        'verified narrow high-speed computation example')
    old_scope = '''These experiments extend the algorithm-level evidence to deeper
convolutional and residual computation.  They do not constitute
phase-compiled or device-noise simulations: each full convolution
reduction is represented by one logical effective matrix, without
physical MZI tiling.  There is no fundamental algorithmic restriction
to the sizes of the original networks, but implementation cost and
error accumulation depend on the architecture and hardware mapping.
ImageNet-scale workloads, BERT and other Transformer networks, and
physical mesh compilation and tiling remain untested here.  No hardware
latency or energy advantage is inferred from these accuracy experiments.'''
    new_scope = r'''The experiments in this subsection extend the materialized effective-matrix
evidence to deeper convolutional and residual computation. Each full convolution
reduction is represented by one logical effective matrix, without phase
compilation or physical tiling in this particular path. The distinct native
phase-compiled tile extension is evaluated in Section~\ref{subsec:resnet_inhouse}.
There is no fundamental algorithmic restriction to the sizes of the original
networks, but implementation cost and error accumulation depend on the
architecture and hardware mapping. No hardware latency or energy advantage is
inferred from the materialized accuracy experiments.'''
    revised = replace_once(revised,old_scope,new_scope,'materialized subsection scope')
    revised = replace_once(revised,'\\section{Discussion}\n\\label{sec:discuss}',section+'\n\\section{Discussion}\n\\label{sec:discuss}','native subsection insertion')
    overhead_anchor = r'\label{subsec:pass_overhead}'
    overhead_note = r'''

The single-core scheduling and relative cost model below refer to the original
untiled per-layer setting. In the finite-tile ResNet extension of
Section~\ref{subsec:resnet_inhouse}, residual passes multiply tile executions
and ADC component counts, while tile/layer scheduling, programming between
different operators, buffering, and arbitrary digital gains add costs.
The symbol-time estimate below is therefore not a total ResNet latency estimate.
'''
    revised = replace_once(revised,overhead_anchor,overhead_anchor+overhead_note,'untiled scheduling scope')
    revised = replace_once(revised,
        'and the added latency is one symbol period per layer, or 1~ns at a 1~GHz',
        'and, under this untiled schedule, the added optical symbol time is one\nperiod per layer, or 1~ns at a 1~GHz',
        'symbol-time scope')
    revised = replace_once(revised,
        'The measurements in Section~\\ref{sec:eval} show three regularities that a single\nerror budget explains: a second pass always helps at four bits, a third pass\ndoes not, and the two-pass mode never reaches Direct $q=5$.  This subsection',
        'The original five-workload measurements in Section~\\ref{sec:eval} show\nthree regularities that this error budget explains: a second pass helps at\nfour bits, a third pass does not, and the two-pass mode does not reach Direct\n$q=5$ in those comparisons. These are empirical observations for that setting,\nnot universal guarantees for a different phase-compiled mapping. This subsection',
        'original error-budget empirical scope')
    revised = replace_once(revised,
        'For the evaluated setting $(q_x,q_w)=(4,6)$ we have $B_4=7$ and $B_6=31$, so',
        r'''The scalar weight-floor proxy above is a first-order heuristic, not a
calibrated bound from phase precision to effective-operator error. In
particular, substituting the phase width $p_\phi$ of
Section~\ref{subsec:resnet_inhouse} for $q_w$ would omit the two-mesh cascade,
phase screens, singular attenuation, tile gains, and tilewise ADC/summation.
The new native-tile behavior is therefore assessed by direct measurement.

For the original evaluated setting $(q_x,q_w)=(4,6)$ we have $B_4=7$ and $B_6=31$, so''',
        'scalar weight-floor versus phase precision')
    old_limits = '''Fourth, TorchONN quantizes materialized effective weights whereas the
in-house simulator quantizes MZI $(\\theta,\\phi)$ parameters, so nominal
$q_w=6$ settings are not physically matched across simulators.  Finally,
MNIST, Fashion-MNIST, and RadChar-Small use one checkpoint each, and the
added CIFAR-10 ResNet-20 and ResNet-56 experiments likewise use one
pretrained checkpoint per architecture.  Their paired confidence intervals
quantify test-image sampling uncertainty, not training-seed robustness.
Broader multi-seed studies, ImageNet-scale and Transformer workloads
including BERT, and physical MZI compilation and finite-mesh tiling
remain future work.'''
    new_limits = r'''Fourth, the original TorchONN path quantizes materialized effective
weights, whereas the original in-house path quantizes MZI $(\theta,\phi)$
parameters; their nominal $q_w=6$ settings are not physically matched.
The two ResNet extensions likewise represent distinct error models:
Section~\ref{subsec:resnet_extension} uses entrywise effective-weight
quantization, while Section~\ref{subsec:resnet_inhouse} quantizes native mesh
phases and added phase screens in finite USV tiles. Six phase bits do not
quantize the ideal singular attenuation or digital gain. Physical loss,
attenuator/control errors, receiver noise, and the costs of coherent I/Q
readout, tile scheduling, and gain restoration remain unvalidated. The native
tile extension is not the unchanged original three-layer complex ONN.

Finally, MNIST, Fashion-MNIST, and RadChar-Small use one checkpoint each,
and both CIFAR-10 ResNet extensions use one pretrained checkpoint per
architecture. Their paired confidence intervals quantify test-image sampling
conditional on the checkpoint, mapping and calibration, not training-seed
robustness. Broader multi-seed studies, ImageNet-scale and Transformer
workloads including BERT, and fabricated-device/system validation remain
future work. Numerical phase compilation and finite 32-port tiling are
covered by the native extension; their hardware performance is not established.'''
    revised = replace_once(revised,old_limits,new_limits,'global limitations')
    revised = replace_once(revised,
        QUALIFIED_MATERIALIZED_SENTENCE+'\nAn accompanying error budget',
        QUALIFIED_MATERIALIZED_SENTENCE+'\n'+primary_sentence(data)+r'''
The native tile study includes predeclared phase-12 diagnostics and separates
phase-mapping error from finite-interface recovery. Each logical tile remains
stationary across residual passes; this does not eliminate programming costs
between distinct tiles or validate ideal attenuation and receiver assumptions.
An accompanying error budget''', 'native conclusion')
    revised = replace_once(revised,
        'The artifact is maintained at\n',
        'The artifact for the original five-workload evaluation is maintained at\n',
        'existing repository scope')
    availability = r'''
The additional native-MZI ResNet results are supplied with this revision as a
separate reproducibility bundle. It includes pinned checkpoints, the original
unmodified C primitive, phase compiler and gauge, every tile's phases/input
screens/attenuation/gain, cached native transfers, independent validation,
four training-calibration files, all twenty full-test result/prediction
records, and paired-analysis/figure generators. The new experiment files
have not been uploaded to the repository above. The materialized ResNet
evidence remains in Section~\ref{subsec:resnet_extension} and its preceding
revision bundle.

'''
    revised = replace_once(revised,r'\bibliographystyle{aipnum4-1}',availability+r'\bibliographystyle{aipnum4-1}','native artifact availability')
    revised = replace_once(revised,r'\bibliography{refs,refs_har_isolet,refs_fixed_adc,refs_resnet}',
                           r'\bibliography{refs,refs_har_isolet,refs_fixed_adc,refs_resnet,refs_inhouse}',
                           'native bibliography')
    if 'physical MZI compilation and finite-mesh tiling\nremain future work' in revised:
        raise RuntimeError('Stale blanket phase/tiling limitation survived')
    if 'ADD_thermo_optic' in revised or 'ADD_highspeed_bits' in revised:
        raise RuntimeError('An inherited citation placeholder survived repair')
    return revised


def make_response(data):
    lines = [
        'Reviewer comment: The evaluation relies on small networks such as MNIST and Fashion-MNIST. Prior photonic systems have demonstrated ResNet, BERT, and CIFAR-10; is there a restriction preventing more meaningful simulation benchmarks?', '',
        'Response:',
        'Thank you for this comment. We agree that the original shallow-network evidence was insufficient to establish behavior in deeper networks. Input residual decomposition has no fundamental restriction to those sizes, but accumulated quantization error, residual branches, and the optical mapping require direct evaluation. We have added two complementary full-network CIFAR-10 studies using the same released pretrained ResNet-20 and ResNet-56 checkpoints, with no further training or quantization-aware fine-tuning.', '',
        'Section IV.D retains the materialized effective-matrix study: two-pass four-bit inference changes accuracy from 76.44% to 85.66% for ResNet-20 and from 83.25% to 89.50% for ResNet-56. These are entrywise six-bit effective-weight results and are identified as that distinct simulation path.', '',
        'Section IV.E adds the in-house MZI-primitive study. Every convolution, learned shortcut projection, and classifier is partitioned into padded 32-by-32 tiles. Each tile is compiled as a two-unitary-mesh SVD cascade using the original C MZI transfer, native alternating topology, and native phase quantizer. Required input phase screens are explicitly included and quantized. Singular-value attenuation is ideal, and the fixed per-tile gain is restored digitally after ADC conversion. Consequently, six-bit phase control does not mean that every weight representation or hardware component has six-bit precision.', '',
        'The extension preserves the native optical primitive while adding the SVD cascade, phase screens, tiling, and real-valued ResNet digital operations. It is not presented as the unchanged original three-layer complex ONN. The original C code propagates the basis vectors that define every cached mesh transfer; independent staged native propagation on selected tiles verifies the cache construction. Unquantized compiled inference reproduces all 10,000 FP32 predictions for both checkpoints before quantized comparisons are interpreted.', '',
        'The primary phase precision is six bits; twelve bits is a predeclared diagnostic. Each phase configuration is calibrated separately from the same first 2,048 official training images, observing six-bit inputs and two residual passes with ADC bypassed. One exact 99.9th-percentile range per layer pools all tiles, positions, passes, padded output ports, and both quadratures before gain restoration. It is frozen across all compared interface precisions/pass counts within that phase configuration. Every tile and pass is digitized independently before either gain restoration or summation. No test data determine the ranges.', '',
        'Both architectures are evaluated on all 10,000 official test images in ten conditions, including FP32, ideal compilation, phase-only controls, the primary same-bit comparison, higher interface precisions, and the phase-12 diagnostic. At the primary six-bit phase setting:', '']
    for model in MODELS:
        lines.append('- '+paired_text(data,model,6,latex=False))
    lines.extend(['','At the separately calibrated twelve-bit phase diagnostic:',''])
    for model in MODELS:
        lines.append('- '+paired_text(data,model,12,latex=False))
    lines.extend(['',
        'The 95% intervals use 20,000 paired bootstrap resamples of correctness on the same test images. They describe image sampling conditional on a checkpoint, compiler gauge, and calibration, not training-seed variability. Finite-interface phase-six/phase-twelve comparisons also change the separately calibrated ranges; the controlled residual-recovery effects are the within-configuration one-pass versus two-pass contrasts.', '',
        'We have added the native mapping equation, all-condition accuracy table, primary figure, calibration/ADC accounting, and numerical validation, and updated the abstract, contribution list, discussion, conclusion, and limitations. A separate reproducibility bundle supplies the native experiment code, compiled optical parameters, complete test predictions, calibration records, validation and analysis. These new files are supplied with the revision and have not been uploaded to the existing repository. The previous materialized results remain a separate evidence set. Earlier universal wording about pass-count observations and single-symbol scheduling is restricted to the original evaluation/schedule.', '',
        'Numerical phase compilation and finite optical tiling are now evaluated. Fabricated-device performance, nonideal singular attenuation, propagation loss, coherent receiver noise, thermal drift, and physical gain/scheduling/energy costs remain outside the model. Tile stationarity applies across residual passes of a given logical tile and does not remove reprogramming between distinct tiles. BERT, other Transformers, and ImageNet-scale workloads remain untested. These limitations are explicit rather than being inferred from the CIFAR-10 results.', ''])
    return '\n'.join(lines)


def make_summary_ja(data):
    lines = ['追加評価：in-house MZI primitiveに基づく位相量子化USVタイル拡張', '',
        '前回の有効重み行列を直接量子化するResNet評価はIV.Dとして保持し、新たにIV.Eを追加しました。新評価は元のC実装のMZI伝達式・位相量子化・DAC/ADC量子化を用い、各32×32タイルを2つのユニタリメッシュと特異値減衰で構成します。必要な入力位相スクリーンも量子化します。特異値減衰は理想、固定デジタル利得gはADC後に復元する仮定です。6bitは位相制御の精度であり、有効重み全体・減衰器・利得まで6bitとする意味ではありません。', '',
        'ResNet-20/56の全畳み込み・射影shortcut・全結合を対象とし、同じ学習済みcheckpoint、公式テスト各10,000画像、各10条件、合計20件の完全な評価に基づきます。追加学習・QAT・テストデータによる条件選択は行いません。理想コンパイルは両モデルでFP32と全画像の予測が一致することを確認しています。', '']
    for model in MODELS:
        lines.extend([NAMES[model],
            f"  FP32：{pct(data,model,'fp32'):.2f}%、理想コンパイル：{pct(data,model,'compiled_ideal'):.2f}%",
            f"  位相6bitのみ・理想入出力：{pct(data,model,'phase6_only'):.2f}%",
            f"  位相6bit / Direct q4：{pct(data,model,'phase6_directq4'):.2f}% → q4 2パス：{pct(data,model,'phase6_twoq4'):.2f}%",
            f"  差：{signed(pair(data,model,6)['delta_pp'])}ポイント、paired 95%区間：{pair(data,model,6)['paired_bootstrap95_low_pp']:.2f}〜{pair(data,model,6)['paired_bootstrap95_high_pp']:.2f}ポイント",
            f"  位相6bit / Direct q5：{pct(data,model,'phase6_directq5'):.2f}%、Direct q6：{pct(data,model,'phase6_directq6'):.2f}%",
            f"  位相12bitのみ・理想入出力：{pct(data,model,'phase12_only'):.2f}%",
            f"  位相12bit / Direct q4：{pct(data,model,'phase12_directq4'):.2f}% → q4 2パス：{pct(data,model,'phase12_twoq4'):.2f}%",
            f"  差：{signed(pair(data,model,12)['delta_pp'])}ポイント、paired 95%区間：{pair(data,model,12)['paired_bootstrap95_low_pp']:.2f}〜{pair(data,model,12)['paired_bootstrap95_high_pp']:.2f}ポイント", ''])
    lines.extend([
        '校正は位相6bit/12bitごとに同じ学習画像の先頭2,048件で別々に行います。入力6bit・2パス・ADCバイパスで、全タイル・全空間位置・パディングを含む32出力ポート・実部虚部・両パスの全成分を対象に厳密な99.9百分位点を求めます。層ごと・位相設定ごとに1つのレンジを固定し、同じ位相設定内のDirect/2パスを比較します。位相6bit対12bitの有限ADC結果は校正レンジも異なるため、差を位相精度だけに帰属しません。', '',
        'ADCはタイルごと・パスごとに実部虚部へ適用し、その後に固定利得gとBFPスケールを復元して複素累積します。パディング出力もADC数に含め、最後に実部をResNet経路へ渡し、biasを1回だけ加えます。BN、ReLU、残差加算、poolingはFP32です。', '',
        '元の三層complex ONNをそのままResNetに変更した評価とは表現しません。元のMZI primitiveを保持し、SVD・入力位相スクリーン・タイル・理想減衰・デジタルResNet演算を追加した拡張です。ネイティブCのゲート伝播で作った静的伝達行列をキャッシュし、選択したタイルについて直接ゲート伝播との一致を独立に検証しています。', '',
        '数値的な位相コンパイルと32ポートの有限タイル評価は実施済みです。減衰器の誤差、実機の損失・受信雑音・ドリフト・利得コスト・再設定スケジュール・電力遅延は未評価です。定常な設定の再利用は各論理タイルの残差パス内についての条件であり、異なるタイルや層への再設定を不要とはしていません。BERT/Transformer、ImageNet、複数学習seedへの一般化も未評価です。', '',
        'main_with_inhouse_mzi.texは前回原稿を保持した独立コピーです。元稿の文献プレースホルダー2件は、確認済みの一次論文に基づく測定例へ修正しました。Harrisらの熱光学位相器の帯域130 kHzとXingらの入力50 GBaudの実証を区別し、Wuらの固定4チャネル重みで10〜30 GBaudにおける計算精度4.1〜4.8相当bitを限定的な例として示します。これをADCの公称bit幅や一般的な3〜5bitのハードウェア上限とは解釈せず、低い固定インターフェース精度は本研究の想定条件として記述します。', ''])
    return '\n'.join(lines)


def unique_native_bibliography(source, existing_text):
    existing = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)',existing_text))
    existing_dois = {doi.strip().lower() for doi in
                     re.findall(r'\bdoi\s*=\s*[{"]([^}"]+)[}"]',existing_text,flags=re.IGNORECASE)}
    entries = []
    for match in re.finditer(r'@\w+\s*\{\s*([^,\s]+)\s*,',source):
        key = match.group(1)
        start = match.start()
        brace = source.find('{',start)
        depth = 0
        end = None
        for i in range(brace,len(source)):
            if source[i]=='{' and (i==0 or source[i-1]!='\\'):
                depth += 1
            elif source[i]=='}' and (i==0 or source[i-1]!='\\'):
                depth -= 1
                if depth==0:
                    end=i+1;break
        if end is None:
            raise RuntimeError(f'Unclosed bibliography entry {key}')
        entry = source[start:end]
        doi = re.search(r'\bdoi\s*=\s*[{"]([^}"]+)[}"]',entry,flags=re.IGNORECASE)
        already_present_doi = doi is not None and doi.group(1).strip().lower() in existing_dois
        if key not in existing and not already_present_doi:
            entries.append((key,source[start:end]))
            existing.add(key)
            if doi:
                existing_dois.add(doi.group(1).strip().lower())
    if not any(key=='xanadu2026clements_code' for key,_ in entries):
        raise RuntimeError('Required unique compiler-source bibliography entry missing')
    return '% Unique added references; existing ResNet/optics entries remain in their original files.\n\n'+'\n\n'.join(text for _,text in entries)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--source',type=Path,default=ROOT/'manuscript/materialized_main.tex')
    parser.add_argument('--output',type=Path,default=ROOT/'manuscript')
    args = parser.parse_args()
    # This loader checks every required full-test raw record and its provenance.
    # All writes occur only after completeness, calibration and numerical gates.
    data = load_inputs(ROOT,args.results.resolve())
    source_hash = sha256(args.source)
    if source_hash != PREVIOUS_SOURCE_SHA256:
        raise RuntimeError('Prior delivered manuscript differs from the preserved source snapshot; review anchors explicitly')
    figure = args.results/'accuracy_inhouse.pdf'
    if not figure.is_file():
        raise RuntimeError('Completed primary accuracy PDF is missing')
    original = args.source.read_text(encoding='utf-8')
    section = make_section(data)
    revised = make_main(original,section,data)
    existing_bib = '\n'.join((args.output/name).read_text(encoding='utf-8') for name in ('refs.bib','refs_har_isolet.bib','refs_fixed_adc.bib','refs_resnet.bib'))
    native_bib = unique_native_bibliography((ROOT/'refs_inhouse.bib').read_text(encoding='utf-8'),existing_bib)
    args.output.mkdir(parents=True,exist_ok=True)
    outputs = {
        'main_with_inhouse_mzi.tex':revised,
        'additional_inhouse_section.tex':section,
        'reviewer_response_inhouse.txt':make_response(data),
        'summary_ja.txt':make_summary_ja(data),
        'refs_inhouse.bib':native_bib,
    }
    for name,text in outputs.items():
        (args.output/name).write_text(text,encoding='utf-8')
    figure_dir=args.output/'fig/inhouse';figure_dir.mkdir(parents=True,exist_ok=True)
    for name in ('accuracy_inhouse.pdf','accuracy_inhouse.png','accuracy_inhouse_phase12.pdf','accuracy_inhouse_phase12.png'):
        path=args.results/name
        if path.is_file():
            shutil.copy2(path,figure_dir/name)
    notes = [
        'Native-MZI manuscript generation notes', '',
        f'Generated UTC: {datetime.now(timezone.utc).isoformat()}',
        f'Prior materialized draft: {args.source.name}',
        f'Prior draft SHA-256: {source_hash}',
        f'New draft SHA-256: {sha256(args.output / "main_with_inhouse_mzi.tex")}',
        f'Analysis manifest SHA-256: {sha256(args.results / "analysis_manifest.json")}',
        f'Paired statistics SHA-256: {sha256(args.results / "paired_statistics.json")}',
        f'Numerical validation SHA-256: {sha256(args.results / "validation_layers.json")}', '',
        'The prior materialized evidence remains in Section IV.D with its original numerical results. New Section IV.E evaluates the original in-house MZI primitive in an explicitly extended phase-quantized 32x32 USV tile pipeline. The original three-layer complex partial-unitary neural network, nonlinearities and power readout are not claimed unchanged.',
        'Native controls include theta/phi plus separately quantized added input phase screens. Singular attenuation is ideal and unquantized; gains are fixed FP32 electronic multipliers after ADC. Six phase bits are not six-bit effective weights or a fully six-bit hardware system.',
        'All twenty full-test records, four train-only calibration files, both ideal reconstruction gates, native-engine validation and current provenance hashes passed before any numeric manuscript file was written. No pilot measurements were used.',
        'A calibrated range is shared across all tiles and tested interface/pass modes within one layer and one phase configuration. Phase6 and phase12 are separately calibrated; their finite-interface contrast is not a phase-only causal comparison.',
        'ADC accounting includes both quadratures and all 32 ports of each tile, including padding. Conversion precedes gain restoration and tile/pass accumulation. The two-pass input scale belongs to the full input patch, not an individual column tile.',
        'Abstract, contribution list and conclusion distinguish materialized and native numerical evidence. The global unsupported claim that phase compilation/finite tiling remain untested was removed; the materialized subsection remains explicitly uncompiled.',
        'The previous universal pass-count observation is scoped to the original five-workload study. The single-symbol/1ns discussion is restricted to its untiled schedule and is not presented as a tiled ResNet latency measurement.',
        'The related-work paragraph now distinguishes original shallow workloads from the added CIFAR-10 ResNets. The scalar weight-floor pass heuristic is explicitly not a calibrated phase-to-operator error bound for the new tiled USV cascade.',
        'Hardware loss/noise/drift, nonideal singular attenuation, coherent I/Q receiver design, programming/gain/system costs, ImageNet, BERT/Transformers and training-seed variability remain unvalidated. Logical tile counts are not physical simultaneous hardware counts.',
        'Data availability identifies the existing repository as the original five-workload artifact. The native extension is a separate supplied reproducibility bundle; its new files have not been uploaded to GitHub or Dropbox. It does not claim redistribution of all earlier materialized raw evidence in the native bundle.',
        'No Frobenius metric is quoted as an error of the retained actual network operator. Compiler diagnostics on full padded tiles would include padded rows/columns and complex leakage; they must not be relabeled as a retained real-network operator metric.',
        'The native bibliography excludes duplicate keys and DOIs, including the already present Harris paper under harris2014thermo. The two inherited citation placeholders are repaired using verified primary measurements: thermal bandwidth versus demonstrated symbol rate, and the narrowly specified Wu high-speed computation example. No generic 3-5-bit hardware ceiling or equivalence with nominal ADC width is claimed. Details are recorded in citation_review/applied_notes.txt.',
        'Normalem typography correction from the preceding draft is retained. Original source documents and previous deliverables remain unchanged.',
    ]
    (args.output/'manuscript_notes.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    provenance = dict(status='generated_from_complete_full_test_results',records=20,
        source_sha256=source_hash,generator_sha256=sha256(Path(__file__)),
        analysis_manifest_sha256=sha256(args.results/'analysis_manifest.json'),
        paired_statistics_sha256=sha256(args.results/'paired_statistics.json'),
        validation_layers_sha256=sha256(args.results/'validation_layers.json'),
        outputs={name:sha256(args.output/name) for name in outputs})
    (args.output/'generation_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    if sha256(args.source)!=source_hash:
        raise RuntimeError('Prior manuscript changed unexpectedly')
    print(json.dumps(dict(status='generated',full_test_records=20,output=str(args.output.resolve()))))


if __name__=='__main__':
    main()
