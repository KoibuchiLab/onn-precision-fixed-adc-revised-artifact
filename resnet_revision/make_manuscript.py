#!/usr/bin/env python3
"""Generate a source-preserving manuscript extension from completed results.

Requires all six delivered conditions for both architectures on the full
10,000-image test set. No numerical value is hard-coded or inferred from a
partial run. Original manuscript and bibliography files are never edited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

from analyze_results import ARCHITECTURES, REQUIRED_CONDITIONS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_once(text: str, old: str, new: str, name: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {name} anchor, found {count}")
    return text.replace(old, new, 1)


def load_verified(results: Path):
    manifest = read_json(results / "analysis_manifest.json")
    paired = read_json(results / "paired_statistics.json")
    if not manifest.get("all_primary_conditions_complete") or not paired.get("all_primary_conditions_complete"):
        raise RuntimeError("Both full-test six-condition studies and their analysis must be complete")
    rows = {}
    configuration = {}
    for architecture in ARCHITECTURES:
        folder = results / architecture
        configuration[architecture] = read_json(folder / "configuration.json")
        if configuration[architecture]["nconv"] != (21 if architecture == "resnet20" else 57) or configuration[architecture]["nlinear"] != 1:
            raise RuntimeError(f"Unexpected operator counts for {architecture}")
        rows[architecture] = {}
        for condition in REQUIRED_CONDITIONS:
            path = folder / f"result_{condition}.json"
            row = read_json(path)
            if row["test_n"] != 10000 or row["mode"] != condition:
                raise RuntimeError(f"Not a completed full-test condition: {path}")
            if abs(float(row["accuracy"]) - int(row["correct"]) / 10000) > 1e-12:
                raise RuntimeError(f"Inconsistent accuracy in {path}")
            entries = [entry for entry in manifest["inputs"] if entry["architecture"] == architecture and entry["condition"] == condition]
            if len(entries) != 1 or entries[0]["result_sha256"] != sha256(path):
                raise RuntimeError(f"Analysis is stale for {path}; rerun analyze_results.py")
            prediction_path = folder / f"predictions_{condition}.npz"
            if entries[0]["prediction_sha256"] != sha256(prediction_path):
                raise RuntimeError(f"Analysis prediction provenance is stale for {condition}")
            rows[architecture][condition] = row
    comparisons = {(entry["architecture"], entry["comparison"]): entry for entry in paired["comparisons"]}
    for architecture in ARCHITECTURES:
        primary = comparisons[(architecture, "q4_two_vs_one")]
        if primary["test_n"] != 10000 or primary["bootstrap_draws"] != 20000:
            raise RuntimeError("Primary paired statistics do not match the declared protocol")
        measured = 100 * (rows[architecture]["proposed_q4_s2"]["accuracy"] - rows[architecture]["direct_q4"]["accuracy"])
        if abs(measured - primary["delta_pp"]) > 1e-10:
            raise RuntimeError("Primary difference disagrees with raw result files")
    return rows, comparisons, configuration, manifest


def accuracy(rows, architecture, condition):
    return 100 * float(rows[architecture][condition]["accuracy"])


def delta(rows, architecture):
    return accuracy(rows, architecture, "proposed_q4_s2") - accuracy(rows, architecture, "direct_q4")


def empirical_sentence(rows, latex: bool = True):
    a, b = delta(rows, "resnet20"), delta(rows, "resnet56")
    if a > 0 and b > 0:
        return (f"On CIFAR-10, two-pass four-bit inference improves Direct four-bit accuracy "
                f"by {a:.2f} and {b:.2f} percentage points on ResNet-20 and ResNet-56, respectively.")
    return (f"On CIFAR-10, the same two-pass mode changes Direct four-bit accuracy "
            f"by {a:+.2f} and {b:+.2f} percentage points on ResNet-20 and ResNet-56, respectively.")


def five_bit_comparison(rows, *, latex=False):
    gaps = [accuracy(rows, architecture, "direct_q5") - accuracy(rows, architecture, "proposed_q4_s2") for architecture in ARCHITECTURES]
    if all(gap > 0 for gap in gaps):
        return (f"The two-pass four-bit results remain below Direct five-bit inference by "
                f"{gaps[0]:.2f} and {gaps[1]:.2f} percentage points, respectively. "
                "Thus, the recovered input precision does not remove the errors retained by the "
                "six-bit weights and fixed four-bit ADCs.")
    return (f"Relative to Direct five-bit inference, the two-pass four-bit accuracy differences "
            f"are {-gaps[0]:+.2f} and {-gaps[1]:+.2f} percentage points on ResNet-20 and ResNet-56, respectively. "
            "These are checkpoint-specific outcomes; an additional residual pass does not increase "
            "the physical weight or ADC resolution.")


def make_section(rows, comparisons):
    table_modes = [
        ("FP32", "fp32"),
        (r"$q_w=6$ only", "weight6_only"),
        (r"Direct $q=6$", "direct_q6"),
        (r"Direct $q=5$", "direct_q5"),
        (r"Direct $q=4$", "direct_q4"),
        (r"Two-pass $q=4$", "proposed_q4_s2"),
    ]
    table = "\n".join(label + " & " + f"{accuracy(rows, 'resnet20', mode):.2f}" + " & " + f"{accuracy(rows, 'resnet56', mode):.2f}" + r" \\" for label, mode in table_modes)
    results_prose = []
    for architecture, depth in [("resnet20", 20), ("resnet56", 56)]:
        pair = comparisons[(architecture, "q4_two_vs_one")]
        results_prose.append(
            f"For ResNet-{depth}, Direct four-bit accuracy is {accuracy(rows, architecture, 'direct_q4'):.2f}\\% "
            f"and two-pass four-bit accuracy is {accuracy(rows, architecture, 'proposed_q4_s2'):.2f}\\%, "
            f"a paired change of {pair['delta_pp']:+.2f} percentage points "
            f"(95\\% confidence interval {pair['paired_bootstrap95_low_pp']:.2f}--{pair['paired_bootstrap95_high_pp']:.2f})."
        )
    template = r"""\subsection{Extension to Deeper Residual Networks on CIFAR-10}
\label{subsec:resnet_extension}

To evaluate the method beyond the original shallow networks, we add
CIFAR-10~\cite{krizhevsky2009cifar} experiments using deep residual
networks~\cite{he2016resnet}.  We use one released pretrained checkpoint
each for CIFAR-10 ResNet-20 and ResNet-56~\cite{chen2026cifar_models},
without additional training or quantization-aware fine-tuning.
The extension applies the materialized effective-matrix evaluation to
all 21 and 57 convolution operators, respectively, including the two
learned projection shortcuts in each network, and to each network's
final fully connected classifier.  The nominal network depths exclude
these shortcut projections.  Batch normalization in evaluation mode,
ReLU, residual addition, and pooling remain digital FP32 operations.

Each unfolded convolution patch is treated as one input vector in
Eqs.~\eqref{eq:bfp_scale}--\eqref{eq:adc_quantized_accumulation}.
Its residual passes have separate power-of-two input scales, and all
passes reuse the same weight matrix.  We use the original symmetric
signed quantizer, a single layer-wide maximum-absolute-value weight
scale at $q_w=6$, and a bias added once after digital accumulation.
Direct inference uses $s_x=1$ and the proposed mode uses $s_x=2$.

ADC calibration uses the first 2,048 images of the official training
set in dataset order, without augmentation.  The observer executes
$q_x=q_w=6$, $s_x=2$ input decomposition, collects every absolute
pre-ADC partial component, and sets one full scale per layer to the
exact 99.9th percentile.  As in the original materialized artifact,
ADC quantization is bypassed during observation; the quantile is
computed from pre-ADC values.  The resulting scales are frozen and
shared by all tested fixed-ADC modes.  No test image is used for
range selection or parameter tuning.  All conditions use the same
checkpoint, preprocessing, and complete 10,000-image official test set.

\begin{table}[!t]
  \centering
  \caption{CIFAR-10 top-1 test accuracy (\%) on all 10,000 test images.
  One pretrained checkpoint is used per architecture.  Direct uses
  $s_x=1$; the two-pass mode uses $s_x=2$.  All quantized rows use
  $q_w=6$.  The weight-only row retains FP32 inputs and readout.}
  \label{tab:cifar10_resnet_extension}
  \begin{tabular}{lrr}
    \hline
    Mode & ResNet-20 & ResNet-56 \\
    \hline
@TABLE@
    \hline
  \end{tabular}
\end{table}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{fig/resnet/accuracy_resnet.pdf}
  \caption{CIFAR-10 accuracy of the deeper-network extension, with
  all convolution and classifier operators evaluated.  Direct and
  two-pass modes share six-bit weights and the same training-calibrated
  ADC ranges.  Error bars are 95\% Wilson intervals over test images
  conditional on one pretrained checkpoint, not variability across
  training seeds.}
  \label{fig:cifar10_resnet_extension}
\end{figure*}

Table~\ref{tab:cifar10_resnet_extension} and
Fig.~\ref{fig:cifar10_resnet_extension} report the six evaluated conditions.
@RESULTS@
The paired intervals use 20,000 bootstrap resamples of joint correctness
outcomes for the same test images (seed 20261129).  They quantify test-image
sampling uncertainty conditional on the checkpoint and frozen calibration;
they do not estimate variation across training seeds or calibration sets.
@FIVEBIT@

These experiments extend the algorithm-level evidence to deeper
convolutional and residual computation.  They do not constitute
phase-compiled or device-noise simulations: each full convolution
reduction is represented by one logical effective matrix, without
physical MZI tiling.  There is no fundamental algorithmic restriction
to the sizes of the original networks, but implementation cost and
error accumulation depend on the architecture and hardware mapping.
ImageNet-scale workloads, BERT and other Transformer networks, and
physical mesh compilation and tiling remain untested here.  No hardware
latency or energy advantage is inferred from these accuracy experiments.

"""
    return template.replace("@TABLE@", table).replace("@RESULTS@", "\n".join(results_prose)).replace("@FIVEBIT@", five_bit_comparison(rows, latex=True))


def make_response(rows, comparisons):
    lines = [
        "Reviewer comment: The evaluation relies on small networks such as MNIST and Fashion-MNIST. Prior photonic systems have demonstrated ResNet, BERT, and CIFAR-10; is there a restriction preventing more meaningful simulation benchmarks?",
        "",
        "Response:",
        "Thank you for this comment. We agree that the original shallow-network experiments were insufficient to establish applicability to deeper networks. There is no fundamental algorithmic restriction to those network sizes: input residual decomposition operates on a fixed linear operator, and a convolution can be expressed as matrix-vector products on unfolded input patches. However, deeper networks introduce accumulated quantization error, normalization, and residual paths, so their behavior requires direct evaluation rather than an extrapolation from the original workloads.",
        "",
        "We have therefore added actual end-to-end CIFAR-10 experiments with released pretrained ResNet-20 and ResNet-56 checkpoints. All convolution operators are evaluated, including projection shortcuts: 21 convolutions plus one classifier for ResNet-20, and 57 convolutions plus one classifier for ResNet-56. We use one checkpoint per architecture without additional training or quantization-aware fine-tuning. Batch normalization, residual additions, ReLU and pooling remain digital FP32 operations.",
        "",
        "The new experiments preserve the original precision-recovery protocol. The effective weights use symmetric six-bit quantization with one scale per layer; each convolution patch has its own power-of-two BFP input scale. A single ADC range per layer is calibrated from the first 2,048 official training images at six-bit input/weight precision and two residual passes. The range is the exact 99.9th percentile of all absolute pre-ADC partial values; ADC quantization is bypassed during this observation, matching the original artifact. These ranges are then frozen across all test images and compared modes. Bias is added once after the independently digitized partial outputs have been accumulated.",
        "",
        "For each architecture we evaluate the same complete 10,000-image official test set in six conditions: FP32, six-bit weights only, Direct q4, two-pass q4, Direct q5, and Direct q6. The following changes are measured relative to the same-checkpoint Direct q4 baseline:",
        "",
    ]
    for architecture, depth in [("resnet20", 20), ("resnet56", 56)]:
        pair = comparisons[(architecture, "q4_two_vs_one")]
        lines.append(f"- ResNet-{depth}: {accuracy(rows, architecture, 'direct_q4'):.2f}% to {accuracy(rows, architecture, 'proposed_q4_s2'):.2f}%, a change of {pair['delta_pp']:+.2f} percentage points (paired 95% bootstrap CI {pair['paired_bootstrap95_low_pp']:.2f} to {pair['paired_bootstrap95_high_pp']:.2f} points). The FP32 reference is {accuracy(rows, architecture, 'fp32'):.2f}%.")
    lines += [
        "",
        "The confidence intervals use 20,000 paired bootstrap resamples of the joint correctness outcomes on the same images. They describe test-image sampling uncertainty conditional on the chosen checkpoint and calibration, not variability across training seeds. " + five_bit_comparison(rows),
        "",
        "We have added the new subsection, accuracy table, figure, calibration details and limitations, and have updated the abstract, contribution list and conclusion. The original ten simulator-workload comparisons are retained as a separate evidence set. The ResNet extension is an effective-matrix simulation aligned with the original TorchONN materialized path; it does not claim physical MZI phase compilation, finite-mesh tiling, device-noise robustness, or a hardware latency/energy advantage. ImageNet-scale workloads and BERT/other Transformers remain untested, and this limitation is now explicit. The new experiment directly addresses the depth and convolutional-workload concern within the stated simulation scope.",
    ]
    return "\n".join(lines) + "\n"


def make_summary_ja(rows, comparisons):
    empirical_ja = ("追加実験で深い畳み込み・残差ネットワークでも精度回復を実測した"
                    if all(delta(rows, architecture) > 0 for architecture in ARCHITECTURES)
                    else "追加実験で深い畳み込み・残差ネットワークにおける効果を比較した")
    lines = [
        "追加評価：CIFAR-10 / ResNet-20・ResNet-56",
        "",
        "両モデルについて、同じ学習済みcheckpointとCIFAR-10公式テスト10,000画像を用い、FP32、重み6bitのみ、Direct q4、q4 2パス、Direct q5、Direct q6の6条件を評価しました。ResNet-20は畳み込み21個＋全結合1個、ResNet-56は畳み込み57個＋全結合1個を対象とし、射影shortcutも含めています。追加学習・QATは実施していません。",
        "",
    ]
    for architecture, depth in [("resnet20", 20), ("resnet56", 56)]:
        pair = comparisons[(architecture, "q4_two_vs_one")]
        lines += [
            f"ResNet-{depth}",
            f"  FP32：{accuracy(rows, architecture, 'fp32'):.2f}%、重み6bitのみ：{accuracy(rows, architecture, 'weight6_only'):.2f}%",
            f"  Direct q6：{accuracy(rows, architecture, 'direct_q6'):.2f}%、Direct q5：{accuracy(rows, architecture, 'direct_q5'):.2f}%",
            f"  Direct q4：{accuracy(rows, architecture, 'direct_q4'):.2f}% → q4 2パス：{accuracy(rows, architecture, 'proposed_q4_s2'):.2f}%",
            f"  同一画像上の精度差：{pair['delta_pp']:+.2f}ポイント、paired bootstrap 95%区間：{pair['paired_bootstrap95_low_pp']:.2f}〜{pair['paired_bootstrap95_high_pp']:.2f}ポイント",
            "",
        ]
    gaps = [accuracy(rows, architecture, "direct_q5") - accuracy(rows, architecture, "proposed_q4_s2") for architecture in ARCHITECTURES]
    if all(gap > 0 for gap in gaps):
        lines.append(f"2パスq4はDirect q5を下回り、残差はResNet-20で{gaps[0]:.2f}ポイント、ResNet-56で{gaps[1]:.2f}ポイントです。入力の精度回復だけでは、重み・ADCの誤差は解消しません。")
    else:
        lines.append(f"2パスq4とDirect q5の差は、ResNet-20で{-gaps[0]:+.2f}ポイント、ResNet-56で{-gaps[1]:+.2f}ポイントです。この関係は今回のcheckpoint・校正条件で得られた結果です。")
    lines += [
        "",
        "校正には公式学習データの先頭2,048画像を使い、入力・重み6bit、2パス、ADCバイパス観測で得たpre-ADC成分の絶対値の厳密な99.9百分位点を採用しました。各層1個のADCレンジを全テスト・全比較条件で固定し、BFPスケールは畳み込みパッチごとに計算しています。BN、残差加算、ReLU、poolingはFP32です。",
        "",
        "査読への主張は、「小規模ネットワークに限定される原理的な制約はなく、" + empirical_ja + "」です。ただし、ここでの実測は数値シミュレーションの実行結果です。MZI位相コンパイル、物理タイル分割、デバイス雑音、実機の電力・遅延は評価していません。ImageNet、BERT、他のTransformerは今回未評価です。",
        "",
        "各アーキテクチャ1 checkpointであり、信頼区間はテスト画像の標本変動を表します。学習seedや校正データの変更に対する再現性を示す区間ではありません。3パス、q3、ideal-ADC診断はコード上の任意条件として残し、今回の最終評価は上記6条件です。",
    ]
    return "\n".join(lines) + "\n"


def make_main(original: str, section: str, rows):
    if "subsec:resnet_extension" in original:
        raise RuntimeError("Input already contains this extension; use the untouched source/main.tex")
    text = replace_once(original, r"\section{Discussion}", section + r"\section{Discussion}", "Discussion section")
    abstract_anchor = "and 1.56--5.30 points in an in-house complex MZI simulator.  \n"
    text = replace_once(text, abstract_anchor, abstract_anchor + empirical_sentence(rows) + "\n", "abstract original-ten sentence")
    # Keep the original five-workload observation explicitly distinct from the
    # added ResNet results, rather than silently broadening the old claim.
    original_abstract_claim = "Accordingly, the two-pass mode recovers part, but not all, of the observed gap to Direct five-bit inference."
    text = replace_once(text, original_abstract_claim,
                        "In the original five-workload evaluation, the two-pass mode recovers part, but not all, of the observed gap to Direct five-bit inference.",
                        "abstract five-workload scope")
    old_calibration = (
        "training examples.  Calibration runs the normalized BFP path with\n"
        "$(q_x,q_w,q_y)=(6,6,6)$ and $s_x=2$, collects absolute pre-ADC partial\n"
        "components, and sets each layer full scale $A_\\ell$ to their 99.9th\n"
        "percentile.  The resulting range is then frozen and reused by Direct\n"
    )
    new_calibration = (
        "training examples.  Calibration runs the normalized BFP path with\n"
        "$q_x=q_w=6$ and $s_x=2$ and collects absolute pre-ADC partial\n"
        "components with ADC quantization bypassed during observation.\n"
        "Each layer full scale $A_\\ell$ is set to their 99.9th percentile.\n"
        "The resulting range is then frozen and reused by Direct\n"
    )
    text = replace_once(text, old_calibration, new_calibration, "original observer calibration clarification")
    text = replace_once(
        text,
        "For every checkpoint, fixed ADC ranges are calibrated from the first 2,048\ntraining examples.",
        "For every checkpoint in the original five-workload evaluation, fixed ADC\nranges are calibrated from the first 2,048 training examples.",
        "original Setting workload scope",
    )
    contribution_anchor = "    \\item We give an error budget that separates the weight-, input-, and\n"
    contribution = (
        "    \\item We extend the effective-matrix evaluation to all convolution\n"
        "    and classifier operators in CIFAR-10 ResNet-20 and ResNet-56,\n"
        "    using one pretrained checkpoint per architecture and the full\n"
        "    10,000-image test set with training-calibrated fixed ADC ranges.\n"
        "    " + empirical_sentence(rows) + "\n\n"
    )
    text = replace_once(text, contribution_anchor, contribution + contribution_anchor, "contribution insertion")
    conclusion_anchor = "tradeoff for fixed four-bit interfaces rather than a total-energy advantage.\n"
    text = replace_once(text, conclusion_anchor, conclusion_anchor + empirical_sentence(rows) + "\n", "conclusion insertion")
    old_limit = ("MNIST, Fashion-MNIST, and RadChar-Small use one checkpoint each; broader\n"
                 "multi-seed and larger-network studies are needed.")
    new_limit = ("MNIST, Fashion-MNIST, and RadChar-Small use one checkpoint each, and the\n"
                 "added CIFAR-10 ResNet-20 and ResNet-56 experiments likewise use one\n"
                 "pretrained checkpoint per architecture.  Their paired confidence intervals\n"
                 "quantify test-image sampling uncertainty, not training-seed robustness.\n"
                 "Broader multi-seed studies, ImageNet-scale and Transformer workloads\n"
                 "including BERT, and physical MZI compilation and finite-mesh tiling\n"
                 "remain future work.")
    text = replace_once(text, old_limit, new_limit, "larger-network limitation")
    old_clip1 = ("stored layer parameter fixed before testing.  The observed clipping rates\n"
                 "below 0.24\\% indicate that a single range per layer can cover the evaluated\n"
                 "workloads without per-example gain control.")
    new_clip1 = ("stored layer parameter fixed before testing.  In the original five-workload\n"
                 "experiments, the observed clipping rates below 0.24\\% indicate that a\n"
                 "single range per layer can cover those workloads without per-example\n"
                 "gain control.  This clipping bound is not asserted for the added ResNet\n"
                 "experiments.")
    text = replace_once(text, old_clip1, new_clip1, "first original clipping scope")
    old_clip2 = ("$\\Delta W_w$ as static, and assumes the ADC does not clip; the measured\n"
                 "clipping rates below $0.24\\%$ make the last assumption reasonable for the\n"
                 "four-bit operating point but not for the three-bit stress test.")
    new_clip2 = ("$\\Delta W_w$ as static, and assumes the ADC does not clip; in the original\n"
                 "five-workload experiments, measured clipping rates below $0.24\\%$ make\n"
                 "the last assumption reasonable for the four-bit operating point but not\n"
                 "for the three-bit stress test.  The added ResNet results are empirical\n"
                 "fixed-ADC measurements and do not inherit this clipping bound.")
    text = replace_once(text, old_clip2, new_clip2, "second original clipping scope")
    text = replace_once(text, r"\bibliography{refs,refs_har_isolet,refs_fixed_adc}",
                        r"\bibliography{refs,refs_har_isolet,refs_fixed_adc,refs_resnet}", "bibliography list")
    # This exact line excludes the already commented [normalem] alternative.
    text = replace_once(text, "\n\\usepackage{ulem}\n", "\n\\usepackage[normalem]{ulem}\n", "ulem typography")
    return text


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--source", type=Path, default=root / "manuscript" / "original_main.tex")
    parser.add_argument("--output", type=Path, default=root / "manuscript")
    args = parser.parse_args()
    rows, comparisons, configurations, manifest = load_verified(args.results)
    figure = args.results / "accuracy_resnet.pdf"
    if not figure.exists():
        raise RuntimeError("The completed six-condition accuracy figure is missing")
    bibliography = args.output / "refs_resnet.bib"
    bib_text = bibliography.read_text(encoding="utf-8")
    for key in ["he2016resnet", "krizhevsky2009cifar", "chen2026cifar_models"]:
        if not re.search(r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,", bib_text):
            raise RuntimeError(f"Required verified bibliography key missing: {key}")
    source_hash = sha256(args.source)
    original = args.source.read_text(encoding="utf-8")
    section = make_section(rows, comparisons)
    updated = make_main(original, section, rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "additional_resnet_section.tex").write_text(section, encoding="utf-8")
    (args.output / "reviewer_response.txt").write_text(make_response(rows, comparisons), encoding="utf-8")
    (args.output / "summary_ja.txt").write_text(make_summary_ja(rows, comparisons), encoding="utf-8")
    destination = args.output / "main_with_resnet.tex"
    destination.write_text(updated, encoding="utf-8")
    figure_dir = args.output / "fig" / "resnet"
    figure_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(figure, figure_dir / "accuracy_resnet.pdf")
    if figure.with_suffix(".png").exists():
        shutil.copy2(figure.with_suffix(".png"), figure_dir / "accuracy_resnet.png")
    notes = [
        "Manuscript generation notes",
        "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        f"Original source: {args.source.resolve()}",
        f"Original SHA-256: {source_hash}",
        f"Generated main SHA-256: {sha256(destination)}",
        f"Analysis manifest SHA-256: {sha256(args.results / 'analysis_manifest.json')}",
        "",
        "The original source file is unchanged. The generated copy adds the CIFAR-10 ResNet subsection, six-condition table and figure, measured abstract/contribution/conclusion statements, and revised limitations. Original ten simulator-workload claims remain a separate evidence set.",
        "The two existing clipping-rate statements below 0.24% are explicitly restricted to the original five-workload experiments; the ResNet results do not inherit that bound.",
        "The original Setting calibration prose is clarified to qx=qw=6, sx=2 with ADC quantization bypassed during observation, as verified in the original materialized artifact source. This corrects the ineffective nominal qy=6 description; it does not change the protocol, training subset, percentile or frozen-range comparisons.",
        "Typography-only change: usepackage{ulem} becomes usepackage[normalem]{ulem}. This preserves sout while restoring ordinary emphasis and preventing inherited bibliography underlining/overfull problems.",
        "The existing bibliography placeholders ADD_thermo_optic and ADD_highspeed_bits remain in the generated source. They came from the supplied original manuscript and have not been replaced with guessed references. They require author-supplied verified references before submission.",
        "New verified references are loaded from refs_resnet.bib. Full model/source/checkpoint hashes are retained in the evaluation configuration files.",
        "The final delivered evaluation includes six conditions per architecture on all 10,000 test images. Three-pass, q3 and ideal-ADC modes are supported optional extensions outside this delivery.",
        "BERT, ImageNet-scale workloads, physical MZI phase compilation and tiling, and hardware energy/latency have not been evaluated in this extension.",
    ]
    (args.output / "manuscript_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    if sha256(args.source) != source_hash:
        raise RuntimeError("Original manuscript changed unexpectedly")
    print(json.dumps({"status": "generated", "output": str(args.output.resolve()),
                      "source_sha256": source_hash, "full_test_conditions": 12,
                      "manuscript": str(destination.resolve())}), flush=True)


if __name__ == "__main__":
    main()
