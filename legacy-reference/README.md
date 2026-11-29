# Fixed-range ADC five-workload artifact (2026-08-11)

This public repository is the archival artifact accompanying the
manuscript *Fixed-Range Precision Recovery via Weight-Stationary Input
Decomposition in MZI-Based Optical Neural Networks*.  The evaluated workloads
are MNIST, Fashion-MNIST, RadChar-Small, UCI HAR, and ISOLET.  It contains
machine-readable results, author-developed simulator sources and TorchONN-facing
wrappers, evaluated checkpoints, calibration data, tests, environment records,
and cryptographic provenance needed to audit the reported fixed-range results.
Manuscript sources and compiled publication files are intentionally not
distributed here.

Public repository: [KoibuchiLab/onn-precision-fixed-adc-artifact](https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact).

## Evaluation contract

- The MZI-side weight setting is held at nominal `q_w=6` within each
  simulator.
- Input and output-interface precision are matched: `q_y=q_x`.
- Direct inference uses the same power-of-two block-floating-point input front
  end with `s_x=1`.
- The proposed method uses `s_x=2`; `s_x=3` is an auxiliary operating point.
- Every ADC full scale is calibrated from training examples only, frozen per
  checkpoint and layer, and reused by all compared modes.
- Each photonic partial is quantized by the fixed-range ADC before xPU
  accumulation.
- Paired comparisons reuse the same checkpoint and held-out test set.
- MNIST, Fashion-MNIST, and RadChar-Small use one checkpoint per simulator.
  UCI HAR and ISOLET use checkpoint seeds 0--2.
- Absolute accuracies are not compared between TorchONN and the in-house
  complex MZI simulator because their networks and weight quantizers differ.

## Artifact implementations

### In-house C simulator

`code/inhouse/onn.c` is the evaluated C implementation.  Relative to the
older oracle-ranging path, it adds:

- training-calibrated, layer-shared fixed ADC ranges;
- observation, frozen-range, and legacy dynamic-range modes;
- independent ADC quantization of every residual pass;
- per-layer clipping-rate and SQNR accounting;
- power-of-two block-floating-point input residuals; and
- runners for the legacy three workloads and the three-seed HAR/ISOLET
  protocol.

`code/inhouse/SOURCE_VERSION.md` records the implementation provenance and
entry points.  No prebuilt executable is distributed; build it from the
supplied source and `Makefile` for the target environment.

### TorchONN-facing implementation

The upstream TorchONN package is not vendored in this repository.  Files under
`code/torchonn/` are author-developed experiment runners, wrappers, tests, and
extensions that use the upstream TorchONN API.  The principal runner is
`code/torchonn/Torchonn.py`, with the artifact model and quantized linear path
in `code/torchonn/src/torchonn_train_quant_safe_base_qat_kmnist_v2.py`.
The fixed-range runners are `Torchonn_fixed_adc_legacy.py` and
`Torchonn_fixed_adc_har_isolet.py`.  `Torchonn_fixed_adc_materialized.py`
provides an independent effective-weight cross-check.  Regression tests are
under `code/torchonn/tests/`.

The setup helper checks out upstream TorchONN revision
`ed04f35f25617b4fbd6ffef13847f9e1ad45dd11` and pyutility revision
`d50134f6c4476f73da1f3585c781ddeb4c222e57`.  The native validation executes
TorchONN's `MZIBlockLinear` path.  Across 66 HAR/ISOLET seed--mode conditions,
native and materialized implementations agree to a maximum absolute accuracy
difference of `4.933e-11`.

## Checkpoints

`checkpoints/` contains all nine evaluated model/seed configurations for each
simulator:

- MNIST: one checkpoint;
- Fashion-MNIST: one checkpoint;
- RadChar-Small: one checkpoint;
- UCI HAR: seeds 0, 1, and 2; and
- ISOLET: seeds 0, 1, and 2.

The in-house HAR/ISOLET directories additionally include the corresponding
PyTorch state, exported binary weights, training history, metadata, and fitted
preprocessor.  `CHECKPOINT_INVENTORY.csv`, generated from the repository tree,
records every checkpoint-related file, size, Git blob identifier, and SHA-256.

## Results and artifact structure

- `results/fixed_adc_bfp_20260810/`: frozen-range calibration outputs,
  clipping/SQNR statistics, raw and summarized fixed-ADC results, and build
  provenance.
- `results/fixed_adc_bfp_20260810/q3_sx3_extension_20260811/`: the added
  three-pass, three-bit stress-test outputs for all five workloads and both
  simulators, together with the rerun Direct and two-pass controls, paired
  gains, logs, and the exact combined CSV used by Fig. 3(c,d).  The rerun
  Direct/two-pass accuracies reproduce the previously retained values to a
  maximum absolute difference of `3.69e-11`.
- `results/native_torchonn_validation/`: native TorchONN outputs,
  independently materialized outputs, and their numerical comparison.
- `results/clean/`, `results/recovery/`, `results/algorithm_reference/`, and
  `results/awgn/`: earlier aligned five-workload evidence retained for
  provenance; the primary fixed-range analysis uses the fixed-ADC result set.
- `scripts/figures/`: figure-generation source.
- `environment/` and `provenance/`: evaluated runtime information, checkpoint
  maps, and audit records.
- `ARTIFACT_MANIFEST.json`, `SHA256SUMS_BASELINE.csv`, and
  `SHA256SUMS.csv`: generated inventory and layered whole-artifact checksums.

## Verification

The validation scripts check result schemas, protocol constraints, evaluated
checkpoint inventories, provenance fingerprints, and the layered SHA-256 inventories.
Paper sources, bibliography files, compiled PDFs, and final rendered figures
are intentionally excluded from this public artifact.

## Licensing

Unless otherwise noted, author-developed contents of this repository are
licensed under the MIT License; see `LICENSE`.

Copyright (c) 2026 The onn-precision-fixed-adc-artifact authors

TorchONN and pyutility are obtained separately and remain under their upstream
MIT licenses.  Their evaluated revisions, copyright notices, and complete
license texts are recorded in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.
No upstream TorchONN or pyutility source tree is committed to this repository.

## Dataset availability

Third-party raw datasets are not redistributed in the GitHub repository.
Acquisition and preprocessing scripts, split definitions, archive hashes, and
the fitted preprocessors required to audit the reported runs are retained.
Prepared inputs are not redistributed.  Dataset licenses remain with their
original publishers, and the repository's MIT License does not grant rights in
third-party datasets.

This repository is the public archival snapshot of the evaluated artifact.
