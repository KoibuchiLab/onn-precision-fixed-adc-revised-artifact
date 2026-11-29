# Artifact contents and evidence map

Public repository: [KoibuchiLab/onn-precision-fixed-adc-artifact](https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact)

| Evidence | Artifact location |
|---|---|
| In-house fixed-range implementation | `code/inhouse/onn.c` |
| In-house evaluation and training runners | `code/inhouse/scripts/` |
| TorchONN-facing fixed-range wrappers and runners | `code/torchonn/Torchonn.py`, `code/torchonn/src/` |
| Native TorchONN runner | `code/torchonn/Torchonn_fixed_adc_har_isolet.py` |
| Independent effective-weight cross-check | `code/torchonn/Torchonn_fixed_adc_materialized.py` |
| Fixed ADC/BFP unit tests | `code/torchonn/tests/` |
| Exact evaluated checkpoints | `checkpoints/inhouse/`, `checkpoints/torchonn/` |
| Per-checkpoint calibration and ADC statistics | `results/fixed_adc_bfp_20260810/` |
| Three-bit `s_x=3` extension and rerun controls | `results/fixed_adc_bfp_20260810/q3_sx3_extension_20260811/` |
| Native-vs-materialized validation | `results/native_torchonn_validation/` |
| Earlier aligned evaluation evidence | `results/clean/`, `results/recovery/`, `results/algorithm_reference/`, `results/awgn/` |
| Figure-generation programs | `scripts/figures/` |
| Environment and provenance | `environment/`, `provenance/` |
| Repository license | `LICENSE` |
| Third-party notices and license texts | `THIRD_PARTY_NOTICES.md`, `LICENSES/` |
| Generated file/checkpoint inventory | `ARTIFACT_MANIFEST.json`, `CHECKPOINT_INVENTORY.csv` |
| Whole-artifact hashes | `SHA256SUMS_BASELINE.csv`, `SHA256SUMS.csv` |

## Publication-file boundary

Manuscript sources, bibliography files, compiled PDFs, and final rendered
figures are intentionally not distributed in this repository. The paper itself
is managed separately from the executable and result artifact.

## Evaluated checkpoint configurations

Each simulator contributes nine configurations: MNIST, Fashion-MNIST,
RadChar-Small, UCI HAR seeds 0--2, and ISOLET seeds 0--2. The artifact checks
these configuration directories and retains an exact per-file inventory.

## Reproducibility boundary

The repository redistributes authors' simulator source, model checkpoints,
fitted preprocessors, result files, evaluation scripts, and provenance.  The
immutable `SHA256SUMS_BASELINE.csv` records the original public snapshot;
`SHA256SUMS.csv` contains later additions and overriding hashes.  The verifier
merges them in that order.  The
upstream TorchONN and pyutility source trees are not vendored.  The setup helper
checks out their exact evaluated revisions into an ignored external directory.
Third-party raw datasets remain outside GitHub. Dataset acquisition and
preprocessing scripts, split definitions, and archive hashes are included so
that eligible users can reconstruct the inputs under the original licenses.

## Licensing boundary

Unless otherwise noted, author-developed contents are distributed under the MIT
License in `LICENSE`, with:

`Copyright (c) 2026 The onn-precision-fixed-adc-artifact authors`

TorchONN and pyutility retain their upstream MIT licenses and copyright notice.
See `THIRD_PARTY_NOTICES.md` and `LICENSES/` for the pinned revisions and full
license texts.  No rights in third-party datasets are granted by this
repository.
