# Fixed-range ONN precision-recovery: major-revision artifact (2026-11-30)

**Companion reproducibility archive for the revised seven-workload study** of
*Fixed-Range Precision Recovery via Weight-Stationary Input Decomposition in MZI-Based Optical Neural Networks*.

This is the **revision** of the public [five-workload artifact](https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact) (original checkpoints and earlier fixed-ADC results). The previous repository is left unchanged. The revised manuscript resides in the authors' Dropbox and is **not distributed in this repository**, as with the original artifact.

## Scope

- Seven tasks: MNIST, Fashion-MNIST, RadChar-Small, UCI HAR, ISOLET, CIFAR-10 ResNet-20, and ResNet-56.
- Two simulator paths: **TorchONN-compatible effective-matrix PyTorch path** (not new native TorchONN execution for ResNet), and independent **in-house native 32-port phase-compiled MZI USV-tile path**.
- Clean, training-calibrated frozen ADC ranges and a **measurement-informed MIT/NTT static amplitude-error proxy**, not a complete physical detector/noise/drift model.
- Direct q=3/4/5/6 and proposed 2/3-pass q=3/4; 4-bit two-pass versus 4-bit Direct is the primary comparison.
- ResNet: every convolution/learned projection/classifier, official 10,000-image CIFAR-10 test set, one pretrained checkpoint per architecture. Three deterministic static gain realizations 2026112901/02/03 per error condition.
- Frozen input calibration from 2,048 training images, unchanged across compared modes. Digital BN/ReLU, skip adds and pooling are not simulated optically.

**Main finding:** 28/28 paired workload/path/environment mean differences at q4 are positive. All 28 q4 two-pass results remain below Direct q5; no energy, throughput or native device-level advantage is established.

## Directory guide

- `resnet_mit_ntt_revision/README_protocol.txt`, `protocol.json`: frozen protocol, caveats and exact evaluation contract.
- `resnet_mit_ntt_revision/gain_common.py`: exact deterministic NTT empirical gain sampler with source SHA-256 checks.
- `resnet_mit_ntt_revision/native/`: in-house compiled-MZI forward model, C gain kernel, validator and inference runner.
- `resnet_mit_ntt_revision/materialized/`: TorchONN-compatible PyTorch convolution/effective-matrix runner and validators.
- `resnet_mit_ntt_revision/analysis/`: the exact source CSVs for reported conditions, paired gains and audit hashes.
- `resnet_mit_ntt_revision/build_figures.py`, `export_table.py`: plots and Table II generation. Derived PDFs are in `figures/`.
- `inhouse_resnet_revision/`, `resnet_revision/`: archived source scripts and calibration/code metadata, where included.
- `inhouse_empirical_revision/noise_sources/`: provenance for the original Stanford and MIT/NTT datasets (Stanford remains supplementary, *not* measured for ResNet).
- `legacy-reference/`: upstream baseline artifact's README and license notices. Original five-task checkpoint files and validation materials are in [the previous repository](https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact).

## Measurement-informed static gain

Public source: Bandyopadhyay *et al.*, *Nature Photonics* (2024), [paper DOI](https://doi.org/10.1038/s41566-024-01567-z), [Figshare data DOI](https://doi.org/10.6084/m9.figshare.27174468.v1). A frozen `float64` pool of 15,000 diagonal amplitude-retention values, `g = sqrt(P_jj)` for corrected normalized optical intensities, is sampled with replacement **without** normalization or tuning against ResNet accuracy. Its archive SHA-256 is `954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0`.

The same gain per output channel (effective-matrix) or tile-port (in-house; shared over I/Q) is held fixed across image, q and pass, and applied **before** the frozen ADC. It is a static amplitude-error proxy; it does *not* individually represent shot/detector noise, global insertion loss, time-varying drift, phase errors, laser fluctuation, or coherent cross-port correlations. Do not call it a comprehensive noise validation.

## External large MZI cache and prediction archive (Dropbox)

[Public Dropbox folder for the large reproducibility archive](https://www.dropbox.com/scl/fo/jxjyr2hr3ptehcwrrqiev/AAESb4x6Z8lwLK-h7shZm0U?rlkey=x6i5mn4ya23w5a6wpk34gymqc&dl=0).

The planned downloadable file in that folder is
`onn_precision_MZI_caches_predictions_20261130.zip` (110.34 MiB;
SHA-256 `9200a7687aa2b7201dcdc81159c5d077a83ac5ecd0158a5db62340bc06c63bd7`).
It contains 1,780 archived files, including compiled MZI phase-mesh caches,
full held-out prediction arrays, calibration records, gain realizations,
run logs and integrity manifests for the revised experiment suite. It omits
raw third-party datasets and underlying measurement-source files. The ZIP
supplements the GitHub sources and the original five-workload repository;
it is not by itself a standalone installation.

**Availability note (2026-11-30):** The Dropbox folder was empty when this
README link was added. The upload has not yet been verified. Do not cite the
Dropbox archive as accessible until the named ZIP appears in that folder and
its SHA-256 matches the value above. The authors can place the downloaded
ZIP there using Dropbox sync or the Dropbox web interface. This note should
be updated after upload verification.

## Reproduction

**After cloning:** Run `python3 scripts/restore_model_weights.py` to restore the pinned ResNet-56 model from its five Git-tracked chunks, verify both checkpoints against their recorded SHA-256 hashes, and populate the in-house model directory. The compiled phase6 mesh caches and their original frozen ADC calibration records are not contained in this light-weight Git checkout; use the full authors' archived bundle or regenerate and validate them with the included sources.


1. Clone the [original five-workload artifact](https://github.com/KoibuchiLab/onn-precision-fixed-adc-artifact) for original checkpoint and preprocessing records; checkout the original archival snapshot and verify its checksum inventory.
2. Install Python, PyTorch, NumPy, Matplotlib, and GCC/OpenMP per the exact `resnet_mit_ntt_revision/README_protocol.txt` and the source `README.txt` in the complete local archive. The executed environment used Python 3.12.14, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.3.5; CPU-only inference.
3. Fetch CIFAR-10 using `inhouse_resnet_revision/prepare_data.py`. Verify the official tar SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` and test_batch SHA-256 `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831`.
4. Verify the supplied compiled mesh transfer and fixed ADC calibration hashes against `resnet_mit_ntt_revision/analysis/analysis_manifest.json`. For exact re-execution the original archived **compiled phase6 MZI tile caches**, fixed calibration and checkpoint data are required; the GitHub source-only checkout does **not** include the large caches or full prediction archives. Obtain/compile these from the complete authors' archived revision bundle and its `inhouse_resnet_revision` toolchain.
5. Run the appropriate `resnet_mit_ntt_revision/native/evaluate_native_noise.py` or `materialized/evaluate.py` with the documented CLI; summarize with `analyze_results.py` and regenerate the figures with `build_figures.py`. See `resnet_mit_ntt_revision/README_protocol.txt` and the locally archived `resnet_mit_ntt_revision` tree for file location assumptions.

**Publication of the code and aggregate results does not imply that GitHub alone contains every binary needed to replay the full 112-condition sweep.** Original full records and large phase-compiled caches remain in the separate complete revision archive, while the analysis CSV/JSON and selected model checkpoints are included here. The model license and third-party notices are retained; CIFAR-10 input images and raw Stanford/NTT source HDF5 files are not redistributed.

## Key accuracy (MIT/NTT q4, 1-pass → 2-pass, percent; mean over 3 fixed gain realizations)

| Path | ResNet-20 | ResNet-56 |
|---|---|---|
| TorchONN-compatible | 76.20 → 85.13 (+8.93 pp) | 82.72 → 88.99 (+6.27 pp) |
| in-house MZI tiles | 70.32 → 77.40 (+7.08 pp) | 81.13 → 86.52 (+5.39 pp) |

For 1-replicate clean results, display only point estimates, *not* an estimated standard deviation. See `resnet_mit_ntt_revision/analysis/combined_primary_summary.csv` and `combined_primary_paired_gains.csv` for exact entries and replication policy.

## License / provenance

Author-developed files are published under the original artifact's license as retained under `legacy-reference/LICENSE`, subject to the third-party notices in `legacy-reference/THIRD_PARTY_NOTICES.md`. Model weights have their own license in `inhouse_resnet_revision/assets/CIFAR_MODEL_LICENSE`. The externally measured source data are credited by DOI, and the raw dataset is not vendored.
