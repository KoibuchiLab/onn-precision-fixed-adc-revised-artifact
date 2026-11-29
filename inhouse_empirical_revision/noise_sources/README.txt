EMPIRICAL SOURCES FOR THE ORIGINAL NATIVE COMPLEX-ONN EVALUATION
Source selection and extraction frozen before the new native inference runs.

1. PURPOSE AND SCOPE

These files transfer two public experimental measurement distributions to the
original native complex ONN used in the five-workload evaluation. They extend
the recovered real-valued TorchONN sensitivity study. They are separate from
the CIFAR-10 ResNet tile-compilation experiment.

The two sources define distinct sensitivity scenarios. Stanford provides joint
complex output mismatch. MIT/NTT provides an intensity-derived static diagonal
amplitude-retention proxy. Neither source identifies a complete noise law for
the target processor. These files do not implement the Gaussian coupler-angle
model in QPG-MIT/meshes, and that model is not substituted for the requested
empirical sources.

Runtime inputs, with paths relative to this directory:

  stanford/residual_complex_fraction.npy
    complex128, shape (4004,), SHA-256:
    5e19cc236540ffc4c3d4152265510ac3d66d77e5b5a16c835d1ab3aae4504c5e

  mit_ntt/diagonal_amplitude_retention.npy
    float64, shape (15000,), SHA-256:
    954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0

noise_models.json defines the transfers. selected_model_inputs.json identifies
the runtime files. The evaluation protocol separately defines random seeds,
paired draw schedules and target ADC calibration; this source package contains
no target inference results and no performance-tuned noise scale.

2. STANFORD: PAI ET AL., SCIENCE (2023)

Paper: Experimentally realized in situ backpropagation for deep learning in
photonic neural networks. Science 380(6643), 398-404.
https://doi.org/10.1126/science.ade8450

Official author repository and pinned data:
https://github.com/solgaardlab/photonicbackprop
Commit 6558ca0287fb006777190e5fc6c9a011be9d352a
https://raw.githubusercontent.com/solgaardlab/photonicbackprop/6558ca0287fb006777190e5fc6c9a011be9d352a/moon_experiment_fig3_meas.p

Raw SHA-256:
755e4ba05a81939b53a03d976062edf07ff6183c0af1aab17a7fd0a75a13b079
License: MIT, with the author's original LICENSE retained in stanford/.

There are 1001 recorded first-layer evaluations, each with four complex output
channels. For each record k, extract:

  x     = experiment[k][pred][input_1][0,:]
  ideal = experiment[k][pred][forward_1][-1,0,:]
  meas  = experiment[k][meas][forward_out_1][0,:]
  e     = (meas - ideal) / norm(x,2)

Measured and predicted first-layer inputs are exactly equal in all 1001
records. Later-layer inputs differ, because the ideal network and measured
network have already propagated different preceding outputs. First-layer-only
selection avoids including those cumulative upstream differences again.

The input and ideal arrays are complex64 and the measured arrays complex128.
The extractor computes the vectorized input norm in the source complex64
arithmetic, then casts the norms to float64. This preserves exactly the earlier
real-valued extraction. No bias removal, additional phase alignment or fitted
amplitude multiplier is applied. The source is the measured-phase .meas.p
condition; the alternative .corr.p condition substitutes model-derived phases.
The distinction does not imply that the measured-phase chip was uncalibrated.

The inspected corresponding phox control implementation is pinned at
b8b1460e0f1c054911d8e7b6c7b1e9dd7e634193. Its coherent_batch reconstructs phase
relative to a reference channel, normalizes the four-output vector and restores
the input norm. Global amplitude variation/insertion loss is therefore absent
from these normalized coherent outputs. Source code URLs and the precise
interpretation are recorded in stanford/empirical_noise_metadata.json. No claim
is made that the original hardware control environment was reproduced.

Declared target transfer, before the fixed ADC:

  observed_partial[l,j] = clean_partial[l,j] + A_layer[l] * e_sample

A_layer is the frozen target ADC half-range from the separate protocol. Mapping
the source input-norm scale to that ADC half-range is an explicit dimensionless
stress assumption. Draw one whole complex entry per target output, preserving
its I/Q pairing. The native runtime may cast this pool once to complex64. Bias
and the within-entry I/Q distribution remain present.

The primary marginal resampling discards source cross-output, cross-record and
parameter-state correlations. Independence across target inputs, outputs,
layers and passes is an evaluation assumption, not a temporal-noise finding.
The source contains changing inputs and operator settings during training; its
residual is aggregate programming, optical, analyzer and readout mismatch.

Verified dimensionless pool statistics (population definitions):
  mean real              0.023235958885784686
  mean imaginary        -0.014491934537977360
  real SD                0.040471729461234424
  imaginary SD           0.090356739171446330
  RMS complex magnitude  0.102724033951529740
  I/Q correlation        0.090978886241786720

stanford/residual_complex_by_record.npy keeps the (1001,4) layout for audit;
it does not instruct the primary runtime to sample correlated four-port blocks.
stanford/residual_real_fraction.npy and first_layer_forward_pairs.npz preserve
the prior audit data. The real projection of the new complex pool exactly
equals the earlier float64 real pool. Only the flat complex pool is used by
the new Stanford native-complex scenario.

3. MIT/NTT: BANDYOPADHYAY ET AL., NATURE PHOTONICS (2024)

Paper: Single-chip photonic deep neural network with forward-only training.
Nature Photonics 18(12), 1335-1343.
https://doi.org/10.1038/s41566-024-01567-z

Official author dataset, version 1:
https://doi.org/10.6084/m9.figshare.27174468.v1
Metadata: https://api.figshare.com/v2/articles/27174468
Fig2.h5: https://ndownloader.figshare.com/files/49621587
Author plot.py: https://ndownloader.figshare.com/files/49760358
License: CC BY 4.0; see mit_ntt/ATTRIBUTION.txt.

The selected Corrected matrices array has shape (2500,6,6) and contains
measured current/intensity responses. Each programmed U receives the columns
of U-dagger; the ideal basis response is identity. Follow the authors' plot.py:

  J = maximum(raw_current, 0)
  P = J / sum(J, axis=1, keepdims=True)
  g = diagonal(sqrt(P), axis1=1, axis2=2).reshape(-1)

Axis 1 indexes output ports; each input column is normalized over output ports.
The 15000 diagonal gains are reused byte-identically from the prior study.
No mean-one renormalization is applied. Mean = 0.9892698873408184, population
SD = 0.017360885547436863, minimum = 0.78347485794117, maximum = 1.

Declared target transfer, before the fixed ADC:

  observed_partial[l,j] = g[l,j] * clean_partial[l,j]

Draw one real gain per layer/output port/realization and hold it fixed across
inputs, q, passes and methods. The same gain multiplies the real and imaginary
components. This is a static diagonal amplitude-retention proxy. Source
intensities do not identify field phases or signs, and cannot justify treating
sqrt(P)-I as signed additive complex noise. The proxy omits coherent off-diagonal
leakage, diagonal phase error, global insertion loss and temporal variation.
Source cross-port/operator dependencies are not retained by marginal sampling.

4. REPRODUCTION AND VERIFICATION

Install NumPy and h5py in your chosen analysis environment. From the parent
inhouse_empirical_revision directory, write fresh outputs:

  python noise_sources/extract_noise_pools.py --raw-root noise_sources \
      --out-dir reextracted_noise_sources

The extractor verifies each raw-file hash before decoding that source. Stanford loading
accepts only required NumPy constructors and an inert placeholder for unused
Haiku parameters; it does not import author code. All four expected NPY hashes
must match before output writing. Existing files are never replaced. A
different arithmetic/library environment that changes bytes fails explicitly.

The generated extraction_report.json contains array shapes, source input
alignment, statistics, dependency versions and output hashes.
prior_compatibility_verification.json records exact equality to the recovered
prior real and gain pools and the archived complex source pairs.
source_manifest.json hashes this source package, excluding the manifest itself.
refs_noise.bib provides the two paper and two pinned dataset citations.

The raw sources are unchanged. The new complex pool and the documented target
transfers are derived adaptations; they are not additional measurements from
either author group.
