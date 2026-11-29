PHASE-COMPILED IN-HOUSE MZI EVALUATION: CIFAR-10 / RESNET
======================================================

Purpose
-------
This artifact evaluates pretrained ResNet-20 and ResNet-56 through the actual
two-mode MZI primitive from the paper's in-house simulator. Every convolution,
learned projection shortcut, and final classifier is included. It extends the
original partial-unitary network to arbitrary real pretrained matrices using
fixed 32-mode SVD tiles, explicit input phase screens, and ideal singular-value
attenuation. The native C code quantizes MZI control phases before constructing
the optical transfer. Effective weight entries are never quantized.

This is a numerical, phase-compiled optical linear-operator evaluation with
digital ResNet nonlinear operations. The original three-layer complex neural
network is not retrained or relabeled as a ResNet. One published checkpoint is
used per architecture, with no fine-tuning or quantization-aware training.

Read the measured results and their completion flags in results/ when present.
An absent condition is not a measured outcome. The measured FP32 checkpoint
reference in the preceding real-matrix evaluation was 92.60% for ResNet-20 and
94.37% for ResNet-56; the current phase-compiled run records its own baselines.

Optical mapping and experimental contract
-----------------------------------------
1. Flatten each convolution into [output_channels,input_channels*kernel_area],
   preserving PyTorch's unfold ordering. Partition into fixed 32-by-32 tiles;
   zero-pad edge tiles. The classifier uses the same rule.
2. For each padded tile, W=g U diag(s/g) Vt, where g=max(s), or g=1 for a zero
   tile. Both U and Vt use the original even-first alternating Clements mesh:
   32 optical modes, 32 columns, 496 active MZIs per unitary. Each mesh has an
   explicit input phase screen. diag(s/g) is an ideal passive amplitude stage.
3. Phase precision 6 is the primary condition. Phase precision 12 is a
   separately declared diagnostic of the remaining static phase-error effect.
   Phase precision 0 bypasses quantization for the reconstruction baseline.
   The native quantizer uses one maximum-absolute scale over active theta and
   phi controls in each mesh. Each auxiliary screen uses its own maximum-
   absolute scale at the same phase precision. The gauge [-pi,pi) is fixed
   before inference. Neither phase representation nor tile size is selected
   using measured task accuracy. There is no 8-bit phase condition.
4. Native C constructs every mesh transfer by propagating identity basis
   vectors. The resulting fixed complex tile transfers are cached in NPZ
   archives. Applying these transfers to a batch of inputs is algebraically
   equivalent to repeated native mesh propagation in this linear, stationary,
   noise-free model. The cache contains phases, screens, attenuation, gains,
   and provenance; it is not an entrywise-quantized weight approximation.
5. Each complete unfolded patch is one BFP input vector. Residual passes use
   their own digitally computed power-of-two scale and signed input quantizer.
   The same encoded vector is sliced across input tiles. Both quadratures of
   every tile output, including padded output ports, are digitized separately.
   ADC readout precedes multiplication by the BFP exponent and tile gain.
   Tile and pass accumulation use FP32; the real component is selected after
   accumulation and feeds the electronic ResNet operation.
6. Calibrate one ADC full scale per layer, shared across its tiles, ports and
   quadratures, from the first 2,048 official training images in their stored
   order. The observer uses q_input=6, two residual passes, and bypasses ADC
   quantization while observing pre-ADC values. It computes the exact 99.9th
   percentile with streaming upper-tail order statistics. Each phase family
   has its own training-only calibration; all interface conditions and passes
   within that family reuse the same frozen ranges.
7. Full evaluation uses all 10,000 official test images in identical order.
   Batch normalization remains in evaluation mode and is not fused into the
   optical weight. Bias, ReLU, pooling, residual additions, gain restoration,
   and accumulation are electronic. No physical receiver-noise, loss, drift,
   thermal-crosstalk, latency or energy model is inferred from this experiment.

There are ten predeclared conditions per architecture. Seven primary conditions
are original FP32, compiled ideal phase, phase6 alone with FP32 interfaces,
phase6 Direct q=4, phase6 two-pass q=4, phase6 Direct q=5, and phase6 Direct q=6.
Three diagnostic conditions are phase12 alone, phase12 Direct q=4, and phase12
two-pass q=4. Direct modes use the same BFP front end with one pass. q denotes
input and ADC precision; it does not denote MZI phase precision.

Models and input preprocessing
------------------------------
ResNet-20: 272,474 parameters, 21 Conv2d operators and one final linear operator.
ResNet-56: 855,770 parameters, 57 Conv2d operators and one final linear operator.
The conventional names count main-path depth. This implementation has two
additional learned 1-by-1 shortcut projections; both are evaluated.

CIFAR-10 RGB uint8 values are divided by 255, then normalized with channel mean
(0.4914,0.4822,0.4465) and standard deviation (0.2023,0.1994,0.2010). Keep the
original 32-by-32 resolution. Calibration and evaluation use no augmentation.
These are the pretrained source's constants, not an interchangeable dataset
normalization. Exact checkpoint, model-source and dataset hashes appear in
assets/source_manifest.json and source_notes.txt.

Reproduction environment
------------------------
The actual evaluation environment uses Python 3.12.14, NumPy 2.3.5,
PyTorch 2.15.0+cpu, and torchvision 0.29.2. CPU inference is supported. The
dataset downloader requires Python's safe tar extraction API (Python 3.12).
runtime_build_details.txt records the NumPy BLAS/LAPACK and PyTorch build
configuration. The SVD compiler used NumPy's OpenBLAS 0.3.30 build; supplied
phase caches preserve the exact selected bases independently of later rebuilds.

From this artifact's directory on Linux or WSL:

  python3.12 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.txt

Both phase-cache compilation and the default inference engine require GCC with
OpenMP and the standard math library. The supplied builds use Linux .so libraries
and are supported on Linux or Windows Subsystem for Linux (WSL), rather than a
Windows DLL build. The reported evaluation uses --engine native (the default).
Its fused C kernels directly call the original scalar quantizer and BFP scale
and implement the declared electronic tile gains and accumulation. Optical
transfers still come from the original phase-quantized native mesh cache.
On a Debian/Ubuntu WSL installation, GCC/OpenMP are provided by build-essential.
Run the commands from a writable directory; compilation writes provenance and
the shared library inside validation_native/.

With complete supplied compiled/resnet20 and compiled/resnet56 directories,
the slower --engine python reference path supports calibration and inference
without GCC or a Linux shared library. This explicitly selected fallback uses
the same portable NumPy transfer archives and an independently checked Python
implementation of the interface operations. On native Windows, create a Python
3.12 environment and install the same packages, for example:

  py -3.12 -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python.exe -m pip install -r requirements.txt

Use that environment's python executable for data preparation and pass
--engine python for inference. Recompilation, native-C validation, and the
reported default native inference path on Windows should run in WSL.

Download and verify data
-----------------------
  python prepare_data.py --data data

The downloader obtains the official 170,498,071-byte CIFAR-10 Python archive,
checks its SHA256, and extracts it safely. It does not upload anything.
An existing verified cifar-10-batches-py directory can also be used by pointing
the evaluation's --data option at its parent directory. The uncompressed data
and temporary inference arrays require additional disk and memory space.

Rebuild phase-compiled caches (Linux/WSL with GCC)
------------------------------------------------
Recompilation is optional. The normal reproduction path uses the supplied
compiled/ archives. Write newly compiled weights to a separate directory:

  python compile_resnet.py --model resnet20 --out recompiled/resnet20 --tile-size 32 --threads 4
  python compile_resnet.py --model resnet56 --out recompiled/resnet56 --tile-size 32 --threads 4

Each cache manifest lists every layer's NPZ SHA256, source/checkpoint hashes,
tile and mesh counts, phase-only matrix errors, and ideal reconstruction error.
The inference loader verifies each NPZ hash and exact checkpoint-weight match.
For a byte-identical phase mapping across platforms, use the supplied caches:
SVD bases in degenerate singular subspaces may differ between numerical-library
builds even when the ideal reconstructed matrix is equivalent. Recompilation
is useful for validating the mapping; different gauges can produce different
finite-phase perturbations and should be identified as a new compiled artifact.
Use --compiled recompiled/<model> and a separate inference output directory
to investigate rebuilt weights. The published analysis and report audit the
supplied compiled/ manifests; a study of newly compiled weights belongs in its
own copied artifact, with that study's compiled/ and result provenance together.

Native and compiler validation
------------------------------
Validators with output options can preserve the delivered validation records:

  mkdir -p rerun_results
  python prototypes/native_clements.py --validation-json rerun_results/compiler_validation.json
  python validate_inhouse_layers.py --compiled compiled/resnet20 --output rerun_results/validation_layers.json

These checks compare the original C quantizer/topology/propagation against
independent implementations, verify arbitrary-unitary reconstruction, and
check actual pretrained matrix tiles. Their JSON outputs report measured
numerical discrepancies. They are not substitutes for full-test classification.
The original C harness validator and the actual-checkpoint compiler validator
currently write fixed output paths. To rerun them while retaining the original
validation JSONs, extract or copy the artifact into a separate validation working
directory, then run these commands there:

  python validation_native/native_reference.py
  python validation_native/validate_native.py
  python prototypes/validate_compiler_native.py

Those commands update native build/provenance files and validation JSONs only
in that working copy. The supplied archive remains the original evidence record.

Run full-test calibration and inference (reported native engine)
---------------------------------------------------------------
  bash run_native.sh

The script verifies/downloads the dataset, writes a new layer-validation record,
then runs ResNet-20 and ResNet-56 sequentially. Each model first runs the four
FP32-interface baseline conditions at batch size 64 and four threads; its six
finite-interface conditions then run at batch size 8 and four threads with
--resume. This is the reproduction script's default schedule. The recorded
study started with these settings, then switched the remaining ResNet-56
finite-interface conditions to eight threads after ResNet-20 completed.
execution_runs.json records that switch and the exact completed conditions.
After both studies complete, the script writes paired analysis and figures.
All new measurements go to rerun_results/, preserving delivered results/ and
compiled/. Running the script again resumes that new reproduction directory.

To use an existing dataset parent directory or a specific Python environment:

  bash run_native.sh /path/to/cifar_data
  INHOUSE_PYTHON=/path/to/python bash run_native.sh /path/to/cifar_data

The equivalent inference commands for ResNet-20 are:

  python evaluate_inhouse.py --model resnet20 --data data --compiled compiled/resnet20 --out rerun_results/resnet20 --test-n 10000 --calibration-n 2048 --batch-size 64 --threads 4 --engine native --conditions fp32 compiled_ideal phase6_only phase12_only --resume
  python evaluate_inhouse.py --model resnet20 --data data --compiled compiled/resnet20 --out rerun_results/resnet20 --test-n 10000 --calibration-n 2048 --batch-size 8 --threads 4 --engine native --conditions phase6_directq4 phase6_twoq4 phase6_directq5 phase6_directq6 phase12_directq4 phase12_twoq4 --resume

For ResNet-56, replace all three resnet20 path/name components with resnet56.
After both models finish, run:

  python analyze_inhouse_results.py --results rerun_results --output rerun_results --require-complete

The ideal compiled end-to-end gate requires zero disagreement
with FP32 class predictions and maximum absolute logit difference <=1e-3 before
quantized results are interpreted. The native inference library is built and
loaded automatically; GCC/OpenMP must be available. --resume preserves completed
conditions in the specified output directory and
rejects changes in the recorded source, protocol, checkpoint, calibration size,
test size, inference engine or compiled-cache manifest. Use a new --out directory for a changed
scientific configuration. Reducing --batch-size limits peak memory usage;
thread count and batch size are computational settings, not optical hardware
parameters. Recorded elapsed times are host simulation runtime only.

For native Windows or a GCC-free cached-transfer run, replace --engine native
with --engine python and use a separate output directory, for example
--out reference_python/resnet20. Do not resume native results using a different
engine. The independent numerical checks compare both engines; small floating-
point differences in electronic reductions are recorded by the validation.
The published analysis generator requires native-engine evidence and deliberately
does not label a Python fallback run as the reported native experiment.

For a scheduled subset after the two baseline conditions have completed, use
--conditions followed by condition identifiers from protocol.json together
with --resume and the same --out directory. For example, the primary recovery
pair is phase6_directq4 phase6_twoq4. A fresh directory must first run fp32 and
compiled_ideal to establish the reconstruction gate.

The run writes configuration.json, one calibration_phase6.json and
calibration_phase12.json when those families are evaluated, result_<id>.json,
predictions_<id>.npz, ADC statistics for finite-interface conditions, results.csv
and run_status.json. Predictions retain the ordered test indices, labels and
logits. Completion requires all_ten_conditions_complete=true and full_test=true
for both models. Statistical aggregation must check these flags and the retained
hashes, rather than inferring completion from the existence of a CSV file.

Key files
---------
  compile_resnet.py            Phase compilation of all convolution/classifier tiles.
  evaluate_inhouse.py          Full-test conditions, calibration, resumable output.
  run_native.sh               Complete sequential reproduction into rerun_results/.
  execution_runs.json         Actual baseline/finite-interface batches and threads.
  runtime_build_details.txt   Python, NumPy BLAS/LAPACK and PyTorch build details.
  inhouse_layers.py            Frozen optical tile inference, complex ADC and BFP.
  fast_native.c / fast_native.py  Native interface kernels and fused accumulation.
  common.py                   Safe checkpoint load, preprocessing, hashing.
  prepare_data.py              Verified official dataset acquisition.
  compiled/<model>/            Cached native optical transfers and manifest.
  protocol.json               All ten conditions and fixed scientific contract.
  assets/                     Pinned ResNet source/checkpoints and BSD license.
  prototypes/native_clements.py  Clements compiler and native phase conversion.
  prototypes/compiler_notes.txt Detailed decomposition, orientation, and validation.
  validation_native/          Exact original C snapshot, wrapper and native checks.
  source_notes.txt            Source URLs, licenses, hashes, and scope distinctions.
  refs_inhouse.bib            Additional citation entries; existing optics keys reused.

Interpretation
--------------
The central paired comparison is two-pass q=4 versus Direct q=4 at the same
phase precision, checkpoint, compiled tiles and frozen ADC ranges. It isolates
input residual decomposition. A phase-only baseline separates the remaining
static phase perturbation from interface error. The 12-bit diagnostic changes
phase precision and therefore does not replace the primary 6-bit comparison.
Comparisons with Direct q=5/6 report accuracy operating points, not energy or
latency rankings. One checkpoint per architecture limits conclusions about
training variability; paired test intervals condition on that checkpoint and
its fixed compilation/calibration. BERT and physical hardware are not evaluated.
