ADDITIONAL CIFAR-10 / RESNET EVALUATION
Fixed-Range Precision Recovery via Weight-Stationary Input Decomposition
Prepared 2026-11-29

Read first
----------
The final delivery evaluates six conditions on ALL 10,000 official test
images for each of two real pretrained checkpoints: ResNet-20 and ResNet-56.
See the generated additional_evaluation_report.pdf, results/combined_results.csv,
and manuscript/reviewer_response.txt. No training or test-set tuning was performed.

The simulation includes every convolution, learned shortcut projection, and
classifier matrix. It extends the original effective-matrix algorithm and is
not a phase-compiled MZI hardware, finite-tile, receiver-noise, or energy study.
All clipping, input BFP quantization, and per-pass ADC calculations are real
executed simulations, not assumed accuracies.

Main files
----------
evaluate_resnet.py       Full inference, training-only ADC calibration, raw logs
fixed_adc.py             Per-patch BFP / stationary weights / per-pass fixed ADC
validation.py            Independent scalar and original-artifact cross-checks
analyze_results.py       Paired statistics, accuracy figures, audit checks
prepare_data.py          Verified official CIFAR-10 download and extraction
protocol.json            Initial protocol and optional evaluation modes
evaluation_scope.txt     Six-condition final scope and optional-mode distinction
execution_runs.json      Actual invocation batch sizes and timing limitations
assets/                  Pinned model source, two checkpoints, license, provenance
reference-artifact/      Unmodified original materialized runner and its license
results/                 Per-condition accuracy, every image's predictions/logits,
                         exact calibrated ranges, clipping/SQNR, paired statistics
manuscript/              Additional subsection, bibliography, revised TeX/PDF,
                         reviewer response and original unchanged source copy

Primary six conditions
----------------------
fp32:                   Original FP32 network
weight6_only:           Stationary 6-bit weights, FP32 inputs/readout
direct_q4:              4-bit DAC/input and ADC/readout, 1 pass, 6-bit weights
proposed_q4_s2:         Same 4-bit interfaces/ranges/weights, 2 residual passes
direct_q5:              5-bit interfaces, 1 pass, same 6-bit weights/ranges
direct_q6:              6-bit interfaces, 1 pass, same 6-bit weights/ranges

The optional q3, sx3 and ideal-ADC modes in the code were not needed for this
delivery. Missing optional-mode files are not failed primary experiments.

Reproduce on Windows
--------------------
Python 3.12 is recommended. Extract this ZIP into a normal folder. Open
PowerShell in that folder and run:

  .\run_windows.ps1

The script creates a local virtual environment, installs dependencies,
downloads CIFAR-10 from its official site, validates numerical operations and
executes both models. The Python commands below provide the same workflow.

Reproduce with Python (Windows or Linux)
---------------------------------------
  python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.txt
  python prepare_data.py --data data
  python validation.py --upstream reference-artifact --output rerun_results/validation.json
  python evaluate_resnet.py --model resnet20 --checkpoint assets/cifar10_resnet20-4118986f.pt --model-source assets/resnet.py --data data --out rerun_results/resnet20 --batch-size 16 --threads 4 --conditions fp32 weight6_only direct_q4 proposed_q4_s2 direct_q5 direct_q6 --resume
  python evaluate_resnet.py --model resnet56 --checkpoint assets/cifar10_resnet56-187c023a.pt --model-source assets/resnet.py --data data --out rerun_results/resnet56 --batch-size 16 --threads 4 --conditions fp32 weight6_only direct_q4 proposed_q4_s2 direct_q5 direct_q6 --resume
  python analyze_results.py --results rerun_results --output rerun_results

Runtime compatibility
---------------------
Tested with Python 3.12.14, PyTorch 2.15.0+cpu and NumPy 2.3.5. The checkpoint
format and operations use standard PyTorch interfaces. If the pinned wheel
is unavailable on your Python/OS, use a compatible supported Python version
and rerun validation before interpreting a different environment's results.
The supplied original measurements require no installation to read.

The compiled manuscript is manuscript/main_with_resnet.pdf. Its new Section
IV.D, Table III and Figure 4 are on pages 9-10. To rebuild with a standard TeX
installation, use manuscript/build_manuscript.sh, or run pdflatex, bibtex,
pdflatex, pdflatex on main_with_resnet from that directory. The two pre-existing
reference placeholders listed in manuscript/manuscript_notes.txt still need
verified references before submission.

Calibration and fairness
------------------------
Use the first 2,048 training images in the official order, no augmentation.
Each full unfolded convolution patch is one BFP vector. qx=qw6 and sx2 are
used for observation; ADC quantization is bypassed during calibration exactly
as in the original materialized artifact. The absolute partial-output 99.9th
percentile is computed exactly using a streaming upper-tail order statistic.
One range is frozen per layer and reused for every tested mode and pass.
Layer-global symmetric weight quantization is qw6. Batch norm, ReLU, residual
addition, pooling, accumulation and one post-accumulation bias are digital
FP32. There is no output-dependent rescaling and no test-set calibration.

Statistics and limits
---------------------
All comparisons use the same 10,000 images and the same checkpoint. Paired
bootstrap intervals resample joint correctness outcomes 20,000 times, seed
20261129. They represent test-example variability conditional on one model
and calibration; they do not measure training-seed or calibration variability.
Physical performance/energy is not inferred from host CPU simulation time.

Data/provenance
---------------
The 163 MB dataset is not bundled. prepare_data.py verifies the official archive
against SHA256 6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce
(official MD5 c58f30108f718f92721af3b95e74349a). Dataset/model/source URLs and
hashes are in assets/source_manifest.json. Third-party model code and the
original reference runner retain their licenses. Checkpoint loading uses
torch.load(...,weights_only=True).
