NATIVE MZI RESNET: FIXED MIT/NTT AMPLITUDE-GAIN EXTENSION
=====================================================

This directory extends the existing phase6, 32-mode native MZI USV-tile
ResNet-20/56 evaluation. The original inhouse_resnet_revision is read-only.
Its checkpoints, complete compiled transfer caches, model implementation and
training-only frozen ADC calibration are used unchanged.

One amplitude gain is drawn for each (model, layer, input tile, output tile,
physical output port, realization). Both real and imaginary components use
that same gain. It is fixed across test inputs, spatial positions, interface
precision, methods and residual passes. The gain multiplies each complex tile
output BEFORE ADC quantization, before digital SVD gain restoration, and
before BFP exponent restoration. Zero or tiny residual passes still execute.

The shared ../gain_common.py and ../protocol.json specify the exact source
pool, hash-derived PCG64 draws and three prescribed realization seeds.
No rescaling, mean normalization, retraining, test-set fitting or recalibration
is performed. These are transferred static-amplitude sensitivity conditions,
not measured temporal-noise processes or complete physical-device models.

All finite-interface inference uses phase6. The supported conditions are:
direct_q3, proposed_q3_s2, proposed_q3_s3,
direct_q4, proposed_q4_s2, proposed_q4_s3, direct_q5, direct_q6.

Execution from the complete artifact root, with the recorded Python/PyTorch
environment and verified official CIFAR-10 data:

python resnet_mit_ntt_revision/native/evaluate_native_noise.py \
  --model resnet20 --data /path/to/cifar-data \
  --out resnet_mit_ntt_revision/results/inhouse/resnet20/mit_ntt/2026112901 \
  --environment mit_ntt --seed 2026112901 --batch-size 8 --threads 4 --resume

Repeat with both models and seeds 2026112901, 2026112902, 2026112903. For clean
conditions use --environment clean --seed 0 and a separate output directory.
Use --conditions to select unfinished conditions. A reduced --test-n is a
validation prefix only and never satisfies the full-test completion flag.

The native build uses GCC -O3 -march=native with -fno-fast-math and
-ffp-contract=off. All compiler outputs remain inside this extension directory.
The original C scalar quantizer and BFP kernel are included unchanged. The
additional C kernel only multiplies the declared gain before calling the
original quantizer. The build command, compiler, source and library hashes
are recorded in native_build_provenance.json. Shared-library files are local
runtime products and may be regenerated on another compatible Linux/WSL CPU.

Validation:

python resnet_mit_ntt_revision/native/validate_native_noise.py \
  --data /path/to/cifar-data --model resnet20 --test-n 64 \
  --output resnet_mit_ntt_revision/native/validation_resnet20.json

The validator checks independent scalar pre-ADC multiplication, clipping and
rounding, clean-gain equality with the original C accumulation kernel, shared
I/Q gains, fixed gains across mode changes, actual-tile reference agreement,
and clean full-network prefix agreement against stored original logits and
predictions. Validation and synthetic speed-probe outputs are not full-test
accuracy results and must not be merged into the scientific result table.

Each completed inference condition records all ordered test indices, labels,
predictions and logits, accuracy, ADC accounting, gain-array provenance and
the immutable scientific configuration hash. Resume checks identities, source
hashes, calibration, draw arrays, ordering, finite logits and actual correct
counts. Partial outputs do not count as completed results. Host execution
times are software runtime, not physical photonic latency.
