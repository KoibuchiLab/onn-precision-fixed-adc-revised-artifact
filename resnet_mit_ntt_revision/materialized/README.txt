MIT/NTT STATIC-ERROR EXTENSION: TORCHONN-COMPATIBLE MATERIALIZED RESNET

This directory extends the independent effective-matrix implementation in
resnet_revision. It does not execute the TorchONN framework and does not add
native MZI phases or physical device tiling to the materialized path.

core_mit_ntt.py is a copy of the archived fixed_adc.py with one added frozen
output-channel gain. Every convolution (including learned shortcuts) and final
classifier is included. Each residual pass computes its original fixed-weight
partial output, multiplies it by the frozen gain, then uses the original fixed
ADC quantizer. Bias remains digital and is added once after accumulation.
Clean uses exact gain one. The unchanged original core remains read-only.

gain_common.py and protocol.json in the parent directory define source hashes,
three predeclared realizations and deterministic per-layer sampling. The
selected float64 empirical gains are cast once to float32, without fitted
scaling or mean-one normalization. A single gain per output channel is shared
across all images, spatial positions, interface bit widths and residual passes.
This is a static amplitude-retention sensitivity scenario, not a temporal-noise
law. It does not reproduce all errors of either measured source chip.

The runner requires the unchanged archived pretrained model/checkpoint and
training-only 2048-image ADC calibration. It does not recalibrate, retrain, fit
noise strength, or select modes using test outcomes. Source and input hashes,
all gain values/indices, ordered predictions/logits, and ADC statistics are
saved. Resume rejects changes in scientific inputs or runtime configuration.
Only test_n=10000 satisfies full-test completion. Small prefixes are validation.

Example from the complete bundle root:

python resnet_mit_ntt_revision/materialized/evaluate.py --model resnet20 --data /path/to/cifar-data --out resnet_mit_ntt_revision/results/materialized/resnet20/mit_ntt_seed2026112901 --environment mit_ntt --seed 2026112901 --batch-size 64 --threads 1 --resume

All eight declared conditions run by default. --conditions selects an explicit
subset. Four newly needed clean conditions are direct_q3, proposed_q3_s2,
proposed_q3_s3 and proposed_q4_s3; the other clean conditions already exist in
the archived study and are separately audited by the shared protocol.

validate.py checks gain-one equivalence with the archived core, an independent
pre-ADC gain reference exercising clipping and rounding, static gains across
modes, and (with --data) first-64-image clean predictions against the archived
full-test records for both networks. Any timing pilots are host software
throughput measurements, not photonic hardware latency.
