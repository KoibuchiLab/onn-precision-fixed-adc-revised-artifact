RESNET MIT/NTT STATIC-ERROR EXTENSION: DECLARED EVALUATION PROTOCOL

This extension fills the previously missing CIFAR-10 ResNet-20/56 empirical-error
evaluation in two existing simulator paths. It adds measurement-informed static
amplitude gains before each fixed-range ADC. It does not add new hardware
measurements and must not be described as a complete physical noise model.

Protocol declaration
--------------------
protocol.json is frozen before any full-test ResNet MIT/NTT execution. The
existing five-task results and clean ResNet results were already known; this
protocol does not claim to predate those studies. The source choice follows the
user's requested focus. No error amplitude is tuned against ResNet accuracy.

Each model/path has eight interface conditions: Direct q3, q4, q5 and q6; two-
and three-pass recovery at q3 and q4. MIT/NTT uses exactly three gain realizations,
seeds 2026112901, 2026112902 and 2026112903, for every condition. Each condition
uses all 10,000 official test images. The primary comparison is q4 two passes
against q4 Direct. q3 and three passes are secondary comparisons.

There are 96 new MIT/NTT conditions and 16 missing clean conditions. Sixteen
existing clean results are reused with pinned source/prediction/calibration
hashes, making 128 reportable conditions in total. A pilot with fewer than
10,000 images is validation only. No absent or interrupted condition is a result.

Fixed inputs and arithmetic
---------------------------
Use the original pretrained checkpoint and preprocessing for each ResNet.
Native in-house uses archived phase6 32x32 complex USV tile transfers. The
TorchONN-compatible path uses its original layer-global qw6 effective matrices;
it is independent PyTorch code, not a new actual TorchONN framework execution.
All convolutions, learned shortcut projections and the classifier are included.
The original clean training-calibrated ADC ranges are loaded byte-identically,
without recalibration for any error seed, q, method, or test input. Digital
BatchNorm, ReLU, residual additions, pooling and bias retain their original form.

gain_common.py owns the common sampling rule. It verifies the unchanged
float64 15,000-gain empirical pool, selects values uniformly with replacement,
records their indices and float64 values, and casts them once to float32.
There is no mean-one normalization or fitted multiplier. A canonical JSON key
containing sampler version, environment, model, simulator, layer, shape,
realization seed and pool hash is SHA256-hashed. The first 128 bits, interpreted
big-endian, seed np.random.PCG64 explicitly. q, pass, input and batch size are
absent, so running methods in a different order cannot change their gains.

Native gains have shape [input_tiles, output_tiles, 32]. For each tile and
physical output port, the same real gain multiplies real and imaginary values
before both ADC quantizers. Padded output ports are included. Digital tile-gain
and BFP-scale restoration happen after the ADC exactly as before.

Materialized gains have shape [output_channels]. The raw matrix output is
multiplied before the per-pass real ADC. In both paths gains remain fixed across
images, spatial patches, input precision, residual passes and methods. The
different geometries are deliberate; the same pool does not make the two paths
physically identical devices or give equal aggregate network error strength.

Statistics and limitations
--------------------------
Each model has one pretrained checkpoint. Means and sample SD (ddof=1) describe
the three fixed-gain realizations, not three training seeds. Recovery gains are
paired within seed on identical 10,000-image predictions. Clean results are
single-checkpoint point estimates, with no invented SD. Keep zero and negative
recovery outcomes. Compare methods within a simulator path.

The pool comes from corrected normalized intensity matrices in the public
Bandyopadhyay et al. dataset (paper DOI 10.1038/s41566-024-01567-z; data DOI
10.6084/m9.figshare.27174468.v1). The transfer g=sqrt(P_jj) is a static diagonal
amplitude-retention proxy. It does not identify field phase, signed coherent
off-diagonal leakage, global loss or temporal fluctuations. The original
cross-port/operator correlations are not retained by marginal sampling. Those
limits remain even if a task's classification accuracy improves.

Software run time can be logged for reproducibility; it is not photonic hardware
latency, throughput or energy. Existing source/results remain read-only. New
runner/kernel code, hashes, gains, predictions and per-condition completion
records belong to this extension and must remain distinguishable from reused
clean evidence.
