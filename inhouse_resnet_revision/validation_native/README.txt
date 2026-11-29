NATIVE IN-HOUSE C REFERENCE HARNESS

This directory includes the exact hash-pinned original onn.c as onn_snapshot.c.
native_mzi.c renames its main entry point and calls its original static functions
directly.  It does not reconstruct the optical primitive independently.

Build (GCC/OpenMP on Linux or WSL):
  python native_reference.py

Python interface:
  from native_reference import NativeMZI
  native = NativeMZI()
  mask = native.mask(n, n0=n, n1=n)
  info = native.plan(phases, bits=6, mask=mask)
  y = native.forward(phases, x_complex, bits=6, mask=mask)
  matrix = native.matrix(phases, bits=6, mask=mask)
  quantized = native.quantize(values_float32, scale_float32, bits)
  alpha = native.bfp_scale(maximum_abs_components)
  adc_output, adc_stats = native.adc(x_complex, full_scale, bits)

phases: float32 [n/2,n,2], with theta,phi as the last dimension.
mask: int32 [n/2,n], 0 bypasses a cell.
x_complex: complex64 [batch,n] or [n].
n must be even and at least two.  bits=6 and bits=32 use the native phase
quantizer.  bits=0 bypasses phase quantization, exactly as in the source.
The intermediate qphase=12 setting is also accepted without special handling.
matrix returns the column-transfer orientation y=M@x; it adds no phase screen.

The scalar phase/DAC/ADC quantizer promotes float32 x and scale to double before
nearbyint(x/scale*B), then casts the result to float32.  Tie handling uses the
default round-to-nearest-even mode.  A float32-only Python quantizer can differ
at rounding boundaries and is not automatically equivalent.  bfp_scale calls
the original exp2f(ceilf(log2f(maximum))) including its <1e-12f zero threshold.
adc calls the original complex fixed-range readout and returns original totals,
clipping counts, signal sum of squares and error sum of squares.

plan returns native scale, quantized phases, active-cell count, ordered topology
rows [phase_row,phase_col,input0,input1], and complex64 2x2 cell transfers.
The global phase scale includes both theta and phi at every nonzero mask entry.
The final row of odd columns is not applied by the native topology, so use the
native mask (which zeros it) or explicitly zero that mask entry yourself.

The exact primitive is
  i exp(i theta/2) [[sin(theta/2) exp(i phi), cos(theta/2) exp(i phi)],
                    [cos(theta/2),          -sin(theta/2)          ]].
It places phi on the first OUTPUT row, not the first INPUT column.
Cells execute by increasing column then row.  Even columns act on (2r,2r+1);
odd columns act on (2r+1,2r+2).  The original simulator has no separate terminal
or input phase screen.  Any SVD embedding, diagonal phases or singular-value
gains added to represent a pretrained real matrix are extensions and must be
reported explicitly, not represented as functions already in this native mesh.

The harness isolates the native optical linear primitive.  It bypasses DAC,
ADC, noise, protection, nonlinear activation and optical-power readout.  Their
absence here is intentional: this harness validates phase/topology/propagation,
not an end-to-end classifier.  Calls are sequential, not thread-safe, because
they set the original phase-precision global.

provenance.json records the compiler, command and source/wrapper/library hashes.
UPSTREAM_LICENSE is copied from the source artifact.
