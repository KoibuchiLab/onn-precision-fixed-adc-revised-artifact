/* Thin inspection wrapper around the unmodified, hash-pinned onn.c snapshot.
 * No mesh formulas, phase quantizers, topology, or propagation are reimplemented
 * here.  All those operations call the original C functions in this TU.
 * Public arrays use interleaved real/imag float32 to avoid complex ABI ambiguity.
 */
#define main onn_original_main
#include "onn_snapshot.c"
#undef main

static int native_valid_n(int n) {
    return n >= 2 && (n % 2) == 0;
}

int native_mzi_set_threads(int threads) {
    if (threads < 1) return -1;
    omp_set_num_threads(threads);
    return 0;
}

int native_mzi_mask(int n, int n0, int n1, int *mask) {
    if (!native_valid_n(n) || n0 < 1 || n0 > n || n1 < 1 || n1 > n || !mask)
        return -1;
    return compute_mzi_mask(n / 2, n, (int (*)[n])mask, n0, n1);
}

int native_mzi_quantize(int count, const float *values, float scale, int bits, float *out) {
    if (count < 0 || !values || !out || bits < 0 || bits > 32) return -1;
    for (int i = 0; i < count; ++i)
        out[i] = quantize_scaled_scalar(values[i], scale, bits);
    return 0;
}

int native_mzi_bfp_scale(int count, const float *maximum, float *out) {
    if (count < 0 || !maximum || !out) return -1;
    for (int i = 0; i < count; ++i)
        out[i] = pow2_ceil_scale(maximum[i]);
    return 0;
}

/* Fixed-range ADC processing and original C statistics for complex vectors.
 * stats order: total_values, clipped_values, signal_sq_sum, error_sq_sum.
 */
int native_mzi_adc(int n, int batch, const float *x, float range, int bits,
                   float *y, double *stats) {
    if (n < 1 || batch < 1 || !x || !y || !stats || range < QUANT_MIN_SCALE || bits < 1 || bits > 32)
        return -1;
    g_output_quant_bits = bits;
    g_adc_range_mode = ADC_RANGE_FIXED_LAYER;
    memset(&g_adc_layer[0], 0, sizeof(g_adc_layer[0]));
    g_adc_layer[0].full_scale = range;
    float complex *work = malloc((size_t)n * sizeof(float complex));
    if (!work) return -2;
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < n; ++i)
            work[i] = x[2 * (b * n + i)] + I * x[2 * (b * n + i) + 1];
        adc_process_complex_vector(0, n, work);
        for (int i = 0; i < n; ++i) {
            y[2 * (b * n + i)] = crealf(work[i]);
            y[2 * (b * n + i) + 1] = cimagf(work[i]);
        }
    }
    stats[0] = (double)g_adc_layer[0].total_values;
    stats[1] = (double)g_adc_layer[0].clipped_values;
    stats[2] = g_adc_layer[0].signal_sq_sum;
    stats[3] = g_adc_layer[0].error_sq_sum;
    free(work);
    return 0;
}

float native_mzi_phase_scale(int n, const float *phases, const int *mask) {
    if (!native_valid_n(n) || !phases || !mask) return NAN;
    return max_abs_weight_params(n / 2, n,
        (const float (*)[n][2])phases, (const int (*)[n])mask);
}

int native_mzi_quantized_phases(int n, int bits, const float *phases,
                              const int *mask, float *out) {
    if (!native_valid_n(n) || !phases || !mask || !out || bits < 0 || bits > 32)
        return -1;
    float scale = bits > 0 ? native_mzi_phase_scale(n, phases, mask) : 1.0f;
    for (int i = 0; i < (n / 2) * n; ++i) {
        out[2 * i] = mask[i] ? quantize_scaled_scalar(phases[2 * i], scale, bits) : 0.0f;
        out[2 * i + 1] = mask[i] ? quantize_scaled_scalar(phases[2 * i + 1], scale, bits) : 0.0f;
    }
    return 0;
}

/* topology: up to n*(n-1)/2 rows [phase_row, phase_col, input0, input1].
 * blocks: one row-major 2x2 complex64 transfer per active cell.
 * Returns active cell count; buffers must have the full stated capacity.
 */
int native_mzi_plan(int n, int bits, const float *phases, const int *mask,
                    int *topology, float *blocks) {
    if (!native_valid_n(n) || !phases || !mask || !topology || !blocks || bits < 0 || bits > 32)
        return -1;
    g_weight_quant_bits = bits;
    MziPlan plan = precompute_mzi_plan(n / 2, n,
        (const float (*)[n][2])phases, (const int (*)[n])mask);
    for (int a = 0; a < plan.active; ++a) {
        int base = plan.basev[a];
        topology[4 * a] = (base % ((n / 2) * 4)) / 4;
        topology[4 * a + 1] = base / ((n / 2) * 4);
        topology[4 * a + 2] = plan.idx0[a];
        topology[4 * a + 3] = plan.idx1[a];
        for (int j = 0; j < 4; ++j) {
            blocks[8 * a + 2 * j] = crealf(plan.U[base + j]);
            blocks[8 * a + 2 * j + 1] = cimagf(plan.U[base + j]);
        }
    }
    int count = plan.active;
    free_mzi_plan(&plan);
    return count;
}

/* Pure native mesh propagation, bypassing DAC, ADC, AWGN, ABFT, and activation.
 * The x/y layout is [batch,n,real_imag].  It is the complex transfer primitive
 * used by matmul_apply_plan; no device-specific readout is inferred here.
 */
int native_mzi_forward(int n, int batch, int bits, const float *phases,
                       const int *mask, const float *x, float *y) {
    if (!native_valid_n(n) || batch < 1 || !phases || !mask || !x || !y || bits < 0 || bits > 32)
        return -1;
    g_weight_quant_bits = bits;
    MziPlan plan = precompute_mzi_plan(n / 2, n,
        (const float (*)[n][2])phases, (const int (*)[n])mask);
    float complex *input = malloc((size_t)n * sizeof(float complex));
    float complex *output = malloc((size_t)n * sizeof(float complex));
    if (!input || !output) {
        free(input); free(output); free_mzi_plan(&plan); return -2;
    }
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < n; ++i)
            input[i] = x[2 * (b * n + i)] + I * x[2 * (b * n + i) + 1];
        mzi_apply_plan_vector(n, &plan, input, output);
        for (int i = 0; i < n; ++i) {
            y[2 * (b * n + i)] = crealf(output[i]);
            y[2 * (b * n + i) + 1] = cimagf(output[i]);
        }
    }
    free(input); free(output); free_mzi_plan(&plan);
    return 0;
}
