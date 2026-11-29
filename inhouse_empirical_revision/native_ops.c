/* Native inference adapters, separate from the unmodified onn.c snapshot.
 * The actual phase transfer, quantizer, BFP fallback, AIST activation and
 * power readout call the original C functions. No fabricated noise model
 * is hidden here: supplied empirical perturbations are applied explicitly
 * before the per-component ADC, for every full mesh output port.
 */
#include "native/native_mzi.c"

int empirical_bfp(int batch, int n, float *residual, int bits,
                  float *mantissa, float *alpha, int *zero_pass) {
    if (batch < 1 || n < 1 || bits < 0 || bits > 32 ||
        !residual || !mantissa || !alpha || !zero_pass) return -1;
    #pragma omp parallel for if(batch >= 64)
    for (int b = 0; b < batch; ++b) {
        float maximum = 0.0f;
        for (int j = 0; j < 2*n; ++j) {
            float v = fabsf(residual[2*n*b+j]);
            if (v > maximum) maximum = v;
        }
        float a = pow2_ceil_scale(maximum);
        alpha[b] = a;
        int all_zero = 1;
        for (int j = 0; j < 2*n; ++j) {
            int index = 2*n*b+j;
            float q = quantize_scaled_scalar(residual[index]/a, 1.0f, bits);
            mantissa[index] = q;
            residual[index] -= a*q;
            if (q != 0.0f) all_zero = 0;
        }
        zero_pass[b] = all_zero;
    }
    return 0;
}

/* mode0 clean; mode1 normalized joint-complex residual samples [batch,n];
 * mode2 fixed real gain vector [n], multiplying the whole complex field.
 * stats: component count, clipped count, clean signal sq, analog error sq,
 *        ADC error sq, total (analog+ADC) error sq.
 * output accumulates the digitally BFP-rescaled pass in native float32.
 */
int empirical_adc_accumulate(int batch, int n, const float *clean,
                            const float *perturb, int mode, float range,
                            int bits, const float *alpha, float *output,
                            double *stats) {
    if (batch < 1 || n < 1 || !clean || !alpha || !output || !stats ||
        mode < 0 || mode > 2 || (mode && !perturb) ||
        range < QUANT_MIN_SCALE || bits < 0 || bits > 32) return -1;
    double clipped=0, signal=0, analog=0, adc=0, total=0;
    #pragma omp parallel for reduction(+:clipped,signal,analog,adc,total) if(batch >= 64)
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < 2; ++k) {
                int index = 2*(b*n+j)+k;
                float c = clean[index];
                float observed = c;
                if (mode == 1) observed = c + range*perturb[index];
                if (mode == 2) observed = c*perturb[j];
                float q = quantize_scaled_scalar(observed, range, bits);
                float ea = observed-c, ed = q-observed, et = q-c;
                signal += (double)c*c;
                analog += (double)ea*ea;
                adc += (double)ed*ed;
                total += (double)et*et;
                if (bits > 0 && fabsf(observed) > range) clipped += 1.0;
                output[index] += alpha[b]*q;
            }
        }
    }
    stats[0] = bits > 0 ? (double)batch*n*2 : 0.0;
    stats[1] = clipped; stats[2] = signal; stats[3] = analog;
    stats[4] = adc; stats[5] = total;
    return 0;
}

int empirical_activate(int batch, int n0, int n1, const float *x,
                       float A, float B, const float *shift, float *y) {
    if (batch < 1 || n1 < 1 || n0 < n1 || !x || !shift || !y) return -1;
    activate(batch, ACTF_AIST, A, B, n0, n1,
             (const float complex (*)[n0])x, (float complex (*)[n1])y, shift);
    return 0;
}

int empirical_power(int batch, int n, int classes, const float *x, float *y) {
    if (batch < 1 || classes < 1 || classes > n || !x || !y) return -1;
    output(batch, OUTF_POWER, n, classes,
           (const float complex (*)[n])x, (float (*)[classes])y);
    return 0;
}

/* Independent whole-network reference using original non-cached routines.
 * Intended for small validation batches only. Single-threaded execution
 * avoids the archived observer/stat-counter race. All physical error hooks,
 * retry/fallback correction and adaptive output scaling are disabled.
 */
int empirical_original_forward(int batch, int n0, int output_dim, int classes,
                               const float *w1, const float *w2, const float *w3,
                               const int *m1, const int *m2, const int *m3,
                               const float *params, const float *shifts,
                               const float *ranges, int qx, int qw, int qy, int sx,
                               const float *x, float *scores) {
    if (batch < 1 || !native_valid_n(n0) || classes < 1 || classes > output_dim ||
        output_dim > 32 || sx < 1 || sx > MAX_OZAKI_SPLIT ||
        !w1 || !w2 || !w3 || !m1 || !m2 || !m3 || !params || !shifts ||
        !ranges || !x || !scores) return -1;
    omp_set_num_threads(1);
    g_input_quant_bits=qx; g_weight_quant_bits=qw; g_output_quant_bits=qy;
    g_ozaki_split=sx; g_bfp_input=(qx > 0);
    g_adc_range_mode=ADC_RANGE_FIXED_LAYER;
    g_awgn_sigma=0.0f; g_fault_model=FAULT_MODEL_NONE;
    g_abft_enabled=0; g_freivalds_period=0; g_recovery_enabled=0;
    for (int k=0;k<3;++k) {
        memset(&g_adc_layer[k],0,sizeof(g_adc_layer[k]));
        g_adc_layer[k].full_scale=ranges[k];
    }
    float complex *y0=calloc((size_t)batch*n0,sizeof(*y0));
    float complex *h1=calloc((size_t)batch*32,sizeof(*h1));
    float complex *y1=calloc((size_t)batch*32,sizeof(*y1));
    float complex *h2=calloc((size_t)batch*32,sizeof(*h2));
    float complex *y2=calloc((size_t)batch*32,sizeof(*y2));
    if (!y0 || !h1 || !y1 || !h2 || !y2) {
        free(y0);free(h1);free(y1);free(h2);free(y2);return -2;
    }
    optical_linear_real_input(batch,2*n0,n0,n0/2,n0,
        (const float (*)[n0][2])w1,(const int (*)[n0])m1,
        (const float (*)[2*n0])x,(float complex (*)[n0])y0);
    activate(batch,ACTF_AIST,params[0],params[2],n0,32,
        (const float complex (*)[n0])y0,(float complex (*)[32])h1,shifts);
    optical_linear_complex_input(1,batch,32,16,32,
        (const float (*)[32][2])w2,(const int (*)[32])m2,
        (const float complex (*)[32])h1,(float complex (*)[32])y1);
    activate(batch,ACTF_AIST,params[1],params[3],32,32,
        (const float complex (*)[32])y1,(float complex (*)[32])h2,shifts+32);
    optical_linear_complex_input(2,batch,32,16,32,
        (const float (*)[32][2])w3,(const int (*)[32])m3,
        (const float complex (*)[32])h2,(float complex (*)[32])y2);
    output(batch,OUTF_POWER,32,classes,
        (const float complex (*)[32])y2,(float (*)[classes])scores);
    free(y0);free(h1);free(y1);free(h2);free(y2);
    return 0;
}
