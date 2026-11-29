/*
 * =====================================================================
 * Original Author: Hiroki Matsutani <matutani@arc.ics.keio.ac.jp>
 * Modified by:     Michihiro Koibuchi <koibuchi@nii.ac.jp> (11 Aug, 2026)
 *
 * In the modified version, OpenAI Codex was used to assist with code generation,
 * modification, debugging, and documentation.
 *
 * =====================================================================
 *
 * Usage:
 *      gcc -Wall -O3 -fopenmp onn.c -lm
 *      export OMP_NUM_THREADS=8
 *      ./a.out -h
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <float.h>
#include <time.h>
#include <sys/time.h>
#include <unistd.h>
#include <getopt.h>
#include <assert.h>
#include <math.h>
#include <complex.h>
#include <stdint.h>
#include <omp.h>

/* Quantized optical MAC / ABFT / Freivalds-style check controls */
#define MAX_OZAKI_SPLIT 8
#define QUANT_MIN_SCALE 1.0e-12f
static int g_input_quant_bits = 12;
static int g_weight_quant_bits = 12;
static int g_output_quant_bits = -1;
static int g_output_quant_bits_user_set = 0;
static int g_ozaki_split = 1;
static int g_abft_enabled = 1;
static int g_awgn_legacy_errors_per_vector = 0;
static float g_awgn_sigma = 0.0f;
static int g_awgn_relative = 0;
static int g_eval_only = 0;
static int g_freivalds_period = 16;
static float g_freivalds_tol = 1.0e-3f;
static int g_retry_max = 2;
static int g_recovery_enabled = 1;
static unsigned long g_xpu_fallback_log_limit = 20;
static unsigned long g_mac_vector_count = 0;
static unsigned long g_awgn_injected_vector_count = 0;
static unsigned long g_awgn_injected_error_count = 0;
static unsigned long g_abft_detect_count = 0;
static unsigned long g_abft_single_error_count = 0;
static unsigned long g_abft_corrected_error_count = 0;
static unsigned long g_abft_two_error_detect_count = 0;
static unsigned long g_abft_marked_count = 0;
static unsigned long g_freivalds_check_count = 0;
static unsigned long g_freivalds_detect_count = 0;
static unsigned long g_retry_count = 0;
static unsigned long g_retry_success_count = 0;
static unsigned long g_xpu_fallback_count = 0;
static unsigned long g_xpu_fallback_print_count = 0;

/* FIXED_ADC_BFP_PATCH_V1: calibrated layer-shared ADC ranges and power-of-two BFP input residuals. */
typedef enum {
	ADC_RANGE_DYNAMIC_ORACLE = 0,
	ADC_RANGE_FIXED_LAYER = 1,
	ADC_RANGE_OBSERVE_FIXED = 2
} AdcRangeMode;
static AdcRangeMode g_adc_range_mode = ADC_RANGE_DYNAMIC_ORACLE;
static int g_bfp_input = 0;
static float g_adc_percentile = 99.9f;
static const char *g_adc_range_file = NULL;
static const char *g_adc_observe_out = NULL;
#define ADC_OBSERVER_CAP 2000000UL
typedef struct {
	float full_scale;
	float *values;
	unsigned long value_count;
	unsigned long total_values;
	unsigned long clipped_values;
	double signal_sq_sum;
	double error_sq_sum;
} AdcLayerState;
static AdcLayerState g_adc_layer[3];

typedef enum {
	FAULT_MODEL_NONE = 0,
	FAULT_MODEL_HETERO = 1
} FaultModel;
static int g_fault_model = FAULT_MODEL_NONE;
static int g_fault_window = 256;
static float g_fault_lambda_sparse = 1.0f;
static float g_fault_lambda_persistent = 0.2f;
static float g_fault_lambda_temporary = 0.5f;
static float g_fault_sparse_rho = 8.0f;
static float g_fault_alpha_persistent = 1.0e-4f;
static float g_fault_alpha_temporary = 1.0e-4f;
static int g_fault_persistent_len = 64;
static int g_fault_temp_max_duration = 2;
static unsigned long g_fault_sparse_count = 0;
static unsigned long g_fault_persistent_episode_count = 0;
static unsigned long g_fault_persistent_active_count = 0;
static unsigned long g_fault_temporary_count = 0;
static unsigned long g_fault_silent_count = 0;

#define MAC_LAYER_COUNT 3
#define MAC_LAYER_W1 0
#define MAC_LAYER_W2 1
#define MAC_LAYER_W3 2
static const char *g_mac_layer_name[MAC_LAYER_COUNT] = {
	"W1 input",
	"W2 hidden",
	"W3 output"
};
typedef struct {
	unsigned long vector_count;
	unsigned long sample_count;
	unsigned long improved_count;
	unsigned long equal_count;
	unsigned long worsened_count;
	double signal_sq_sum;
	double raw_abs_error_sum;
	double raw_sq_error_sum;
	double raw_max_error;
	double protected_abs_error_sum;
	double protected_sq_error_sum;
	double protected_max_error;
} MacEvalStats;
static MacEvalStats g_mac_eval_total;
static MacEvalStats g_mac_eval_layer[MAC_LAYER_COUNT];

static inline double quant_max_level(int bits) {
	if (bits <= 0)
		return 0.0;
	if (bits > 32)
		bits = 32;
	return ldexp(1.0, bits - 1) - 1.0;
}

static inline float quantize_scaled_scalar(float x, float scale, int bits) {
	double qmax = quant_max_level(bits);
	if (qmax <= 0.0)
		return x;
	if (scale < QUANT_MIN_SCALE)
		return 0.0f;
	double q = nearbyint((double)x / (double)scale * qmax);
	if (q > qmax) q = qmax;
	if (q < -qmax) q = -qmax;
	return (float)((double)scale * q / qmax);
}

static inline float complex quantize_scaled_complex(float complex x, float scale, int bits) {
	return quantize_scaled_scalar(crealf(x), scale, bits) + I * quantize_scaled_scalar(cimagf(x), scale, bits);
}

static inline float max_abs_complex_vector(int n, const float complex *x) {
	float m = 0.0f;
	for (int i = 0; i < n; i++) {
		float ar = fabsf(crealf(x[i]));
		float ai = fabsf(cimagf(x[i]));
		if (ar > m) m = ar;
		if (ai > m) m = ai;
	}
	return m;
}

static int adc_float_compare(const void *a, const void *b) {
	float x = *(const float *)a;
	float y = *(const float *)b;
	return (x > y) - (x < y);
}

static void adc_observe_component(int layer, float value) {
	if (layer < 0 || layer >= MAC_LAYER_COUNT)
		return;
	AdcLayerState *st = &g_adc_layer[layer];
	if (st->values == NULL) {
		st->values = calloc(ADC_OBSERVER_CAP, sizeof(float));
		if (st->values == NULL) {
			printf("Error: Cannot allocate ADC observer\n");
			exit(1);
		}
	}
	if (st->value_count < ADC_OBSERVER_CAP)
		st->values[st->value_count++] = fabsf(value);
}

static void adc_process_complex_vector(int layer, int n, float complex *y) {
	if (g_output_quant_bits <= 0)
		return;
	if (g_adc_range_mode == ADC_RANGE_OBSERVE_FIXED) {
		for (int i = 0; i < n; i++) {
			adc_observe_component(layer, crealf(y[i]));
			adc_observe_component(layer, cimagf(y[i]));
		}
		return;
	}
	float yscale = max_abs_complex_vector(n, y);
	if (g_adc_range_mode == ADC_RANGE_FIXED_LAYER) {
		if (layer < 0 || layer >= MAC_LAYER_COUNT || g_adc_layer[layer].full_scale < QUANT_MIN_SCALE) {
			printf("Error: Missing fixed ADC full scale for layer %d\n", layer);
			exit(1);
		}
		yscale = g_adc_layer[layer].full_scale;
	}
	for (int i = 0; i < n; i++) {
		float complex raw = y[i];
		float complex q = quantize_scaled_complex(raw, yscale, g_output_quant_bits);
		if (g_adc_range_mode == ADC_RANGE_FIXED_LAYER) {
			AdcLayerState *st = &g_adc_layer[layer];
			float rr = crealf(raw), ri = cimagf(raw);
			float er = crealf(q) - rr, ei = cimagf(q) - ri;
			st->total_values += 2;
			st->clipped_values += (fabsf(rr) > yscale) + (fabsf(ri) > yscale);
			st->signal_sq_sum += (double)rr * rr + (double)ri * ri;
			st->error_sq_sum += (double)er * er + (double)ei * ei;
		}
		y[i] = q;
	}
}

static inline float max_abs_real_vector(int n, const float *x) {
	float m = 0.0f;
	for (int i = 0; i < n; i++) {
		float a = fabsf(x[i]);
		if (a > m) m = a;
	}
	return m;
}

static inline void quantize_output_real_vector(int n, float *y) {
	if (g_output_quant_bits <= 0)
		return;
	float yscale = max_abs_real_vector(n, y);
	for (int i = 0; i < n; i++)
		y[i] = quantize_scaled_scalar(y[i], yscale, g_output_quant_bits);
}

static float pow2_ceil_scale(float max_abs) {
	if (max_abs < QUANT_MIN_SCALE)
		return 1.0f;
	return exp2f(ceilf(log2f(max_abs)));
}

static void adc_load_range_file(const char *path) {
	FILE *fp = fopen(path, "r");
	if (fp == NULL) {
		printf("Error: Cannot open ADC range file (%s)\n", path);
		exit(1);
	}
	char line[256];
	int loaded = 0;
	while (fgets(line, sizeof(line), fp) != NULL) {
		int layer;
		float scale;
		if (line[0] == '#' || strstr(line, "layer") != NULL)
			continue;
		if (sscanf(line, "%d,%f", &layer, &scale) == 2 && layer >= 0 && layer < MAC_LAYER_COUNT && scale > 0.0f) {
			g_adc_layer[layer].full_scale = scale;
			loaded++;
		}
	}
	fclose(fp);
	if (loaded != MAC_LAYER_COUNT) {
		printf("Error: ADC range file must contain exactly %d layer rows (loaded %d)\n", MAC_LAYER_COUNT, loaded);
		exit(1);
	}
}

static void adc_write_observed_ranges(void) {
	if (g_adc_range_mode != ADC_RANGE_OBSERVE_FIXED || g_adc_observe_out == NULL)
		return;
	FILE *fp = fopen(g_adc_observe_out, "w");
	if (fp == NULL) {
		printf("Error: Cannot write ADC range file (%s)\n", g_adc_observe_out);
		exit(1);
	}
	fprintf(fp, "layer,full_scale,percentile,n_values\n");
	for (int layer = 0; layer < MAC_LAYER_COUNT; layer++) {
		AdcLayerState *st = &g_adc_layer[layer];
		if (st->value_count == 0) {
			printf("Error: ADC observer layer %d received no values\n", layer);
			exit(1);
		}
		qsort(st->values, st->value_count, sizeof(float), adc_float_compare);
		double pos = ((double)g_adc_percentile / 100.0) * (double)(st->value_count - 1);
		unsigned long lo = (unsigned long)floor(pos);
		unsigned long hi = (unsigned long)ceil(pos);
		double frac = pos - (double)lo;
		float scale = (float)((1.0 - frac) * st->values[lo] + frac * st->values[hi]);
		if (scale < QUANT_MIN_SCALE)
			scale = QUANT_MIN_SCALE;
		st->full_scale = scale;
		fprintf(fp, "%d,%.9g,%.6g,%lu\n", layer, scale, g_adc_percentile, st->value_count);
		printf("ADC observer layer %d: full_scale %.9g percentile %.6g n %lu\n",
			layer, scale, g_adc_percentile, st->value_count);
	}
	fclose(fp);
}

static void adc_print_stats(void) {
	printf("ADC range mode: %s\n",
		g_adc_range_mode == ADC_RANGE_FIXED_LAYER ? "fixed-layer" :
		g_adc_range_mode == ADC_RANGE_OBSERVE_FIXED ? "observe-fixed" : "dynamic-oracle");
	printf("BFP input residuals: %d\n", g_bfp_input);
	for (int layer = 0; layer < MAC_LAYER_COUNT; layer++) {
		AdcLayerState *st = &g_adc_layer[layer];
		if (g_adc_range_mode == ADC_RANGE_FIXED_LAYER && st->total_values > 0) {
			double clip_rate = (double)st->clipped_values / (double)st->total_values;
			double sqnr = st->error_sq_sum > 0.0 && st->signal_sq_sum > 0.0
				? 10.0 * log10(st->signal_sq_sum / st->error_sq_sum) : INFINITY;
			printf("ADC_STATS layer=%d full_scale=%.9g total=%lu clipped=%lu clip_rate=%.9g sqnr_db=%.9g signal_sq=%.17g error_sq=%.17g\n",
				layer, st->full_scale, st->total_values, st->clipped_values,
				clip_rate, sqnr, st->signal_sq_sum, st->error_sq_sum);
		}
	}
}

static inline float max_abs_weight_params(int nrow, int ncol, const float w[nrow][ncol][2], const int mask[nrow][ncol]) {
	float m = 0.0f;
	for (int r = 0; r < nrow; r++)
		for (int c = 0; c < ncol; c++)
			if (mask[r][c]) {
				float t = fabsf(w[r][c][0]);
				float p = fabsf(w[r][c][1]);
				if (t > m) m = t;
				if (p > m) m = p;
			}
	return m;
}

static inline float optical_nrand(void) {
	float u1, u2;
	#pragma omp critical(rand_noise)
	{
		u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
		u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
	}
	return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static inline float complex_abs_max_diff(int n, const float complex *a, const float complex *b) {
	float m = 0.0f;
	for (int i = 0; i < n; i++) {
		float d = cabsf(a[i] - b[i]);
		if (d > m) m = d;
	}
	return m;
}

/* Hyper patameters */
#define	LEARN_RATE	1.0e-6
#define	EPSILON		1.0e-4
#define	EPOCH		150
#define	BATCH		100
#define RAND_SEED	0
/* Activation function (default: AIST) */
#define	ACTF_IDENT	0
#define	ACTF_OEO1	1
#define	ACTF_AIST	2
#define	ACTF_OEO2	5
#define	ACTF_OPT1	6
#define	ACTF_OPT2	7
/* Output function (default: Power) */
#define	OUTF_REAL	0
#define	OUTF_CABS	1
#define	OUTF_POWER	2
/* Loss function (default: MAE) */
#define	LOSSF_MAE	0
#define	LOSSF_CE	1
/* Optimizer (default: SGD) */
#define	OPTIM_SGD	0
#define	OPTIM_ADAM	1
/* Dataset type (default: MNIST) */
#define	DATASET_SYNTH	0
#define	DATASET_MNIST	1
#define	DATASET_FMNIST	2
#define	DATASET_KMNIST	3
#define	DATASET_SARFISH_SLC	4
#define	DATASET_SARFISH_GRD	5
#define	DATASET_RADCHAR	6
#define	DATASET_RADIOML	7
#define	DATASET_HAR	8
#define	DATASET_ISOLET	9
/* MZI model (default: Single) */
#define	MZI_SINGLE	0
#define	MZI_DOUBLE	1
#define	MZI_PHIONLY	2
/* Activation train mode (default: Same) */
#define	ACTTRAIN_NONE	0
#define	ACTTRAIN_SAME	1
#define	ACTTRAIN_PERLAY	2

/* Dataset utils */
#define	MNIST_DIM_FLOAT	784
#define	MNIST_DIM_COMPLEX	(MNIST_DIM_FLOAT / 2)
#define	MNIST_CLASSES	10
#define	RADIOML_DIM_COMPLEX	128
#define	RADIOML_DIM_FLOAT	(RADIOML_DIM_COMPLEX * 2)
#define	RADIOML_CLASSES	11
#define	HAR_DIM_FLOAT	64
#define	HAR_CLASSES	6
#define	ISOLET_DIM_FLOAT	64
#define	ISOLET_CLASSES	26
#define	ISOLET_OUTPUT_DIM	32
#define	INPUTS		MNIST_DIM_FLOAT
#define	HIDDEN1		32
#define	HIDDEN2		32
#define	OUTPUTS		MNIST_CLASSES
#define	MAX_OUTPUTS	ISOLET_OUTPUT_DIM
#define	NUM_TRAIN	60000
#define	NUM_TEST	10000
#define MNIST_TRAIN	"mnist/mnist_train.csv"
#define MNIST_TEST	"mnist/mnist_test.csv"
#define FMNIST_TRAIN	"fmnist/fashion-mnist_train.csv"
#define FMNIST_TEST	"fmnist/fashion-mnist_test.csv"
#define KMNIST_TRAIN	"kmnist/kuzushiji-mnist_train.csv"
#define KMNIST_TEST	"kmnist/kuzushiji-mnist_test.csv"
/* SARFish CSVs use label + 784 features, with four active classes (0..3). */
#define SARFISH_SLC_TRAIN	"sarfish-slc/SLC_train.csv"
#define SARFISH_SLC_TEST	"sarfish-slc/SLC_validation.csv"
#define SARFISH_GRD_TRAIN	"sarfish-grd/GRD_train.csv"
#define SARFISH_GRD_TEST	"sarfish-grd/GRD_validation.csv"
#define RADCHAR_TRAIN	"radchar/radchar_train.csv"
#define RADCHAR_TEST	"radchar/radchar_test.csv"
#define HAR_TRAIN	"har/har_train_pca64.csv"
#define HAR_TEST	"har/har_test_pca64.csv"
#define ISOLET_TRAIN	"isolet/isolet_train64.csv"
#define ISOLET_TEST	"isolet/isolet_test64.csv"
int dataset_active_outputs(int dataset);
int dataset_output_dim(int dataset);
int dataset_input_dim(int dataset);
const char *dataset_name(int dataset);
int parse_dataset_arg(const char *arg);
float dataset_csv_scale(int dataset);
void read_dataset(char *train_file, char *test_file, int max_train, int max_test, int input_dim, int output_dim, float csv_scale, float x_train[max_train][input_dim], float y_train[max_train][output_dim], float x_test[max_test][input_dim], float y_test[max_test][output_dim], int *num_train, int *num_test, int active_outputs);
void read_test_dataset(char *test_file, int max_test, int input_dim, int output_dim, float csv_scale, float x_test[max_test][input_dim], float y_test[max_test][output_dim], int *num_test, int active_outputs);
void synthesize_dataset(int input_dim, int output_dim, int num_train, int num_test, float x_train[num_train][input_dim], float y_train[num_train][output_dim], float x_test[num_test][input_dim], float y_test[num_test][output_dim]);
int load_batch(int batch, int input_dim, int output_dim, int num, int offset, float xb[batch][input_dim], float yb[batch][output_dim], const float x[num][input_dim], const float y[num][output_dim]);
void print_data_x(int input_dim, float x[input_dim]);
void print_data_y(int output_dim, float y[output_dim]);
void load_radioml_split(const char *x_path, const char *y_path, const char *snr_path, int n, float **x, uint8_t **y, int16_t **snr);
void make_onehot_targets(int n, int output_dim, int active_outputs, const uint8_t labels[n], float y[n][output_dim]);

typedef struct {
	int input_dim;
	int hidden1;
	int hidden2;
	int output_dim;
	float *w1;
	float *b1;
	float *w2;
	float *b2;
	float *w3;
	float *b3;
	float w1_scale;
	float w2_scale;
	float w3_scale;
} TorchMlp;

/* Weight utils */
#define	CINPUTS		MNIST_DIM_COMPLEX
#define	W1_N		CINPUTS
#define	W1_NROW		(W1_N / 2)
#define	W1_NCOL		W1_N
#define	W2_N		HIDDEN1
#define	W2_NROW		(W2_N / 2)
#define	W2_NCOL		W2_N
#define	W3_N		HIDDEN2
#define	W3_NROW		(W3_N / 2)
#define	W3_NCOL		W3_N
float urand();
float nrand();
float rand_weight(int in);
void print_weights(int n0, int n1, float w[n0][n1][2]);
void init_weights(int n0, int n1, float w[n0][n1][2]);
void save_weights(char *filename, int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol, int hidden1, int hidden2, float w1[w1_nrow][w1_ncol][2], float w2[w2_nrow][w2_ncol][2], float w3[w3_nrow][w3_ncol][2], float *a1, float *a2, float *b1, float *b2, float shift1[hidden1], float shift2[hidden2]);
void load_weights(char *filename, int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol, int hidden1, int hidden2, float w1[w1_nrow][w1_ncol][2], float w2[w2_nrow][w2_ncol][2], float w3[w3_nrow][w3_ncol][2], float *a1, float *a2, float *b1, float *b2, float shift1[hidden1], float shift2[hidden2]);

/* Time utils */
void start_time();
double get_time();

/*
 * Matrix multiplication
 */
typedef struct {
	float complex *U;
	int *basev;
	int *idx0;
	int *idx1;
	int active;
} MziPlan;

static void free_mzi_plan(MziPlan *plan) {
	free(plan->U);
	free(plan->basev);
	free(plan->idx0);
	free(plan->idx1);
	plan->U = NULL;
	plan->basev = NULL;
	plan->idx0 = NULL;
	plan->idx1 = NULL;
	plan->active = 0;
}

static MziPlan precompute_mzi_plan(int nrow, int ncol, const float w[nrow][ncol][2], const int mask[nrow][ncol]) {
	int c, r, base;
	MziPlan plan;
	int max_active = nrow * ncol;
	plan.active = 0;
	plan.U = malloc(ncol * nrow * 4 * sizeof(float complex));
	plan.basev = malloc((size_t)max_active * sizeof(int));
	plan.idx0 = malloc((size_t)max_active * sizeof(int));
	plan.idx1 = malloc((size_t)max_active * sizeof(int));
	if (plan.U == NULL || plan.basev == NULL || plan.idx0 == NULL || plan.idx1 == NULL) {
		printf("Error: Cannot allocate MZI plan\n");
		exit(1);
	}

	for (c = 0; c < ncol; c++) {
		if (c % 2 == 0) {
			for (r = 0; r < nrow; r++) {
				if (mask[r][c] == 0)
					continue;
				plan.basev[plan.active] = c * nrow * 4 + r * 4;
				plan.idx0[plan.active] = r * 2;
				plan.idx1[plan.active] = r * 2 + 1;
				plan.active++;
			}
		} else {
			for (r = 0; r < nrow - 1; r++) {
				if (mask[r][c] == 0)
					continue;
				plan.basev[plan.active] = c * nrow * 4 + r * 4;
				plan.idx0[plan.active] = r * 2 + 1;
				plan.idx1[plan.active] = r * 2 + 2;
				plan.active++;
			}
		}
	}

	float wscale = (g_weight_quant_bits > 0) ? max_abs_weight_params(nrow, ncol, w, mask) : 1.0f;
	#pragma omp parallel for private(c, r, base)
	for (c = 0; c < ncol; c++)
		for (r = 0; r < nrow; r++) {
			if (mask[r][c] == 0)
				continue;
			base = c * nrow * 4 + r * 4;
			float theta = quantize_scaled_scalar(w[r][c][0], wscale, g_weight_quant_bits);
			float phi = quantize_scaled_scalar(w[r][c][1], wscale, g_weight_quant_bits);
			float h = theta * 0.5f;
			float sh = sinf(h);
			float ch = cosf(h);
			float complex ieh = -sh + I * ch;
			if (fabsf(phi) <= 1.0e-12f) {
				plan.U[base + 0] = ieh * sh;
				plan.U[base + 1] = ieh * ch;
			} else {
				float sp = sinf(phi);
				float cp = cosf(phi);
				float complex ephi = cp + I * sp;
				plan.U[base + 0] = ieh * sh * ephi;
				plan.U[base + 1] = ieh * ch * ephi;
			}
			plan.U[base + 2] = ieh * ch;
			plan.U[base + 3] = -ieh * sh;
	}
	return plan;
}

typedef enum {
	ABFT_STATUS_OK = 0,
	ABFT_STATUS_CORRECTED_SINGLE = 1,
	ABFT_STATUS_MULTI_DETECTED = 2
} AbftStatus;

typedef struct {
	int injected_errors;
	AbftStatus abft_status;
	int freivalds_checked;
	int freivalds_failed;
} MacAttempt;

typedef struct {
	int enabled;
	int sparse_active;
	int sparse_index;
	float complex sparse_delta;
	int persistent_active;
	uint64_t persistent_seed;
	int temporary_active;
	uint64_t temporary_seed;
	int temporary_duration;
} FaultContext;

typedef struct {
	int remaining;
	uint64_t seed;
} FaultLayerState;

static FaultLayerState g_fault_layer[MAC_LAYER_COUNT];

static void mzi_apply_plan_vector(int n, const MziPlan *plan, const float complex *x, float complex *y) {
	for (int i = 0; i < n; i++)
		y[i] = x[i];

	for (int a = 0; a < plan->active; a++) {
		int base = plan->basev[a];
		int i0 = plan->idx0[a];
		int i1 = plan->idx1[a];
		float complex y0 = y[i0];
		float complex y1 = y[i1];
		y[i0] = plan->U[base + 0] * y0 + plan->U[base + 1] * y1;
		y[i1] = plan->U[base + 2] * y0 + plan->U[base + 3] * y1;
	}
}

static int inject_awgn_vector(int n, const float complex *reference, float complex *y) {
	if (g_awgn_sigma <= 0.0f)
		return 0;

	float sigma = g_awgn_sigma;
	if (g_awgn_relative) {
		double ss = 0.0;
		for (int i = 0; i < n; i++) {
			double a = (double)cabsf(reference[i]);
			ss += a * a;
		}
		sigma *= (float)sqrt(ss / (double)n);
	}
	for (int i = 0; i < n; i++)
		y[i] += optical_nrand() * sigma + I * optical_nrand() * sigma;

	#pragma omp atomic
	g_awgn_injected_vector_count++;
	#pragma omp atomic
	g_awgn_injected_error_count += (unsigned long)n;
	return n;
}

static int inject_awgn_real_vector(int n, const float *reference, float *y) {
	if (g_awgn_sigma <= 0.0f)
		return 0;

	float sigma = g_awgn_sigma;
	if (g_awgn_relative) {
		double ss = 0.0;
		for (int i = 0; i < n; i++) {
			double a = (double)reference[i];
			ss += a * a;
		}
		sigma *= (float)sqrt(ss / (double)n);
	}
	for (int i = 0; i < n; i++)
		y[i] += optical_nrand() * sigma;

	#pragma omp atomic
	g_awgn_injected_vector_count++;
	#pragma omp atomic
	g_awgn_injected_error_count += (unsigned long)n;
	return n;
}

static void mac_eval_update_one(MacEvalStats *stats, int n, double signal_sq, double raw_abs, double raw_sq, double raw_max,
	double protected_abs, double protected_sq, double protected_max) {
	stats->vector_count++;
	stats->sample_count += (unsigned long)n;
	stats->signal_sq_sum += signal_sq;
	stats->raw_abs_error_sum += raw_abs;
	stats->raw_sq_error_sum += raw_sq;
	if (raw_max > stats->raw_max_error)
		stats->raw_max_error = raw_max;
	stats->protected_abs_error_sum += protected_abs;
	stats->protected_sq_error_sum += protected_sq;
	if (protected_max > stats->protected_max_error)
		stats->protected_max_error = protected_max;
	if (protected_sq < raw_sq)
		stats->improved_count++;
	else if (protected_sq > raw_sq)
		stats->worsened_count++;
	else
		stats->equal_count++;
}

static void mac_eval_accumulate(int layer, int n, const float complex *reference, const float complex *raw, const float complex *protected) {
	double signal_sq = 0.0;
	double raw_abs = 0.0;
	double raw_sq = 0.0;
	double raw_max = 0.0;
	double protected_abs = 0.0;
	double protected_sq = 0.0;
	double protected_max = 0.0;

	for (int i = 0; i < n; i++) {
		double signal = (double)cabsf(reference[i]);
		double raw_err = (double)cabsf(raw[i] - reference[i]);
		double protected_err = (double)cabsf(protected[i] - reference[i]);
		signal_sq += signal * signal;
		raw_abs += raw_err;
		raw_sq += raw_err * raw_err;
		if (raw_err > raw_max)
			raw_max = raw_err;
		protected_abs += protected_err;
		protected_sq += protected_err * protected_err;
		if (protected_err > protected_max)
			protected_max = protected_err;
	}

	#pragma omp critical(mac_eval_stats)
	{
		mac_eval_update_one(&g_mac_eval_total, n, signal_sq, raw_abs, raw_sq, raw_max, protected_abs, protected_sq, protected_max);
		if (layer >= 0 && layer < MAC_LAYER_COUNT)
			mac_eval_update_one(&g_mac_eval_layer[layer], n, signal_sq, raw_abs, raw_sq, raw_max, protected_abs, protected_sq, protected_max);
	}
}

static float abft_vector_tol(int n, const float complex *reference, const float complex *y) {
	float scale = 1.0f;
	for (int i = 0; i < n; i++) {
		float ar = cabsf(reference[i]);
		float ay = cabsf(y[i]);
		if (ar > scale) scale = ar;
		if (ay > scale) scale = ay;
	}
	return 1.0e-4f * scale + 1.0e-5f;
}

static int abft_update_single_candidate(float s0, float s1, float tol, int n, int *candidate) {
	if (fabsf(s0) <= tol)
		return fabsf(s1) <= tol;

	float posf = s1 / s0;
	int pos = (int)lrintf(posf);
	if (pos < 1 || pos > n || fabsf(posf - (float)pos) > 5.0e-2f)
		return 0;

	int idx = pos - 1;
	if (*candidate >= 0 && *candidate != idx)
		return 0;
	*candidate = idx;
	return 1;
}

static AbftStatus abft_detect_correct_vector(int n, const float complex *reference, float complex *y, int injected_errors) {
	if (!g_abft_enabled || injected_errors <= 0)
		return ABFT_STATUS_OK;

	float tol = abft_vector_tol(n, reference, y);
	float s0r = 0.0f, s1r = 0.0f, s0i = 0.0f, s1i = 0.0f;
	for (int i = 0; i < n; i++) {
		float complex d = y[i] - reference[i];
		float w = (float)(i + 1);
		s0r += crealf(d);
		s1r += w * crealf(d);
		s0i += cimagf(d);
		s1i += w * cimagf(d);
	}

	if (fabsf(s0r) <= tol && fabsf(s1r) <= tol && fabsf(s0i) <= tol && fabsf(s1i) <= tol)
		return ABFT_STATUS_OK;

	#pragma omp atomic
	g_abft_detect_count++;
	if (injected_errors == 1) {
		#pragma omp atomic
		g_abft_single_error_count++;
	}

	int candidate = -1;
	int single_like = 1;
	single_like &= abft_update_single_candidate(s0r, s1r, tol, n, &candidate);
	single_like &= abft_update_single_candidate(s0i, s1i, tol, n, &candidate);
	if (single_like && candidate >= 0) {
		float complex saved = y[candidate];
		y[candidate] -= s0r + I * s0i;
		if (complex_abs_max_diff(n, reference, y) <= 4.0f * tol) {
			#pragma omp atomic
			g_abft_corrected_error_count++;
			return ABFT_STATUS_CORRECTED_SINGLE;
		}
		y[candidate] = saved;
	}

	if (injected_errors == 2) {
		#pragma omp atomic
		g_abft_two_error_detect_count++;
	} else {
		#pragma omp atomic
		g_abft_marked_count++;
	}
	return ABFT_STATUS_MULTI_DETECTED;
}

static uint64_t mix64(uint64_t x) {
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
}

static double fault_unit_interval(uint64_t x) {
	return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

static int fault_event(unsigned long mac_id, int layer, uint64_t salt, float lambda) {
	if (g_fault_model != FAULT_MODEL_HETERO || lambda <= 0.0f)
		return 0;

	int window = g_fault_window > 0 ? g_fault_window : 1;
	double p = (double)lambda / (double)window;
	if (p <= 0.0)
		return 0;
	if (p > 1.0)
		p = 1.0;

	uint64_t key = ((uint64_t)mac_id << 21) ^ ((uint64_t)(layer + 17) << 9) ^ salt;
	return fault_unit_interval(mix64(key)) < p;
}

static float complex fault_complex_sign(uint64_t seed, int index, uint64_t salt) {
	uint64_t h = mix64(seed ^ salt ^ ((uint64_t)(index + 1) * 0x9e3779b97f4a7c15ULL));
	float s = 0.7071067811865476f;
	float r = (h & 1ULL) ? s : -s;
	float im = (h & 2ULL) ? s : -s;
	return r + I * im;
}

static float fault_vector_rms(int n, const float complex *x) {
	double ss = 0.0;
	if (n <= 0)
		return 0.0f;
	for (int i = 0; i < n; i++) {
		double a = (double)cabsf(x[i]);
		ss += a * a;
	}
	return (float)sqrt(ss / (double)n);
}

static float complex fault_sparse_delta(float magnitude, uint64_t seed) {
	float s = magnitude * 0.7071067811865476f;
	uint64_t h = mix64(seed);
	float r = (h & 1ULL) ? s : -s;
	float im = (h & 2ULL) ? s : -s;
	return r + I * im;
}

static void fault_rank1_add_delta(int n, const float complex *x, float complex *y, float alpha, uint64_t seed) {
	if (n <= 0 || alpha <= 0.0f)
		return;

	float complex dot = 0.0f + I * 0.0f;
	for (int i = 0; i < n; i++)
		dot += fault_complex_sign(seed, i, 0x243f6a8885a308d3ULL) * x[i];

	float scale = alpha / sqrtf((float)n);
	for (int i = 0; i < n; i++)
		y[i] += scale * fault_complex_sign(seed, i, 0x13198a2e03707344ULL) * dot;
}

static void fault_context_init(FaultContext *ctx, int layer, int n, const float complex *reference, unsigned long mac_id) {
	memset(ctx, 0, sizeof(*ctx));
	if (g_fault_model != FAULT_MODEL_HETERO)
		return;

	ctx->enabled = 1;
	if (n <= 0)
		return;

	if (fault_event(mac_id, layer, 0xa4093822299f31d0ULL, g_fault_lambda_sparse)) {
		uint64_t seed = mix64(((uint64_t)mac_id << 32) ^ ((uint64_t)(layer + 1) << 16) ^ 0x082efa98ec4e6c89ULL);
		float rms = fault_vector_rms(n, reference);
		ctx->sparse_active = 1;
		ctx->sparse_index = (int)(mix64(seed ^ 0x452821e638d01377ULL) % (uint64_t)n);
		ctx->sparse_delta = fault_sparse_delta(g_fault_sparse_rho * rms, seed);
		#pragma omp atomic
		g_fault_sparse_count++;
	}

	if (fault_event(mac_id, layer, 0x299f31d0082efa98ULL, g_fault_lambda_temporary)) {
		uint64_t seed = mix64(((uint64_t)mac_id << 32) ^ ((uint64_t)(layer + 1) << 16) ^ 0xbe5466cf34e90c6cULL);
		int max_duration = g_fault_temp_max_duration > 0 ? g_fault_temp_max_duration : 1;
		ctx->temporary_active = 1;
		ctx->temporary_seed = seed;
		ctx->temporary_duration = 1 + (int)(mix64(seed ^ 0xc0ac29b7c97c50ddULL) % (uint64_t)max_duration);
		#pragma omp atomic
		g_fault_temporary_count++;
	}

	if (layer >= 0 && layer < MAC_LAYER_COUNT) {
		int started = 0;
		int active = 0;
		uint64_t seed = 0;
		#pragma omp critical(fault_state)
		{
			FaultLayerState *st = &g_fault_layer[layer];
			if (st->remaining <= 0 &&
			    fault_event(mac_id, layer, 0x13198a2e03707344ULL, g_fault_lambda_persistent)) {
				int duration = g_fault_persistent_len > 0 ? g_fault_persistent_len : 1;
				st->remaining = duration;
				st->seed = mix64(((uint64_t)mac_id << 32) ^ ((uint64_t)(layer + 1) << 16) ^ 0x3f84d5b5b5470917ULL);
				started = 1;
			}
			if (st->remaining > 0) {
				active = 1;
				seed = st->seed;
				st->remaining--;
			}
		}
		if (started) {
			#pragma omp atomic
			g_fault_persistent_episode_count++;
		}
		if (active) {
			ctx->persistent_active = 1;
			ctx->persistent_seed = seed;
			#pragma omp atomic
			g_fault_persistent_active_count++;
		}
	}
}

static int fault_context_apply(const FaultContext *ctx, int n, const float complex *x, float complex *y, int attempt_index) {
	int output_errors = 0;
	if (ctx == NULL || !ctx->enabled)
		return 0;

	if (ctx->persistent_active)
		fault_rank1_add_delta(n, x, y, g_fault_alpha_persistent, ctx->persistent_seed);
	if (ctx->temporary_active && attempt_index <= ctx->temporary_duration)
		fault_rank1_add_delta(n, x, y, g_fault_alpha_temporary, ctx->temporary_seed);
	if (ctx->sparse_active && attempt_index == 1 && ctx->sparse_index >= 0 && ctx->sparse_index < n) {
		y[ctx->sparse_index] += ctx->sparse_delta;
		output_errors++;
	}
	return output_errors;
}

static float fault_relative_vector_error(int n, const float complex *reference, const float complex *y) {
	double num = 0.0;
	double den = 0.0;
	for (int i = 0; i < n; i++) {
		double e = (double)cabsf(y[i] - reference[i]);
		double r = (double)cabsf(reference[i]);
		num += e * e;
		den += r * r;
	}
	if (den <= 1.0e-30)
		den = 1.0e-30;
	return (float)sqrt(num / den);
}

static float complex freivalds_projection_value(unsigned long mac_id, int i) {
	uint64_t h = mix64(((uint64_t)mac_id << 32) ^ (uint64_t)(i + 1));
	float r = (h & 1ULL) ? 1.0f : -1.0f;
	float im = (h & 2ULL) ? 1.0f : -1.0f;
	return r + I * im;
}

static int freivalds_projection_pass(int n, const MziPlan *plan, const float complex *x, const float complex *y, unsigned long mac_id, int update_stats) {
	float complex p[n];
	for (int i = 0; i < n; i++)
		p[i] = freivalds_projection_value(mac_id, i);

	for (int a = plan->active - 1; a >= 0; a--) {
		int base = plan->basev[a];
		int i0 = plan->idx0[a];
		int i1 = plan->idx1[a];
		float complex p0 = p[i0];
		float complex p1 = p[i1];
		p[i0] = conjf(plan->U[base + 0]) * p0 + conjf(plan->U[base + 2]) * p1;
		p[i1] = conjf(plan->U[base + 1]) * p0 + conjf(plan->U[base + 3]) * p1;
	}

	float complex lhs = 0.0f + I * 0.0f;
	float complex rhs = 0.0f + I * 0.0f;
	for (int i = 0; i < n; i++) {
		float complex r = freivalds_projection_value(mac_id, i);
		lhs += conjf(r) * y[i];
		rhs += conjf(p[i]) * x[i];
	}

	float diff = cabsf(lhs - rhs);
	float scale = cabsf(lhs) + cabsf(rhs) + 1.0f;
	int pass = diff <= g_freivalds_tol * scale;
	if (update_stats) {
		#pragma omp atomic
		g_freivalds_check_count++;
		if (!pass) {
			#pragma omp atomic
			g_freivalds_detect_count++;
		}
	}
	return pass;
}

static MacAttempt mzi_nx1_mac_attempt(int n, const MziPlan *plan, const float complex *x, const float complex *reference,
	float complex *y, float complex *raw, int run_freivalds, unsigned long mac_id,
	const FaultContext *fault, int attempt_index) {
	MacAttempt attempt;
	attempt.injected_errors = 0;
	attempt.abft_status = ABFT_STATUS_OK;
	attempt.freivalds_checked = 0;
	attempt.freivalds_failed = 0;

	for (int i = 0; i < n; i++)
		y[i] = reference[i];

	attempt.injected_errors += fault_context_apply(fault, n, x, y, attempt_index);
	attempt.injected_errors += inject_awgn_vector(n, reference, y);
	if (raw != NULL)
		for (int i = 0; i < n; i++)
			raw[i] = y[i];
	attempt.abft_status = abft_detect_correct_vector(n, reference, y, attempt.injected_errors);
	if (run_freivalds) {
		attempt.freivalds_checked = 1;
		attempt.freivalds_failed = !freivalds_projection_pass(n, plan, x, y, mac_id, 1);
	}
	return attempt;
}

static void report_xpu_fallback(unsigned long mac_id, int n, const MacAttempt *retry) {
	#pragma omp atomic
	g_xpu_fallback_count++;

	unsigned long printed;
	#pragma omp atomic capture
	printed = ++g_xpu_fallback_print_count;
	if (printed <= g_xpu_fallback_log_limit) {
		#pragma omp critical(fallback_print)
		{
			printf("xPU fallback: MAC vector %lu (N=%d), retry_abft=%d, retry_freivalds_failed=%d\n",
				mac_id, n, retry->abft_status, retry->freivalds_failed);
			fflush(stdout);
		}
	}
}

static void mzi_nx1_mac_protected(int layer, int n, const MziPlan *plan, const float complex *x, float complex *y) {
	unsigned long mac_id;
	#pragma omp atomic capture
	mac_id = ++g_mac_vector_count;

	float complex reference[n];
	float complex raw[n];
	float complex retry[n];
	mzi_apply_plan_vector(n, plan, x, reference);
	FaultContext fault;
	fault_context_init(&fault, layer, n, reference, mac_id);

	int periodic_check = (g_freivalds_period > 0 && (mac_id % (unsigned long)g_freivalds_period) == 0);
	MacAttempt first = mzi_nx1_mac_attempt(n, plan, x, reference, y, raw, periodic_check, mac_id, &fault, 1);
	if (g_recovery_enabled &&
	    (first.abft_status == ABFT_STATUS_MULTI_DETECTED || first.freivalds_failed)) {
		#pragma omp atomic
		g_retry_count++;
		MacAttempt retry_status = first;
		int retry_ok = 0;
		for (int attempt = 1; attempt <= g_retry_max; attempt++) {
			MacAttempt next = mzi_nx1_mac_attempt(n, plan, x, reference, retry, NULL, 1, mac_id, &fault, attempt + 1);
			retry_status = next;
			if (next.abft_status != ABFT_STATUS_MULTI_DETECTED && !next.freivalds_failed) {
				for (int i = 0; i < n; i++)
					y[i] = retry[i];
				#pragma omp atomic
				g_retry_success_count++;
				retry_ok = 1;
				break;
			}
		}
		if (!retry_ok) {
			for (int i = 0; i < n; i++)
				y[i] = reference[i];
			report_xpu_fallback(mac_id, n, &retry_status);
		}
	}
	mac_eval_accumulate(layer, n, reference, raw, y);
	if (g_fault_model == FAULT_MODEL_HETERO && fault_relative_vector_error(n, reference, y) > g_freivalds_tol) {
		#pragma omp atomic
		g_fault_silent_count++;
	}
}

static void matmul_apply_plan(int layer, int batch, int n, int nrow, int ncol, const MziPlan *plan, const float complex x[batch][n], float complex y[batch][n], int quantize_input) {
	int b, i;
	assert(n % 2 == 0);
	assert(nrow == n / 2);
	assert(ncol == n);

	if (batch >= 16 && plan->active >= 1024) {
		#pragma omp parallel for private(b, i)
		for (b = 0; b < batch; b++) {
			float complex xwork[n];
			if (quantize_input && g_input_quant_bits > 0) {
				float xscale = max_abs_complex_vector(n, x[b]);
				for (i = 0; i < n; i++)
					xwork[i] = quantize_scaled_complex(x[b][i], xscale, g_input_quant_bits);
			} else {
				for (i = 0; i < n; i++)
					xwork[i] = x[b][i];
			}
			mzi_nx1_mac_protected(layer, n, plan, xwork, y[b]);
			adc_process_complex_vector(layer, n, y[b]);
		}
	} else {
		for (b = 0; b < batch; b++) {
			float complex xwork[n];
			if (quantize_input && g_input_quant_bits > 0) {
				float xscale = max_abs_complex_vector(n, x[b]);
				for (i = 0; i < n; i++)
					xwork[i] = quantize_scaled_complex(x[b][i], xscale, g_input_quant_bits);
			} else {
				for (i = 0; i < n; i++)
					xwork[i] = x[b][i];
			}
			mzi_nx1_mac_protected(layer, n, plan, xwork, y[b]);
			adc_process_complex_vector(layer, n, y[b]);
		}
	}
}
/*
 * Matrix multiplication
 */
void matmul(int layer, int batch, int n, int nrow, int ncol, const float w[nrow][ncol][2], const int mask[nrow][ncol], const float complex x[batch][n], float complex y[batch][n]) {
	MziPlan plan = precompute_mzi_plan(nrow, ncol, w, mask);
	matmul_apply_plan(layer, batch, n, nrow, ncol, &plan, x, y, 1);
	free_mzi_plan(&plan);
}
/*
 * MZI mask
 */
int compute_mzi_mask(int nrow, int ncol, int mask[nrow][ncol], int n0, int n1) {
	int num = 0;
	for (int c = 0; c < ncol; c++)
		for (int r = 0; r < nrow; r++)
			mask[r][c] = 0;
	for (int c = 0; c < ncol; c++)
		if (c % 2 == 0)
			/* Even column */
			for (int r = 0; r < nrow; r++) {
				int insize, outsize;
				int lb, ub;
				/* Input boundary check */
				insize = (c + 1) * 2;
				lb = r * 2 - insize / 2 + 1;
				ub = r * 2 + insize / 2;
				if (lb < 0) insize -= (0 - lb);
				if (ub > (n0 - 1)) insize -= (ub - (n0 - 1));
				/* Output boundary check */
				outsize = (ncol - c) * 2;
				lb = r * 2 - outsize / 2 + 1;
				ub = r * 2 + outsize / 2;
				if (lb < 0) outsize -= (0 - lb);
				if (ub > (n1 - 1)) outsize -= (ub - (n1 - 1));
				/* Mask */
				if (lb <= n1 - 1) {
					mask[r][c] = 1;
					num++;
				}
			}
		else
			/* Odd column */
			for (int r = 0; r < nrow - 1; r++) {
				int insize, outsize;
				int lb, ub;
				/* Input boundary check */
				insize = (c + 1) * 2;
				lb = (r + 1) * 2 - insize / 2;
				ub = (r + 1) * 2 + insize / 2 - 1;
				if (lb < 0) insize -= (0 - lb);
				if (ub > (n0 - 1)) insize -= (ub - (n0 - 1));
				/* Output boundary check */
				outsize = (ncol - c) * 2;
				lb = (r + 1) * 2 - outsize / 2;
				ub = (r + 1) * 2 + outsize / 2 - 1;
				if (lb < 0) outsize -= (0 - lb);
				if (ub > (n1 - 1)) outsize -= (ub - (n1 - 1));
				/* Mask */
				if (lb <= n1 - 1) {
					mask[r][c] = 1;
					num++;
				}
			}
	return num;
}

/*
 * Activation
 */
void activate(int batch, int actf, float A, float B, int n0, int n1, const float complex x[batch][n0], float complex y[batch][n1], const float shift[n1]) {
	assert(n0 >= n1);
	for (int b = 0; b < batch; b++)
		for (int i = 0; i < n1; i++) {
			if (actf == ACTF_IDENT) {
				y[b][i] = x[b][i];
			} else if (actf == ACTF_OEO1) {
				y[b][i] = A * x[b][i] / (5.0 - 4.0 * cos(B * cabs(x[b][i]) * cabs(x[b][i])));
			} else if (actf == ACTF_AIST) {
				y[b][i] = A * x[b][i] * (1.0 + cexp(I * (B + cimag(x[b][i]))));
			} else if (actf == ACTF_OEO2) {
				y[b][i] = A * x[b][i] * I * cexp(I * (B * cabs(x[b][i]) * cabs(x[b][i]) * 0.5)) * sin(B * cabs(x[b][i]) * cabs(x[b][i]) * 0.5);
			} else if (actf == ACTF_OPT1) {
				y[b][i] = cabs(x[b][i]) * cabs(x[b][i]) * (1.0 - A / (1.0 + cabs(x[b][i]) * cabs(x[b][i]) / B));
				y[b][i] = sqrt(y[b][i]) * cexp(I * shift[i]);
			} else if (actf == ACTF_OPT2) {
                                y[b][i] = cabs(x[b][i]) * sqrt(exp(-1.0 * A / (1.0 + cabs(x[b][i]) * cabs(x[b][i]) / B)));
				y[b][i] = y[b][i] * cexp(I * shift[i]);
			} else {
				printf("Error: Unknown activation function (%d)\n", actf);
				exit(1);
			}
		}
}
void create_random_shift(int shiftdeg, int n, float shift[n]) {
	for (int i = 0; i < n; i++)
		shift[i] = nrand() * M_PI * (float)shiftdeg / 180.0;
}

/*
 * Forward and test
 */
void input(int batch, int n0, int n1, const float x[batch][n0], float complex y[batch][n1]) {
	assert(n0 / 2 == n1);
	for (int b = 0; b < batch; b++)
		for (int i = 0; i < n0; i += 2)
			y[b][i / 2] = x[b][i] + I * x[b][i + 1];
}
void output(int batch, int outf, int n0, int n1, const float complex x[batch][n0], float y[batch][n1]) {
	assert(n0 >= n1);
	for (int b = 0; b < batch; b++)
		for (int i = 0; i < n1; i++) {
			if (outf == OUTF_REAL)
				y[b][i] = creal(x[b][i]);
			else if (outf == OUTF_CABS)
				y[b][i] = cabs(x[b][i]);
			else
				y[b][i] = cabs(x[b][i]) * cabs(x[b][i]);
		}
}
static void optical_linear_real_input(int batch, int nin_real, int ncomplex, int nrow, int ncol,
	const float w[nrow][ncol][2], const int mask[nrow][ncol], const float x[batch][nin_real], float complex y[batch][ncomplex]) {
	if (!g_bfp_input && g_ozaki_split <= 1) {
		float complex xin[batch][ncomplex];
		input(batch, nin_real, ncomplex, x, xin);
		matmul(MAC_LAYER_W1, batch, ncomplex, nrow, ncol, w, mask, xin, y);
		return;
	}

	float residual[batch][nin_real];
	float xpart[batch][nin_real];
	float alpha[batch];
	float complex xin[batch][ncomplex];
	float complex ypart[batch][ncomplex];
	for (int b = 0; b < batch; b++) {
		for (int i = 0; i < nin_real; i++)
			residual[b][i] = x[b][i];
		for (int i = 0; i < ncomplex; i++)
			y[b][i] = 0.0f + I * 0.0f;
	}

	int split_count = g_ozaki_split > 0 ? g_ozaki_split : 1;
	MziPlan plan = precompute_mzi_plan(nrow, ncol, w, mask);
	for (int s = 0; s < split_count; s++) {
		for (int b = 0; b < batch; b++) {
			float scale = max_abs_real_vector(nin_real, residual[b]);
			if (g_bfp_input) {
				alpha[b] = pow2_ceil_scale(scale);
				for (int i = 0; i < nin_real; i++) {
					float normalized = residual[b][i] / alpha[b];
					xpart[b][i] = quantize_scaled_scalar(normalized, 1.0f, g_input_quant_bits);
					residual[b][i] -= alpha[b] * xpart[b][i];
				}
			} else {
				alpha[b] = 1.0f;
				for (int i = 0; i < nin_real; i++) {
					xpart[b][i] = quantize_scaled_scalar(residual[b][i], scale, g_input_quant_bits);
					residual[b][i] -= xpart[b][i];
				}
			}
		}
		input(batch, nin_real, ncomplex, (const float (*)[nin_real])xpart, xin);
		matmul_apply_plan(MAC_LAYER_W1, batch, ncomplex, nrow, ncol, &plan, xin, ypart, 0);
		for (int b = 0; b < batch; b++)
			for (int i = 0; i < ncomplex; i++)
				y[b][i] += alpha[b] * ypart[b][i];
	}
	free_mzi_plan(&plan);
}

static void optical_linear_complex_input(int layer, int batch, int n, int nrow, int ncol,
	const float w[nrow][ncol][2], const int mask[nrow][ncol], const float complex x[batch][n], float complex y[batch][n]) {
	if (!g_bfp_input && g_ozaki_split <= 1) {
		matmul(layer, batch, n, nrow, ncol, w, mask, x, y);
		return;
	}

	float complex residual[batch][n];
	float complex xpart[batch][n];
	float complex ypart[batch][n];
	float alpha[batch];
	for (int b = 0; b < batch; b++) {
		for (int i = 0; i < n; i++) {
			residual[b][i] = x[b][i];
			y[b][i] = 0.0f + I * 0.0f;
		}
	}

	int split_count = g_ozaki_split > 0 ? g_ozaki_split : 1;
	MziPlan plan = precompute_mzi_plan(nrow, ncol, w, mask);
	for (int s = 0; s < split_count; s++) {
		for (int b = 0; b < batch; b++) {
			float scale = max_abs_complex_vector(n, residual[b]);
			if (g_bfp_input) {
				alpha[b] = pow2_ceil_scale(scale);
				for (int i = 0; i < n; i++) {
					float complex normalized = residual[b][i] / alpha[b];
					xpart[b][i] = quantize_scaled_complex(normalized, 1.0f, g_input_quant_bits);
					residual[b][i] -= alpha[b] * xpart[b][i];
				}
			} else {
				alpha[b] = 1.0f;
				for (int i = 0; i < n; i++) {
					xpart[b][i] = quantize_scaled_complex(residual[b][i], scale, g_input_quant_bits);
					residual[b][i] -= xpart[b][i];
				}
			}
		}
		matmul_apply_plan(layer, batch, n, nrow, ncol, &plan, xpart, ypart, 0);
		for (int b = 0; b < batch; b++)
			for (int i = 0; i < n; i++)
				y[b][i] += alpha[b] * ypart[b][i];
	}
	free_mzi_plan(&plan);
}
void softmax(int batch, int n, float y[batch][n]) {
	for (int b = 0; b < batch; b++) {
		float sum = 0;
		float c = y[b][0];
		for (int i = 1; i < n; i++)
			if (c < y[b][i])
				c = y[b][i];
		for (int i = 0; i < n; i++)
			y[b][i] = expf(y[b][i] - c);
		for (int i = 0; i < n; i++)
			sum += y[b][i];
		for (int i = 0; i < n; i++)
			y[b][i] = y[b][i] / sum;
	}
}
float cross_entropy_error(int batch, int n, float y[batch][n], const float t[batch][n]) {
	float sum = 0;
	for (int b = 0; b < batch; b++)
		for (int i = 0; i < n; i++)
			sum += t[b][i] * log(y[b][i] + 1.0e-8);
	return -1.0 * sum / (float)batch;
}
static void mask_inactive_outputs(int batch, int output_dim, int active_outputs, float y[batch][output_dim]) {
	for (int b = 0; b < batch; b++)
		for (int i = active_outputs; i < output_dim; i++)
			y[b][i] = -1.0e9f;
}
float forward(int batch, int input_dim, int cinput_dim, int hidden1, int hidden2, int output_dim, int active_outputs,
	int actf, int lossf, float a1, float a2, float b1, float b2, int outf,
	int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol,
	const float w1[w1_nrow][w1_ncol][2], const float w2[w2_nrow][w2_ncol][2], const float w3[w3_nrow][w3_ncol][2],
	const int mask1[w1_nrow][w1_ncol], const int mask2[w2_nrow][w2_ncol], const int mask3[w3_nrow][w3_ncol],
	const float shift1[hidden1], const float shift2[hidden2],
	const float x[batch][input_dim], const float t[batch][output_dim]) {
	float loss = 0.0;
	float complex y0[batch][cinput_dim];
	float complex x1[batch][hidden1];
	float complex y1[batch][hidden1];
	float complex x2[batch][hidden2];
	float complex y2[batch][hidden2];
	float out[batch][output_dim];
	/* Optical linear layer (CINPUTS * CINPUTS) */
	optical_linear_real_input(batch, input_dim, cinput_dim, w1_nrow, w1_ncol, w1, mask1, x, y0);
	/* Activation function */
	activate(batch, actf, a1, b1, cinput_dim, hidden1, y0, x1, shift1);
	/* Optical linear layer (HIDDEN1 * HIDDEN1) */
	optical_linear_complex_input(MAC_LAYER_W2, batch, hidden1, w2_nrow, w2_ncol, w2, mask2, x1, y1);
	/* Activation function */
	activate(batch, actf, a2, b2, hidden1, hidden2, y1, x2, shift2);
	/* Optical linear layer (HIDDEN2 * HIDDEN2) */
	optical_linear_complex_input(MAC_LAYER_W3, batch, hidden2, w3_nrow, w3_ncol, w3, mask3, x2, y2);
	/* Output function */
	output(batch, outf, hidden2, output_dim, y2, out);
	/* Compute loss */
	if (lossf == LOSSF_MAE) {
		for (int b = 0; b < batch; b++)
			for (int i = 0; i < active_outputs; i++)
				loss += (out[b][i] - t[b][i]) * (out[b][i] - t[b][i]);
	} else {
		mask_inactive_outputs(batch, output_dim, active_outputs, out);
		softmax(batch, output_dim, out);
		loss = cross_entropy_error(batch, output_dim, out, t);
	}
	return loss;
}
int argmax(int n, const float y[n]) {
	float maxy = y[0];
	int maxi = 0;
	for (int i = 1; i < n; i++)
		if (maxy < y[i]) {
			maxy = y[i];
			maxi = i;
		}
	return maxi;
}

typedef struct {
	double loss;
	int correct;
	int n;
} EvalStats;

#define EVAL_MAX_SNRS 64
typedef struct {
	EvalStats all;
	int snrs[EVAL_MAX_SNRS];
	EvalStats by_snr[EVAL_MAX_SNRS];
	int snr_count;
} EvalReport;

static void eval_report_init(EvalReport *report) {
	memset(report, 0, sizeof(*report));
}

static float eval_stats_acc(const EvalStats *stats) {
	if (stats->n <= 0)
		return 0.0f;
	return (float)stats->correct / (float)stats->n;
}

static void eval_stats_add(EvalStats *stats, double loss, int correct) {
	stats->loss += loss;
	stats->correct += correct;
	stats->n++;
}

static EvalStats *eval_report_snr_stats(EvalReport *report, int snr) {
	int pos = 0;
	while (pos < report->snr_count && report->snrs[pos] < snr)
		pos++;
	if (pos < report->snr_count && report->snrs[pos] == snr)
		return &report->by_snr[pos];
	if (report->snr_count >= EVAL_MAX_SNRS)
		return NULL;
	for (int i = report->snr_count; i > pos; i--) {
		report->snrs[i] = report->snrs[i - 1];
		report->by_snr[i] = report->by_snr[i - 1];
	}
	report->snrs[pos] = snr;
	memset(&report->by_snr[pos], 0, sizeof(report->by_snr[pos]));
	report->snr_count++;
	return &report->by_snr[pos];
}

static void evaluate_batch(int batch, int input_dim, int cinput_dim, int hidden1, int hidden2, int output_dim, int active_outputs,
	int actf, int lossf, float a1, float a2, float b1, float b2, int outf,
	int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol,
	const float w1[w1_nrow][w1_ncol][2], const float w2[w2_nrow][w2_ncol][2], const float w3[w3_nrow][w3_ncol][2],
	const int mask1[w1_nrow][w1_ncol], const int mask2[w2_nrow][w2_ncol], const int mask3[w3_nrow][w3_ncol],
	const float shift1[hidden1], const float shift2[hidden2],
	const float x[batch][input_dim], const float t[batch][output_dim], const int16_t *snr, EvalReport *report) {
	float complex y0[batch][cinput_dim];
	float complex x1[batch][hidden1];
	float complex y1[batch][hidden1];
	float complex x2[batch][hidden2];
	float complex y2[batch][hidden2];
	float out[batch][output_dim];

	optical_linear_real_input(batch, input_dim, cinput_dim, w1_nrow, w1_ncol, w1, mask1, x, y0);
	activate(batch, actf, a1, b1, cinput_dim, hidden1, y0, x1, shift1);
	optical_linear_complex_input(MAC_LAYER_W2, batch, hidden1, w2_nrow, w2_ncol, w2, mask2, x1, y1);
	activate(batch, actf, a2, b2, hidden1, hidden2, y1, x2, shift2);
	optical_linear_complex_input(MAC_LAYER_W3, batch, hidden2, w3_nrow, w3_ncol, w3, mask3, x2, y2);
	output(batch, outf, hidden2, output_dim, y2, out);

	if (lossf == LOSSF_CE) {
		mask_inactive_outputs(batch, output_dim, active_outputs, out);
		softmax(batch, output_dim, out);
	}
	for (int b = 0; b < batch; b++) {
		int correct = argmax(active_outputs, out[b]) == argmax(active_outputs, t[b]);
		double sample_loss = 0.0;
		if (lossf == LOSSF_MAE) {
			for (int j = 0; j < active_outputs; j++) {
				double d = (double)out[b][j] - (double)t[b][j];
				sample_loss += d * d;
			}
		} else {
			for (int j = 0; j < active_outputs; j++)
				sample_loss += -(double)t[b][j] * log((double)out[b][j] + 1.0e-8);
		}
		eval_stats_add(&report->all, sample_loss, correct);
		if (snr != NULL) {
			EvalStats *bucket = eval_report_snr_stats(report, snr[b]);
			if (bucket != NULL)
				eval_stats_add(bucket, sample_loss, correct);
		}
	}
}

static void evaluate_network(int num, int input_dim, int cinput_dim, int hidden1, int hidden2, int output_dim, int active_outputs,
	int actf, int lossf, float a1, float a2, float b1, float b2, int outf,
	int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol,
	const float w1[w1_nrow][w1_ncol][2], const float w2[w2_nrow][w2_ncol][2], const float w3[w3_nrow][w3_ncol][2],
	const int mask1[w1_nrow][w1_ncol], const int mask2[w2_nrow][w2_ncol], const int mask3[w3_nrow][w3_ncol],
	const float shift1[hidden1], const float shift2[hidden2],
	const float x[num][input_dim], const float t[num][output_dim], const int16_t *snr, EvalReport *report) {
	eval_report_init(report);
	for (int off = 0; off < num; off += BATCH) {
		int tb = BATCH;
		if (off + tb > num)
			tb = num - off;
		evaluate_batch(tb, input_dim, cinput_dim, hidden1, hidden2, output_dim, active_outputs,
			actf, lossf, a1, a2, b1, b2, outf,
			w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol,
			w1, w2, w3, mask1, mask2, mask3, shift1, shift2,
			(const float (*)[input_dim])x[off], (const float (*)[output_dim])t[off],
			snr == NULL ? NULL : &snr[off], report);
	}
}

static const char *infer_eval_mode(int q, int w, int y, int ozaki_s, int abft) {
	if (q <= 0 && w <= 0 && y <= 0)
		return "high_precision";
	if (ozaki_s > 1 && abft)
		return "decomp_abft";
	if (ozaki_s > 1)
		return "decomp";
	if (q > 0 || w > 0 || y > 0)
		return "direct_low_q";
	return "baseline";
}

static void csv_write_row(FILE *fp, const char *dataset, const char *mode, int epoch,
	int q, int w, int ozaki_s, int abft, const char *snr, const EvalStats *stats) {
	fprintf(fp, "%s,%s,%d,%d,%d,%d,%d,%s,%.10g,%.8f,%d\n",
		dataset, mode, epoch, q, w, ozaki_s, abft, snr,
		stats->loss, eval_stats_acc(stats), stats->n);
}

static void append_eval_csv(const char *path, const char *dataset, const char *mode, int epoch,
	int q, int w, int ozaki_s, int abft, const EvalReport *report) {
	if (path == NULL)
		return;
	FILE *fp = fopen(path, "a+");
	if (fp == NULL) {
		printf("Error: Cannot open CSV output (%s)\n", path);
		return;
	}
	fseek(fp, 0, SEEK_END);
	if (ftell(fp) == 0)
		fprintf(fp, "dataset,mode,epoch,q,w,ozaki_s,abft,snr,loss,acc,n\n");
	csv_write_row(fp, dataset, mode, epoch, q, w, ozaki_s, abft, "all", &report->all);
	for (int i = 0; i < report->snr_count; i++) {
		char snrbuf[32];
		snprintf(snrbuf, sizeof(snrbuf), "%d", report->snrs[i]);
		csv_write_row(fp, dataset, mode, epoch, q, w, ozaki_s, abft, snrbuf, &report->by_snr[i]);
	}
	fclose(fp);
}

static void report_eval_result(int dataset, const char *mode_name, const char *csv_out, int epoch,
	const EvalReport *report) {
	const char *mode = mode_name ? mode_name : infer_eval_mode(g_input_quant_bits, g_weight_quant_bits, g_output_quant_bits, g_ozaki_split, g_abft_enabled);
	append_eval_csv(csv_out, dataset_name(dataset), mode, epoch,
		g_input_quant_bits, g_weight_quant_bits, g_ozaki_split, g_abft_enabled, report);
	if (dataset == DATASET_RADIOML) {
		printf("RadioML SNR all\tloss %.4f\tacc %.2f [%%]\tn %d\n",
			(float)report->all.loss, eval_stats_acc(&report->all) * 100.0f, report->all.n);
		for (int i = 0; i < report->snr_count; i++)
			printf("RadioML SNR %+d\tloss %.4f\tacc %.2f [%%]\tn %d\n",
				report->snrs[i], (float)report->by_snr[i].loss,
				eval_stats_acc(&report->by_snr[i]) * 100.0f, report->by_snr[i].n);
	}
}

static float max_abs_array(const float *x, int n) {
	float m = 0.0f;
	for (int i = 0; i < n; i++) {
		float a = fabsf(x[i]);
		if (a > m)
			m = a;
	}
	return m;
}

static void free_torch_mlp(TorchMlp *mlp) {
	if (!mlp)
		return;
	free(mlp->w1);
	free(mlp->b1);
	free(mlp->w2);
	free(mlp->b2);
	free(mlp->w3);
	free(mlp->b3);
	memset(mlp, 0, sizeof(*mlp));
}

static void read_exact_or_die(FILE *fp, void *ptr, size_t size, size_t count, const char *label) {
	if (fread(ptr, size, count, fp) != count) {
		printf("Error: Cannot read %s from PyTorch MLP weights\n", label);
		exit(1);
	}
}

static void load_torch_mlp(const char *path, TorchMlp *mlp) {
	memset(mlp, 0, sizeof(*mlp));
	FILE *fp = fopen(path, "rb");
	if (!fp) {
		printf("Error: Cannot open PyTorch MLP weights (%s)\n", path);
		exit(1);
	}
	char magic[8];
	int32_t dims[4];
	read_exact_or_die(fp, magic, 1, sizeof(magic), "magic");
	if (memcmp(magic, "RMLMLP1", 8) != 0) {
		printf("Error: Invalid PyTorch MLP weight magic\n");
		exit(1);
	}
	read_exact_or_die(fp, dims, sizeof(int32_t), 4, "dims");
	mlp->input_dim = dims[0];
	mlp->hidden1 = dims[1];
	mlp->hidden2 = dims[2];
	mlp->output_dim = dims[3];
	if (mlp->input_dim != RADIOML_DIM_FLOAT || mlp->output_dim != RADIOML_CLASSES ||
	    mlp->hidden1 < 1 || mlp->hidden2 < 1) {
		printf("Error: Invalid PyTorch MLP dims input=%d hidden1=%d hidden2=%d output=%d\n",
			mlp->input_dim, mlp->hidden1, mlp->hidden2, mlp->output_dim);
		exit(1);
	}
	mlp->w1 = calloc((size_t)mlp->hidden1 * mlp->input_dim, sizeof(float));
	mlp->b1 = calloc((size_t)mlp->hidden1, sizeof(float));
	mlp->w2 = calloc((size_t)mlp->hidden2 * mlp->hidden1, sizeof(float));
	mlp->b2 = calloc((size_t)mlp->hidden2, sizeof(float));
	mlp->w3 = calloc((size_t)mlp->output_dim * mlp->hidden2, sizeof(float));
	mlp->b3 = calloc((size_t)mlp->output_dim, sizeof(float));
	if (!mlp->w1 || !mlp->b1 || !mlp->w2 || !mlp->b2 || !mlp->w3 || !mlp->b3) {
		printf("Error: Cannot allocate PyTorch MLP weights\n");
		exit(1);
	}
	read_exact_or_die(fp, mlp->w1, sizeof(float), (size_t)mlp->hidden1 * mlp->input_dim, "w1");
	read_exact_or_die(fp, mlp->b1, sizeof(float), (size_t)mlp->hidden1, "b1");
	read_exact_or_die(fp, mlp->w2, sizeof(float), (size_t)mlp->hidden2 * mlp->hidden1, "w2");
	read_exact_or_die(fp, mlp->b2, sizeof(float), (size_t)mlp->hidden2, "b2");
	read_exact_or_die(fp, mlp->w3, sizeof(float), (size_t)mlp->output_dim * mlp->hidden2, "w3");
	read_exact_or_die(fp, mlp->b3, sizeof(float), (size_t)mlp->output_dim, "b3");
	fclose(fp);
	mlp->w1_scale = max_abs_array(mlp->w1, mlp->hidden1 * mlp->input_dim);
	mlp->w2_scale = max_abs_array(mlp->w2, mlp->hidden2 * mlp->hidden1);
	mlp->w3_scale = max_abs_array(mlp->w3, mlp->output_dim * mlp->hidden2);
	printf("Loaded PyTorch MLP weights: input %d hidden1 %d hidden2 %d output %d\n",
		mlp->input_dim, mlp->hidden1, mlp->hidden2, mlp->output_dim);
}

static void torch_mlp_dense_layer(const float *x, int in_dim, float *y, int out_dim,
	const float *w, const float *b, float wscale, int quantize_input) {
	float *xwork = NULL;
	if (quantize_input && g_input_quant_bits > 0) {
		xwork = calloc((size_t)in_dim, sizeof(float));
		if (!xwork) {
			printf("Error: Cannot allocate MLP quantized input\n");
			exit(1);
		}
		float xscale = max_abs_real_vector(in_dim, x);
		for (int i = 0; i < in_dim; i++)
			xwork[i] = quantize_scaled_scalar(x[i], xscale, g_input_quant_bits);
		x = xwork;
	}
	for (int o = 0; o < out_dim; o++) {
		float sum = b ? b[o] : 0.0f;
		const float *wr = w + (size_t)o * in_dim;
		for (int i = 0; i < in_dim; i++) {
			float ww = quantize_scaled_scalar(wr[i], wscale, g_weight_quant_bits);
			sum += ww * x[i];
		}
		y[o] = sum;
	}
	#pragma omp atomic
	g_mac_vector_count++;
	inject_awgn_real_vector(out_dim, y, y);
	quantize_output_real_vector(out_dim, y);
	free(xwork);
}

static void torch_mlp_dense_layer_decomp(const float *x, int in_dim, float *y, int out_dim,
	const float *w, const float *b, float wscale) {
	if (g_ozaki_split <= 1) {
		torch_mlp_dense_layer(x, in_dim, y, out_dim, w, b, wscale, 1);
		return;
	}
	float *residual = calloc((size_t)in_dim, sizeof(float));
	float *xpart = calloc((size_t)in_dim, sizeof(float));
	float *ypart = calloc((size_t)out_dim, sizeof(float));
	if (!residual || !xpart || !ypart) {
		printf("Error: Cannot allocate MLP decomp buffers\n");
		exit(1);
	}
	memcpy(residual, x, (size_t)in_dim * sizeof(float));
	for (int o = 0; o < out_dim; o++)
		y[o] = b ? b[o] : 0.0f;
	for (int s = 0; s < g_ozaki_split; s++) {
		float scale = max_abs_real_vector(in_dim, residual);
		for (int i = 0; i < in_dim; i++) {
			xpart[i] = quantize_scaled_scalar(residual[i], scale, g_input_quant_bits);
			residual[i] -= xpart[i];
		}
		torch_mlp_dense_layer(xpart, in_dim, ypart, out_dim, w, NULL, wscale, 0);
		for (int o = 0; o < out_dim; o++)
			y[o] += ypart[o];
	}
	free(residual);
	free(xpart);
	free(ypart);
}

static void relu_inplace(float *x, int n) {
	for (int i = 0; i < n; i++)
		if (x[i] < 0.0f)
			x[i] = 0.0f;
}

static double ce_loss_logits(const float *logits, int n, int target) {
	float m = logits[0];
	for (int i = 1; i < n; i++)
		if (logits[i] > m)
			m = logits[i];
	double sum = 0.0;
	for (int i = 0; i < n; i++)
		sum += exp((double)logits[i] - (double)m);
	return (double)m + log(sum) - (double)logits[target];
}

static void torch_mlp_forward_one(const TorchMlp *mlp, const float *x, float *logits) {
	float *xin = calloc((size_t)mlp->input_dim, sizeof(float));
	float *h1 = calloc((size_t)mlp->hidden1, sizeof(float));
	float *h2 = calloc((size_t)mlp->hidden2, sizeof(float));
	if (!xin || !h1 || !h2) {
		printf("Error: Cannot allocate MLP activations\n");
		exit(1);
	}
	if (mlp->input_dim == RADIOML_DIM_FLOAT) {
		for (int k = 0; k < RADIOML_DIM_COMPLEX; k++) {
			xin[k] = x[k * 2 + 0];
			xin[RADIOML_DIM_COMPLEX + k] = x[k * 2 + 1];
		}
	} else {
		memcpy(xin, x, (size_t)mlp->input_dim * sizeof(float));
	}
	torch_mlp_dense_layer_decomp(xin, mlp->input_dim, h1, mlp->hidden1,
		mlp->w1, mlp->b1, mlp->w1_scale);
	relu_inplace(h1, mlp->hidden1);
	torch_mlp_dense_layer_decomp(h1, mlp->hidden1, h2, mlp->hidden2,
		mlp->w2, mlp->b2, mlp->w2_scale);
	relu_inplace(h2, mlp->hidden2);
	torch_mlp_dense_layer_decomp(h2, mlp->hidden2, logits, mlp->output_dim,
		mlp->w3, mlp->b3, mlp->w3_scale);
	free(xin);
	free(h1);
	free(h2);
}

static void evaluate_torch_mlp(int n, const TorchMlp *mlp, const float x[n][RADIOML_DIM_FLOAT],
	const float y[n][RADIOML_CLASSES], const int16_t *snr, EvalReport *report) {
	eval_report_init(report);
	float logits[RADIOML_CLASSES];
	for (int i = 0; i < n; i++) {
		torch_mlp_forward_one(mlp, x[i], logits);
		int pred = argmax(RADIOML_CLASSES, logits);
		int target = argmax(RADIOML_CLASSES, y[i]);
		double loss = ce_loss_logits(logits, RADIOML_CLASSES, target);
		int correct = (pred == target);
		eval_stats_add(&report->all, loss, correct);
		if (snr) {
			EvalStats *bucket = eval_report_snr_stats(report, snr[i]);
			if (bucket)
				eval_stats_add(bucket, loss, correct);
		}
	}
}

/*
 * Statistics utils
 */
static float minloss = FLT_MAX;
static float maxacc = 0;
static int bsaved = -1;
static float a1saved = 0;
static float a2saved = 0;
static float b1saved = 0;
static float b2saved = 0;

static void print_mac_error_line(const char *label, const char *stage, double mae, double mse, double max_error,
	double signal_sq, double error_sq) {
	double rmse = sqrt(mse);
	if (error_sq > 0.0 && signal_sq > 0.0)
		printf("%s %s: MAE %.8e MSE %.8e RMSE %.8e max %.8e SNR %.2f dB\n",
			label, stage, mae, mse, rmse, max_error, 10.0 * log10(signal_sq / error_sq));
	else if (error_sq <= 0.0)
		printf("%s %s: MAE %.8e MSE %.8e RMSE %.8e max %.8e SNR inf dB\n",
			label, stage, mae, mse, rmse, max_error);
	else
		printf("%s %s: MAE %.8e MSE %.8e RMSE %.8e max %.8e SNR n/a\n",
			label, stage, mae, mse, rmse, max_error);
}

static void print_mac_reduction_line(const char *label, const MacEvalStats *stats) {
	if (stats->raw_sq_error_sum > 0.0 && stats->protected_sq_error_sum > 0.0)
		printf("%s protection: improved %lu equal %lu worsened %lu error_reduction %.2f dB\n",
			label, stats->improved_count, stats->equal_count, stats->worsened_count,
			10.0 * log10(stats->raw_sq_error_sum / stats->protected_sq_error_sum));
	else if (stats->raw_sq_error_sum > 0.0)
		printf("%s protection: improved %lu equal %lu worsened %lu error_reduction inf dB\n",
			label, stats->improved_count, stats->equal_count, stats->worsened_count);
	else
		printf("%s protection: improved %lu equal %lu worsened %lu error_reduction n/a\n",
			label, stats->improved_count, stats->equal_count, stats->worsened_count);
}

static void print_mac_eval_stats(const char *label, const MacEvalStats *stats) {
	if (stats->sample_count == 0)
		return;

	double samples = (double)stats->sample_count;
	double raw_mae = stats->raw_abs_error_sum / samples;
	double raw_mse = stats->raw_sq_error_sum / samples;
	double protected_mae = stats->protected_abs_error_sum / samples;
	double protected_mse = stats->protected_sq_error_sum / samples;
	printf("%s MAC eval: vectors %lu samples %lu signal_RMS %.8e\n",
		label, stats->vector_count, stats->sample_count, sqrt(stats->signal_sq_sum / samples));
	print_mac_error_line(label, "raw_fault", raw_mae, raw_mse, stats->raw_max_error,
		stats->signal_sq_sum, stats->raw_sq_error_sum);
	print_mac_error_line(label, "protected", protected_mae, protected_mse, stats->protected_max_error,
		stats->signal_sq_sum, stats->protected_sq_error_sum);
	print_mac_reduction_line(label, stats);
}

static void print_fault_stats(void) {
	printf("MAC vectors executed: %lu\n", g_mac_vector_count);
	printf("AWGN injected vectors: %lu\n", g_awgn_injected_vector_count);
	printf("AWGN noisy complex output samples: %lu\n", g_awgn_injected_error_count);
	printf("ABFT detections: %lu\n", g_abft_detect_count);
	printf("ABFT single-error vectors: %lu\n", g_abft_single_error_count);
	printf("ABFT corrected errors: %lu\n", g_abft_corrected_error_count);
	printf("ABFT two-error detections: %lu\n", g_abft_two_error_detect_count);
	printf("ABFT marked 3+ or uncorrectable vectors: %lu\n", g_abft_marked_count);
	printf("Freivalds checks: %lu\n", g_freivalds_check_count);
	printf("Freivalds detections: %lu\n", g_freivalds_detect_count);
	printf("Retries: %lu\n", g_retry_count);
	printf("Retry successes: %lu\n", g_retry_success_count);
	printf("xPU fallbacks: %lu\n", g_xpu_fallback_count);
	printf("Retry max attempts: %d\n", g_retry_max);
	printf("Recovery enabled: %d\n", g_recovery_enabled);
	printf("Fault model: %s\n", g_fault_model == FAULT_MODEL_HETERO ? "hetero" : "none");
	if (g_fault_model == FAULT_MODEL_HETERO) {
		double vectors = g_mac_vector_count > 0 ? (double)g_mac_vector_count : 1.0;
		printf("Fault window: %d MAC vectors\n", g_fault_window);
		printf("Fault lambdas: sparse %.6g persistent %.6g temporary %.6g\n",
			g_fault_lambda_sparse, g_fault_lambda_persistent, g_fault_lambda_temporary);
		printf("Fault magnitudes: rho_s %.6g alpha_p %.6g alpha_t %.6g Lp %d temp_maxD %d\n",
			g_fault_sparse_rho, g_fault_alpha_persistent, g_fault_alpha_temporary,
			g_fault_persistent_len, g_fault_temp_max_duration);
		printf("Sparse fault vectors: %lu (%.6f %%)\n",
			g_fault_sparse_count, 100.0 * (double)g_fault_sparse_count / vectors);
		printf("Persistent drift episodes: %lu\n", g_fault_persistent_episode_count);
		printf("Persistent active vectors: %lu (%.6f %%)\n",
			g_fault_persistent_active_count, 100.0 * (double)g_fault_persistent_active_count / vectors);
		printf("Temporary fault vectors: %lu (%.6f %%)\n",
			g_fault_temporary_count, 100.0 * (double)g_fault_temporary_count / vectors);
		printf("Final silent residual vectors: %lu (%.6f %%)\n",
			g_fault_silent_count, 100.0 * (double)g_fault_silent_count / vectors);
	}
	print_mac_eval_stats("Overall", &g_mac_eval_total);
	for (int i = 0; i < MAC_LAYER_COUNT; i++)
		print_mac_eval_stats(g_mac_layer_name[i], &g_mac_eval_layer[i]);
	adc_write_observed_ranges();
	adc_print_stats();
}
void quit(int signum) {
	printf("%s\n", signum == 0 ? "Finished" : "Stopped");
	printf("Elapsed time %f sec\n", get_time() / 1000.0);
	printf("Test %6d\tloss %5.4f\tacc %.2f [%%]\n", bsaved, minloss, maxacc * 100.0);
	printf("Activation parameters: a1 %.4f a2 %.4f b1 %.4f, b2 %.4f\n", a1saved, a2saved, b1saved, b2saved);
	print_fault_stats();
	exit(signum == 0 ? 0 : 1);
}

/*
 * Train and test of optical neural network with SPSA
 */
void perturb_weights(int nrow, int ncol, const float w[nrow][ncol][2], float wp[nrow][ncol][2], float wm[nrow][ncol][2], float z[nrow][ncol][2], const int mask[nrow][ncol], int model, float eps) {
	int i, j;
	//#pragma omp parallel for private(i, j)
	for (i = 0; i < nrow; i++)
		for (j = 0; j < ncol; j++) {
			if (mask[i][j] == 0)
				continue;
			if (model == MZI_SINGLE) {
				z[i][j][0] = nrand();
				wp[i][j][0] = w[i][j][0] + eps * z[i][j][0];
				wm[i][j][0] = w[i][j][0] - eps * z[i][j][0];
			} else if (model == MZI_DOUBLE) {
				z[i][j][0] = nrand();
				wp[i][j][0] = w[i][j][0] + eps * z[i][j][0];
				wm[i][j][0] = w[i][j][0] - eps * z[i][j][0];
				z[i][j][1] = nrand();
				wp[i][j][1] = w[i][j][1] + eps * z[i][j][1];
				wm[i][j][1] = w[i][j][1] - eps * z[i][j][1];
			} else if (model == MZI_PHIONLY) {
				z[i][j][1] = nrand();
				wp[i][j][1] = w[i][j][1] + eps * z[i][j][1];
				wm[i][j][1] = w[i][j][1] - eps * z[i][j][1];
			}
		}
}
void update_weights_sgd(int nrow, int ncol, float w[nrow][ncol][2], const float z[nrow][ncol][2], const int mask[nrow][ncol], int model, float lr, float pgrad) {
	int i, j;
	//#pragma omp parallel for private(i, j)
	for (i = 0; i < nrow; i++)
		for (j = 0; j < ncol; j++) {
			if (mask[i][j] == 0)
				continue;
			if (model == MZI_SINGLE)
				w[i][j][0] -= lr * pgrad * z[i][j][0];
			else if (model == MZI_DOUBLE) {
				w[i][j][0] -= lr * pgrad * z[i][j][0];
				w[i][j][1] -= lr * pgrad * z[i][j][1];
			} else if (model == MZI_PHIONLY)
				w[i][j][1] -= lr * pgrad * z[i][j][1];
		}
}
void update_weights_adam(int nrow, int ncol, float w[nrow][ncol][2], float m[nrow][ncol][2], float v[nrow][ncol][2], const float z[nrow][ncol][2], const int mask[nrow][ncol], int model, float lr, float beta1, float beta2, float beta1t, float beta2t, float pgrad) {
	int i, j;
	float g, mb, vb;
	const float eps = 1.0e-8;
	#pragma omp parallel for private(i, j, g, mb, vb)
	for (i = 0; i < nrow; i++)
		for (j = 0; j < ncol; j++) {
			if (mask[i][j] == 0)
				continue;
			if (model == MZI_SINGLE) {
				g = pgrad * z[i][j][0];
				m[i][j][0] = m[i][j][0] * beta1 + g * (1.0 - beta1);
				v[i][j][0] = v[i][j][0] * beta2 + g * g * (1.0 - beta2);
				mb = m[i][j][0] / (1.0 - beta1t);
				vb = v[i][j][0] / (1.0 - beta2t);
				w[i][j][0] -= lr * mb / (sqrt(vb) + eps);
			} else if (model == MZI_DOUBLE) {
				g = pgrad * z[i][j][0];
				m[i][j][0] = m[i][j][0] * beta1 + g * (1.0 - beta1);
				v[i][j][0] = v[i][j][0] * beta2 + g * g * (1.0 - beta2);
				mb = m[i][j][0] / (1.0 - beta1t);
				vb = v[i][j][0] / (1.0 - beta2t);
				w[i][j][0] -= lr * mb / (sqrt(vb) + eps);
				g = pgrad * z[i][j][1];
				m[i][j][1] = m[i][j][1] * beta1 + g * (1.0 - beta1);
				v[i][j][1] = v[i][j][1] * beta2 + g * g * (1.0 - beta2);
				mb = m[i][j][1] / (1.0 - beta1t);
				vb = v[i][j][1] / (1.0 - beta2t);
				w[i][j][1] -= lr * mb / (sqrt(vb) + eps);
			} else if (model == MZI_PHIONLY) {
				g = pgrad * z[i][j][1];
				m[i][j][1] = m[i][j][1] * beta1 + g * (1.0 - beta1);
				v[i][j][1] = v[i][j][1] * beta2 + g * g * (1.0 - beta2);
				mb = m[i][j][1] / (1.0 - beta1t);
				vb = v[i][j][1] / (1.0 - beta2t);
				w[i][j][1] -= lr * mb / (sqrt(vb) + eps);
			}
		}
}
void perturb_act_params(float a, float b, float *ap, float *bp, float *am, float *bm, float *az, float *bz, float eps) {
	*az = nrand();
	*bz = nrand();
	*ap = a + eps * *az;
	*bp = b + eps * *bz;
	*am = a - eps * *az;
	*bm = b - eps * *bz;
}
void keep_act_params(float a, float b, float *ap, float *bp, float *am, float *bm, float *az, float *bz, float eps) {
	*az = 0;
	*bz = 0;
	*ap = a;
	*bp = b;
	*am = a;
	*bm = b;
}
void update_act_params(float *a, float *b, float az, float bz, float lr, float pgrad) {
	*a -= lr * pgrad * az;
	*b -= lr * pgrad * bz;
}
int main(int argc, char *argv[]) {
	int c, num;
	int offset = 0;
	/* Hyper parameters */
	int dataset = DATASET_MNIST;
	int model = MZI_SINGLE;
	int actf = ACTF_AIST;
	int lossf = LOSSF_MAE;
	int acttrain = ACTTRAIN_SAME;
	int outf = OUTF_POWER;
	int optim = OPTIM_SGD;
	float lr = LEARN_RATE;
	int epoch = EPOCH;
	float eps = EPSILON;
	int seed = RAND_SEED;
	char *infile = NULL;
	char *outfile = NULL;
	int batch = BATCH;
	float adamb1 = 1.0;
	float adamb2 = 1.0;
	int shiftdeg = 30;
	int test_interval = 1;
	int test_num = NUM_TEST;
	int train_num = NUM_TRAIN;
	int available_test_num = NUM_TEST;
	int active_outputs = OUTPUTS;
	int input_dim = INPUTS;
	int cinput_dim = CINPUTS;
	int output_dim = OUTPUTS;
	int w1_nrow = W1_NROW;
	int w1_ncol = W1_NCOL;
	int w2_nrow = W2_NROW;
	int w2_ncol = W2_NCOL;
	int w3_nrow = W3_NROW;
	int w3_ncol = W3_NCOL;
	char radioml_dir[1024] = "data/radioml2016a_onn";
	char radioml_eval_split[16] = "test";
	int radioml_train_n = 0;
	int radioml_val_n = 0;
	int radioml_test_n = 0;
	int loader_check = 0;
	char *csv_out = NULL;
	char *mode_name = NULL;
	char *torch_mlp_weights = NULL;
	/* Trainable parameters of activation functions */
	#define CREATE_ACT_PARAMS(A, B, AP, BP, AM, BM, AZ, BZ, SHIFT, N)\
	static float A = 0.5;\
	static float B = 0.5;\
	static float AP, BP, AM, BM, AZ, BZ;\
	static float SHIFT[N];
	CREATE_ACT_PARAMS(a1, b1, a1p, b1p, a1m, b1m, a1z, b1z, shift1, HIDDEN1)
	CREATE_ACT_PARAMS(a2, b2, a2p, b2p, a2m, b2m, a2z, b2z, shift2, HIDDEN2)

	/* Parse commandline arguments */
	enum {
		OPT_FAULT_MODEL = 1000,
		OPT_HETERO_FAULTS,
		OPT_FAULT_WINDOW,
		OPT_LAMBDA_S,
		OPT_LAMBDA_P,
		OPT_LAMBDA_T,
		OPT_RHO_S,
		OPT_ALPHA_P,
		OPT_ALPHA_T,
		OPT_LP,
		OPT_TEMP_MAXD,
		OPT_TCHECK,
		OPT_RMAX,
		OPT_DETECT_ONLY,
		OPT_AWGN_RELATIVE,
		OPT_EVAL_ONLY,
		OPT_DATASET,
		OPT_RADIOML_DIR,
		OPT_TRAIN_N,
		OPT_VAL_N,
		OPT_TEST_N,
		OPT_RADIOML_EVAL_SPLIT,
		OPT_CSV_OUT,
		OPT_MODE,
		OPT_LOADER_CHECK,
		OPT_TORCH_MLP_WEIGHTS,
		OPT_ADC_BITS,
		OPT_ADC_RANGE_MODE,
		OPT_ADC_RANGE_FILE,
		OPT_ADC_OBSERVE_OUT,
		OPT_ADC_PERCENTILE,
		OPT_BFP_INPUT
	};
	static const struct option long_options[] = {
		{"fault-model", required_argument, NULL, OPT_FAULT_MODEL},
		{"hetero-faults", no_argument, NULL, OPT_HETERO_FAULTS},
		{"fault-window", required_argument, NULL, OPT_FAULT_WINDOW},
		{"lambda-s", required_argument, NULL, OPT_LAMBDA_S},
		{"lambda-p", required_argument, NULL, OPT_LAMBDA_P},
		{"lambda-t", required_argument, NULL, OPT_LAMBDA_T},
		{"rho-s", required_argument, NULL, OPT_RHO_S},
		{"alpha-p", required_argument, NULL, OPT_ALPHA_P},
		{"alpha-t", required_argument, NULL, OPT_ALPHA_T},
		{"Lp", required_argument, NULL, OPT_LP},
		{"temp-maxD", required_argument, NULL, OPT_TEMP_MAXD},
		{"Tcheck", required_argument, NULL, OPT_TCHECK},
		{"Rmax", required_argument, NULL, OPT_RMAX},
		{"detect-only", no_argument, NULL, OPT_DETECT_ONLY},
		{"awgn-relative", no_argument, NULL, OPT_AWGN_RELATIVE},
		{"eval-only", no_argument, NULL, OPT_EVAL_ONLY},
		{"dataset", required_argument, NULL, OPT_DATASET},
		{"radioml-dir", required_argument, NULL, OPT_RADIOML_DIR},
		{"train-n", required_argument, NULL, OPT_TRAIN_N},
		{"val-n", required_argument, NULL, OPT_VAL_N},
		{"test-n", required_argument, NULL, OPT_TEST_N},
		{"radioml-eval-split", required_argument, NULL, OPT_RADIOML_EVAL_SPLIT},
		{"csv-out", required_argument, NULL, OPT_CSV_OUT},
		{"mode", required_argument, NULL, OPT_MODE},
		{"loader-check", no_argument, NULL, OPT_LOADER_CHECK},
		{"torch-mlp-weights", required_argument, NULL, OPT_TORCH_MLP_WEIGHTS},
		{"adc-bits", required_argument, NULL, OPT_ADC_BITS},
		{"adc-range-mode", required_argument, NULL, OPT_ADC_RANGE_MODE},
		{"adc-range-file", required_argument, NULL, OPT_ADC_RANGE_FILE},
		{"adc-observe-out", required_argument, NULL, OPT_ADC_OBSERVE_OUT},
		{"adc-percentile", required_argument, NULL, OPT_ADC_PERCENTILE},
		{"bfp-input", no_argument, NULL, OPT_BFP_INPUT},
		{0, 0, 0, 0}
	};
	while ((c = getopt_long(argc, argv, "d:m:a:L:A:B:t:D:o:p:l:n:e:s:Q:q:W:Y:z:C:G:E:F:U:X:T:N:I:O:h", long_options, NULL)) != -1) {
		switch(c) {
		case OPT_FAULT_MODEL:
			if (strcmp(optarg, "none") == 0)
				g_fault_model = FAULT_MODEL_NONE;
			else if (strcmp(optarg, "hetero") == 0)
				g_fault_model = FAULT_MODEL_HETERO;
			else {
				printf("Error: Unknown fault model (%s)\n", optarg);
				return 1;
			}
			break;
		case OPT_HETERO_FAULTS:
			g_fault_model = FAULT_MODEL_HETERO;
			break;
		case OPT_FAULT_WINDOW:
			g_fault_window = atoi(optarg);
			break;
		case OPT_LAMBDA_S:
			g_fault_lambda_sparse = atof(optarg);
			break;
		case OPT_LAMBDA_P:
			g_fault_lambda_persistent = atof(optarg);
			break;
		case OPT_LAMBDA_T:
			g_fault_lambda_temporary = atof(optarg);
			break;
		case OPT_RHO_S:
			g_fault_sparse_rho = atof(optarg);
			break;
		case OPT_ALPHA_P:
			g_fault_alpha_persistent = atof(optarg);
			break;
		case OPT_ALPHA_T:
			g_fault_alpha_temporary = atof(optarg);
			break;
		case OPT_LP:
			g_fault_persistent_len = atoi(optarg);
			break;
		case OPT_TEMP_MAXD:
			g_fault_temp_max_duration = atoi(optarg);
			break;
		case OPT_TCHECK:
			g_freivalds_period = atoi(optarg);
			break;
		case OPT_RMAX:
			g_retry_max = atoi(optarg);
			break;
		case OPT_DETECT_ONLY:
			g_recovery_enabled = 0;
			break;
		case OPT_AWGN_RELATIVE:
			g_awgn_relative = 1;
			break;
		case OPT_EVAL_ONLY:
			g_eval_only = 1;
			break;
		case OPT_DATASET:
			dataset = parse_dataset_arg(optarg);
			break;
		case OPT_RADIOML_DIR:
			snprintf(radioml_dir, sizeof(radioml_dir), "%s", optarg);
			break;
		case OPT_TRAIN_N:
			radioml_train_n = atoi(optarg);
			break;
		case OPT_VAL_N:
			radioml_val_n = atoi(optarg);
			break;
		case OPT_TEST_N:
			radioml_test_n = atoi(optarg);
			break;
		case OPT_RADIOML_EVAL_SPLIT:
			if (strcmp(optarg, "val") != 0 && strcmp(optarg, "test") != 0) {
				printf("Error: --radioml-eval-split must be val or test\n");
				return 1;
			}
			snprintf(radioml_eval_split, sizeof(radioml_eval_split), "%s", optarg);
			break;
		case OPT_CSV_OUT:
			csv_out = optarg;
			break;
		case OPT_MODE:
			mode_name = optarg;
			break;
		case OPT_LOADER_CHECK:
			loader_check = 1;
			break;
		case OPT_TORCH_MLP_WEIGHTS:
			torch_mlp_weights = optarg;
			break;
		case OPT_ADC_BITS:
			g_output_quant_bits = atoi(optarg);
			g_output_quant_bits_user_set = 1;
			break;
		case OPT_ADC_RANGE_MODE:
			if (strcmp(optarg, "dynamic-oracle") == 0)
				g_adc_range_mode = ADC_RANGE_DYNAMIC_ORACLE;
			else if (strcmp(optarg, "fixed-layer") == 0)
				g_adc_range_mode = ADC_RANGE_FIXED_LAYER;
			else if (strcmp(optarg, "observe-fixed") == 0)
				g_adc_range_mode = ADC_RANGE_OBSERVE_FIXED;
			else {
				printf("Error: Unknown ADC range mode (%s)\n", optarg);
				return 1;
			}
			break;
		case OPT_ADC_RANGE_FILE:
			g_adc_range_file = optarg;
			break;
		case OPT_ADC_OBSERVE_OUT:
			g_adc_observe_out = optarg;
			break;
		case OPT_ADC_PERCENTILE:
			g_adc_percentile = atof(optarg);
			break;
		case OPT_BFP_INPUT:
			g_bfp_input = 1;
			break;
		case 'd':
			dataset = parse_dataset_arg(optarg);
			break;
		case 'm':
			model = atoi(optarg);
			break;
		case 'a':
			actf = atoi(optarg);
			break;
		case 'L':
			lossf = atoi(optarg);
			break;
		case 'A':
			a1 = atof(optarg);
			a2 = atof(optarg);
			break;
		case 'B':
			b1 = atof(optarg);
			b2 = atof(optarg);
			break;
		case 't':
			acttrain = atoi(optarg);
			break;
		case 'D':
			shiftdeg = atoi(optarg);
			break;
		case 'o':
			outf = atoi(optarg);
			break;
		case 'p':
			optim = atoi(optarg);
			break;
		case 'l':
			lr = atof(optarg);
			break;
		case 'n':
			epoch = atoi(optarg);
			break;
		case 'e':
			eps = atof(optarg);
			break;
		case 's':
			seed = atoi(optarg);
			break;
		case 'Q':
			g_input_quant_bits = atoi(optarg);
			g_weight_quant_bits = g_input_quant_bits;
			break;
		case 'q':
			g_input_quant_bits = atoi(optarg);
			break;
		case 'W':
			g_weight_quant_bits = atoi(optarg);
			break;
		case 'Y':
			g_output_quant_bits = atoi(optarg);
			g_output_quant_bits_user_set = 1;
			break;
		case 'z':
			g_ozaki_split = atoi(optarg);
			if (g_ozaki_split < 1) g_ozaki_split = 1;
			if (g_ozaki_split > MAX_OZAKI_SPLIT) g_ozaki_split = MAX_OZAKI_SPLIT;
			break;
		case 'C':
			g_abft_enabled = atoi(optarg) != 0;
			break;
		case 'G':
			g_awgn_sigma = atof(optarg);
			break;
		case 'E':
			g_awgn_legacy_errors_per_vector = atoi(optarg);
			break;
		case 'F':
			g_freivalds_period = atoi(optarg);
			break;
		case 'U':
			g_freivalds_tol = atof(optarg);
			break;
		case 'X':
			g_xpu_fallback_log_limit = (unsigned long)atol(optarg);
			break;
		case 'T':
			test_interval = atoi(optarg);
			break;
		case 'N':
			test_num = atoi(optarg);
			if (test_num < 1) test_num = 1;
			break;
		case 'I':
			infile = optarg;
			break;
		case 'O':
			outfile = optarg;
			break;
		case 'h':
		default:
			printf("Usage: %s [-h] [-d dataset] [--dataset name] [-m model] [-a actfunc] [-L lossfunc] [-A paramA] [-B paramB] [-t acttrain] [-D shiftdeg] [-o outfunc] [-p optimizer] [-l learnrate] [-n epochs] [-e epsilon] [-s rndseed] [-Q quantbits] [-q inputbits] [-W weightbits] [-Y adcbits] [-z sx] [-C abft] [-G awgnsigma] [-E ignored] [-F freivaldsperiod] [-U freivaldstol] [-X fallbacklogs] [-T testinterval] [-N testnum] [-I infile] [-O outfile] [--awgn-relative] [--eval-only] [--radioml-dir dir] [--train-n N] [--val-n N] [--test-n N] [--csv-out file] [--mode name] [--torch-mlp-weights file] [--adc-bits N] [--fault-model none|hetero] [--lambda-s X] [--lambda-p X] [--lambda-t X] [--detect-only]\n", argv[0]);
			printf("-h\n\tDisplay help text and exit.\n");
			printf("-d dataset, --dataset name\n\tSet dataset type (default: %d). Names: synth, mnist, fmnist, kmnist, radchar, radioml, har, isolet.\n\t0: Synthesized, 1: MNIST, 2: Fashion-MNIST, 3: Kuzushiji-MNIST, 4: SARFish-SLC, 5: SARFish-GRD, 6: RadChar, 7: RadioML 2016.10A, 8: UCI HAR PCA64, 9: ISOLET PCA64\n", dataset);
			printf("-m model\n\tSet MZI model (default: %d).\n\t0: Single, 1: Double, 2: Phi only\n", model);
			printf("-a actfunc\n\tSet activation function (default: %d).\n\t0: Identical, 1: OEO1, 2: AIST, 5: OEO2, 6: OPT1, 7: OPT2\n", actf);
			printf("-L lossfunc\n\tSet loss function (default: %d).\n\t0: MAE, 1: CE\n", lossf);
			printf("-A paramA\n\tSet trainable parameter A (default: a1 %.4f, a2 %.4f).\n", a1, a2);
			printf("-B paramB\n\tSet trainable parameter B (default: b1 %.4f, b2 %.4f).\n", b1, b2);
			printf("-t acttrain\n\tSet activation train mode (default: %d).\n\t0: No train, 1: Same params for all layers, 2: Different params for each layer\n", acttrain);
			printf("-D shiftdeg\n\tSet random shift degree for OPT1/OPT2 (default: %d).\n", shiftdeg);
			printf("-o outfunc\n\tSet output function (default: %d).\n\t0: Complex real, 1: Complex abs, 2: Power\n", outf);
			printf("-p optimizer\n\tSet optimizer (default: %d).\n\t0: SGD, 1: Adam\n", optim);
			printf("-l learnrate\n\tSet learning rate (default: %f).\n", lr);
			printf("-n epochs\n\tSet number of epochs (default: %d).\n", epoch);
			printf("-e epsilon\n\tSet epsilon parameter (default: %f).\n", eps);
			printf("-s rndseed\n\tSet random seed (default: %d).\n", seed);
			printf("-Q quantbits\n\tSet both input and weight quantization bits Q (default: %d, 0: off).\n", g_input_quant_bits);
			printf("-q inputbits\n\tSet input quantization bits d for optical MAC (default: %d, 0: off).\n", g_input_quant_bits);
			printf("-W weightbits\n\tSet weight quantization bits w for optical MAC (default: %d, 0: off).\n", g_weight_quant_bits);
			printf("-Y adcbits, --adc-bits adcbits\n\tSet photonic-MAC output/ADC quantization bits q_y (default: q_x from -q, 0: off).\n");
			printf("-z sx\n\tSet input-side residual component count sx (default: %d, 1 disables decomposition, max: %d).\n", g_ozaki_split, MAX_OZAKI_SPLIT);
			printf("-C abft\n\tEnable ABFT for each Nx1 optical MAC vector (default: %d). 0: off, nonzero: on. Corrects 1, detects 2, marks 3+.\n", g_abft_enabled);
			printf("-G awgnsigma\n\tSet iid AWGN sigma injected into every complex optical MAC output element (default: %.8f).\n", g_awgn_sigma);
			printf("--awgn-relative\n\tInterpret -G as sigma times clean output-vector RMS.\n");
			printf("--eval-only\n\tRead only the test/validation CSV and skip training; intended for -I checkpoint sweeps with -n 0.\n");
			printf("-E ignored\n\tDeprecated compatibility option; AWGN is dense and has no per-vector error-count cap.\n");
			printf("-F freivaldsperiod\n\tRun Freivalds-style random projection check every N MAC vectors (default: %d, 0: off).\n", g_freivalds_period);
			printf("-U freivaldstol\n\tSet relative tolerance for Freivalds-style check (default: %.8f).\n", g_freivalds_tol);
			printf("--Tcheck freivaldsperiod\n\tAlias for -F, matching the Fig.4 heterogeneous evaluation option name.\n");
			printf("--Rmax retries\n\tSet retry attempts before trusted xPU fallback (default: %d).\n", g_retry_max);
			printf("--detect-only\n\tRun ABFT/Freivalds detection but leave detected faulty outputs in place; disables retry and xPU fallback for ablation.\n");
			printf("-X fallbacklogs\n\tSet xPU fallback log line limit (default: %lu).\n", g_xpu_fallback_log_limit);
			printf("-T testinterval\n\tSet test interval in epochs (default: %d, 0: skip tests during/after training).\n", test_interval);
			printf("--fault-model none|hetero\n\tEnable heterogeneous stochastic fault stream (default: none). --hetero-faults is an alias for hetero.\n");
			printf("--fault-window N\n\tConvert lambda values to per-MAC-vector probabilities by lambda/N (default: %d).\n", g_fault_window);
			printf("--lambda-s X\n\tExpected sparse output glitches per fault window (default: %.6g).\n", g_fault_lambda_sparse);
			printf("--lambda-p X\n\tExpected persistent coherent drift episodes per fault window (default: %.6g).\n", g_fault_lambda_persistent);
			printf("--lambda-t X\n\tExpected temporary coherent perturbations per fault window (default: %.6g).\n", g_fault_lambda_temporary);
			printf("--rho-s X\n\tSparse glitch magnitude in output-RMS units (default: %.6g).\n", g_fault_sparse_rho);
			printf("--alpha-p X\n\tPersistent rank-1 coherent drift magnitude (default: %.6g).\n", g_fault_alpha_persistent);
			printf("--alpha-t X\n\tTemporary rank-1 coherent drift magnitude (default: %.6g).\n", g_fault_alpha_temporary);
			printf("--Lp N\n\tPersistent episode duration in MAC vectors (default: %d).\n", g_fault_persistent_len);
			printf("--temp-maxD N\n\tMax temporary perturbation duration in executions (default: %d).\n", g_fault_temp_max_duration);
			printf("-N testnum\n\tSet number of test samples used at each test (default: %d).\n", test_num);
			printf("--radioml-dir dir\n\tRead RadioML binary splits from this directory (default: %s).\n", radioml_dir);
			printf("--train-n N --val-n N --test-n N\n\tSet RadioML split counts from meta.json. --radioml-eval-split chooses val or test (default: %s).\n", radioml_eval_split);
			printf("--csv-out file\n\tAppend evaluation rows as dataset,mode,epoch,q,w,ozaki_s,abft,snr,loss,acc,n.\n");
			printf("--mode name\n\tMode label used in CSV output; otherwise inferred from q/w/sx/ABFT.\n");
			printf("--loader-check\n\tLoad the selected dataset/split, validate labels/features, then exit.\n");
			printf("--torch-mlp-weights file\n\tEvaluate a PyTorch-trained RadioML MLP checkpoint in onn.c; use with --eval-only -n 0.\n");
			printf("-I infile\n\tRead weights from file (default: No).\n");
			printf("-O outfile\n\tWrite weights to file (default: No).\n");
			return 0;
		}
	}
	if (!g_output_quant_bits_user_set)
		g_output_quant_bits = g_input_quant_bits;
	if (!(g_adc_percentile > 0.0f && g_adc_percentile <= 100.0f)) {
		printf("Error: --adc-percentile must be in (0,100]\n");
		return 1;
	}
	if (g_adc_range_mode == ADC_RANGE_FIXED_LAYER) {
		if (g_adc_range_file == NULL) {
			printf("Error: --adc-range-file is required for fixed-layer ADC\n");
			return 1;
		}
		adc_load_range_file(g_adc_range_file);
		g_bfp_input = 1;
	}
	if (g_adc_range_mode == ADC_RANGE_OBSERVE_FIXED) {
		if (g_adc_observe_out == NULL) {
			printf("Error: --adc-observe-out is required for observe-fixed ADC\n");
			return 1;
		}
		g_bfp_input = 1;
	}
	if (g_output_quant_bits < 0) {
		printf("Error: output/ADC quantization bits q_y must be >= 0 (got %d)\n", g_output_quant_bits);
		return 1;
	}
	if (g_retry_max < 1)
		g_retry_max = 1;
	if (g_fault_window < 1)
		g_fault_window = 1;
	if (g_fault_persistent_len < 1)
		g_fault_persistent_len = 1;
	if (g_fault_temp_max_duration < 1)
		g_fault_temp_max_duration = 1;
	if (g_freivalds_period < 0)
		g_freivalds_period = 0;

	if (dataset < DATASET_SYNTH || dataset > DATASET_ISOLET) {
		printf("Error: Unknown dataset type (%d)\n", dataset);
		return 1;
	}
	active_outputs = dataset_active_outputs(dataset);
	output_dim = dataset_output_dim(dataset);
	input_dim = dataset_input_dim(dataset);
	if (input_dim % 2 != 0) {
		printf("Error: input_dim must be even (%d)\n", input_dim);
		return 1;
	}
	if (active_outputs > output_dim || output_dim > HIDDEN2) {
		printf("Error: invalid output dimensions active=%d output=%d hidden2=%d\n", active_outputs, output_dim, HIDDEN2);
		return 1;
	}
	cinput_dim = input_dim / 2;
	w1_nrow = cinput_dim / 2;
	w1_ncol = cinput_dim;
	w2_nrow = HIDDEN1 / 2;
	w2_ncol = HIDDEN1;
	w3_nrow = HIDDEN2 / 2;
	w3_ncol = HIDDEN2;
	printf("Dataset type: %d (%s)\n", dataset, dataset_name(dataset));
	printf("Input floats: %d\n", input_dim);
	printf("Input complex dimension: %d\n", cinput_dim);
	printf("Output dimension: %d\n", output_dim);
	printf("Active outputs: %d\n", active_outputs);
	printf("MZI model: %d\n", model);
	printf("Activation function: %d\n", actf);
	printf("Loss function: %d\n", lossf);
	printf("Output function: %d\n", outf);
	printf("Optimizer: %d\n", optim);
	printf("Learning rate: %.8f\n", lr);
	printf("Number of epochs: %d\n", epoch);
	printf("Epsilon: %.8f\n", eps);
	printf("Random seed: %d\n", seed);
	printf("Quantization bit-width q: input %d / weight %d / output %d%s\n",
		g_input_quant_bits, g_weight_quant_bits, g_output_quant_bits,
		g_output_quant_bits_user_set ? "" : " (defaulted to input)");
	printf("Input quantization bits d: %d\n", g_input_quant_bits);
	printf("Weight quantization bits w: %d\n", g_weight_quant_bits);
	printf("Output/ADC quantization bits q_y: %d\n", g_output_quant_bits);
	printf("ADC range mode: %s\n",
		g_adc_range_mode == ADC_RANGE_FIXED_LAYER ? "fixed-layer" :
		g_adc_range_mode == ADC_RANGE_OBSERVE_FIXED ? "observe-fixed" : "dynamic-oracle");
	printf("BFP input residuals: %d\n", g_bfp_input);
	printf("Input residual components sx: %d\n", g_ozaki_split);
	printf("ABFT enabled: %d (correct 1, detect 2, mark 3+)\n", g_abft_enabled);
	printf("AWGN sigma: %.8f\n", g_awgn_sigma);
	printf("AWGN model: iid complex Gaussian noise on every optical MAC output element%s\n",
		g_awgn_relative ? " normalized by clean output-vector RMS" : "");
	if (g_awgn_legacy_errors_per_vector != 0)
		printf("AWGN -E compatibility value ignored: %d\n", g_awgn_legacy_errors_per_vector);
	printf("Freivalds check period: %d\n", g_freivalds_period);
	printf("Freivalds check tolerance: %.8f\n", g_freivalds_tol);
	printf("Retry max attempts: %d\n", g_retry_max);
	printf("Recovery enabled: %d\n", g_recovery_enabled);
	printf("Eval-only mode: %d\n", g_eval_only);
	printf("xPU fallback log limit: %lu\n", g_xpu_fallback_log_limit);
	printf("Fault model: %s\n", g_fault_model == FAULT_MODEL_HETERO ? "hetero" : "none");
	if (g_fault_model == FAULT_MODEL_HETERO) {
		printf("Fault window: %d MAC vectors\n", g_fault_window);
		printf("Fault lambdas: sparse %.6g persistent %.6g temporary %.6g\n",
			g_fault_lambda_sparse, g_fault_lambda_persistent, g_fault_lambda_temporary);
		printf("Fault magnitudes: rho_s %.6g alpha_p %.6g alpha_t %.6g Lp %d temp_maxD %d\n",
			g_fault_sparse_rho, g_fault_alpha_persistent, g_fault_alpha_temporary,
			g_fault_persistent_len, g_fault_temp_max_duration);
	}
	printf("Test interval: %d\n", test_interval);
	printf("Test samples: %d\n", test_num);
	if (dataset == DATASET_RADIOML) {
		printf("RadioML directory: %s\n", radioml_dir);
		printf("RadioML split counts: train %d val %d test %d\n", radioml_train_n, radioml_val_n, radioml_test_n);
		printf("RadioML eval split: %s\n", radioml_eval_split);
	}
	if (csv_out)
		printf("CSV output: %s\n", csv_out);
	if (mode_name)
		printf("CSV mode: %s\n", mode_name);
	if (torch_mlp_weights)
		printf("PyTorch MLP weights file: %s\n", torch_mlp_weights);
	if (infile)
		printf("Input weights file: %s\n", infile);
	if (outfile)
		printf("Output weights file: %s\n", outfile);

	srand(seed);

	float (*w1)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*w1));
	float (*w1p)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*w1p));
	float (*w1m)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*w1m));
	float (*m1)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*m1));
	float (*v1)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*v1));
	float (*z1)[w1_ncol][2] = calloc((size_t)w1_nrow, sizeof(*z1));
	int (*mask1)[w1_ncol] = calloc((size_t)w1_nrow, sizeof(*mask1));
	float (*w2)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*w2));
	float (*w2p)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*w2p));
	float (*w2m)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*w2m));
	float (*m2)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*m2));
	float (*v2)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*v2));
	float (*z2)[w2_ncol][2] = calloc((size_t)w2_nrow, sizeof(*z2));
	int (*mask2)[w2_ncol] = calloc((size_t)w2_nrow, sizeof(*mask2));
	float (*w3)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*w3));
	float (*w3p)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*w3p));
	float (*w3m)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*w3m));
	float (*m3)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*m3));
	float (*v3)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*v3));
	float (*z3)[w3_ncol][2] = calloc((size_t)w3_nrow, sizeof(*z3));
	int (*mask3)[w3_ncol] = calloc((size_t)w3_nrow, sizeof(*mask3));
	if (!w1 || !w1p || !w1m || !m1 || !v1 || !z1 || !mask1 ||
	    !w2 || !w2p || !w2m || !m2 || !v2 || !z2 || !mask2 ||
	    !w3 || !w3p || !w3m || !m3 || !v3 || !z3 || !mask3) {
		printf("Error: Cannot allocate network buffers\n");
		return 1;
	}

	/* Initialize weights */
	init_weights(w1_nrow, w1_ncol, w1);
	init_weights(w2_nrow, w2_ncol, w2);
	init_weights(w3_nrow, w3_ncol, w3);
	create_random_shift(shiftdeg, HIDDEN1, shift1);
	create_random_shift(shiftdeg, HIDDEN2, shift2);
	if (infile)
		load_weights(infile, w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol, HIDDEN1, HIDDEN2, w1, w2, w3, &a1, &a2, &b1, &b2, shift1, shift2);
	printf("Activation parameters: a1 %.4f a2 %.4f b1 %.4f, b2 %.4f\n", a1, a2, b1, b2);
	printf("Activation train mode: %d\n", acttrain);
	printf("Random shift deg (for OPT1/OPT2): %d\n", shiftdeg);

	/* Read train and test datasets */
	if (g_eval_only && epoch != 0) {
		printf("Error: --eval-only requires -n 0\n");
		exit(1);
	}
	float (*x_train)[input_dim] = NULL;
	float (*y_train)[output_dim] = NULL;
	float (*x_test)[input_dim] = NULL;
	float (*y_test)[output_dim] = NULL;
	int16_t *x_test_snr = NULL;
	int16_t *x_train_snr = NULL;
	int max_train_rows = g_eval_only ? 1 : NUM_TRAIN;
	int max_test_rows = NUM_TEST;
	float csv_scale = dataset_csv_scale(dataset);
	if (dataset != DATASET_RADIOML)
		printf("CSV input feature scale divisor: %.8f\n", csv_scale);
	if (dataset == DATASET_SYNTH) {
		train_num = NUM_TRAIN;
		available_test_num = NUM_TEST;
		x_train = calloc((size_t)train_num, sizeof(*x_train));
		y_train = calloc((size_t)train_num, sizeof(*y_train));
		x_test = calloc((size_t)available_test_num, sizeof(*x_test));
		y_test = calloc((size_t)available_test_num, sizeof(*y_test));
		if (!x_train || !y_train || !x_test || !y_test) {
			printf("Error: Cannot allocate synthesized dataset buffers\n");
			exit(1);
		}
		synthesize_dataset(input_dim, output_dim, train_num, available_test_num, x_train, y_train, x_test, y_test);
	} else if (dataset == DATASET_MNIST) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(MNIST_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(MNIST_TRAIN, MNIST_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_FMNIST) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(FMNIST_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(FMNIST_TRAIN, FMNIST_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_KMNIST) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(KMNIST_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(KMNIST_TRAIN, KMNIST_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_SARFISH_SLC) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(SARFISH_SLC_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(SARFISH_SLC_TRAIN, SARFISH_SLC_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_SARFISH_GRD) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(SARFISH_GRD_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(SARFISH_GRD_TRAIN, SARFISH_GRD_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_RADCHAR) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(RADCHAR_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(RADCHAR_TRAIN, RADCHAR_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_HAR) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(HAR_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(HAR_TRAIN, HAR_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_ISOLET) {
		if (g_eval_only) {
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_test || !y_test) { printf("Error: Cannot allocate test buffers\n"); exit(1); }
			read_test_dataset(ISOLET_TEST, max_test_rows, input_dim, output_dim, csv_scale, x_test, y_test, &available_test_num, active_outputs);
		} else {
			x_train = calloc((size_t)max_train_rows, sizeof(*x_train));
			y_train = calloc((size_t)max_train_rows, sizeof(*y_train));
			x_test = calloc((size_t)max_test_rows, sizeof(*x_test));
			y_test = calloc((size_t)max_test_rows, sizeof(*y_test));
			if (!x_train || !y_train || !x_test || !y_test) { printf("Error: Cannot allocate dataset buffers\n"); exit(1); }
			read_dataset(ISOLET_TRAIN, ISOLET_TEST, max_train_rows, max_test_rows, input_dim, output_dim, csv_scale, x_train, y_train, x_test, y_test, &train_num, &available_test_num, active_outputs);
		}
	} else if (dataset == DATASET_RADIOML) {
		int eval_n = (strcmp(radioml_eval_split, "val") == 0) ? radioml_val_n : radioml_test_n;
		const char *eval_prefix = (strcmp(radioml_eval_split, "val") == 0) ? "val" : "test";
		if (eval_n < 1) {
			printf("Error: RadioML requires --%s-n with a positive count\n", eval_prefix);
			exit(1);
		}
		char x_path[1200], y_path[1200], snr_path[1200];
		uint8_t *labels = NULL;
		float *x_raw = NULL;
		snprintf(x_path, sizeof(x_path), "%s/%s_x.bin", radioml_dir, eval_prefix);
		snprintf(y_path, sizeof(y_path), "%s/%s_y.u8", radioml_dir, eval_prefix);
		snprintf(snr_path, sizeof(snr_path), "%s/%s_snr.i16", radioml_dir, eval_prefix);
		load_radioml_split(x_path, y_path, snr_path, eval_n, &x_raw, &labels, &x_test_snr);
		x_test = (float (*)[input_dim])x_raw;
		available_test_num = eval_n;
		y_test = calloc((size_t)available_test_num, sizeof(*y_test));
		if (!y_test) { printf("Error: Cannot allocate RadioML target buffer\n"); exit(1); }
		make_onehot_targets(available_test_num, output_dim, active_outputs, labels, y_test);
		free(labels);
		if (!g_eval_only) {
			if (radioml_train_n < 1) {
				printf("Error: RadioML training requires --train-n with a positive count\n");
				exit(1);
			}
			snprintf(x_path, sizeof(x_path), "%s/train_x.bin", radioml_dir);
			snprintf(y_path, sizeof(y_path), "%s/train_y.u8", radioml_dir);
			snprintf(snr_path, sizeof(snr_path), "%s/train_snr.i16", radioml_dir);
			x_raw = NULL;
			load_radioml_split(x_path, y_path, snr_path, radioml_train_n, &x_raw, &labels, &x_train_snr);
			x_train = (float (*)[input_dim])x_raw;
			train_num = radioml_train_n;
			y_train = calloc((size_t)train_num, sizeof(*y_train));
			if (!y_train) { printf("Error: Cannot allocate RadioML train target buffer\n"); exit(1); }
			make_onehot_targets(train_num, output_dim, active_outputs, labels, y_train);
			free(labels);
		}
	} else {
		printf("Error: Unknown dataset type (%d)\n", dataset);
		exit(1);
	}
	if (loader_check) {
		printf("Loader check OK: dataset=%s train=%d eval=%d input_dim=%d output_dim=%d\n",
			dataset_name(dataset), g_eval_only ? 0 : train_num, available_test_num, input_dim, output_dim);
		return 0;
	}
	if (g_eval_only)
		train_num = 0;
	if (!g_eval_only && train_num < batch) {
		printf("Error: Number of train data (%d) is smaller than batch size (%d)\n", train_num, batch);
		exit(1);
	}
	if (available_test_num < 1) {
		printf("Error: Number of test data is zero\n");
		exit(1);
	}
	if (test_num > available_test_num)
		test_num = available_test_num;
	int train_steps = g_eval_only ? 0 : train_num / batch;
	printf("Effective train data: %d\n", train_num);
	printf("Effective test data: %d\n", test_num);

	if (torch_mlp_weights) {
		start_time();
		if (dataset != DATASET_RADIOML) {
			printf("Error: --torch-mlp-weights is currently only supported for RadioML\n");
			exit(1);
		}
		if (!g_eval_only || epoch != 0) {
			printf("Error: --torch-mlp-weights requires --eval-only -n 0\n");
			exit(1);
		}
		TorchMlp mlp;
		load_torch_mlp(torch_mlp_weights, &mlp);
		EvalReport eval;
		evaluate_torch_mlp(test_num, &mlp,
			(const float (*)[RADIOML_DIM_FLOAT])x_test,
			(const float (*)[RADIOML_CLASSES])y_test,
			x_test_snr, &eval);
		float loss = (float)eval.all.loss;
		float acc = eval_stats_acc(&eval.all);
		printf("Final Test\tloss %5.4f\tacc %.2f [%%]\n", loss, acc * 100.0);
		report_eval_result(dataset, mode_name, csv_out, epoch, &eval);
		maxacc = acc;
		minloss = loss;
		bsaved = epoch;
		free_torch_mlp(&mlp);
		quit(0);
	}

	/* Train weights by SPSA */
	signal(SIGINT, quit);
	start_time();
	memcpy(w1p, w1, (size_t)w1_nrow * sizeof(*w1));
	memcpy(w1m, w1, (size_t)w1_nrow * sizeof(*w1));
	memcpy(w2p, w2, (size_t)w2_nrow * sizeof(*w2));
	memcpy(w2m, w2, (size_t)w2_nrow * sizeof(*w2));
	memcpy(w3p, w3, (size_t)w3_nrow * sizeof(*w3));
	memcpy(w3m, w3, (size_t)w3_nrow * sizeof(*w3));
	num = compute_mzi_mask(w1_nrow, w1_ncol, mask1, cinput_dim, HIDDEN1);
	printf("W1 mask: %d / %d = %.2f %% used\n", num, w1_nrow * w1_ncol, (float)num / (w1_nrow * w1_ncol) * 100.0);
	num = compute_mzi_mask(w2_nrow, w2_ncol, mask2, HIDDEN1, HIDDEN2);
	printf("W2 mask: %d / %d = %.2f %% used\n", num, w2_nrow * w2_ncol, (float)num / (w2_nrow * w2_ncol) * 100.0);
	num = compute_mzi_mask(w3_nrow, w3_ncol, mask3, HIDDEN2, output_dim);
	printf("W3 mask: %d / %d = %.2f %% used\n", num, w3_nrow * w3_ncol, (float)num / (w3_nrow * w3_ncol) * 100.0);
	for (int b = 0; b < epoch * train_steps; b++) {
		float lossp, lossm, pgrad;
		float x[BATCH][input_dim], y[BATCH][output_dim];
		/* Perturb weights */
		perturb_weights(w1_nrow, w1_ncol, w1, w1p, w1m, z1, mask1, model, eps);
		perturb_weights(w2_nrow, w2_ncol, w2, w2p, w2m, z2, mask2, model, eps);
		perturb_weights(w3_nrow, w3_ncol, w3, w3p, w3m, z3, mask3, model, eps);
		if (acttrain == ACTTRAIN_NONE) {
			keep_act_params(a1, b1, &a1p, &b1p, &a1m, &b1m, &a1z, &b1z, eps);
			keep_act_params(a2, b2, &a2p, &b2p, &a2m, &b2m, &a2z, &b2z, eps);
		} else if (acttrain == ACTTRAIN_SAME) {
			perturb_act_params(a1, b1, &a1p, &b1p, &a1m, &b1m, &a1z, &b1z, eps);
			a2p = a1p; b2p = b1p; a2m = a1m; b2m = b1m; a2z = a1z; b2z = b1z;
		} else if (acttrain == ACTTRAIN_PERLAY) {
			perturb_act_params(a1, b1, &a1p, &b1p, &a1m, &b1m, &a1z, &b1z, eps);
			perturb_act_params(a2, b2, &a2p, &b2p, &a2m, &b2m, &a2z, &b2z, eps);
		}
		/* Estimate gradients */
		offset = load_batch(batch, input_dim, output_dim, train_num, offset, x, y, x_train, y_train);
		lossp = forward(batch, input_dim, cinput_dim, HIDDEN1, HIDDEN2, output_dim, active_outputs,
			actf, lossf, a1p, a2p, b1p, b2p, outf,
			w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol,
			w1p, w2p, w3p, mask1, mask2, mask3, shift1, shift2, x, y);
		lossm = forward(batch, input_dim, cinput_dim, HIDDEN1, HIDDEN2, output_dim, active_outputs,
			actf, lossf, a1m, a2m, b1m, b2m, outf,
			w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol,
			w1m, w2m, w3m, mask1, mask2, mask3, shift1, shift2, x, y);
		pgrad = (lossp - lossm) / (2.0 * eps);
		/* Update weights */
		if (optim == OPTIM_SGD) {
			update_weights_sgd(w1_nrow, w1_ncol, w1, z1, mask1, model, lr, pgrad);
			update_weights_sgd(w2_nrow, w2_ncol, w2, z2, mask2, model, lr, pgrad);
			update_weights_sgd(w3_nrow, w3_ncol, w3, z3, mask3, model, lr, pgrad);
		} else {
			adamb1 *= 0.9;
			adamb2 *= 0.999;
			update_weights_adam(w1_nrow, w1_ncol, w1, m1, v1, z1, mask1, model, lr, 0.9, 0.999, adamb1, adamb2, pgrad);
			update_weights_adam(w2_nrow, w2_ncol, w2, m2, v2, z2, mask2, model, lr, 0.9, 0.999, adamb1, adamb2, pgrad);
			update_weights_adam(w3_nrow, w3_ncol, w3, m3, v3, z3, mask3, model, lr, 0.9, 0.999, adamb1, adamb2, pgrad);
		}
		update_act_params(&a1, &b1, a1z, b1z, lr, pgrad);
		update_act_params(&a2, &b2, a2z, b2z, lr, pgrad);
		/* Show test loss and accuracy */
		if (test_interval > 0 && b % (train_steps * test_interval) == 0) {
			EvalReport eval;
			evaluate_network(test_num, input_dim, cinput_dim, HIDDEN1, HIDDEN2, output_dim, active_outputs,
				actf, lossf, a1, a2, b1, b2, outf,
				w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol,
				w1, w2, w3, mask1, mask2, mask3, shift1, shift2,
				x_test, y_test, dataset == DATASET_RADIOML ? x_test_snr : NULL, &eval);
			float loss = (float)eval.all.loss;
			float acc = eval_stats_acc(&eval.all);
			printf("Test %6d\tloss %5.4f\tacc %.2f [%%] %.4f %.4f %.4f %.4f\n", b / train_steps, loss, acc * 100.0, a1, a2, b1, b2);
			report_eval_result(dataset, mode_name, csv_out, b / train_steps, &eval);
			fflush(stdout);
			if (maxacc < acc) {
				maxacc = acc; minloss = loss;
				bsaved = b / train_steps;
				a1saved = a1; a2saved = a2; b1saved = b1; b2saved = b2;
			}
		}
	}

	/* Save train results */
	if (test_interval > 0) {
		EvalReport eval;
		evaluate_network(test_num, input_dim, cinput_dim, HIDDEN1, HIDDEN2, output_dim, active_outputs,
			actf, lossf, a1, a2, b1, b2, outf,
			w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol,
			w1, w2, w3, mask1, mask2, mask3, shift1, shift2,
			x_test, y_test, dataset == DATASET_RADIOML ? x_test_snr : NULL, &eval);
		float loss = (float)eval.all.loss;
		float acc = eval_stats_acc(&eval.all);
		printf("Final Test\tloss %5.4f\tacc %.2f [%%]\n", loss, acc * 100.0);
		report_eval_result(dataset, mode_name, csv_out, epoch, &eval);
		if (maxacc < acc) {
			maxacc = acc; minloss = loss;
			bsaved = epoch;
			a1saved = a1; a2saved = a2; b1saved = b1; b2saved = b2;
		}
	}
	if (outfile)
		save_weights(outfile, w1_nrow, w1_ncol, w2_nrow, w2_ncol, w3_nrow, w3_ncol, HIDDEN1, HIDDEN2, w1, w2, w3, &a1, &a2, &b1, &b2, shift1, shift2);
	quit(0);
	return 0;
}

/*
 * Dataset utils
 */
#define	BUF_SIZE	16384
int dataset_active_outputs(int dataset) {
	if (dataset == DATASET_SARFISH_SLC || dataset == DATASET_SARFISH_GRD)
		return 4;
	if (dataset == DATASET_RADCHAR)
		return 5;
	if (dataset == DATASET_RADIOML)
		return RADIOML_CLASSES;
	if (dataset == DATASET_HAR)
		return HAR_CLASSES;
	if (dataset == DATASET_ISOLET)
		return ISOLET_CLASSES;
	return OUTPUTS;
}
int dataset_output_dim(int dataset) {
	if (dataset == DATASET_RADIOML)
		return RADIOML_CLASSES;
	if (dataset == DATASET_ISOLET)
		return ISOLET_OUTPUT_DIM;
	return OUTPUTS;
}
int dataset_input_dim(int dataset) {
	if (dataset == DATASET_RADIOML)
		return RADIOML_DIM_FLOAT;
	if (dataset == DATASET_HAR)
		return HAR_DIM_FLOAT;
	if (dataset == DATASET_ISOLET)
		return ISOLET_DIM_FLOAT;
	return INPUTS;
}
const char *dataset_name(int dataset) {
	switch (dataset) {
	case DATASET_SYNTH: return "synth";
	case DATASET_MNIST: return "mnist";
	case DATASET_FMNIST: return "fmnist";
	case DATASET_KMNIST: return "kmnist";
	case DATASET_SARFISH_SLC: return "sarfish_slc";
	case DATASET_SARFISH_GRD: return "sarfish_grd";
	case DATASET_RADCHAR: return "radchar";
	case DATASET_RADIOML: return "radioml";
	case DATASET_HAR: return "har";
	case DATASET_ISOLET: return "isolet";
	default: return "unknown";
	}
}
int parse_dataset_arg(const char *arg) {
	if (strcmp(arg, "synth") == 0) return DATASET_SYNTH;
	if (strcmp(arg, "mnist") == 0) return DATASET_MNIST;
	if (strcmp(arg, "fmnist") == 0 || strcmp(arg, "fashion-mnist") == 0) return DATASET_FMNIST;
	if (strcmp(arg, "kmnist") == 0) return DATASET_KMNIST;
	if (strcmp(arg, "sarfish-slc") == 0 || strcmp(arg, "sarfish_slc") == 0) return DATASET_SARFISH_SLC;
	if (strcmp(arg, "sarfish-grd") == 0 || strcmp(arg, "sarfish_grd") == 0) return DATASET_SARFISH_GRD;
	if (strcmp(arg, "radchar") == 0) return DATASET_RADCHAR;
	if (strcmp(arg, "radioml") == 0 || strcmp(arg, "radioml2016a") == 0) return DATASET_RADIOML;
	if (strcmp(arg, "har") == 0 || strcmp(arg, "uci-har") == 0 || strcmp(arg, "uci_har") == 0) return DATASET_HAR;
	if (strcmp(arg, "isolet") == 0) return DATASET_ISOLET;
	char *end = NULL;
	long v = strtol(arg, &end, 10);
	if (end != NULL && *end == '\0')
		return (int)v;
	printf("Error: Unknown dataset name (%s)\n", arg);
	exit(1);
}
float dataset_csv_scale(int dataset) {
	if (dataset == DATASET_RADCHAR || dataset == DATASET_HAR || dataset == DATASET_ISOLET)
		return 1.0f;
	return 255.0f;
}
void read_dataset(char *train_file, char *test_file, int max_train, int max_test, int input_dim, int output_dim, float csv_scale, float x_train[max_train][input_dim], float y_train[max_train][output_dim], float x_test[max_test][input_dim], float y_test[max_test][output_dim], int *num_train, int *num_test, int active_outputs) {
	int i, j;
	char buf[BUF_SIZE];
	FILE *fp;
	/* Train data */
	if ((fp = fopen(train_file, "r")) == NULL) {
		printf("Error: Cannot open file (%s)\n", train_file);
		exit(1);
	}
	i = 0;
	while (fgets(buf, BUF_SIZE, fp) != NULL) {
		char *token;
		int val;
		float fval;
		if (i >= max_train) {
			printf("Error: Too many train rows in %s (max %d)\n", train_file, max_train);
			exit(1);
		}
		token = strtok(buf, ",");
		j = 0;
		while (token != NULL) {
			if (j == 0) {
				sscanf(token, "%d", &val);
				if (val < 0 || val >= active_outputs) {
					printf("Error: Invalid train label %d in %s\n", val, train_file);
					exit(1);
				}
				for (int k = 0; k < output_dim; k++)
					y_train[i][k] = (k == val) ? 1.0 : 0.0;
			} else if (j <= input_dim) {
				sscanf(token, "%f", &fval);
				x_train[i][j - 1] = fval / csv_scale;
			} else {
				printf("Error: Too many columns in %s at train row %d\n", train_file, i);
				exit(1);
			}
			j++;
			token = strtok(NULL, ",");
		}
		if (j != input_dim + 1) {
			printf("Error: Invalid column count %d in %s at train row %d (expected %d)\n", j, train_file, i, input_dim + 1);
			exit(1);
		}
		i++;
	}
	fclose(fp);
	if (i == 0) {
		printf("Error: No train data in %s\n", train_file);
		exit(1);
	}
	*num_train = i;
	printf("Number of train data: %d\n", i);
	/* Test data */
	if ((fp = fopen(test_file, "r")) == NULL) {
		printf("Error: Cannot open file (%s)\n", test_file);
		exit(1);
	}
	i = 0;
	while (fgets(buf, BUF_SIZE, fp) != NULL) {
		char *token;
		int val;
		float fval;
		if (i >= max_test) {
			printf("Error: Too many test rows in %s (max %d)\n", test_file, max_test);
			exit(1);
		}
		token = strtok(buf, ",");
		j = 0;
		while (token != NULL) {
			if (j == 0) {
				sscanf(token, "%d", &val);
				if (val < 0 || val >= active_outputs) {
					printf("Error: Invalid test label %d in %s\n", val, test_file);
					exit(1);
				}
				for (int k = 0; k < output_dim; k++)
					y_test[i][k] = (k == val) ? 1.0 : 0.0;
			} else if (j <= input_dim) {
				sscanf(token, "%f", &fval);
				x_test[i][j - 1] = fval / csv_scale;
			} else {
				printf("Error: Too many columns in %s at test row %d\n", test_file, i);
				exit(1);
			}
			j++;
			token = strtok(NULL, ",");
		}
		if (j != input_dim + 1) {
			printf("Error: Invalid column count %d in %s at test row %d (expected %d)\n", j, test_file, i, input_dim + 1);
			exit(1);
		}
		i++;
	}
	fclose(fp);
	if (i == 0) {
		printf("Error: No test data in %s\n", test_file);
		exit(1);
	}
	*num_test = i;
	printf("Number of test data: %d\n", i);
}
void read_test_dataset(char *test_file, int max_test, int input_dim, int output_dim, float csv_scale, float x_test[max_test][input_dim], float y_test[max_test][output_dim], int *num_test, int active_outputs) {
	int i, j;
	char buf[BUF_SIZE];
	FILE *fp;

	if ((fp = fopen(test_file, "r")) == NULL) {
		printf("Error: Cannot open file (%s)\n", test_file);
		exit(1);
	}
	i = 0;
	while (fgets(buf, BUF_SIZE, fp) != NULL) {
		char *token;
		int val;
		float fval;
		if (i >= max_test) {
			printf("Error: Too many test rows in %s (max %d)\n", test_file, max_test);
			exit(1);
		}
		token = strtok(buf, ",");
		j = 0;
		while (token != NULL) {
			if (j == 0) {
				sscanf(token, "%d", &val);
				if (val < 0 || val >= active_outputs) {
					printf("Error: Invalid test label %d in %s\n", val, test_file);
					exit(1);
				}
				for (int k = 0; k < output_dim; k++)
					y_test[i][k] = (k == val) ? 1.0 : 0.0;
			} else if (j <= input_dim) {
				sscanf(token, "%f", &fval);
				x_test[i][j - 1] = fval / csv_scale;
			} else {
				printf("Error: Too many columns in %s at test row %d\n", test_file, i);
				exit(1);
			}
			j++;
			token = strtok(NULL, ",");
		}
		if (j != input_dim + 1) {
			printf("Error: Invalid column count %d in %s at test row %d (expected %d)\n", j, test_file, i, input_dim + 1);
			exit(1);
		}
		i++;
	}
	fclose(fp);
	if (i == 0) {
		printf("Error: No test data in %s\n", test_file);
		exit(1);
	}
	*num_test = i;
	printf("Number of test data: %d\n", i);
}
void set_data_x(int label, int input_dim, int output_dim, float x[input_dim]) {
	int spotsize;
	assert(input_dim >= output_dim);
	spotsize = input_dim / output_dim;
	for (int i = 0; i < input_dim; i++)
		x[i] = (float)rand() / (float)RAND_MAX / 10.0;
	for (int i = 0; i < spotsize; i++)
		x[label * spotsize + i] += 1.0;
}
void set_data_y(int label, int output_dim, float y[output_dim]) {
	for (int i = 0; i < output_dim; i++)
		y[i] = 0;
	if (label < 0) label = 0;
	if (label >= output_dim) label = output_dim - 1;
	y[label] = 1.0;
}
void synthesize_dataset(int input_dim, int output_dim, int num_train, int num_test, float x_train[num_train][input_dim], float y_train[num_train][output_dim], float x_test[num_test][input_dim], float y_test[num_test][output_dim]) {
	for (int i = 0; i < num_train; i++) {
		int label = rand() % output_dim;
		set_data_x(label, input_dim, output_dim, x_train[i]);
		set_data_y(label, output_dim, y_train[i]);
	}
	for (int i = 0; i < num_test; i++) {
		int label = rand() % output_dim;
		set_data_x(label, input_dim, output_dim, x_test[i]);
		set_data_y(label, output_dim, y_test[i]);
	}
}
int load_batch(int batch, int input_dim, int output_dim, int num, int offset, float xb[batch][input_dim], float yb[batch][output_dim], const float x[num][input_dim], const float y[num][output_dim]) {
	for (int b = 0; b < batch; b++) {
		memcpy(xb[b], x[(offset + b) % num], sizeof(float) * input_dim);
		memcpy(yb[b], y[(offset + b) % num], sizeof(float) * output_dim);
	}
	return (offset + batch) % num;
}
void print_data_x(int input_dim, float x[input_dim]) {
	for (int i = 0; i < input_dim; i++)
		printf("%f ", x[i]);
	printf("\n");
}
void print_data_y(int output_dim, float y[output_dim]) {
	for (int i = 0; i < output_dim; i++)
		printf("%f ", y[i]);
	printf("\n");
}
static void read_exact_file(const char *path, void *dst, size_t elem_size, size_t count) {
	FILE *fp = fopen(path, "rb");
	if (fp == NULL) {
		printf("Error: Cannot open file (%s)\n", path);
		exit(1);
	}
	if (fread(dst, elem_size, count, fp) != count) {
		printf("Error: File size mismatch while reading %s\n", path);
		exit(1);
	}
	unsigned char extra;
	if (fread(&extra, 1, 1, fp) != 0) {
		printf("Error: File has trailing bytes: %s\n", path);
		exit(1);
	}
	fclose(fp);
}
void load_radioml_split(const char *x_path, const char *y_path, const char *snr_path, int n, float **x, uint8_t **y, int16_t **snr) {
	if (n < 1) {
		printf("Error: RadioML split count must be positive\n");
		exit(1);
	}
	size_t x_count = (size_t)n * RADIOML_DIM_FLOAT;
	*x = malloc(x_count * sizeof(float));
	*y = malloc((size_t)n * sizeof(uint8_t));
	*snr = malloc((size_t)n * sizeof(int16_t));
	if (*x == NULL || *y == NULL || *snr == NULL) {
		printf("Error: Cannot allocate RadioML split buffers\n");
		exit(1);
	}
	read_exact_file(x_path, *x, sizeof(float), x_count);
	read_exact_file(y_path, *y, sizeof(uint8_t), (size_t)n);
	read_exact_file(snr_path, *snr, sizeof(int16_t), (size_t)n);
	for (size_t i = 0; i < x_count; i++) {
		if (!isfinite((*x)[i])) {
			printf("Error: NaN/Inf in RadioML features at float index %zu\n", i);
			exit(1);
		}
	}
	for (int i = 0; i < n; i++) {
		if ((*y)[i] >= RADIOML_CLASSES) {
			printf("Error: Invalid RadioML label %u at sample %d\n", (unsigned)(*y)[i], i);
			exit(1);
		}
	}
	printf("Loaded RadioML split: %d samples from %s\n", n, x_path);
}
void make_onehot_targets(int n, int output_dim, int active_outputs, const uint8_t labels[n], float y[n][output_dim]) {
	for (int i = 0; i < n; i++) {
		if (labels[i] >= active_outputs) {
			printf("Error: Invalid label %u for active outputs %d\n", (unsigned)labels[i], active_outputs);
			exit(1);
		}
		for (int k = 0; k < output_dim; k++)
			y[i][k] = (k == labels[i]) ? 1.0f : 0.0f;
	}
}

/*
 * Weight utils
 */
float urand() {
	return ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
}
float nrand() {
	return sqrt(-2.0 * log(urand())) * sin(2.0 * M_PI * urand());
}
float rand_weight(int in) {
	float scale = 1.0; /* Xavier's initialization for Sigmoid */
	//float scale = 2.0; /* He's initialization for ReLU */
	return nrand() * sqrt(scale / (float)in);
}
void print_weights(int n0, int n1, float w[n0][n1][2]) {
	for (int i = 0; i < n0; i++) {
		for (int j = 0; j < n1; j++)
			printf("(%f, %f) ", w[i][j][0], w[i][j][1]);
		printf("\n");
	}
}
void init_weights(int n0, int n1, float w[n0][n1][2]) {
	for (int i = 0; i < n0; i++)
		for (int j = 0; j < n1; j++) {
			w[i][j][0] = rand_weight(n0);
			//w[i][j][0] = urand() * M_PI * 2.0;
			w[i][j][1] = 0;
		}
}
void save_weights(char *filename, int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol, int hidden1, int hidden2, float w1[w1_nrow][w1_ncol][2], float w2[w2_nrow][w2_ncol][2], float w3[w3_nrow][w3_ncol][2], float *a1, float *a2, float *b1, float *b2, float shift1[hidden1], float shift2[hidden2]) {
	FILE *fp;
	if ((fp = fopen(filename, "wb")) == NULL) {
		printf("Error: Cannot open file (%s)\n", filename);
		exit(1);
	}
	fwrite(w1, sizeof(float), (size_t)w1_nrow * w1_ncol * 2, fp);
	fwrite(w2, sizeof(float), (size_t)w2_nrow * w2_ncol * 2, fp);
	fwrite(w3, sizeof(float), (size_t)w3_nrow * w3_ncol * 2, fp);
	fwrite(a1, sizeof(float), 1, fp);
	fwrite(a2, sizeof(float), 1, fp);
	fwrite(b1, sizeof(float), 1, fp);
	fwrite(b2, sizeof(float), 1, fp);
	fwrite(shift1, sizeof(float), hidden1, fp);
	fwrite(shift2, sizeof(float), hidden2, fp);
	fclose(fp);
}
void load_weights(char *filename, int w1_nrow, int w1_ncol, int w2_nrow, int w2_ncol, int w3_nrow, int w3_ncol, int hidden1, int hidden2, float w1[w1_nrow][w1_ncol][2], float w2[w2_nrow][w2_ncol][2], float w3[w3_nrow][w3_ncol][2], float *a1, float *a2, float *b1, float *b2, float shift1[hidden1], float shift2[hidden2]) {
	FILE *fp;
	if ((fp = fopen(filename, "rb")) == NULL) {
		printf("Error: Cannot open file (%s)\n", filename);
		exit(1);
	}
	if (fread(w1, sizeof(float), (size_t)w1_nrow * w1_ncol * 2, fp) != (size_t)w1_nrow * w1_ncol * 2)
		printf("Error: File size mismatch\n");
	if (fread(w2, sizeof(float), (size_t)w2_nrow * w2_ncol * 2, fp) != (size_t)w2_nrow * w2_ncol * 2)
		printf("Error: File size mismatch\n");
	if (fread(w3, sizeof(float), (size_t)w3_nrow * w3_ncol * 2, fp) != (size_t)w3_nrow * w3_ncol * 2)
		printf("Error: File size mismatch\n");
	if (fread(a1, sizeof(float), 1, fp) != 1)
		printf("Error: File size mismatch\n");
	if (fread(a2, sizeof(float), 1, fp) != 1)
		printf("Error: File size mismatch\n");
	if (fread(b1, sizeof(float), 1, fp) != 1)
		printf("Error: File size mismatch\n");
	if (fread(b2, sizeof(float), 1, fp) != 1)
		printf("Error: File size mismatch\n");
	if (fread(shift1, sizeof(float), hidden1, fp) != (size_t)hidden1)
		printf("Error: File size mismatch\n");
	if (fread(shift2, sizeof(float), hidden2, fp) != (size_t)hidden2)
		printf("Error: File size mismatch\n");
	fclose(fp);
}

/*
 * Time utils
 */
static struct timeval st;
void start_time() {
	gettimeofday(&st, NULL);
}
double get_time() {
	struct timeval et;
	gettimeofday(&et, NULL);
	return (et.tv_sec - st.tv_sec) * 1000.0 + (et.tv_usec - st.tv_usec) / 1000.0;
};
