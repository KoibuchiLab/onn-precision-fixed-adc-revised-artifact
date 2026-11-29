/* Fused native quantization/accumulation kernels for the USV extension.
 * The scalar quantizer and BFP scale below are called directly from the
 * unmodified original onn.c. New code only arranges tile/input buffers and
 * applies declared digital gains/accumulation; it does not replace MZI math.
 */
#define main inhouse_original_main_unused
#include "validation_native/onn_snapshot.c"
#undef main
#include <stdint.h>

int fast_bfp_residual(int64_t vectors,int width,int bits,float *residual,float *mantissa,float *alpha,int threads) {
    if(vectors<1 || width<1 || bits<2 || threads<1) return -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int64_t v=0;v<vectors;v++) {
        float *r=residual+v*width;float *m=mantissa+v*width;
        float maximum=max_abs_real_vector(width,r);
        float a=pow2_ceil_scale(maximum);alpha[v]=a;
        for(int j=0;j<width;j++) {
            float normalized=r[j]/a;
            float q=quantize_scaled_scalar(normalized,1.0f,bits);
            m[j]=q;r[j]-=a*q;
        }
    }
    return 0;
}

/* raw shape [input_tiles, vectors, output_tiles*tile_size*2] in contiguous
 * order. out shape [vectors, output_tiles*tile_size*2], accumulated across
 * residual passes. Both quadratures/all padded output ports are processed.
 */
int fast_adc_accumulate(int64_t vectors,int output_tiles,int input_tiles,int tile_size,
                        const float *raw,const float *gains,const float *alpha,
                        float *out,float full_scale,int bits,int digitize,int threads,double *stats) {
    if(vectors<1 || output_tiles<1 || input_tiles<1 || tile_size<1 || threads<1) return -1;
    if(digitize && (bits<2 || full_scale<QUANT_MIN_SCALE)) return -2;
    int channels=output_tiles*tile_size*2;
    double signal=0.0,error=0.0;
    uint64_t clipped=0,total=0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:signal,error,clipped,total)
    for(int64_t v=0;v<vectors;v++) {
        for(int channel=0;channel<channels;channel++) {
            int o=channel/(tile_size*2);
            float sum=0.0f;
            for(int k=0;k<input_tiles;k++) {
                float value=raw[((int64_t)k*vectors+v)*channels+channel];
                float quantized=digitize?quantize_scaled_scalar(value,full_scale,bits):value;
                if(digitize) {
                    float difference=quantized-value;
                    signal+=(double)value*value;
                    error+=(double)difference*difference;
                    clipped+=(fabsf(value)>full_scale);total++;
                }
                float scaled=quantized*gains[o*input_tiles+k];
                sum+=scaled;
            }
            out[v*channels+channel]+=alpha[v]*sum;
        }
    }
    stats[0]=(double)total;stats[1]=(double)clipped;stats[2]=signal;stats[3]=error;
    return 0;
}
