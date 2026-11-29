/* The original quantizer, BFP kernel and clean accumulation are read-only.
 * This additional kernel inserts one fixed real amplitude gain immediately
 * before each ADC.  A physical port's real and imaginary components use
 * the same gain.  No phase, singular attenuation or ADC range is changed.
 */
#include "../../inhouse_resnet_revision/fast_native.c"

int fast_adc_gain_accumulate(int64_t vectors,int output_tiles,int input_tiles,int tile_size,
                            const float *raw,const float *tile_gains,const float *alpha,
                            float *out,float full_scale,int bits,int digitize,int threads,
                            const float *measurement_gains,double *stats) {
    if(vectors<1 || output_tiles<1 || input_tiles<1 || tile_size<1 || threads<1) return -1;
    if(digitize && (bits<2 || full_scale<QUANT_MIN_SCALE)) return -2;
    int physical_ports=output_tiles*tile_size;
    int channels=physical_ports*2;
    double signal=0.0,error=0.0;
    uint64_t clipped=0,total=0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:signal,error,clipped,total)
    for(int64_t v=0;v<vectors;v++) {
        for(int channel=0;channel<channels;channel++) {
            int o=channel/(tile_size*2);
            float sum=0.0f;
            for(int k=0;k<input_tiles;k++) {
                float value=raw[((int64_t)k*vectors+v)*channels+channel];
                /* Gain shape [input_tile, output_tile, physical_port]. */
                value=value*measurement_gains[k*physical_ports+channel/2];
                float quantized=digitize?quantize_scaled_scalar(value,full_scale,bits):value;
                if(digitize) {
                    float difference=quantized-value;
                    signal+=(double)value*value;
                    error+=(double)difference*difference;
                    clipped+=(fabsf(value)>full_scale);total++;
                }
                float scaled=quantized*tile_gains[o*input_tiles+k];
                sum+=scaled;
            }
            out[v*channels+channel]+=alpha[v]*sum;
        }
    }
    stats[0]=(double)total;stats[1]=(double)clipped;
    stats[2]=signal;stats[3]=error;
    return 0;
}
