// Forward-only scan, one SIMD group per (sample,head) for Apple GPUs.
// Each lane holds one column of the 32 x 32 recurrent state.
#include <metal_stdlib>
using namespace metal;
inline float act(float x) { return x/(1.f+exp(-x)); }
kernel void effdl_scan(
    device const float *z, device const float *weights, device const float *rate,
    device const float *bias, device const float *norm_w, device float *out,
    constant int &length, uint2 gid [[thread_position_in_grid]]) {
    const uint lane = gid.x, h = gid.y % 4, sample = gid.y / 4;
    const uint channel = 32*h+lane;
    float s[32] = {};
    for(int t=0;t<length;++t) {
        const uint p = (sample*length+t)*520;
        float a[3];
        for(int i=0;i<3;++i) {
            uint c = channel+128*i;
            float v=z[p+c]*weights[3*384+c];
            for(int lag=1;lag<=3 && lag<=t;++lag)
                v+=z[p+c-lag*520]*weights[(3-lag)*384+c];
            a[i]=act(v);
        }
        float q=a[0]*rsqrt(max(simd_sum(a[0]*a[0]),1e-24f));
        float k=a[1]*rsqrt(max(simd_sum(a[1]*a[1]),1e-24f));
        float b=1.f/(1.f+exp(-z[p+512+h]));
        float raw=z[p+516+h]+bias[h];
        float e=exp(-abs(raw));
        float step=max(raw,0.f)+(e<0.001f?e*(1.f-0.5f*e):log(1.f+e));
        float decay=exp(-rate[h]*step);
        float pred=0.f;
        #pragma unroll
        for(ushort i=0;i<32;++i) pred+=s[i]*simd_broadcast(k,i);
        float r=b*(a[2]-decay*pred);
        float y=0.f;
        #pragma unroll
        for(ushort i=0;i<32;++i) {
            s[i]=decay*s[i]+r*simd_broadcast(k,i);
            y+=s[i]*simd_broadcast(q,i);
        }
        y*=0.17677669529663687f;
        out[(sample*length+t)*128+channel]=y*rsqrt(simd_sum(y*y)/32.f+1e-5f)*norm_w[lane]*act(z[p+384+channel]);
    }
}
