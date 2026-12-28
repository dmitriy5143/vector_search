// Inference-only GDN specialization for the two 128-wide EffDL heads.
// B,T,520 packed FP32 projections: Q,K,V,activation gate, beta logit, a.
// Per sample, carry four 32 x 32 matrices. No T x T tensors or masked solves.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int H=4, D=32, C=H*D, P=4*C+2*H;
inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
inline float silu(float x) { return x*sigmoid(x); }
inline void normalize(float *v) {
    float norm=0.f;
    for(int i=0;i<D;++i) norm += v[i]*v[i];
    const float inv=1.f/std::max(std::sqrt(norm),1.e-12f);
    for(int i=0;i<D;++i) v[i]*=inv;
}
inline void update(float * __restrict__ s, const float *q, const float *k,
                   const float *v, float decay, float beta, float * __restrict__ y) {
    float pred[D]={};
    for(int i=0;i<D;++i) {
        const float ki=k[i];
        for(int j=0;j<D;++j) pred[j]+=ki*s[i*D+j];
    }
    float residual[D];
    for(int j=0;j<D;++j) residual[j]=beta*(v[j]-decay*pred[j]);
    for(int i=0;i<D;++i) {
        const float ki=k[i], qi=q[i]*0.17677669529663687f;
        for(int j=0;j<D;++j) {
            float val=decay*s[i*D+j]+ki*residual[j];
            s[i*D+j]=val;
            y[j]+=qi*val;
        }
    }
}
}

// The Python wrapper validates every shape and owns input and output storage.
extern "C" void effdl_scan(const float *packed, const float *weights, const float *rate,
                           const float *bias, const float *norm_w, float *output,
                           int64_t batch, int64_t time) {
    for(int64_t b=0;b<batch;++b) {
        alignas(64) float state[H][D*D]={};
        for(int64_t t=0;t<time;++t) {
            const float *x=packed+(b*time+t)*P;
            alignas(64) float a[3*C];
            for(int i=0;i<3*C;++i) a[i]=x[i]*weights[3*3*C+i];
            for(int lag=1;lag<=3 && lag<=t;++lag) {
                for(int i=0;i<3*C;++i) a[i]+=x[i-lag*P]*weights[(3-lag)*3*C+i];
            }
            for(int i=0;i<3*C;++i) a[i]=silu(a[i]);
            for(int h=0;h<H;++h) {
                float *q=a+h*D, *k=q+C, *v=k+C;
                normalize(q);
                normalize(k);
                const float f=x[4*C+H+h]+bias[h];
                const float step=f>20.f ? f : std::log1p(std::exp(f));
                const float decay=std::exp(-rate[h]*step);
                float y[D]={};
                update(state[h],q,k,v,decay,sigmoid(x[4*C+h]),y);
                float rms=0.f;
                for(int j=0;j<D;++j) rms+=y[j]*y[j];
                const float inv=1.f/std::sqrt(rms/D+1.e-5f);
                float *out=output+(b*time+t)*C+h*D;
                for(int j=0;j<D;++j) out[j]=y[j]*inv*norm_w[j]*silu(x[3*C+h*D+j]);
            }
        }
    }
}
