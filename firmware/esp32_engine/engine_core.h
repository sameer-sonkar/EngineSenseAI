#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "model_data.h"
namespace engine {
constexpr int N=8000, FFT=1024, HOP=512, FRAMES=(N-FFT)/HOP+1;
constexpr float PI=3.14159265358979323846f;
// Static workspace, single-threaded inference. No dynamic allocation.
static float re[FFT], im[FFT], hann[FFT], norm[N];
inline void init(){for(int i=0;i<FFT;i++)hann[i]=.5f-.5f*std::cos(2*PI*i/(FFT-1));}
inline void fft(){
 for(int i=1,j=0;i<FFT;i++){int bit=FFT>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){std::swap(re[i],re[j]);std::swap(im[i],im[j]);}}
 for(int len=2;len<=FFT;len*=2){float a=-2*PI/len,wr0=std::cos(a),wi0=std::sin(a);for(int i=0;i<FFT;i+=len){float wr=1,wi=0;for(int j=0;j<len/2;j++){int u=i+j,v=u+len/2;float tr=re[v]*wr-im[v]*wi,ti=re[v]*wi+im[v]*wr;re[v]=re[u]-tr;im[v]=im[u]-ti;re[u]+=tr;im[u]+=ti;float nwr=wr*wr0-wi*wi0;wi=wr*wi0+wi*wr0;wr=nwr;}}}
}
inline bool features(const float* audio,float* f){
 double mean=0,sq=0;int clip=0;for(int i=0;i<N;i++){mean+=audio[i];sq+=double(audio[i])*audio[i];clip+=std::fabs(audio[i])>=.999f;}mean/=N;
 if(sq/N-mean*mean<1e-10||clip>N*.05)return false;
 float peak=1e-8f;for(int i=0;i<N;i++){norm[i]=audio[i]-float(mean);peak=std::max(peak,std::fabs(norm[i]));}for(int i=0;i<N;i++)norm[i]/=peak;
 float all[FRAMES][32];for(int frame=0;frame<FRAMES;frame++){for(int i=0;i<FFT;i++){re[i]=norm[frame*HOP+i]*hann[i];im[i]=0;}fft();for(int b=0;b<32;b++){float p=0;for(int k=BAND_EDGES[b];k<BAND_EDGES[b+1];k++)p+=(re[k]*re[k]+im[k]*im[k])/(float(FFT)*FFT);all[frame][b]=std::log(p/(BAND_EDGES[b+1]-BAND_EDGES[b])+1e-10f);}}
 for(int b=0;b<32;b++){float m=0,v=0;for(int t=0;t<FRAMES;t++)m+=all[t][b];m/=FRAMES;for(int t=0;t<FRAMES;t++){float d=all[t][b]-m;v+=d*d;}f[b]=m;f[b+32]=std::sqrt(v/FRAMES);}return true;
}
inline void dense(const float* x,int ni,float* y,int no,const float* w,const float* b,bool relu){for(int j=0;j<no;j++){float z=b[j];for(int i=0;i<ni;i++)z+=x[i]*w[i*no+j];y[j]=relu?std::max(0.f,z):z;}}
inline int classify(const float* raw,float* out){float x[64],a[H1],b[H2];for(int i=0;i<64;i++)x[i]=(raw[i]-MEAN[i])/SCALE[i];dense(x,64,a,H1,W1,B1,true);dense(a,H1,b,H2,W2,B2,true);dense(b,H2,out,CLASS_COUNT,W3,B3,false);float m=*std::max_element(out,out+CLASS_COUNT),s=0;for(int i=0;i<CLASS_COUNT;i++){out[i]=std::exp(out[i]-m);s+=out[i];}for(int i=0;i<CLASS_COUNT;i++)out[i]/=s;return int(std::max_element(out,out+CLASS_COUNT)-out);}
}
