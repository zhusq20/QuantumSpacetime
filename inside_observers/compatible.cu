// Exact sum over all three counts. A selector string is a physical branch, never
// an input to the observer. Prior odds shared vs split are one to one.
#include <cuda_runtime.h>
#include <math.h>
extern "C" __global__ void accumulate(const double* p,const double* w,double* out,int m) {
    int row=blockIdx.y;
    constexpr int K=13;
    double r[K]={};
    auto P=p+row*3*m; auto W=w+row*3*m;
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<m*m*m;k+=gridDim.x*blockDim.x){
        int i=k%m,j=(k/m)%m+m,l=k/(m*m)+2*m;
        double x=P[i],y=P[j],z=P[l],u=W[i]*W[j]*W[l];
        double a=x*y*z,b=(1-x)*(1-y)*(1-z),s=a+b;
        double C=4*u, D=C/3;
        double vote=(s>.25+1.e-13)?1.:((s<.25-1.e-13)?0.:.5);
        r[0]+=C*s;r[1]+=D*(1-s);
        r[2]+=C*s*vote;r[3]+=D*(1-s)*(1-vote);
        double threshold=.5+b-a;
        double own[3]={x,y,z};
        int total=0,iso=0;
        #pragma unroll
        for(int h=0;h<3;h++){
            double t=own[h];
            bool v=(t>threshold+1.e-13)||(fabs(t-threshold)<=1.e-13&&t>.5);
            bool o=t>.5;
            total+=v;iso+=o;
            r[4]+=C*(v?a:b)/3;
            r[5]+=D*(v?(t-a):(1-t-b))/3;
            r[6]+=C*(o?a:b)/3;
            r[7]+=D*(o?(t-a):(1-t-b))/3;
        }
        r[8]+=C*s*(total==0||total==3);
        r[9]+=D*(1-s)*(total==0||total==3);
        r[10]+=C*s*(iso==0||iso==3);
        r[11]+=D*(1-s)*(iso==0||iso==3);
        r[12]+=2*u*fmax(s,(1-s)/3);
    }
    #pragma unroll
    for(int i=0;i<K;i++){
        for(int d=16;d;d>>=1)r[i]+=__shfl_down_sync(0xffffffff,r[i],d);
        if((threadIdx.x&31)==0)atomicAdd(out+K*row+i,r[i]);
    }
}
extern "C" int compare(const double* p,const double* w,double* out,int m,int b){
    if(m>512||m<1||b>2048)return -1;
    int blocks=(m*m*m+255)/256;
    if(blocks>256)blocks=256;
    accumulate<<<dim3(blocks,b),256>>>(p,w,out,m);
    return (int)cudaGetLastError();
}
