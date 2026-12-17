// Complex float64 state-vector update, qubit 0 is the least significant bit.
// One diagonal interaction layer followed by exact one-site rotations.
#include <cuda_runtime.h>
#include <math.h>
using C = double2;

__global__ void make_phase(C *phase, const unsigned *masks, const double *weights,
                           int edges, int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned base=(i>>n)*edges;
    double a=0.;
    for (int j=0;j<edges;j++) {
        unsigned b=__popc(i & masks[base+j]) & 1U;
        a += b ? -weights[base+j] : weights[base+j];
    }
    C z;
    sincos(-a,&z.y,&z.x);
    phase[i]=z;
}

template<bool first>
__global__ void rotate(C *v, const C *phase, int start, int count, double c, double s) {
    // Keep 32 consecutive lanes together for global coalescing in every pass.
    __shared__ C sh[1024];
    unsigned t=threadIdx.x, b=blockIdx.x;
    unsigned idx;
    if (first) idx=b*1024+t;
    else {
        unsigned lower=(1U<<(start-5))-1;
        idx=((b & ~lower)<<(5+count)) | ((t>>5)<<start) | ((b&lower)<<5) | (t&31U);
    }
    C z=v[idx];
    if (first) {
        C p=phase[idx];
        z=make_double2(z.x*p.x-z.y*p.y,z.x*p.y+z.y*p.x);
        #pragma unroll
        for (int j=0;j<5;j++) {
            C u=make_double2(__shfl_xor_sync(0xffffffff,z.x,1<<j),
                             __shfl_xor_sync(0xffffffff,z.y,1<<j));
            z=make_double2(c*z.x+s*u.y,c*z.y-s*u.x);
        }
    }
    for(int j=0;j<(first?5:count);j++) {
        sh[t]=z;
        __syncthreads();
        C u=sh[t^(32U<<j)];
        __syncthreads();
        z=make_double2(c*z.x+s*u.y,c*z.y-s*u.x);
    }
    v[idx]=z;
}

// Pair agreements summed on a ring and at ring distance floor(n/2).
__global__ void contacts(const C* v, double *out, unsigned n) {
    unsigned a=blockIdx.y;
    const unsigned size=1u<<n;
    const C* row=v+(size_t)a*size;
    double p=0.,q=0.,r=0.,m=0.;
    for (unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<size;j+=gridDim.x*blockDim.x){
        double z=row[j].x*row[j].x+row[j].y*row[j].y;
        unsigned k=n/2;
        unsigned w=((j<<1)|(j>>(n-1)))&(size-1);
        unsigned u=((j<<k)|(j>>(n-k)))&(size-1);
        p+=z;
        q+=z*(n-__popc(w^j));
        r+=z*(n-__popc(u^j));
        m+=z*__popc(j);
    }
    for(int d=16;d;d>>=1){
        p+=__shfl_down_sync(0xffffffff,p,d);
        q+=__shfl_down_sync(0xffffffff,q,d);
        r+=__shfl_down_sync(0xffffffff,r,d);
        m+=__shfl_down_sync(0xffffffff,m,d);
    }
    if ((threadIdx.x&31)==0){
        atomicAdd(out+a*6,p);atomicAdd(out+a*6+1,q/n);
        atomicAdd(out+a*6+2,r/n);atomicAdd(out+a*6+3,m/n);
        if (blockIdx.x==0&&threadIdx.x==0) {
            out[a*6+4]=row[0].x*row[0].x+row[0].y*row[0].y;
            out[a*6+5]=row[size-1].x*row[size-1].x+row[size-1].y*row[size-1].y;
        }
    }
}
extern "C" int track(C *v,C *phase,unsigned *masks,double *weights,int n,int batch,int steps,
                      double angle,double *out) {
    if (n<10||n>25||batch<1||((1ULL<<n)*batch)>(1ULL<<29)) return -1;
    unsigned size=batch*(1U<<n);
    make_phase<<<size/256,256>>>(phase,masks,weights,n,n);
    unsigned grids=(1u<<n)/256;if (grids>256) grids=256;
    for (int j=0;j<=steps;j++) {
        if (j>0){
            rotate<true><<<size/1024,1024>>>(v,phase,0,10,cos(angle),sin(angle));
            for(int k=10;k<n;k+=5) {
                int r=n-k>5?5:n-k;
                rotate<false><<<size/(32U<<r),32U<<r>>>(v,phase,k,r,cos(angle),sin(angle));
            }
        }
        contacts<<<dim3(grids,batch),256>>>(v,out+6*j*batch,n);
    }
    return (int)cudaGetLastError();
}
