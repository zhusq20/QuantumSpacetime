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

extern "C" int propagate(C *v,C *phase,unsigned *masks,double *weights,
                         int edges,int batch,int n,int steps,double angle) {
    if (n<10||n>30||batch<1||((1ULL<<n)*batch)>(1ULL<<31)) return -1;
    unsigned size=batch*(1U<<n);
    make_phase<<<size/256,256>>>(phase,masks,weights,edges,n);
    for (int j=0;j<steps;j++) {
        rotate<true><<<size/1024,1024>>>(v,phase,0,10,cos(angle),sin(angle));
        for(int k=10;k<n;k+=5) {
            int r=n-k>5?5:n-k;
            rotate<false><<<size/(32U<<r),32U<<r>>>(v,phase,k,r,cos(angle),sin(angle));
        }
    }
    return (int)cudaGetLastError();
}

// Conditioned X,Y,Z and norm for every clock outcome. Each pair contributes once.
__global__ void local_moments(const C *v, double *out, int n) {
    int i=blockIdx.y, b=blockIdx.z;
    const unsigned bit=1U<<i;
    const C *row=v+((size_t)b<<n);
    double x=0.,y=0.,z=0.,p=0.;
    for (unsigned a=blockIdx.x*blockDim.x+threadIdx.x; a<(1U<<(n-1)); a+=blockDim.x*gridDim.x) {
        unsigned lo=(a&(bit-1))|((a&~(bit-1))<<1);
        C u=row[lo], w=row[lo+bit];
        double m=u.x*u.x+u.y*u.y, r=w.x*w.x+w.y*w.y;
        x+=u.x*w.x+u.y*w.y;
        y+=u.x*w.y-u.y*w.x;
        z+=m-r;
        p+=m+r;
    }
    for (int d=16;d;d>>=1) {
        x+=__shfl_down_sync(0xffffffff,x,d);
        y+=__shfl_down_sync(0xffffffff,y,d);
        z+=__shfl_down_sync(0xffffffff,z,d);
        p+=__shfl_down_sync(0xffffffff,p,d);
    }
    if ((threadIdx.x&31)==0) {
        double *q=out+4*(b*n+i);
        atomicAdd(q,2*x); atomicAdd(q+1,2*y);
        atomicAdd(q+2,z); atomicAdd(q+3,p);
    }
}

// w is one coherent history, arranged as [clock, preparation, bit string].
// Each slice has norm 1 before the common 1/sqrt(T) factor.
extern "C" int history(C *w,C *phase,unsigned *masks,double *weights,
                       int edges,int batch,int n,int T,double angle,double *out) {
    if(n<10||n>30||batch<1||((1ULL<<n)*batch*T)>(1ULL<<32)) return -1;
    unsigned size=batch*(1U<<n);
    make_phase<<<size/256,256>>>(phase,masks,weights,edges,n);
    for(int j=1;j<T;j++) {
        C *v=w+(size_t)j*size;
        cudaMemcpyAsync(v,v-size,(size_t)size*sizeof(C),cudaMemcpyDeviceToDevice);
        rotate<true><<<size/1024,1024>>>(v,phase,0,10,cos(angle),sin(angle));
        for(int k=10;k<n;k+=5) {
            int r=n-k>5?5:n-k;
            rotate<false><<<size/(32U<<r),32U<<r>>>(v,phase,k,r,cos(angle),sin(angle));
        }
    }
    return (int)cudaGetLastError();
}
extern "C" int moments(const C *v, double *out,int n,int b){
    if(n<10||n>30||b>65535)return -1;
    unsigned nb=(1U<<(n-1))/4096;
    unsigned bx=nb<1?1:(nb>256?256:nb);
    local_moments<<<dim3(bx,n,b),256>>>(v,out,n);
    return (int)cudaGetLastError();
}
__global__ void change_basis(C *v,const C *mat,unsigned bit) {
    unsigned a=blockDim.x*blockIdx.x+threadIdx.x;
    unsigned i=(a&(bit-1))|((a&~(bit-1))<<1);
    C u=v[i],w=v[i+bit];
    for(int j=0;j<2;j++) {
        C p=mat[2*j],q=mat[2*j+1];
        v[i+j*bit]=make_double2(p.x*u.x-p.y*u.y+q.x*w.x-q.y*w.y,p.y*u.x+p.x*u.y+q.y*w.x+q.x*w.y);
    }
}
extern "C" int basis(C *v,const C *mat,int n,int b,unsigned mask){
    if(n>30||n<10||((1ULL<<n)*b)>(1ULL<<31)) return -1;
    for(unsigned i=0;i<n;i++) if(mask&(1U<<i))
        change_basis<<<((1U<<n)*b)/512,256>>>(v,mat+4*i,1U<<i);
    return (int)cudaGetLastError();
}
// LUTs map output bit strings to input bit strings. They contain 15 bits each.
__global__ void shuffle(const C *v,C *out,const int *lo,const int *hi,
                        const int *rank,int n,int s,int t){
    unsigned a=blockDim.x*blockIdx.x+threadIdx.x;
    unsigned j=a&((1U<<n)-1);
    unsigned p=lo[j&32767]|hi[j>>15];
    unsigned index;
    if(t>0) index=((rank[p>>s]*gridDim.y+blockIdx.y)<<s)+(p&((1U<<s)-1));
    else index=((a>>n)<<n)+p;
    out[t>0?((blockIdx.y<<n)+j):a]=v[index];
}
extern "C" int reorder(const C *v,C *out,const int *lo,const int *hi,const int *rank,int n,int b,int s){
    if(n<10||n>30||((1ULL<<n)*b)>(1ULL<<31))return -1;
    if(s>0) shuffle<<<dim3((1U<<n)/256,b),256>>>(v,out,lo,hi,rank,n,s,1);
    else shuffle<<<((1U<<n)*b)/256,256>>>(v,out,lo,hi,rank,n,s,0);
    return (int)cudaGetLastError();
}
