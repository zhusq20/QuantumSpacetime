// Exact sum by energy sector. One term for every computational basis string.
#include <cuda_runtime.h>
__global__ void aggregate(double *out,const double *p,const int *mask,
                          const int *weight,int edges,unsigned size){
    __shared__ double mass[1024];
    for(int i=threadIdx.x;i<1024;i+=blockDim.x) mass[i]=0;
    __syncthreads();
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<size;j+=blockDim.x*gridDim.x) {
        int energy=0;
        for(int k=0;k<edges;k++) energy+=((j&mask[k])==mask[k])?weight[k]:0;
        atomicAdd(mass+512+energy,p[j]);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<1024;i+=blockDim.x) if(mass[i]!=0.) atomicAdd(out+i,mass[i]);
}
extern "C" int sector(double *out,double *p,int *mask,int *weight,int edges,int n){
    aggregate<<<4096,256>>>(out,p,mask,weight,edges,1U<<n);
    return (int)cudaGetLastError();
}
