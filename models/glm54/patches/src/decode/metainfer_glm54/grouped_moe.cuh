// Optional larger M experiment. No readback to determine launch count.
#ifndef FC2WARPS
#define FC2WARPS 8
#endif
#ifdef TRIM
#define FINALV 2
struct alignas(128) Groups {
#else
#define FINALV 1
struct Groups {
#endif
  int total;
  int span[512];    // expert : 8, first : 9, count-1 : 3
  int route[512];
};
__global__ void group_routes(const int* ids, int routes, Groups* groups){
  __shared__ int count[256], offset[256], nrows, ngroups;
  int tid=threadIdx.x;
  if(tid<256)count[tid]=0;
  if(!tid){nrows=0; ngroups=0;}
  __syncthreads();
  int e=tid<routes && u(ids[tid])<256?ids[tid]:0;
  int slot=tid<routes?atomicAdd(count+e,1):0;
  __syncthreads();
  if(tid<256 && count[tid]){
    int n=count[tid], first=atomicAdd(&nrows,n), pos=atomicAdd(&ngroups,(n+7)/8);
    offset[tid]=first;
    for(int j=0;j<n;j+=8)groups->span[pos++]=(tid<<12)|((first+j)<<3)|(min(n-j,8)-1);
  }
  __syncthreads();
  if(tid<routes)groups->route[offset[e]+slot]=tid;
  if(!tid)groups->total=ngroups;
}

template<int K,int SPLIT,class X>
__device__ __forceinline__ float4 group_mul(const uint4* __restrict__ w,const u* __restrict__ sf,
                                     const X* __restrict__ x,int tile,int part){
  constexpr int Warps=K==96?2*SPLIT:FC2WARPS;
  __shared__ uint4 stage[Warps][16][9];
  int warp=threadIdx.x/32,lane=threadIdx.x%32;
  float a=0,b0=0,c=0,d=0;
#pragma unroll 1
  for(int j=0;j<K/SPLIT;j+=4){
    int firstk=part*(K/SPLIT)+j;
#pragma unroll
    for(int l=0;l<4;l++){
      int row=lane/8+l*4, col=lane%8;
#ifdef ASYNC
      u dst=u(__cvta_generic_to_shared(&stage[warp][row][col]));
      const uint4* src=w+((tile*16+row)*K+firstk)*2+col;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
#else
      stage[warp][row][col]=w[((tile*16+row)*K+firstk)*2+col];
#endif
    }
#ifdef ASYNC
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");
#endif
    __syncwarp();
#pragma unroll
    for(int l=0;l<4;l++){
      int k=firstk+l;
      u addr=u(__cvta_generic_to_shared(&stage[warp][lane%16][l*2+lane/16]));
      uint4 v;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr) : "memory");
      u s=sf[sf_index<K*4>(tile*16+lane/4+(lane%2)*8,k*4)/4];
      const u* q=x->q+k*8+(lane%4);
      mma(a,b0,c,d,v.x,v.y,v.z,v.w,q[0],q[4],s,x->s[k]);
    }
    __syncwarp();
  }
  return make_float4(a,b0,c,d);
}
template<int SPLIT>
__global__ void grouped_fc1(const Work* __restrict__ x,const uint4* __restrict__ w,
    const u* __restrict__ sf,const Groups* __restrict__ groups,const float* __restrict__ alpha,
    const float* __restrict__ qscale,Mid* out) {
#ifdef LOOP
  for(int gy=blockIdx.y;gy<groups->total;gy+=gridDim.y){
#else
  int gy=blockIdx.y;
  if(gy>=groups->total)return;
#endif
#ifdef PAD
  __shared__ __align__(8) float partial[2*SPLIT][16][10];
#else
  __shared__ float partial[2*SPLIT][16][8];
#endif
#ifdef QWARP
  float actval=0.f;
#else
  __shared__ float act[8][16];
#endif
  int span=groups->span[gy],e=span>>12,start=(span>>3)&511,n=1+(span&7);
  int warp=threadIdx.x/32,lane=threadIdx.x%32;
  int token=groups->route[start+min(lane/4,n-1)]/8;
  int tile=e*32+blockIdx.x+(warp/SPLIT)*16;
  float4 y=group_mul<96,SPLIT>(w,sf,x+token,tile,warp%SPLIT);
  int r=lane/4, c=lane%4*2;
#ifdef PAD
  *reinterpret_cast<float2*>(&partial[warp][r][c])=make_float2(y.x,y.y);
  *reinterpret_cast<float2*>(&partial[warp][r+8][c])=make_float2(y.z,y.w);
#else
  partial[warp][r][c]=y.x;
  partial[warp][r][c+1]=y.y;
  partial[warp][r+8][c]=y.z;
  partial[warp][r+8][c+1]=y.w;
#endif
  __syncthreads();
  int t=threadIdx.x/16,i=threadIdx.x%16;
  // SPLIT >= 2 gives at least 128 threads. First 16 threads per token.
  if(t<n){
    float a=partial[0][i][t], b0=partial[SPLIT][i][t];
#pragma unroll
    for(int j=1;j<SPLIT;j++){a+=partial[j][i][t];b0+=partial[SPLIT+j][i][t];}
    float up=float(bf(a*alpha[e])), gate=float(bf(b0*alpha[e]));
    float v=float(bf((gate/(1.f+__expf(-gate)))*up));
#ifdef QWARP
    actval=v;
#else
    act[t][i]=v;
#endif
  }
#ifdef QWARP
  float mx=fabsf(actval);
#pragma unroll
  for(int shift=8;shift;shift/=2)
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,shift,16));
  float hi=__shfl_xor_sync(0xffffffff,actval,1,16);
  if(t<n && !(i&1)){
    int route=groups->route[start+t],g=blockIdx.x;
    float global=*qscale;
    __nv_fp8_e4m3 f(global*(mx*rcp(6.f)));
    float scale=mx!=0.f ? rcp(static_cast<float>(f)*rcp(global)) : 0.f;
    reinterpret_cast<uint8_t*>(out[route].q)[g*8+i/2]=uint8_t(fp4x2(hi*scale,actval*scale));
    if(!i)reinterpret_cast<uint8_t*>(out[route].s)[g]=f.__x;
  }
#else
  __syncwarp();
  if(t<n && i==0){
    int route=groups->route[start+t],g=blockIdx.x;
    quantize16(act[t],out[route].q[g*2],out[route].q[g*2+1],
       reinterpret_cast<uint8_t*>(out[route].s)[g],*qscale);
  }
#endif
#ifdef LOOP
    __syncthreads();
  }
#endif
}

__global__ void grouped_fc2(const Mid* __restrict__ x,const uint4* __restrict__ w,
    const u* __restrict__ sf,const Groups* __restrict__ groups,const float* __restrict__ alpha,
    const int* __restrict__ ids,bf* __restrict__ out){
#ifdef LOOP
  for(int gy=blockIdx.y;gy<groups->total;gy+=gridDim.y){
#else
  int gy=blockIdx.y;
  if(gy>=groups->total)return;
#endif
  int span=groups->span[gy],e=span>>12,start=(span>>3)&511,n=1+(span&7);
  int warp=threadIdx.x/32,lane=threadIdx.x%32,group=blockIdx.x*FC2WARPS+warp;
  int input=groups->route[start+min(lane/4,n-1)];
  float4 y=group_mul<4,1>(w,sf,x+input,e*384+group,0);
  int row=group*16+lane/4;
#pragma unroll
  for(int j=0;j<2;j++){
    int t=(lane%4)*2+j;
    if(t<n){
      int route=groups->route[start+t];
      float a=u(ids[route])<256?alpha[e]:0.f;
#ifdef PAIR
      // Store rows (i,i+8) side by side. All eight lanes for this token fill one sector.
      __nv_bfloat162 pair=__floats2bfloat162_rn((j?y.y:y.x)*a,(j?y.w:y.z)*a);
      auto* dst=reinterpret_cast<__nv_bfloat162*>(out)+route*3072+group*8+lane/4;
#ifdef HINT
      u data=u(__bfloat16_as_ushort(pair.x)) | (u(__bfloat16_as_ushort(pair.y))<<16);
      asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
                   "st.global.L2::cache_hint.b32 [%0], %1, p; }"
                   ::"l"(dst),"r"(data):"memory");
#else
      *dst=pair;
#endif
#else
      out[route*6144+row]=bf((j?y.y:y.x)*a);
      out[route*6144+row+8]=bf((j?y.w:y.z)*a);
#endif
    }
  }
#ifdef LOOP
  }
#endif
}
__global__ void finalize(const bf* partial,const float* rw,bf* out){
  int r=blockIdx.y,col=blockIdx.x*256+threadIdx.x;
#ifdef TRIM
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<8;j++){
    __nv_bfloat162 x=reinterpret_cast<const __nv_bfloat162*>(partial)[(r*8+j)*3072+col];
    float2 f=__bfloat1622float2(x);
    v0=fmaf(f.x,rw[r*8+j],v0);
    v1=fmaf(f.y,rw[r*8+j],v1);
  }
#ifdef PAIR
  int idx=r*6144+(col/8)*16+col%8;
  out[idx]=bf(v0); out[idx+8]=bf(v1);
#else
  reinterpret_cast<__nv_bfloat162*>(out)[r*3072+col]=__floats2bfloat162_rn(v0,v1);
#endif
#else
  float v=0;
#pragma unroll
  for(int j=0;j<8;j++)v=fmaf(float(partial[(r*8+j)*6144+col]),rw[r*8+j],v);
  out[r*6144+col]=bf(v);
#endif
}
