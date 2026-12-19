// Experimental single-GPU optimizer with FP32 state for Fire's NanoChat benchmark.
// All buffers are Fire allocations. The caller owns them on the default stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

struct Gradients { const float* data[64]; };

__device__ float sum_block(float x) {
    __shared__ float partial[8];
    int t = threadIdx.x;
    for (int i=16; i; i/=2) x += __shfl_down_sync(0xffffffff, x, i);
    if (!(t%32)) partial[t/32] = x;
    __syncthreads();
    x = t < 8 ? partial[t] : 0;
    for (int i=4; i; i/=2) x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}

__global__ void nesterov(Gradients grads, float* mom, float* x, float* sums,
                         int rows, int cols, float mu, float grad_scale) {
    int row = blockIdx.x;
    const float* src = grads.data[row/rows] + (row%rows)*cols;
    float s = 0;
    for (int j=threadIdx.x; j<cols; j+=256) {
        int i = row*cols+j;
        float raw = src[j];
        float g = (grad_scale == 1.0f) ? raw : __fmul_rn(raw, grad_scale);
        float m = mom[i] + (1-mu)*(g-mom[i]);
        mom[i] = m;
        x[i] = m - (1-mu)*(m-g);
        s += __fmul_rn(x[i],x[i]);
    }
    s = sum_block(s);
    if (!threadIdx.x) sums[row] = s;
}

// Mirror Fire's two-stage contiguous reduction, including rounding each square.
__global__ void partial_norm(const float* x, float* parts, int n) {
    float s=0;
    for (int i=blockIdx.x*256+threadIdx.x; i<n; i+=gridDim.x*256) {
        float v=x[blockIdx.y*n+i];
        s += __fmul_rn(v,v);
    }
    s=sum_block(s);
    if (!threadIdx.x) parts[blockIdx.y*gridDim.x+blockIdx.x]=s;
}

__global__ void finish_norm(const float* parts, float* norms, int chunks) {
    int i=threadIdx.x;
    float s=sum_block(i<chunks ? parts[blockIdx.x*chunks+i] : 0.f);
    if (!i) norms[blockIdx.x]=sqrtf(s);
}

static void norms_of(const float* x, float* parts, float* norms, int batch, int n) {
    int chunks=n<4096 ? 1 : std::min(256,n/256);
    partial_norm<<<dim3(chunks,batch),256>>>(x,parts,n);
    finish_norm<<<batch,256>>>(parts,norms,chunks);
}

__global__ void equilibrate(float* x, const float* sums, const float* norms, int rows, int cols) {
    int i=blockIdx.x*256+threadIdx.x, row=i/cols;
    float target=norms[row/rows]/sqrtf(float(rows));
    x[i] *= target/fmaxf(sqrtf(sums[row]),1e-6f);
}

__global__ void normalize(float* x, const float* norms, int n, __half* sx_out) {
    int i=blockIdx.x*256+threadIdx.x;
    float val = x[i] / (__fmul_rn(norms[i/n],1.01f)+1e-6f);
    x[i] = val;
    if (sx_out) sx_out[i] = __float2half_rn(val);
}

__global__ void polynomial(float* m, const float* g, int d, float a, float b, float c,
                           float* acc_out, __half* sm_out, bool write_m) {
    int i=blockIdx.x*256+threadIdx.x;
    float val = (__fmul_rn(c,m[i])+__fmul_rn(b,g[i])) + ((i%d == (i/d)%d) ? a : 0.f);
    if (write_m) m[i] = val;
    if (acc_out) acc_out[i] = val;
    if (sm_out) sm_out[i] = __float2half_rn(val);
}

__global__ void residual(float* y, const float* x, float a, __half* sx_out) {
    int i=blockIdx.x*256+threadIdx.x;
    float val = y[i] + __fmul_rn(a,x[i]);
    y[i] = val;
    if (sx_out) sx_out[i] = __float2half_rn(val);
}

// Keep the same 256 logical lanes along the reduced axis, even for wide matrices.
__global__ void energy(const float* x, float* sums, const float* norms, int d, int l, bool wide) {
    int j=blockIdx.x, b=j/l;
    float norm=sqrtf(float(d))/fmaxf(norms[b],1e-6f);
    float s=0;
    for (int k=threadIdx.x; k<d; k+=256) {
        float v=x[wide ? (b*d+k)*l+j%l : j*d+k]*norm;
        s += __fmul_rn(v,v);
    }
    s=sum_block(s);
    if (!threadIdx.x) sums[j]=s/d;
}

__global__ void variance(float* sums, float* v, float beta, int d, int l) {
    int base=blockIdx.x*l;
    float before=0, after=0;
    for (int i=threadIdx.x; i<l; i+=256) {
        int j=base+i;
        float mean=sums[j];
        v[j] += (1-beta)*(mean-v[j]);
        float inv=rsqrtf(fmaxf(v[j],1e-10f));
        before += mean;
        after += __fmul_rn(__fmul_rn(mean,float(d)),__fmul_rn(inv,inv));
        sums[j]=inv;
    }
    before=sum_block(before);
    __syncthreads();
    after=sum_block(after);
    __shared__ float ratio;
    if (!threadIdx.x) ratio=sqrtf(before*d)/fmaxf(sqrtf(after),1e-10f);
    __syncthreads();
    for (int i=threadIdx.x; i<l; i+=256) sums[base+i] *= ratio;
}

#ifdef FIRE_MUON_ROUND_PROBE
// Single training thread. Python keeps both buffers alive through the sampled step.
static thread_local float** probe_weights;
static thread_local float* probe_counts;
static thread_local int probe_size;
extern "C" int set_muon_round_probe(float** weights, float* counts, int size) {
    if (size && probe_size) return -1;
    probe_weights=weights;
    probe_counts=counts;
    probe_size=size;
    return 0;
}
#endif

__global__ void update(float* p, const float* x, const float* f, const float* norms,
                       int d, int l, bool wide, float lr, float wd
#ifdef FIRE_MUON_ROUND_PROBE
                       , float* counts
#endif
                       ) {
    int i=blockIdx.x*256+threadIdx.x, b=i/(l*d);
    float norm=sqrtf(float(d))/fmaxf(norms[b],1e-6f);
    float g=(x[i]*norm)*f[wide ? b*l+i%l : i/d];
    float decay=__fmul_rn(__fmul_rn(lr*wd,p[i]),float(g*p[i]>=0));
#ifdef FIRE_MUON_ROUND_PROBE
    float old=p[i], delta=__fmul_rn(lr,g)+decay;
    float next=old-delta;
    p[i]=next;
    if (counts) {
        int bucket=!isfinite(next) || !isfinite(delta) ? 3 :
                   delta==0.f ? 0 : next==old ? 1 : 2;
        // Each matrix spans whole blocks. One atomic per nonempty warp bucket.
        for (int j=0; j<4; ++j) {
            int n=__popc(__ballot_sync(0xffffffff, bucket==j));
            if (!(threadIdx.x%32) && n) atomicAdd(counts+4*b+j, float(n));
        }
    }
#else
    p[i] -= __fmul_rn(lr,g)+decay;
#endif
}
extern "C" int init_muon(cublasHandle_t* h) { return cublasCreate(h); }
extern "C" int close_muon(cublasHandle_t h) { return cublasDestroy(h); }

// Only materialize lower blocks. Scratch never aliases the operands or result.
template<int W>
__global__ void block_tables(float** table, float* a, float* rhs, float* c, int k, int count,
                             bool ta, bool tb) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    constexpr int N=768/W, blocks=N*(N+1)/2;
    int id=t%blocks, b=t/blocks, row=0;
    #pragma unroll
    for (int i=1;i<N;++i) row+=id>=i*(i+1)/2;
    int col=id-row*(row+1)/2;
    float* base=a+b*768*k;
    table[t]=base+row*W*(ta ? k : 1);
    table[t+count]=rhs+b*768*k+col*W*(tb ? 1 : k);
    table[t+2*count]=c+b*768*768+row*W+col*W*768;
}

// Copy lower blocks into the upper triangle with coalesced reads and writes.
template<int W>
__global__ void mirror(float* g) {
    __shared__ float tile[32][33];
    int x=blockIdx.x*32, y=blockIdx.y*32;
    if (y/W<=x/W) return;
    g+=blockIdx.z*768*768;
    int i=threadIdx.x, j=threadIdx.y;
    #pragma unroll
    for (int t=0;t<32;t+=8) tile[j+t][i]=g[(x+j+t)*768+y+i];
    __syncthreads();
    #pragma unroll
    for (int t=0;t<32;t+=8) g[(y+j+t)*768+x+i]=tile[i][j+t];
}

template<int W=256>
static int symmetric_product(cublasHandle_t h,float* a,float* rhs,float* c,float* scratch,
                             int k,int batch,cublasOperation_t ta,cublasOperation_t tb) {
    float** table=reinterpret_cast<float**>(scratch);
    const float one=1,zero=0;
    constexpr int N=768/W;
    int count=(N*(N+1)/2)*batch;
    block_tables<W><<<(count+255)/256,256>>>(table,a,rhs,c,k,count,ta==CUBLAS_OP_T,tb==CUBLAS_OP_T);
    auto result=cublasSgemmBatched(h,ta,tb,W,W,k,&one,table,ta==CUBLAS_OP_T?k:768,
                    table+count,tb==CUBLAS_OP_T?768:k,&zero,table+2*count,768,count);
    if (result!=CUBLAS_STATUS_SUCCESS) return 1000+result;
    mirror<W><<<dim3(24,24,batch),dim3(32,8)>>>(c);
    return 0;
}

// The two products M*acc and M*G at an interior iteration are independent.
// Batch them without changing either dot product or the order of the updates.
__global__ void paired_tables(float** table, float* m, float* acc, float* g,
                              float* next_acc, float* mg, int stride, int batch) {
    int i=threadIdx.x;
    if (i>=2*batch) return;
    int off=(i%batch)*stride;
    table[i]=m+off;
    table[i+2*batch]=(i<batch ? acc : g)+off;
    table[i+4*batch]=(i<batch ? next_acc : mg)+off;
}

// Convert only the GEMM operands. Reuse packed X for Gram and application.
struct alignas(8) Half4 { __half2 lo, hi; };

__global__ void pack_half(const float* src, __half* dst, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void pack_half_vec4(const float* src, __half* dst, int n4) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        Half4 out;
        out.lo = __floats2half2_rn(v.x, v.y);
        out.hi = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<Half4*>(dst)[i] = out;
    }
}

static void pack_half_dispatch(const float* src, __half* dst, int n) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(src) & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst) & 7) == 0) {
        int n4 = n >> 2;
        pack_half_vec4<<<(n4 + 255) / 256, 256>>>(src, dst, n4);
    } else {
        pack_half<<<(n + 255) / 256, 256>>>(src, dst, n);
    }
}

static int tc_gemm(cublasHandle_t h, const __half* a, const __half* b, float* c,
                   int m, int n, int k, cublasOperation_t ta, cublasOperation_t tb, int batch) {
    const float alpha=1.f, beta=0.f;
    auto status=cublasGemmStridedBatchedEx(h,ta,tb,m,n,k,&alpha,
        a,CUDA_R_16F,ta==CUBLAS_OP_T?k:m,m*k,
        b,CUDA_R_16F,tb==CUBLAS_OP_T?n:k,n*k,
        &beta,c,CUDA_R_32F,m,m*n,batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return status==CUBLAS_STATUS_SUCCESS ? 0 : 1000+status;
}

#define GEMM(A,B,C,m,n,k,ta,tb) do { \
    auto status = cublasSgemmStridedBatched(h, ta, tb, m,n,k, &one,A, \
        (ta==T ? k : m),m*k,B,(tb==T ? n : k),k*n,&zero,C,m,m*n,batch); \
    if (status != CUBLAS_STATUS_SUCCESS) return 1000+status; \
} while(0)

extern "C" int muon(cublasHandle_t h, Gradients* grads, float* p, float* mom, float* v,
                    float* work, int batch, int rows, int cols, float mu, float beta,
                    float lr, float wd, const float* coeff, int steps, int chunk, int symmetric,
                    int compact, int polar, float grad_scale) {
    const int d=std::min(rows,cols), l=std::max(rows,cols);
    const bool wide = rows < cols;
    const int size=batch*d*l, small=batch*d*d;

    const float one=1, zero=0;
    const auto T=CUBLAS_OP_T, N=CUBLAS_OP_N;
    // Compact D12 tiles: Y is dead until the final transform of a chunk.
    // Hold G there, plus M and two temporaries for the 4:1 rectangular case.
    // Only the last transform must survive when Y becomes the output.
    float *x=work, *y=x+size, *external=y+size;
    float *sums=external+(compact ? 1 : (chunk>1 ? 4 : 2))*small;
    float *norms=sums+batch*l;
    bool blocks=symmetric && d==768 && batch<=128/6;
    if (compact<0 || compact>3) return -1;
    if (compact && (!blocks || batch>12 || (chunk>1 && l<4*d))) return -1;
    if (polar && (!compact || chunk!=5 || steps!=5 || l!=4*d)) return -2;
    const bool tc = compact==2 || compact==3;
    const bool tc_full = compact==3;
    if (tc && (polar || (l!=d && l!=4*d))) return -3;
    // The caller reserves size + small (plus an extra small slot for tc_full with chunk>1) FP16 slots.
    __half* sx = tc ? reinterpret_cast<__half*>(norms+((batch+7)/8)*8) : nullptr;
    __half* sm = tc ? sx+size : nullptr;
    __half* s2 = (tc_full && chunk>1) ? sm+small : nullptr;
    auto gram_product=compact ? symmetric_product<128> : symmetric_product<256>;
    nesterov<<<batch*rows,256>>>(*grads,mom,x,sums,rows,cols,mu,grad_scale);
    norms_of(x,y,norms,batch,d*l);
    equilibrate<<<size/256,256>>>(x,sums,norms,rows,cols);
    norms_of(x,y,norms,batch,d*l);
    normalize<<<size/256,256>>>(x,norms,d*l,tc ? sx : nullptr);

    // Column-major cuBLAS sees X^T. Restart from X at each chunk boundary.
    for (int start=0; start<steps; start+=chunk) {
        int end=std::min(steps,start+chunk);
        float *g=compact ? y : external;
        float *m=compact && chunk==1 ? external : g+small;
        float *acc=nullptr, *tmp=nullptr;
        if (chunk>1) {
            acc=compact ? external : m+small;
            tmp=compact ? y+2*small : acc+small;
            // There are end-start-1 accumulator swaps; finish in external.
            if (compact && (end-start)%2==0) std::swap(acc,tmp);
        }
        float* scratch=compact ? sums : y;
        // NanoChat uses X X^T for square matrices but row-wise variance.
        if (tc) {
            if (start>0 && chunk>1) pack_half_dispatch(x,sx,size);
            int status=tc_gemm(h,sx,sx,g,d,d,l,rows<=cols?T:N,rows<=cols?N:T,batch);
            if (status) return status;
        } else if (blocks) {
            int status=gram_product(
                h,x,x,g,scratch,l,batch,rows<=cols?T:N,rows<=cols?N:T);
            if (status) return status;
        } else if (rows<=cols) GEMM(x,x,g,d,d,l,T,N);
        else GEMM(x,x,g,d,d,l,N,T);
        if (polar) m=external;  // M0 is also the initial accumulator.
        float* transform=nullptr;
        for (int j=start; j<end; ++j) {
            // G from M G M^T can be slightly asymmetric after FP32 rounding.
            if (tc) {
                __half* sg = s2 ? s2 : sm;
                pack_half_dispatch(g,sg,small);
                int status=tc_gemm(h,sg,sg,m,d,d,d,N,N,batch);
                if (status) return status;
            } else if (blocks && (j==start || polar)) {
                int status=gram_product(
                    h,g,g,m,scratch,d,batch,N,N);
                if (status) return status;
            } else GEMM(g,g,m,d,d,d,N,N);
            const bool fuse_sm = tc_full || (tc && chunk==1);
            polynomial<<<small/256,256>>>(
                m, g, d, chunk==1 ? 0.f : coeff[3*j], coeff[3*j+1], coeff[3*j+2],
                (chunk>1 && !polar && j==start) ? acc : nullptr,
                fuse_sm ? sm : nullptr,
                !fuse_sm);
            if (chunk==1) transform=m;
            else if (tc_full) {
                if (j+1<end) {
                    int status=tc_gemm(h,sm,s2,tmp,d,d,d,N,N,batch);
                    if (status) return status;
                    pack_half_dispatch(tmp,s2,small);
                    status=tc_gemm(h,s2,sm,g,d,d,d,N,T,batch);
                    if (status) return status;
                }
                if (j>start) {
                    pack_half_dispatch(acc,s2,small);
                    int status=tc_gemm(h,sm,s2,tmp,d,d,d,N,N,batch);
                    if (status) return status;
                    std::swap(acc,tmp);
                }
                transform=acc;
            } else {
                // All transforms are polynomials of the same symmetric Gram.
                // Products commute in exact arithmetic; mirror the lower blocks
                // to avoid evaluating both triangles of each product.
                if (polar) {
                    if (j!=start) {
                        int status=gram_product(h,m,acc,tmp,scratch,d,batch,N,N);
                        if (status) return status;
                        std::swap(acc,tmp);
                    }
                    transform=acc;
                    if (j+1<end) {
                        int status=gram_product(h,m,g,tmp,scratch,d,batch,N,N);
                        if (status) return status;
                        status=gram_product(h,tmp,m,g,scratch,d,batch,N,T);
                        if (status) return status;
                    }
                    m=y+small;
                    continue;
                }
                if (compact && j>start && j+1<end) {
                    float** table=reinterpret_cast<float**>(scratch);
                    float* mg=y+3*small;
                    paired_tables<<<1,32>>>(table,m,acc,g,tmp,mg,d*d,batch);
                    auto status=cublasSgemmBatched(h,N,N,d,d,d,&one,table,d,table+2*batch,d,
                                                   &zero,table+4*batch,d,2*batch);
                    if (status!=CUBLAS_STATUS_SUCCESS) return 1000+status;
                    std::swap(acc,tmp);
                    GEMM(mg,m,g,d,d,d,N,T);
                    continue;
                }
                // Accumulate in application order. Reuse tmp for G' = M G M^T.
                if (j>start) {
                    GEMM(m,acc,tmp,d,d,d,N,N);
                    std::swap(acc,tmp);
                }
                transform=acc;
                if (j+1<end) {
                    GEMM(m,g,tmp,d,d,d,N,N);
                    GEMM(tmp,m,g,d,d,d,N,T);
                }
            }
        }
        if (tc) {
            if (chunk>1 && !(tc_full && end-start==1)) pack_half_dispatch(transform,sm,small);
            int status=rows<=cols ? tc_gemm(h,sx,sm,y,l,d,d,N,T,batch)
                                  : tc_gemm(h,sm,sx,y,d,l,d,N,N,batch);
            if (status) return status;
        } else if (rows<=cols) GEMM(x,transform,y,l,d,d,N,T);
        else GEMM(transform,x,y,d,l,d,N,N);
        if (chunk==1) residual<<<size/256,256>>>(y,x,coeff[3*start],(tc && start+1<steps) ? sx : nullptr);
        std::swap(x,y);
    }
    norms_of(x,y,norms,batch,d*l);
    energy<<<batch*l,256>>>(x,sums,norms,d,l,wide);
    variance<<<batch,256>>>(sums,v,beta,d,l);
#ifdef FIRE_MUON_ROUND_PROBE
    float* counts=nullptr;
    if (probe_size) {
        int offset=0;
        while (offset<probe_size && probe_weights[offset]!=p) ++offset;
        if (offset+batch>probe_size) return -3;
        for (int j=1; j<batch; ++j)
            if (probe_weights[offset+j]!=p+j*d*l) return -3;
        counts=probe_counts+4*offset;
    }
    update<<<size/256,256>>>(p,x,sums,norms,d,l,wide,lr,wd,counts);
#else
    update<<<size/256,256>>>(p,x,sums,norms,d,l,wide,lr,wd);
#endif
    return cudaGetLastError();
}
