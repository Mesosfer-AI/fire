// NVRTC SM75+ (FP16) / SM80+ (BF16), BHTD/BTHD 16-bit inputs, D=128. Only whole 32-row tiles.
// Each warp produces a 16x8 score block, then a 16x32 gradient block.
// MMA fragment layout: lane 4*r+c owns columns 2*c:{2*c+1}, rows r,r+8.
typedef unsigned short HalfBits;
typedef unsigned long long Index;
struct Frag { float x[4]; };

#ifdef FIRE_BF16
__device__ __forceinline__ float load16(HalfBits x) { return fire_bf16_to_f32(x); }
__device__ __forceinline__ HalfBits store16(float x) { return fire_f32_to_bf16(x); }
#define FIRE_DS_LO_SCALE 1.f
#define FIRE_DS_INV_LO_SCALE 1.f
#else
__device__ __forceinline__ float load16(HalfBits x) { return fire_f16_to_f32(x); }
__device__ __forceinline__ HalfBits store16(float x) { return fire_f32_to_f16(x); }
#define FIRE_DS_LO_SCALE 32768.f
#define FIRE_DS_INV_LO_SCALE (1.f / 32768.f)
#endif

#if defined(FIRE_ATTN_REUSE) && !defined(FIRE_DQ_TILES)
#error "FIRE_ATTN_REUSE requires FIRE_DQ_TILES"
#endif

__device__ __forceinline__ unsigned pair16(HalfBits a, HalfBits b) {
    return (unsigned)a | ((unsigned)b << 16);
}

__device__ __forceinline__ void mma8(Frag &d, unsigned a0, unsigned a1, unsigned b) {
#ifdef FIRE_BF16
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3])
        : "r"(a0), "r"(a1), "r"(b));
#endif
}

__device__ __forceinline__ unsigned load2(const HalfBits* p) {
    return pair16(p[0], p[1]);
}

__device__ __forceinline__ unsigned shared_addr(const HalfBits* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

// Each consecutive group of 8 rows routes a logical 16-byte vector to
// distinct groups of four banks. Keep all 8 halfs within the vector in order.
__device__ __forceinline__ int swizzle(int row, int col) {
    return row*128 + (col ^ ((row & 7)*8));
}

__device__ __forceinline__ Index head_setup(
    const HalfBits*& ptr, Index b_idx, Index h_x, Index H_x, Index bh_x, int length, bool bthd) {
    if (bthd) {
        ptr += (b_idx * (Index)length * H_x + h_x) * 128;
        return H_x * 128;
    }
    ptr += bh_x * (Index)length * 128;
    return 128;
}

__device__ __forceinline__ void stage(HalfBits* dst, const HalfBits* src, Index rs) {
    int col = (threadIdx.x%16)*8;
    #pragma unroll
    for (int row=threadIdx.x/16; row<32; row+=16) {
        const HalfBits* in=src+(Index)row*rs+col;
        HalfBits* out=dst+swizzle(row,col);
        if (((Index)src & 15)==0) {
            unsigned a,b,c,d;
            asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(in) : "memory");
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                :: "r"(shared_addr(out)), "r"(a),"r"(b),"r"(c),"r"(d) : "memory");
        } else {
            // Tensor views may start at an odd FP16 element.
            #pragma unroll
            for (int i=0; i<8; ++i) out[i]=in[i];
        }
    }
}

// SM75 needs valid row addresses even in the upper lanes of x1 and x2.
// Callers repeat the address group every 8 or 16 lanes respectively.
template<bool Transpose>
__device__ __forceinline__ unsigned matrix1(const HalfBits* ptr) {
    unsigned a;
    if (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];"
                     : "=r"(a) : "r"(shared_addr(ptr)) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                     : "=r"(a) : "r"(shared_addr(ptr)) : "memory");
    return a;
}

template<bool Transpose>
__device__ __forceinline__ void matrix2(const HalfBits* ptr, unsigned& a, unsigned& b) {
    if (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(a),"=r"(b) : "r"(shared_addr(ptr)) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(a),"=r"(b) : "r"(shared_addr(ptr)) : "memory");
}

// Same reduction order as P3's four nonzero warp sums for a 128-element row.
__device__ __forceinline__ void row_delta(
    float* delta, const HalfBits* go, const HalfBits* out, Index go_rs, Index out_rs) {
    int lane=threadIdx.x%32;
    for (int r=threadIdx.x/32; r<32; r+=8) {
        Index go_row=(Index)r*go_rs;
        Index out_row=(Index)r*out_rs;
        float parts[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int d=j*32+lane;
            parts[j]=fire_p2_warp_sum(load16(go[go_row+d])*load16(out[out_row+d]));
        }
        if (lane==0) delta[r]=(parts[0]+parts[2])+(parts[1]+parts[3]);
    }
}

#ifdef FIRE_ATTN_REUSE
// Delta depends only on the query row. Compute it once, preserving the
// reference reduction order, before the independent K/V CTAs consume it.
extern "C" __global__ void fire_attention_sm75_delta(
    const HalfBits* go, const HalfBits* out, float* delta,
    unsigned heads, int length, unsigned bthd_mask) {
    Index bh = blockIdx.y;
    Index qi = (Index)blockIdx.x * 32;
    Index b_idx = bh / heads;
    Index h_idx = bh % heads;
    Index go_rs = head_setup(go, b_idx, h_idx, heads, bh, length, (bthd_mask & 8u) != 0);
    Index out_rs = head_setup(out, b_idx, h_idx, heads, bh, length, (bthd_mask & 16u) != 0);
    row_delta(delta + bh * (Index)length + qi, go + qi * go_rs, out + qi * out_rs, go_rs, out_rs);
}
#endif

// Two 256-thread CTAs fit in the 64 KiB shared memory of a T4 SM.
struct __align__(16) SharedTile {
    HalfBits q[32*128], k[32*128], go[32*128];
    // Five 16-byte vectors per row rotate successive rows through all 8 groups.
    HalfBits high[32*40];
#ifndef FIRE_BF16
    HalfBits low[32*40];
#endif
    HalfBits p[32*40];
    float delta[32];
};
static_assert(sizeof(SharedTile)<=32768, "SM75 shared memory budget");

// Four dS values per lane in m16n8k8 operand order (single BF16 or FP16 high+residual).
#ifdef FIRE_BF16
struct __align__(8) DsFragment { unsigned h0, h1; };
static_assert(sizeof(DsFragment) == 8, "BF16 DsFragment must be 8 bytes");
#else
struct __align__(16) DsFragment { unsigned h0, h1, l0, l1; };
static_assert(sizeof(DsFragment) == 16, "FP16 DsFragment must be 16 bytes");
#endif

extern "C" __global__ __launch_bounds__(256,2) void fire_attention_sm75_bwd(
    const HalfBits* q, const HalfBits* k, const HalfBits* v, const HalfBits* go,
#ifdef FIRE_ATTN_REUSE
    const float* delta,
#else
    const HalfBits* out,
#endif
    const float* lse, const unsigned char* bias,
    float* dq, HalfBits* dk, HalfBits* dv, unsigned heads, int length,
    float scale, int mask, unsigned window, int bias_type,
    Index stride_b, Index stride_h, Index stride_q, Index stride_k,
    unsigned bthd_mask) {
    __shared__ SharedTile sm;
    Index bh=blockIdx.y;
    Index b_idx=bh/heads;
    Index h_idx=bh%heads;
    Index off=bh*(Index)length*128;
    if (bias) bias += (b_idx*stride_b+h_idx*stride_h)*
                      (bias_type==0 ? 4 : 2);
    Index q_rs=head_setup(q,b_idx,h_idx,heads,bh,length,(bthd_mask & 1u) != 0);
    Index k_rs=head_setup(k,b_idx,h_idx,heads,bh,length,(bthd_mask & 2u) != 0);
    Index v_rs=head_setup(v,b_idx,h_idx,heads,bh,length,(bthd_mask & 4u) != 0);
    Index go_rs=head_setup(go,b_idx,h_idx,heads,bh,length,(bthd_mask & 8u) != 0);
    lse+=bh*(Index)length;
#ifdef FIRE_ATTN_REUSE
    delta+=bh*(Index)length;
#else
    Index o_rs=head_setup(out,b_idx,h_idx,heads,bh,length,(bthd_mask & 16u) != 0);
#endif
#ifdef FIRE_DQ_TILES
    DsFragment* tiles=reinterpret_cast<DsFragment*>(dq)+bh*(Index)length*(Index)length/4;
#else
    dq+=off;
#endif
    dk+=off; dv+=off;
    int ki=blockIdx.x*32;
    int warp=threadIdx.x/32, r=(threadIdx.x%32)/4, c=(threadIdx.x%4)*2;
    int row=(warp/4)*16+r, col=(warp%4)*8;
    int lane8=threadIdx.x%8, lane16=threadIdx.x%16, row0=(warp/4)*16;
    Frag high[4]={}, val[4]={};
#ifndef FIRE_BF16
    Frag low[4]={};
#endif
    stage(sm.k,k+(Index)ki*k_rs,k_rs);
#ifdef FIRE_ATTN_REUSE
    // V is invariant across query tiles. Borrow the Q staging area until
    // every warp has loaded its 8x128 V fragment in MMA operand order.
    stage(sm.q,v+(Index)ki*v_rs,v_rs);
    __syncthreads();
    unsigned vf[16];
    #pragma unroll
    for (int j=0; j<16; ++j)
        vf[j]=matrix1<false>(sm.q+swizzle(col+lane8,j*8));
    __syncthreads();
#endif
    int start=(mask==1 || mask==2) ? ki : 0;
    for (int qi=start; qi<length; qi+=32) {
        if (mask==2 && window && qi>ki && (unsigned)(qi-ki-31)>=window) break;
        stage(sm.q,q+(Index)qi*q_rs,q_rs);
        stage(sm.go,go+(Index)qi*go_rs,go_rs);
#ifdef FIRE_ATTN_REUSE
        if (threadIdx.x<32) sm.delta[threadIdx.x]=delta[qi+threadIdx.x];
#else
        row_delta(sm.delta,go+(Index)qi*go_rs,out+(Index)qi*o_rs,go_rs,o_rs);
#endif
        __syncthreads();
        Frag score={}, dp={};
#ifdef FIRE_ATTN_REUSE
        #pragma unroll
#else
        #pragma unroll 4
#endif
        for (int j=0; j<128; j+=8) {
            int a=swizzle(row0+lane16,j);
            unsigned q0,q1,g0,g1;
            matrix2<false>(sm.q+a,q0,q1);
            matrix2<false>(sm.go+a,g0,g1);
            mma8(score,q0,q1,matrix1<false>(sm.k+swizzle(col+lane8,j)));
#ifdef FIRE_ATTN_REUSE
            mma8(dp,g0,g1,vf[j/8]);
#else
            mma8(dp,g0,g1,load2(v+(Index)(ki+col+r)*v_rs+j+c));
#endif
        }
#ifdef FIRE_DQ_TILES
        HalfBits hi[4];
#ifndef FIRE_BF16
        HalfBits lo[4];
#endif
#endif
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int i=row+(j/2)*8, t=col+c+(j%2);
            int u=qi+i, w=ki+t;
            float p=0.f;
            if (fire_p2_flash_unmasked(u,w,mask,window) && lse[u]!=fire_p2_neg_inf()) {
                float b=bias ? fire_load_elem(bias,(Index)u*stride_q+(Index)w*stride_k,bias_type) : 0.f;
                if (b!=fire_p2_neg_inf()) p=expf((__fmul_rn(score.x[j],scale)+b)-lse[u]);
            }
            int pos=t*40+i;
            sm.p[pos]=store16(p);
            float ds=p*(dp.x[j]-sm.delta[i]);
            HalfBits h=store16(ds);
            sm.high[pos]=h;
#ifndef FIRE_BF16
            HalfBits l=store16((ds-load16(h))*FIRE_DS_LO_SCALE);
            sm.low[pos]=l;
#endif
#ifdef FIRE_DQ_TILES
            hi[j]=h;
#ifndef FIRE_BF16
            lo[j]=l;
#endif
#endif
        }
#ifdef FIRE_DQ_TILES
#ifdef FIRE_BF16
        tiles[((Index)qi*length+(Index)ki*32)/4+threadIdx.x] =
            DsFragment{pair16(hi[0],hi[1]),pair16(hi[2],hi[3])};
#else
        tiles[((Index)qi*length+(Index)ki*32)/4+threadIdx.x] =
            DsFragment{pair16(hi[0],hi[1]),pair16(hi[2],hi[3]),
                       pair16(lo[0],lo[1]),pair16(lo[2],lo[3])};
#endif
#endif
        __syncthreads();
#ifdef FIRE_ATTN_REUSE
        // All four feature fragments use the same dS and P. Keep the
        // reduction order for every accumulator while sharing those loads.
        #pragma unroll
        for (int j=0; j<32; j+=8) {
            int a=(row0+lane16)*40+j;
            unsigned h0,h1,p0,p1;
            matrix2<false>(sm.high+a,h0,h1);
#ifndef FIRE_BF16
            unsigned l0,l1;
            matrix2<false>(sm.low+a,l0,l1);
#endif
            matrix2<false>(sm.p+a,p0,p1);
            #pragma unroll
            for (int b=0; b<4; ++b) {
                int ix=swizzle(j+lane8,col*4+b*8);
                unsigned x=matrix1<true>(sm.q+ix);
                mma8(high[b],h0,h1,x);
#ifndef FIRE_BF16
                mma8(low[b],l0,l1,x);
#endif
                mma8(val[b],p0,p1,matrix1<true>(sm.go+ix));
            }
        }
#else
        // Longer sequences keep linear scratch by reducing dQ with atomics.
        #pragma unroll
        for (int b=0; b<4; ++b) {
#ifndef FIRE_DQ_TILES
            Frag qh={};
#ifndef FIRE_BF16
            Frag ql={};
#endif
#endif
            int d=col*4+b*8;
            #pragma unroll
            for (int j=0; j<32; j+=8) {
                int a=(row0+lane16)*40+j;
                int ix=swizzle(j+lane8,d);
                unsigned x=matrix1<true>(sm.q+ix);
                unsigned left,right;
                matrix2<false>(sm.high+a,left,right);
                mma8(high[b],left,right,x);
#ifndef FIRE_BF16
                matrix2<false>(sm.low+a,left,right);
                mma8(low[b],left,right,x);
#endif
                matrix2<false>(sm.p+a,left,right);
                mma8(val[b],left,right,matrix1<true>(sm.go+ix));
#ifndef FIRE_DQ_TILES
                int at=(j+lane8)*40+row0+(lane16&8);
                unsigned y=matrix1<true>(sm.k+ix);
                matrix2<true>(sm.high+at,left,right);
                mma8(qh,left,right,y);
#ifndef FIRE_BF16
                matrix2<true>(sm.low+at,left,right);
                mma8(ql,left,right,y);
#endif
#endif
            }
#ifndef FIRE_DQ_TILES
            #pragma unroll
            for (int j=0; j<4; ++j) {
                Index ix=(Index)(qi+row+8*(j/2))*128+d+c+(j%2);
#ifdef FIRE_BF16
                atomicAdd(dq+ix,scale*qh.x[j]);
#else
                atomicAdd(dq+ix,scale*(qh.x[j]+ql.x[j]*FIRE_DS_INV_LO_SCALE));
#endif
            }
#endif
        }
#endif
        __syncthreads();
    }
    #pragma unroll
    for (int b=0; b<4; ++b) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            Index ix=(Index)(ki+row+8*(j/2))*128+col*4+8*b+c+(j%2);
#ifdef FIRE_BF16
            dk[ix]=store16(scale*high[b].x[j]);
#else
            dk[ix]=store16(scale*(high[b].x[j]+low[b].x[j]*FIRE_DS_INV_LO_SCALE));
#endif
            dv[ix]=store16(val[b].x[j]);
        }
    }
}

#ifdef FIRE_DQ_TILES
// Each block owns dQ for 32 queries. Match the producer's tile skips exactly:
// masked-out tiles do not have initialized fragments in the workspace.
extern "C" __global__ void fire_attention_sm75_dq(
    const DsFragment* tiles, const HalfBits* k, HalfBits* dq, int length,
    float scale, int mask, unsigned window, unsigned heads, unsigned bthd_mask) {
    __shared__ __align__(16) HalfBits sk[32*128];
    Index bh=blockIdx.y;
    Index b_idx=bh/heads;
    Index h_idx=bh%heads;
    int qi=blockIdx.x*32;
    tiles+=(bh*(Index)length+qi)*(Index)length/4;
    Index k_rs=head_setup(k,b_idx,h_idx,heads,bh,length,(bthd_mask & 2u) != 0);
    dq+=(bh*(Index)length+qi)*128;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int row=(warp/4)*16+lane/4, col=(warp%4)*32;
    Frag high[4]={};
#ifndef FIRE_BF16
    Frag low[4]={};
#endif
    for (int ki=0; ki<length; ki+=32) {
        if ((mask==1 || mask==2) && ki>qi) break;
        if (mask==2 && window && qi>ki && (unsigned)(qi-ki-31)>=window) continue;
        stage(sk,k+(Index)ki*k_rs,k_rs);
        __syncthreads();
        #pragma unroll
        for (int j=0; j<32; j+=8) {
            DsFragment ds=tiles[(Index)ki*8+(warp/4)*128+j*4+lane];
            #pragma unroll
            for (int b=0; b<4; ++b) {
                unsigned x=matrix1<true>(sk+swizzle(j+lane%8,col+b*8));
                mma8(high[b],ds.h0,ds.h1,x);
#ifndef FIRE_BF16
                mma8(low[b],ds.l0,ds.l1,x);
#endif
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int b=0; b<4; ++b) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int ix=(row+8*(j/2))*128+col+8*b+2*(lane%4)+(j%2);
#ifdef FIRE_BF16
            dq[ix]=store16(scale*high[b].x[j]);
#else
            dq[ix]=store16(scale*(high[b].x[j]+low[b].x[j]*FIRE_DS_INV_LO_SCALE));
#endif
        }
    }
}
#endif

__device__ __forceinline__ void stage128(HalfBits* dst, const HalfBits* src, Index rs) {
    int col = (threadIdx.x % 16) * 8;
    #pragma unroll
    for (int row = threadIdx.x / 16; row < 32; row += 8) {
        const HalfBits* in = src + (Index)row * rs + col;
        HalfBits* out = dst + swizzle(row, col);
        if (((Index)src & 15) == 0) {
            unsigned a, b, c, d;
            asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(in) : "memory");
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                :: "r"(shared_addr(out)), "r"(a),"r"(b),"r"(c),"r"(d) : "memory");
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = in[i];
        }
    }
}

__device__ __forceinline__ float max_nan(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : fmaxf(a, b));
}

// On-chip SRAM FlashAttention-2 forward for D=128, whole 32-row tiles (64 queries/CTA, 4 warps).
extern "C" __global__ __launch_bounds__(128, 2) void fire_attention_sm75_fwd(
    const HalfBits* q, const HalfBits* k, const HalfBits* v, const unsigned char* bias,
    HalfBits* out, float* lse, unsigned heads, unsigned kv_heads, int length,
    float scale, int mask, unsigned window, int bias_type,
    Index stride_b, Index stride_h, Index stride_q, Index stride_k,
    unsigned bthd_mask) {
    __shared__ __align__(16) HalfBits skv[32 * 128];
    Index bh = blockIdx.y;
    Index b_idx = bh / heads;
    Index h_idx = bh % heads;
    Index gqa_ratio = heads / kv_heads;
    Index kv_h = h_idx / gqa_ratio;
    Index kv_bh = b_idx * kv_heads + kv_h;
    Index q_rs = head_setup(q, b_idx, h_idx, heads, bh, length, (bthd_mask & 1u) != 0);
    Index k_rs = head_setup(k, b_idx, kv_h, kv_heads, kv_bh, length, (bthd_mask & 2u) != 0);
    Index v_rs = head_setup(v, b_idx, kv_h, kv_heads, kv_bh, length, (bthd_mask & 4u) != 0);
    out += bh * (Index)length * 128;
    lse += bh * (Index)length;
    if (bias) bias += (b_idx * stride_b + h_idx * stride_h) * (bias_type == 0 ? 4 : 2);

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = lane / 4, c = (lane % 4) * 2, lane8 = lane % 8, lane16 = lane % 16;
    int qi_cta = (int)blockIdx.x * 64;
    int qi_w = qi_cta + warp * 16;
    bool active = (qi_w < length);

    unsigned qf[16][2];
    stage128(skv, q + (Index)qi_cta * q_rs, q_rs);
    __syncthreads();
    if (warp < 2) {
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            matrix2<false>(skv + swizzle(warp * 16 + lane16, j * 8), qf[j][0], qf[j][1]);
    }
    __syncthreads();
    if (qi_cta + 32 < length) {
        stage128(skv, q + (Index)(qi_cta + 32) * q_rs, q_rs);
        __syncthreads();
        if (warp >= 2) {
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                matrix2<false>(skv + swizzle((warp - 2) * 16 + lane16, j * 8), qf[j][0], qf[j][1]);
        }
        __syncthreads();
    }

    int qi_cta_end = (qi_cta + 64 < length) ? (qi_cta + 64) : length;
    int end_k = (mask == 1 || mask == 2) ? qi_cta_end : length;
    int start_k = (mask == 2 && window > 0u && (unsigned)qi_cta >= window)
        ? (((qi_cta + 1 - (int)window) / 32) * 32)
        : 0;

    Frag out_acc[16] = {};
    float m_prev[2] = {fire_p2_neg_inf(), fire_p2_neg_inf()};
    float l_prev[2] = {0.f, 0.f};

    for (int ki = start_k; ki < end_k; ki += 32) {
        stage128(skv, k + (Index)ki * k_rs, k_rs);
        __syncthreads();
        bool warp_has_key = active
            && !((mask == 1 || mask == 2) && ki >= qi_w + 16)
            && !(mask == 2 && window > 0u && (unsigned)qi_w >= window
                 && (unsigned)(ki + 31) <= (unsigned)qi_w - window);
        unsigned p0[4], p1[4];
        if (warp_has_key) {
            Frag score[4] = {};
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    mma8(score[t], qf[j][0], qf[j][1],
                         matrix1<false>(skv + swizzle(t * 8 + lane8, j * 8)));
                }
            }
            float s[2][8];
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                int u = qi_w + r + ri * 8;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int ci = 0; ci < 2; ++ci) {
                        int w = ki + t * 8 + c + ci;
                        float val = fire_p2_neg_inf();
                        if (fire_p2_flash_unmasked(u, w, mask, window)) {
                            float b = bias
                                ? fire_load_elem(bias, (Index)u * stride_q + (Index)w * stride_k, bias_type)
                                : 0.f;
                            val = (b == fire_p2_neg_inf())
                                ? fire_p2_neg_inf()
                                : (__fmul_rn(score[t].x[ri * 2 + ci], scale) + b);
                        }
                        s[ri][t * 2 + ci] = val;
                    }
                }
            }
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                float m_tile = fire_p2_neg_inf();
                #pragma unroll
                for (int idx = 0; idx < 8; ++idx) m_tile = max_nan(m_tile, s[ri][idx]);
                m_tile = max_nan(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
                m_tile = max_nan(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
                HalfBits pv[8];
                float l_tile = 0.f;
                bool tile_empty = (m_tile == fire_p2_neg_inf());
                float m_new = m_prev[ri];
                float alpha = 1.f;
                if (tile_empty) {
                    #pragma unroll
                    for (int idx = 0; idx < 8; ++idx) pv[idx] = store16(0.f);
                } else {
                    m_new = max_nan(m_prev[ri], m_tile);
                    alpha = (m_prev[ri] == fire_p2_neg_inf()) ? 0.f : expf(m_prev[ri] - m_new);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        out_acc[d].x[ri * 2] *= alpha;
                        out_acc[d].x[ri * 2 + 1] *= alpha;
                    }
                    #pragma unroll
                    for (int idx = 0; idx < 8; ++idx) {
                        float p = (s[ri][idx] == fire_p2_neg_inf()) ? 0.f : expf(s[ri][idx] - m_new);
                        l_tile += p;
                        pv[idx] = store16(p);
                    }
                }
                // Keep warp shuffles outside the per-row empty check so all 32 lanes converge.
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);
                if (!tile_empty) {
                    l_prev[ri] = l_prev[ri] * alpha + l_tile;
                    m_prev[ri] = m_new;
                }
                if (ri == 0) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) p0[t] = pair16(pv[t * 2], pv[t * 2 + 1]);
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) p1[t] = pair16(pv[t * 2], pv[t * 2 + 1]);
                }
            }
        }
        __syncthreads();
        stage128(skv, v + (Index)ki * v_rs, v_rs);
        __syncthreads();
        if (warp_has_key) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    mma8(out_acc[d], p0[t], p1[t],
                         matrix1<true>(skv + swizzle(t * 8 + lane8, d * 8)));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int u = qi_w + r + ri * 8;
            bool empty = (l_prev[ri] <= 0.f || m_prev[ri] == fire_p2_neg_inf());
            float inv_l = empty ? 0.f : (1.f / l_prev[ri]);
            float lse_val = empty ? fire_p2_neg_inf() : (m_prev[ri] + logf(l_prev[ri]));
            if (c == 0) lse[u] = lse_val;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                out[(Index)u * 128 + d * 8 + c] =
                    store16(empty ? 0.f : (out_acc[d].x[ri * 2] * inv_l));
                out[(Index)u * 128 + d * 8 + c + 1] =
                    store16(empty ? 0.f : (out_acc[d].x[ri * 2 + 1] * inv_l));
            }
        }
    }
}
