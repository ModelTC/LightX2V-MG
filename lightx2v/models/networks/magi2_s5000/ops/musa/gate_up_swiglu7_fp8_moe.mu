// Gate/Up FP8 GEMM + SwiGLU7 + FP8 requantization of routed experts on S5000, K = d_head and D = d_expert given
// at build time. Weights are packed by inference/ops/musa/gate_up_swiglu7_fp8_moe.py; the hidden is written in the
// layout its packed Down reads.
// Adapted from installed MATE 0.2.5 MegaMoE stage1: MP31 MMA/TME and register layout.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>
#include <mute/algorithm/clear.hpp>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/arch/mma_mp31.hpp>
#include <mute/tensor.hpp>
#include <mute/arch/simd_mp31.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/pipeline/mp31_pipeline.hpp>
#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/gemm/deep_gemm/scaling_accumulation.hpp"
#include "op_utils.hpp"
using namespace mute;
using namespace tvm;
#define SCALE_RESTRICT
__device__ __forceinline__ void eval_exp4(float* y,const float* x) {
 float4 in=make_float4(x[0],x[1],x[2],x[3]),out;
 mute::fast_exp2(out,in);
 y[0]=out.x;y[1]=out.y;y[2]=out.z;y[3]=out.w;
}
// d_head 512 (the base) loads K in two 128-wide stages, so the next piece arrives while the MMA reads the last:
// 13.8 -> 12.1 ms a 1M-row call on S5000, the FP8 hidden bit for bit the same. d_head 256 (the SR) keeps one
// 256-wide stage, 5.9 ms against 7.2 with two.
constexpr int K=MAGI2_D_HEAD, D=MAGI2_D_EXPERT;
#ifdef MAGI2_GU_ONE_STAGE
constexpr int BM=256, BN=256, BK=256, STAGES=1;
#else
constexpr int BM=256, BN=256, BK=(K>=512?128:256), STAGES=(K>=512?2:1);
#endif
static_assert(K%BK==0,"d_head must be whole K blocks");
static_assert(D%128==0,"d_expert must be whole 64-row gate and up tile pairs");
using EA=mutlass::float_e4m3_t;
using ED=mutlass::bfloat16_t;
using ShapeMNK=Shape<Int<BM>,Int<BN>,Int<BK>>;
using StrideA=decltype(make_stride(Int<K>{},_1{},int64_t{}));
using StrideB=decltype(make_stride(Int<K>{},_1{},Int<2*D*K>{}));
using CollectiveMma=typename mutlass::gemm::collective::CollectiveBuilder<
 mutlass::arch::Mp31,mutlass::arch::OpClassTensorOp,
 EA,StrideA,4,EA,StrideB,4,float,ShapeMNK,Shape<_1,_1,_1>,
 Int<2>,mutlass::gemm::KernelTme>::CollectiveOp;
// Keep the compute squad count bounded for BM>256; repeat M within each squad.
using MmaTileShape=Shape<Int<(BM>256?256:BM)>,Int<BN>,Int<BK>>;
using MmaCollective=typename mutlass::gemm::collective::CollectiveBuilder<
 mutlass::arch::Mp31,mutlass::arch::OpClassTensorOp,
 EA,StrideA,4,EA,StrideB,4,float,MmaTileShape,Shape<_1,_1,_1>,
 Int<2>,mutlass::gemm::KernelTme>::CollectiveOp;
using TiledMma=typename MmaCollective::TiledMma;
constexpr int MMA_THREADS=size(TiledMma{});
constexpr int MMA_SQUADS=MMA_THREADS/128;
constexpr int NT=MMA_THREADS+128;
static_assert(NT<=1024,"CTA thread limit requires a different MMA tile mapping");
// The standard CollectiveMma algorithm requires >=2 stages. Use its builder
// only to select the MMA and per-stage atoms; this custom mainloop uses STAGES.
using SmemLayoutA=decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomA{},
 make_shape(Int<BM>{},Int<BK>{},Int<STAGES>{})));
using SmemLayoutB=decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomB{},
 make_shape(Int<BN>{},Int<BK>{},Int<STAGES>{})));
using PipelineAB=mutlass::Mp31PipelineTmeAsyncWarpSpecialized<STAGES,4>;
using PipelineSeq=mutlass::OrderedSequenceBarrier<1,MMA_SQUADS>;
using Barrier=mutlass::arch::AsyncBarrier;
struct MUTE_ALIGNAS(1) BarrierStorage {
 uint8_t ab[PipelineAB::NumBarriers];
 uint8_t seq[PipelineSeq::NumBarriers];
};
struct SharedStorage {
 mute::array_aligned<EA,cosize_v<SmemLayoutA>,256> a;
 mute::array_aligned<EA,cosize_v<SmemLayoutB>,256> b;
};
using TmeLoad=mute::MP31_TME_LOAD_3D<
 mute::TME::SmemSwizzleGranularity::B16,mute::TME::SmemSwizzleStride::B256,
 mute::TME::SmemSwizzleLine::B256,mute::TME::CacheHint::CACHE_NORMAL,
 mute::TME::CacheHint::CACHE_NONE,mute::PrefetchSize::B128>;
__global__ __launch_bounds__(NT,1) void gate_up_swiglu7_fp8_moe(
 MUtensorDescriptor amap,MUtensorDescriptor bmap,
 const int* offsets,const int* experts,const int* rows,int num_tiles,
 const float* gs,const float* us,const float* SCALE_RESTRICT mul,EA* SCALE_RESTRICT out) {
 extern __shared__ __align__(256) uint8_t smem[];
 auto& shared=*reinterpret_cast<SharedStorage*>(smem);
 auto* bars=reinterpret_cast<BarrierStorage*>(0);
 mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage)+Barrier::ReservedAsyncBarrierCount);
 typename PipelineAB::Params pp;
 pp.transaction_bytes=mutlass::bits_to_bytes(size(take<0,2>(SmemLayoutA{}))*sizeof_bits_v<EA>)
                    +mutlass::bits_to_bytes(size(take<0,2>(SmemLayoutB{}))*sizeof_bits_v<EA>);
 pp.num_consumers=MMA_THREADS/32;pp.num_producers=1;
 PipelineAB pipe(pp,reinterpret_cast<uint64_t>(&bars->ab));
 int squad=threadIdx.x/128;
 bool consumer=squad>=1;
 typename PipelineSeq::Params sp{};
 sp.group_size=4;sp.group_id=consumer?squad-1:0;
 PipelineSeq seq(sp,static_cast<uint32_t>(reinterpret_cast<uint64_t>(&bars->seq)));
 auto sa=make_tensor(make_smem_ptr(shared.a.data()),SmemLayoutA{});
 auto sb=make_tensor(make_smem_ptr(shared.b.data()),SmemLayoutB{});
 auto write=mutlass::make_producer_start_state_warpspecialized<PipelineAB>();
 typename PipelineAB::PipelineState read;
 __syncthreads();
 if(threadIdx.x<32) {
  MUTLASS_PRAGMA_NO_UNROLL
  for(int task=blockIdx.x;task<num_tiles*(D/128);task+=gridDim.x) {
   int mt=task/(D/128), nb=task%(D/128);
   int expert=experts[mt], row=rows[mt];
   MUTLASS_PRAGMA_NO_UNROLL
   for(int kb=0;kb<K/BK;++kb) {
    int stage=write.index();pipe.producer_acquire(write);
    uint32_t bar=pipe.producer_get_barrier_id(write);
    auto as=sa(_,_,stage);auto bs=sb(_,_,stage);
    TmeLoad::copy(&amap,bar,raw_pointer_cast(as.data()),kb*BK,row,0,BK,BM,1);
    TmeLoad::copy(&bmap,bar,raw_pointer_cast(bs.data()),kb*BK,nb*BN,expert,BK,BN,1);
    ++write;
    // Prefetch the next persistent task into cache only; no shared-memory
    // destination or completion barrier. Keep current-task loads unchanged.
    int next_task=task+gridDim.x;
    if (next_task<num_tiles*(D/128) && threadIdx.x==0) {
     int next_mt=next_task/(D/128), next_nb=next_task%(D/128);
     int next_expert=experts[next_mt], next_row=rows[next_mt];
     TmeLoad::PREFETCH::copy(&amap,0,next_row,0,BK,BM,1);
     TmeLoad::PREFETCH::copy(&bmap,0,next_nb*BN,next_expert,BK,BN,1);
    }
   }
  }
 } else if(consumer) {
  MUTLASS_PRAGMA_NO_UNROLL
  for(int task=blockIdx.x;task<num_tiles*(D/128);task+=gridDim.x) {
   int mt=task/(D/128), nb=task%(D/128);
   int expert=experts[mt], row=rows[mt];
   int valid_m=min(BM,offsets[expert+1]-row);
   float gscale=gs[expert],uscale=us[expert];
   TiledMma mma;
   auto thr=mma.get_thread_slice(int(threadIdx.x)-128);
   auto acc=partition_fragment_C(mma,take<0,2>(ShapeMNK{}));
   fill(acc,0.f);
   auto as=thr.partition_A(sa);auto bs=thr.partition_B(sb);
   auto ar=thr.make_fragment_A(as);auto br=thr.make_fragment_B(bs);
   mma.accumulate_=MP31::SQMMA::ScaleOut::Zero;
   MUTLASS_PRAGMA_NO_UNROLL
   for(int kb=0;kb<K/BK;++kb) {
    if ((threadIdx.x & 31) == 0) pipe.consumer_wait(read);
    __syncwarp();
    seq.wait();int stage=read.index();
    MUTE_UNROLL
    for(int ki=0;ki<size<2>(ar);++ki) {
     gemm(mma,ar(_,_,ki,stage),br(_,_,ki,stage),acc);
     mma.accumulate_=MP31::SQMMA::ScaleOut::One;
    }
    ::mate::warpsquad_commit_batch();seq.arrive();
    ::mate::warpsquad_wait();
    __syncwarp();
    if ((threadIdx.x & 31) == 0) pipe.consumer_release(read);
    ++read;
   }
   auto coords=thr.partition_C(make_identity_tensor(make_shape(Int<BM>{},Int<BN>{})));
   static_assert(size(acc)*MMA_THREADS==BM*BN,"Expected complete MMA tile");
   auto acc4=recast<f4>(acc);
   static_assert(BM==256,"Scale reuse mapping is validated for BM=256 only");
   float reused_scale[8];
   MUTE_UNROLL
   for(int q=0;q<8;++q) {
    auto co=coords(q);int c=get<1>(co);
    int col=nb*128+(c/128)*64+c%64;
    reused_scale[q]=mul[expert*D+col];
   }
   static_assert((size(acc)/16)%1==0,"whole schedule groups");
   MUTE_UNROLL
   for(int rg=0;rg<size(acc)/16;rg+=1) {
    auto co0=coords((rg+0)*16+0);
    auto co1=coords((rg+0)*16+4);
    if(get<0>(co0)<valid_m && get<0>(co1)<valid_m) {
     f4 u0=__musa_mul_f_bst4_sv(uscale,acc4((rg+0)*4+2));
     u0=__builtin_convertvector(__builtin_convertvector(u0,bf4),f4);
     u0=__musa_max_f_bst4_sv(-7.f,u0);
     u0=-__musa_max_f_bst4_sv(-7.f,-u0);
     u0=__musa_add_f_bst4_sv(1.f,u0);
     f4 u1=__musa_mul_f_bst4_sv(uscale,acc4((rg+0)*4+3));
     u1=__builtin_convertvector(__builtin_convertvector(u1,bf4),f4);
     u1=__musa_max_f_bst4_sv(-7.f,u1);
     u1=-__musa_max_f_bst4_sv(-7.f,-u1);
     u1=__musa_add_f_bst4_sv(1.f,u1);
     f4 g0=__musa_mul_f_bst4_sv(gscale,acc4((rg+0)*4+0));
     g0=__builtin_convertvector(__builtin_convertvector(g0,bf4),f4);
     g0=-__musa_max_f_bst4_sv(-7.f,-g0);
     f4 x0=__musa_mul_f_bst4_sv(-1.702f*1.4426950408889634f,g0);
     f4 g1=__musa_mul_f_bst4_sv(gscale,acc4((rg+0)*4+1));
     g1=__builtin_convertvector(__builtin_convertvector(g1,bf4),f4);
     g1=-__musa_max_f_bst4_sv(-7.f,-g1);
     f4 x1=__musa_mul_f_bst4_sv(-1.702f*1.4426950408889634f,g1);
     float xx0[4],ee0[4];
     MUTE_UNROLL
     for(int q=0;q<4;++q)xx0[q]=x0[q];
     eval_exp4(ee0,xx0);
     f4 e0;
     MUTE_UNROLL
     for(int q=0;q<4;++q)e0[q]=ee0[q];
     float xx1[4],ee1[4];
     MUTE_UNROLL
     for(int q=0;q<4;++q)xx1[q]=x1[q];
     eval_exp4(ee1,xx1);
     f4 e1;
     MUTE_UNROLL
     for(int q=0;q<4;++q)e1[q]=ee1[q];
     asm volatile("" : "+R"(e0),"+R"(e1));
     f4 d0=__musa_add_f_bst4_sv(1.f,e0);
     f4 r0;
     MUTE_UNROLL
     for(int q=0;q<4;++q)r0[q]=1.f/d0[q];
     f4 d1=__musa_add_f_bst4_sv(1.f,e1);
     f4 r1;
     MUTE_UNROLL
     for(int q=0;q<4;++q)r1[q]=1.f/d1[q];
     {
     f4 sv;
     MUTE_UNROLL
     for(int q=0;q<4;++q)sv[q]=reused_scale[0+q];
     f4 h=__musa_mul_f_bst4_vv(g0,r0);
     h=__musa_mul_f_bst4_vv(h,u0);
     h=__musa_mul_f_bst4_vv(h,sv);
     h=__musa_max_f_bst4_sv(-448.f,h);
     h=-__musa_max_f_bst4_sv(-448.f,-h);
     auto packed=__musa_f2e4m3_rn_bst4(h);
     int r=get<0>(co0),c=get<1>(co0);
     int col=nb*128+(c/128)*64+((c%64)/32)*32+(c%8)*4;
     *reinterpret_cast<uint32_t*>(out+(row+r)*D+col)=__builtin_bit_cast(uint32_t,packed);
     }
     {
     f4 sv;
     MUTE_UNROLL
     for(int q=0;q<4;++q)sv[q]=reused_scale[4+q];
     f4 h=__musa_mul_f_bst4_vv(g1,r1);
     h=__musa_mul_f_bst4_vv(h,u1);
     h=__musa_mul_f_bst4_vv(h,sv);
     h=__musa_max_f_bst4_sv(-448.f,h);
     h=-__musa_max_f_bst4_sv(-448.f,-h);
     auto packed=__musa_f2e4m3_rn_bst4(h);
     int r=get<0>(co1),c=get<1>(co1);
     int col=nb*128+(c/128)*64+((c%64)/32)*32+(c%8)*4;
     *reinterpret_cast<uint32_t*>(out+(row+r)*D+col)=__builtin_bit_cast(uint32_t,packed);
     }
    } else {
    {
    MUTE_UNROLL
    for(int j=0;j<8;j+=4) {
     auto group_co=coords((rg+0)*16+j);
     if(get<0>(group_co)<valid_m) {
     int gi=(rg+0)*4+j/4,ui=gi+2;
     f4 gg=__musa_mul_f_bst4_sv(gscale,acc4(gi));
     f4 uu=__musa_mul_f_bst4_sv(uscale,acc4(ui));
     gg=__builtin_convertvector(__builtin_convertvector(gg,bf4),f4);
     uu=__builtin_convertvector(__builtin_convertvector(uu,bf4),f4);
     gg=-__musa_max_f_bst4_sv(-7.f,-gg);
     uu=__musa_max_f_bst4_sv(-7.f,uu);
     uu=-__musa_max_f_bst4_sv(-7.f,-uu);
     f4 xv=__musa_mul_f_bst4_sv(-1.702f*1.4426950408889634f,gg);
     float xx[4],ee[4];
     MUTE_UNROLL
     for(int q=0;q<4;++q) xx[q]=xv[q];
     eval_exp4(ee,xx);
     f4 ev,sv,h;
     MUTE_UNROLL
     for(int q=0;q<4;++q) {ev[q]=ee[q];sv[q]=reused_scale[j+q];}
     f4 den=__musa_add_f_bst4_sv(1.f,ev);
     f4 upv=__musa_add_f_bst4_sv(1.f,uu);
     f4 rr;
     MUTE_UNROLL
     for(int q=0;q<4;++q) rr[q]=1.f/den[q];
     h=__musa_mul_f_bst4_vv(gg,rr);
     h=__musa_mul_f_bst4_vv(h,upv);
     h=__musa_mul_f_bst4_vv(h,sv);
     h=__musa_max_f_bst4_sv(-448.f,h);
     h=-__musa_max_f_bst4_sv(-448.f,-h);
     auto packed=__musa_f2e4m3_rn_bst4(h);
     int r=get<0>(group_co),c=get<1>(group_co);
     int col=nb*128+(c/128)*64+((c%64)/32)*32+(c%8)*4;
     *reinterpret_cast<uint32_t*>(out+(row+r)*D+col)=__builtin_bit_cast(uint32_t,packed);
     } // group row guard
    }
    }
    }
   }
  }
 }
}
void run(ffi::TensorView a,ffi::TensorView w,ffi::TensorView offsets,
 ffi::TensorView experts,ffi::TensorView rows,ffi::TensorView gs,
 ffi::TensorView us,ffi::TensorView mul,ffi::TensorView out,int grid) {
 CHECK_INPUT_AND_TYPE(a,dl_float8_e4m3fn);CHECK_INPUT_AND_TYPE(w,dl_float8_e4m3fn);
 CHECK_INPUT_AND_TYPE(out,dl_float8_e4m3fn);
 TVM_FFI_ICHECK_LE(w.size(0),int64_t(2147483647/D));
 TVM_FFI_ICHECK_LE(a.size(0),int64_t(2147483647/D));
 TVM_FFI_ICHECK_EQ(a.size(1),K);TVM_FFI_ICHECK_EQ(w.size(1),2*D);TVM_FFI_ICHECK_EQ(w.size(2),K);
 TVM_FFI_ICHECK_EQ(out.size(0),a.size(0));
 TVM_FFI_ICHECK_EQ(out.size(1),D);
 ffi::MUSADeviceGuard guard(a.device().device_id);
 int tiles=experts.numel();if(tiles==0)return;
 const auto amap=TmeDesc(make_tuple(muuint64_t(K),muuint64_t(a.size(0)),muuint64_t(1)),
  make_tuple(muuint64_t(K),muuint64_t(a.size(0)*K)),a.data_ptr(),MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8).desc;
 const auto bmap=TmeDesc(make_tuple(muuint64_t(K),muuint64_t(2*D),muuint64_t(w.size(0))),
  make_tuple(muuint64_t(K),muuint64_t(2*D*K)),w.data_ptr(),MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8).desc;
 int tasks=tiles*(D/128);int blocks=grid>0?min(grid,tasks):tasks;
 MATE_MUSA_RUNTIME_CHECK(musaFuncSetAttribute(gate_up_swiglu7_fp8_moe,
  musaFuncAttributeMaxDynamicSharedMemorySize,sizeof(SharedStorage)));
 gate_up_swiglu7_fp8_moe<<<blocks,NT,sizeof(SharedStorage),get_stream(a.device())>>>(amap,bmap,
  static_cast<const int*>(offsets.data_ptr()),static_cast<const int*>(experts.data_ptr()),
  static_cast<const int*>(rows.data_ptr()),tiles,static_cast<const float*>(gs.data_ptr()),
  static_cast<const float*>(us.data_ptr()),static_cast<const float*>(mul.data_ptr()),static_cast<EA*>(out.data_ptr()));
 MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run,run);

std::tuple<int,int,int,int> resources() { return {BM,NT,MMA_THREADS,int(sizeof(SharedStorage))}; }
TVM_FFI_DLL_EXPORT_TYPED_FUNC(resources,resources);
