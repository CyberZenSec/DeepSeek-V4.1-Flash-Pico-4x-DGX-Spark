// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include <cstdio>
#include <cstdlib>
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y + row * D, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// One warp per row.
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (warp >= M) return;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, const int* sess,
                                                          const int* rows, float prune_tau, int prune_min_k, int core_only) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    if (lane < k0) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    if (multi) router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, k0, kp, id, w);
    else router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's rows: router_topk's
    const bool do_prune = (prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi);
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * (tot / ksum) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
}

// Multi-CTA OEA router for wide steps (M > 32): 1 warp per row across all SMs, bit-identical to k_router_topk_oea.
__device__ uint32_t g_oea_cmask[16];

__global__ void k_oea_zero() {
  if (threadIdx.x < 16) g_oea_cmask[threadIdx.x] = 0u;
}

__global__ void __launch_bounds__(128) k_oea_pass1(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, float route_scale, int k0, const int* sess,
                                                   const int* rows) {
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  if (!multi) return;
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  int id;
  float w;
  router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  if (lane < k0) atomicOr(&g_oea_cmask[id >> 5], 1u << (id & 31));
}

__global__ void __launch_bounds__(128) k_oea_pass2(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                   float route_scale, int k0, int kp, const int* sess,
                                                   const int* rows, float prune_tau, int prune_min_k, int core_only) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 16) cmask[tid] = g_oea_cmask[tid];
  __syncthreads();
  pdl_launch_dependents();
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r >= M) return;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  int id;
  float w;
  if (multi) router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, k0, kp, id, w);
  else router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  const bool do_prune = (prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi);
  if (do_prune) {
    float allw[kTopK];
    int allid[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      allw[k] = __shfl_sync(0xffffffffu, w, k);
      allid[k] = __shfl_sync(0xffffffffu, id, k);
    }
    if (lane < kTopK) {
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) tot += allw[k];
      const float thresh = prune_tau * tot;
      float ksum = 0.f;
      bool keep_me = false;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        int rkj = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
        const int ek = allid[k];
        const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
        bool kp_k = true;
        if (core_only >= 2 && multi) {
          kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
        } else if (core_only == 1 && multi) {
          kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
        } else {
          kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
        }
        if (kp_k) ksum += allw[k];
        if (k == lane) keep_me = kp_k;
      }
      if (keep_me) {
        idx[r * kTopK + lane] = id;
        wts[r * kTopK + lane] = ksum > 0.f ? w * (tot / ksum) : w;
      } else {
        idx[r * kTopK + lane] = -1;
        wts[r * kTopK + lane] = 0.f;
      }
    }
  } else {
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 24) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  struct Wp {
    float tau;
    int min_k;
    int core_only;
  };
  static const Wp wp = [] {
    float t = 0.f;
    int mk = kTopK, co = 0;
    if (const char* e = std::getenv("DSGB10_MOE_PRUNE_WIDE")) {
      std::sscanf(e, "%f,%d,%d", &t, &mk, &co);
      if (mk < 1) mk = 1;
      if (mk > kTopK) mk = kTopK;
    }
    return Wp{t, mk, co};
  }();
  if (M > 32) {
    const dim3 grid((M + 3) / 4);
    k_oea_zero<<<1, 32, 0, st>>>();
    k_oea_pass1<<<grid, 128, 0, st>>>(logits, bias, E, M, route_scale, k0, sess, rows);
    launch_pdl(k_oea_pass2, grid, dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp,
               sess, rows, wp.tau, wp.min_k, wp.core_only);
    CUDA_CHECK(cudaGetLastError());
  } else {
    launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp,
               sess, rows, wp.tau, wp.min_k, wp.core_only);
  }
}

// Wave 8A: 1-read 320-thread RMSNorm for D=5120 (caches 2x uint4 = 16 bf16/thread in registers, halving x DRAM reads).
__global__ void __launch_bounds__(320) k_rmsnorm_5120(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                      uint8_t* __restrict__ qs) {
  __shared__ float ws[10];
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const __nv_bfloat16* xr = x + row * 5120;
  const uint4 v0 = *reinterpret_cast<const uint4*>(xr + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(xr + 8 * (tid + 320));
  float ss = 0.f;
  auto acc8 = [&](const uint4& v) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  acc8(v0);
  acc8(v1);
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += ws[i];
    ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];
  auto emit8 = [&](const uint4& v, int c) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * c);
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
      y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
    }
    if (yb) {
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]);
      o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]);
      o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(yb + row * 5120 + 8 * c) = o;
    }
    if (q) {
      float amax = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      uint2 qv = make_uint2(0, 0);
#pragma unroll
      for (int j = 0; j < 8; ++j) (j < 4 ? qv.x : qv.y) |= quant_e4m3(y[j], e) << (8 * (j & 3));
      *reinterpret_cast<uint2*>(q + row * 5120 + 8 * c) = qv;
      if ((tid & 3) == 0 && qs) qs[row * 160 + (c >> 2)] = (uint8_t)e;
    }
  };
  emit8(v0, tid);
  emit8(v1, tid + 320);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  if (D == 5120 && threads == 0) {
    launch_pdl(k_rmsnorm_5120, dim3(M), dim3(320), 0, st, true, x, w, eps, y, q, s);
    return;
  }
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st) {
  if (E > 512) die("router_topk: E=%d", E);
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
}

}  // namespace dsk
