// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
#include "strata/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp per token; 512 experts = 16 values per lane (as the native router)
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights) {
    const float* lg = logits + (size_t) blockIdx.x * 512;
    int32_t* id = ids + (size_t) blockIdx.x * 10;
    float* w = weights + (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float p[16], s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { p[i] = lg[lane + 32 * i]; mx = fmaxf(mx, p[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);      // the selection score
        p[i] = expf(p[i] - mx);                            // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        // a fully degenerate token row (every s NaN or -inf: garbage logits) leaves be at the sentinel on every
        // lane: be >> 5 would index far past s[16], and writing the sentinel into ids kills the request on the
        // host's range check.
        if (be < 512 && (be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
        sel_n += (be < 512);
    }
    // Commit ids and weights together, only when every rank found a real candidate and the picked mass is
    // finite-positive.  Otherwise - a fully degenerate row, or a partially degenerate one where the prior can
    // rank only k < 10 entries - the whole row keeps the router's own top-10 and its weights: a token the prior
    // cannot rank in full is unrouted by it, which is exactly what "prior not applied" means.  Committing a
    // partial selection per rank instead would mix prior ids and router ids in one row (possibly duplicating an
    // expert) while the weights were renormalised over the picked subset only - trailing native picks would keep
    // their ids but lose their weight to 0, and a single surviving score would take weight 1.0.
    if (lane < 10 && sel_n == 10 && isfinite(sel_sum) && sel_sum > 0.0f) {
        id[lane] = sel_id;
        w[lane] = sel_p / sel_sum;
    }
}

template <int NE, int KU>
__global__ void route_prior_k_tpl(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights,
                                  int backbone, float fringe_tau) {
    static_assert(NE % 32 == 0 && KU <= 32, "experts in whole warps");
    constexpr int V = NE / 32;
    const float* lg = logits + (size_t) blockIdx.x * NE;
    int32_t* id = ids + (size_t) blockIdx.x * KU;
    float* w = weights + (size_t) blockIdx.x * KU;
    const int lane = threadIdx.x;
    float raw[V], p[V], s[V];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) { raw[i] = lg[lane + 32 * i]; mx = fmaxf(mx, raw[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int e = lane + 32 * i;
        s[i] = raw[i] + (res[e] >= 0 ? lambda : 0.0f);
        p[i] = expf(raw[i] - mx);
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    for (int rank = 0; rank < KU; ++rank) {
        const bool is_backbone = (rank < backbone);
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const float sc = is_backbone ? raw[i] : s[i];
            if (sc > best) { best = sc; be = lane + 32 * i; bp = p[i]; }
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        if (be < NE && (be & 31) == lane) {
            raw[be >> 5] = -FLT_MAX;
            s[be >> 5] = -FLT_MAX;
        }
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;
        sel_n += (be < NE);
    }
    if (sel_n == KU && isfinite(sel_sum) && sel_sum > 0.0f) {
        float w_val = (lane < KU) ? (sel_p / sel_sum) : 0.0f;
        // Tier 3 (精简边缘): drop weak non-resident fringe ranks (>= backbone) and fold into id[0] with w=0
        if (fringe_tau > 0.0f) {
            const int id0 = __shfl_sync(0xffffffffu, sel_id, 0);
            const bool drop = (lane >= backbone && lane < KU && sel_id < NE && res[sel_id] < 0 && w_val < fringe_tau);
            if (drop) {
                sel_id = id0;
                w_val = 0.0f;
            }
            const float kept_sum = wsum(w_val);
            if (kept_sum > 0.0f && lane < KU) w_val /= kept_sum;
        }
        if (lane < KU) {
            id[lane] = sel_id;
            w[lane] = w_val;
        }
    }
}

}  // namespace

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                             int n_tok, void* stream) {
    if (n_tok <= 0) return;
    route_prior_k<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
}

void route_prior_topk(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                      int n_expert, int k, int n_tok, void* stream, int backbone, float fringe_tau) {
    if (n_tok <= 0) return;
    if (n_expert == 512 && k == 10) {
        route_prior_k<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
    } else if (n_expert == 256 && k == 8) {
        route_prior_k_tpl<256, 8><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    } else if (n_expert == 256 && k == 6) {
        route_prior_k_tpl<256, 6><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    } else if (n_expert == 224 && k == 8) {
        route_prior_k_tpl<224, 8><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    } else if (n_expert == 224 && k == 6) {
        route_prior_k_tpl<224, 6><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    } else if (n_expert == 192 && k == 8) {
        route_prior_k_tpl<192, 8><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    } else if (n_expert == 192 && k == 6) {
        route_prior_k_tpl<192, 6><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, backbone, fringe_tau);
    }
}

}  // namespace strata::kernels
