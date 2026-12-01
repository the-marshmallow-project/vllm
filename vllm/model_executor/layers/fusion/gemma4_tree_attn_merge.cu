// SPDX-License-Identifier: Apache-2.0
// Vectorized SM100+ CUDA kernel for exact tree-masked tail attention +
// sliding-window left boundary + FP32 LSE merge (shared-prefix multi-branch scoring).
//
// Each warp handles one (token t, q_head) pair using 128-bit vectorized loads,
// hardware FP8x2->FP16x2 conversion, zero integer div/mod in loops, contiguous
// [0, u_shared) + [branch_start[t], t] ranges (zero skipped branches), and
// 4-way batched online softmax to hide L2 latency and cut rescaling 4x.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_fp8x4(uint32_t w, float out[4], float scale) {
    const uint16_t lo = static_cast<uint16_t>(w & 0xffffu);
    const uint16_t hi = static_cast<uint16_t>(w >> 16);
    const __half2_raw h0_raw = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    const __half2_raw h1_raw = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0_raw));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1_raw));
    out[0] = f0.x * scale;
    out[1] = f0.y * scale;
    out[2] = f1.x * scale;
    out[3] = f1.y * scale;
}

template <int P>
__device__ __forceinline__ void load_bf16_vec(const __nv_bfloat16* ptr, float out[P]) {
    static_assert(P == 8 || P == 16);
    const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
    const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[i]));
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
    if constexpr (P == 16) {
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const uint32_t r1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[i]));
            out[8 + 2 * i] = f.x;
            out[8 + 2 * i + 1] = f.y;
        }
    }
}

template <int P>
__device__ __forceinline__ void load_fp8_vec(const uint8_t* ptr, float out[P], float scale) {
    static_assert(P == 8 || P == 16);
    if constexpr (P == 8) {
        const uint2 v = *reinterpret_cast<const uint2*>(ptr);
        unpack_fp8x4(v.x, &out[0], scale);
        unpack_fp8x4(v.y, &out[4], scale);
    } else {
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        unpack_fp8x4(v.x, &out[0], scale);
        unpack_fp8x4(v.y, &out[4], scale);
        unpack_fp8x4(v.z, &out[8], scale);
        unpack_fp8x4(v.w, &out[12], scale);
    }
}

template <int P>
__device__ __forceinline__ void store_bf16_vec(__nv_bfloat16* ptr, const float in[P], float inv_l) {
    static_assert(P == 8 || P == 16);
    __nv_bfloat162 a0 = __floats2bfloat162_rn(in[0] * inv_l, in[1] * inv_l);
    __nv_bfloat162 a1 = __floats2bfloat162_rn(in[2] * inv_l, in[3] * inv_l);
    __nv_bfloat162 a2 = __floats2bfloat162_rn(in[4] * inv_l, in[5] * inv_l);
    __nv_bfloat162 a3 = __floats2bfloat162_rn(in[6] * inv_l, in[7] * inv_l);
    *reinterpret_cast<uint4*>(ptr) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1),
        *reinterpret_cast<const uint32_t*>(&a2), *reinterpret_cast<const uint32_t*>(&a3));
    if constexpr (P == 16) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(in[8] * inv_l, in[9] * inv_l);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(in[10] * inv_l, in[11] * inv_l);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(in[12] * inv_l, in[13] * inv_l);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(in[14] * inv_l, in[15] * inv_l);
        *reinterpret_cast<uint4*>(ptr + 8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
    }
}

template <int P>
__device__ __forceinline__ float dot_fp8_tail(
    const float q_reg[P],
    const uint8_t* k_ptr,
    float k_scale) {
    float k_vec[P];
    load_fp8_vec<P>(k_ptr, k_vec, k_scale);
    float d = 0.0f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        d += q_reg[p] * k_vec[p];
    }
    return warp_reduce_sum(d);
}

template <int P, int HEAD_DIM>
__device__ __forceinline__ void attend_tail_range(
    const float q_reg[P],
    const uint8_t* k_tail_head,
    const uint8_t* v_tail_head,
    int64_t tok_stride,
    int k_start,
    int k_end,
    float k_scale,
    float v_scale,
    float& m_val,
    float& l_val,
    float acc[P]) {
    int k = k_start;
    // 4-way batched online softmax over contiguous FP8 tail range.
    for (; k + 3 < k_end; k += 4) {
        const float s0 = dot_fp8_tail<P>(q_reg, k_tail_head + static_cast<int64_t>(k) * tok_stride, k_scale);
        const float s1 = dot_fp8_tail<P>(q_reg, k_tail_head + static_cast<int64_t>(k + 1) * tok_stride, k_scale);
        const float s2 = dot_fp8_tail<P>(q_reg, k_tail_head + static_cast<int64_t>(k + 2) * tok_stride, k_scale);
        const float s3 = dot_fp8_tail<P>(q_reg, k_tail_head + static_cast<int64_t>(k + 3) * tok_stride, k_scale);

        const float m01 = fmaxf(s0, s1);
        const float m23 = fmaxf(s2, s3);
        const float new_m = fmaxf(m_val, fmaxf(m01, m23));
        const float alpha = __expf(m_val - new_m);
        const float b0 = __expf(s0 - new_m);
        const float b1 = __expf(s1 - new_m);
        const float b2 = __expf(s2 - new_m);
        const float b3 = __expf(s3 - new_m);
        l_val = l_val * alpha + b0 + b1 + b2 + b3;
        m_val = new_m;

        float v0[P], v1[P], v2[P], v3[P];
        load_fp8_vec<P>(v_tail_head + static_cast<int64_t>(k) * tok_stride, v0, v_scale);
        load_fp8_vec<P>(v_tail_head + static_cast<int64_t>(k + 1) * tok_stride, v1, v_scale);
        load_fp8_vec<P>(v_tail_head + static_cast<int64_t>(k + 2) * tok_stride, v2, v_scale);
        load_fp8_vec<P>(v_tail_head + static_cast<int64_t>(k + 3) * tok_stride, v3, v_scale);
#pragma unroll
        for (int p = 0; p < P; ++p) {
            acc[p] = acc[p] * alpha + b0 * v0[p] + b1 * v1[p] + b2 * v2[p] + b3 * v3[p];
        }
    }
    for (; k < k_end; ++k) {
        const float score = dot_fp8_tail<P>(q_reg, k_tail_head + static_cast<int64_t>(k) * tok_stride, k_scale);
        const float new_m = fmaxf(m_val, score);
        const float alpha = __expf(m_val - new_m);
        const float beta = __expf(score - new_m);
        l_val = l_val * alpha + beta;
        m_val = new_m;
        float v_vec[P];
        load_fp8_vec<P>(v_tail_head + static_cast<int64_t>(k) * tok_stride, v_vec, v_scale);
#pragma unroll
        for (int p = 0; p < P; ++p) {
            acc[p] = acc[p] * alpha + beta * v_vec[p];
        }
    }
}

template <int HEAD_DIM, bool Q_IS_FP8>
__global__ void gemma4_tree_attn_merge_kernel(
    const void* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_tail,
    const uint8_t* __restrict__ v_tail,
    const __nv_bfloat16* __restrict__ o_prefix,
    const float* __restrict__ lse_prefix,
    const int32_t* __restrict__ branch_start,
    const int32_t* __restrict__ pos_in_tree,
    const uint8_t* __restrict__ kv_cache_ptr,
    const int32_t* __restrict__ left_page_ids,
    __nv_bfloat16* __restrict__ out_ptr,
    int t_tree,
    int u_shared,
    int tail_start_pos,
    int num_q_heads,
    int num_kv_heads,
    int num_left_tokens,
    int left_start_pos,
    int window_size,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float sm_scale,
    float q_scale,
    float k_scale,
    float v_scale) {
    constexpr int P = HEAD_DIM / 32;  // 8 for D=256, 16 for D=512
    const int lane = static_cast<int>(threadIdx.x);
    const int q_head = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y)
                     + static_cast<int>(threadIdx.y);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= t_tree || q_head >= num_q_heads) {
        return;
    }

    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int col_base = lane * P;
    const int64_t q_off = (static_cast<int64_t>(t) * num_q_heads + q_head) * HEAD_DIM + col_base;

    float q_reg[P];
    if constexpr (Q_IS_FP8) {
        load_fp8_vec<P>(reinterpret_cast<const uint8_t*>(q_ptr) + q_off, q_reg, sm_scale * q_scale);
    } else {
        load_bf16_vec<P>(reinterpret_cast<const __nv_bfloat16*>(q_ptr) + q_off, q_reg);
#pragma unroll
        for (int p = 0; p < P; ++p) {
            q_reg[p] *= sm_scale;
        }
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        acc[p] = 0.0f;
    }
    if (o_prefix != nullptr && lse_prefix != nullptr) {
        const float lse_log2 = __ldg(lse_prefix + static_cast<int64_t>(t) * num_q_heads + q_head);
        if (isfinite(lse_log2) && lse_log2 > -1e20f) {
            m_val = lse_log2 * 0.6931471805599453f;
            l_val = 1.0f;
            load_bf16_vec<P>(o_prefix + q_off, acc);
        }
    }

    const int my_pos = __ldg(pos_in_tree + t);

    // Pass 1: Optional sliding-window left boundary tokens from paged FP8 KV cache.
    // Incremental page_i/page_off eliminates runtime integer div/mod in the inner loop.
    if (window_size > 0 && num_left_tokens > 0 && kv_cache_ptr != nullptr) {
        int j_start = my_pos - window_size + 1 - left_start_pos;
        if (j_start < 0) j_start = 0;
        int j_end = my_pos - left_start_pos + 1;
        if (j_end > num_left_tokens) j_end = num_left_tokens;
        if (j_start < j_end) {
            int page_i = j_start / block_size;
            int page_off = j_start - page_i * block_size;
            int page_idx = __ldg(left_page_ids + page_i);
            const int64_t head_base = static_cast<int64_t>(kv_head) * kv_stride_head + col_base;

            // Process 4 tokens at a time when they stay inside the same page.
            int j = j_start;
            while (j < j_end) {
                const uint8_t* page_ptr = kv_cache_ptr
                                        + static_cast<int64_t>(page_idx) * kv_stride_block
                                        + head_base;
                int run_end = j + (block_size - page_off);
                if (run_end > j_end) run_end = j_end;
                while (j + 3 < run_end) {
                    const uint8_t* p0 = page_ptr + static_cast<int64_t>(page_off) * kv_stride_tok;
                    const uint8_t* p1 = p0 + kv_stride_tok;
                    const uint8_t* p2 = p1 + kv_stride_tok;
                    const uint8_t* p3 = p2 + kv_stride_tok;
                    float k0[P], k1[P], k2[P], k3[P];
                    load_fp8_vec<P>(p0, k0, k_scale);
                    load_fp8_vec<P>(p1, k1, k_scale);
                    load_fp8_vec<P>(p2, k2, k_scale);
                    load_fp8_vec<P>(p3, k3, k_scale);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        d0 += q_reg[p] * k0[p];
                        d1 += q_reg[p] * k1[p];
                        d2 += q_reg[p] * k2[p];
                        d3 += q_reg[p] * k3[p];
                    }
                    const float s0 = warp_reduce_sum(d0);
                    const float s1 = warp_reduce_sum(d1);
                    const float s2 = warp_reduce_sum(d2);
                    const float s3 = warp_reduce_sum(d3);
                    const float new_m = fmaxf(m_val, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                    const float alpha = __expf(m_val - new_m);
                    const float b0 = __expf(s0 - new_m);
                    const float b1 = __expf(s1 - new_m);
                    const float b2 = __expf(s2 - new_m);
                    const float b3 = __expf(s3 - new_m);
                    l_val = l_val * alpha + b0 + b1 + b2 + b3;
                    m_val = new_m;

                    float v0[P], v1[P], v2[P], v3[P];
                    load_fp8_vec<P>(p0 + HEAD_DIM, v0, v_scale);
                    load_fp8_vec<P>(p1 + HEAD_DIM, v1, v_scale);
                    load_fp8_vec<P>(p2 + HEAD_DIM, v2, v_scale);
                    load_fp8_vec<P>(p3 + HEAD_DIM, v3, v_scale);
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        acc[p] = acc[p] * alpha + b0 * v0[p] + b1 * v1[p] + b2 * v2[p] + b3 * v3[p];
                    }
                    j += 4;
                    page_off += 4;
                }
                while (j < run_end) {
                    const uint8_t* p0 = page_ptr + static_cast<int64_t>(page_off) * kv_stride_tok;
                    float k0[P], v0[P];
                    load_fp8_vec<P>(p0, k0, k_scale);
                    float d0 = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        d0 += q_reg[p] * k0[p];
                    }
                    const float s0 = warp_reduce_sum(d0);
                    const float new_m = fmaxf(m_val, s0);
                    const float alpha = __expf(m_val - new_m);
                    const float b0 = __expf(s0 - new_m);
                    l_val = l_val * alpha + b0;
                    m_val = new_m;
                    load_fp8_vec<P>(p0 + HEAD_DIM, v0, v_scale);
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        acc[p] = acc[p] * alpha + b0 * v0[p];
                    }
                    ++j;
                    ++page_off;
                }
                if (j < j_end) {
                    page_off = 0;
                    page_idx = __ldg(left_page_ids + (++page_i));
                }
            }
        }
    }

    // Pass 2: Contiguous tree-masked tail ranges: [0, min(t+1, u_shared)) and [branch_start[t], t+1).
    const int64_t tok_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
    const int64_t head_col_off = static_cast<int64_t>(kv_head) * HEAD_DIM + col_base;
    const uint8_t* k_tail_head = k_tail + head_col_off;
    const uint8_t* v_tail_head = v_tail + head_col_off;

    // Range 2a: Shared uncached tail tokens [0, u_shared).
    const int shared_end = (t < u_shared) ? (t + 1) : u_shared;
    int shared_start = 0;
    if (window_size > 0) {
        const int w_start = my_pos - window_size + 1 - tail_start_pos;
        if (w_start > shared_start) shared_start = w_start;
    }
    if (shared_start < shared_end) {
        attend_tail_range<P, HEAD_DIM>(
            q_reg, k_tail_head, v_tail_head, tok_stride,
            shared_start, shared_end, k_scale, v_scale, m_val, l_val, acc);
    }

    // Range 2b: Own branch tokens [branch_start[t], t + 1) (only for branch tokens t >= u_shared).
    if (t >= u_shared) {
        int b_start = __ldg(branch_start + t);
        if (window_size > 0) {
            const int w_b = t - window_size + 1;
            if (w_b > b_start) b_start = w_b;
        }
        if (b_start <= t) {
            attend_tail_range<P, HEAD_DIM>(
                q_reg, k_tail_head, v_tail_head, tok_stride,
                b_start, t + 1, k_scale, v_scale, m_val, l_val, acc);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    store_bf16_vec<P>(out_ptr + q_off, acc, inv_l);
}

}  // namespace

extern "C" int launch_gemma4_tree_attn_merge(
    const void* q_ptr,
    int q_is_fp8,
    const void* k_tail,
    const void* v_tail,
    const void* o_prefix,
    const float* lse_prefix,
    const int32_t* branch_start,
    const int32_t* pos_in_tree,
    const void* kv_cache_ptr,
    const int32_t* left_page_ids,
    void* out_ptr,
    int t_tree,
    int u_shared,
    int tail_start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int num_left_tokens,
    int left_start_pos,
    int window_size,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float sm_scale,
    float q_scale,
    float k_scale,
    float v_scale,
    void* stream_ptr) {
    if (t_tree <= 0) {
        return 0;
    }
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int warps_y = (gqa == 2) ? 2 : 4;
    const dim3 block(32, static_cast<unsigned int>(warps_y), 1);
    const dim3 grid(static_cast<unsigned int>((num_q_heads + warps_y - 1) / warps_y),
                    static_cast<unsigned int>(t_tree),
                    1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (head_dim == 256) {
        if (q_is_fp8) {
            gemma4_tree_attn_merge_kernel<256, true><<<grid, block, 0, stream>>>(
                q_ptr,
                reinterpret_cast<const uint8_t*>(k_tail),
                reinterpret_cast<const uint8_t*>(v_tail),
                reinterpret_cast<const __nv_bfloat16*>(o_prefix),
                lse_prefix, branch_start, pos_in_tree,
                reinterpret_cast<const uint8_t*>(kv_cache_ptr),
                left_page_ids,
                reinterpret_cast<__nv_bfloat16*>(out_ptr),
                t_tree, u_shared, tail_start_pos, num_q_heads, num_kv_heads,
                num_left_tokens, left_start_pos, window_size, block_size,
                kv_stride_block, kv_stride_head, kv_stride_tok,
                sm_scale, q_scale, k_scale, v_scale);
        } else {
            gemma4_tree_attn_merge_kernel<256, false><<<grid, block, 0, stream>>>(
                q_ptr,
                reinterpret_cast<const uint8_t*>(k_tail),
                reinterpret_cast<const uint8_t*>(v_tail),
                reinterpret_cast<const __nv_bfloat16*>(o_prefix),
                lse_prefix, branch_start, pos_in_tree,
                reinterpret_cast<const uint8_t*>(kv_cache_ptr),
                left_page_ids,
                reinterpret_cast<__nv_bfloat16*>(out_ptr),
                t_tree, u_shared, tail_start_pos, num_q_heads, num_kv_heads,
                num_left_tokens, left_start_pos, window_size, block_size,
                kv_stride_block, kv_stride_head, kv_stride_tok,
                sm_scale, q_scale, k_scale, v_scale);
        }
        return 0;
    }
    if (head_dim == 512) {
        if (q_is_fp8) {
            gemma4_tree_attn_merge_kernel<512, true><<<grid, block, 0, stream>>>(
                q_ptr,
                reinterpret_cast<const uint8_t*>(k_tail),
                reinterpret_cast<const uint8_t*>(v_tail),
                reinterpret_cast<const __nv_bfloat16*>(o_prefix),
                lse_prefix, branch_start, pos_in_tree,
                reinterpret_cast<const uint8_t*>(kv_cache_ptr),
                left_page_ids,
                reinterpret_cast<__nv_bfloat16*>(out_ptr),
                t_tree, u_shared, tail_start_pos, num_q_heads, num_kv_heads,
                num_left_tokens, left_start_pos, window_size, block_size,
                kv_stride_block, kv_stride_head, kv_stride_tok,
                sm_scale, q_scale, k_scale, v_scale);
        } else {
            gemma4_tree_attn_merge_kernel<512, false><<<grid, block, 0, stream>>>(
                q_ptr,
                reinterpret_cast<const uint8_t*>(k_tail),
                reinterpret_cast<const uint8_t*>(v_tail),
                reinterpret_cast<const __nv_bfloat16*>(o_prefix),
                lse_prefix, branch_start, pos_in_tree,
                reinterpret_cast<const uint8_t*>(kv_cache_ptr),
                left_page_ids,
                reinterpret_cast<__nv_bfloat16*>(out_ptr),
                t_tree, u_shared, tail_start_pos, num_q_heads, num_kv_heads,
                num_left_tokens, left_start_pos, window_size, block_size,
                kv_stride_block, kv_stride_head, kv_stride_tok,
                sm_scale, q_scale, k_scale, v_scale);
        }
        return 0;
    }
    return -1;
}
