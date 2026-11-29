#include "tsgrad/ops.h"
#include "tsgrad/storage.h"
#include "cudahelpers.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tsgrad::cuda {
namespace {

constexpr int32_t THREADS = 256;
constexpr int32_t WARPS = THREADS / 32;
// exp2f(x * LOG2E) == expf(x). exp2f is the cheaper instruction.
constexpr float LOG2E = 1.4426950408889634f;

struct Online {
    float max; // largest logit, stored already multiplied by LOG2E
    float sum;
};

__device__ Online online_merge(Online a, Online b) {
    const bool a_empty = !(a.sum > 0.0f);
    const bool b_empty = !(b.sum > 0.0f);
    if (a_empty) return b;
    if (b_empty) return a;
    const float m = fmaxf(a.max, b.max);
    Online out;
    out.max = m;
    out.sum = a.sum * exp2f(a.max - m) + b.sum * exp2f(b.max - m);
    return out;
}

__device__ Online online_update(Online acc, float x) {
    return online_merge(acc, Online{x * LOG2E, 1.0f});
}

__device__ Online warp_online(Online value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Online other;
        other.max = __shfl_xor_sync(0xffffffff, value.max, offset);
        other.sum = __shfl_xor_sync(0xffffffff, value.sum, offset);
        value = online_merge(value, other);
    }
    return value;
}

__device__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}

// One barrier: each warp reduces in registers, then warp 0 combines the 8 results.
__device__ Online block_online(Online value) {
    __shared__ float red_max[WARPS];
    __shared__ float red_sum[WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = warp_online(value);
    if (lane == 0) {
        red_max[warp] = value.max;
        red_sum[warp] = value.sum;
    }
    __syncthreads();
    if (warp == 0) {
        Online part = lane < WARPS ? Online{red_max[lane], red_sum[lane]} : Online{-CUDART_INF_F, 0.0f};
        part = warp_online(part);
        if (lane == 0) {
            red_max[0] = part.max;
            red_sum[0] = part.sum;
        }
    }
    __syncthreads();
    return Online{red_max[0], red_sum[0]};
}

__device__ long long slice_offset(long long row, const Layout& layout, int32_t dim) {
    long long offset = 0;
    for (int32_t axis = layout.rank - 1; axis >= 0; axis--) {
        if (axis == dim) continue;
        const long long index = row % layout.shape[axis];
        row /= layout.shape[axis];
        offset += index * static_cast<long long>(layout.stride[axis]);
    }
    return offset;
}

__device__ long long flat_offset(long long row, const Layout& layout) {
    long long offset = 0;
    for (int32_t axis = layout.rank - 1; axis >= 0; axis--) {
        const long long index = row % layout.shape[axis];
        row /= layout.shape[axis];
        offset += index * static_cast<long long>(layout.stride[axis]);
    }
    return offset;
}

__device__ bool decode_target(float raw, int vocab, int* index) {
    if (!isfinite(raw)) return false;
    const float truncated = truncf(raw);
    if (truncated != raw || truncated < 0.0f || truncated >= static_cast<float>(vocab)) return false;
    *index = static_cast<int>(truncated);
    return true;
}

__device__ float softmax_term(float x, float max_scaled, float inv_sum) {
    return exp2f(fmaf(x, LOG2E, -max_scaled)) * inv_sum;
}

// Online max/sum in one pass, then optionally write the unscaled (softmax - one_hot)
// over the row. The same thread reads and writes each element, so the gradient may
// alias the logits. Class stride 1, vocab % 4 == 0, and a 16-byte aligned row use float4.
template <bool Vector, bool WriteGrad, bool WriteStats>
__global__ void cross_entropy_rows_kernel(
    float* nll, float* maximum_out, float* sum_out,
    float* logits, Layout logits_layout,
    const float* targets, Layout targets_layout,
    int vocab, int32_t max_stride, int32_t sum_stride
) {
    const long long row = blockIdx.x;
    const int tid = threadIdx.x;
    const int dim = logits_layout.rank - 1;
    float* row_ptr = logits + slice_offset(row, logits_layout, dim);
    const int stride = logits_layout.stride[dim];

    Online acc = {-CUDART_INF_F, 0.0f};
    if constexpr (Vector) {
        const float4* vec = reinterpret_cast<const float4*>(row_ptr);
        const int nvec = vocab >> 2;
        for (int i = tid; i < nvec; i += blockDim.x) {
            const float4 v = vec[i];
            acc = online_update(acc, v.x);
            acc = online_update(acc, v.y);
            acc = online_update(acc, v.z);
            acc = online_update(acc, v.w);
        }
    } else {
        for (int col = tid; col < vocab; col += blockDim.x)
            acc = online_update(acc, row_ptr[static_cast<long long>(col) * stride]);
    }
    const Online reduced = block_online(acc);

    __shared__ int shared_target;
    __shared__ int shared_valid;
    float gathered = 0.0f;
    if (tid == 0) {
        int target = 0;
        const int valid = decode_target(targets[flat_offset(row, targets_layout)], vocab, &target) ? 1 : 0;
        shared_target = target;
        shared_valid = valid;
        if (valid) gathered = row_ptr[static_cast<long long>(target) * stride];
    }
    // The load of the target logit has to finish before any in-place store.
    __syncthreads();
    const int target = shared_target;
    const int valid = shared_valid;
    const float max_scaled = reduced.max;
    const float inv_sum = 1.0f / reduced.sum;

    if constexpr (WriteGrad) {
        if constexpr (Vector) {
            float4* vec = reinterpret_cast<float4*>(row_ptr);
            const int nvec = vocab >> 2;
            for (int i = tid; i < nvec; i += blockDim.x) {
                const float4 v = vec[i];
                float4 g;
                if (valid) {
                    g.x = softmax_term(v.x, max_scaled, inv_sum);
                    g.y = softmax_term(v.y, max_scaled, inv_sum);
                    g.z = softmax_term(v.z, max_scaled, inv_sum);
                    g.w = softmax_term(v.w, max_scaled, inv_sum);
                    const int lane = target - (i << 2);
                    if (lane == 0) g.x -= 1.0f;
                    else if (lane == 1) g.y -= 1.0f;
                    else if (lane == 2) g.z -= 1.0f;
                    else if (lane == 3) g.w -= 1.0f;
                } else {
                    const float nan = nanf("");
                    g = make_float4(nan, nan, nan, nan);
                }
                vec[i] = g;
            }
        } else {
            for (int col = tid; col < vocab; col += blockDim.x) {
                float grad = nanf("");
                if (valid) {
                    const float x = row_ptr[static_cast<long long>(col) * stride];
                    grad = softmax_term(x, max_scaled, inv_sum);
                    if (col == target) grad -= 1.0f;
                }
                row_ptr[static_cast<long long>(col) * stride] = grad;
            }
        }
    }

    if (tid == 0) {
        float loss = nanf("");
        if (valid) loss = reduced.max / LOG2E + logf(reduced.sum) - gathered;
        nll[row] = loss;
        if constexpr (WriteStats) {
            maximum_out[row * max_stride] = reduced.max / LOG2E;
            sum_out[row * sum_stride] = reduced.sum;
        }
    }
}

__global__ void cross_entropy_mean_kernel(float* out, const float* nll, long long rows) {
    __shared__ float warp_sums[WARPS];
    float local = 0.0f;
    for (long long row = threadIdx.x; row < rows; row += blockDim.x)
        local += nll[row];
    local = warp_sum(local);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();
    if (warp == 0) {
        float value = lane < WARPS ? warp_sums[lane] : 0.0f;
        value = warp_sum(value);
        if (lane == 0) out[0] = value / static_cast<float>(rows);
    }
}

template <bool Vector>
__global__ void cross_entropy_backward_kernel(
    float* grad_logits, Layout grad_layout,
    const float* logits, Layout logits_layout,
    const float* targets, Layout targets_layout,
    const float* maximum_in, const float* sum_in, const float* grad_out,
    int vocab, long long rows, int32_t max_stride, int32_t sum_stride
) {
    const long long row = blockIdx.x;
    const int tid = threadIdx.x;
    const int dim = logits_layout.rank - 1;
    const float* row_ptr = logits + slice_offset(row, logits_layout, dim);
    float* grad_ptr = grad_logits + slice_offset(row, grad_layout, dim);
    const int stride = logits_layout.stride[dim];
    const int grad_stride = grad_layout.stride[dim];
    const float scale = grad_out[0] / static_cast<float>(rows);
    const float max_scaled = maximum_in[row * max_stride] * LOG2E;
    const float inv = scale / sum_in[row * sum_stride];

    __shared__ int shared_target;
    __shared__ int shared_valid;
    if (tid == 0) {
        int target = 0;
        shared_valid = decode_target(targets[flat_offset(row, targets_layout)], vocab, &target) ? 1 : 0;
        shared_target = target;
    }
    __syncthreads();
    const int target = shared_target;
    const int valid = shared_valid;

    if constexpr (Vector) {
        const float4* src = reinterpret_cast<const float4*>(row_ptr);
        float4* dst = reinterpret_cast<float4*>(grad_ptr);
        const int nvec = vocab >> 2;
        for (int i = tid; i < nvec; i += blockDim.x) {
            const float4 v = src[i];
            float4 g;
            if (valid) {
                g.x = softmax_term(v.x, max_scaled, inv);
                g.y = softmax_term(v.y, max_scaled, inv);
                g.z = softmax_term(v.z, max_scaled, inv);
                g.w = softmax_term(v.w, max_scaled, inv);
                const int lane = target - (i << 2);
                if (lane == 0) g.x -= scale;
                else if (lane == 1) g.y -= scale;
                else if (lane == 2) g.z -= scale;
                else if (lane == 3) g.w -= scale;
            } else {
                const float nan = nanf("");
                g = make_float4(nan, nan, nan, nan);
            }
            dst[i] = g;
        }
    } else {
        for (int col = tid; col < vocab; col += blockDim.x) {
            float grad = nanf("");
            if (valid) {
                const float x = row_ptr[static_cast<long long>(col) * stride];
                grad = softmax_term(x, max_scaled, inv);
                if (col == target) grad -= scale;
            }
            grad_ptr[static_cast<long long>(col) * grad_stride] = grad;
        }
    }
}

void require_rank(const View& view, const char* name) {
    if (view.rank > 16)
        throw std::runtime_error(
            std::string("CUDA crossEntropy supports ranks up to 16, received ")
            + name + ".rank: " + std::to_string(view.rank));
}

long long row_count(const View& logits) {
    const long long vocab = logits.shape[logits.rank - 1];
    if (vocab <= 0)
        throw std::runtime_error("crossEntropy requires a non-empty class dimension");
    const long long rows = prod(logits.shape, logits.rank) / vocab;
    if (rows > static_cast<long long>(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("crossEntropy row count exceeds a CUDA grid dimension");
    return rows;
}

// 50304 is divisible by 4, so a contiguous row stays 16-byte aligned when the base is.
bool vector4_rows(const View& view) {
    const int32_t dim = view.rank - 1;
    if (view.stride[dim] != 1) return false;
    if ((view.shape[dim] & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(view.data) & 0xf) != 0) return false;
    for (int32_t axis = 0; axis < dim; axis++) {
        if ((view.stride[axis] & 3) != 0) return false;
    }
    return true;
}

} // namespace

void cross_entropy(
    const View& out, const View& logits, const View& targets,
    const View& maximum, const View& sum_exp
) {
    require_rank(logits, "logits");
    require_rank(targets, "targets");
    const long long rows = row_count(logits);
    const int vocab = static_cast<int>(logits.shape[logits.rank - 1]);
    const bool vector = vector4_rows(logits);
    tsgrad::Storage nll(static_cast<size_t>(rows), false, 0.0f);
    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    const Layout logits_layout = layout_from(logits);
    const Layout targets_layout = layout_from(targets);
    if (vector) {
        cross_entropy_rows_kernel<true, false, true><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), maximum.data, sum_exp.data, logits.data, logits_layout,
            targets.data, targets_layout, vocab, maximum.stride[0], sum_exp.stride[0]);
    } else {
        cross_entropy_rows_kernel<false, false, true><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), maximum.data, sum_exp.data, logits.data, logits_layout,
            targets.data, targets_layout, vocab, maximum.stride[0], sum_exp.stride[0]);
    }
    cross_entropy_mean_kernel<<<1, THREADS, 0, stream>>>(out.data, nll.data(), rows);
    ctx.checkLastError();
}

void cross_entropy_fused(const View& out, const View& logits, const View& targets, bool write_grad) {
    require_rank(logits, "logits");
    require_rank(targets, "targets");
    const long long rows = row_count(logits);
    const int vocab = static_cast<int>(logits.shape[logits.rank - 1]);
    const bool vector = vector4_rows(logits);
    tsgrad::Storage nll(static_cast<size_t>(rows), false, 0.0f);
    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    const Layout logits_layout = layout_from(logits);
    const Layout targets_layout = layout_from(targets);
    if (vector && write_grad) {
        cross_entropy_rows_kernel<true, true, false><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), nullptr, nullptr, logits.data, logits_layout,
            targets.data, targets_layout, vocab, 0, 0);
    } else if (vector) {
        cross_entropy_rows_kernel<true, false, false><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), nullptr, nullptr, logits.data, logits_layout,
            targets.data, targets_layout, vocab, 0, 0);
    } else if (write_grad) {
        cross_entropy_rows_kernel<false, true, false><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), nullptr, nullptr, logits.data, logits_layout,
            targets.data, targets_layout, vocab, 0, 0);
    } else {
        cross_entropy_rows_kernel<false, false, false><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            nll.data(), nullptr, nullptr, logits.data, logits_layout,
            targets.data, targets_layout, vocab, 0, 0);
    }
    cross_entropy_mean_kernel<<<1, THREADS, 0, stream>>>(out.data, nll.data(), rows);
    ctx.checkLastError();
}

void cross_entropy_backward(
    const View& grad_logits, const View& grad_out, const View& logits, const View& targets,
    const View& maximum, const View& sum_exp
) {
    require_rank(logits, "logits");
    require_rank(targets, "targets");
    require_rank(grad_logits, "grad_logits");
    const long long rows = row_count(logits);
    const int vocab = static_cast<int>(logits.shape[logits.rank - 1]);
    const bool vector = vector4_rows(logits) && vector4_rows(grad_logits);
    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    if (vector) {
        cross_entropy_backward_kernel<true><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            grad_logits.data, layout_from(grad_logits),
            logits.data, layout_from(logits),
            targets.data, layout_from(targets),
            maximum.data, sum_exp.data, grad_out.data,
            vocab, rows, maximum.stride[0], sum_exp.stride[0]);
    } else {
        cross_entropy_backward_kernel<false><<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
            grad_logits.data, layout_from(grad_logits),
            logits.data, layout_from(logits),
            targets.data, layout_from(targets),
            maximum.data, sum_exp.data, grad_out.data,
            vocab, rows, maximum.stride[0], sum_exp.stride[0]);
    }
    ctx.checkLastError();
}

} // namespace tsgrad::cuda
