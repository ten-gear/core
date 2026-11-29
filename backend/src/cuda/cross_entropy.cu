#include "tsgrad/ops.h"
#include "tsgrad/storage.h"
#include "cudahelpers.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace tsgrad::cuda {
namespace {

constexpr int32_t THREADS = 256;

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

__device__ bool decode_target(float raw, long long vocab, long long* index) {
    if (!isfinite(raw)) return false;
    const float truncated = truncf(raw);
    if (truncated != raw || truncated < 0.0f || truncated >= static_cast<float>(vocab)) return false;
    *index = static_cast<long long>(truncated);
    return true;
}

__global__ void cross_entropy_rows_kernel(
    float* nll, float* maximum_out, float* sum_out,
    const float* logits, Layout logits_layout,
    const float* targets, Layout targets_layout,
    long long vocab, int32_t max_stride, int32_t sum_stride
) {
    const long long row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t dim = logits_layout.rank - 1;
    const long long input_base = slice_offset(row, logits_layout, dim);
    __shared__ float partial[THREADS];

    float local_max = -CUDART_INF_F;
    for (long long col = tid; col < vocab; col += blockDim.x)
        local_max = fmaxf(local_max, logits[input_base + col * logits_layout.stride[dim]]);
    partial[tid] = local_max;
    __syncthreads();
    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    const float maximum = partial[0];

    float local_sum = 0.0f;
    for (long long col = tid; col < vocab; col += blockDim.x)
        local_sum += expf(logits[input_base + col * logits_layout.stride[dim]] - maximum);
    partial[tid] = local_sum;
    __syncthreads();
    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {
        long long target = 0;
        const bool valid = decode_target(targets[flat_offset(row, targets_layout)], vocab, &target);
        float loss = nanf("");
        if (valid) {
            const float gathered = logits[input_base + target * logits_layout.stride[dim]];
            loss = maximum + logf(partial[0]) - gathered;
        }
        nll[row] = loss;
        maximum_out[row * max_stride] = maximum;
        sum_out[row * sum_stride] = partial[0];
    }
}

__global__ void cross_entropy_mean_kernel(float* out, const float* nll, long long rows) {
    __shared__ float partial[THREADS];
    float local = 0.0f;
    for (long long row = threadIdx.x; row < rows; row += blockDim.x)
        local += nll[row];
    partial[threadIdx.x] = local;
    __syncthreads();
    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = partial[0] / static_cast<float>(rows);
}

__global__ void cross_entropy_backward_kernel(
    float* grad_logits, Layout grad_layout,
    const float* logits, Layout logits_layout,
    const float* targets, Layout targets_layout,
    const float* maximum_in, const float* sum_in, const float* grad_out,
    long long vocab, long long rows, int32_t max_stride, int32_t sum_stride
) {
    const long long row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t dim = logits_layout.rank - 1;
    const long long input_base = slice_offset(row, logits_layout, dim);
    const long long grad_base = slice_offset(row, grad_layout, dim);
    const float scale = grad_out[0] / static_cast<float>(rows);
    const float maximum = maximum_in[row * max_stride];
    const float inverse = 1.0f / sum_in[row * sum_stride];
    long long target = 0;
    const bool valid = decode_target(targets[flat_offset(row, targets_layout)], vocab, &target);

    for (long long col = tid; col < vocab; col += blockDim.x) {
        float grad = scale * expf(logits[input_base + col * logits_layout.stride[dim]] - maximum) * inverse;
        if (valid && col == target) grad -= scale;
        if (!valid) grad = nanf("");
        grad_logits[grad_base + col * grad_layout.stride[dim]] = grad;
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
    const long long rows = prod(logits.shape, logits.rank) / vocab;
    if (rows > static_cast<long long>(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("crossEntropy row count exceeds a CUDA grid dimension");
    return rows;
}

} // namespace

void cross_entropy(
    const View& out, const View& logits, const View& targets,
    const View& maximum, const View& sum_exp
) {
    require_rank(logits, "logits");
    require_rank(targets, "targets");
    const long long rows = row_count(logits);
    const long long vocab = logits.shape[logits.rank - 1];
    tsgrad::Storage nll(static_cast<size_t>(rows), false, 0.0f);
    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    cross_entropy_rows_kernel<<<static_cast<uint32_t>(rows), THREADS, 0, stream>>>(
        nll.data(), maximum.data, sum_exp.data,
        logits.data, layout_from(logits),
        targets.data, layout_from(targets),
        vocab, maximum.stride[0], sum_exp.stride[0]);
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
    const long long vocab = logits.shape[logits.rank - 1];
    Context& ctx = Context::get();
    cross_entropy_backward_kernel<<<static_cast<uint32_t>(rows), THREADS, 0,
        static_cast<cudaStream_t>(ctx.getStream())>>>(
        grad_logits.data, layout_from(grad_logits),
        logits.data, layout_from(logits),
        targets.data, layout_from(targets),
        maximum.data, sum_exp.data, grad_out.data,
        vocab, rows, maximum.stride[0], sum_exp.stride[0]);
    ctx.checkLastError();
}

} // namespace tsgrad::cuda
