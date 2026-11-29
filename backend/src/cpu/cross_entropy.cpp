#include "tsgrad/ops.h"
#include "helpers.hpp"
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace tsgrad {
namespace {

struct CrossEntropyShape {
    long long rows;
    long long vocab;
    int32_t dim;
};

long long slice_offset(long long row, const View& view, int32_t dim) {
    long long offset = 0;
    for (int32_t axis = view.rank - 1; axis >= 0; axis--) {
        if (axis == dim) continue;
        const long long index = row % view.shape[axis];
        row /= view.shape[axis];
        offset += index * static_cast<long long>(view.stride[axis]);
    }
    return offset;
}

long long flat_offset(long long row, const View& view) {
    long long offset = 0;
    for (int32_t axis = view.rank - 1; axis >= 0; axis--) {
        const long long index = row % view.shape[axis];
        row /= view.shape[axis];
        offset += index * static_cast<long long>(view.stride[axis]);
    }
    return offset;
}

bool decode_target(float raw, long long vocab, long long* index) {
    if (!std::isfinite(raw)) return false;
    const float truncated = std::trunc(raw);
    if (truncated != raw || truncated < 0.0f) return false;
    if (truncated >= static_cast<float>(vocab)) return false;
    *index = static_cast<long long>(truncated);
    return true;
}

void require_scalar(const View& view, const char* operation, const char* name) {
    if (prod(view.shape, view.rank) != 1)
        throw std::runtime_error(std::format("{} expects {} to contain one element", operation, name));
}

CrossEntropyShape require_layout(
    const View& logits, const View& targets, const View& maximum, const View& sum_exp,
    const char* operation
) {
    if (logits.rank < 1)
        throw std::runtime_error(std::format("{} expects logits with rank at least 1", operation));
    const int32_t dim = logits.rank - 1;
    const long long vocab = logits.shape[dim];
    if (vocab <= 0)
        throw std::runtime_error(std::format("{} requires a non-empty class dimension", operation));
    if (targets.rank != dim)
        throw std::runtime_error(std::format(
            "{} targets must match the logits shape except the last dimension", operation));
    for (int32_t axis = 0; axis < targets.rank; axis++) {
        if (targets.shape[axis] != logits.shape[axis])
            throw std::runtime_error(std::format(
                "{} targets must match the logits shape except the last dimension", operation));
    }
    const long long rows = prod(logits.shape, logits.rank) / vocab;
    if (rows <= 0)
        throw std::runtime_error(std::format("{} requires at least one row", operation));
    if (maximum.rank != 1 || maximum.shape[0] != rows || sum_exp.rank != 1 || sum_exp.shape[0] != rows)
        throw std::runtime_error(std::format("{} expects max and sumExp with shape [{}]", operation, rows));
    return {rows, vocab, dim};
}

void validate_targets(const View& targets, long long rows, long long vocab) {
    for (long long row = 0; row < rows; row++) {
        long long index = 0;
        if (!decode_target(targets.data[flat_offset(row, targets)], vocab, &index))
            throw std::runtime_error("crossEntropy target is outside the class dimension");
    }
}

} // namespace

void cross_entropy(
    const View& out, const View& logits, const View& targets,
    const View& maximum, const View& sum_exp
) {
    const CrossEntropyShape shape = require_layout(logits, targets, maximum, sum_exp, "crossEntropy");
    require_scalar(out, "crossEntropy", "out");
    if constexpr (TSGRAD_HAS_CUDA) {
        tsgrad::cuda::cross_entropy(out, logits, targets, maximum, sum_exp);
        return;
    }

    validate_targets(targets, shape.rows, shape.vocab);
    const long long rows = shape.rows;
    const long long vocab = shape.vocab;
    const int32_t dim = shape.dim;
    float total = 0.0f;
    #pragma omp parallel for reduction(+:total) if (rows * vocab >= THRESHOLD)
    for (long long row = 0; row < rows; row++) {
        const long long base = slice_offset(row, logits, dim);
        long long index = 0;
        decode_target(targets.data[flat_offset(row, targets)], vocab, &index);
        float row_max = -std::numeric_limits<float>::infinity();
        for (long long col = 0; col < vocab; col++)
            row_max = std::max(row_max, logits.data[base + col * logits.stride[dim]]);
        float sum = 0.0f;
        for (long long col = 0; col < vocab; col++)
            sum += std::exp(logits.data[base + col * logits.stride[dim]] - row_max);
        maximum.data[row * maximum.stride[0]] = row_max;
        sum_exp.data[row * sum_exp.stride[0]] = sum;
        total += row_max + std::log(sum) - logits.data[base + index * logits.stride[dim]];
    }
    out.data[0] = total / static_cast<float>(rows);
}

void cross_entropy_fused(const View& out, const View& logits, const View& targets, bool write_grad) {
    if constexpr (TSGRAD_HAS_CUDA) {
        tsgrad::cuda::cross_entropy_fused(out, logits, targets, write_grad);
        return;
    }
    (void)out;
    (void)logits;
    (void)targets;
    (void)write_grad;
    throw std::runtime_error("crossEntropy fused forward is only available on CUDA");
}

void cross_entropy_backward(
    const View& grad_logits, const View& grad_out, const View& logits, const View& targets,
    const View& maximum, const View& sum_exp
) {
    const CrossEntropyShape shape = require_layout(
        logits, targets, maximum, sum_exp, "crossEntropyBackward");
    require_scalar(grad_out, "crossEntropyBackward", "gradOut");
    if (!shapesAreEqual(grad_logits.shape, logits.shape, grad_logits.rank, logits.rank))
        throw std::runtime_error("crossEntropyBackward gradient shape mismatch");
    if constexpr (TSGRAD_HAS_CUDA) {
        tsgrad::cuda::cross_entropy_backward(
            grad_logits, grad_out, logits, targets, maximum, sum_exp);
        return;
    }

    validate_targets(targets, shape.rows, shape.vocab);
    const long long rows = shape.rows;
    const long long vocab = shape.vocab;
    const int32_t dim = shape.dim;
    const float scale = grad_out.data[0] / static_cast<float>(rows);
    #pragma omp parallel for if (rows * vocab >= THRESHOLD)
    for (long long row = 0; row < rows; row++) {
        const long long base = slice_offset(row, logits, dim);
        const long long grad_base = slice_offset(row, grad_logits, dim);
        long long index = 0;
        decode_target(targets.data[flat_offset(row, targets)], vocab, &index);
        const float row_max = maximum.data[row * maximum.stride[0]];
        const float inverse = 1.0f / sum_exp.data[row * sum_exp.stride[0]];
        for (long long col = 0; col < vocab; col++) {
            const float probability = std::exp(logits.data[base + col * logits.stride[dim]] - row_max) * inverse;
            grad_logits.data[grad_base + col * grad_logits.stride[dim]] = scale * probability;
        }
        grad_logits.data[grad_base + index * grad_logits.stride[dim]] -= scale;
    }
}

} // namespace tsgrad
