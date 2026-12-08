#include "tengear/ops.h"
#include "cudahelpers.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// tengear::cuda::matmul is the device side of tengear::matmul in src/cpu/matmul.cpp.
// addon.cc does not call this directly.
//
// Leading dimensions are a batch: out[..., M, N] = a[..., M, K] @ b[..., K, N].
// Strides still apply, because a permute() result shares its Storage and only
// changes stride.
//
// A uniform stride goes to cuBLAS. Every other layout uses matmul_kernel.
// matmul_bias adds a length-N vector on that product. A packed bias on a
// row-major output is applied by a TF32 cuBLASLt epilogue. Other layouts
// run matmul and then an in-place add.
//
// Sequence, same as elementwise.cu:
//   Context::get()
//   cublas or matmul_kernel on View::data
//   Context::checkLastError()

namespace tengear::cuda {

__global__ void matmul_kernel(float* out, int32_t out_stride_m, int32_t out_stride_n,
    const float* a, int32_t a_stride_m, int32_t a_stride_k,
    const float* b, int32_t b_stride_k, int32_t b_stride_n,
    int32_t M, int32_t N, int32_t K) {
    int32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || column >= N) return;

    int32_t a_pos = row * a_stride_m;
    int32_t b_pos = column * b_stride_n;
    float cur = 0;

    for (long long j = 0; j < K; j++){
        cur += a[a_pos] * b[b_pos];
        a_pos += a_stride_k;
        b_pos += b_stride_k;
    }

    out[row * out_stride_m + column * out_stride_n] = cur;
}

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t err, const char* what) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(err));
    }
}

long long checked_mul(long long a, long long b) {
    if (b < 0) throw std::runtime_error("Cannot take product, negative dimension in shape");
    if (a == 0 || b == 0) return 0;
    if (a > 0) {
        if (a > LLONG_MAX / b) throw std::runtime_error("Overflow, shape must be less than int 64 max");
    } else if (a < LLONG_MIN / b) {
        throw std::runtime_error("Overflow, shape must be less than int 64 max");
    }
    return a * b;
}

long long checked_add(long long a, long long b) {
    if (b < 0 || a > LLONG_MAX - b) throw std::runtime_error("Overflow, shape must be less than int 64 max");
    return a + b;
}

long long abs_stride(int32_t stride) {
    return stride < 0 ? -static_cast<long long>(stride) : static_cast<long long>(stride);
}

long long abs_step(long long step) {
    return step < 0 ? -step : step;
}

void check_nonnegative(const View& v) {
    for (int32_t i = 0; i < v.rank; i++)
        if (v.shape[i] < 0)
            throw std::runtime_error("Cannot take product, negative dimension in shape");
}

void throw_incompatible(const View& a, const View& b) {
    std::span<const int32_t> aview{a.shape, static_cast<size_t>(a.rank)};
    std::span<const int32_t> bview{b.shape, static_cast<size_t>(b.rank)};
    throw std::runtime_error(std::format("Incompatible shapes for matrix mul, a: {}, b: {}", shapeText(aview), shapeText(bview)));
}

void throw_incompatible(const View& out, const View& a, const View& b) {
    std::span<const int32_t> oview{out.shape, static_cast<size_t>(out.rank)};
    std::span<const int32_t> aview{a.shape, static_cast<size_t>(a.rank)};
    std::span<const int32_t> bview{b.shape, static_cast<size_t>(b.rank)};
    throw std::runtime_error(std::format("Incompatible shapes for matrix mul, out: {}, a: {}, b: {}", shapeText(oview), shapeText(aview), shapeText(bview)));
}

bool out_matches(const View& out, const View& a, int32_t n) {
    if (out.rank != a.rank) return false;
    for (int32_t i = 0; i < a.rank - 2; i++)
        if (out.shape[i] != a.shape[i]) return false;
    return out.shape[a.rank - 2] == a.shape[a.rank - 2] && out.shape[a.rank - 1] == n;
}

int batch_count(const int32_t* shape, int32_t rank) {
    long long acc = 1;
    for (int32_t i = 0; i < rank - 2; i++)
        acc = checked_mul(acc, shape[i]);
    if (acc > static_cast<long long>(INT_MAX))
        throw std::runtime_error("Overflow, batch count must fit in int");
    return static_cast<int>(acc);
}

// Leading dims, last index fastest. step is the distance between consecutive batches.
bool batch_stride(const int32_t* shape, const int32_t* stride, int32_t rank, long long& step) {
    step = 0;
    long long inner = 1;
    bool found = false;
    for (int32_t i = rank - 3; i >= 0; i--) {
        if (shape[i] == 1) continue;
        if (!found) {
            step = stride[i];
            found = true;
        } else if (static_cast<long long>(stride[i]) != checked_mul(step, inner)) {
            return false;
        }
        inner = checked_mul(inner, shape[i]);
    }
    return true;
}

// Logical (rows, cols) at i * stride_row + j * stride_col.
// OP_T is row-major. OP_N is column-major. A length-1 axis does not use its stride.
bool gemm_layout(int32_t rows, int32_t cols, int32_t stride_row, int32_t stride_col, cublasOperation_t& trans, int& ld) {
    if ((stride_col == 1 || cols <= 1) && stride_row >= cols) {
        trans = CUBLAS_OP_T;
        ld = stride_row;
        return true;
    }
    if ((stride_row == 1 || rows <= 1) && stride_col >= rows) {
        trans = CUBLAS_OP_N;
        ld = stride_col;
        return true;
    }
    return false;
}

cublasOperation_t flip_op(cublasOperation_t op) {
    return op == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N;
}

bool gap_less_than(long long lo, long long hi, long long span) {
    if (lo >= 0 || hi < 0) return hi - lo < span;
    return hi - span < lo;
}

long long output_span(int32_t m, int32_t n, int32_t stride_row, int32_t stride_col) {
    long long span = 1;
    span = checked_add(span, checked_mul(static_cast<long long>(m - 1), abs_stride(stride_row)));
    span = checked_add(span, checked_mul(static_cast<long long>(n - 1), abs_stride(stride_col)));
    return span;
}

void check_output_disjoint(const View& out, int32_t m, int32_t n, int batch) {
    if (batch <= 1) return;

    const int32_t rank = out.rank;
    const long long span = output_span(m, n, out.stride[rank - 2], out.stride[rank - 1]);
    long long step = 0;
    if (batch_stride(out.shape, out.stride, rank, step)) {
        if (abs_step(step) < span)
            throw std::runtime_error("Overlapping output batches for matrix mul");
        return;
    }

    std::vector<long long> offsets(static_cast<size_t>(batch));
    int32_t index[16];
    const int32_t batch_rank = rank - 2;
    for (long long ordinal = 0; ordinal < batch; ordinal++) {
        position_to_index(ordinal, out.shape, index, batch_rank);
        offsets[static_cast<size_t>(ordinal)] = index_to_position(index, out.stride, batch_rank);
    }
    std::sort(offsets.begin(), offsets.end());
    for (size_t i = 1; i < offsets.size(); i++) {
        if (gap_less_than(offsets[i - 1], offsets[i], span))
            throw std::runtime_error("Overlapping output batches for matrix mul");
    }
}

void launch_matmul(const View& out, const View& a, const View& b, int32_t m, int32_t n, int32_t k, int batch, cudaStream_t stream) {
    dim3 threads(32, 8);
    dim3 blocks((n + threads.x - 1) / threads.x, (m + threads.y - 1) / threads.y);
    const int32_t rank = a.rank;

    if (rank == 2) {
        matmul_kernel<<<blocks, threads, 0, stream>>>(
            out.data, out.stride[0], out.stride[1],
            a.data, a.stride[0], a.stride[1],
            b.data, b.stride[0], b.stride[1],
            m, n, k
        );
        return;
    }

    int32_t index[16];
    const int32_t batch_rank = rank - 2;
    for (long long ordinal = 0; ordinal < batch; ordinal++) {
        position_to_index(ordinal, a.shape, index, batch_rank);
        const long long a_off = index_to_position(index, a.stride, batch_rank);
        const long long b_off = index_to_position(index, b.stride, batch_rank);
        const long long out_off = index_to_position(index, out.stride, batch_rank);
        matmul_kernel<<<blocks, threads, 0, stream>>>(
            out.data + out_off, out.stride[rank - 2], out.stride[rank - 1],
            a.data + a_off, a.stride[rank - 2], a.stride[rank - 1],
            b.data + b_off, b.stride[rank - 2], b.stride[rank - 1],
            m, n, k
        );
    }
}

void gemm(cublasHandle_t handle, cublasOperation_t trans_a, cublasOperation_t trans_b, cublasOperation_t trans_c,
    int32_t m, int32_t n, int32_t k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const float alpha = 1;
    const float beta = 0;
    if (trans_c == CUBLAS_OP_N) {
        check_cublas(cublasSgemm(
            handle, trans_a, trans_b, m, n, k,
            &alpha, a, lda, b, ldb,
            &beta, c, ldc
        ), "cublasSgemm");
        return;
    }

    check_cublas(cublasSgemm(
        handle, flip_op(trans_b), flip_op(trans_a), n, m, k,
        &alpha, b, ldb, a, lda,
        &beta, c, ldc
    ), "cublasSgemm");
}

void gemm_batched(cublasHandle_t handle, cublasOperation_t trans_a, cublasOperation_t trans_b, cublasOperation_t trans_c,
    int32_t m, int32_t n, int32_t k,
    const float* a, int lda, long long stride_a,
    const float* b, int ldb, long long stride_b,
    float* c, int ldc, long long stride_c, int batch) {
    const float alpha = 1;
    const float beta = 0;
    if (trans_c == CUBLAS_OP_N) {
        check_cublas(cublasSgemmStridedBatched(
            handle, trans_a, trans_b, m, n, k,
            &alpha, a, lda, stride_a,
            b, ldb, stride_b,
            &beta, c, ldc, stride_c,
            batch
        ), "cublasSgemmStridedBatched");
        return;
    }

    check_cublas(cublasSgemmStridedBatched(
        handle, flip_op(trans_b), flip_op(trans_a), n, m, k,
        &alpha, b, ldb, stride_b,
        a, lda, stride_a,
        &beta, c, ldc, stride_c,
        batch
    ), "cublasSgemmStridedBatched");
}

// cuBLASLt bias is a packed vector with one entry per row of D, broadcast
// across columns. gemm() already stores a row-major [M, N] result by running
// the column-major problem (N, M, K) with the operands swapped. Those rows
// are the N features, so the epilogue adds bias[N] to every token row.
//
// cublasSgemm ignores cublasSetMathMode, which is why the plain product stays
// on the SIMT kernel. This call asks for tensor cores directly.
struct BiasGemmKey {
    int32_t rows;
    int32_t cols;
    int32_t k;
    int32_t trans_a;
    int32_t trans_b;
    int32_t lda;
    int32_t ldb;
    int32_t ldc;
    uint32_t align_a;
    uint32_t align_b;
    uint32_t align_c;
    uint32_t align_bias;
};

struct BiasGemmAlgo {
    BiasGemmKey key;
    cublasLtMatmulAlgo_t algo;
    size_t workspace;
};

bool same_bias_key(const BiasGemmKey& x, const BiasGemmKey& y) {
    return x.rows == y.rows && x.cols == y.cols && x.k == y.k
        && x.trans_a == y.trans_a && x.trans_b == y.trans_b
        && x.lda == y.lda && x.ldb == y.ldb && x.ldc == y.ldc
        && x.align_a == y.align_a && x.align_b == y.align_b
        && x.align_c == y.align_c && x.align_bias == y.align_bias;
}

uint32_t pointer_align(const void* pointer) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pointer) & 255u);
}

struct LtGuard {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;

    LtGuard() = default;
    LtGuard(const LtGuard&) = delete;
    LtGuard& operator=(const LtGuard&) = delete;

    ~LtGuard() {
        if (d != nullptr) cublasLtMatrixLayoutDestroy(d);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (a != nullptr) cublasLtMatrixLayoutDestroy(a);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
    }
};

cublasLtMatmulPreference_t bias_preference() {
    static cublasLtMatmulPreference_t pref = nullptr;
    if (pref != nullptr) return pref;
    cublasLtMatmulPreference_t created = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&created), "cublasLtMatmulPreferenceCreate");
    const uint64_t bytes = 32ull << 20;
    const cublasStatus_t set = cublasLtMatmulPreferenceSetAttribute(
        created, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
    if (set != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(created);
        check_cublas(set, "cublasLtMatmulPreferenceSetAttribute");
    }
    pref = created;
    return pref;
}

void* bias_workspace(size_t bytes, cudaStream_t stream) {
    struct Buffer {
        void* data = nullptr;
        size_t bytes = 0;
    };
    static Buffer buffer;
    if (bytes == 0) return nullptr;
    if (buffer.bytes >= bytes) return buffer.data;

    if (buffer.data != nullptr) {
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        cudaError_t freed = cudaFree(buffer.data);
        buffer.data = nullptr;
        buffer.bytes = 0;
        check_cuda(freed, "cudaFree");
    }
    void* allocated = nullptr;
    check_cuda(cudaMalloc(&allocated, bytes), "cudaMalloc");
    buffer.data = allocated;
    buffer.bytes = bytes;
    return buffer.data;
}

void set_matmul_attr(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr, const void* value, size_t bytes) {
    check_cublas(cublasLtMatmulDescSetAttribute(desc, attr, value, bytes), "cublasLtMatmulDescSetAttribute");
}

// Returns false when no TF32 bias algorithm exists for this problem.
// The caller then runs the plain GEMM and an in-place add.
bool gemm_bias_lt(cublasOperation_t trans_a, cublasOperation_t trans_b, cublasOperation_t trans_c,
    int32_t m, int32_t n, int32_t k, const float* a, int lda, const float* b, int ldb, float* c, int ldc,
    const float* bias) {
    if (trans_c != CUBLAS_OP_T) return false;

    const cublasOperation_t op_a = flip_op(trans_b);
    const cublasOperation_t op_b = flip_op(trans_a);
    const int32_t rows = n;
    const int32_t cols = m;
    const BiasGemmKey key{
        rows, cols, k,
        static_cast<int32_t>(op_a), static_cast<int32_t>(op_b),
        ldb, lda, ldc,
        pointer_align(b), pointer_align(a), pointer_align(c), pointer_align(bias),
    };

    static std::vector<BiasGemmAlgo> cache;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
    bool found_cached = false;
    for (const BiasGemmAlgo& entry : cache) {
        if (same_bias_key(entry.key, key)) {
            algo = entry.algo;
            workspace_bytes = entry.workspace;
            found_cached = true;
            break;
        }
    }

    LtGuard guard;
    check_cublas(cublasLtMatmulDescCreate(&guard.op, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F), "cublasLtMatmulDescCreate");
    const int32_t trans_a_value = static_cast<int32_t>(op_a);
    const int32_t trans_b_value = static_cast<int32_t>(op_b);
    const uint32_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const int32_t bias_type = CUDA_R_32F;
    const void* bias_pointer = bias;
    set_matmul_attr(guard.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a_value, sizeof(trans_a_value));
    set_matmul_attr(guard.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b_value, sizeof(trans_b_value));
    set_matmul_attr(guard.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    set_matmul_attr(guard.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type));
    set_matmul_attr(guard.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_pointer, sizeof(bias_pointer));

    const uint64_t a_rows = op_a == CUBLAS_OP_N ? static_cast<uint64_t>(rows) : static_cast<uint64_t>(k);
    const uint64_t a_cols = op_a == CUBLAS_OP_N ? static_cast<uint64_t>(k) : static_cast<uint64_t>(rows);
    const uint64_t b_rows = op_b == CUBLAS_OP_N ? static_cast<uint64_t>(k) : static_cast<uint64_t>(cols);
    const uint64_t b_cols = op_b == CUBLAS_OP_N ? static_cast<uint64_t>(cols) : static_cast<uint64_t>(k);
    check_cublas(cublasLtMatrixLayoutCreate(&guard.a, CUDA_R_32F, a_rows, a_cols, ldb), "cublasLtMatrixLayoutCreate");
    check_cublas(cublasLtMatrixLayoutCreate(&guard.b, CUDA_R_32F, b_rows, b_cols, lda), "cublasLtMatrixLayoutCreate");
    check_cublas(cublasLtMatrixLayoutCreate(&guard.c, CUDA_R_32F, rows, cols, ldc), "cublasLtMatrixLayoutCreate");
    check_cublas(cublasLtMatrixLayoutCreate(&guard.d, CUDA_R_32F, rows, cols, ldc), "cublasLtMatrixLayoutCreate");

    if (!found_cached) {
        // Results are fastest-first under CUBLAS_COMPUTE_32F_FAST_TF32, so the
        // first hit is a TF32 tensor-core kernel when that is the quick choice.
        cublasLtMatmulHeuristicResult_t heuristic{};
        int found = 0;
        const cublasStatus_t queried = cublasLtMatmulAlgoGetHeuristic(
            static_cast<cublasLtHandle_t>(Context::get().getCublasLt()),
            guard.op, guard.a, guard.b, guard.c, guard.d,
            bias_preference(), 1, &heuristic, &found
        );
        if (queried != CUBLAS_STATUS_SUCCESS || found < 1 || heuristic.state != CUBLAS_STATUS_SUCCESS)
            return false;
        algo = heuristic.algo;
        workspace_bytes = heuristic.workspaceSize;
        cache.push_back(BiasGemmAlgo{key, algo, workspace_bytes});
    }

    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    void* workspace = bias_workspace(workspace_bytes, stream);
    const float alpha = 1;
    const float beta = 0;
    check_cublas(cublasLtMatmul(
        static_cast<cublasLtHandle_t>(ctx.getCublasLt()),
        guard.op, &alpha,
        b, guard.a,
        a, guard.b,
        &beta,
        c, guard.c,
        c, guard.d,
        &algo, workspace, workspace_bytes, stream
    ), "cublasLtMatmul");
    return true;
}

} // namespace

void matmul(const View& out, const View& a, const View& b) {
    if (out.rank > 16 || a.rank > 16 || b.rank > 16)
        throw std::runtime_error(std::format("CUDA matmul received exceptionally large shape: {}", std::max(std::max(out.rank, a.rank), b.rank)));

    if (!shapes_can_be_mul(a.shape, b.shape, a.rank, b.rank))
        throw_incompatible(a, b);

    check_nonnegative(a);
    check_nonnegative(b);
    check_nonnegative(out);

    const int32_t rank = a.rank;
    const int32_t m = a.shape[rank - 2];
    const int32_t k = a.shape[rank - 1];
    const int32_t n = b.shape[rank - 1];
    if (!out_matches(out, a, n))
        throw_incompatible(out, a, b);

    const int batch = batch_count(a.shape, rank);
    if (m == 0 || n == 0 || batch == 0) return;

    Context& ctx = Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());

    if (k == 0) {
        const long long numel = checked_mul(checked_mul(static_cast<long long>(batch), m), n);
        if (numel > static_cast<long long>(SIZE_MAX / sizeof(float)))
            throw std::runtime_error("Overflow, shape must be less than int 64 max");
        if (is_contiguous(out)) {
            check_cuda(cudaMemsetAsync(out.data, 0, static_cast<size_t>(numel) * sizeof(float), stream), "cudaMemsetAsync");
        } else {
            launch_matmul(out, a, b, m, n, k, batch, stream);
        }
        ctx.checkLastError();
        return;
    }

    cublasOperation_t trans_a = CUBLAS_OP_N;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    cublasOperation_t trans_c = CUBLAS_OP_N;
    int lda = 0, ldb = 0, ldc = 0;
    const bool a_ok = gemm_layout(m, k, a.stride[rank - 2], a.stride[rank - 1], trans_a, lda);
    const bool b_ok = gemm_layout(k, n, b.stride[rank - 2], b.stride[rank - 1], trans_b, ldb);
    const bool c_ok = gemm_layout(m, n, out.stride[rank - 2], out.stride[rank - 1], trans_c, ldc);

    long long stride_a = 0, stride_b = 0, stride_c = 0;
    bool strides_ok = true;
    if (batch > 1) {
        strides_ok = batch_stride(a.shape, a.stride, rank, stride_a)
            && batch_stride(b.shape, b.stride, rank, stride_b)
            && batch_stride(out.shape, out.stride, rank, stride_c);
        // cublasSgemmStridedBatched expects forward-moving batches here.
        // Zero/negative batch strides are still valid views, but the custom
        // stride-aware kernel is the safe implementation for those layouts.
        strides_ok = strides_ok && stride_a > 0 && stride_b > 0 && stride_c > 0;
    }

    if (a_ok && b_ok && c_ok && strides_ok) {
        if (batch > 1) {
            const long long cols = trans_c == CUBLAS_OP_T ? m : n;
            const long long footprint = checked_mul(ldc, cols);
            if (abs_step(stride_c) < footprint)
                throw std::runtime_error("Overlapping output batches for matrix mul");
        }

        cublasHandle_t handle = static_cast<cublasHandle_t>(ctx.getCublas());
        if (batch == 1) {
            gemm(handle, trans_a, trans_b, trans_c, m, n, k, a.data, lda, b.data, ldb, out.data, ldc);
        } else {
            gemm_batched(
                handle, trans_a, trans_b, trans_c, m, n, k,
                a.data, lda, stride_a,
                b.data, ldb, stride_b,
                out.data, ldc, stride_c, batch
            );
        }
        ctx.checkLastError();
        return;
    }

    check_output_disjoint(out, m, n, batch);
    launch_matmul(out, a, b, m, n, k, batch, stream);
    ctx.checkLastError();
}

void matmul_bias(const View& out, const View& a, const View& b, const View& bias) {
    if (out.rank > 16 || a.rank > 16 || b.rank > 16 || bias.rank > 16)
        throw std::runtime_error(std::format("CUDA matmul received exceptionally large shape: {}", std::max(std::max(out.rank, a.rank), std::max(b.rank, bias.rank))));

    if (!shapes_can_be_mul(a.shape, b.shape, a.rank, b.rank))
        throw_incompatible(a, b);

    check_nonnegative(a);
    check_nonnegative(b);
    check_nonnegative(out);
    check_nonnegative(bias);

    const int32_t rank = a.rank;
    const int32_t m = a.shape[rank - 2];
    const int32_t k = a.shape[rank - 1];
    const int32_t n = b.shape[rank - 1];
    if (!out_matches(out, a, n))
        throw_incompatible(out, a, b);
    if (bias.rank != 1 || bias.shape[0] != n)
        throw std::runtime_error("matmul bias must be a vector of length N");

    const int batch = batch_count(a.shape, rank);
    if (m == 0 || n == 0 || batch == 0) return;

    const bool packed = n <= 1 || bias.stride[0] == 1;
    if (k > 0 && batch == 1 && packed) {
        cublasOperation_t trans_a = CUBLAS_OP_N;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        cublasOperation_t trans_c = CUBLAS_OP_N;
        int lda = 0, ldb = 0, ldc = 0;
        const bool a_ok = gemm_layout(m, k, a.stride[rank - 2], a.stride[rank - 1], trans_a, lda);
        const bool b_ok = gemm_layout(k, n, b.stride[rank - 2], b.stride[rank - 1], trans_b, ldb);
        const bool c_ok = gemm_layout(m, n, out.stride[rank - 2], out.stride[rank - 1], trans_c, ldc);
        if (a_ok && b_ok && c_ok && trans_c == CUBLAS_OP_T) {
            if (gemm_bias_lt(trans_a, trans_b, trans_c, m, n, k, a.data, lda, b.data, ldb, out.data, ldc, bias.data)) {
                Context::get().checkLastError();
                return;
            }
        }
    }

    tengear::cuda::matmul(out, a, b);
    tengear::cuda::zip_add(out, out, bias);
}

} // namespace tengear::cuda
