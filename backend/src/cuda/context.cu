#include "tengear/ops.h"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// One process-wide device, stream, cublas handle, and cublasLt handle.
// Launches queue on the stream and return. copyToHost and synchronize wait,
// because that is when a host read or an explicit flush must see finished work.
// The cublas handle is bound to that stream. cublasLt takes the stream per call.

namespace tengear::cuda {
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

}

Context::Context() : device_(0), stream_(nullptr), cublas_(nullptr), cublaslt_(nullptr) {
    check_cuda(cudaGetDevice(&device_), "cudaGetDevice");
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
    stream_ = stream;

    cublasHandle_t handle = nullptr;
    const cublasStatus_t created = cublasCreate(&handle);
    if (created != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(stream);
        stream_ = nullptr;
        check_cublas(created, "cublasCreate");
    }
    cublas_ = handle;

    cublasLtHandle_t light = nullptr;
    const cublasStatus_t light_created = cublasLtCreate(&light);
    if (light_created != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(handle);
        cudaStreamDestroy(stream);
        cublas_ = nullptr;
        stream_ = nullptr;
        check_cublas(light_created, "cublasLtCreate");
    }
    cublaslt_ = light;
    try {
        check_cublas(cublasSetStream(handle, stream), "cublasSetStream");
        check_cublas(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH), "cublasSetMathMode");
    } catch (...) {
        cublasLtDestroy(light);
        cublasDestroy(handle);
        cudaStreamDestroy(stream);
        cublaslt_ = nullptr;
        cublas_ = nullptr;
        stream_ = nullptr;
        throw;
    }
}

Context::~Context() {
    if (cublaslt_ != nullptr) {
        cublasLtDestroy(static_cast<cublasLtHandle_t>(cublaslt_));
    }
    if (cublas_ != nullptr) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_));
    }
    if (stream_ != nullptr) {
        cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    }
}

Context& Context::get() {
    static Context ctx;
    return ctx;
}

void* Context::getStream(){
    return stream_;
}

void* Context::getCublas(){
    return cublas_;
}

void* Context::getCublasLt(){
    return cublaslt_;
}

void Context::synchronize() {
    cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("cudaStreamSynchronize: ") + cudaGetErrorString(err));
    err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err));
}

void Context::checkLastError() {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA launch: ") + cudaGetErrorString(err));
}

int Context::device() const {
    return device_;
}

} // namespace tengear::cuda
