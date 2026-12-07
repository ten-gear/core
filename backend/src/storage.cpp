#include "tengear/storage.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if TENGEAR_HAS_CUDA
#include "tengear/ops.h"
#include <cuda_runtime.h>
#endif

namespace tengear {
namespace {

#if TENGEAR_HAS_CUDA
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}
#endif

// Round to 512B, then to 4 steps per power of two (<= 25% waste).
size_t round_bytes(size_t bytes) {
    if (bytes <= 512) return 512;
    size_t p = 1;
    while ((p << 1) <= bytes) p <<= 1;          // highest power of two <= bytes
    size_t step = std::max<size_t>(p / 4, 512);
    return (bytes + step - 1) / step * step;
}

struct BlockPool {
    bool alive = true;
#if TENGEAR_HAS_CUDA
    std::map<size_t, std::vector<float*>> device;   // capacity -> free blocks
#else
    std::map<size_t, std::vector<std::vector<float>>> host;
#endif

    ~BlockPool();
};

BlockPool& pool() {
    static BlockPool instance;
    return instance;
}

void flush_cache() {
    BlockPool& blocks = pool();
#if TENGEAR_HAS_CUDA
    for (auto& entry : blocks.device) {
        for (float* ptr : entry.second) {
            if (ptr != nullptr) cudaFree(ptr);
        }
    }
    blocks.device.clear();
#else
    blocks.host.clear();
#endif
}

BlockPool::~BlockPool() {
    alive = false;
    flush_cache();
}

// Smallest cached block that can hold `capacity` bytes. `capacity` comes in
// as the request and goes out as the block's real size. A block more than
// twice the request stays cached for a larger tensor.
#if TENGEAR_HAS_CUDA
float* take_device(size_t& capacity) {
    BlockPool& blocks = pool();
    if (!blocks.alive) return nullptr;
    auto it = blocks.device.lower_bound(capacity);
    while (it != blocks.device.end() && it->second.empty()) ++it;
    if (it == blocks.device.end() || it->first > capacity * 2) return nullptr;
    const size_t found = it->first;
    float* ptr = it->second.back();
    it->second.pop_back();
    if (it->second.empty()) blocks.device.erase(it);
    capacity = found;
    return ptr;
}

void give_device(float* ptr, size_t bytes) {
    if (ptr == nullptr) return;
    BlockPool& blocks = pool();
    if (!blocks.alive) {
        cudaFree(ptr);
        return;
    }
    blocks.device[bytes].push_back(ptr);
}

void write_device(float* device, size_t numel, float fill) {
    const size_t bytes = numel * sizeof(float);
    cuda::Context& ctx = cuda::Context::get();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.getStream());
    if (fill == 0.0F) {
        check_cuda(cudaMemsetAsync(device, 0, bytes, stream), "cudaMemsetAsync");
    } else {
        cuda::fill(device, numel, fill);
    }
}
#else
std::vector<float> take_host(size_t& capacity) {
    BlockPool& blocks = pool();
    if (!blocks.alive) return {};
    auto it = blocks.host.lower_bound(capacity);
    while (it != blocks.host.end() && it->second.empty()) ++it;
    if (it == blocks.host.end() || it->first > capacity * 2) return {};
    const size_t found = it->first;
    std::vector<float> values = std::move(it->second.back());
    it->second.pop_back();
    if (it->second.empty()) blocks.host.erase(it);
    capacity = found;
    return values;
}

void give_host(std::vector<float>&& values, size_t capacity) {
    if (capacity == 0) return;
    BlockPool& blocks = pool();
    if (!blocks.alive) return;
    blocks.host[capacity].push_back(std::move(values));
}
#endif

} // namespace

Storage::Storage(size_t numel, bool initialize, float fill)
    : numel_(numel)
#if TENGEAR_HAS_CUDA
    , device_(nullptr)
#endif
{
#if TENGEAR_HAS_CUDA
    if (numel_ == 0) return;

    const size_t want = round_bytes(numel_ * sizeof(float));
    capacity_ = want;
    device_ = take_device(capacity_);               // may bump capacity_ to a larger block
    if (device_ == nullptr) {
        capacity_ = want;
        cudaError_t err = cudaMalloc(&device_, capacity_);
        if (err == cudaErrorMemoryAllocation) {     // OOM: drop cache and retry
            cudaGetLastError();                     // clear sticky error
            cuda::Context::get().synchronize();
            flush_cache();
            err = cudaMalloc(&device_, capacity_);
        }
        check_cuda(err, "cudaMalloc");
    }
    if (initialize) {
        try {
            write_device(device_, numel_, fill);
        } catch (...) {
            cudaFree(device_);
            device_ = nullptr;
            throw;
        }
    }
#else
    if (numel_ == 0) return;

    const size_t want = round_bytes(numel_ * sizeof(float));
    capacity_ = want;
    host_ = take_host(capacity_);
    // size() stays the logical length so fill and copies ignore the spare capacity.
    if (host_.capacity() < capacity_ / sizeof(float)) {
        host_ = {};
        capacity_ = want;
        const size_t floats = want / sizeof(float);
        try {
            host_.reserve(floats);
        } catch (const std::bad_alloc&) {
            flush_cache();
            host_.reserve(floats);
        }
    }
    host_.resize(numel_);
    if (initialize) std::fill(host_.begin(), host_.end(), fill);
#endif
}

Storage::~Storage() {
#if TENGEAR_HAS_CUDA
    if (device_ == nullptr) return;
    float* ptr = device_;
    device_ = nullptr;
    give_device(ptr, capacity_);
#else
    if (capacity_ != 0) give_host(std::move(host_), capacity_);
#endif
}

float* Storage::data() {
#if TENGEAR_HAS_CUDA
    return device_;
#else
    return host_.empty() ? nullptr : host_.data();
#endif
}

void Storage::fill(float value) {
    if (numel_ == 0) return;
#if TENGEAR_HAS_CUDA
    if (device_ == nullptr) throw std::runtime_error("fill on released storage");
    write_device(device_, numel_, value);
#else
    if (host_.size() != numel_) throw std::runtime_error("fill on released storage");
    std::fill(host_.begin(), host_.end(), value);
#endif
}

void Storage::copy_to_host(float* dst) const {
    if (numel_ == 0) return;
#if TENGEAR_HAS_CUDA
    if (device_ == nullptr) throw std::runtime_error("copyToHost on released storage");
    cuda::Context::get().synchronize();
    check_cuda(cudaMemcpy(dst, device_, numel_ * sizeof(float), cudaMemcpyDeviceToHost), "copyToHost");
#else
    if (host_.size() != numel_) throw std::runtime_error("copyToHost on released storage");
    std::memcpy(dst, host_.data(), numel_ * sizeof(float));
#endif
}

void Storage::copy_from_host(const float* src) {
    if (numel_ == 0) return;
#if TENGEAR_HAS_CUDA
    if (device_ == nullptr) throw std::runtime_error("copyFromHost on released storage");
    cuda::Context& ctx = cuda::Context::get();
    check_cuda(cudaMemcpyAsync(device_, src, numel_ * sizeof(float), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(ctx.getStream())), "copyFromHost");
    // The N-API call only borrows the JavaScript Float32Array. Waiting here
    // gives copyFromHost snapshot semantics and keeps the host pointer valid
    // until CUDA has consumed it. Device-to-device operation chains remain
    // asynchronous; this is an explicit host/device boundary.
    ctx.synchronize();
#else
    if (host_.size() != numel_) throw std::runtime_error("copyFromHost on released storage");
    std::memcpy(host_.data(), src, numel_ * sizeof(float));
#endif
}

} // namespace tengear
