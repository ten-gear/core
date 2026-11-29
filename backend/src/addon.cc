#include "tsgrad/ops.h"
#include "tsgrad/storage.h"

#include <napi.h>

#if TSGRAD_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

// Turns one JavaScript call into a tsgrad::View and calls the C++ function.
// Kernel math stays in the .cpp and .cu files.

namespace {

std::vector<int32_t> read_i32_array(Napi::Env env, const Napi::Value& value, const char* name) {
    if (!value.IsArray()) {
        throw Napi::TypeError::New(env, std::string(name) + " must be an array");
    }
    Napi::Array array = value.As<Napi::Array>();
    std::vector<int32_t> out(array.Length());
    for (uint32_t i = 0; i < array.Length(); i++) {
        Napi::Value element = array.Get(i);
        if (!element.IsNumber()) {
            throw Napi::TypeError::New(env, std::string(name) + " must contain numbers");
        }
        out[i] = element.As<Napi::Number>().Int32Value();
    }
    return out;
}

float* read_f32(Napi::Env env, const Napi::Value& value, const char* name) {
    if (!value.IsTypedArray() ||
        value.As<Napi::TypedArray>().TypedArrayType() != napi_float32_array) {
        throw Napi::TypeError::New(env, std::string(name) + " must be a Float32Array");
    }
    return value.As<Napi::Float32Array>().Data();
}

int32_t read_i32_value(Napi::Env env, const Napi::Value& element, const char* name) {
    if (!element.IsNumber()) {
        throw Napi::TypeError::New(env, std::string(name) + " must be a number");
    }
    return element.As<Napi::Number>().Int32Value();
}

class StorageWrap : public Napi::ObjectWrap<StorageWrap> {
public:
    static Napi::Object Init(Napi::Env env, Napi::Object exports);
    static tsgrad::Storage& require(Napi::Env env, const Napi::Value& value, const char* name);

    StorageWrap(const Napi::CallbackInfo& info);
    ~StorageWrap();
    std::shared_ptr<tsgrad::Storage> storage;

private:
    void account(Napi::Env env);
    void recycle(Napi::Env env);

    static Napi::FunctionReference constructor;
    static Napi::Value Alloc(const Napi::CallbackInfo& info);
    static Napi::Value Empty(const Napi::CallbackInfo& info);
    static Napi::Value Retain(const Napi::CallbackInfo& info);
    static Napi::Value Release(const Napi::CallbackInfo& info);
    static Napi::Value Fill(const Napi::CallbackInfo& info);
    static Napi::Value CopyToHost(const Napi::CallbackInfo& info);
    static Napi::Value CopyFromHost(const Napi::CallbackInfo& info);

    int owners = 0;
    bool accounted = false;
};

Napi::FunctionReference StorageWrap::constructor;

StorageWrap::StorageWrap(const Napi::CallbackInfo& info) : Napi::ObjectWrap<StorageWrap>(info) {}

StorageWrap::~StorageWrap() {
    recycle(Env());
}

void StorageWrap::account(Napi::Env env) {
    if (accounted || !storage) return;
    const int64_t bytes = static_cast<int64_t>(storage->numel()) * static_cast<int64_t>(sizeof(float));
    if (bytes == 0) return;
    Napi::MemoryManagement::AdjustExternalMemory(env, bytes);
    accounted = true;
}

void StorageWrap::recycle(Napi::Env env) {
    if (!storage) return;
    const int64_t bytes = static_cast<int64_t>(storage->numel()) * static_cast<int64_t>(sizeof(float));
    storage.reset();
    owners = 0;
    if (accounted && bytes > 0) {
        Napi::MemoryManagement::AdjustExternalMemory(env, -bytes);
        accounted = false;
    }
}

Napi::Value Synchronize(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
#if TSGRAD_HAS_CUDA
    try {
        tsgrad::cuda::Context::get().synchronize();
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
#endif
    return env.Undefined();
}

Napi::Value BackendInfo(const Napi::CallbackInfo& info) {
    Napi::Object result = Napi::Object::New(info.Env());
#if TSGRAD_HAS_CUDA
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    result.Set("kind", "cuda");
    result.Set("available", err == cudaSuccess && count > 0);
#else
    result.Set("kind", "cpu");
    result.Set("available", true);
#endif
    return result;
}

Napi::Object StorageWrap::Init(Napi::Env env, Napi::Object exports) {
    Napi::Function func = DefineClass(env, "NativeStorage", {});
    constructor = Napi::Persistent(func);
    constructor.SuppressDestruct();
    exports.Set("alloc", Napi::Function::New(env, &StorageWrap::Alloc));
    exports.Set("empty", Napi::Function::New(env, &StorageWrap::Empty));
    exports.Set("retain", Napi::Function::New(env, &StorageWrap::Retain));
    exports.Set("release", Napi::Function::New(env, &StorageWrap::Release));
    exports.Set("fill", Napi::Function::New(env, &StorageWrap::Fill));
    exports.Set("copyToHost", Napi::Function::New(env, &StorageWrap::CopyToHost));
    exports.Set("copyFromHost", Napi::Function::New(env, &StorageWrap::CopyFromHost));
    exports.Set("synchronize", Napi::Function::New(env, Synchronize));
    exports.Set("backendInfo", Napi::Function::New(env, BackendInfo));
    return exports;
}

tsgrad::Storage& StorageWrap::require(Napi::Env env, const Napi::Value& value, const char* name) {
    if (!value.IsObject() || !value.As<Napi::Object>().InstanceOf(constructor.Value())) {
        throw Napi::TypeError::New(env, std::string(name) + " must be a NativeStorage");
    }
    StorageWrap* wrap = Unwrap(value.As<Napi::Object>());
    if (wrap == nullptr || !wrap->storage) {
        throw Napi::Error::New(env, std::string(name) + " is empty");
    }
    return *wrap->storage;
}

Napi::Value StorageWrap::Alloc(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsNumber()) {
        throw Napi::TypeError::New(env, "alloc expects (numel, fill?)");
    }
    const double raw = info[0].As<Napi::Number>().DoubleValue();
    if (!(raw >= 0.0) || raw > static_cast<double>(SIZE_MAX)) {
        throw Napi::RangeError::New(env, "numel is out of range");
    }
    const size_t numel = static_cast<size_t>(raw);
    float fill = 0.0F;
    if (info.Length() >= 2 && !info[1].IsUndefined()) {
        if (!info[1].IsNumber()) {
            throw Napi::TypeError::New(env, "fill must be a number");
        }
        fill = info[1].As<Napi::Number>().FloatValue();
    }

    try {
        Napi::Object obj = constructor.New({});
        StorageWrap* wrap = Unwrap(obj);
        wrap->storage = std::make_shared<tsgrad::Storage>(numel, true, fill);
        wrap->owners = 1;
        wrap->account(env);
        return obj;
    } catch (const Napi::Error&) {
        throw;
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
}

Napi::Value StorageWrap::Empty(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 1 || !info[0].IsNumber()) {
        throw Napi::TypeError::New(env, "empty expects (numel)");
    }
    const double raw = info[0].As<Napi::Number>().DoubleValue();
    if (!(raw >= 0.0) || raw > static_cast<double>(SIZE_MAX)) {
        throw Napi::RangeError::New(env, "numel is out of range");
    }
    const size_t numel = static_cast<size_t>(raw);

    try {
        Napi::Object obj = constructor.New({});
        StorageWrap* wrap = Unwrap(obj);
        wrap->storage = std::make_shared<tsgrad::Storage>(numel, false, 0.0F);
        wrap->owners = 1;
        wrap->account(env);
        return obj;
    } catch (const Napi::Error&) {
        throw;
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
}

Napi::Value StorageWrap::Retain(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 1) {
        throw Napi::TypeError::New(env, "retain expects (storage)");
    }
    require(env, info[0], "storage");
    StorageWrap* wrap = Unwrap(info[0].As<Napi::Object>());
    wrap->owners++;
    return env.Undefined();
}

Napi::Value StorageWrap::Release(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 1) {
        throw Napi::TypeError::New(env, "release expects (storage)");
    }
    require(env, info[0], "storage");
    StorageWrap* wrap = Unwrap(info[0].As<Napi::Object>());
    if (wrap->owners <= 0) {
        throw Napi::Error::New(env, "release on a storage with no owners");
    }
    wrap->owners--;
    if (wrap->owners == 0) wrap->recycle(env);
    return env.Undefined();
}

Napi::Value StorageWrap::Fill(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 2 || !info[1].IsNumber()) {
        throw Napi::TypeError::New(env, "fill expects (storage, value)");
    }
    tsgrad::Storage& storage = require(env, info[0], "storage");
    try {
        storage.fill(info[1].As<Napi::Number>().FloatValue());
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
    return env.Undefined();
}

Napi::Value StorageWrap::CopyToHost(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 1) {
        throw Napi::TypeError::New(env, "copyToHost expects (storage)");
    }
    tsgrad::Storage& storage = require(env, info[0], "storage");
    Napi::Float32Array out = Napi::Float32Array::New(env, storage.numel());
    try {
        storage.copy_to_host(out.Data());
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
    return out;
}

Napi::Value StorageWrap::CopyFromHost(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 2) {
        throw Napi::TypeError::New(env, "copyFromHost expects (storage, values)");
    }
    tsgrad::Storage& storage = require(env, info[0], "storage");
    if (!info[1].IsTypedArray() ||
        info[1].As<Napi::TypedArray>().TypedArrayType() != napi_float32_array) {
        throw Napi::TypeError::New(env, "values must be a Float32Array");
    }
    Napi::Float32Array values = info[1].As<Napi::Float32Array>();
    if (values.ElementLength() != storage.numel()) {
        throw Napi::RangeError::New(env, "copyFromHost length does not match storage");
    }
    try {
        storage.copy_from_host(read_f32(env, values, "values"));
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
    return env.Undefined();
}

const int32_t* data_or_null(const std::vector<int32_t>& values) {
    return values.empty() ? nullptr : values.data();
}

tsgrad::View make_view(Napi::Env env, const Napi::Value& storage, const std::vector<int32_t>& shape, const std::vector<int32_t>& stride, const char* name) {
    return tsgrad::View{
        StorageWrap::require(env, storage, name).data(),
        data_or_null(shape),
        data_or_null(stride),
        static_cast<int32_t>(shape.size()),
    };
}

void check_rank(Napi::Env env, const std::vector<int32_t>& shape, const std::vector<int32_t>& stride, const char* name) {
    if (shape.size() != stride.size()) {
        throw Napi::TypeError::New(env, std::string(name) + " shape and stride must have the same length");
    }
}

using MapFn = void (*)(const tsgrad::View&, const tsgrad::View&);
using ZipFn = void (*)(const tsgrad::View&, const tsgrad::View&, const tsgrad::View&);
using ReduceFn = void (*)(const tsgrad::View&, const tsgrad::View&, int32_t);
using ConvFn = void (*)(const tsgrad::View&, const tsgrad::View&, const tsgrad::View&, bool);
using SoftmaxBackwardFn = void (*)(const tsgrad::View&, const tsgrad::View&, const tsgrad::View&, int32_t);
using RopeFn = void (*)(const tsgrad::View&, const tsgrad::View&, const tsgrad::View&, const tsgrad::View&, int32_t);

template <typename Fn>
void call_native(Napi::Env env, Fn&& fn) {
    try {
        fn();
    } catch (const Napi::Error&) {
        throw;
    } catch (const std::exception& ex) {
        throw Napi::Error::New(env, ex.what());
    }
}

Napi::Value bind_map(const Napi::CallbackInfo& info, MapFn fn) {
    Napi::Env env = info.Env();
    if (info.Length() != 6) {
        throw Napi::TypeError::New(env, "map expects (out, outShape, outStride, input, inShape, inStride)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[4], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[5], "inStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, in_shape, in_stride, "input");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View in = make_view(env, info[3], in_shape, in_stride, "input");
    call_native(env, [&](){ fn(out, in); });
    return env.Undefined();
}

Napi::Value bind_zip(const Napi::CallbackInfo& info, ZipFn fn) {
    Napi::Env env = info.Env();
    if (info.Length() != 9) {
        throw Napi::TypeError::New(env, "zip expects (out, outShape, outStride, a, aShape, aStride, b, bShape, bStride)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> a_shape = read_i32_array(env, info[4], "aShape");
    std::vector<int32_t> a_stride = read_i32_array(env, info[5], "aStride");
    std::vector<int32_t> b_shape = read_i32_array(env, info[7], "bShape");
    std::vector<int32_t> b_stride = read_i32_array(env, info[8], "bStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, a_shape, a_stride, "a");
    check_rank(env, b_shape, b_stride, "b");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View a = make_view(env, info[3], a_shape, a_stride, "a");
    tsgrad::View b = make_view(env, info[6], b_shape, b_stride, "b");
    call_native(env, [&](){ fn(out, a, b); });
    return env.Undefined();
}

Napi::Value bind_matmul(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 9 && info.Length() != 10) {
        throw Napi::TypeError::New(env, "matmul expects (out, outShape, outStride, a, aShape, aStride, b, bShape, bStride, alpha?)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> a_shape = read_i32_array(env, info[4], "aShape");
    std::vector<int32_t> a_stride = read_i32_array(env, info[5], "aStride");
    std::vector<int32_t> b_shape = read_i32_array(env, info[7], "bShape");
    std::vector<int32_t> b_stride = read_i32_array(env, info[8], "bStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, a_shape, a_stride, "a");
    check_rank(env, b_shape, b_stride, "b");
    float alpha = 1.0f;
    if (info.Length() == 10) {
        if (!info[9].IsNumber()) throw Napi::TypeError::New(env, "matmul alpha must be a number");
        alpha = info[9].As<Napi::Number>().FloatValue();
    }

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View a = make_view(env, info[3], a_shape, a_stride, "a");
    tsgrad::View b = make_view(env, info[6], b_shape, b_stride, "b");
    call_native(env, [&](){ tsgrad::matmul(out, a, b, alpha); });
    return env.Undefined();
}

Napi::Value bind_reduce(const Napi::CallbackInfo& info, ReduceFn fn) {
    Napi::Env env = info.Env();
    if (info.Length() != 7) {
        throw Napi::TypeError::New(env, "reduce expects (out, outShape, outStride, input, inShape, inStride, dim)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[4], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[5], "inStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, in_shape, in_stride, "input");
    if (!info[6].IsNumber()) {
        throw Napi::TypeError::New(env, "dim must be a number");
    }
    int32_t dim = info[6].As<Napi::Number>().Int32Value();

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View in = make_view(env, info[3], in_shape, in_stride, "input");
    call_native(env, [&](){ fn(out, in, dim); });
    return env.Undefined();
}

void export_map(Napi::Env env, Napi::Object& exports, const char* name, MapFn fn) {
    exports.Set(name, Napi::Function::New(env, [fn](const Napi::CallbackInfo& info) {
        return bind_map(info, fn);
    }));
}

void export_zip(Napi::Env env, Napi::Object& exports, const char* name, ZipFn fn) {
    exports.Set(name, Napi::Function::New(env, [fn](const Napi::CallbackInfo& info) {
        return bind_zip(info, fn);
    }));
}

void export_reduce(Napi::Env env, Napi::Object& exports, const char* name, ReduceFn fn) {
    exports.Set(name, Napi::Function::New(env, [fn](const Napi::CallbackInfo& info) {
        return bind_reduce(info, fn);
    }));
}

Napi::Value bind_conv(const Napi::CallbackInfo& info, ConvFn fn) {
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, "conv expects (out, outShape, outStride, input, inShape, inStride, weight, weightShape, weightStride, reverse)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[4], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[5], "inStride");
    std::vector<int32_t> weight_shape = read_i32_array(env, info[7], "weightShape");
    std::vector<int32_t> weight_stride = read_i32_array(env, info[8], "weightStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, in_shape, in_stride, "input");
    check_rank(env, weight_shape, weight_stride, "weight");
    if (!info[9].IsBoolean()) {
        throw Napi::TypeError::New(env, "reverse must be a boolean");
    }
    bool reverse = info[9].As<Napi::Boolean>().Value();

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View input = make_view(env, info[3], in_shape, in_stride, "input");
    tsgrad::View weight = make_view(env, info[6], weight_shape, weight_stride, "weight");
    call_native(env, [&](){ fn(out, input, weight, reverse); });
    return env.Undefined();
}

Napi::Value bind_sgd(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 7) {
        throw Napi::TypeError::New(env, "sgd expects (param, shape, stride, grad, gradShape, gradStride, lr)");
    }
    std::vector<int32_t> shape = read_i32_array(env, info[1], "shape");
    std::vector<int32_t> stride = read_i32_array(env, info[2], "stride");
    std::vector<int32_t> grad_shape = read_i32_array(env, info[4], "gradShape");
    std::vector<int32_t> grad_stride = read_i32_array(env, info[5], "gradStride");
    check_rank(env, shape, stride, "param");
    check_rank(env, grad_shape, grad_stride, "grad");
    if (!info[6].IsNumber()) {
        throw Napi::TypeError::New(env, "lr must be a number");
    }
    float lr = info[6].As<Napi::Number>().FloatValue();
    tsgrad::View param = make_view(env, info[0], shape, stride, "param");
    tsgrad::View grad = make_view(env, info[3], grad_shape, grad_stride, "grad");
    call_native(env, [&](){ tsgrad::sgd(param, grad, lr); });
    return env.Undefined();
}

Napi::Value bind_sgd_momentum(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 11) {
        throw Napi::TypeError::New(env, "sgdMomentum expects (param, shape, stride, grad, gradShape, gradStride, velocity, velocityShape, velocityStride, lr, beta)");
    }
    std::vector<int32_t> shape = read_i32_array(env, info[1], "shape");
    std::vector<int32_t> stride = read_i32_array(env, info[2], "stride");
    std::vector<int32_t> grad_shape = read_i32_array(env, info[4], "gradShape");
    std::vector<int32_t> grad_stride = read_i32_array(env, info[5], "gradStride");
    std::vector<int32_t> velocity_shape = read_i32_array(env, info[7], "velocityShape");
    std::vector<int32_t> velocity_stride = read_i32_array(env, info[8], "velocityStride");
    check_rank(env, shape, stride, "param");
    check_rank(env, grad_shape, grad_stride, "grad");
    check_rank(env, velocity_shape, velocity_stride, "velocity");
    if (!info[9].IsNumber() || !info[10].IsNumber()) {
        throw Napi::TypeError::New(env, "lr and beta must be numbers");
    }
    float lr = info[9].As<Napi::Number>().FloatValue();
    float beta = info[10].As<Napi::Number>().FloatValue();
    tsgrad::View param = make_view(env, info[0], shape, stride, "param");
    tsgrad::View grad = make_view(env, info[3], grad_shape, grad_stride, "grad");
    tsgrad::View velocity = make_view(env, info[6], velocity_shape, velocity_stride, "velocity");
    call_native(env, [&](){ tsgrad::sgd_momentum(param, grad, velocity, lr, beta); });
    return env.Undefined();
}

Napi::Value bind_adamw(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 18) {
        throw Napi::TypeError::New(env, "adamw expects (param, shape, stride, grad, gradShape, gradStride, m, mShape, mStride, v, vShape, vStride, lr, beta1, beta2, eps, weightDecay, t)");
    }
    std::vector<int32_t> shape = read_i32_array(env, info[1], "shape");
    std::vector<int32_t> stride = read_i32_array(env, info[2], "stride");
    std::vector<int32_t> grad_shape = read_i32_array(env, info[4], "gradShape");
    std::vector<int32_t> grad_stride = read_i32_array(env, info[5], "gradStride");
    std::vector<int32_t> m_shape = read_i32_array(env, info[7], "mShape");
    std::vector<int32_t> m_stride = read_i32_array(env, info[8], "mStride");
    std::vector<int32_t> v_shape = read_i32_array(env, info[10], "vShape");
    std::vector<int32_t> v_stride = read_i32_array(env, info[11], "vStride");
    check_rank(env, shape, stride, "param");
    check_rank(env, grad_shape, grad_stride, "grad");
    check_rank(env, m_shape, m_stride, "m");
    check_rank(env, v_shape, v_stride, "v");
    for (size_t i = 12; i < 18; i++) {
        if (!info[i].IsNumber())
            throw Napi::TypeError::New(env, "AdamW hyperparameters and t must be numbers");
    }
    const int64_t step = info[17].As<Napi::Number>().Int64Value();
    if (step < 1)
        throw Napi::RangeError::New(env, "AdamW t must be at least 1");

    tsgrad::View param = make_view(env, info[0], shape, stride, "param");
    tsgrad::View grad = make_view(env, info[3], grad_shape, grad_stride, "grad");
    tsgrad::View m = make_view(env, info[6], m_shape, m_stride, "m");
    tsgrad::View v = make_view(env, info[9], v_shape, v_stride, "v");
    call_native(env, [&](){
        tsgrad::adamw(param, grad, m, v,
            info[12].As<Napi::Number>().FloatValue(),
            info[13].As<Napi::Number>().FloatValue(),
            info[14].As<Napi::Number>().FloatValue(),
            info[15].As<Napi::Number>().FloatValue(),
            info[16].As<Napi::Number>().FloatValue(),
            static_cast<uint64_t>(step));
    });
    return env.Undefined();
}

Napi::Value bind_gather(const Napi::CallbackInfo& info){
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, "gather expects (out, outShape, outStride, indicies, indiciesShape, indiciesStride, values, valuesShape, valuesStride, dim)");
    }

    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> indicies_shape = read_i32_array(env, info[4], "indiciesShape");
    std::vector<int32_t> indicies_stride = read_i32_array(env, info[5], "indiciesStride");
    std::vector<int32_t> values_shape = read_i32_array(env, info[7], "valuesShape");
    std::vector<int32_t> values_stride = read_i32_array(env, info[8], "valuesStride");
    int32_t dim = read_i32_value(env, info[9], "dim");

    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, indicies_shape, indicies_stride, "indicies");
    check_rank(env, values_shape, values_stride, "values");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View indicies = make_view(env, info[3], indicies_shape, indicies_stride, "indicies");
    tsgrad::View values = make_view(env, info[6], values_shape, values_stride, "values");
    
    call_native(env, [&](){ tsgrad::gather(out, indicies, values, dim); });
    return env.Undefined();
}

Napi::Value bind_scatter(const Napi::CallbackInfo& info){
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, "scatter expects (out, outShape, outStride, indicies, indiciesShape, indiciesStride, grad, gradShape, gradStride, dim)");
    }

    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> indicies_shape = read_i32_array(env, info[4], "indiciesShape");
    std::vector<int32_t> indicies_stride = read_i32_array(env, info[5], "indiciesStride");
    std::vector<int32_t> grad_shape = read_i32_array(env, info[7], "gradShape");
    std::vector<int32_t> grad_stride = read_i32_array(env, info[8], "gradStride");
    int32_t dim = read_i32_value(env, info[9], "dim");

    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, indicies_shape, indicies_stride, "indicies");
    check_rank(env, grad_shape, grad_stride, "grad");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View indicies = make_view(env, info[3], indicies_shape, indicies_stride, "indicies");
    tsgrad::View grad = make_view(env, info[6], grad_shape, grad_stride, "grad");

    call_native(env, [&](){ tsgrad::scatter(out, indicies, grad, dim); });
    return env.Undefined();
}

Napi::Value bind_embedding(const Napi::CallbackInfo& info){
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, "embedding expects (out, outShape, outStride, indicies, indiciesShape, indiciesStride, table, tableShape, tableStride, features)");
    }

    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> indicies_shape = read_i32_array(env, info[4], "indiciesShape");
    std::vector<int32_t> indicies_stride = read_i32_array(env, info[5], "indiciesStride");
    std::vector<int32_t> table_shape = read_i32_array(env, info[7], "tableShape");
    std::vector<int32_t> table_stride = read_i32_array(env, info[8], "tableStride");
    int32_t features = read_i32_value(env, info[9], "features");

    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, indicies_shape, indicies_stride, "indicies");
    check_rank(env, table_shape, table_stride, "table");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View indicies = make_view(env, info[3], indicies_shape, indicies_stride, "indicies");
    tsgrad::View table = make_view(env, info[6], table_shape, table_stride, "table");

    call_native(env, [&](){ tsgrad::embedding(out, indicies, table, features); });
    return env.Undefined();
}

Napi::Value bind_embedding_backward(const Napi::CallbackInfo& info){
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, "embeddingBackward expects (table, tableShape, tableStride, indicies, indiciesShape, indiciesStride, grad, gradShape, gradStride, features)");
    }

    std::vector<int32_t> table_shape = read_i32_array(env, info[1], "tableShape");
    std::vector<int32_t> table_stride = read_i32_array(env, info[2], "tableStride");
    std::vector<int32_t> indicies_shape = read_i32_array(env, info[4], "indiciesShape");
    std::vector<int32_t> indicies_stride = read_i32_array(env, info[5], "indiciesStride");
    std::vector<int32_t> grad_shape = read_i32_array(env, info[7], "gradShape");
    std::vector<int32_t> grad_stride = read_i32_array(env, info[8], "gradStride");
    int32_t features = read_i32_value(env, info[9], "features");

    check_rank(env, table_shape, table_stride, "table");
    check_rank(env, indicies_shape, indicies_stride, "indicies");
    check_rank(env, grad_shape, grad_stride, "grad");

    tsgrad::View table = make_view(env, info[0], table_shape, table_stride, "table");
    tsgrad::View indicies = make_view(env, info[3], indicies_shape, indicies_stride, "indicies");
    tsgrad::View grad = make_view(env, info[6], grad_shape, grad_stride, "grad");

    call_native(env, [&](){ tsgrad::embedding_backward(table, indicies, grad, features); });
    return env.Undefined();
}

Napi::Value bind_layernorm(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 19) {
        throw Napi::TypeError::New(env,
            "layernorm expects (out, outShape, outStride, input, inShape, inStride, gamma, gammaShape, gammaStride, beta, betaShape, betaStride, mean, meanShape, meanStride, invStd, invStdShape, invStdStride, epsilon)");
    }

    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[4], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[5], "inStride");
    std::vector<int32_t> gamma_shape = read_i32_array(env, info[7], "gammaShape");
    std::vector<int32_t> gamma_stride = read_i32_array(env, info[8], "gammaStride");
    std::vector<int32_t> beta_shape = read_i32_array(env, info[10], "betaShape");
    std::vector<int32_t> beta_stride = read_i32_array(env, info[11], "betaStride");
    std::vector<int32_t> mean_shape = read_i32_array(env, info[13], "meanShape");
    std::vector<int32_t> mean_stride = read_i32_array(env, info[14], "meanStride");
    std::vector<int32_t> inv_std_shape = read_i32_array(env, info[16], "invStdShape");
    std::vector<int32_t> inv_std_stride = read_i32_array(env, info[17], "invStdStride");

    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, in_shape, in_stride, "input");
    check_rank(env, gamma_shape, gamma_stride, "gamma");
    check_rank(env, beta_shape, beta_stride, "beta");
    check_rank(env, mean_shape, mean_stride, "mean");
    check_rank(env, inv_std_shape, inv_std_stride, "invStd");
    if (!info[18].IsNumber()) throw Napi::TypeError::New(env, "epsilon must be a number");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View input = make_view(env, info[3], in_shape, in_stride, "input");
    tsgrad::View gamma = make_view(env, info[6], gamma_shape, gamma_stride, "gamma");
    tsgrad::View beta = make_view(env, info[9], beta_shape, beta_stride, "beta");
    tsgrad::View mean = make_view(env, info[12], mean_shape, mean_stride, "mean");
    tsgrad::View inv_std = make_view(env, info[15], inv_std_shape, inv_std_stride, "invStd");
    const float epsilon = info[18].As<Napi::Number>().FloatValue();

    call_native(env, [&](){ tsgrad::layernorm(out, input, gamma, beta, mean, inv_std, epsilon); });
    return env.Undefined();
}

Napi::Value bind_layernorm_backward(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 24) {
        throw Napi::TypeError::New(env,
            "layernormBackward expects (gradIn, gradInShape, gradInStride, gradGamma, gradGammaShape, gradGammaStride, gradBeta, gradBetaShape, gradBetaStride, gradOut, gradOutShape, gradOutStride, input, inShape, inStride, gamma, gammaShape, gammaStride, mean, meanShape, meanStride, invStd, invStdShape, invStdStride)");
    }

    std::vector<int32_t> grad_in_shape = read_i32_array(env, info[1], "gradInShape");
    std::vector<int32_t> grad_in_stride = read_i32_array(env, info[2], "gradInStride");
    std::vector<int32_t> grad_gamma_shape = read_i32_array(env, info[4], "gradGammaShape");
    std::vector<int32_t> grad_gamma_stride = read_i32_array(env, info[5], "gradGammaStride");
    std::vector<int32_t> grad_beta_shape = read_i32_array(env, info[7], "gradBetaShape");
    std::vector<int32_t> grad_beta_stride = read_i32_array(env, info[8], "gradBetaStride");
    std::vector<int32_t> grad_out_shape = read_i32_array(env, info[10], "gradOutShape");
    std::vector<int32_t> grad_out_stride = read_i32_array(env, info[11], "gradOutStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[13], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[14], "inStride");
    std::vector<int32_t> gamma_shape = read_i32_array(env, info[16], "gammaShape");
    std::vector<int32_t> gamma_stride = read_i32_array(env, info[17], "gammaStride");
    std::vector<int32_t> mean_shape = read_i32_array(env, info[19], "meanShape");
    std::vector<int32_t> mean_stride = read_i32_array(env, info[20], "meanStride");
    std::vector<int32_t> inv_std_shape = read_i32_array(env, info[22], "invStdShape");
    std::vector<int32_t> inv_std_stride = read_i32_array(env, info[23], "invStdStride");

    check_rank(env, grad_in_shape, grad_in_stride, "gradIn");
    check_rank(env, grad_gamma_shape, grad_gamma_stride, "gradGamma");
    check_rank(env, grad_beta_shape, grad_beta_stride, "gradBeta");
    check_rank(env, grad_out_shape, grad_out_stride, "gradOut");
    check_rank(env, in_shape, in_stride, "input");
    check_rank(env, gamma_shape, gamma_stride, "gamma");
    check_rank(env, mean_shape, mean_stride, "mean");
    check_rank(env, inv_std_shape, inv_std_stride, "invStd");

    tsgrad::View grad_in = make_view(env, info[0], grad_in_shape, grad_in_stride, "gradIn");
    tsgrad::View grad_gamma = make_view(env, info[3], grad_gamma_shape, grad_gamma_stride, "gradGamma");
    tsgrad::View grad_beta = make_view(env, info[6], grad_beta_shape, grad_beta_stride, "gradBeta");
    tsgrad::View grad_out = make_view(env, info[9], grad_out_shape, grad_out_stride, "gradOut");
    tsgrad::View input = make_view(env, info[12], in_shape, in_stride, "input");
    tsgrad::View gamma = make_view(env, info[15], gamma_shape, gamma_stride, "gamma");
    tsgrad::View mean = make_view(env, info[18], mean_shape, mean_stride, "mean");
    tsgrad::View inv_std = make_view(env, info[21], inv_std_shape, inv_std_stride, "invStd");

    call_native(env, [&](){
        tsgrad::layernorm_backward(
            grad_in, grad_gamma, grad_beta, grad_out, input, gamma, mean, inv_std);
    });
    return env.Undefined();
}

Napi::Value bind_softmax_backward(
    const Napi::CallbackInfo& info, SoftmaxBackwardFn fn, const char* operation
) {
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env, std::string(operation) +
            " expects (gradIn, gradInShape, gradInStride, gradOut, gradOutShape, gradOutStride, out, outShape, outStride, dim)");
    }
    std::vector<int32_t> grad_in_shape = read_i32_array(env, info[1], "gradInShape");
    std::vector<int32_t> grad_in_stride = read_i32_array(env, info[2], "gradInStride");
    std::vector<int32_t> grad_out_shape = read_i32_array(env, info[4], "gradOutShape");
    std::vector<int32_t> grad_out_stride = read_i32_array(env, info[5], "gradOutStride");
    std::vector<int32_t> out_shape = read_i32_array(env, info[7], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[8], "outStride");
    const int32_t dim = read_i32_value(env, info[9], "dim");
    check_rank(env, grad_in_shape, grad_in_stride, "gradIn");
    check_rank(env, grad_out_shape, grad_out_stride, "gradOut");
    check_rank(env, out_shape, out_stride, "out");

    tsgrad::View grad_in = make_view(env, info[0], grad_in_shape, grad_in_stride, "gradIn");
    tsgrad::View grad_out = make_view(env, info[3], grad_out_shape, grad_out_stride, "gradOut");
    tsgrad::View out = make_view(env, info[6], out_shape, out_stride, "out");
    call_native(env, [&](){ fn(grad_in, grad_out, out, dim); });
    return env.Undefined();
}

void export_softmax_backward(
    Napi::Env env, Napi::Object& exports, const char* name, SoftmaxBackwardFn fn
) {
    exports.Set(name, Napi::Function::New(env, [fn, name](const Napi::CallbackInfo& info) {
        return bind_softmax_backward(info, fn, name);
    }));
}

Napi::Value bind_rope(const Napi::CallbackInfo& info, RopeFn fn, const char* operation) {
    Napi::Env env = info.Env();
    if (info.Length() != 13) {
        throw Napi::TypeError::New(env, std::string(operation) +
            " expects (out, outShape, outStride, input, inShape, inStride, sin, sinShape, sinStride, cos, cosShape, cosStride, offset)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> in_shape = read_i32_array(env, info[4], "inShape");
    std::vector<int32_t> in_stride = read_i32_array(env, info[5], "inStride");
    std::vector<int32_t> sin_shape = read_i32_array(env, info[7], "sinShape");
    std::vector<int32_t> sin_stride = read_i32_array(env, info[8], "sinStride");
    std::vector<int32_t> cos_shape = read_i32_array(env, info[10], "cosShape");
    std::vector<int32_t> cos_stride = read_i32_array(env, info[11], "cosStride");
    const int32_t offset = read_i32_value(env, info[12], "offset");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, in_shape, in_stride, "input");
    check_rank(env, sin_shape, sin_stride, "sin");
    check_rank(env, cos_shape, cos_stride, "cos");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View input = make_view(env, info[3], in_shape, in_stride, "input");
    tsgrad::View sin = make_view(env, info[6], sin_shape, sin_stride, "sin");
    tsgrad::View cos = make_view(env, info[9], cos_shape, cos_stride, "cos");
    call_native(env, [&](){ fn(out, input, sin, cos, offset); });
    return env.Undefined();
}

void export_rope(Napi::Env env, Napi::Object& exports, const char* name, RopeFn fn) {
    exports.Set(name, Napi::Function::New(env, [fn, name](const Napi::CallbackInfo& info) {
        return bind_rope(info, fn, name);
    }));
}

Napi::Value bind_attention(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 17) {
        throw Napi::TypeError::New(env,
            "attention expects (out, outShape, outStride, lse, lseShape, lseStride, query, queryShape, queryStride, key, keyShape, keyStride, value, valueShape, valueStride, scale, causal)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> lse_shape = read_i32_array(env, info[4], "lseShape");
    std::vector<int32_t> lse_stride = read_i32_array(env, info[5], "lseStride");
    std::vector<int32_t> query_shape = read_i32_array(env, info[7], "queryShape");
    std::vector<int32_t> query_stride = read_i32_array(env, info[8], "queryStride");
    std::vector<int32_t> key_shape = read_i32_array(env, info[10], "keyShape");
    std::vector<int32_t> key_stride = read_i32_array(env, info[11], "keyStride");
    std::vector<int32_t> value_shape = read_i32_array(env, info[13], "valueShape");
    std::vector<int32_t> value_stride = read_i32_array(env, info[14], "valueStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, lse_shape, lse_stride, "lse");
    check_rank(env, query_shape, query_stride, "query");
    check_rank(env, key_shape, key_stride, "key");
    check_rank(env, value_shape, value_stride, "value");
    if (!info[15].IsNumber() || !info[16].IsBoolean())
        throw Napi::TypeError::New(env, "attention scale must be a number and causal must be a boolean");

    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View lse = make_view(env, info[3], lse_shape, lse_stride, "lse");
    tsgrad::View query = make_view(env, info[6], query_shape, query_stride, "query");
    tsgrad::View key = make_view(env, info[9], key_shape, key_stride, "key");
    tsgrad::View value = make_view(env, info[12], value_shape, value_stride, "value");
    const float scale = info[15].As<Napi::Number>().FloatValue();
    const bool causal = info[16].As<Napi::Boolean>().Value();
    call_native(env, [&](){ tsgrad::attention(out, lse, query, key, value, scale, causal); });
    return env.Undefined();
}

Napi::Value bind_attention_backward(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 29) {
        throw Napi::TypeError::New(env,
            "attentionBackward expects (gradQuery, gradQueryShape, gradQueryStride, gradKey, gradKeyShape, gradKeyStride, gradValue, gradValueShape, gradValueStride, gradOut, gradOutShape, gradOutStride, query, queryShape, queryStride, key, keyShape, keyStride, value, valueShape, valueStride, out, outShape, outStride, lse, lseShape, lseStride, scale, causal)");
    }
    std::vector<int32_t> grad_query_shape = read_i32_array(env, info[1], "gradQueryShape");
    std::vector<int32_t> grad_query_stride = read_i32_array(env, info[2], "gradQueryStride");
    std::vector<int32_t> grad_key_shape = read_i32_array(env, info[4], "gradKeyShape");
    std::vector<int32_t> grad_key_stride = read_i32_array(env, info[5], "gradKeyStride");
    std::vector<int32_t> grad_value_shape = read_i32_array(env, info[7], "gradValueShape");
    std::vector<int32_t> grad_value_stride = read_i32_array(env, info[8], "gradValueStride");
    std::vector<int32_t> grad_out_shape = read_i32_array(env, info[10], "gradOutShape");
    std::vector<int32_t> grad_out_stride = read_i32_array(env, info[11], "gradOutStride");
    std::vector<int32_t> query_shape = read_i32_array(env, info[13], "queryShape");
    std::vector<int32_t> query_stride = read_i32_array(env, info[14], "queryStride");
    std::vector<int32_t> key_shape = read_i32_array(env, info[16], "keyShape");
    std::vector<int32_t> key_stride = read_i32_array(env, info[17], "keyStride");
    std::vector<int32_t> value_shape = read_i32_array(env, info[19], "valueShape");
    std::vector<int32_t> value_stride = read_i32_array(env, info[20], "valueStride");
    std::vector<int32_t> out_shape = read_i32_array(env, info[22], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[23], "outStride");
    std::vector<int32_t> lse_shape = read_i32_array(env, info[25], "lseShape");
    std::vector<int32_t> lse_stride = read_i32_array(env, info[26], "lseStride");
    check_rank(env, grad_query_shape, grad_query_stride, "gradQuery");
    check_rank(env, grad_key_shape, grad_key_stride, "gradKey");
    check_rank(env, grad_value_shape, grad_value_stride, "gradValue");
    check_rank(env, grad_out_shape, grad_out_stride, "gradOut");
    check_rank(env, query_shape, query_stride, "query");
    check_rank(env, key_shape, key_stride, "key");
    check_rank(env, value_shape, value_stride, "value");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, lse_shape, lse_stride, "lse");
    if (!info[27].IsNumber() || !info[28].IsBoolean())
        throw Napi::TypeError::New(env, "attentionBackward scale must be a number and causal must be a boolean");

    tsgrad::View grad_query = make_view(
        env, info[0], grad_query_shape, grad_query_stride, "gradQuery");
    tsgrad::View grad_key = make_view(
        env, info[3], grad_key_shape, grad_key_stride, "gradKey");
    tsgrad::View grad_value = make_view(
        env, info[6], grad_value_shape, grad_value_stride, "gradValue");
    tsgrad::View grad_out = make_view(
        env, info[9], grad_out_shape, grad_out_stride, "gradOut");
    tsgrad::View query = make_view(env, info[12], query_shape, query_stride, "query");
    tsgrad::View key = make_view(env, info[15], key_shape, key_stride, "key");
    tsgrad::View value = make_view(env, info[18], value_shape, value_stride, "value");
    tsgrad::View out = make_view(env, info[21], out_shape, out_stride, "out");
    tsgrad::View lse = make_view(env, info[24], lse_shape, lse_stride, "lse");
    const float scale = info[27].As<Napi::Number>().FloatValue();
    const bool causal = info[28].As<Napi::Boolean>().Value();
    call_native(env, [&](){
        tsgrad::attention_backward(
            grad_query, grad_key, grad_value, grad_out,
            query, key, value, out, lse, scale, causal);
    });
    return env.Undefined();
}

Napi::Value bind_cross_entropy(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 15) {
        throw Napi::TypeError::New(env,
            "crossEntropy expects (out, outShape, outStride, logits, logitsShape, logitsStride, targets, targetsShape, targetsStride, max, maxShape, maxStride, sumExp, sumExpShape, sumExpStride)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> logits_shape = read_i32_array(env, info[4], "logitsShape");
    std::vector<int32_t> logits_stride = read_i32_array(env, info[5], "logitsStride");
    std::vector<int32_t> targets_shape = read_i32_array(env, info[7], "targetsShape");
    std::vector<int32_t> targets_stride = read_i32_array(env, info[8], "targetsStride");
    std::vector<int32_t> max_shape = read_i32_array(env, info[10], "maxShape");
    std::vector<int32_t> max_stride = read_i32_array(env, info[11], "maxStride");
    std::vector<int32_t> sum_shape = read_i32_array(env, info[13], "sumExpShape");
    std::vector<int32_t> sum_stride = read_i32_array(env, info[14], "sumExpStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, logits_shape, logits_stride, "logits");
    check_rank(env, targets_shape, targets_stride, "targets");
    check_rank(env, max_shape, max_stride, "max");
    check_rank(env, sum_shape, sum_stride, "sumExp");
    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View logits = make_view(env, info[3], logits_shape, logits_stride, "logits");
    tsgrad::View targets = make_view(env, info[6], targets_shape, targets_stride, "targets");
    tsgrad::View maximum = make_view(env, info[9], max_shape, max_stride, "max");
    tsgrad::View sum_exp = make_view(env, info[12], sum_shape, sum_stride, "sumExp");
    call_native(env, [&](){ tsgrad::cross_entropy(out, logits, targets, maximum, sum_exp); });
    return env.Undefined();
}

Napi::Value bind_cross_entropy_backward(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 18) {
        throw Napi::TypeError::New(env,
            "crossEntropyBackward expects (gradLogits, gradLogitsShape, gradLogitsStride, gradOut, gradOutShape, gradOutStride, logits, logitsShape, logitsStride, targets, targetsShape, targetsStride, max, maxShape, maxStride, sumExp, sumExpShape, sumExpStride)");
    }
    std::vector<int32_t> grad_logits_shape = read_i32_array(env, info[1], "gradLogitsShape");
    std::vector<int32_t> grad_logits_stride = read_i32_array(env, info[2], "gradLogitsStride");
    std::vector<int32_t> grad_out_shape = read_i32_array(env, info[4], "gradOutShape");
    std::vector<int32_t> grad_out_stride = read_i32_array(env, info[5], "gradOutStride");
    std::vector<int32_t> logits_shape = read_i32_array(env, info[7], "logitsShape");
    std::vector<int32_t> logits_stride = read_i32_array(env, info[8], "logitsStride");
    std::vector<int32_t> targets_shape = read_i32_array(env, info[10], "targetsShape");
    std::vector<int32_t> targets_stride = read_i32_array(env, info[11], "targetsStride");
    std::vector<int32_t> max_shape = read_i32_array(env, info[13], "maxShape");
    std::vector<int32_t> max_stride = read_i32_array(env, info[14], "maxStride");
    std::vector<int32_t> sum_shape = read_i32_array(env, info[16], "sumExpShape");
    std::vector<int32_t> sum_stride = read_i32_array(env, info[17], "sumExpStride");
    check_rank(env, grad_logits_shape, grad_logits_stride, "gradLogits");
    check_rank(env, grad_out_shape, grad_out_stride, "gradOut");
    check_rank(env, logits_shape, logits_stride, "logits");
    check_rank(env, targets_shape, targets_stride, "targets");
    check_rank(env, max_shape, max_stride, "max");
    check_rank(env, sum_shape, sum_stride, "sumExp");
    tsgrad::View grad_logits = make_view(env, info[0], grad_logits_shape, grad_logits_stride, "gradLogits");
    tsgrad::View grad_out = make_view(env, info[3], grad_out_shape, grad_out_stride, "gradOut");
    tsgrad::View logits = make_view(env, info[6], logits_shape, logits_stride, "logits");
    tsgrad::View targets = make_view(env, info[9], targets_shape, targets_stride, "targets");
    tsgrad::View maximum = make_view(env, info[12], max_shape, max_stride, "max");
    tsgrad::View sum_exp = make_view(env, info[15], sum_shape, sum_stride, "sumExp");
    call_native(env, [&](){
        tsgrad::cross_entropy_backward(grad_logits, grad_out, logits, targets, maximum, sum_exp);
    });
    return env.Undefined();
}

Napi::Value bind_cross_entropy_fused(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() != 10) {
        throw Napi::TypeError::New(env,
            "crossEntropyFused expects (out, outShape, outStride, logits, logitsShape, logitsStride, targets, targetsShape, targetsStride, writeGrad)");
    }
    std::vector<int32_t> out_shape = read_i32_array(env, info[1], "outShape");
    std::vector<int32_t> out_stride = read_i32_array(env, info[2], "outStride");
    std::vector<int32_t> logits_shape = read_i32_array(env, info[4], "logitsShape");
    std::vector<int32_t> logits_stride = read_i32_array(env, info[5], "logitsStride");
    std::vector<int32_t> targets_shape = read_i32_array(env, info[7], "targetsShape");
    std::vector<int32_t> targets_stride = read_i32_array(env, info[8], "targetsStride");
    check_rank(env, out_shape, out_stride, "out");
    check_rank(env, logits_shape, logits_stride, "logits");
    check_rank(env, targets_shape, targets_stride, "targets");
    if (!info[9].IsBoolean()) throw Napi::TypeError::New(env, "writeGrad must be a boolean");
    const bool write_grad = info[9].As<Napi::Boolean>().Value();
    tsgrad::View out = make_view(env, info[0], out_shape, out_stride, "out");
    tsgrad::View logits = make_view(env, info[3], logits_shape, logits_stride, "logits");
    tsgrad::View targets = make_view(env, info[6], targets_shape, targets_stride, "targets");
    call_native(env, [&](){ tsgrad::cross_entropy_fused(out, logits, targets, write_grad); });
    return env.Undefined();
}

void export_conv(Napi::Env env, Napi::Object& exports, const char* name, ConvFn fn) {
    exports.Set(name, Napi::Function::New(env, [fn](const Napi::CallbackInfo& info) {
        return bind_conv(info, fn);
    }));
}

Napi::Object init(Napi::Env env, Napi::Object exports) {
    StorageWrap::Init(env, exports);
    export_map(env, exports, "mapNeg", tsgrad::map_neg);
    export_map(env, exports, "mapInv", tsgrad::map_inv);
    export_map(env, exports, "mapSigmoid", tsgrad::map_sigmoid);
    export_map(env, exports, "mapRelu", tsgrad::map_relu);
    export_map(env, exports, "mapGelu", tsgrad::map_gelu);
    export_map(env, exports, "mapSilu", tsgrad::map_silu);
    export_map(env, exports, "mapLog", tsgrad::map_log);
    export_map(env, exports, "mapExp", tsgrad::map_exp);
    export_map(env, exports, "mapSqrt", tsgrad::map_sqrt);
    export_map(env, exports, "mapId", tsgrad::map_id);

    export_zip(env, exports, "zipAdd", tsgrad::zip_add);
    export_zip(env, exports, "zipSub", tsgrad::zip_sub);
    export_zip(env, exports, "zipMul", tsgrad::zip_mul);
    export_zip(env, exports, "zipDiv", tsgrad::zip_div);
    export_zip(env, exports, "zipLt", tsgrad::zip_lt);
    export_zip(env, exports, "zipEq", tsgrad::zip_eq);
    export_zip(env, exports, "zipIsClose", tsgrad::zip_is_close);
    export_zip(env, exports, "zipGeluBackward", tsgrad::zip_gelu_backward);
    export_zip(env, exports, "zipSiluBackward", tsgrad::zip_silu_backward);

    export_reduce(env, exports, "reduceMax", tsgrad::reduce_max);
    export_reduce(env, exports, "reduceSum", tsgrad::reduce_sum);
    export_reduce(env, exports, "reduceProd", tsgrad::reduce_prod);
    export_reduce(env, exports, "softmax", tsgrad::softmax);
    export_reduce(env, exports, "logSoftmax", tsgrad::logsoftmax);
    export_softmax_backward(env, exports, "softmaxBackward", tsgrad::softmax_backward);
    export_softmax_backward(env, exports, "logSoftmaxBackward", tsgrad::logsoftmax_backward);
    export_rope(env, exports, "rope", tsgrad::rope);
    export_rope(env, exports, "ropeBackward", tsgrad::rope_backward);
    exports.Set("attention", Napi::Function::New(env, bind_attention));
    exports.Set("attentionBackward", Napi::Function::New(env, bind_attention_backward));

    exports.Set("matmul", Napi::Function::New(env, bind_matmul));
    export_conv(env, exports, "conv1d", tsgrad::conv1d);
    export_conv(env, exports, "conv2d", tsgrad::conv2d);
    exports.Set("gather", Napi::Function::New(env, bind_gather));
    exports.Set("scatter", Napi::Function::New(env, bind_scatter));
    exports.Set("embedding", Napi::Function::New(env, bind_embedding));
    exports.Set("embeddingBackward", Napi::Function::New(env, bind_embedding_backward));
    exports.Set("layernorm", Napi::Function::New(env, bind_layernorm));
    exports.Set("layernormBackward", Napi::Function::New(env, bind_layernorm_backward));
    exports.Set("crossEntropy", Napi::Function::New(env, bind_cross_entropy));
    exports.Set("crossEntropyBackward", Napi::Function::New(env, bind_cross_entropy_backward));
    exports.Set("crossEntropyFused", Napi::Function::New(env, bind_cross_entropy_fused));
    exports.Set("sgd", Napi::Function::New(env, bind_sgd));
    exports.Set("sgdMomentum", Napi::Function::New(env, bind_sgd_momentum));
    exports.Set("adamw", Napi::Function::New(env, bind_adamw));
    return exports;
}

} // namespace

NODE_API_MODULE(tsgrad_native, init)
