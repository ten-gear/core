<p align="center">
  <img src="docs/wordmark.svg" alt="TenGear" width="100%">
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tengear"><img src="https://img.shields.io/npm/v/tengear" alt="npm version"></a>
</p>

TenGear is a PyTorch-like machine learning framework for TypeScript.

Tensors, autograd, layers, and optimizers are implemented in this repository.

## Quick start

```bash
npm install tengear
```

```typescript
import { initBackend, Linear, ReLU, Sequential, SGD, Tensor, TensorData, tensorScope } from "tengear";

await initBackend({ backend: "auto" });
const net = new Sequential(new Linear(2, 4), new ReLU(), new Linear(4, 1));
const optim = new SGD(net.parameters(), 0.1);
const x = new Tensor(new TensorData(new Float32Array([0, 0, 0, 1, 1, 0, 1, 1]), [4, 2]));
const y = new Tensor(new TensorData(new Float32Array([0, 1, 1, 0]), [4, 1]));

const loss = await tensorScope(() => {
    optim.zeroGrad();
    const err = net.forward(x).sub(y);
    const loss = err.mul(err).sum(0);
    loss.backward();
    optim.step();
    return loss.itemAsync();
});
```

Create parameters and inputs before `tensorScope`. The scope frees every tensor allocated inside the callback once the returned promise settles, so intermediate activations do not wait on JavaScript garbage collection. `itemAsync()` runs before that release. Full training loops are in [`project/`](project/).

## Features

- Tensors and reverse-mode autograd
- `Module` and `Sequential` for trainable models
- Layers: `Linear`, `Conv2d`, `MaxPool2d`, `Embedding`, `LayerNorm`, `ReLU`, `LogSoftmax`, flash attention, and RoPE
- Optimizers: `SGD`, `SGDMomentum`, and `AdamW`
- Backends: TypeScript CPU, a native CPU addon, CUDA 12, and WebGPU

## Backends

Call `initBackend` before creating tensors. `auto` uses a locally built `backend/build/Release/tengear_native.node` when that file exists, then the installed CUDA addon when a GPU is present, then the installed CPU addon, then WebGPU, then the TypeScript CPU backend.

`"cuda"`, `"native"`, `"webgpu"`, and `"cpu"` select one backend. An unavailable explicit choice throws.

WebGPU enqueues work and reads it back asynchronously, in the browser through `navigator.gpu` and in Node through the optional `webgpu` package:

```typescript
const values = await tensor.toFloat32();
const scalar = await tensor.itemAsync();
```

Set `TENGEAR_BACKEND` to a backend name to override `auto` in Node.

## Native addon and CUDA

TenGear requires Node 20. The published package includes the compiled library, TypeScript declarations, the TypeScript CPU backend, and the WebGPU backend. npm also installs the optional native addon for the current `os` and `cpu`. Windows x64 and Linux x64 install both the CPU addon and the CUDA 12 addon, because both declare the same platform. The loader uses the CUDA addon when `cudaGetDeviceCount` reports a device, and otherwise uses the CPU addon.

The CUDA package bundles the CUDA runtime and leaves cuBLAS to the machine. A CUDA user needs an NVIDIA driver and CUDA 12 libraries on the loader path: `libcublas.so.12` and `libcublasLt.so.12` on Linux, `cublas64_12.dll` and `cublasLt64_12.dll` on Windows. The toolkit or the cuBLAS redistributable provides them. Without those libraries the CUDA addon fails to load and the CPU addon is used.

Platforms without a published addon still install. `auto` continues to WebGPU, then the TypeScript CPU backend.

## Examples

- [`project/run_scalar.ts`](project/run_scalar.ts) trains small networks on scalar autograd
- [`project/run_tensor.ts`](project/run_tensor.ts) trains the same kind of model on tensors
- [`project/run_mnist_multiclass.ts`](project/run_mnist_multiclass.ts) trains a convolutional network on MNIST
- [`project/benchmark_backend.ts`](project/benchmark_backend.ts) times a synchronized matmul

MNIST downloads into `project/data/mnist`, which is the directory that script reads:

```bash
mkdir -p project/data/mnist
curl -L https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz -o project/data/mnist/train-images-idx3-ubyte.gz
curl -L https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz -o project/data/mnist/train-labels-idx1-ubyte.gz
curl -L https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz -o project/data/mnist/t10k-images-idx3-ubyte.gz
curl -L https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz -o project/data/mnist/t10k-labels-idx1-ubyte.gz
```

## Development

```bash
npm test
npm run build
cmake -S backend -B backend/build
cmake --build backend/build --config Release
```

Reconfigure `backend/build` after pulling. CMake caches the addon target name, and a cache from before the current name still builds the old addon.

## License

[MIT](LICENSE)
