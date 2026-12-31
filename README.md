<p align="center">
  <img src="docs/wordmark.svg" alt="TenGear" width="100%">
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tengear"><img src="https://img.shields.io/npm/v/tengear" alt="npm version"></a>
</p>

TenGear is a small from-scratch machine learning framework for TypeScript.

It includes tensors, autograd, backpropagation, layers, optimizers, custom CUDA Kernels, and custom WebGPU Shaders.

## Contents

- [Quick start](#quick-start)
  - [Backend](#backend)
  - [Tensors](#tensors)
  - [Models](#models)
  - [Optimizers](#optimizers)
  - [tensorScope](#tensorscope)
- [Features](#features)
- [Examples](#examples)
  - [Building from Repo](#building-from-repo)
- [License](#license)

## Quick start

```bash
npm install tengear
```

CUDA users will need a driver, and CUDA 12 libraries or greater.

### Backend

Declare which backend you need at the top of your script.

```typescript
import { initBackend } from "tengear";

// You can only declare one, but to show which ones you can choose:
await initBackend({ backend: "auto" });   // Tries CUDA -> WebGPU -> Multithreaded C++ -> Typescript C++
await initBackend({ backend: "cuda" });   // CUDA
await initBackend({ backend: "webgpu" }); // WebGPU
await initBackend({ backend: "native" }); // Tries CUDA -> Multithreaded C++
```

### Tensors

```typescript
import { Tensor } from "tengear";

const n = new Tensor(5);
const a = new Tensor([1, 2, 3]);
const b = new Tensor([4, 5, 6]);
const x = new Tensor([[5, 10], [15, 20]]);
const y = new Tensor([[10, 15], [20, 25]]);

// Shape
n.shape(); // [1]
a.shape(); // [3]
x.shape(); // [2, 2]

// Operations
a.neg();  // [-1, -2, -3]
a.add(b); // [5, 7, 9]
a.mul(b); // [4, 10, 18]
a.sub(b); // [-3, -3, -3];
x.matmul(y); // [[250, 325], [550, 725]]
```

### Models

```typescript
import { Linear, ReLU, Sequential, Tensor } from "tengear";

const model = new Sequential(
    new Linear(2, 4),
    new ReLU(),
    new Linear(4, 1),
);

const x = new Tensor([[1, 2], [3, 4], [5, 6], [7, 8]]); // Shape of [4, 2]
const pred = model.forward(x);
pred.shape();  // [4, 1]
```

### Optimizers

```typescript
import { Linear, ReLU, Sequential, AdamW, Tensor } from "tengear";

const model = new Sequential(
  new Linear(2, 4), 
  new ReLU(), 
  new Linear(4, 1)
);

// There's also SGD, and SGDMomentum
const optim = new AdamW(model.parameters(), 0.1);

const x = new Tensor([[1, 2], [3, 4], [5, 6], [7, 8]]);
const y = new Tensor([[1], [2], [3], [4]]);

// Reset gradients to 0
optim.zeroGrad();

// Calculate loss from model prediction
const err = model.forward(x).sub(y);
const loss = err.mul(err).sum(0);

// Backpropagate loss through model
loss.backward();

// Increment the optimizer (update weights)
optim.step();

console.log(await loss.itemAsync()); // Prints the loss
```

### tensorScope

JavaScripts garbage-collector is not consistent enough to rely on to clean up Tensors. So wrap code around tensorScopes to automatically release Tensors and intermediate Tensors when the code goes out of scope.

```typescript
import { Tensor, tensorScope } from "tengear";

const a = new Tensor([1, 2, 3]);
const b = new Tensor([4, 5, 6]);
let c, d;

await tensorScope(() => {
    c = a.add(b);
    d = c.mul(c);
}); 

// The memory of c and d are released after d = c.mul(c); runs and the scope runs out
// a and b remain since they were initialized out of the tensorScope.

a.add(b); // [5, 7, 9]
b.sub(a); // [3, 3, 3]

// We are now outside the scope and can no longer access c or d
c.add(d); // Undefined behaviour
d.mul(a); // Undefined behaviour
```

tensorScope is especially important during training loops, since if it's not used all intermediate tensors during a forward/backward will just continue to pile up.

## Features

- Tensors from numbers, lists, and nested lists, with broadcasting, reductions, `matmul`, `conv1d`, and `conv2d`
- Reverse-mode autograd through `backward()`
- `Module` and `Sequential` for trainable models
- Layers: `Linear`, `MLP`, `Conv2d`, `MaxPool2d`, `Flatten`, `Embedding`, `LayerNorm`, `ReLU`, `GELU`, `LogSoftmax`, `FlashAttention`, `MHAFlashAttention`, and `RoPE`
- Optimizers: `SGD`, `SGDMomentum`, and `AdamW`
- `tensorScope` for releasing intermediate tensors
- Backends: TypeScript CPU, native CPU, CUDA 12, and WebGPU

## Examples
See the gpt2_train.ts file in https://github.com/ten-gear/llmtraining for a big example, but you can run smaller examples like training on the MNIST dataset from cloning then building the repo.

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

### Building from Repo
```bash
cmake -S backend -B backend/build
cmake --build backend/build --config Release
```

## License

[MIT](LICENSE)
