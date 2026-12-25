import { describe, test, expect, vi } from "vitest"
import { Tensor, tensorScope } from "../src/tensor.js"
import { readStorage, TensorData, writeStorage } from "../src/tensor_data";
import { Linear } from "../src/layers.js";
import { conv1d, conv2d, embedding, embeddingBackward, logsoftmax, scatter, softmax, tocontiguous } from "../src/tensor_functions.js";
import { fastConv1d, fastConv2d } from "../src/fast_ops.js";
import { loadNativeAddon, native } from "../src/native.js";
import { CpuBackend } from "../src/backend/cpu_backend.js";
import { getBackend, initBackend, setBackendForTesting } from "../src/backend/index.js";

const nativeAddon = await loadNativeAddon();
await initBackend({ backend: nativeAddon ? "native" : "cpu" });

test("Tensor constructor infers shape from a number, a list, or nested lists", () => {
    const scalar = new Tensor(3);
    expect(scalar.shape()).toEqual([1]);
    expect(Array.from(readStorage(scalar.data._storage))).toEqual([3]);

    const vector = new Tensor([1, 2, 3]);
    expect(vector.shape()).toEqual([3]);
    expect(Array.from(readStorage(vector.data._storage))).toEqual([1, 2, 3]);

    const matrix = new Tensor([[1, 2], [3, 4]]);
    expect(matrix.shape()).toEqual([2, 2]);
    expect(Array.from(readStorage(matrix.data._storage))).toEqual([1, 2, 3, 4]);

    const column = new Tensor([[0], [1], [1], [0]]);
    expect(column.shape()).toEqual([4, 1]);
    expect(Array.from(readStorage(column.data._storage))).toEqual([0, 1, 1, 0]);

    const cube = new Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]);
    expect(cube.shape()).toEqual([2, 2, 2]);
    expect(Array.from(readStorage(cube.data._storage))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
});

test("Tensor constructor rejects jagged input and mixed nesting", () => {
    expect(() => new Tensor([[1, 2], [3]] as unknown as number[][])).toThrow("nested tensor values must be rectangular");
    expect(() => new Tensor([[1, 2], 3] as unknown as number[])).toThrow("nested tensor values must have uniform depth");
    expect(() => new Tensor([1, [2, 3]] as unknown as number[])).toThrow("nested tensor values must have uniform depth");
});

test("tensorScope releases chained and returned tensors but not existing inputs", () => {
    const input = new Tensor(new TensorData(new Float32Array([-1, 2]), [2]));
    const inputStorage = input.data._storage;
    const release = vi.spyOn(getBackend(), "release");

    try {
        let middleStorage;
        const returned = tensorScope(() => {
            const middle = input.relu();
            middleStorage = middle.data._storage;
            return middle.neg();
        });

        expect(release.mock.calls.map(([storage]) => storage)).toEqual([
            returned.data._storage,
            middleStorage,
        ]);
        expect(Array.from(readStorage(inputStorage))).toEqual([-1, 2]);
    }
    finally {
        release.mockRestore();
    }
});

test("tensorScope releases tensors when its callback throws", () => {
    const input = new Tensor(new TensorData(new Float32Array([1]), [1]));
    const release = vi.spyOn(getBackend(), "release");
    let temporaryStorage;

    try {
        expect(() => tensorScope(() => {
            const temporary = input.neg();
            temporaryStorage = temporary.data._storage;
            throw new Error("scope failure");
        })).toThrow("scope failure");

        expect(release).toHaveBeenCalledTimes(1);
        expect(release).toHaveBeenCalledWith(temporaryStorage);
    }
    finally {
        release.mockRestore();
    }
});

test("tensorScope keeps tensors alive until a returned Promise settles", async () => {
    const input = new Tensor(new TensorData(new Float32Array([1]), [1]));
    const release = vi.spyOn(getBackend(), "release");
    let resolve!: () => void;
    const pending = new Promise<void>(done => { resolve = done; });

    try {
        const result = tensorScope(() => {
            input.neg();
            return pending;
        });

        expect(release).not.toHaveBeenCalled();
        resolve();
        await result;
        expect(release).toHaveBeenCalledTimes(1);
    }
    finally {
        release.mockRestore();
    }
});

test("nested tensorScopes release only their own tensors in reverse order", () => {
    const input = new Tensor(new TensorData(new Float32Array([1]), [1]));
    const release = vi.spyOn(getBackend(), "release");
    let outerFirstStorage;
    let innerStorage;
    let outerLastStorage;

    try {
        tensorScope(() => {
            outerFirstStorage = input.relu().data._storage;
            tensorScope(() => {
                innerStorage = input.neg().data._storage;
            });
            outerLastStorage = input.exp().data._storage;
        });

        expect(release.mock.calls.map(([storage]) => storage)).toEqual([
            innerStorage,
            outerLastStorage,
            outerFirstStorage,
        ]);
    }
    finally {
        release.mockRestore();
    }
});

test("Matmul test", () => {
    const A = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]));
    const B = new Tensor(new TensorData(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2]));

    const C = A.matmul(B);
    const expected = new Float32Array([58, 64, 139, 154]);
    const actual = readStorage(C.data._storage);
    expect(actual.length).toEqual(expected.length);
    expected.forEach((val, i) => {expect(val).toBeCloseTo(actual[i])});

    A._requiresGrad(true);
    B._requiresGrad(true);
    A.matmul(B).backward();
    expectClose(readStorage(A.grad!.data._storage), [15, 19, 23, 15, 19, 23]);
    expectClose(readStorage(B.grad!.data._storage), [5, 5, 7, 7, 9, 9]);
});

test("Batched matmul multiplies each leading slice", () => {
    const A = new Tensor(new TensorData(new Float32Array([
        1, 2, 3, 4, 5, 6,
        2, 0, 1, 1, 3, 2,
    ]), [2, 2, 3]));
    const B = new Tensor(new TensorData(new Float32Array([
        1, 0, 0, 1, 1, 1,
        1, 2, 3, 0, 1, 1,
    ]), [2, 3, 2]));
    expectClose(readStorage(A.matmul(B).data._storage), [4, 5, 10, 11, 3, 5, 12, 4]);

    const A4 = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]), [2, 1, 2, 2]));
    const B4 = new Tensor(new TensorData(new Float32Array([1, 0, 0, 1, 2, 0, 0, 2]), [2, 1, 2, 2]));
    expectClose(readStorage(A4.matmul(B4).data._storage), [1, 2, 3, 4, 10, 12, 14, 16]);

    A._requiresGrad(true);
    B._requiresGrad(true);
    A.matmul(B).backward();
    expectClose(readStorage(A.grad!.data._storage), [1, 1, 2, 1, 1, 2, 3, 3, 2, 3, 3, 2]);
    expectClose(readStorage(B.grad!.data._storage), [5, 5, 7, 7, 9, 9, 3, 3, 3, 3, 3, 3]);
});

test("Batched matmul follows leading strides", () => {
    const values = new Float32Array(16);
    for (let i = 0; i < values.length; i++) values[i] = i + 1;
    const eye = new Float32Array(16);
    for (let batch = 0; batch < 4; batch++) {
        eye[batch * 4] = 1;
        eye[batch * 4 + 3] = 1;
    }

    const a = new Tensor(new TensorData(values, [2, 2, 2, 2]));
    const b = new Tensor(new TensorData(eye, [2, 2, 2, 2]));
    const direct = a.matmul(b);
    const swapped = a.permute(1, 0, 2, 3).matmul(b.permute(1, 0, 2, 3)).permute(1, 0, 2, 3).tocontiguous();
    expectClose(readStorage(swapped.data._storage), readStorage(direct.data._storage));
});

test("Native matmul supports strided and batched layouts", () => {
    if (!native?.backendInfo) return;

    const make = (values: number[]) => {
        const storage = native.alloc(values.length);
        native.copyFromHost(storage, Float32Array.from(values));
        return storage;
    };

    const transposedA = make([1, 4, 2, 5, 3, 6]);
    const b = make([7, 8, 9, 10, 11, 12]);
    const out = native.empty(4);
    native.matmul(out, [2, 2], [2, 1], transposedA, [2, 3], [1, 2], b, [3, 2], [2, 1]);
    expectClose(native.copyToHost(out), [58, 64, 139, 154]);

    const batchA = make([
        1, 2, 3, 4, 5, 6,
        2, 0, 1, 1, 3, 2,
    ]);
    const batchB = make([
        1, 0, 0, 1, 1, 1,
        1, 2, 3, 0, 1, 1,
    ]);
    const batchOut = native.empty(8);
    native.matmul(
        batchOut, [2, 2, 2], [4, 2, 1],
        batchA, [2, 2, 3], [6, 3, 1],
        batchB, [2, 3, 2], [6, 2, 1],
    );
    expectClose(native.copyToHost(batchOut), [4, 5, 10, 11, 3, 5, 12, 4]);

    for (const storage of [transposedA, b, out, batchA, batchB, batchOut])
        native.release(storage);
});

test("Linear adds bias inside the product and keeps the same gradients", () => {
    const inputValues = [1, 2, 3, 4, 5, 6];
    const weightValues = [7, 8, 9, 10, 11, 12];
    const biasValues = [1, -2];
    const layer = new Linear(3, 2);
    const weight = layer.weights.value as Tensor;
    const bias = layer.bias.value as Tensor;
    writeStorage(weight.data._storage, weightValues);
    writeStorage(bias.data._storage, biasValues);

    const input = new Tensor(new TensorData(Float32Array.from(inputValues), [2, 3]));
    input._requiresGrad(true);
    const output = layer.forward(input);
    expect(output.shape()).toEqual([2, 2]);
    expectClose(readStorage(output.data._storage), [59, 62, 140, 152]);
    output.backward();

    const refInput = new Tensor(new TensorData(Float32Array.from(inputValues), [2, 3]));
    const refWeight = new Tensor(new TensorData(Float32Array.from(weightValues), [3, 2]));
    const refBias = new Tensor(new TensorData(Float32Array.from(biasValues), [2]));
    refInput._requiresGrad(true);
    refWeight._requiresGrad(true);
    refBias._requiresGrad(true);
    refInput.matmul(refWeight).add(refBias).backward();

    expectClose(readStorage(input.grad!.data._storage), readStorage(refInput.grad!.data._storage));
    expectClose(readStorage(weight.grad!.data._storage), readStorage(refWeight.grad!.data._storage));
    expectClose(readStorage(bias.grad!.data._storage), readStorage(refBias.grad!.data._storage));

    const row = new Tensor(new TensorData(Float32Array.from([1, 2, 3]), [1, 3]));
    const rowLayer = new Linear(3, 2);
    writeStorage((rowLayer.weights.value as Tensor).data._storage, weightValues);
    writeStorage((rowLayer.bias.value as Tensor).data._storage, biasValues);
    expectClose(readStorage(rowLayer.forward(row).data._storage), [59, 62]);

    const wideValues = [1, 2, 3, 4];
    const wideWeight = [1, 0, -1, 2, 1, 0, 0, 1, 1, 1];
    const wideBias = [1, 2, 3, 4, 5];
    const wide = new Linear(2, 5);
    writeStorage((wide.weights.value as Tensor).data._storage, wideWeight);
    writeStorage((wide.bias.value as Tensor).data._storage, wideBias);
    const wideInput = new Tensor(new TensorData(Float32Array.from(wideValues), [2, 2]));
    wideInput._requiresGrad(true);
    const wideOutput = wide.forward(wideInput);
    expect(wideOutput.shape()).toEqual([2, 5]);
    const wideRefInput = new Tensor(new TensorData(Float32Array.from(wideValues), [2, 2]));
    const wideRefWeight = new Tensor(new TensorData(Float32Array.from(wideWeight), [2, 5]));
    const wideRefBias = new Tensor(new TensorData(Float32Array.from(wideBias), [5]));
    wideRefInput._requiresGrad(true);
    wideRefWeight._requiresGrad(true);
    wideRefBias._requiresGrad(true);
    const wideRef = wideRefInput.matmul(wideRefWeight).add(wideRefBias);
    expectClose(readStorage(wideOutput.data._storage), readStorage(wideRef.data._storage));
    wideOutput.backward();
    wideRef.backward();
    expectClose(readStorage(wideInput.grad!.data._storage), readStorage(wideRefInput.grad!.data._storage));
    expectClose(readStorage((wide.weights.value as Tensor).grad!.data._storage), readStorage(wideRefWeight.grad!.data._storage));
    expectClose(readStorage((wide.bias.value as Tensor).grad!.data._storage), readStorage(wideRefBias.grad!.data._storage));

    const batched = new Tensor(new TensorData(Float32Array.from([1, 2, 3, 4, 5, 6, 1, 0, 1, 0, 1, 0]), [2, 2, 3]));
    const batchedLayer = new Linear(3, 2);
    writeStorage((batchedLayer.weights.value as Tensor).data._storage, weightValues);
    writeStorage((batchedLayer.bias.value as Tensor).data._storage, biasValues);
    const batchedOut = batchedLayer.forward(batched);
    expect(batchedOut.shape()).toEqual([2, 2, 2]);
    const flatRef = new Tensor(new TensorData(Float32Array.from(readStorage(batched.data._storage)), [4, 3]))
        .matmul(new Tensor(new TensorData(Float32Array.from(weightValues), [3, 2])))
        .add(new Tensor(new TensorData(Float32Array.from(biasValues), [2])));
    expectClose(readStorage(batchedOut.data._storage), readStorage(flatRef.data._storage));
});

test("Native matmulBias matches a separate product plus bias", () => {
    if (!native?.backendInfo) return;

    const make = (values: number[]) => {
        const storage = native.alloc(values.length);
        native.copyFromHost(storage, Float32Array.from(values));
        return storage;
    };
    const release = (...storages: object[]) => {
        for (const storage of storages) native.release(storage as never);
    };

    const transposedA = make([1, 4, 2, 5, 3, 6]);
    const b = make([7, 8, 9, 10, 11, 12]);
    const bias = make([1, -2]);
    const out = native.empty(4);
    native.matmulBias(out, [2, 2], [2, 1], transposedA, [2, 3], [1, 2], b, [3, 2], [2, 1], bias, [2], [1]);
    expectClose(native.copyToHost(out), [59, 62, 140, 152]);

    // Neither matrix stride is 1, so this misses cuBLAS and adds bias after the stride kernel.
    const paddedA = make([1, 0, 2, 0, 3, 0, 4]);
    const paddedB = make([5, 0, 6, 0, 7, 0, 8]);
    const paddedBias = make([1, 9, 2]);
    const paddedOut = native.empty(4);
    native.matmulBias(
        paddedOut, [2, 2], [2, 1],
        paddedA, [2, 2], [4, 2],
        paddedB, [2, 2], [4, 2],
        paddedBias, [2], [2],
    );
    expectClose(native.copyToHost(paddedOut), [20, 24, 44, 52]);

    const emptyA = native.empty(0);
    const emptyB = native.empty(0);
    const emptyBias = make([4, 5, 6]);
    const emptyOut = native.empty(6);
    native.matmulBias(emptyOut, [2, 3], [3, 1], emptyA, [2, 0], [0, 1], emptyB, [0, 3], [3, 1], emptyBias, [3], [1]);
    expectClose(native.copyToHost(emptyOut), [4, 5, 6, 4, 5, 6]);

    release(transposedA, b, bias, out, paddedA, paddedB, paddedBias, paddedOut, emptyA, emptyB, emptyBias, emptyOut);

    if (native.backendInfo().kind !== "cuda") return;

    const value = 1 + 2 ** -12;
    const compare = (m: number, k: number, n: number) => {
        const a = native.alloc(m * k, value);
        const weight = native.alloc(k * n, value);
        const bias = native.alloc(n, 0.5);
        const actual = native.empty(m * n);
        const product = native.empty(m * n);
        const reference = native.empty(m * n);
        native.matmulBias(actual, [m, n], [n, 1], a, [m, k], [k, 1], weight, [k, n], [n, 1], bias, [n], [1]);
        native.matmul(product, [m, n], [n, 1], a, [m, k], [k, 1], weight, [k, n], [n, 1]);
        native.zipAdd(reference, [m, n], [n, 1], product, [m, n], [n, 1], bias, [n], [1]);
        const got = native.copyToHost(actual);
        const expected = native.copyToHost(reference);
        expect(got.length).toEqual(expected.length);
        for (let i = 0; i < expected.length; i++) {
            const scale = Math.max(1, Math.abs(expected[i]!));
            const err = Math.abs(got[i]! - expected[i]!);
            expect(err).toBeLessThanOrEqual(1 + 1e-2 * scale);
        }
        // 1 + 2^-12 is not a TF32 number. Aligned shapes take the tensor-core
        // epilogue and leave the exact FP32 sum. An odd N may stay on a fused
        // FP32 epilogue when that is the fastest bias kernel.
        if (m % 8 === 0 && n % 8 === 0 && k % 8 === 0) {
            const fp32 = k * value * value + 0.5;
            expect(Math.abs(got[0]! - fp32)).toBeGreaterThan(1e-3);
        }
        release(a, weight, bias, actual, product, reference);
    };
    compare(64, 768, 768);
    compare(64, 768, 3072);
    compare(8, 768, 50257);
}, 30_000);

test("Native CUDA operation chains synchronize at host reads", () => {
    if (!native) return;
    const input = native.alloc(4);
    const middle = native.empty(4);
    const output = native.empty(4);
    const source = new Float32Array([-2, 1, -4, 3]);
    native.copyFromHost(input, source);
    source.fill(99);
    native.mapRelu(middle, [4], [1], input, [4], [1]);
    native.zipAdd(output, [4], [1], middle, [4], [1], middle, [4], [1]);
    expectClose(native.copyToHost(output), [0, 2, 0, 6]);
    for (const storage of [input, middle, output]) native.release(storage);
});

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>) {
    expect(actual.length).toEqual(expected.length);
    for (let i = 0; i < expected.length; i++)
        expect(actual[i]).toBeCloseTo(expected[i]!);
}

function rand(seed: number, n: number): Float32Array {
    const out = new Float32Array(n);
    let s = seed >>> 0;
    for (let i = 0; i < n; i++) {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        out[i] = s / 0x100000000 * 2 - 1;
    }
    return out;
}

test("Conv1d test", () => {
    const input = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4]), [1, 1, 4]));
    const weight = new Tensor(new TensorData(new Float32Array([1, 0, -1]), [1, 1, 3]));
    expectClose(readStorage(input.conv1d(weight).data._storage), [-2, -2, 3, 4]);

    const channels = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [1, 2, 3]));
    const kernel = new Tensor(new TensorData(new Float32Array([1, 1, 1, -1]), [1, 2, 2]));
    expectClose(readStorage(channels.conv1d(kernel).data._storage), [2, 4, 9]);
});

test("Conv2d test", () => {
    const input = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4]), [1, 1, 2, 2]));
    const weight = new Tensor(new TensorData(new Float32Array([1, 0, 0, -1]), [1, 1, 2, 2]));
    expectClose(readStorage(input.conv2d(weight).data._storage), [-3, 2, 3, 4]);
});

test("Conv native matches the TypeScript kernels", () => {
    if (!native) return;
    let conv1Calls = 0;
    let conv2Calls = 0;
    const orig1 = native!.conv1d;
    const orig2 = native!.conv2d;
    native!.conv1d = (...args) => { conv1Calls++; return orig1(...args); };
    native!.conv2d = (...args) => { conv2Calls++; return orig2(...args); };

    try {
        const input = new TensorData(rand(1, 1 * 2 * 4), [1, 2, 4]);
        const weight = new TensorData(rand(2, 3 * 2 * 3), [3, 2, 3]);
        const forward = new Tensor(input).conv1d(new Tensor(weight));
        const expected = new Float32Array(forward.data.size);
        fastConv1d(expected, forward.data._shape, forward.data._stride, readStorage(input._storage), input._shape, input._stride, readStorage(weight._storage), weight._shape, weight._stride, false);
        expectClose(readStorage(forward.data._storage), expected);

        const reversed = conv1d(input, weight, true);
        const expectedReverse = new Float32Array(reversed.size);
        fastConv1d(expectedReverse, reversed._shape, reversed._stride, readStorage(input._storage), input._shape, input._stride, readStorage(weight._storage), weight._shape, weight._stride, true);
        expectClose(readStorage(reversed._storage), expectedReverse);

        const narrow = conv1d(input, weight, false, weight.shape[2]);
        const expectedNarrow = new Float32Array(narrow.size);
        fastConv1d(expectedNarrow, narrow._shape, narrow._stride, readStorage(input._storage), input._shape, input._stride, readStorage(weight._storage), weight._shape, weight._stride, false);
        expectClose(readStorage(narrow._storage), expectedNarrow);

        const strided = native!.alloc(4);
        const stridedInput = native!.alloc(4);
        const stridedWeight = native!.alloc(6);
        native!.copyFromHost(stridedInput, new Float32Array([1, 2, 3, 4]));
        native!.copyFromHost(stridedWeight, new Float32Array([1, 99, 0, 99, -1, 99]));
        native!.conv1d(
            strided, [1, 1, 4], [4, 4, 1],
            stridedInput, [1, 1, 4], [4, 4, 1],
            stridedWeight, [1, 1, 3], [6, 6, 2],
            false,
        );
        expectClose(native!.copyToHost(strided), [-2, -2, 3, 4]);

        const bigIn = new TensorData(rand(3, 2 * 4 * 32), [2, 4, 32]);
        const bigW = new TensorData(rand(4, 4 * 4 * 3), [4, 4, 3]);
        const big = conv1d(bigIn, bigW);
        const expectedBig = new Float32Array(big.size);
        fastConv1d(expectedBig, big._shape, big._stride, readStorage(bigIn._storage), bigIn._shape, bigIn._stride, readStorage(bigW._storage), bigW._shape, bigW._stride, false);
        expectClose(readStorage(big._storage), expectedBig);

        const image = new TensorData(rand(5, 2 * 2 * 8 * 8), [2, 2, 8, 8]);
        const filter = new TensorData(rand(6, 2 * 2 * 3 * 3), [2, 2, 3, 3]);
        const conv = new Tensor(image).conv2d(new Tensor(filter));
        const expectedConv = new Float32Array(conv.data.size);
        fastConv2d(expectedConv, conv.data._shape, conv.data._stride, readStorage(image._storage), image._shape, image._stride, readStorage(filter._storage), filter._shape, filter._stride, false);
        expectClose(readStorage(conv.data._storage), expectedConv);

        const flipped = image.permute(1, 0, 2, 3);
        const flippedWeight = filter.permute(1, 0, 2, 3);
        const backspatial = conv2d(flipped, flippedWeight, true);
        const expectedSpatial = new Float32Array(backspatial.size);
        fastConv2d(expectedSpatial, backspatial._shape, backspatial._stride, readStorage(flipped._storage), flipped._shape, flipped._stride, readStorage(flippedWeight._storage), flippedWeight._shape, flippedWeight._stride, true);
        expectClose(readStorage(backspatial._storage), expectedSpatial);

        expect(conv1Calls).toBeGreaterThan(0);
        expect(conv2Calls).toBeGreaterThan(0);
    } finally {
        native!.conv1d = orig1;
        native!.conv2d = orig2;
    }
});

test("Conv backward matches a finite difference", () => {
    const inputVals = rand(7, 1 * 2 * 5);
    const weightVals = rand(8, 2 * 2 * 3);
    const input = new Tensor(new TensorData(inputVals, [1, 2, 5]));
    const weight = new Tensor(new TensorData(weightVals, [2, 2, 3]));
    input._requiresGrad(true);
    weight._requiresGrad(true);
    input.conv1d(weight).backward();

    const loss = (i: Float32Array, w: Float32Array) => {
        const y = new Tensor(new TensorData(i, [1, 2, 5])).conv1d(new Tensor(new TensorData(w, [2, 2, 3])));
        let sum = 0;
        for (const v of readStorage(y.data._storage)) sum += v;
        return sum;
    };
    const eps = 1e-2;
    const inputGrad = readStorage(input.grad!.data._storage);
    for (let i = 0; i < inputVals.length; i++) {
        const up = Float32Array.from(inputVals);
        const down = Float32Array.from(inputVals);
        up[i] += eps;
        down[i] -= eps;
        expect(inputGrad[i]).toBeCloseTo((loss(up, weightVals) - loss(down, weightVals)) / (2 * eps));
    }
    const weightGrad = readStorage(weight.grad!.data._storage);
    for (let i = 0; i < weightVals.length; i++) {
        const up = Float32Array.from(weightVals);
        const down = Float32Array.from(weightVals);
        up[i] += eps;
        down[i] -= eps;
        expect(weightGrad[i]).toBeCloseTo((loss(inputVals, up) - loss(inputVals, down)) / (2 * eps));
    }
});

test("scatter adds a gradient into the gathered cells", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const out = TensorData.fill([2, 3], 0);
        const indices = new TensorData(new Float32Array([1, 0, 0, 1]), [2, 2]);
        const grad = new TensorData(new Float32Array([1, 2, 3, 4]), [2, 2]);
        scatter(out, indices, grad, 1);
        expect(Array.from(readStorage(out._storage))).toEqual([2, 1, 0, 3, 4, 0]);

        const repeated = TensorData.fill([1, 3], 100);
        scatter(repeated, new TensorData(new Float32Array([0, 0]), [1, 2]), new TensorData(new Float32Array([5, 7]), [1, 2]), 1);
        expect(Array.from(readStorage(repeated._storage))).toEqual([112, 100, 100]);
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("embedding copies table rows selected by token ids", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const stored = new TensorData(new Float32Array([
            0.1, 0.4, 0.7, 1.0, 1.3,
            0.2, 0.5, 0.8, 1.1, 1.4,
            0.3, 0.6, 0.9, 1.2, 1.5,
        ]), [3, 5]);
        const table = stored.permute(1, 0);
        const ids = new TensorData(new Float32Array([4, 1, 4]), [3]);
        const sentence = [1.3, 1.4, 1.5, 0.4, 0.5, 0.6, 1.3, 1.4, 1.5];
        const plain = new TensorData(new Float32Array([
            0.1, 0.2, 0.3,
            0.4, 0.5, 0.6,
            0.7, 0.8, 0.9,
            1.0, 1.1, 1.2,
            1.3, 1.4, 1.5,
        ]), [5, 3]);
        const dense = readStorage(embedding(ids, plain)._storage);
        sentence.forEach((value, i) => expect(dense[i]).toBeCloseTo(value));
        const copied = readStorage(embedding(ids, table)._storage);
        sentence.forEach((value, i) => expect(copied[i]).toBeCloseTo(value));

        const grid = new TensorData(new Float32Array([4, 1, 4, 2]), [2, 2]);
        const batch = [1.3, 1.4, 1.5, 1.3, 1.4, 1.5, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        const copiedBatch = readStorage(embedding(grid.permute(1, 0), table)._storage);
        batch.forEach((value, i) => expect(copiedBatch[i]).toBeCloseTo(value));
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("embedding backward adds repeated token rows", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const ids = new TensorData(new Float32Array([4, 1, 4]), [3]);
        const grad = new TensorData(new Float32Array([
            1, 2, 3,
            4, 5, 6,
            7, 8, 9,
        ]), [3, 3]);
        const expected = [
            0, 0, 0,
            4, 5, 6,
            0, 0, 0,
            0, 0, 0,
            8, 10, 12,
        ];
        const table = new TensorData(new Float32Array(15), [5, 3]);
        embeddingBackward(table, ids, grad);
        expected.forEach((value, i) => expect(readStorage(table._storage)[i]).toBeCloseTo(value));

        const viewed = new TensorData(new Float32Array(15), [3, 5]).permute(1, 0);
        const gradView = new TensorData(new Float32Array([
            1, 4, 7,
            2, 5, 8,
            3, 6, 9,
        ]), [3, 3]).permute(1, 0);
        embeddingBackward(viewed, ids, gradView);
        const logical = readStorage(tocontiguous(viewed)._storage);
        expected.forEach((value, i) => expect(logical[i]).toBeCloseTo(value));
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("layernorm normalizes the last dimension through a strided view", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const stored = new TensorData(new Float32Array([
            1, 2, 3,
            4, 5, 6,
            7, 8, 9,
            10, 11, 12,
        ]), [2, 2, 3]);
        const input = new Tensor(stored.permute(1, 0, 2));
        const gamma = new Tensor(new TensorData(new Float32Array([1.5, -0.5, 2]), [3]));
        const beta = new Tensor(new TensorData(new Float32Array([0.25, 1, -1]), [3]));
        const output = readStorage(input.layernorm(gamma, beta).data._storage);
        const logicalInput = readStorage(tocontiguous(input.data)._storage);

        for (let row = 0; row < 4; row++) {
            const offset = row * 3;
            const mean = (logicalInput[offset]! + logicalInput[offset + 1]! + logicalInput[offset + 2]!) / 3;
            const variance = (
                (logicalInput[offset]! - mean) ** 2 +
                (logicalInput[offset + 1]! - mean) ** 2 +
                (logicalInput[offset + 2]! - mean) ** 2
            ) / 3;
            const invStd = 1 / Math.sqrt(variance + 1e-5);
            const expected = [
                1.5 * (logicalInput[offset]! - mean) * invStd + 0.25,
                -0.5 * (logicalInput[offset + 1]! - mean) * invStd + 1,
                2 * (logicalInput[offset + 2]! - mean) * invStd - 1,
            ];
            expected.forEach((value, col) => expect(output[offset + col]).toBeCloseTo(value));
        }
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("layernorm backward matches finite differences", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const inputValues = new Float32Array([0.3, -1.2, 2.1, 1.5, 0.2, -0.7]);
        const gammaValues = new Float32Array([1.1, -0.4, 0.8]);
        const betaValues = new Float32Array([0.2, -0.3, 0.5]);
        const upstream = new Float32Array([0.5, -1, 0.25, 1.5, 0.75, -0.5]);

        const input = new Tensor(new TensorData(Float32Array.from(inputValues), [2, 3]));
        const gamma = new Tensor(new TensorData(Float32Array.from(gammaValues), [3]));
        const beta = new Tensor(new TensorData(Float32Array.from(betaValues), [3]));
        input._requiresGrad(true);
        gamma._requiresGrad(true);
        beta._requiresGrad(true);
        input.layernorm(gamma, beta).backward(
            new Tensor(new TensorData(Float32Array.from(upstream), [2, 3])),
        );

        const loss = (x: Float32Array, g: Float32Array, b: Float32Array): number => {
            const output = new Tensor(new TensorData(x, [2, 3])).layernorm(
                new Tensor(new TensorData(g, [3])),
                new Tensor(new TensorData(b, [3])),
            );
            const values = readStorage(output.data._storage);
            let total = 0;
            for (let i = 0; i < values.length; i++) total += values[i]! * upstream[i]!;
            return total;
        };
        const finiteDifference = (
            values: Float32Array, index: number,
            evaluate: (changed: Float32Array) => number,
        ): number => {
            const epsilon = 1e-3;
            const up = Float32Array.from(values);
            const down = Float32Array.from(values);
            up[index]! += epsilon;
            down[index]! -= epsilon;
            return (evaluate(up) - evaluate(down)) / (2 * epsilon);
        };

        const inputGrad = readStorage(input.grad!.data._storage);
        for (let i = 0; i < inputValues.length; i++)
            expect(inputGrad[i]).toBeCloseTo(finiteDifference(
                inputValues, i, changed => loss(changed, gammaValues, betaValues),
            ), 2);
        const gammaGrad = readStorage(gamma.grad!.data._storage);
        for (let i = 0; i < gammaValues.length; i++)
            expect(gammaGrad[i]).toBeCloseTo(finiteDifference(
                gammaValues, i, changed => loss(inputValues, changed, betaValues),
            ), 2);
        const betaGrad = readStorage(beta.grad!.data._storage);
        for (let i = 0; i < betaValues.length; i++)
            expect(betaGrad[i]).toBeCloseTo(finiteDifference(
                betaValues, i, changed => loss(inputValues, gammaValues, changed),
            ), 2);
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("softmax and logsoftmax support dimensions, strided views, and fused backward", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const base = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]));
        const strided = base.permute(1, 0);
        const denominator = Math.exp(-2) + Math.exp(-1) + 1;
        const probabilities = [Math.exp(-2) / denominator, Math.exp(-1) / denominator, 1 / denominator];
        const stridedOutput = readStorage(softmax(strided, 0).data._storage);
        probabilities.forEach((value, row) => {
            expect(stridedOutput[row * 2]).toBeCloseTo(value);
            expect(stridedOutput[row * 2 + 1]).toBeCloseTo(value);
        });

        const logOutput = readStorage(logsoftmax(base, -1).data._storage);
        const logProbabilities = probabilities.map(Math.log);
        for (let row = 0; row < 2; row++)
            logProbabilities.forEach(
                (value, col) => expect(logOutput[row * 3 + col]).toBeCloseTo(value),
            );

        const inputValues = new Float32Array([0.3, -1.2, 2.1, 1.5, 0.2, -0.7]);
        const upstream = new Float32Array([0.5, -1, 0.25, 1.5, 0.75, -0.5]);
        const expectedProbabilities: number[] = [];
        for (let row = 0; row < 2; row++) {
            const offset = row * 3;
            const maximum = Math.max(...inputValues.slice(offset, offset + 3));
            const exponentials = Array.from(
                inputValues.slice(offset, offset + 3),
                value => Math.exp(value - maximum),
            );
            const sum = exponentials.reduce((total, value) => total + value, 0);
            expectedProbabilities.push(...exponentials.map(value => value / sum));
        }

        const softmaxInput = new Tensor(new TensorData(Float32Array.from(inputValues), [2, 3]));
        softmaxInput._requiresGrad(true);
        softmax(softmaxInput, 1).backward(
            new Tensor(new TensorData(Float32Array.from(upstream), [2, 3])),
        );
        const softmaxGrad = readStorage(softmaxInput.grad!.data._storage);
        for (let row = 0; row < 2; row++) {
            const offset = row * 3;
            let dot = 0;
            for (let col = 0; col < 3; col++)
                dot += upstream[offset + col]! * expectedProbabilities[offset + col]!;
            for (let col = 0; col < 3; col++)
                expect(softmaxGrad[offset + col]).toBeCloseTo(
                    expectedProbabilities[offset + col]! * (upstream[offset + col]! - dot),
                );
        }

        const logsoftmaxInput = new Tensor(new TensorData(Float32Array.from(inputValues), [2, 3]));
        logsoftmaxInput._requiresGrad(true);
        logsoftmax(logsoftmaxInput, 1).backward(
            new Tensor(new TensorData(Float32Array.from(upstream), [2, 3])),
        );
        const logsoftmaxGrad = readStorage(logsoftmaxInput.grad!.data._storage);
        for (let row = 0; row < 2; row++) {
            const offset = row * 3;
            const gradSum = upstream[offset]! + upstream[offset + 1]! + upstream[offset + 2]!;
            for (let col = 0; col < 3; col++)
                expect(logsoftmaxGrad[offset + col]).toBeCloseTo(
                    upstream[offset + col]! - expectedProbabilities[offset + col]! * gradSum,
                );
        }
    }
    finally {
        setBackendForTesting(previous);
    }
});

test("gelu and sqrt run forward and backward", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const geluInput = new Tensor(new TensorData(new Float32Array([-1, 0, 1, 4]), [4]));
        geluInput._requiresGrad(true);
        const geluResult = geluInput.gelu();
        const geluOutput = readStorage(geluResult.data._storage);
        [-0.15865525, 0, 0.84134475, 3.9998733].forEach(
            (value, index) => expect(geluOutput[index]).toBeCloseTo(value, 5),
        );
        geluResult.backward();
        const geluGrad = readStorage(geluInput.grad!.data._storage);
        const expectedGeluGrad = [-0.08331547, 0.5, 1.08331547, 1.00050365];
        expectedGeluGrad.forEach((value, index) => expect(geluGrad[index]).toBeCloseTo(value, 4));

        const siluInput = new Tensor(new TensorData(new Float32Array([-1, 0, 1, 4]), [4]));
        siluInput._requiresGrad(true);
        const siluResult = siluInput.silu();
        [-0.26894142, 0, 0.73105858, 3.92805516].forEach(
            (value, index) => expect(readStorage(siluResult.data._storage)[index]).toBeCloseTo(value),
        );
        siluResult.backward();
        [0.07232949, 0.5, 0.92767051, 1.05266461].forEach(
            (value, index) => expect(readStorage(siluInput.grad!.data._storage)[index]).toBeCloseTo(value),
        );

        const sqrtInput = new Tensor(new TensorData(new Float32Array([1, 4, 9]), [3]));
        sqrtInput._requiresGrad(true);
        const sqrtOutput = sqrtInput.sqrt();
        expect(Array.from(readStorage(sqrtOutput.data._storage))).toEqual([1, 2, 3]);
        sqrtOutput.backward();
        [0.5, 0.25, 1 / 6].forEach(
            (value, index) => expect(readStorage(sqrtInput.grad!.data._storage)[index]).toBeCloseTo(value),
        );
    }
    finally {
        setBackendForTesting(previous);
    }
});