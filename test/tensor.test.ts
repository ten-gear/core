import { describe, test, expect, vi } from "vitest"
import { Tensor, tensorScope } from "../src/tensor.js"
import { readStorage, TensorData } from "../src/tensor_data";
import { conv1d, conv2d, crossEntropy, embedding, embeddingBackward, logsoftmax, scatter, softmax, tocontiguous } from "../src/tensor_functions.js";
import { fastConv1d, fastConv2d } from "../src/fast_ops.js";
import { loadNativeAddon, native } from "../src/native.js";
import { CpuBackend } from "../src/backend/cpu_backend.js";
import { getBackend, initBackend, setBackendForTesting } from "../src/backend/index.js";

const nativeAddon = await loadNativeAddon();
await initBackend({ backend: nativeAddon ? "native" : "cpu" });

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

test("fused crossEntropy matches mean negative log likelihood", () => {
    const previous = getBackend();
    setBackendForTesting(new CpuBackend());
    try {
        const values = new Float32Array([
            0.2, -0.4, 1.5,
            1.0, 0.3, -1.2,
            -0.7, 0.8, 0.1,
            0.4, 0.4, 2.0,
        ]);
        const labels = [0, 2, 1, 2];
        const rows = 4;
        const vocab = 3;
        const upstream = 2.5;
        let expected = 0;
        const expectedGrad = new Float32Array(values.length);
        for (let row = 0; row < rows; row++) {
            const offset = row * vocab;
            let maximum = -Infinity;
            for (let col = 0; col < vocab; col++)
                maximum = Math.max(maximum, values[offset + col]!);
            let sumExp = 0;
            for (let col = 0; col < vocab; col++)
                sumExp += Math.exp(values[offset + col]! - maximum);
            expected += maximum + Math.log(sumExp) - values[offset + labels[row]!]!;
            for (let col = 0; col < vocab; col++) {
                const probability = Math.exp(values[offset + col]! - maximum) / sumExp;
                expectedGrad[offset + col] = upstream / rows * (probability - (col === labels[row] ? 1 : 0));
            }
        }
        expected /= rows;

        const logits = new Tensor(new TensorData(values, [2, 2, 3]));
        const targets = new Tensor(new TensorData(new Float32Array(labels), [2, 2]));
        logits._requiresGrad(true);
        targets._requiresGrad(true);
        const loss = crossEntropy(logits, targets);
        expect(loss.item()).toBeCloseTo(expected, 5);
        loss.backward(new Tensor(new TensorData(new Float32Array([upstream]), [1])));
        const grad = readStorage(logits.grad!.data._storage);
        for (let i = 0; i < expectedGrad.length; i++)
            expect(grad[i]).toBeCloseTo(expectedGrad[i]!, 5);
        expect(Array.from(readStorage(targets.grad!.data._storage))).toEqual([0, 0, 0, 0]);

        const physical = new Float32Array([0.2, 1.0, -0.4, 0.3, 1.5, -1.2]);
        const strided = new Tensor(new TensorData(physical, [3, 2])).permute(1, 0);
        const stridedTargets = new Tensor(new TensorData(new Float32Array([1, 0]), [2]));
        strided._requiresGrad(true);
        const stridedLoss = crossEntropy(strided, stridedTargets);
        let stridedExpected = 0;
        const logical = [
            [0.2, -0.4, 1.5],
            [1.0, 0.3, -1.2],
        ];
        const stridedLabels = [1, 0];
        for (let row = 0; row < 2; row++) {
            const rowValues = logical[row]!;
            const maximum = Math.max(...rowValues);
            const sumExp = rowValues.reduce((total, value) => total + Math.exp(value - maximum), 0);
            stridedExpected += maximum + Math.log(sumExp) - rowValues[stridedLabels[row]!]!;
        }
        expect(stridedLoss.item()).toBeCloseTo(stridedExpected / 2, 5);
        stridedLoss.backward();
        const stridedGrad = readStorage(strided.grad!.data._storage);
        for (let row = 0; row < 2; row++) {
            const rowValues = logical[row]!;
            const maximum = Math.max(...rowValues);
            const sumExp = rowValues.reduce((total, value) => total + Math.exp(value - maximum), 0);
            for (let col = 0; col < 3; col++) {
                const probability = Math.exp(rowValues[col]! - maximum) / sumExp;
                const expectedValue = (probability - (col === stridedLabels[row] ? 1 : 0)) / 2;
                expect(stridedGrad[row * 3 + col]).toBeCloseTo(expectedValue, 5);
            }
        }

        const vector = new Tensor(new TensorData(new Float32Array([0, 0]), [2]));
        vector._requiresGrad(true);
        const vectorLoss = crossEntropy(vector, new Tensor(new TensorData(new Float32Array([0]), [])));
        expect(vectorLoss.item()).toBeCloseTo(Math.log(2), 5);
        vectorLoss.backward();
        const vectorGrad = readStorage(vector.grad!.data._storage);
        expect(vectorGrad[0]).toBeCloseTo(-0.5, 5);
        expect(vectorGrad[1]).toBeCloseTo(0.5, 5);

        expect(() => crossEntropy(
            new Tensor(new TensorData(new Float32Array([1, 2, 3]), [3])),
            new Tensor(new TensorData(new Float32Array([1.5]), [])),
        )).toThrow(/outside the class dimension/);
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