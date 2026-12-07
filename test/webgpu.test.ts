import { beforeAll, describe, expect, test } from 'vitest';
import { setBackendForTesting } from '../src/backend/index.js';
import { dispatch1d, tryCreateWebGpuBackend, WebGpuBackend } from '../src/backend/webgpu/webgpu_backend.js';
import * as kernels from '../src/backend/webgpu/webgpu_kernels.js';
import { Tensor } from '../src/tensor.js';
import {
    conv1d, embedding, embeddingBackward, flashAttention, gather, logsoftmax, rope, scatter, softmax, tocontiguous, writeTimeSlice,
} from '../src/tensor_functions.js';
import { readStorageAsync, TensorData } from '../src/tensor_data.js';

const backend = await tryCreateWebGpuBackend();

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
    expect(actual.length).toBe(expected.length);
    for (let i = 0; i < expected.length; i++) expect(actual[i]).toBeCloseTo(expected[i]!);
}

function expectNear(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-4): void {
    expect(actual.length).toBe(expected.length);
    let worst = 0, worstIndex = -1;
    for (let i = 0; i < expected.length; i++) {
        const error = Math.abs(actual[i]! - expected[i]!) / Math.max(1, Math.abs(expected[i]!));
        if (!(error <= worst)) {
            worst = error;
            worstIndex = i;
        }
    }
    if (!(worst <= tolerance))
        throw new Error(`index ${worstIndex}: ${actual[worstIndex]} vs ${expected[worstIndex]} (relative error ${worst})`);
}

function random(count: number, seed: number, scale = 1): Float32Array {
    const values = new Float32Array(count);
    let state = seed >>> 0 || 1;
    for (let i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        values[i] = ((state >>> 0) / 4294967296 * 2 - 1) * scale;
    }
    return values;
}

function contiguousStride(shape: number[]): number[] {
    const stride = new Array<number>(shape.length);
    let step = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
        stride[i] = step;
        step *= shape[i]!;
    }
    return stride;
}

function strideOffset(index: number[], stride: number[]): number {
    return index.reduce((sum, value, i) => sum + value * stride[i]!, 0);
}

function forEachIndex(shape: number[], visit: (index: number[], ordinal: number) => void): void {
    const total = shape.reduce((a, b) => a * b, 1);
    const index = new Array<number>(shape.length).fill(0);
    for (let ordinal = 0; ordinal < total; ordinal++) {
        let rest = ordinal;
        for (let i = shape.length - 1; i >= 0; i--) {
            index[i] = rest % shape[i]!;
            rest = Math.floor(rest / shape[i]!);
        }
        visit(index, ordinal);
    }
}

function upload(values: Float32Array) {
    const storage = backend!.alloc(values.length);
    backend!.copyFromHost(storage, values);
    return storage;
}

async function validated<T>(run: () => T | Promise<T>): Promise<T> {
    backend!.device.pushErrorScope('validation');
    const result = await run();
    await backend!.synchronize();
    const error = await backend!.device.popErrorScope();
    expect(error?.message ?? null).toBeNull();
    return result;
}

// [..., m, k] @ [..., k, n] read through arbitrary strides into a contiguous result.
function referenceMatmul(
    aValues: Float32Array, aShape: number[], aStride: number[],
    bValues: Float32Array, bShape: number[], bStride: number[],
): Float32Array {
    const rank = aShape.length;
    const m = aShape[rank - 2]!, k = aShape[rank - 1]!, n = bShape[rank - 1]!;
    const batchShape = aShape.slice(0, rank - 2);
    const batch = batchShape.reduce((x, y) => x * y, 1);
    const result = new Float32Array(batch * m * n);
    forEachIndex(batchShape, (index, ordinal) => {
        const aBase = strideOffset(index, aStride), bBase = strideOffset(index, bStride);
        for (let i = 0; i < m; i++) {
            for (let j = 0; j < n; j++) {
                let sum = 0;
                for (let t = 0; t < k; t++) {
                    sum += aValues[aBase + i * aStride[rank - 2]! + t * aStride[rank - 1]!]!
                        * bValues[bBase + t * bStride[rank - 2]! + j * bStride[rank - 1]!]!;
                }
                result[(ordinal * m + i) * n + j] = sum;
            }
        }
    });
    return result;
}

function forEachSlice(shape: number[], dim: number, visit: (positions: (stride: number[]) => number[]) => void): void {
    forEachIndex(shape.map((size, i) => i === dim ? 1 : size), index => visit(stride =>
        Array.from({ length: shape[dim]! }, (_, j) => strideOffset(index.map((v, i) => i === dim ? j : v), stride))));
}

function referenceSoftmax(values: Float32Array, shape: number[], stride: number[], dim: number, logarithmic: boolean): Float32Array {
    const result = new Float32Array(shape.reduce((x, y) => x * y, 1)), outStride = contiguousStride(shape);
    forEachSlice(shape, dim, positions => {
        const xs = positions(stride).map(p => values[p]!), outs = positions(outStride);
        const maximum = Math.max(...xs), sum = xs.reduce((total, x) => total + Math.exp(x - maximum), 0);
        xs.forEach((x, j) => result[outs[j]!] = logarithmic ? x - maximum - Math.log(sum) : Math.exp(x - maximum) / sum);
    });
    return result;
}

function referenceSoftmaxBackward(out: Float32Array, upstream: Float32Array, shape: number[], dim: number, logarithmic: boolean): Float32Array {
    const result = new Float32Array(out.length);
    forEachSlice(shape, dim, positions => {
        const slots = positions(contiguousStride(shape));
        const total = slots.reduce((sum, p) => sum + upstream[p]! * (logarithmic ? 1 : out[p]!), 0);
        for (const p of slots)
            result[p] = logarithmic ? upstream[p]! - Math.exp(out[p]!) * total : out[p]! * (upstream[p]! - total);
    });
    return result;
}

function referenceRope(values: Float32Array, shape: number[], stride: number[],
    sin: Float32Array, cos: Float32Array, offset: number, backward: boolean): Float32Array {
    const rank = shape.length, half = shape[rank - 1]! / 2, outStride = contiguousStride(shape);
    const result = new Float32Array(shape.reduce((x, y) => x * y, 1));
    const sign = backward ? -1 : 1;
    forEachIndex([...shape.slice(0, -1), half], index => {
        const col = index[rank - 1]!, trig = (index[rank - 2]! + offset) * half + col;
        const input = strideOffset(index, stride), out = strideOffset(index, outStride);
        const x0 = values[input]!, x1 = values[input + half * stride[rank - 1]!]!;
        result[out] = x0 * cos[trig]! - sign * x1 * sin[trig]!;
        result[out + half] = x1 * cos[trig]! + sign * x0 * sin[trig]!;
    });
    return result;
}

describe('WebGPU dispatch1d', () => {
    test('keeps small workgroup counts 1D and splits counts above the per-dimension limit into 2D', () => {
        expect(dispatch1d(0)).toEqual([0, 0]);
        expect(dispatch1d(1)).toEqual([1, 1]);
        expect(dispatch1d(65535)).toEqual([65535, 1]);
        expect(dispatch1d(65536)).toEqual([65535, 2]);
        expect(dispatch1d(65535 * 3 + 1)).toEqual([65535, 4]);
        expect(dispatch1d(4, 4)).toEqual([4, 1]);
        expect(dispatch1d(8, 4)).toEqual([4, 2]);
        expect(dispatch1d(10, 4)).toEqual([4, 3]);
        expect(() => dispatch1d(17, 4)).toThrow();
    });
});

describe.skipIf(!backend)('WebGPU backend', () => {
    beforeAll(() => setBackendForTesting(backend as WebGpuBackend));

    test('keeps chained map, zip, and reduce operations on device', async () => {
        const input = new Tensor(new TensorData(new Float32Array([-2, 1, -4, 3]), [2, 2]));
        const result = input.relu().add(2).mul(input.relu()).sum(1);
        expectClose(await result.toFloat32(), [3, 15]);
    });

    test('supports broadcast and permuted views', async () => {
        const a = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]));
        const b = new Tensor(new TensorData(new Float32Array([10, 20]), [2, 1]));
        expectClose(await a.add(b).toFloat32(), [11, 12, 13, 24, 25, 26]);
        expectClose(await a.permute(1, 0).tocontiguous().toFloat32(), [1, 4, 2, 5, 3, 6]);
    });

    test('covers unary, comparison, and reduction operators', async () => {
        const a = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4]), [2, 2]));
        expectClose(await a.neg().exp().toFloat32(), [Math.exp(-1), Math.exp(-2), Math.exp(-3), Math.exp(-4)]);
        expectClose(await a.sigmoid().toFloat32(), [0.7310586, 0.880797, 0.952574, 0.982014]);
        expectClose(await a.gelu().toFloat32(), [0.8413447, 1.9544997, 2.9959503, 3.9998733]);
        expectClose(await a.silu().toFloat32(), [0.7310586, 1.7615942, 2.8577224, 3.9280552]);
        expectClose(await a.sqrt().toFloat32(), [1, Math.sqrt(2), Math.sqrt(3), 2]);
        expectClose(await a.sub(2).div(2).toFloat32(), [-0.5, 0, 0.5, 1]);
        expectClose(await a.lt(3).toFloat32(), [1, 1, 0, 0]);
        expectClose(await a.eq(3).toFloat32(), [0, 0, 1, 0]);
        expectClose(await a.max(1).toFloat32(), [2, 4]);

        const geluInput = new Tensor(new TensorData(new Float32Array([-1, 0, 1, 4]), [4]));
        geluInput._requiresGrad(true);
        geluInput.gelu().backward();
        expectClose(await geluInput.grad!.toFloat32(), [-0.08331547, 0.5, 1.08331547, 1.00050365]);

        const siluInput = new Tensor(new TensorData(new Float32Array([-1, 0, 1, 4]), [4]));
        siluInput._requiresGrad(true);
        siluInput.silu().backward();
        expectClose(await siluInput.grad!.toFloat32(), [0.07232949, 0.5, 0.92767051, 1.05266461]);
    });

    test('runs tiled matmul and convolution', async () => {
        const a = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]));
        const b = new Tensor(new TensorData(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2]));
        expectClose(await a.matmul(b).toFloat32(), [58, 64, 139, 154]);

        const input = new TensorData(new Float32Array([1, 2, 3, 4]), [1, 1, 4]);
        const weight = new TensorData(new Float32Array([1, 0, -1]), [1, 1, 3]);
        expectClose(await readStorageAsync(conv1d(input, weight)._storage), [-2, -2, 3, 4]);
    });

    test('runs matmul backward through strided views', async () => {
        const a = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]));
        const b = new Tensor(new TensorData(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2]));
        a._requiresGrad(true);
        b._requiresGrad(true);
        a.matmul(b).sum(0).sum(1).backward();
        expectClose(await a.grad!.toFloat32(), [15, 19, 23, 15, 19, 23]);
        expectClose(await b.grad!.toFloat32(), [5, 5, 7, 7, 9, 9]);
    });

    test('updates parameters with SGD kernels', async () => {
        const param = backend!.alloc(3);
        const grad = backend!.alloc(3);
        backend!.copyFromHost(param, new Float32Array([1, 2, 3]));
        backend!.copyFromHost(grad, new Float32Array([0.5, -1, 2]));
        backend!.sgd(param, [3], [1], grad, [3], [1], 0.1);
        expectClose(await backend!.copyToHostAsync(param), [0.95, 2.1, 2.8]);
        backend!.release(param);
        backend!.release(grad);
    });

    test('updates parameters and moments with AdamW', async () => {
        const param = backend!.alloc(3);
        const grad = backend!.alloc(3);
        const m = backend!.alloc(3, 0);
        const v = backend!.alloc(3, 0);
        backend!.copyFromHost(param, new Float32Array([1, 2, 3]));
        backend!.copyFromHost(grad, new Float32Array([0.5, -1, 2]));
        backend!.adamw(param, [3], [1], grad, [3], [1], m, [3], [1], v, [3], [1], 0.1, 0.9, 0.999, 1e-8, 0.01, 1);
        expectClose(await backend!.copyToHostAsync(param), [0.899, 2.098, 2.897]);
        expectClose(await backend!.copyToHostAsync(m), [0.05, -0.1, 0.2]);
        expectClose(await backend!.copyToHostAsync(v), [0.00025, 0.001, 0.004]);
        backend!.release(param);
        backend!.release(grad);
        backend!.release(m);
        backend!.release(v);
    });

    test('gathers through strided index and value views', async () => {
        const values = new TensorData(new Float32Array([10, 11, 12, 20, 21, 22]), [2, 3]);
        const indices = new TensorData(new Float32Array([1, 0, 0, 1]), [2, 2]);
        expectClose(await readStorageAsync(gather(indices, values, 1)._storage), [11, 10, 20, 21]);

        const column = new TensorData(new Float32Array([0, 1, 2, 0]), [2, 2]);
        expectClose(await readStorageAsync(gather(column, values.permute(1, 0), 0)._storage), [10, 21, 12, 20]);

        const wide = new TensorData(new Float32Array([1, 0, 2, 0, 1, 1]), [2, 3]);
        const table = new TensorData(new Float32Array([10, 20, 11, 21, 12, 22, 13, 23]), [4, 2]);
        expectClose(await readStorageAsync(gather(wide.permute(1, 0), table, 0)._storage), [11, 20, 10, 21, 12, 21]);

        const out = backend!.alloc(4);
        const indexStorage = backend!.alloc(4);
        const valueStorage = backend!.alloc(6);
        backend!.copyFromHost(indexStorage, new Float32Array([1, 0, 0, 1]));
        backend!.copyFromHost(valueStorage, new Float32Array([10, 11, 12, 20, 21, 22]));
        backend!.gather(out, [2, 2], [1, 2], indexStorage, [2, 2], [2, 1], valueStorage, [2, 3], [3, 1], 1);
        expectClose(await backend!.copyToHostAsync(out), [11, 20, 10, 21]);
        backend!.release(out);
        backend!.release(indexStorage);
        backend!.release(valueStorage);
    });

    test('scatter-adds duplicate gradient entries', async () => {
        const indices = new TensorData(new Float32Array([1, 0, 0, 1]), [2, 2]);
        const grad = new TensorData(new Float32Array([1, 2, 3, 4]), [2, 2]);
        const out = TensorData.fill([2, 3], 0);
        scatter(out, indices, grad, 1);
        expectClose(await readStorageAsync(out._storage), [2, 1, 0, 3, 4, 0]);

        const flipped = TensorData.fill([2, 3], 0);
        scatter(flipped, indices, grad.permute(1, 0), 1);
        expectClose(await readStorageAsync(flipped._storage), [3, 1, 0, 2, 4, 0]);

        const repeated = TensorData.fill([1, 3], 100);
        scatter(repeated, new TensorData(new Float32Array([0, 0]), [1, 2]), new TensorData(new Float32Array([5, 7]), [1, 2]), 1);
        expectClose(await readStorageAsync(repeated._storage), [112, 100, 100]);
    });

    test('embedding copies rows through a strided table', async () => {
        const stored = new TensorData(new Float32Array([
            0.1, 0.4, 0.7, 1.0, 1.3,
            0.2, 0.5, 0.8, 1.1, 1.4,
            0.3, 0.6, 0.9, 1.2, 1.5,
        ]), [3, 5]);
        const table = stored.permute(1, 0);
        const ids = new TensorData(new Float32Array([4, 1, 4]), [3]);
        const plain = new TensorData(new Float32Array([
            0.1, 0.2, 0.3,
            0.4, 0.5, 0.6,
            0.7, 0.8, 0.9,
            1.0, 1.1, 1.2,
            1.3, 1.4, 1.5,
        ]), [5, 3]);
        expectClose(await readStorageAsync(embedding(ids, plain)._storage), [
            1.3, 1.4, 1.5, 0.4, 0.5, 0.6, 1.3, 1.4, 1.5,
        ]);
        expectClose(await readStorageAsync(embedding(ids, table)._storage), [
            1.3, 1.4, 1.5, 0.4, 0.5, 0.6, 1.3, 1.4, 1.5,
        ]);

        const grid = new TensorData(new Float32Array([4, 1, 4, 2]), [2, 2]);
        expectClose(await readStorageAsync(embedding(grid.permute(1, 0), table)._storage), [
            1.3, 1.4, 1.5, 1.3, 1.4, 1.5,
            0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
        ]);
    });

    test('embedding backward adds repeated token rows', async () => {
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
        expectClose(await readStorageAsync(table._storage), expected);

        const viewed = new TensorData(new Float32Array(15), [3, 5]).permute(1, 0);
        const gradView = new TensorData(new Float32Array([
            1, 4, 7,
            2, 5, 8,
            3, 6, 9,
        ]), [3, 3]).permute(1, 0);
        embeddingBackward(viewed, ids, gradView);
        expectClose(await readStorageAsync(tocontiguous(viewed)._storage), expected);
    });

    test('runs layernorm forward and backward on the last dimension', async () => {
        const inputValues = new Float32Array([0.3, -1.2, 2.1, 1.5, 0.2, -0.7]);
        const gammaValues = new Float32Array([1.1, -0.4, 0.8]);
        const betaValues = new Float32Array([0.2, -0.3, 0.5]);
        const upstream = new Float32Array([0.5, -1, 0.25, 1.5, 0.75, -0.5]);
        const expectedOutput = new Float32Array(6);
        const expectedInputGrad = new Float32Array(6);
        const expectedGammaGrad = new Float32Array(3);
        const expectedBetaGrad = new Float32Array(3);

        for (let row = 0; row < 2; row++) {
            const base = row * 3;
            const mean = (inputValues[base]! + inputValues[base + 1]! + inputValues[base + 2]!) / 3;
            const variance = (
                (inputValues[base]! - mean) ** 2 +
                (inputValues[base + 1]! - mean) ** 2 +
                (inputValues[base + 2]! - mean) ** 2
            ) / 3;
            const invStd = 1 / Math.sqrt(variance + 1e-5);
            let sumQ = 0;
            let sumQXHat = 0;
            for (let col = 0; col < 3; col++) {
                const index = base + col;
                const xHat = (inputValues[index]! - mean) * invStd;
                const q = upstream[index]! * gammaValues[col]!;
                expectedOutput[index] = gammaValues[col]! * xHat + betaValues[col]!;
                expectedGammaGrad[col]! += upstream[index]! * xHat;
                expectedBetaGrad[col]! += upstream[index]!;
                sumQ += q;
                sumQXHat += q * xHat;
            }
            for (let col = 0; col < 3; col++) {
                const index = base + col;
                const xHat = (inputValues[index]! - mean) * invStd;
                const q = upstream[index]! * gammaValues[col]!;
                expectedInputGrad[index] = invStd * (q - sumQ / 3 - xHat * sumQXHat / 3);
            }
        }

        const input = new Tensor(new TensorData(inputValues, [1, 2, 3]));
        const gamma = new Tensor(new TensorData(gammaValues, [3]));
        const beta = new Tensor(new TensorData(betaValues, [3]));
        input._requiresGrad(true);
        gamma._requiresGrad(true);
        beta._requiresGrad(true);
        const output = input.layernorm(gamma, beta);
        expectClose(await output.toFloat32(), expectedOutput);
        output.backward(new Tensor(new TensorData(upstream, [1, 2, 3])));
        expectClose(await input.grad!.toFloat32(), expectedInputGrad);
        expectClose(await gamma.grad!.toFloat32(), expectedGammaGrad);
        expectClose(await beta.grad!.toFloat32(), expectedBetaGrad);
    });

    test('runs softmax and logsoftmax forward and backward', async () => {
        const values = new Float32Array([0.3, -1.2, 2.1, 1.5, 0.2, -0.7]);
        const upstream = new Float32Array([0.5, -1, 0.25, 1.5, 0.75, -0.5]);
        const probabilities = new Float32Array(6);
        const softmaxGrad = new Float32Array(6);
        const logsoftmaxGrad = new Float32Array(6);
        for (let row = 0; row < 2; row++) {
            const offset = row * 3;
            const maximum = Math.max(values[offset]!, values[offset + 1]!, values[offset + 2]!);
            let sum = 0;
            for (let col = 0; col < 3; col++)
                sum += probabilities[offset + col] = Math.exp(values[offset + col]! - maximum);
            let dot = 0;
            let gradSum = 0;
            for (let col = 0; col < 3; col++) {
                probabilities[offset + col]! /= sum;
                dot += upstream[offset + col]! * probabilities[offset + col]!;
                gradSum += upstream[offset + col]!;
            }
            for (let col = 0; col < 3; col++) {
                softmaxGrad[offset + col] =
                    probabilities[offset + col]! * (upstream[offset + col]! - dot);
                logsoftmaxGrad[offset + col] =
                    upstream[offset + col]! - probabilities[offset + col]! * gradSum;
            }
        }

        const softmaxInput = new Tensor(new TensorData(Float32Array.from(values), [2, 3]));
        softmaxInput._requiresGrad(true);
        const softmaxOutput = softmax(softmaxInput, -1);
        expectClose(await softmaxOutput.toFloat32(), probabilities);
        softmaxOutput.backward(new Tensor(new TensorData(Float32Array.from(upstream), [2, 3])));
        expectClose(await softmaxInput.grad!.toFloat32(), softmaxGrad);

        const logsoftmaxInput = new Tensor(new TensorData(Float32Array.from(values), [2, 3]));
        logsoftmaxInput._requiresGrad(true);
        const logsoftmaxOutput = logsoftmax(logsoftmaxInput, 1);
        expectClose(await logsoftmaxOutput.exp().toFloat32(), probabilities);
        logsoftmaxOutput.backward(new Tensor(new TensorData(Float32Array.from(upstream), [2, 3])));
        expectClose(await logsoftmaxInput.grad!.toFloat32(), logsoftmaxGrad);

        const strided = new Tensor(
            new TensorData(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]),
        ).permute(1, 0);
        const denominator = Math.exp(-2) + Math.exp(-1) + 1;
        const dimProbabilities = [Math.exp(-2), Math.exp(-1), 1].map(value => value / denominator);
        expectClose(await softmax(strided, 0).toFloat32(), [
            dimProbabilities[0]!, dimProbabilities[0]!,
            dimProbabilities[1]!, dimProbabilities[1]!,
            dimProbabilities[2]!, dimProbabilities[2]!,
        ]);
    });

    test('runs RoPE forward and backward with an offset', async () => {
        const input = new Tensor(new TensorData(
            new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]), [1, 2, 4],
        ));
        const sin = new Tensor(new TensorData(
            new Float32Array([0, 0, 1, 0, 0, 1]), [3, 2],
        ));
        const cos = new Tensor(new TensorData(
            new Float32Array([1, 1, 0, 1, 1, 0]), [3, 2],
        ));
        input._requiresGrad(true);

        const output = rope(input, sin, cos, 1);
        expectClose(await output.toFloat32(), [-3, 2, 1, 4, 5, -8, 7, 6]);
        output.backward(new Tensor(TensorData.fill([1, 2, 4], 1)));
        expectClose(await input.grad!.toFloat32(), [1, 1, -1, 1, 1, 1, 1, -1]);
    });

    test('runs fused causal attention forward and backward', async () => {
        const headDim = 32;
        const queryValues = new Float32Array(2 * headDim);
        const keyValues = new Float32Array(2 * headDim);
        const valueValues = new Float32Array(2 * headDim);
        const gradValues = new Float32Array(2 * headDim);
        queryValues[0] = 1;
        queryValues[headDim] = 2;
        keyValues[0] = 1;
        keyValues[headDim] = -1;
        valueValues[0] = 3;
        valueValues[headDim] = 5;
        gradValues[0] = 1;
        gradValues[headDim] = 1;

        const query = new Tensor(new TensorData(queryValues, [1, 1, 2, headDim]));
        const key = new Tensor(new TensorData(keyValues, [1, 1, 2, headDim]));
        const value = new Tensor(new TensorData(valueValues, [1, 1, 2, headDim]));
        query._requiresGrad(true);
        key._requiresGrad(true);
        value._requiresGrad(true);
        backend!.device.pushErrorScope('validation');
        const output = flashAttention(query, key, value, true, 1);
        const validationError = await backend!.device.popErrorScope();
        expect(validationError?.message ?? null).toBeNull();

        const a = Math.exp(2) / (Math.exp(2) + Math.exp(-2));
        const b = 1 - a;
        const expectedOutput = new Float32Array(2 * headDim);
        expectedOutput[0] = 3;
        expectedOutput[headDim] = 3 * a + 5 * b;
        expectClose(await output.toFloat32(), expectedOutput);

        backend!.device.pushErrorScope('validation');
        output.backward(new Tensor(new TensorData(gradValues, [1, 1, 2, headDim])));
        const backwardValidationError = await backend!.device.popErrorScope();
        expect(backwardValidationError?.message ?? null).toBeNull();
        const expectedGradQuery = new Float32Array(2 * headDim);
        const expectedGradKey = new Float32Array(2 * headDim);
        const expectedGradValue = new Float32Array(2 * headDim);
        expectedGradQuery[headDim] = -4 * a * b;
        expectedGradKey[0] = -4 * a * b;
        expectedGradKey[headDim] = 4 * a * b;
        expectedGradValue[0] = 1 + a;
        expectedGradValue[headDim] = b;
        expectClose(await query.grad!.toFloat32(), expectedGradQuery);
        expectClose(await key.grad!.toFloat32(), expectedGradKey);
        expectClose(await value.grad!.toFloat32(), expectedGradValue);
    });

    test('streams multiple attention tiles without materializing scores', async () => {
        const time = 9, headDim = 64;
        const values = new Float32Array(time * headDim);
        for (let row = 0; row < time; row++)
            values.fill(row, row * headDim, (row + 1) * headDim);
        const zeros = new Float32Array(time * headDim);
        const query = new Tensor(new TensorData(zeros, [1, 1, time, headDim]));
        const key = new Tensor(new TensorData(Float32Array.from(zeros), [1, 1, time, headDim]));
        const value = new Tensor(new TensorData(values, [1, 1, time, headDim]));
        const output = await flashAttention(query, key, value, true).toFloat32();
        for (let row = 0; row < time; row++)
            for (let feature = 0; feature < headDim; feature++)
                expect(output[row * headDim + feature]).toBeCloseTo(row / 2);
    });

    test('reuses pooled buffers without violating queue order', async () => {
        const first = backend!.alloc(4, 7);
        const firstBuffer = first.buffer;
        backend!.release(first);
        const second = backend!.alloc(4, 0);
        expect(second.buffer).toBe(firstBuffer);
        expectClose(await backend!.copyToHostAsync(second), [0, 0, 0, 0]);
        backend!.release(second);
    });

    test('readback cleanup does not destroy parameters for later submits', async () => {
        const input = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4]), [4]));
        const first = input.add(1);
        const readback = first.toFloat32();
        let later = input;
        for (let i = 0; i < 20; i++) later = later.mul(1.01).add(0.25);
        expectClose(await readback, [2, 3, 4, 5]);
        const values = await later.toFloat32();
        expect(values.every(Number.isFinite)).toBe(true);
    });

    test('preserves queue order across batched dispatches, copyFromHost, fill(0), and concurrent readbacks', async () => {
        const a = backend!.alloc(4);
        const b = backend!.alloc(4);
        const out1 = backend!.alloc(4);
        const out2 = backend!.alloc(4);
        backend!.copyFromHost(a, new Float32Array([1, 2, 3, 4]));
        backend!.copyFromHost(b, new Float32Array([10, 20, 30, 40]));
        // Buffered compute reading `a` and `b` before `copyFromHost` overwrites `a`.
        backend!.zip('add', out1, [4], [1], a, [4], [1], b, [4], [1]);
        backend!.copyFromHost(a, new Float32Array([100, 200, 300, 400]));
        const pooledBuffer = b.buffer;
        backend!.release(b);
        const zeroed = backend!.alloc(4, 0);
        expect(zeroed.buffer).toBe(pooledBuffer);
        backend!.zip('add', out2, [4], [1], a, [4], [1], zeroed, [4], [1]);

        const [first, second] = await Promise.all([
            backend!.copyToHostAsync(out1),
            backend!.copyToHostAsync(out2),
        ]);
        expectClose(first, [11, 22, 33, 44]);
        expectClose(second, [100, 200, 300, 400]);

        backend!.release(a);
        backend!.release(zeroed);
        backend!.release(out1);
        backend!.release(out2);
    });

    test('runs in-place aligned map and zip without WebGPU validation errors', async () => {
        backend!.device.pushErrorScope('validation');

        const reluTensor = new Tensor(new TensorData(new Float32Array([-2, 0, 3, -5]), [4]));
        reluTensor.relu_();

        const left = new Tensor(new TensorData(new Float32Array([1, 2, 3, 4]), [4]));
        const delta = new Tensor(new TensorData(new Float32Array([10, 20, 30, 40]), [4]));
        const scale = new Tensor(new TensorData(new Float32Array([2, 0.5, -1, 0]), [4]));
        left.add_(delta).mul_(scale);

        const selfAlias = new Tensor(new TensorData(new Float32Array([1, -2, 3.5, 4]), [4]));
        selfAlias.add_(selfAlias);

        const lhs = backend!.alloc(4);
        const rhs = backend!.alloc(4);
        backend!.copyFromHost(lhs, new Float32Array([10, 20, 30, 40]));
        backend!.copyFromHost(rhs, new Float32Array([1, 2, 3, 4]));
        // Right-operand aliasing with non-commutative sub: rhs = lhs - rhs.
        backend!.zip('sub', rhs, [4], [1], lhs, [4], [1], rhs, [4], [1]);

        // Non-aligned aliasing (transpose) must fall back to a temporary buffer cleanly.
        const trans = backend!.alloc(4);
        backend!.copyFromHost(trans, new Float32Array([1, 2, 3, 4]));
        backend!.map('neg', trans, [2, 2], [2, 1], trans, [2, 2], [1, 2]);

        await backend!.synchronize();
        const validationError = await backend!.device.popErrorScope();
        expect(validationError?.message ?? null).toBeNull();

        expectClose(await reluTensor.toFloat32(), [0, 0, 3, 0]);
        expectClose(await left.toFloat32(), [22, 11, -33, 0]);
        expectClose(await selfAlias.toFloat32(), [2, -4, 7, 8]);
        expectClose(await backend!.copyToHostAsync(rhs), [9, 18, 27, 36]);
        expectClose(await backend!.copyToHostAsync(trans), [-1, -3, -2, -4]);

        backend!.release(lhs);
        backend!.release(rhs);
        backend!.release(trans);
    });

    test('executes 2D workgroup dispatch above 65,535 workgroups', async () => {
        const rows = 65536;
        const host = new Float32Array(rows * 2);
        for (let r = 0; r < rows; r++) {
            host[r * 2] = r % 17;
            host[r * 2 + 1] = 1;
        }
        const input = backend!.alloc(rows * 2);
        const reduced = backend!.alloc(rows);
        const soft = backend!.alloc(rows * 2);
        backend!.copyFromHost(input, host);

        backend!.device.pushErrorScope('validation');
        backend!.reduce('sum', reduced, [rows, 1], [1, 1], input, [rows, 2], [2, 1], 1);
        backend!.softmax(soft, [rows, 2], [2, 1], input, [rows, 2], [2, 1], 1);
        await backend!.synchronize();
        const validationError = await backend!.device.popErrorScope();
        expect(validationError?.message ?? null).toBeNull();

        const reducedHost = await backend!.copyToHostAsync(reduced);
        const softHost = await backend!.copyToHostAsync(soft);
        for (const r of [0, 1, 65534, 65535]) {
            const x0 = r % 17;
            expect(reducedHost[r]).toBeCloseTo(x0 + 1);
            const e0 = Math.exp(x0 - Math.max(x0, 1));
            const e1 = Math.exp(1 - Math.max(x0, 1));
            expect(softHost[r * 2]).toBeCloseTo(e0 / (e0 + e1));
            expect(softHost[r * 2 + 1]).toBeCloseTo(e1 / (e0 + e1));
        }

        backend!.release(input);
        backend!.release(reduced);
        backend!.release(soft);
    });
});

interface AttentionCase {
    batches: number; heads: number; time: number; kvLen: number; headDim: number;
    causal: boolean; offset: number; scale: number;
}

// Inputs are [batch, heads, time, headDim] read through strides; results are contiguous.
function referenceAttention(c: AttentionCase,
    query: Float32Array, queryStride: number[], key: Float32Array, keyStride: number[],
    value: Float32Array, valueStride: number[]) {
    const { batches, heads, time, kvLen, headDim, causal, offset, scale } = c;
    const out = new Float32Array(batches * heads * time * headDim);
    const lse = new Float32Array(batches * heads * time);
    const probabilities = new Float32Array(batches * heads * time * kvLen);
    const at = (stride: number[], b: number, h: number, t: number, f: number) =>
        b * stride[0]! + h * stride[1]! + t * stride[2]! + f * stride[3]!;
    for (let b = 0; b < batches; b++) for (let h = 0; h < heads; h++) for (let i = 0; i < time; i++) {
        const scores = new Float64Array(kvLen).fill(-Infinity);
        for (let j = 0; j < kvLen; j++) {
            if (causal && j > i + offset) continue;
            let dot = 0;
            for (let f = 0; f < headDim; f++) dot += query[at(queryStride, b, h, i, f)]! * key[at(keyStride, b, h, j, f)]!;
            scores[j] = dot * scale;
        }
        const maximum = Math.max(...scores);
        let sum = 0;
        for (let j = 0; j < kvLen; j++) sum += Math.exp(scores[j]! - maximum);
        const row = (b * heads + h) * time + i;
        lse[row] = maximum + Math.log(sum);
        for (let j = 0; j < kvLen; j++) probabilities[row * kvLen + j] = Math.exp(scores[j]! - maximum) / sum;
        for (let f = 0; f < headDim; f++) {
            let total = 0;
            for (let j = 0; j < kvLen; j++) total += probabilities[row * kvLen + j]! * value[at(valueStride, b, h, j, f)]!;
            out[row * headDim + f] = total;
        }
    }
    return { out, lse, probabilities };
}

// Contiguous inputs, time == kvLen.
function referenceAttentionBackward(c: AttentionCase,
    query: Float32Array, key: Float32Array, value: Float32Array, gradOut: Float32Array) {
    const { batches, heads, time, headDim, scale } = c;
    const stride = contiguousStride([batches, heads, time, headDim]);
    const { out, probabilities } = referenceAttention(c, query, stride, key, stride, value, stride);
    const gradQuery = new Float32Array(query.length);
    const gradKey = new Float32Array(key.length);
    const gradValue = new Float32Array(value.length);
    for (let bh = 0; bh < batches * heads; bh++) {
        const base = bh * time * headDim;
        for (let i = 0; i < time; i++) {
            const row = bh * time + i;
            let delta = 0;
            for (let f = 0; f < headDim; f++) delta += out[base + i * headDim + f]! * gradOut[base + i * headDim + f]!;
            for (let j = 0; j < time; j++) {
                const probability = probabilities[row * time + j]!;
                if (probability === 0) continue;
                let gradProbability = 0;
                for (let f = 0; f < headDim; f++) gradProbability += gradOut[base + i * headDim + f]! * value[base + j * headDim + f]!;
                const gradScore = probability * (gradProbability - delta);
                for (let f = 0; f < headDim; f++) {
                    gradValue[base + j * headDim + f]! += probability * gradOut[base + i * headDim + f]!;
                    gradQuery[base + i * headDim + f]! += scale * gradScore * key[base + j * headDim + f]!;
                    gradKey[base + j * headDim + f]! += scale * gradScore * query[base + i * headDim + f]!;
                }
            }
        }
    }
    return { out, gradQuery, gradKey, gradValue };
}

describe.skipIf(!backend)('WebGPU kernel fast paths', () => {
    beforeAll(() => setBackendForTesting(backend as WebGpuBackend));

    async function checkMatmul(
        aShape: number[], aStride: number[], aStorageSize: number,
        bShape: number[], bStride: number[], bStorageSize: number, seed: number,
    ): Promise<void> {
        const rank = aShape.length;
        const outShape = [...aShape.slice(0, rank - 1), bShape[rank - 1]!];
        const outSize = outShape.reduce((x, y) => x * y, 1);
        const aValues = random(aStorageSize, seed), bValues = random(bStorageSize, seed + 1);
        const a = upload(aValues), b = upload(bValues), out = backend!.alloc(outSize, Number.NaN);
        await validated(() => backend!.matmul(out, outShape, contiguousStride(outShape),
            a, aShape, aStride, b, bShape, bStride));
        expectNear(await backend!.copyToHostAsync(out),
            referenceMatmul(aValues, aShape, aStride, bValues, bShape, bStride));
        backend!.release(a);
        backend!.release(b);
        backend!.release(out);
    }

    test('matmul GEMV handles m = 1 and m = 4 with row-major B', async () => {
        for (const m of [1, 2, 4]) {
            await checkMatmul([m, 67], [67, 1], m * 67, [67, 130], [130, 1], 67 * 130, 10 + m);
            await checkMatmul([m, 64], [64, 1], m * 64, [64, 256], [256, 1], 64 * 256, 20 + m);
        }
    });

    test('matmul GEMV handles transposed B with scalar and vec4 loads', async () => {
        for (const m of [1, 3, 4]) {
            // B is a [k, n] view of a row-major [n, k] weight.
            await checkMatmul([m, 68], [68, 1], m * 68, [68, 33], [1, 68], 68 * 33, 30 + m);
            await checkMatmul([m, 67], [67, 1], m * 67, [67, 33], [1, 67], 67 * 33, 40 + m);
            await checkMatmul([m, 64], [1, m], m * 64, [64, 10], [1, 64], 64 * 10, 50 + m);
        }
    });

    test('matmul SGEMM covers non-tile-aligned and vec4-aligned shapes', async () => {
        await checkMatmul([67, 73], [73, 1], 67 * 73, [73, 69], [69, 1], 73 * 69, 60);
        await checkMatmul([96, 128], [128, 1], 96 * 128, [128, 132], [132, 1], 128 * 132, 61);
        await checkMatmul([70, 40], [1, 70], 70 * 40, [40, 66], [1, 40], 40 * 66, 62);
        await checkMatmul([5, 17], [17, 1], 5 * 17, [17, 3], [3, 1], 17 * 3, 63);
    });

    test('matmul batches through workgroup z for 3D and 4D inputs', async () => {
        await checkMatmul([3, 5, 7], [35, 7, 1], 105, [3, 7, 6], [42, 6, 1], 126, 70);
        await checkMatmul([2, 3, 9, 8], [216, 72, 8, 1], 432, [2, 3, 8, 12], [288, 96, 12, 1], 576, 71);
        await checkMatmul([2, 3, 1, 8], [24, 8, 8, 1], 48, [2, 3, 8, 12], [288, 96, 12, 1], 576, 72);
        // Broadcast B across batches.
        await checkMatmul([4, 6, 8], [48, 8, 1], 192, [4, 8, 4], [0, 4, 1], 32, 73);
        // Permuted batch dimensions do not collapse to one stride and fall back to a loop.
        await checkMatmul([2, 3, 6, 5], [30, 60, 5, 1], 180, [2, 3, 5, 7], [105, 35, 7, 1], 210, 74);
    });

    // Query is stored [batch, time, heads, headDim] and viewed as [batch, heads, time, headDim].
    async function checkAttention(c: AttentionCase, seed: number, permutedQuery = false): Promise<void> {
        const { batches, heads, time, kvLen, headDim } = c;
        const qShape = [batches, heads, time, headDim], kvShape = [batches, heads, kvLen, headDim];
        const queryStride = permutedQuery
            ? [time * heads * headDim, headDim, heads * headDim, 1]
            : contiguousStride(qShape);
        const kvStride = contiguousStride(kvShape);
        const queryValues = random(batches * heads * time * headDim, seed);
        const keyValues = random(batches * heads * kvLen * headDim, seed + 1);
        const valueValues = random(batches * heads * kvLen * headDim, seed + 2);
        const expected = referenceAttention(c, queryValues, queryStride, keyValues, kvStride, valueValues, kvStride);
        const query = upload(queryValues), key = upload(keyValues), value = upload(valueValues);
        const out = backend!.alloc(expected.out.length, Number.NaN);
        const lse = backend!.alloc(expected.lse.length, Number.NaN);
        await validated(() => backend!.attention(
            out, qShape, contiguousStride(qShape), lse, [batches, heads, time], contiguousStride([batches, heads, time]),
            query, qShape, queryStride, key, kvShape, kvStride, value, kvShape, kvStride,
            c.scale, c.causal, c.offset));
        expectNear(await backend!.copyToHostAsync(out), expected.out);
        expectNear(await backend!.copyToHostAsync(lse), expected.lse);
        for (const storage of [query, key, value, out, lse]) backend!.release(storage);
    }

    test('FlashAttention prefill matches the reference past every tile size', async () => {
        for (const headDim of [32, 64, 128]) {
            for (const causal of [true, false]) {
                await checkAttention({
                    batches: 2, heads: 3, time: 37, kvLen: 37, headDim, causal, offset: 0, scale: 1 / Math.sqrt(headDim),
                }, headDim + Number(causal));
            }
        }
        await checkAttention({ batches: 1, heads: 2, time: 40, kvLen: 40, headDim: 64, causal: true, offset: 0, scale: 0.3 }, 5, true);
    });

    test('FlashAttention prefill attends to a longer cached prefix with an offset', async () => {
        for (const headDim of [32, 64, 128]) {
            await checkAttention({
                batches: 1, heads: 2, time: 5, kvLen: 45, headDim, causal: true, offset: 33, scale: 0.2,
            }, 100 + headDim);
        }
        await checkAttention({ batches: 2, heads: 1, time: 3, kvLen: 20, headDim: 64, causal: false, offset: 4, scale: 0.2 }, 7);
    });

    test('FlashDecoding handles single-split and multi-split key prefixes', async () => {
        for (const headDim of [32, 64, 128]) {
            for (const kvLen of [1, 40, 64, 65, 300]) {
                await checkAttention({
                    batches: 2, heads: 2, time: 1, kvLen, headDim, causal: true, offset: kvLen - 1, scale: 1 / Math.sqrt(headDim),
                }, 200 + kvLen + headDim);
            }
        }
        // A causal query in the middle of a preallocated cache ignores the unwritten tail.
        await checkAttention({ batches: 1, heads: 3, time: 1, kvLen: 1100, headDim: 64, causal: true, offset: 700, scale: 0.125 }, 300);
        await checkAttention({ batches: 1, heads: 2, time: 1, kvLen: 300, headDim: 64, causal: false, offset: 0, scale: 0.125 }, 301, true);
    });

    test('writeTimeSlice copies vec4, permuted, and odd-width sources into a cache', async () => {
        for (const dim of [64, 6]) {
            const batch = 2, heads = 3, span = 5, maxSeq = 12, offset = 4;
            // Source stored [batch, span, heads, dim] and viewed as [batch, heads, span, dim].
            const sourceValues = random(batch * span * heads * dim, dim);
            const source = new TensorData(sourceValues, [batch, span, heads, dim]).permute(0, 2, 1, 3);
            const contiguousSource = new TensorData(Float32Array.from(sourceValues), [batch, heads, span, dim]);
            const cacheValues = random(batch * heads * maxSeq * dim, dim + 1);
            for (const [input, srcStride] of [
                [source, [span * heads * dim, dim, heads * dim, 1]],
                [contiguousSource, contiguousStride([batch, heads, span, dim])],
            ] as const) {
                const cache = new TensorData(Float32Array.from(cacheValues), [batch, heads, maxSeq, dim]);
                await validated(() => writeTimeSlice(cache, input, offset));
                const expected = Float32Array.from(cacheValues);
                forEachIndex([batch, heads, span, dim], ([b, h, t, f]) => {
                    expected[((b! * heads + h!) * maxSeq + offset + t!) * dim + f!] =
                        sourceValues[strideOffset([b!, h!, t!, f!], srcStride as number[])]!;
                });
                expectClose(await readStorageAsync(cache._storage), expected);
            }
        }
    });

    // input is [rows, features] read through inStride; every other tensor is contiguous.
    async function checkLayernorm(rows: number, features: number, inStride: number[], seed: number): Promise<void> {
        const shape = [rows, features], stride = contiguousStride(shape), count = rows * features;
        const inputValues = random(count, seed, 2), gammaValues = random(features, seed + 1);
        const betaValues = random(features, seed + 2), upstream = random(count, seed + 3);
        const expectedOut = new Float32Array(count), expectedGradInput = new Float32Array(count);
        const expectedGamma = new Float32Array(features), expectedBeta = new Float32Array(features);
        const expectedMean = new Float32Array(rows), expectedInvStd = new Float32Array(rows);
        for (let r = 0; r < rows; r++) {
            const x = (c: number) => inputValues[r * inStride[0]! + c * inStride[1]!]!;
            let mean = 0;
            for (let c = 0; c < features; c++) mean += x(c);
            mean /= features;
            let variance = 0;
            for (let c = 0; c < features; c++) variance += (x(c) - mean) ** 2;
            const invStd = 1 / Math.sqrt(variance / features + 1e-5);
            expectedMean[r] = mean;
            expectedInvStd[r] = invStd;
            let sumQ = 0, sumQXHat = 0;
            for (let c = 0; c < features; c++) {
                const xHat = (x(c) - mean) * invStd, dy = upstream[r * features + c]!, q = dy * gammaValues[c]!;
                expectedOut[r * features + c] = gammaValues[c]! * xHat + betaValues[c]!;
                expectedGamma[c]! += dy * xHat;
                expectedBeta[c]! += dy;
                sumQ += q;
                sumQXHat += q * xHat;
            }
            for (let c = 0; c < features; c++) {
                const xHat = (x(c) - mean) * invStd, q = upstream[r * features + c]! * gammaValues[c]!;
                expectedGradInput[r * features + c] = invStd * (q - sumQ / features - xHat * sumQXHat / features);
            }
        }
        const input = upload(inputValues), gamma = upload(gammaValues), beta = upload(betaValues);
        const gradOutput = upload(upstream);
        const out = backend!.alloc(count, Number.NaN), mean = backend!.alloc(rows), invStd = backend!.alloc(rows);
        const gradInput = backend!.alloc(count, Number.NaN);
        const gradGamma = backend!.alloc(features, Number.NaN), gradBeta = backend!.alloc(features, Number.NaN);
        await validated(() => {
            backend!.layernorm(out, shape, stride, input, shape, inStride, gamma, [features], [1], beta, [features], [1],
                mean, [rows], [1], invStd, [rows], [1], 1e-5);
            backend!.layernormBackward(gradInput, shape, stride, gradGamma, [features], [1], gradBeta, [features], [1],
                gradOutput, shape, stride, input, shape, inStride, gamma, [features], [1],
                mean, [rows], [1], invStd, [rows], [1]);
        });
        expectNear(await backend!.copyToHostAsync(out), expectedOut);
        expectNear(await backend!.copyToHostAsync(mean), expectedMean);
        expectNear(await backend!.copyToHostAsync(invStd), expectedInvStd);
        expectNear(await backend!.copyToHostAsync(gradInput), expectedGradInput);
        expectNear(await backend!.copyToHostAsync(gradGamma), expectedGamma);
        expectNear(await backend!.copyToHostAsync(gradBeta), expectedBeta);
        for (const storage of [input, gamma, beta, gradOutput, out, mean, invStd, gradInput, gradGamma, gradBeta])
            backend!.release(storage);
    }

    test('layernorm uses cached rows and two-stage parameter gradients', async () => {
        await checkLayernorm(300, 768, [768, 1], 500);
        await checkLayernorm(257, 33, [33, 1], 501);
        await checkLayernorm(7, 5, [5, 1], 502);
    });

    test('layernorm falls back for wide rows and strided inputs', async () => {
        await checkLayernorm(3, 3000, [3000, 1], 510);
        await checkLayernorm(300, 40, [1, 300], 511);
    });

    test('row-broadcast zip handles both operand orders, strided rows, and in-place bias adds', async () => {
        const ops = { add: (x: number, y: number) => x + y, sub: (x: number, y: number) => x - y };
        const cases: { shape: number[]; rowShape: number[]; rowStride: number[]; rowStorage: number }[] = [
            { shape: [64, 768], rowShape: [768], rowStride: [1], rowStorage: 768 },
            { shape: [2, 5, 12], rowShape: [1, 1, 12], rowStride: [12, 12, 1], rowStorage: 12 },
            { shape: [9, 7], rowShape: [7], rowStride: [1], rowStorage: 7 },
            { shape: [6, 8], rowShape: [8], rowStride: [2], rowStorage: 16 },
        ];
        for (const { shape, rowShape, rowStride, rowStorage } of cases) {
            const size = shape.reduce((x, y) => x * y, 1), cols = shape[shape.length - 1]!;
            const stride = contiguousStride(shape);
            const fullValues = random(size, size), rowValues = random(rowStorage, cols);
            const rowAt = (i: number) => rowValues[(i % cols) * rowStride[rowStride.length - 1]!]!;
            for (const [name, fn] of Object.entries(ops) as [keyof typeof ops, (x: number, y: number) => number][]) {
                for (const rowFirst of [false, true]) {
                    const full = upload(fullValues), row = upload(rowValues), out = backend!.alloc(size, Number.NaN);
                    await validated(() => rowFirst
                        ? backend!.zip(name, out, shape, stride, row, rowShape, rowStride, full, shape, stride)
                        : backend!.zip(name, out, shape, stride, full, shape, stride, row, rowShape, rowStride));
                    const expected = fullValues.map((v, i) => rowFirst ? fn(rowAt(i), v) : fn(v, rowAt(i)));
                    expectNear(await backend!.copyToHostAsync(out), expected);
                    await validated(() => rowFirst
                        ? backend!.zip(name, full, shape, stride, row, rowShape, rowStride, full, shape, stride)
                        : backend!.zip(name, full, shape, stride, full, shape, stride, row, rowShape, rowStride));
                    expectNear(await backend!.copyToHostAsync(full), expected);
                    for (const storage of [full, row, out]) backend!.release(storage);
                }
            }
        }
    });

    test('aligned map and zip use vec4 lanes for multiples of four and scalars otherwise', async () => {
        for (const size of [1024, 1023, 4, 3]) {
            const aValues = random(size, size, 3), bValues = random(size, size + 1, 3).map(v => v + 4);
            const a = upload(aValues), b = upload(bValues);
            const out = backend!.alloc(size, Number.NaN), mapped = backend!.alloc(size, Number.NaN);
            await validated(() => {
                backend!.zip('div', out, [size], [1], a, [size], [1], b, [size], [1]);
                backend!.map('relu', mapped, [size], [1], a, [size], [1]);
                backend!.zip('lt', a, [size], [1], a, [size], [1], b, [size], [1]);
                backend!.map('exp', b, [size], [1], b, [size], [1]);
            });
            expectNear(await backend!.copyToHostAsync(out), aValues.map((v, i) => v / bValues[i]!));
            expectNear(await backend!.copyToHostAsync(mapped), aValues.map(v => Math.max(v, 0)));
            expectNear(await backend!.copyToHostAsync(a), aValues.map((v, i) => v < bValues[i]! ? 1 : 0));
            expectNear(await backend!.copyToHostAsync(b), bValues.map(v => Math.exp(v)));
            for (const storage of [a, b, out, mapped]) backend!.release(storage);
        }
    });

    test('softmax and logSoftmax match the reference on vec4, scalar, and strided rows', async () => {
        const cases: { shape: number[]; stride: number[]; storage: number; dim: number }[] = [
            { shape: [5, 1024], stride: [1024, 1], storage: 5 * 1024, dim: 1 },
            { shape: [3, 1001], stride: [1001, 1], storage: 3 * 1001, dim: 1 },
            { shape: [6, 40], stride: [1, 6], storage: 240, dim: 1 },
            { shape: [37, 6], stride: [6, 1], storage: 222, dim: 0 },
        ];
        for (const { shape, stride, storage, dim } of cases) {
            const size = shape.reduce((x, y) => x * y, 1), outStride = contiguousStride(shape);
            const values = random(storage, size, 20), upstream = random(size, size + 3);
            for (const logarithmic of [false, true]) {
                const expected = referenceSoftmax(values, shape, stride, dim, logarithmic);
                const input = upload(values), out = backend!.alloc(size, Number.NaN);
                const gradOutput = upload(upstream), gradInput = backend!.alloc(size, Number.NaN);
                await validated(() => {
                    if (logarithmic) backend!.logSoftmax(out, shape, outStride, input, shape, stride, dim);
                    else backend!.softmax(out, shape, outStride, input, shape, stride, dim);
                    (logarithmic ? backend!.logSoftmaxBackward : backend!.softmaxBackward).call(backend!,
                        gradInput, shape, outStride, gradOutput, shape, outStride, out, shape, outStride, dim);
                });
                expectNear(await backend!.copyToHostAsync(out), expected);
                expectNear(await backend!.copyToHostAsync(gradInput),
                    referenceSoftmaxBackward(expected, upstream, shape, dim, logarithmic));
                for (const buffer of [input, out, gradOutput, gradInput]) backend!.release(buffer);
            }
        }
    });

    test('RoPE pairs match the reference for contiguous and permuted inputs', async () => {
        const shape = [2, 3, 5, 8], half = 4, offset = 2, size = 240, stride = contiguousStride(shape);
        const sinValues = random(10 * half, 11), cosValues = random(10 * half, 12);
        const permuted = [120, 8, 24, 1];
        for (const inStride of [stride, permuted]) {
            const values = random(size, 13);
            const input = upload(values), sin = upload(sinValues), cos = upload(cosValues);
            const out = backend!.alloc(size, Number.NaN), grad = backend!.alloc(size, Number.NaN);
            await validated(() => {
                backend!.rope(out, shape, stride, input, shape, inStride, sin, [10, half], [half, 1], cos, [10, half], [half, 1], offset);
                backend!.ropeBackward(grad, shape, stride, input, shape, inStride, sin, [10, half], [half, 1], cos, [10, half], [half, 1], offset);
            });
            for (const [storage, backward] of [[out, false], [grad, true]] as const) {
                expectNear(await backend!.copyToHostAsync(storage),
                    referenceRope(values, shape, inStride, sinValues, cosValues, offset, backward));
            }
            for (const buffer of [input, sin, cos, out, grad]) backend!.release(buffer);
        }
    });

    test('reduce uses two-stage sums for tall contiguous inputs and hoisted strides otherwise', async () => {
        const cases: { op: 'sum' | 'max'; shape: number[]; stride: number[]; dim: number }[] = [
            { op: 'sum', shape: [3, 300, 40], stride: [12000, 40, 1], dim: 1 },
            { op: 'sum', shape: [600, 64], stride: [64, 1], dim: 0 },
            { op: 'max', shape: [3, 300, 40], stride: [12000, 40, 1], dim: 1 },
            { op: 'sum', shape: [300, 40], stride: [1, 300], dim: 0 },
            { op: 'sum', shape: [40, 300], stride: [300, 1], dim: 1 },
        ];
        for (const { op, shape, stride, dim } of cases) {
            const size = shape.reduce((x, y) => x * y, 1), values = random(size, size + dim);
            const outShape = shape.map((s, i) => i === dim ? 1 : s), outStride = contiguousStride(outShape);
            const expected = new Float32Array(outShape.reduce((x, y) => x * y, 1));
            forEachIndex(outShape, (index, ordinal) => {
                let value = op === 'sum' ? 0 : -Infinity;
                for (let j = 0; j < shape[dim]!; j++) {
                    const x = values[strideOffset(index.map((v, i) => i === dim ? j : v), stride)]!;
                    value = op === 'sum' ? value + x : Math.max(value, x);
                }
                expected[ordinal] = value;
            });
            const input = upload(values), out = backend!.alloc(expected.length, Number.NaN);
            await validated(() => backend!.reduce(op, out, outShape, outStride, input, shape, stride, dim));
            expectNear(await backend!.copyToHostAsync(out), expected);
            backend!.release(input);
            backend!.release(out);
        }
    });

    test('embedding copies vec4 and scalar rows through a 2D dispatch', async () => {
        for (const features of [12, 7]) {
            const tableValues = random(50 * features, features), ids = Float32Array.from(random(15, 5), v => Math.floor((v + 1) * 25));
            const table = upload(tableValues), indices = upload(ids), out = backend!.alloc(15 * features, Number.NaN);
            await validated(() => backend!.embedding(out, [3, 5, features], [5 * features, features, 1],
                indices, [3, 5], [5, 1], table, [50, features], [features, 1], features));
            const expected = new Float32Array(15 * features);
            for (let row = 0; row < 15; row++)
                for (let col = 0; col < features; col++) expected[row * features + col] = tableValues[ids[row]! * features + col]!;
            expectNear(await backend!.copyToHostAsync(out), expected);
            for (const buffer of [table, indices, out]) backend!.release(buffer);
        }
    });

    test('fill, SGD, momentum, and AdamW update vec4 and scalar sizes', async () => {
        for (const size of [1024, 1023]) {
            const paramValues = random(size, 21), gradValues = random(size, 22);
            const momentValues = random(size, 23), varianceValues = random(size, 24).map(Math.abs);
            const filled = backend!.alloc(size, Number.NaN), sgd = upload(paramValues), momentum = upload(paramValues);
            const velocity = upload(momentValues), adam = upload(paramValues), grad = upload(gradValues);
            const m = upload(momentValues), v = upload(varianceValues);
            const [lr, beta, beta1, beta2, eps, decay, t] = [0.1, 0.9, 0.9, 0.999, 1e-8, 0.01, 3];
            await validated(() => {
                backend!.fill(filled, 2.5);
                backend!.sgd(sgd, [size], [1], grad, [size], [1], lr);
                backend!.sgdMomentum(momentum, [size], [1], grad, [size], [1], velocity, [size], [1], lr, beta);
                backend!.adamw(adam, [size], [1], grad, [size], [1], m, [size], [1], v, [size], [1], lr, beta1, beta2, eps, decay, t);
            });
            const nextVelocity = momentValues.map((x, i) => beta * x + (1 - beta) * gradValues[i]!);
            const nextM = momentValues.map((x, i) => beta1 * x + (1 - beta1) * gradValues[i]!);
            const nextV = varianceValues.map((x, i) => beta2 * x + (1 - beta2) * gradValues[i]! ** 2);
            const bias1 = 1 - beta1 ** t, bias2 = 1 - beta2 ** t;
            expectNear(await backend!.copyToHostAsync(filled), new Float32Array(size).fill(2.5));
            expectNear(await backend!.copyToHostAsync(sgd), paramValues.map((x, i) => x - lr * gradValues[i]!));
            expectNear(await backend!.copyToHostAsync(velocity), nextVelocity);
            expectNear(await backend!.copyToHostAsync(momentum), paramValues.map((x, i) => x - lr * nextVelocity[i]!));
            expectNear(await backend!.copyToHostAsync(m), nextM);
            expectNear(await backend!.copyToHostAsync(v), nextV);
            expectNear(await backend!.copyToHostAsync(adam), paramValues.map((x, i) =>
                x * (1 - lr * decay) - lr * (nextM[i]! / bias1) / (Math.sqrt(nextV[i]! / bias2) + eps)));
            for (const buffer of [filled, sgd, momentum, velocity, adam, grad, m, v]) backend!.release(buffer);
        }
    });

    test('FlashAttention backward matches the reference for every head dimension', async () => {
        for (const headDim of [32, 64, 128]) {
            for (const causal of [true, false]) {
                const c: AttentionCase = {
                    batches: 2, heads: 2, time: 37, kvLen: 37, headDim, causal, offset: 0, scale: 1 / Math.sqrt(headDim),
                };
                const shape = [c.batches, c.heads, c.time, headDim];
                const stride = contiguousStride(shape);
                const lseShape = [c.batches, c.heads, c.time];
                const count = c.batches * c.heads * c.time * headDim;
                const seed = 400 + headDim + Number(causal);
                const qv = random(count, seed), kv = random(count, seed + 1);
                const vv = random(count, seed + 2), gv = random(count, seed + 3);
                const expected = referenceAttentionBackward(c, qv, kv, vv, gv);
                const query = upload(qv), key = upload(kv), value = upload(vv), gradOut = upload(gv);
                const out = backend!.alloc(count), lse = backend!.alloc(c.batches * c.heads * c.time);
                const gradQuery = backend!.alloc(count, Number.NaN);
                const gradKey = backend!.alloc(count, Number.NaN);
                const gradValue = backend!.alloc(count, Number.NaN);
                await validated(() => {
                    backend!.attention(out, shape, stride, lse, lseShape, contiguousStride(lseShape),
                        query, shape, stride, key, shape, stride, value, shape, stride, c.scale, causal, 0);
                    backend!.attentionBackward(gradQuery, shape, stride, gradKey, shape, stride, gradValue, shape, stride,
                        gradOut, shape, stride, query, shape, stride, key, shape, stride, value, shape, stride,
                        out, shape, stride, lse, lseShape, contiguousStride(lseShape), c.scale, causal);
                });
                expectNear(await backend!.copyToHostAsync(out), expected.out);
                expectNear(await backend!.copyToHostAsync(gradQuery), expected.gradQuery);
                expectNear(await backend!.copyToHostAsync(gradKey), expected.gradKey);
                expectNear(await backend!.copyToHostAsync(gradValue), expected.gradValue);
                for (const storage of [query, key, value, gradOut, out, lse, gradQuery, gradKey, gradValue])
                    backend!.release(storage);
            }
        }
    });
});

describe('WebGPU shader workgroup memory', () => {
    test('every generated shader fits the portable 16KB workgroup storage limit', () => {
        const shaders: [string, string][] = [];
        for (const headDim of [32, 64, 128]) {
            shaders.push(
                [`attention:${headDim}`, kernels.attentionShader(headDim)],
                [`attentionDecode:${headDim}:split`, kernels.attentionDecodeShader(headDim, true)],
                [`attentionDecode:${headDim}:direct`, kernels.attentionDecodeShader(headDim, false)],
                [`attentionDecodeCombine:${headDim}`, kernels.attentionDecodeCombineShader(headDim)],
                [`attentionDelta:${headDim}`, kernels.attentionDeltaShader(headDim)],
                [`attentionBackwardQuery:${headDim}`, kernels.attentionBackwardQueryShader(headDim)],
                [`attentionBackwardKeyValue:${headDim}`, kernels.attentionBackwardKeyValueShader(headDim)],
            );
        }
        for (const vectorA of [false, true])
            for (const vectorB of [false, true]) shaders.push([`matmul:${vectorA}:${vectorB}`, kernels.matmulShader(vectorA, vectorB)]);
        for (const flag of [false, true]) {
            shaders.push(
                [`gemvColMajor:${flag}`, kernels.gemvColMajorShader(flag)],
                [`softmax:${flag}`, kernels.softmaxShader(flag)],
                [`softmaxContiguous:${flag}`, kernels.softmaxContiguousShader(flag, true)],
                [`softmaxBackward:${flag}`, kernels.softmaxBackwardShader(flag)],
                [`softmaxBackwardContiguous:${flag}`, kernels.softmaxBackwardContiguousShader(flag)],
            );
        }
        for (const [name, value] of Object.entries(kernels))
            if (typeof value === 'string' && name.endsWith('_SHADER')) shaders.push([name, value]);
        shaders.push(['reduce', kernels.reduceShader('sum')]);

        for (const [name, source] of shaders) {
            const arrays = [...source.matchAll(/var<workgroup>\s+\w+\s*:\s*array<(f32|vec4<f32>),\s*(\d+)>/g)];
            expect(arrays.length, `${name} declares only parsed workgroup arrays`)
                .toBe(source.match(/var<workgroup>/g)?.length ?? 0);
            const bytes = arrays.reduce((sum, match) => sum + (match[1] === 'f32' ? 4 : 16) * Number(match[2]), 0);
            expect(bytes, name).toBeLessThanOrEqual(16384);
        }
    });
});
