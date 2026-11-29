import * as operators from './operators.js';
import { getBackend } from './backend/index.js';
import { NativeBackend } from './backend/native_backend.js';
import type { BinaryOp, ReduceOp, UnaryOp } from './backend/device_backend.js';
import type { Shape, Stride, TensorBuffer } from './tensor_data.js';

type MapCall = (
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
) => void;

type ZipCall = (
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    a: TensorBuffer, aShape: Shape, aStride: Stride,
    b: TensorBuffer, bShape: Shape, bStride: Stride,
) => void;

type ReduceCall = (
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    dim: number,
) => void;


function unaryName(func: (x: number) => number): UnaryOp {
    if (func === operators.neg) return 'neg';
    if (func === operators.inv) return 'inv';
    if (func === operators.sigmoid) return 'sigmoid';
    if (func === operators.relu) return 'relu';
    if (func === operators.gelu) return 'gelu';
    if (func === operators.silu) return 'silu';
    if (func === operators.log) return 'log';
    if (func === operators.exp) return 'exp';
    if (func === operators.sqrt) return 'sqrt';
    if (func === operators.id) return 'id';
    throw new Error(`Unsupported unary tensor operator: ${func.name}`);
}

export function tensorMap(func: (x: number) => number): MapCall {
    const op = unaryName(func);
    return (out, outShape, outStride, input, inShape, inStride) =>
        getBackend().map(op, out, outShape, outStride, input, inShape, inStride);
}

function binaryName(func: (x: number, y: number) => number): BinaryOp {
    if (func === operators.add) return 'add';
    if (func === operators.sub) return 'sub';
    if (func === operators.mul) return 'mul';
    if (func === operators.div) return 'div';
    if (func === operators.lt) return 'lt';
    if (func === operators.eq) return 'eq';
    if (func === operators.isClose) return 'isClose';
    if (func === operators.geluBackward) return 'geluBackward';
    if (func === operators.siluBackward) return 'siluBackward';
    throw new Error(`Unsupported binary tensor operator: ${func.name}`);
}

export function tensorZip(func: (x: number, y: number) => number): ZipCall {
    const op = binaryName(func);
    return (out, outShape, outStride, a, aShape, aStride, b, bShape, bStride) =>
        getBackend().zip(op, out, outShape, outStride, a, aShape, aStride, b, bShape, bStride);
}

export function tensorReduce(func: (x: number, y: number) => number, base: number): ReduceCall {
    let op: ReduceOp;
    if (func === operators.max && base === -Infinity) op = 'max';
    else if (func === operators.add && base === 0) op = 'sum';
    else if (func === operators.mul && base === 1) op = 'prod';
    else throw new Error(`Unsupported tensor reduction: ${func.name} with base ${base}`);
    return (out, outShape, outStride, input, inShape, inStride, dim) =>
        getBackend().reduce(op, out, outShape, outStride, input, inShape, inStride, dim);
}

export function matMul(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    aStorage: TensorBuffer, aShape: Shape, aStride: Stride,
    bStorage: TensorBuffer, bShape: Shape, bStride: Stride,
    alpha = 1,
): void {
    getBackend().matmul(out, outShape, outStride, aStorage, aShape, aStride, bStorage, bShape, bStride, alpha);
}

export function tensorConv1d(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    weight: TensorBuffer, weightShape: Shape, weightStride: Stride,
    reverse: boolean,
): void {
    getBackend().conv1d(out, outShape, outStride, input, inShape, inStride, weight, weightShape, weightStride, reverse);
}

export function tensorConv2d(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    weight: TensorBuffer, weightShape: Shape, weightStride: Stride,
    reverse: boolean,
): void {
    getBackend().conv2d(out, outShape, outStride, input, inShape, inStride, weight, weightShape, weightStride, reverse);
}

export function tensorScatter(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    indicies: TensorBuffer, indiciesShape: Shape, indiciesStride: Stride,
    grad: TensorBuffer, gradShape: Shape, gradStride: Stride,
    dim: number,
): void {
    getBackend().scatter(out, outShape, outStride, indicies, indiciesShape, indiciesStride, grad, gradShape, gradStride, dim);
}

export function tensorEmbedding(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    indicies: TensorBuffer, indiciesShape: Shape, indiciesStride: Stride,
    table: TensorBuffer, tableShape: Shape, tableStride: Stride,
    features: number,
): void {
    getBackend().embedding(out, outShape, outStride, indicies, indiciesShape, indiciesStride, table, tableShape, tableStride, features);
}

export function tensorEmbeddingBackward(
    table: TensorBuffer, tableShape: Shape, tableStride: Stride,
    indicies: TensorBuffer, indiciesShape: Shape, indiciesStride: Stride,
    grad: TensorBuffer, gradShape: Shape, gradStride: Stride,
    features: number,
): void {
    getBackend().embeddingBackward(table, tableShape, tableStride, indicies, indiciesShape, indiciesStride, grad, gradShape, gradStride, features);
}

export function tensorLayerNorm(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    gamma: TensorBuffer, gammaShape: Shape, gammaStride: Stride,
    beta: TensorBuffer, betaShape: Shape, betaStride: Stride,
    mean: TensorBuffer, meanShape: Shape, meanStride: Stride,
    invStd: TensorBuffer, invStdShape: Shape, invStdStride: Stride,
    epsilon: number,
): void {
    getBackend().layernorm(
        out, outShape, outStride,
        input, inShape, inStride,
        gamma, gammaShape, gammaStride,
        beta, betaShape, betaStride,
        mean, meanShape, meanStride,
        invStd, invStdShape, invStdStride,
        epsilon,
    );
}

export function tensorLayerNormBackward(
    gradInput: TensorBuffer, gradInputShape: Shape, gradInputStride: Stride,
    gradGamma: TensorBuffer, gradGammaShape: Shape, gradGammaStride: Stride,
    gradBeta: TensorBuffer, gradBetaShape: Shape, gradBetaStride: Stride,
    gradOutput: TensorBuffer, gradOutputShape: Shape, gradOutputStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    gamma: TensorBuffer, gammaShape: Shape, gammaStride: Stride,
    mean: TensorBuffer, meanShape: Shape, meanStride: Stride,
    invStd: TensorBuffer, invStdShape: Shape, invStdStride: Stride,
): void {
    getBackend().layernormBackward(
        gradInput, gradInputShape, gradInputStride,
        gradGamma, gradGammaShape, gradGammaStride,
        gradBeta, gradBetaShape, gradBetaStride,
        gradOutput, gradOutputShape, gradOutputStride,
        input, inShape, inStride,
        gamma, gammaShape, gammaStride,
        mean, meanShape, meanStride,
        invStd, invStdShape, invStdStride,
    );
}

export function tensorSoftmax(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    dim: number,
): void {
    getBackend().softmax(out, outShape, outStride, input, inShape, inStride, dim);
}

export function tensorSoftmaxBackward(
    gradInput: TensorBuffer, gradInputShape: Shape, gradInputStride: Stride,
    gradOutput: TensorBuffer, gradOutputShape: Shape, gradOutputStride: Stride,
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    dim: number,
): void {
    getBackend().softmaxBackward(
        gradInput, gradInputShape, gradInputStride,
        gradOutput, gradOutputShape, gradOutputStride,
        out, outShape, outStride, dim,
    );
}

export function tensorLogSoftmax(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    dim: number,
): void {
    getBackend().logSoftmax(out, outShape, outStride, input, inShape, inStride, dim);
}

export function tensorCrossEntropy(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    logits: TensorBuffer, logitsShape: Shape, logitsStride: Stride,
    targets: TensorBuffer, targetsShape: Shape, targetsStride: Stride,
    max: TensorBuffer, maxShape: Shape, maxStride: Stride,
    sumExp: TensorBuffer, sumExpShape: Shape, sumExpStride: Stride,
): void {
    getBackend().crossEntropy(
        out, outShape, outStride,
        logits, logitsShape, logitsStride,
        targets, targetsShape, targetsStride,
        max, maxShape, maxStride,
        sumExp, sumExpShape, sumExpStride,
    );
}

export function tensorCrossEntropyFused(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    logits: TensorBuffer, logitsShape: Shape, logitsStride: Stride,
    targets: TensorBuffer, targetsShape: Shape, targetsStride: Stride,
    writeGrad: boolean,
): void {
    const backend = getBackend();
    if (!(backend instanceof NativeBackend) || backend.kind !== 'cuda')
        throw new Error('fused crossEntropy forward is only available on CUDA');
    backend.crossEntropyFused(
        out, outShape, outStride,
        logits, logitsShape, logitsStride,
        targets, targetsShape, targetsStride,
        writeGrad,
    );
}

export function tensorCrossEntropyBackward(
    gradLogits: TensorBuffer, gradLogitsShape: Shape, gradLogitsStride: Stride,
    gradOut: TensorBuffer, gradOutShape: Shape, gradOutStride: Stride,
    logits: TensorBuffer, logitsShape: Shape, logitsStride: Stride,
    targets: TensorBuffer, targetsShape: Shape, targetsStride: Stride,
    max: TensorBuffer, maxShape: Shape, maxStride: Stride,
    sumExp: TensorBuffer, sumExpShape: Shape, sumExpStride: Stride,
): void {
    getBackend().crossEntropyBackward(
        gradLogits, gradLogitsShape, gradLogitsStride,
        gradOut, gradOutShape, gradOutStride,
        logits, logitsShape, logitsStride,
        targets, targetsShape, targetsStride,
        max, maxShape, maxStride,
        sumExp, sumExpShape, sumExpStride,
    );
}

export function tensorLogSoftmaxBackward(
    gradInput: TensorBuffer, gradInputShape: Shape, gradInputStride: Stride,
    gradOutput: TensorBuffer, gradOutputShape: Shape, gradOutputStride: Stride,
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    dim: number,
): void {
    getBackend().logSoftmaxBackward(
        gradInput, gradInputShape, gradInputStride,
        gradOutput, gradOutputShape, gradOutputStride,
        out, outShape, outStride, dim,
    );
}

export function tensorRoPE(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    input: TensorBuffer, inShape: Shape, inStride: Stride,
    sin: TensorBuffer, sinShape: Shape, sinStride: Stride,
    cos: TensorBuffer, cosShape: Shape, cosStride: Stride,
    offset: number,
): void {
    getBackend().rope(
        out, outShape, outStride,
        input, inShape, inStride,
        sin, sinShape, sinStride,
        cos, cosShape, cosStride,
        offset,
    );
}

export function tensorRoPEBackward(
    gradInput: TensorBuffer, gradInputShape: Shape, gradInputStride: Stride,
    gradOutput: TensorBuffer, gradOutputShape: Shape, gradOutputStride: Stride,
    sin: TensorBuffer, sinShape: Shape, sinStride: Stride,
    cos: TensorBuffer, cosShape: Shape, cosStride: Stride,
    offset: number,
): void {
    getBackend().ropeBackward(
        gradInput, gradInputShape, gradInputStride,
        gradOutput, gradOutputShape, gradOutputStride,
        sin, sinShape, sinStride,
        cos, cosShape, cosStride,
        offset,
    );
}

export function tensorAttention(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    lse: TensorBuffer, lseShape: Shape, lseStride: Stride,
    query: TensorBuffer, queryShape: Shape, queryStride: Stride,
    key: TensorBuffer, keyShape: Shape, keyStride: Stride,
    value: TensorBuffer, valueShape: Shape, valueStride: Stride,
    scale: number, causal: boolean,
): void {
    getBackend().attention(
        out, outShape, outStride,
        lse, lseShape, lseStride,
        query, queryShape, queryStride,
        key, keyShape, keyStride,
        value, valueShape, valueStride,
        scale, causal,
    );
}

export function tensorAttentionBackward(
    gradQuery: TensorBuffer, gradQueryShape: Shape, gradQueryStride: Stride,
    gradKey: TensorBuffer, gradKeyShape: Shape, gradKeyStride: Stride,
    gradValue: TensorBuffer, gradValueShape: Shape, gradValueStride: Stride,
    gradOut: TensorBuffer, gradOutShape: Shape, gradOutStride: Stride,
    query: TensorBuffer, queryShape: Shape, queryStride: Stride,
    key: TensorBuffer, keyShape: Shape, keyStride: Stride,
    value: TensorBuffer, valueShape: Shape, valueStride: Stride,
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    lse: TensorBuffer, lseShape: Shape, lseStride: Stride,
    scale: number, causal: boolean,
): void {
    getBackend().attentionBackward(
        gradQuery, gradQueryShape, gradQueryStride,
        gradKey, gradKeyShape, gradKeyStride,
        gradValue, gradValueShape, gradValueStride,
        gradOut, gradOutShape, gradOutStride,
        query, queryShape, queryStride,
        key, keyShape, keyStride,
        value, valueShape, valueStride,
        out, outShape, outStride,
        lse, lseShape, lseStride,
        scale, causal,
    );
}

export function tensorGather(
    out: TensorBuffer, outShape: Shape, outStride: Stride,
    indicies: TensorBuffer, indiciesShape: Shape, indiciesStride: Stride,
    values: TensorBuffer, valuesShape: Shape, valuesStride: Stride,
    dim: number
): void {
    getBackend().gather(out, outShape, outStride, indicies, indiciesShape, indiciesStride, values, valuesShape, valuesStride, dim);
}