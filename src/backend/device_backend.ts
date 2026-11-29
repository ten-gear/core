export type Shape = number[];
export type Stride = number[];
export type BackendStorage = Float32Array | object;
export type BackendKind = 'cpu' | 'native-cpu' | 'cuda' | 'webgpu';
export type UnaryOp = 'neg' | 'inv' | 'sigmoid' | 'relu' | 'gelu' | 'silu' | 'log' | 'exp' | 'sqrt' | 'id';
export type BinaryOp = 'add' | 'sub' | 'mul' | 'div' | 'lt' | 'eq' | 'isClose' | 'geluBackward' | 'siluBackward';
export type ReduceOp = 'max' | 'sum' | 'prod';

export interface DeviceBackend {
    readonly kind: BackendKind;
    readonly supportsSynchronousRead: boolean;

    isStorage(value: unknown): boolean;
    alloc(numel: number, fill?: number): BackendStorage;
    empty(numel: number): BackendStorage;
    retain(storage: BackendStorage): void;
    release(storage: BackendStorage): void;
    fill(storage: BackendStorage, value: number): void;
    copyFromHost(storage: BackendStorage, values: Float32Array): void;
    copyToHost(storage: BackendStorage): Float32Array;
    copyToHostAsync(storage: BackendStorage): Promise<Float32Array>;
    synchronize(): Promise<void>;

    map(
        op: UnaryOp,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
    ): void;
    zip(
        op: BinaryOp,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        a: BackendStorage, aShape: Shape, aStride: Stride,
        b: BackendStorage, bShape: Shape, bStride: Stride,
    ): void;
    reduce(
        op: ReduceOp,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        dim: number,
    ): void;
    matmul(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        a: BackendStorage, aShape: Shape, aStride: Stride,
        b: BackendStorage, bShape: Shape, bStride: Stride,
        alpha?: number,
    ): void;
    conv1d(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        weight: BackendStorage, weightShape: Shape, weightStride: Stride,
        reverse: boolean,
    ): void;
    conv2d(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        weight: BackendStorage, weightShape: Shape, weightStride: Stride,
        reverse: boolean,
    ): void;
    sgd(
        param: BackendStorage, shape: Shape, stride: Stride,
        grad: BackendStorage, gradShape: Shape, gradStride: Stride,
        lr: number,
    ): void;
    sgdMomentum(
        param: BackendStorage, shape: Shape, stride: Stride,
        grad: BackendStorage, gradShape: Shape, gradStride: Stride,
        velocity: BackendStorage, velocityShape: Shape, velocityStride: Stride,
        lr: number, beta: number,
    ): void;
    adamw(
        param: BackendStorage, shape: Shape, stride: Stride,
        grad: BackendStorage, gradShape: Shape, gradStride: Stride,
        m: BackendStorage, mShape: Shape, mStride: Stride,
        v: BackendStorage, vShape: Shape, vStride: Stride,
        lr: number, beta1: number, beta2: number, eps: number, weightDecay: number, t: number,
    ): void;
    gather: (
        out: BackendStorage, outShape: Shape, outStride: Stride,
        indicies: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        values: BackendStorage, valuesShape: Shape, valuesStride: Stride,
        dim: number
    ) => void;
    scatter: (
        out: BackendStorage, outShape: Shape, outStride: Stride,
        indicies: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        grad: BackendStorage, gradShape: Shape, gradStride: Stride,
        dim: number,
    ) => void;
    embedding: (
        out: BackendStorage, outShape: Shape, outStride: Stride,
        indicies: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        table: BackendStorage, tableShape: Shape, tableStride: Stride,
        features: number,
    ) => void;
    embeddingBackward: (
        table: BackendStorage, tableShape: Shape, tableStride: Stride,
        indicies: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        grad: BackendStorage, gradShape: Shape, gradStride: Stride,
        features: number,
    ) => void;
    layernorm: (
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        gamma: BackendStorage, gammaShape: Shape, gammaStride: Stride,
        beta: BackendStorage, betaShape: Shape, betaStride: Stride,
        mean: BackendStorage, meanShape: Shape, meanStride: Stride,
        invStd: BackendStorage, invStdShape: Shape, invStdStride: Stride,
        epsilon: number,
    ) => void;
    layernormBackward: (
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradGamma: BackendStorage, gradGammaShape: Shape, gradGammaStride: Stride,
        gradBeta: BackendStorage, gradBetaShape: Shape, gradBetaStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        gamma: BackendStorage, gammaShape: Shape, gammaStride: Stride,
        mean: BackendStorage, meanShape: Shape, meanStride: Stride,
        invStd: BackendStorage, invStdShape: Shape, invStdStride: Stride,
    ) => void;
    softmax(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        dim: number,
    ): void;
    softmaxBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        dim: number,
    ): void;
    logSoftmax(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        dim: number,
    ): void;
    logSoftmaxBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        dim: number,
    ): void;
    // Mean negative log-likelihood over the last axis. targets match every
    // leading dimension and store class ids. max and sumExp are one value per row.
    crossEntropy(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        logits: BackendStorage, logitsShape: Shape, logitsStride: Stride,
        targets: BackendStorage, targetsShape: Shape, targetsStride: Stride,
        max: BackendStorage, maxShape: Shape, maxStride: Stride,
        sumExp: BackendStorage, sumExpShape: Shape, sumExpStride: Stride,
    ): void;
    crossEntropyBackward(
        gradLogits: BackendStorage, gradLogitsShape: Shape, gradLogitsStride: Stride,
        gradOut: BackendStorage, gradOutShape: Shape, gradOutStride: Stride,
        logits: BackendStorage, logitsShape: Shape, logitsStride: Stride,
        targets: BackendStorage, targetsShape: Shape, targetsStride: Stride,
        max: BackendStorage, maxShape: Shape, maxStride: Stride,
        sumExp: BackendStorage, sumExpShape: Shape, sumExpStride: Stride,
    ): void;
    rope(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        sin: BackendStorage, sinShape: Shape, sinStride: Stride,
        cos: BackendStorage, cosShape: Shape, cosStride: Stride,
        offset: number,
    ): void;
    ropeBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        sin: BackendStorage, sinShape: Shape, sinStride: Stride,
        cos: BackendStorage, cosShape: Shape, cosStride: Stride,
        offset: number,
    ): void;
    attention(
        out: BackendStorage, outShape: Shape, outStride: Stride,
        lse: BackendStorage, lseShape: Shape, lseStride: Stride,
        query: BackendStorage, queryShape: Shape, queryStride: Stride,
        key: BackendStorage, keyShape: Shape, keyStride: Stride,
        value: BackendStorage, valueShape: Shape, valueStride: Stride,
        scale: number, causal: boolean,
    ): void;
    attentionBackward(
        gradQuery: BackendStorage, gradQueryShape: Shape, gradQueryStride: Stride,
        gradKey: BackendStorage, gradKeyShape: Shape, gradKeyStride: Stride,
        gradValue: BackendStorage, gradValueShape: Shape, gradValueStride: Stride,
        gradOut: BackendStorage, gradOutShape: Shape, gradOutStride: Stride,
        query: BackendStorage, queryShape: Shape, queryStride: Stride,
        key: BackendStorage, keyShape: Shape, keyStride: Stride,
        value: BackendStorage, valueShape: Shape, valueStride: Stride,
        out: BackendStorage, outShape: Shape, outStride: Stride,
        lse: BackendStorage, lseShape: Shape, lseStride: Stride,
        scale: number, causal: boolean,
    ): void;
}
