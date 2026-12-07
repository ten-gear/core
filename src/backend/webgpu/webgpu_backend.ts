import type {
    BackendStorage, BinaryOp, DeviceBackend, ReduceOp, Shape, Stride, UnaryOp,
} from '../device_backend.js';
import {
    ADAMW_SHADER, alignedMapShader, alignedZipShader, ATTENTION_TILE, attentionBackwardKeyValueShader,
    attentionBackwardQueryShader, attentionShader, CONV1D_SHADER, CONV2D_SHADER, FILL_SHADER,
    EMBEDDING_BACKWARD_CONTIGUOUS_SHADER, EMBEDDING_BACKWARD_SHADER, EMBEDDING_CONTIGUOUS_SHADER, EMBEDDING_SHADER, GATHER_SHADER,
    inPlaceAlignedMapShader, inPlaceAlignedZipShader, MATMUL_SHADER, MAX_DIMS, reduceShader, SCATTER_SHADER, SGD_MOMENTUM_SHADER, SGD_SHADER,
    LAYERNORM_BACKWARD_INPUT_SHADER, LAYERNORM_BACKWARD_PARAMS_SHADER, LAYERNORM_SHADER,
    ropeShader, softmaxBackwardShader, softmaxShader, stridedMapShader, stridedZipShader, WORKGROUP_SIZE,
    WRITE_TIME_SLICE_SHADER,
} from './webgpu_kernels.js';
import { WebGPUStorage } from './webgpu_storage.js';

// WebGPU flag values are fixed by the specification. TypeScript's current DOM
// declarations expose the interfaces but not these runtime constant objects.
const BUFFER_USAGE = {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
} as const;
const MAP_MODE_READ = 0x0001;

function gpuStorage(storage: BackendStorage): WebGPUStorage {
    if (!(storage instanceof WebGPUStorage) || storage.released)
        throw new Error('WebGPU backend requires live WebGPUStorage');
    return storage;
}

function product(shape: Shape): number {
    return shape.reduce((a, b) => a * b, 1);
}

function positionToIndex(ordinal: number, shape: Shape, out: number[]): void {
    for (let i = shape.length - 1; i >= 0; i--) {
        out[i] = ordinal % shape[i]!;
        ordinal = Math.trunc(ordinal / shape[i]!);
    }
}

function leadingOffset(index: number[], stride: Stride, count: number): number {
    let position = 0;
    for (let i = 0; i < count; i++) position += index[i]! * stride[i]!;
    return position;
}

function same(a: Shape, b: Shape): boolean {
    return a.length === b.length && a.every((v, i) => v === b[i]);
}

function contiguous(shape: Shape, stride: Stride): boolean {
    let expected = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
        if (shape[i]! > 1 && stride[i] !== expected) return false;
        expected *= shape[i]!;
    }
    return true;
}

function floatBits(value: number): number {
    const buffer = new ArrayBuffer(4);
    new Float32Array(buffer)[0] = value;
    return new Uint32Array(buffer)[0]!;
}

const DEFAULT_PARAM_ARENA_BYTES = 2 * 1024 * 1024;
const MAX_BATCH_DISPATCHES = 2048;

export function dispatch1d(workgroups: number, maxWorkgroupsPerDim = 65535): [number, number] {
    if (workgroups <= 0) return [0, 0];
    if (workgroups <= maxWorkgroupsPerDim) return [workgroups, 1];
    const y = Math.ceil(workgroups / maxWorkgroupsPerDim);
    if (y > maxWorkgroupsPerDim) {
        throw new Error(`WebGPU dispatch of ${workgroups} workgroups exceeds 2D limit (${maxWorkgroupsPerDim}x${maxWorkgroupsPerDim})`);
    }
    return [maxWorkgroupsPerDim, y];
}

export class WebGpuBackend implements DeviceBackend {
    readonly kind = 'webgpu' as const;
    readonly supportsSynchronousRead = false;
    private readonly pipelines = new Map<string, GPUComputePipeline>();
    private readonly free = new Map<number, GPUBuffer[]>();
    private readonly paramAlign: number;
    private readonly maxWorkgroupsPerDim: number;
    private paramCapacity: number;
    private paramBuffer: GPUBuffer;
    private paramStagingBytes: Uint8Array<ArrayBuffer>;
    private paramStagingU32: Uint32Array<ArrayBuffer>;
    private paramCursor = 0;
    private encoder: GPUCommandEncoder | null = null;
    private pass: GPUComputePassEncoder | null = null;
    private pendingDispatches = 0;

    constructor(readonly device: GPUDevice) {
        const limits = device.limits;
        const uniformAlign = limits?.minUniformBufferOffsetAlignment ?? 256;
        const storageAlign = limits?.minStorageBufferOffsetAlignment ?? 256;
        this.paramAlign = Math.max(uniformAlign, storageAlign, 256);
        this.maxWorkgroupsPerDim = limits?.maxComputeWorkgroupsPerDimension ?? 65535;
        const maxBinding = limits?.maxStorageBufferBindingSize ?? DEFAULT_PARAM_ARENA_BYTES;
        const maxBuffer = limits?.maxBufferSize ?? DEFAULT_PARAM_ARENA_BYTES;
        const cap = Math.min(DEFAULT_PARAM_ARENA_BYTES, maxBinding, maxBuffer);
        this.paramCapacity = Math.max(this.paramAlign * 4, Math.floor(cap / this.paramAlign) * this.paramAlign);
        this.paramBuffer = this.createParamBuffer(this.paramCapacity);
        const staging = new ArrayBuffer(this.paramCapacity);
        this.paramStagingBytes = new Uint8Array(staging);
        this.paramStagingU32 = new Uint32Array(staging);
    }

    private dispatch1d(workgroups: number): [number, number] {
        return dispatch1d(workgroups, this.maxWorkgroupsPerDim);
    }

    private createParamBuffer(byteSize: number): GPUBuffer {
        return this.device.createBuffer({
            size: byteSize,
            usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST,
        });
    }

    private ensureEncoder(): GPUCommandEncoder {
        this.encoder ??= this.device.createCommandEncoder();
        return this.encoder;
    }

    private ensureComputePass(): GPUComputePassEncoder {
        this.pass ??= this.ensureEncoder().beginComputePass();
        return this.pass;
    }

    private endPass(): void {
        if (this.pass) {
            this.pass.end();
            this.pass = null;
        }
    }

    private flush(): void {
        if (!this.encoder) return;
        this.endPass();
        const encoder = this.encoder;
        const paramBytes = this.paramCursor;
        this.encoder = null;
        this.paramCursor = 0;
        this.pendingDispatches = 0;
        if (paramBytes > 0) {
            this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramStagingBytes, 0, paramBytes);
        }
        this.device.queue.submit([encoder.finish()]);
    }

    isStorage(value: unknown): boolean { return value instanceof WebGPUStorage && !value.released; }

    private takeBuffer(byteSize: number): GPUBuffer {
        const list = this.free.get(byteSize);
        const reused = list?.pop();
        if (reused) return reused;
        return this.device.createBuffer({
            size: byteSize,
            usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
        });
    }

    alloc(numel: number, fill = 0): WebGPUStorage {
        const byteSize = Math.max(4, numel * Float32Array.BYTES_PER_ELEMENT);
        const storage = new WebGPUStorage(this.takeBuffer(byteSize), numel, byteSize);
        this.fill(storage, fill);
        return storage;
    }

    empty(numel: number): WebGPUStorage {
        const byteSize = Math.max(4, numel * Float32Array.BYTES_PER_ELEMENT);
        return new WebGPUStorage(this.takeBuffer(byteSize), numel, byteSize);
    }

    retain(storage: BackendStorage): void { gpuStorage(storage).owners++; }

    release(storage: BackendStorage): void {
        const value = gpuStorage(storage);
        value.owners--;
        if (value.owners < 0) throw new Error('WebGPU storage released too many times');
        if (value.owners === 0) {
            value.released = true;
            // Every command uses this device's single ordered queue. Reusing
            // the same GPUBuffer is safe: any later write is submitted after
            // all earlier reads that referenced it. Never destroy pooled
            // data buffers until backend shutdown.
            let list = this.free.get(value.byteSize);
            if (!list) {
                list = [];
                this.free.set(value.byteSize, list);
            }
            list.push(value.buffer);
        }
    }

    private pipeline(key: string, shader: string): GPUComputePipeline {
        let pipeline = this.pipelines.get(key);
        if (!pipeline) {
            pipeline = this.device.createComputePipeline({
                layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: shader }), entryPoint: 'main' },
            });
            this.pipelines.set(key, pipeline);
        }
        return pipeline;
    }

    private allocParams(values: number[], uniform = false): GPUBufferBinding {
        const rawBytes = values.length * Uint32Array.BYTES_PER_ELEMENT;
        const byteSize = uniform
            ? Math.max(16, Math.ceil(rawBytes / 16) * 16)
            : Math.max(4, rawBytes);
        const alignedSize = Math.ceil(byteSize / this.paramAlign) * this.paramAlign;

        if (alignedSize > this.paramCapacity) {
            this.flush();
            this.paramCapacity = alignedSize;
            this.paramBuffer = this.createParamBuffer(this.paramCapacity);
            const staging = new ArrayBuffer(this.paramCapacity);
            this.paramStagingBytes = new Uint8Array(staging);
            this.paramStagingU32 = new Uint32Array(staging);
        } else if (this.paramCursor + alignedSize > this.paramCapacity) {
            this.flush();
        }

        const offset = this.paramCursor;
        const wordOffset = offset >>> 2;
        for (let i = 0; i < values.length; i++) {
            this.paramStagingU32[wordOffset + i] = values[i]! >>> 0;
        }
        const totalWords = byteSize >>> 2;
        for (let i = values.length; i < totalWords; i++) {
            this.paramStagingU32[wordOffset + i] = 0;
        }
        this.paramCursor = offset + alignedSize;
        return { buffer: this.paramBuffer, offset, size: byteSize };
    }

    private pad(values: number[]): number[] {
        if (values.length > MAX_DIMS) throw new Error(`WebGPU tensors support at most ${MAX_DIMS} dimensions`);
        if (values.some(v => v < 0 || !Number.isSafeInteger(v))) throw new Error('WebGPU shapes and strides must be non-negative integers');
        return [...values, ...new Array(MAX_DIMS - values.length).fill(0)];
    }

    private submit(
        key: string,
        shader: string,
        entries: GPUBindGroupEntry[],
        workgroups: [number, number?, number?],
    ): void {
        const wx = workgroups[0];
        const wy = workgroups[1] ?? 1;
        const wz = workgroups[2] ?? 1;
        if (wx <= 0 || wy <= 0 || wz <= 0) return;

        const pipeline = this.pipeline(key, shader);
        const bindGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
        const pass = this.ensureComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(wx, wy, wz);
        this.pendingDispatches++;
        if (this.pendingDispatches >= MAX_BATCH_DISPATCHES) {
            this.flush();
        }
    }

    fill(storage: BackendStorage, value: number): void {
        const target = gpuStorage(storage);
        if (target.numel === 0) return;
        if (value === 0) {
            this.endPass();
            this.ensureEncoder().clearBuffer(target.buffer);
            return;
        }
        const params = this.allocParams([target.numel, floatBits(value)], true);
        this.submit('fill', FILL_SHADER, [
            { binding: 0, resource: { buffer: target.buffer } },
            { binding: 1, resource: params },
        ], this.dispatch1d(Math.ceil(target.numel / WORKGROUP_SIZE)));
    }

    copyFromHost(storage: BackendStorage, values: Float32Array): void {
        const target = gpuStorage(storage);
        if (values.length !== target.numel) throw new Error('copyFromHost length does not match storage');
        if (values.length === 0) return;
        // Flush any buffered commands first so queue.writeBuffer does not run
        // ahead of earlier GPU reads/writes targeting the same (or pooled) buffer.
        this.flush();
        this.device.queue.writeBuffer(target.buffer, 0, values);
    }

    copyToHost(_storage: BackendStorage): Float32Array {
        throw new Error('WebGPU readback is asynchronous; use readStorageAsync() or Tensor.toFloat32()');
    }

    async copyToHostAsync(storage: BackendStorage): Promise<Float32Array> {
        const source = gpuStorage(storage);
        if (source.numel === 0) return new Float32Array();
        const staging = this.device.createBuffer({
            size: source.byteSize,
            usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST,
        });
        try {
            this.endPass();
            this.ensureEncoder().copyBufferToBuffer(source.buffer, 0, staging, 0, source.byteSize);
            this.flush();
            await staging.mapAsync(MAP_MODE_READ);
            const result = new Float32Array(staging.getMappedRange()).slice(0, source.numel);
            staging.unmap();
            return result;
        } finally {
            staging.destroy();
        }
    }

    async synchronize(): Promise<void> {
        this.flush();
        await this.device.queue.onSubmittedWorkDone();
    }

    private copyStorage(source: WebGPUStorage, target: WebGPUStorage): void {
        this.endPass();
        this.ensureEncoder().copyBufferToBuffer(source.buffer, 0, target.buffer, 0, Math.min(source.byteSize, target.byteSize));
    }

    map(op: UnaryOp, outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride): void {
        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage);
        const size = product(outShape);
        if (size === 0) return;
        const aligned = same(outShape, inShape) && contiguous(outShape, outStride) && contiguous(inShape, inStride);
        if (out.buffer === input.buffer) {
            if (aligned) {
                const params = this.allocParams([size], true);
                this.submit(`map:${op}:inplace`, inPlaceAlignedMapShader(op), [
                    { binding: 0, resource: { buffer: out.buffer } },
                    { binding: 1, resource: params },
                ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
                return;
            }
            const temp = this.empty(out.numel);
            this.map(op, temp, outShape, outStride, input, inShape, inStride);
            this.copyStorage(temp, out);
            this.release(temp);
            return;
        }
        const params = aligned
            ? this.allocParams([size], true)
            : this.allocParams([size, outShape.length, inShape.length, 0,
                ...this.pad(outShape), ...this.pad(outStride), ...this.pad(inShape), ...this.pad(inStride)]);
        this.submit(`map:${op}:${aligned}`, aligned ? alignedMapShader(op) : stridedMapShader(op), [
            { binding: 0, resource: { buffer: input.buffer } },
            { binding: 1, resource: { buffer: out.buffer } },
            { binding: 2, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    zip(op: BinaryOp, outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        aStorage: BackendStorage, aShape: Shape, aStride: Stride,
        bStorage: BackendStorage, bShape: Shape, bStride: Stride): void {
        const out = gpuStorage(outStorage), a = gpuStorage(aStorage), b = gpuStorage(bStorage);
        const size = product(outShape);
        if (size === 0) return;
        const aligned = same(outShape, aShape) && same(outShape, bShape)
            && contiguous(outShape, outStride) && contiguous(aShape, aStride) && contiguous(bShape, bStride);
        const aliasA = out.buffer === a.buffer;
        const aliasB = out.buffer === b.buffer;
        if (aliasA || aliasB) {
            if (aligned) {
                const params = this.allocParams([size], true);
                if (aliasA && aliasB) {
                    this.submit(`zip:${op}:inplace:both`, inPlaceAlignedZipShader(op, 'both'), [
                        { binding: 0, resource: { buffer: out.buffer } },
                        { binding: 1, resource: params },
                    ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
                } else if (aliasA) {
                    this.submit(`zip:${op}:inplace:left`, inPlaceAlignedZipShader(op, 'left'), [
                        { binding: 0, resource: { buffer: out.buffer } },
                        { binding: 1, resource: { buffer: b.buffer } },
                        { binding: 2, resource: params },
                    ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
                } else {
                    this.submit(`zip:${op}:inplace:right`, inPlaceAlignedZipShader(op, 'right'), [
                        { binding: 0, resource: { buffer: out.buffer } },
                        { binding: 1, resource: { buffer: a.buffer } },
                        { binding: 2, resource: params },
                    ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
                }
                return;
            }
            const temp = this.empty(out.numel);
            this.zip(op, temp, outShape, outStride, a, aShape, aStride, b, bShape, bStride);
            this.copyStorage(temp, out);
            this.release(temp);
            return;
        }
        const params = aligned
            ? this.allocParams([size], true)
            : this.allocParams([size, outShape.length, aShape.length, bShape.length,
                ...this.pad(outShape), ...this.pad(outStride),
                ...this.pad(aShape), ...this.pad(aStride),
                ...this.pad(bShape), ...this.pad(bStride)]);
        this.submit(`zip:${op}:${aligned}`, aligned ? alignedZipShader(op) : stridedZipShader(op), [
            { binding: 0, resource: { buffer: a.buffer } },
            { binding: 1, resource: { buffer: b.buffer } },
            { binding: 2, resource: { buffer: out.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    reduce(op: ReduceOp, outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride, dim: number): void {
        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage);
        const outSize = product(outShape);
        if (outSize === 0) return;
        const params = this.allocParams([outSize, inShape.length, dim, inShape[dim]!,
            ...this.pad(outShape), ...this.pad(outStride), ...this.pad(inShape), ...this.pad(inStride)]);
        this.submit(`reduce:${op}`, reduceShader(op), [
            { binding: 0, resource: { buffer: input.buffer } },
            { binding: 1, resource: { buffer: out.buffer } },
            { binding: 2, resource: params },
        ], this.dispatch1d(outSize));
    }

    matmul(outStorage: BackendStorage, _outShape: Shape, outStride: Stride,
        aStorage: BackendStorage, aShape: Shape, aStride: Stride,
        bStorage: BackendStorage, bShape: Shape, bStride: Stride): void {
        if (aShape.length !== bShape.length || aShape.length < 2)
            throw new Error('WebGPU matmul requires matching ranks of at least 2');
        const rank = aShape.length;
        for (let i = 0; i < rank - 2; i++)
            if (aShape[i] !== bShape[i]) throw new Error('WebGPU matmul batch dimensions must match');
        const m = aShape[rank - 2]!, k = aShape[rank - 1]!, n = bShape[rank - 1]!;
        if (k !== bShape[rank - 2]) throw new Error('WebGPU matmul inner dimensions must match');

        const batchRank = rank - 2;
        const batchShape = aShape.slice(0, batchRank);
        let batch = 1;
        for (const dim of batchShape) batch *= dim;
        if (batch === 0 || m === 0 || n === 0) return;

        const out = gpuStorage(outStorage), a = gpuStorage(aStorage), b = gpuStorage(bStorage);
        const batchIndex = new Array(batchRank).fill(0);
        for (let ordinal = 0; ordinal < batch; ordinal++) {
            let aBase = 0, bBase = 0, outBase = 0;
            if (batchRank > 0) {
                positionToIndex(ordinal, batchShape, batchIndex);
                aBase = leadingOffset(batchIndex, aStride, batchRank);
                bBase = leadingOffset(batchIndex, bStride, batchRank);
                outBase = leadingOffset(batchIndex, outStride, batchRank);
            }
            const params = this.allocParams([
                m, n, k,
                outStride[rank - 2]!, outStride[rank - 1]!,
                aStride[rank - 2]!, aStride[rank - 1]!,
                bStride[rank - 2]!, bStride[rank - 1]!,
                aBase, bBase, outBase,
            ]);
            this.submit('matmul:tiled16', MATMUL_SHADER, [
                { binding: 0, resource: { buffer: a.buffer } }, { binding: 1, resource: { buffer: b.buffer } },
                { binding: 2, resource: { buffer: out.buffer } }, { binding: 3, resource: params },
            ], [Math.ceil(n / 16), Math.ceil(m / 16)]);
        }
    }

    conv1d(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        weightStorage: BackendStorage, weightShape: Shape, weightStride: Stride, reverse: boolean): void {
        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage), weight = gpuStorage(weightStorage);
        const values = [outShape[0]!, outShape[1]!, outShape[2]!, inShape[1]!, inShape[2]!, weightShape[2]!, Number(reverse),
            ...outStride, ...inStride, ...weightStride];
        const params = this.allocParams(values);
        this.submit('conv1d', CONV1D_SHADER, [
            { binding: 0, resource: { buffer: input.buffer } }, { binding: 1, resource: { buffer: weight.buffer } },
            { binding: 2, resource: { buffer: out.buffer } }, { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(product(outShape) / WORKGROUP_SIZE)));
    }

    conv2d(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        weightStorage: BackendStorage, weightShape: Shape, weightStride: Stride, reverse: boolean): void {
        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage), weight = gpuStorage(weightStorage);
        const values = [outShape[0]!, outShape[1]!, outShape[2]!, outShape[3]!, inShape[1]!, inShape[2]!, inShape[3]!,
            weightShape[2]!, weightShape[3]!, Number(reverse), ...outStride, ...inStride, ...weightStride];
        const params = this.allocParams(values);
        this.submit('conv2d', CONV2D_SHADER, [
            { binding: 0, resource: { buffer: input.buffer } }, { binding: 1, resource: { buffer: weight.buffer } },
            { binding: 2, resource: { buffer: out.buffer } }, { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(product(outShape) / WORKGROUP_SIZE)));
    }

    sgd(paramStorage: BackendStorage, shape: Shape, stride: Stride,
        gradStorage: BackendStorage, _gradShape: Shape, gradStride: Stride, lr: number): void {
        if (!contiguous(shape, stride) || !contiguous(shape, gradStride)) throw new Error('WebGPU SGD requires contiguous tensors');
        const param = gpuStorage(paramStorage), grad = gpuStorage(gradStorage), size = product(shape);
        const params = this.allocParams([size, floatBits(lr)]);
        this.submit('sgd', SGD_SHADER, [
            { binding: 0, resource: { buffer: param.buffer } }, { binding: 1, resource: { buffer: grad.buffer } },
            { binding: 2, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    sgdMomentum(paramStorage: BackendStorage, shape: Shape, stride: Stride,
        gradStorage: BackendStorage, _gradShape: Shape, gradStride: Stride,
        velocityStorage: BackendStorage, _velocityShape: Shape, velocityStride: Stride,
        lr: number, beta: number): void {
        if (!contiguous(shape, stride) || !contiguous(shape, gradStride) || !contiguous(shape, velocityStride))
            throw new Error('WebGPU SGD momentum requires contiguous tensors');
        const param = gpuStorage(paramStorage), grad = gpuStorage(gradStorage), velocity = gpuStorage(velocityStorage);
        const size = product(shape), params = this.allocParams([size, floatBits(lr), floatBits(beta)]);
        this.submit('sgdMomentum', SGD_MOMENTUM_SHADER, [
            { binding: 0, resource: { buffer: param.buffer } }, { binding: 1, resource: { buffer: grad.buffer } },
            { binding: 2, resource: { buffer: velocity.buffer } }, { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    adamw(paramStorage: BackendStorage, shape: Shape, stride: Stride,
        gradStorage: BackendStorage, _gradShape: Shape, gradStride: Stride,
        mStorage: BackendStorage, _mShape: Shape, mStride: Stride,
        vStorage: BackendStorage, _vShape: Shape, vStride: Stride,
        lr: number, beta1: number, beta2: number, eps: number, weightDecay: number, t: number): void {
        if (!contiguous(shape, stride) || !contiguous(shape, gradStride)
            || !contiguous(shape, mStride) || !contiguous(shape, vStride))
            throw new Error('WebGPU AdamW requires contiguous tensors');
        if (t < 1) throw new Error('AdamW t must be at least 1');

        const param = gpuStorage(paramStorage), grad = gpuStorage(gradStorage);
        const m = gpuStorage(mStorage), v = gpuStorage(vStorage), size = product(shape);
        const params = this.allocParams([
            size, floatBits(lr), floatBits(beta1), floatBits(beta2),
            floatBits(eps), floatBits(weightDecay),
            floatBits(1 - Math.pow(beta1, t)), floatBits(1 - Math.pow(beta2, t)),
        ]);
        this.submit('adamw', ADAMW_SHADER, [
            { binding: 0, resource: { buffer: param.buffer } },
            { binding: 1, resource: { buffer: grad.buffer } },
            { binding: 2, resource: { buffer: m.buffer } },
            { binding: 3, resource: { buffer: v.buffer } },
            { binding: 4, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    gather(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        indiciesStorage: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        valuesStorage: BackendStorage, valuesShape: Shape, valuesStride: Stride,
        dim: number): void {
        const out = gpuStorage(outStorage), indicies = gpuStorage(indiciesStorage), values = gpuStorage(valuesStorage);
        if (out.buffer === indicies.buffer || out.buffer === values.buffer) {
            const temp = this.empty(out.numel);
            this.gather(temp, outShape, outStride, indicies, indiciesShape, indiciesStride, values, valuesShape, valuesStride, dim);
            this.copyStorage(temp, out);
            this.release(temp);
            return;
        }
        if (dim < 0 || dim >= outShape.length)
            throw new Error('gather received dim outside dimensions of out');
        if (indiciesShape.length !== valuesShape.length)
            throw new Error('indicies, and values have differing ranks inside gather');
        for (let i = 0; i < indiciesShape.length; i++) {
            if (i !== dim && (indiciesShape[i]! < 0 || indiciesShape[i]! > valuesShape[i]!))
                throw new Error('gather received incompatible shapes for indicies and values');
        }

        const size = product(outShape);
        if (size === 0) return;
        const params = this.allocParams([
            size, outShape.length, indiciesShape.length, dim,
            ...this.pad(outShape), ...this.pad(outStride),
            ...this.pad(indiciesStride), ...this.pad(valuesStride),
        ]);
        this.submit('gather', GATHER_SHADER, [
            { binding: 0, resource: { buffer: indicies.buffer } },
            { binding: 1, resource: { buffer: values.buffer } },
            { binding: 2, resource: { buffer: out.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    scatter(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        indiciesStorage: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        gradStorage: BackendStorage, gradShape: Shape, gradStride: Stride,
        dim: number): void {
        const out = gpuStorage(outStorage);
        let indicies = gpuStorage(indiciesStorage);
        let grad = gpuStorage(gradStorage);
        const copies: WebGPUStorage[] = [];
        if (out.buffer === indicies.buffer) {
            const copy = this.empty(indicies.numel);
            this.copyStorage(indicies, copy);
            indicies = copy;
            copies.push(copy);
        }
        if (out.buffer === grad.buffer) {
            const copy = this.empty(grad.numel);
            this.copyStorage(grad, copy);
            grad = copy;
            copies.push(copy);
        }
        if (dim < 0 || dim >= gradShape.length)
            throw new Error('scatter received dim outside dimensions of grad');
        if (indiciesShape.length !== outShape.length || indiciesShape.length !== gradShape.length)
            throw new Error('indicies, out, and grad have differing ranks inside scatter');
        for (let i = 0; i < indiciesShape.length; i++) {
            if (i !== dim && (indiciesShape[i]! < 0 || indiciesShape[i]! > outShape[i]!))
                throw new Error('scatter received incompatible shapes for indicies and out');
        }

        const size = product(gradShape);
        if (size === 0) {
            copies.forEach(copy => this.release(copy));
            return;
        }
        const params = this.allocParams([
            size, gradShape.length, indiciesShape.length, dim,
            ...this.pad(gradShape), ...this.pad(gradStride),
            ...this.pad(indiciesStride), ...this.pad(outStride),
        ]);
        this.submit('scatter', SCATTER_SHADER, [
            { binding: 0, resource: { buffer: indicies.buffer } },
            { binding: 1, resource: { buffer: grad.buffer } },
            { binding: 2, resource: { buffer: out.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
        copies.forEach(copy => this.release(copy));
    }

    embedding(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        indiciesStorage: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        tableStorage: BackendStorage, tableShape: Shape, tableStride: Stride,
        features: number): void {
        const out = gpuStorage(outStorage), indicies = gpuStorage(indiciesStorage), table = gpuStorage(tableStorage);
        if (tableShape.length !== 2)
            throw new Error('embedding received table with dimensions not equal to 2, received: ' + tableShape.length);
        if (indiciesShape.length + 1 !== outShape.length)
            throw new Error('embedding received indicies/out with bad dimensions, received indicies.rank: ' + indiciesShape.length + ', out.rank: ' + outShape.length);
        for (let i = 0; i < indiciesShape.length; i++) {
            if (indiciesShape[i] !== outShape[i])
                throw new Error('embedding received indicies/out with bad shapes');
        }
        if (tableShape[1] !== features || outShape[outShape.length - 1] !== features)
            throw new Error('embedding received out with bad shape, last element of out.shape must equal features');

        const size = product(outShape);
        if (size === 0) return;
        const aligned = contiguous(outShape, outStride) && contiguous(indiciesShape, indiciesStride) && contiguous(tableShape, tableStride);
        if (aligned) {
            const params = this.allocParams([size, features], true);
            this.submit('embedding:contiguous', EMBEDDING_CONTIGUOUS_SHADER, [
                { binding: 0, resource: { buffer: indicies.buffer } },
                { binding: 1, resource: { buffer: table.buffer } },
                { binding: 2, resource: { buffer: out.buffer } },
                { binding: 3, resource: params },
            ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
            return;
        }
        const params = this.allocParams([
            size, outShape.length, indiciesShape.length, 0,
            ...this.pad(outShape), ...this.pad(outStride),
            ...this.pad(indiciesStride), ...this.pad(tableStride),
        ]);
        this.submit('embedding', EMBEDDING_SHADER, [
            { binding: 0, resource: { buffer: indicies.buffer } },
            { binding: 1, resource: { buffer: table.buffer } },
            { binding: 2, resource: { buffer: out.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    embeddingBackward(tableStorage: BackendStorage, tableShape: Shape, tableStride: Stride,
        indiciesStorage: BackendStorage, indiciesShape: Shape, indiciesStride: Stride,
        gradStorage: BackendStorage, gradShape: Shape, gradStride: Stride,
        features: number): void {
        if (tableShape.length !== 2)
            throw new Error('embeddingBackward received table with dimensions not equal to 2, received: ' + tableShape.length);
        if (indiciesShape.length + 1 !== gradShape.length)
            throw new Error('embeddingBackward received indicies/grad with bad dimensions, received indicies.rank: ' + indiciesShape.length + ', grad.rank: ' + gradShape.length);
        for (let i = 0; i < indiciesShape.length; i++) {
            if (indiciesShape[i] !== gradShape[i])
                throw new Error('embeddingBackward received indicies/grad with bad shapes');
        }
        if (tableShape[1] !== features || gradShape[gradShape.length - 1] !== features)
            throw new Error('embeddingBackward received grad with bad shape, last element of grad.shape must equal features');

        const table = gpuStorage(tableStorage);
        let indicies = gpuStorage(indiciesStorage);
        let grad = gpuStorage(gradStorage);
        const copies: WebGPUStorage[] = [];
        if (table.buffer === indicies.buffer) {
            const copy = this.empty(indicies.numel);
            this.copyStorage(indicies, copy);
            indicies = copy;
            copies.push(copy);
        }
        if (table.buffer === grad.buffer) {
            const copy = this.empty(grad.numel);
            this.copyStorage(grad, copy);
            grad = copy;
            copies.push(copy);
        }

        const size = product(gradShape);
        if (size === 0) {
            copies.forEach(copy => this.release(copy));
            return;
        }
        const aligned = contiguous(gradShape, gradStride) && contiguous(indiciesShape, indiciesStride) && contiguous(tableShape, tableStride);
        if (aligned) {
            const params = this.allocParams([size, features], true);
            this.submit('embeddingBackward:contiguous', EMBEDDING_BACKWARD_CONTIGUOUS_SHADER, [
                { binding: 0, resource: { buffer: indicies.buffer } },
                { binding: 1, resource: { buffer: grad.buffer } },
                { binding: 2, resource: { buffer: table.buffer } },
                { binding: 3, resource: params },
            ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
            copies.forEach(copy => this.release(copy));
            return;
        }
        const params = this.allocParams([
            size, gradShape.length, indiciesShape.length, 0,
            ...this.pad(gradShape), ...this.pad(gradStride),
            ...this.pad(indiciesStride), ...this.pad(tableStride),
        ]);
        this.submit('embeddingBackward', EMBEDDING_BACKWARD_SHADER, [
            { binding: 0, resource: { buffer: indicies.buffer } },
            { binding: 1, resource: { buffer: grad.buffer } },
            { binding: 2, resource: { buffer: table.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
        copies.forEach(copy => this.release(copy));
    }

    layernorm(outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        gammaStorage: BackendStorage, gammaShape: Shape, gammaStride: Stride,
        betaStorage: BackendStorage, betaShape: Shape, betaStride: Stride,
        meanStorage: BackendStorage, meanShape: Shape, meanStride: Stride,
        invStdStorage: BackendStorage, invStdShape: Shape, invStdStride: Stride,
        epsilon: number): void {
        if (!same(outShape, inShape)) throw new Error('layernorm input/output shape mismatch');
        if (inShape.length < 1) throw new Error('layernorm expects an input with rank at least 1');
        if (inShape.length > MAX_DIMS) throw new Error(`WebGPU tensors support at most ${MAX_DIMS} dimensions`);
        const features = inShape[inShape.length - 1]!;
        if (features <= 0) throw new Error('layernorm requires a non-empty normalized dimension');
        const rows = product(inShape) / features;
        if (gammaShape.length !== 1 || gammaShape[0] !== features ||
            betaShape.length !== 1 || betaShape[0] !== features)
            throw new Error('layernorm gamma/beta shape mismatch');
        if (meanShape.length !== 1 || meanShape[0] !== rows ||
            invStdShape.length !== 1 || invStdShape[0] !== rows)
            throw new Error('layernorm saved-stat shape mismatch');
        if (!Number.isFinite(epsilon) || epsilon < 0)
            throw new Error('layernorm expects a finite non-negative epsilon');
        if (rows === 0) return;

        const output = gpuStorage(outStorage), input = gpuStorage(inputStorage);
        const gamma = gpuStorage(gammaStorage), beta = gpuStorage(betaStorage);
        const mean = gpuStorage(meanStorage), invStd = gpuStorage(invStdStorage);
        const params = this.allocParams([
            rows, features, inShape.length, floatBits(epsilon),
            ...this.pad(outStride), ...this.pad(inShape), ...this.pad(inStride),
            gammaStride[0]!, betaStride[0]!, meanStride[0]!, invStdStride[0]!,
        ]);
        this.submit('layernorm', LAYERNORM_SHADER, [
            { binding: 0, resource: { buffer: input.buffer } },
            { binding: 1, resource: { buffer: gamma.buffer } },
            { binding: 2, resource: { buffer: beta.buffer } },
            { binding: 3, resource: { buffer: output.buffer } },
            { binding: 4, resource: { buffer: mean.buffer } },
            { binding: 5, resource: { buffer: invStd.buffer } },
            { binding: 6, resource: params },
        ], this.dispatch1d(rows));
    }

    layernormBackward(
        gradInputStorage: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradGammaStorage: BackendStorage, gradGammaShape: Shape, gradGammaStride: Stride,
        gradBetaStorage: BackendStorage, gradBetaShape: Shape, gradBetaStride: Stride,
        gradOutputStorage: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        gammaStorage: BackendStorage, gammaShape: Shape, gammaStride: Stride,
        meanStorage: BackendStorage, meanShape: Shape, meanStride: Stride,
        invStdStorage: BackendStorage, invStdShape: Shape, invStdStride: Stride,
    ): void {
        if (!same(gradInputShape, inShape) || !same(gradOutputShape, inShape))
            throw new Error('layernormBackward input-gradient shape mismatch');
        if (inShape.length < 1 || inShape.length > MAX_DIMS)
            throw new Error(`WebGPU layernorm expects a rank between 1 and ${MAX_DIMS}`);
        const features = inShape[inShape.length - 1]!;
        if (features <= 0) throw new Error('layernormBackward requires a non-empty normalized dimension');
        const rows = product(inShape) / features;
        if (gammaShape.length !== 1 || gammaShape[0] !== features ||
            gradGammaShape.length !== 1 || gradGammaShape[0] !== features ||
            gradBetaShape.length !== 1 || gradBetaShape[0] !== features)
            throw new Error('layernormBackward parameter shape mismatch');
        if (meanShape.length !== 1 || meanShape[0] !== rows ||
            invStdShape.length !== 1 || invStdShape[0] !== rows)
            throw new Error('layernormBackward saved-stat shape mismatch');

        const gradInput = gpuStorage(gradInputStorage), gradGamma = gpuStorage(gradGammaStorage);
        const gradBeta = gpuStorage(gradBetaStorage), gradOutput = gpuStorage(gradOutputStorage);
        const input = gpuStorage(inputStorage), gamma = gpuStorage(gammaStorage);
        const mean = gpuStorage(meanStorage), invStd = gpuStorage(invStdStorage);
        if (rows > 0) {
            const inputParams = this.allocParams([
                rows, features, inShape.length, 0,
                ...this.pad(gradInputStride), ...this.pad(inShape),
                ...this.pad(gradOutputStride), ...this.pad(inStride),
                meanStride[0]!, invStdStride[0]!, gammaStride[0]!,
            ]);
            this.submit('layernormBackward:input', LAYERNORM_BACKWARD_INPUT_SHADER, [
                { binding: 0, resource: { buffer: gradOutput.buffer } },
                { binding: 1, resource: { buffer: input.buffer } },
                { binding: 2, resource: { buffer: gamma.buffer } },
                { binding: 3, resource: { buffer: mean.buffer } },
                { binding: 4, resource: { buffer: invStd.buffer } },
                { binding: 5, resource: { buffer: gradInput.buffer } },
                { binding: 6, resource: inputParams },
            ], this.dispatch1d(rows));
        }

        const paramParams = this.allocParams([
            rows, features, inShape.length, 0,
            ...this.pad(inShape), ...this.pad(gradOutputStride), ...this.pad(inStride),
            meanStride[0]!, invStdStride[0]!, gradGammaStride[0]!, gradBetaStride[0]!,
        ]);
        this.submit('layernormBackward:params', LAYERNORM_BACKWARD_PARAMS_SHADER, [
            { binding: 0, resource: { buffer: gradOutput.buffer } },
            { binding: 1, resource: { buffer: input.buffer } },
            { binding: 2, resource: { buffer: mean.buffer } },
            { binding: 3, resource: { buffer: invStd.buffer } },
            { binding: 4, resource: { buffer: gradGamma.buffer } },
            { binding: 5, resource: { buffer: gradBeta.buffer } },
            { binding: 6, resource: paramParams },
        ], this.dispatch1d(Math.ceil(features / WORKGROUP_SIZE)));
    }

    private softmaxForward(logarithmic: boolean,
        outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        dim: number, operation: string): void {
        if (!same(outShape, inShape)) throw new Error(`${operation} input/output shape mismatch`);
        if (inShape.length < 1 || inShape.length > MAX_DIMS)
            throw new Error(`WebGPU ${operation} expects a rank between 1 and ${MAX_DIMS}`);
        if (dim < 0 || dim >= inShape.length) throw new Error(`${operation} received dim outside the input rank`);
        const dimSize = inShape[dim]!;
        if (dimSize <= 0) throw new Error(`${operation} requires a non-empty normalized dimension`);
        const rows = product(inShape) / dimSize;
        if (rows === 0) return;

        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage);
        const params = this.allocParams([
            rows, dimSize, inShape.length, dim,
            ...this.pad(inShape), ...this.pad(outStride), ...this.pad(inStride),
        ]);
        this.submit(operation, softmaxShader(logarithmic), [
            { binding: 0, resource: { buffer: input.buffer } },
            { binding: 1, resource: { buffer: out.buffer } },
            { binding: 2, resource: params },
        ], this.dispatch1d(rows));
    }

    softmax(out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride, dim: number): void {
        this.softmaxForward(false, out, outShape, outStride, input, inShape, inStride, dim, 'softmax');
    }

    logSoftmax(out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride, dim: number): void {
        this.softmaxForward(true, out, outShape, outStride, input, inShape, inStride, dim, 'logSoftmax');
    }

    private softmaxBackwardImpl(logarithmic: boolean,
        gradInputStorage: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutputStorage: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        dim: number, operation: string): void {
        if (!same(gradInputShape, outShape) || !same(gradOutputShape, outShape))
            throw new Error(`${operation} gradient shape mismatch`);
        if (outShape.length < 1 || outShape.length > MAX_DIMS)
            throw new Error(`WebGPU ${operation} expects a rank between 1 and ${MAX_DIMS}`);
        if (dim < 0 || dim >= outShape.length) throw new Error(`${operation} received dim outside the input rank`);
        const dimSize = outShape[dim]!;
        if (dimSize <= 0) throw new Error(`${operation} requires a non-empty normalized dimension`);
        const rows = product(outShape) / dimSize;
        if (rows === 0) return;

        const gradInput = gpuStorage(gradInputStorage), gradOutput = gpuStorage(gradOutputStorage);
        const out = gpuStorage(outStorage);
        const params = this.allocParams([
            rows, dimSize, outShape.length, dim,
            ...this.pad(outShape), ...this.pad(gradInputStride),
            ...this.pad(gradOutputStride), ...this.pad(outStride),
        ]);
        this.submit(operation, softmaxBackwardShader(logarithmic), [
            { binding: 0, resource: { buffer: gradOutput.buffer } },
            { binding: 1, resource: { buffer: out.buffer } },
            { binding: 2, resource: { buffer: gradInput.buffer } },
            { binding: 3, resource: params },
        ], this.dispatch1d(rows));
    }

    softmaxBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        out: BackendStorage, outShape: Shape, outStride: Stride, dim: number,
    ): void {
        this.softmaxBackwardImpl(
            false, gradInput, gradInputShape, gradInputStride,
            gradOutput, gradOutputShape, gradOutputStride,
            out, outShape, outStride, dim, 'softmaxBackward',
        );
    }

    logSoftmaxBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        out: BackendStorage, outShape: Shape, outStride: Stride, dim: number,
    ): void {
        this.softmaxBackwardImpl(
            true, gradInput, gradInputShape, gradInputStride,
            gradOutput, gradOutputShape, gradOutputStride,
            out, outShape, outStride, dim, 'logSoftmaxBackward',
        );
    }

    private ropeImpl(backward: boolean,
        outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        inputStorage: BackendStorage, inShape: Shape, inStride: Stride,
        sinStorage: BackendStorage, sinShape: Shape, sinStride: Stride,
        cosStorage: BackendStorage, cosShape: Shape, cosStride: Stride,
        offset: number): void {
        if (!same(outShape, inShape)) throw new Error('rope input/output shape mismatch');
        if (inShape.length < 2 || inShape.length > MAX_DIMS)
            throw new Error(`WebGPU rope expects a rank between 2 and ${MAX_DIMS}`);
        const features = inShape[inShape.length - 1]!;
        if (features <= 0 || features % 2 !== 0)
            throw new Error('rope expects an even, non-empty head dimension');
        if (!Number.isInteger(offset) || offset < 0)
            throw new Error('rope expects a non-negative integer offset');
        const half = features / 2;
        const sequence = inShape[inShape.length - 2]!;
        if (sinShape.length !== 2 || cosShape.length !== 2
            || sinShape[1] !== half || cosShape[1] !== half
            || sinShape[0]! < sequence + offset || cosShape[0]! < sequence + offset)
            throw new Error('rope received invalid sin/cos shapes');
        const size = product(inShape);
        if (size === 0) return;

        const out = gpuStorage(outStorage), input = gpuStorage(inputStorage);
        const sin = gpuStorage(sinStorage), cos = gpuStorage(cosStorage);
        const params = this.allocParams([
            size, inShape.length, features, half, offset,
            ...this.pad(inShape), ...this.pad(outStride), ...this.pad(inStride),
            sinStride[0]!, sinStride[1]!, cosStride[0]!, cosStride[1]!,
        ]);
        this.submit(backward ? 'ropeBackward' : 'rope', ropeShader(backward), [
            { binding: 0, resource: { buffer: input.buffer } },
            { binding: 1, resource: { buffer: sin.buffer } },
            { binding: 2, resource: { buffer: cos.buffer } },
            { binding: 3, resource: { buffer: out.buffer } },
            { binding: 4, resource: params },
        ], this.dispatch1d(Math.ceil(size / WORKGROUP_SIZE)));
    }

    rope(out: BackendStorage, outShape: Shape, outStride: Stride,
        input: BackendStorage, inShape: Shape, inStride: Stride,
        sin: BackendStorage, sinShape: Shape, sinStride: Stride,
        cos: BackendStorage, cosShape: Shape, cosStride: Stride,
        offset: number): void {
        this.ropeImpl(false, out, outShape, outStride, input, inShape, inStride,
            sin, sinShape, sinStride, cos, cosShape, cosStride, offset);
    }

    ropeBackward(
        gradInput: BackendStorage, gradInputShape: Shape, gradInputStride: Stride,
        gradOutput: BackendStorage, gradOutputShape: Shape, gradOutputStride: Stride,
        sin: BackendStorage, sinShape: Shape, sinStride: Stride,
        cos: BackendStorage, cosShape: Shape, cosStride: Stride,
        offset: number): void {
        this.ropeImpl(true,
            gradInput, gradInputShape, gradInputStride,
            gradOutput, gradOutputShape, gradOutputStride,
            sin, sinShape, sinStride, cos, cosShape, cosStride, offset);
    }

    private attentionDimensions(
        outShape: Shape, lseShape: Shape,
        queryShape: Shape, keyShape: Shape, valueShape: Shape,
        scale: number, operation: string,
    ): [number, number, number, number] {
        if (queryShape.length !== 4)
            throw new Error(`${operation} expects rank-4 [batch, heads, time, headDim] inputs`);
        if (!same(outShape, queryShape)
            || !same(keyShape, queryShape) || !same(valueShape, queryShape))
            throw new Error(`${operation} input/output shape mismatch`);
        const batches = queryShape[0]!, heads = queryShape[1]!;
        const time = queryShape[2]!, headDim = queryShape[3]!;
        if (batches <= 0 || heads <= 0 || time <= 0)
            throw new Error(`${operation} requires non-empty batch, head, and time dimensions`);
        if (headDim !== 32 && headDim !== 64 && headDim !== 128)
            throw new Error(`${operation} supports head dimensions 32, 64, and 128`);
        if (lseShape.length !== 3
            || lseShape[0] !== batches || lseShape[1] !== heads || lseShape[2] !== time)
            throw new Error(`${operation} expects lse shape [batch, heads, time]`);
        if (!Number.isFinite(scale)) throw new Error(`${operation} expects a finite scale`);
        return [batches, heads, time, headDim];
    }

    private attentionPrefix(
        outShape: Shape, lseShape: Shape,
        queryShape: Shape, keyShape: Shape, valueShape: Shape,
        scale: number, causal: boolean, offset: number,
    ): [number, number, number, number] {
        if (queryShape.length !== 4 || keyShape.length !== 4 || valueShape.length !== 4)
            throw new Error('attention expects rank-4 [batch, heads, time, headDim] inputs');
        if (!same(outShape, queryShape) || !same(valueShape, keyShape))
            throw new Error('attention input/output shape mismatch');
        const batches = queryShape[0]!, heads = queryShape[1]!;
        const time = queryShape[2]!, headDim = queryShape[3]!;
        const kvLen = keyShape[2]!;
        if (keyShape[0] !== batches || keyShape[1] !== heads || keyShape[3] !== headDim)
            throw new Error('attention key batch, heads, and head dimension must match the query');
        if (batches <= 0 || heads <= 0 || time <= 0 || kvLen <= 0)
            throw new Error('attention requires non-empty batch, head, and time dimensions');
        if (headDim !== 32 && headDim !== 64 && headDim !== 128)
            throw new Error('attention supports head dimensions 32, 64, and 128');
        if (lseShape.length !== 3
            || lseShape[0] !== batches || lseShape[1] !== heads || lseShape[2] !== time)
            throw new Error('attention expects lse shape [batch, heads, time]');
        if (!Number.isFinite(scale)) throw new Error('attention expects a finite scale');
        if (!Number.isInteger(offset) || offset < 0)
            throw new Error('attention expects a non-negative integer offset');
        if (causal && offset + time > kvLen)
            throw new Error('attention causal offset does not fit the key prefix');
        return [batches, heads, time, headDim];
    }

    attention(
        outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        lseStorage: BackendStorage, lseShape: Shape, lseStride: Stride,
        queryStorage: BackendStorage, queryShape: Shape, queryStride: Stride,
        keyStorage: BackendStorage, keyShape: Shape, keyStride: Stride,
        valueStorage: BackendStorage, valueShape: Shape, valueStride: Stride,
        scale: number, causal: boolean, offset: number): void {
        const [batches, heads, time, headDim] = this.attentionPrefix(
            outShape, lseShape, queryShape, keyShape, valueShape, scale, causal, offset);
        const kvLen = keyShape[2]!;
        const out = gpuStorage(outStorage), lse = gpuStorage(lseStorage);
        const query = gpuStorage(queryStorage), key = gpuStorage(keyStorage);
        const value = gpuStorage(valueStorage);
        const params = this.allocParams([
            batches, heads, time, headDim, floatBits(scale), Number(causal),
            ...outStride, ...lseStride, ...queryStride, ...keyStride, ...valueStride,
            kvLen, offset,
        ]);
        const workgroups = batches * heads * Math.ceil(time / ATTENTION_TILE);
        this.submit(`attention:${headDim}`, attentionShader(headDim), [
            { binding: 0, resource: { buffer: query.buffer } },
            { binding: 1, resource: { buffer: key.buffer } },
            { binding: 2, resource: { buffer: value.buffer } },
            { binding: 3, resource: { buffer: out.buffer } },
            { binding: 4, resource: { buffer: lse.buffer } },
            { binding: 5, resource: params },
        ], this.dispatch1d(workgroups));
    }

    writeTimeSlice(
        dstStorage: BackendStorage, dstShape: Shape, dstStride: Stride,
        srcStorage: BackendStorage, srcShape: Shape, srcStride: Stride,
        offset: number): void {
        if (dstShape.length !== 4 || srcShape.length !== 4)
            throw new Error('writeTimeSlice expects rank-4 tensors');
        const batch = srcShape[0]!, heads = srcShape[1]!, span = srcShape[2]!, dim = srcShape[3]!;
        if (dstShape[0] !== batch || dstShape[1] !== heads || dstShape[3] !== dim)
            throw new Error('writeTimeSlice batch, heads, and dim must match');
        if (!Number.isInteger(offset) || offset < 0 || offset + span > dstShape[2]!)
            throw new Error('writeTimeSlice offset is outside the destination');
        if (span === 0) return;
        const dst = gpuStorage(dstStorage);
        const src = gpuStorage(srcStorage);
        const params = this.allocParams([
            batch, heads, span, dim, offset,
            ...srcStride, ...dstStride,
        ]);
        const count = batch * heads * span * dim;
        this.submit('write-time-slice', WRITE_TIME_SLICE_SHADER, [
            { binding: 0, resource: { buffer: src.buffer } },
            { binding: 1, resource: { buffer: dst.buffer } },
            { binding: 2, resource: params },
        ], this.dispatch1d(Math.ceil(count / 64)));
    }

    attentionBackward(
        gradQueryStorage: BackendStorage, gradQueryShape: Shape, gradQueryStride: Stride,
        gradKeyStorage: BackendStorage, gradKeyShape: Shape, gradKeyStride: Stride,
        gradValueStorage: BackendStorage, gradValueShape: Shape, gradValueStride: Stride,
        gradOutStorage: BackendStorage, gradOutShape: Shape, gradOutStride: Stride,
        queryStorage: BackendStorage, queryShape: Shape, queryStride: Stride,
        keyStorage: BackendStorage, keyShape: Shape, keyStride: Stride,
        valueStorage: BackendStorage, valueShape: Shape, valueStride: Stride,
        outStorage: BackendStorage, outShape: Shape, outStride: Stride,
        lseStorage: BackendStorage, lseShape: Shape, lseStride: Stride,
        scale: number, causal: boolean): void {
        const [batches, heads, time, headDim] = this.attentionDimensions(
            outShape, lseShape, queryShape, keyShape, valueShape, scale, 'attentionBackward');
        if (!same(gradQueryShape, queryShape)
            || !same(gradKeyShape, queryShape)
            || !same(gradValueShape, queryShape)
            || !same(gradOutShape, queryShape))
            throw new Error('attentionBackward gradient shape mismatch');

        const gradQuery = gpuStorage(gradQueryStorage), gradKey = gpuStorage(gradKeyStorage);
        const gradValue = gpuStorage(gradValueStorage), gradOut = gpuStorage(gradOutStorage);
        const query = gpuStorage(queryStorage), key = gpuStorage(keyStorage);
        const value = gpuStorage(valueStorage), out = gpuStorage(outStorage);
        const lse = gpuStorage(lseStorage);
        const workgroups = batches * heads * Math.ceil(time / ATTENTION_TILE);
        const queryParams = this.allocParams([
            batches, heads, time, headDim, floatBits(scale), Number(causal),
            ...gradQueryStride, ...gradOutStride, ...queryStride, ...keyStride,
            ...valueStride, ...outStride, ...lseStride,
        ]);
        this.submit(`attentionBackward:query:${headDim}`, attentionBackwardQueryShader(headDim), [
            { binding: 0, resource: { buffer: gradQuery.buffer } },
            { binding: 1, resource: { buffer: gradOut.buffer } },
            { binding: 2, resource: { buffer: query.buffer } },
            { binding: 3, resource: { buffer: key.buffer } },
            { binding: 4, resource: { buffer: value.buffer } },
            { binding: 5, resource: { buffer: out.buffer } },
            { binding: 6, resource: { buffer: lse.buffer } },
            { binding: 7, resource: queryParams },
        ], this.dispatch1d(workgroups));

        const keyValueParams = this.allocParams([
            batches, heads, time, headDim,
            floatBits(scale), Number(causal), 0, 0,
            ...gradKeyStride, ...gradValueStride, ...gradOutStride, ...queryStride,
            ...keyStride, ...valueStride, ...outStride, ...lseStride, 0,
        ], true);
        this.submit(`attentionBackward:keyValue:${headDim}`, attentionBackwardKeyValueShader(headDim), [
            { binding: 0, resource: { buffer: gradKey.buffer } },
            { binding: 1, resource: { buffer: gradValue.buffer } },
            { binding: 2, resource: { buffer: gradOut.buffer } },
            { binding: 3, resource: { buffer: query.buffer } },
            { binding: 4, resource: { buffer: key.buffer } },
            { binding: 5, resource: { buffer: value.buffer } },
            { binding: 6, resource: { buffer: out.buffer } },
            { binding: 7, resource: { buffer: lse.buffer } },
            { binding: 8, resource: keyValueParams },
        ], this.dispatch1d(workgroups));
    }
}

// Dawn accepts the Microsoft Basic Render Driver on headless Windows, then aborts
// the process on the first compute dispatch. vitest cant handle this.
function crashesOnCompute(adapter: GPUAdapter): boolean {
    const info = (adapter as GPUAdapter & {
        info?: { isFallbackAdapter?: boolean; vendor?: string; architecture?: string; device?: string; description?: string };
    }).info;
    if (!info) return false;
    if (info.isFallbackAdapter) return true;
    const label = [info.vendor, info.architecture, info.device, info.description].join(' ');
    return /basic render driver|swiftshader|llvmpipe|lavapipe/i.test(label);
}

export async function tryCreateWebGpuBackend(): Promise<WebGpuBackend | null> {
    if (typeof process !== 'undefined' && process.env?.TSGRAD_DISABLE_WEBGPU) return null;
    let gpu: { requestAdapter(): Promise<GPUAdapter | null> } | undefined;
    const browserGpu = (globalThis.navigator as Navigator & { gpu?: typeof gpu } | undefined)?.gpu;
    if (browserGpu) {
        gpu = browserGpu;
    } else if (typeof process !== 'undefined' && process.versions?.node) {
        let module: { globals: object; create(args: unknown[]): unknown };
        try {
            module = await import(/* @vite-ignore */ 'webgpu');
        } catch (error) {
            if (process.env?.TSGRAD_DEBUG_BACKEND) console.warn('Unable to load Node WebGPU provider', error);
            return null;
        }
        Object.assign(globalThis, module.globals);
        gpu = module.create([]) as unknown as typeof gpu;
    }
    if (!gpu) return null;
    const adapter = await gpu.requestAdapter();
    if (!adapter || crashesOnCompute(adapter)) return null;
    const requestedKeys = [
        'maxBufferSize',
        'maxStorageBufferBindingSize',
        'maxComputeWorkgroupStorageSize',
        'maxComputeInvocationsPerWorkgroup',
        'maxComputeWorkgroupSizeX',
        'maxComputeWorkgroupsPerDimension',
    ] as const;
    const requiredLimits: Record<string, number> = {};
    if (adapter.limits) {
        for (const key of requestedKeys) {
            const value = adapter.limits[key];
            if (typeof value === 'number') requiredLimits[key] = value;
        }
    }
    let device: GPUDevice;
    try {
        device = Object.keys(requiredLimits).length > 0
            ? await adapter.requestDevice({ requiredLimits })
            : await adapter.requestDevice();
    } catch {
        device = await adapter.requestDevice();
    }
    return new WebGpuBackend(device);
}
