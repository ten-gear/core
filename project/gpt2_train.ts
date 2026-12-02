import { existsSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { Model, Layer } from "../src/model.js";
import { Tensor, tensorScope } from "../src/tensor.js";
import { logsoftmax } from "../src/tensor_functions.js";
import { TensorData, writeStorage } from "../src/tensor_data.js";
import { getBackend, getBackendKind, initBackend } from "../src/backend/index.js";
import { AdamW } from "../src/optim.js";
import * as layers from "../src/layers.js";
import { loadLatestCheckpoint, loadModelWeights, saveCheckpoint, type CheckpointModelConfig } from "./checkpoint.js";
import { hellaswagAccuracy } from "./hellaswag_eval.js";
import { hellaswagIsEncoded, loadHellaSwagExamples } from "./hellaswag_data.js";
import { MetricsLog, peakMemoryMb, shouldLogMetrics, tensorL2, type MetricRow } from "./metrics.js";
import { prepareHellaSwag } from "./prepare_hellaswag.js";
import { fixedBatch, hasSupervisedTarget, loadSupervision, loadTokenFile, Random, sampleBatch, supervisionPath, type TokenSplit, copyTokenWindow } from "./tinystories_data.js";

const WEIGHT_STD = 0.02;

export class TransformerBlock extends Layer {
    readonly norm1: layers.LayerNorm;
    readonly attn: layers.MHAFlashAttention;
    readonly norm2: layers.LayerNorm;
    readonly mlp: layers.MLP;
    constructor(nEmbd: number, nHead: number, maxSeq: number, init: layers.WeightInit, residual: layers.WeightInit, dropout = 0) {
        super();
        this.norm1 = new layers.LayerNorm(nEmbd)
        this.attn = new layers.MHAFlashAttention(nEmbd, nHead, maxSeq, dropout, init, residual)
        this.norm2 = new layers.LayerNorm(nEmbd)
        this.mlp = new layers.MLP(nEmbd, 4, init, residual)
    }
    forward(input: Tensor, offset = 0): Tensor {
        const x = input.add(this.attn.forward(this.norm1.forward(input), offset));
        return x.add(this.mlp.forward(this.norm2.forward(x)));
    }
}

export class GPT2 extends Model {
    readonly embed: layers.Embedding;
    readonly blocks: TransformerBlock[];
    readonly norm: layers.LayerNorm;
    readonly head: layers.Linear;

    constructor(vocab: number, nEmbd: number, nHead: number, nLayer: number, maxSeq: number) {
        super();
        const init = layers.normalParameter(WEIGHT_STD);
        const residual = layers.normalParameter(WEIGHT_STD / Math.sqrt(2 * nLayer));
        this.embed = new layers.Embedding(vocab, nEmbd, init)
        this.blocks = [];
        for (let i = 0; i < nLayer; i++) {
            const block = new TransformerBlock(nEmbd, nHead, maxSeq, init, residual);
            this.addModule(`block${i}`, block);
            this.blocks.push(block);
        }
        this.norm = new layers.LayerNorm(nEmbd)
        this.head = new layers.Linear(nEmbd, vocab, init)
    }

    hidden(ids: Tensor): Tensor {
        let x = this.embed.forward(ids);
        for (const block of this.blocks) x = block.forward(x);
        return this.norm.forward(x);
    }

    forward(ids: Tensor): Tensor {
        return this.head.forward(this.hidden(ids));
    }
}

export function crossEntropy(logits: Tensor, targets: Tensor, lossMask?: Float32Array): Tensor {
    const [batch, time] = targets.shape();
    const nll = logsoftmax(logits, -1).gather(targets.view(batch, time, 1), 2).neg();
    if (lossMask === undefined)
        return nll.sum(0).sum(1).sum(2).div(batch * time);
    if (lossMask.length !== batch * time)
        throw new Error(`loss mask has ${lossMask.length} values, expected ${batch * time}`);
    let supervised = 0;
    for (let i = 0; i < lossMask.length; i++)
        supervised += lossMask[i]!;
    if (supervised < 1)
        throw new Error("masked cross-entropy has no supervised positions");
    const mask = idsToTensor(lossMask, batch, time).view(batch, time, 1);
    return nll.mul(mask).sum(0).sum(1).sum(2).div(supervised);
}

const VOCAB = 50304;
const N_EMBD = 768;
const N_HEAD = 12;
const N_LAYER = 12;
const BLOCK_SIZE = 1024;
const BATCH_SIZE = 4;
const LEARNING_RATE = 6e-5;
const WARMUP_STEPS = 4000;
const MIN_LEARNING_RATE = LEARNING_RATE / 10;
const BETA1 = 0.9;
const BETA2 = 0.95;
const EPS = 1e-8;
const WEIGHT_DECAY = 0.01;
const SAVE_CHECKPOINTS = true;
const RESUME_CHECKPOINT = false;
const RESUME_CHECKPOINT_ONLY_WEIGHTS = true;
const CHECKPOINT_EVERY = 10000;
const MONITOR = true;
const MONITOR_EVERY = 10000;
const VAL_BATCHES = 100; // 100 * 4096 = 409600 tokens
const HELLASWAG_MONITOR_EXAMPLES = 512;
const EFFECTIVE_STEP_SIZES = [8];

export function createGpt2(): GPT2 {
    return new GPT2(VOCAB, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE);
}

export const gpt2ModelConfig: CheckpointModelConfig = {
    vocab: VOCAB,
    nEmbd: N_EMBD,
    nHead: N_HEAD,
    nLayer: N_LAYER,
    maxSeq: BLOCK_SIZE,
};

const checkpointSpec = {
    model: gpt2ModelConfig,
    hyperparameters: {
        learningRate: LEARNING_RATE,
        warmupSteps: WARMUP_STEPS,
        minLearningRate: MIN_LEARNING_RATE,
        beta1: BETA1,
        beta2: BETA2,
        eps: EPS,
        weightDecay: WEIGHT_DECAY,
        batchSize: BATCH_SIZE,
        blockSize: BLOCK_SIZE,
    },
};

export type Gpt2Dataset = {
    name: string;
    checkpoints: string;
    logs: string;
    prepare: () => Promise<void>;
    tokenPath: (split: TokenSplit) => string;
    supervised?: boolean;
    initCheckpoints?: string;
};

export function assertResumeSelection(resumeCheckpoint: boolean, resumeWeightsOnly: boolean): void {
    if (resumeCheckpoint && resumeWeightsOnly)
        throw new Error("RESUME_CHECKPOINT and RESUME_CHECKPOINT_ONLY_WEIGHTS cannot both be true");
}

export function learningRateAt(step: number, steps: number): number {
    if (!Number.isInteger(step) || step < 0)
        throw new Error(`learning-rate step must be a non-negative integer, received ${step}`);
    if (!Number.isInteger(steps) || steps < 1)
        throw new Error(`learning-rate horizon must be a positive integer, received ${steps}`);
    if (!Number.isInteger(WARMUP_STEPS) || WARMUP_STEPS < 1)
        throw new Error(`WARMUP_STEPS must be a positive integer, received ${WARMUP_STEPS}`);
    if (!(MIN_LEARNING_RATE >= 0) || MIN_LEARNING_RATE > LEARNING_RATE)
        throw new Error(`MIN_LEARNING_RATE must be between 0 and ${LEARNING_RATE}, received ${MIN_LEARNING_RATE}`);
    const warmup = Math.min(WARMUP_STEPS, steps);
    if (step <= warmup)
        return LEARNING_RATE * step / warmup;
    if (step >= steps)
        return MIN_LEARNING_RATE;
    const progress = (step - warmup) / (steps - warmup);
    const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
    return MIN_LEARNING_RATE + cosine * (LEARNING_RATE - MIN_LEARNING_RATE);
}

function readSteps(): number {
    const raw = process.argv[2];
    if (raw === undefined) return 200000;
    const steps = Number(raw);
    if (!Number.isInteger(steps) || steps < 1)
        throw new Error(`steps must be a positive integer, received ${raw}`);
    return steps;
}

function syncDevice(): void {
    // CPU and CUDA finish inside this call. Awaiting it inside tensorScope pops the
    // scope first, so later tensors are never released.
    void getBackend().synchronize();
}

function passMillis<T>(run: () => T): [T, number, number] {
    const cpuStart = performance.now();
    const value = run();
    const cpu = performance.now() - cpuStart;
    const gpuStart = performance.now();
    syncDevice();
    return [value, cpu, performance.now() - gpuStart];
}

function idsToTensor(values: Float32Array, batch: number, time: number): Tensor {
    const data = TensorData.empty([batch, time]);
    writeStorage(data._storage, values);
    return new Tensor(data);
}

async function ensureTokens(dataset: Gpt2Dataset): Promise<void> {
    const train = dataset.tokenPath("train");
    const valid = dataset.tokenPath("valid");
    const masksReady = !dataset.supervised
        || (existsSync(supervisionPath(train)) && existsSync(supervisionPath(valid)));
    if (existsSync(train) && existsSync(valid) && masksReady) return;
    console.log(`${dataset.name} token files are missing. Downloading and encoding them.`);
    await dataset.prepare();
}

async function ensureHellaswag(): Promise<void> {
    if (await hellaswagIsEncoded()) return;
    console.log("HellaSwag validation is missing. Downloading and encoding it.");
    await prepareHellaSwag();
}

async function windowLoss(model: GPT2, tokens: Uint16Array, supervision?: Uint8Array): Promise<number> {
    if (supervision !== undefined && supervision.length !== tokens.length)
        throw new Error(`validation mask has ${supervision.length} bytes, expected ${tokens.length} tokens`);
    if (supervision === undefined) {
        const span = BATCH_SIZE * BLOCK_SIZE;
        const available = Math.floor((tokens.length - 1) / span);
        const count = Math.min(VAL_BATCHES, available);
        if (count < 1)
            throw new Error(`validation file needs at least ${span + 1} tokens, found ${tokens.length}`);
        let total = 0;
        for (let batch = 0; batch < count; batch++) {
            const start = batch * span;
            total += await tensorScope(() => {
                const input = new Float32Array(span);
                const target = new Float32Array(span);
                for (let row = 0; row < BATCH_SIZE; row++)
                    copyTokenWindow(tokens, start + row * BLOCK_SIZE, BLOCK_SIZE, input, target, row);
                const loss = crossEntropy(
                    model.forward(idsToTensor(input, BATCH_SIZE, BLOCK_SIZE)),
                    idsToTensor(target, BATCH_SIZE, BLOCK_SIZE),
                );
                return loss.itemAsync();
            });
        }
        return total / count;
    }

    const starts: number[] = [];
    const limit = VAL_BATCHES * BATCH_SIZE;
    const maxStart = tokens.length - BLOCK_SIZE - 1;
    if (maxStart < 0)
        throw new Error(`validation file needs at least ${BLOCK_SIZE + 1} tokens, found ${tokens.length}`);
    for (let start = 0; start <= maxStart && starts.length < limit; start += BLOCK_SIZE) {
        if (hasSupervisedTarget(supervision, start, BLOCK_SIZE))
            starts.push(start);
    }
    if (starts.length < 1)
        throw new Error(`validation file has no supervised window in ${tokens.length} tokens`);
    let total = 0;
    let batches = 0;
    for (let offset = 0; offset < starts.length; offset += BATCH_SIZE) {
        const rows = starts.slice(offset, offset + BATCH_SIZE);
        const batchSize = rows.length;
        total += await tensorScope(() => {
            const input = new Float32Array(batchSize * BLOCK_SIZE);
            const target = new Float32Array(batchSize * BLOCK_SIZE);
            const lossMask = new Float32Array(batchSize * BLOCK_SIZE);
            for (let row = 0; row < batchSize; row++)
                copyTokenWindow(tokens, rows[row]!, BLOCK_SIZE, input, target, row, supervision, lossMask);
            const loss = crossEntropy(
                model.forward(idsToTensor(input, batchSize, BLOCK_SIZE)),
                idsToTensor(target, batchSize, BLOCK_SIZE),
                lossMask,
            );
            return loss.itemAsync();
        });
        batches++;
    }
    return total / batches;
}

function parameterTensors(model: GPT2, field: "value" | "grad"): Tensor[] {
    const tensors: Tensor[] = [];
    for (const parameter of model.parameters()) {
        const value = parameter.value;
        if (!(value instanceof Tensor))
            throw new Error("parameter is not a tensor");
        if (field === "value")
            tensors.push(value);
        else if (value.grad instanceof Tensor)
            tensors.push(value.grad);
    }
    return tensors;
}

export async function trainGpt2(dataset: Gpt2Dataset): Promise<void> {
    const steps = readSteps();
    const seed = Math.random();
    assertResumeSelection(RESUME_CHECKPOINT, RESUME_CHECKPOINT_ONLY_WEIGHTS);
    if (RESUME_CHECKPOINT_ONLY_WEIGHTS && dataset.initCheckpoints === undefined)
        throw new Error("RESUME_CHECKPOINT_ONLY_WEIGHTS requires initCheckpoints");
    if (SAVE_CHECKPOINTS && (!Number.isInteger(CHECKPOINT_EVERY) || CHECKPOINT_EVERY < 1))
        throw new Error(`CHECKPOINT_EVERY must be a positive integer, received ${CHECKPOINT_EVERY}`);
    if (MONITOR && (!Number.isInteger(MONITOR_EVERY) || MONITOR_EVERY < 1))
        throw new Error(`MONITOR_EVERY must be a positive integer, received ${MONITOR_EVERY}`);
    await ensureTokens(dataset);
    if (MONITOR)
        await ensureHellaswag();
    await initBackend({ backend: "auto" });
    console.log(`backend ${getBackendKind()}`);
    console.log(`checkpoints ${dataset.checkpoints}`);

    const trainPath = dataset.tokenPath("train");
    const validPath = dataset.tokenPath("valid");
    const trainTokens = await loadTokenFile(trainPath);
    const validTokens = await loadTokenFile(validPath);
    const trainMask = await loadSupervision(supervisionPath(trainPath), trainTokens.length);
    const validMask = await loadSupervision(supervisionPath(validPath), validTokens.length);
    if ((trainMask === undefined) !== (validMask === undefined))
        throw new Error(`${dataset.name} supervision masks must exist for both splits`);
    if (dataset.supervised && trainMask === undefined)
        throw new Error(`${dataset.name} supervision masks are missing`);
    console.log(`train tokens ${trainTokens.length.toLocaleString()}  valid tokens ${validTokens.length.toLocaleString()}`);

    const model = new GPT2(VOCAB, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE);
    const parameterCount = model.parameters().reduce((total, parameter) => {
        const value = parameter.value;
        return total + (value instanceof Tensor ? value.size() : 1);
    }, 0);
    console.log(`parameters ${parameterCount.toLocaleString()}`);
    const optim = new AdamW(model.parameters(), LEARNING_RATE, BETA1, BETA2, EPS, WEIGHT_DECAY);
    for (const parameter of model.parameters()) {
        const value = parameter.value;
        if (value instanceof Tensor && value.grad === undefined)
            value.grad = Tensor.zeros(value.shape());
    }

    const rng = new Random(seed);
    let startStep = 1;
    let resumed = false;
    if (RESUME_CHECKPOINT) {
        const loaded = await loadLatestCheckpoint(dataset.checkpoints, model, optim, checkpointSpec);
        if (loaded !== null) {
            rng.setState(loaded.rngState);
            startStep = loaded.step + 1;
            resumed = true;
            console.log(`resumed from step ${loaded.step}`);
        }
    }
    else if (RESUME_CHECKPOINT_ONLY_WEIGHTS) {
        const source = dataset.initCheckpoints;
        if (source === undefined)
            throw new Error("RESUME_CHECKPOINT_ONLY_WEIGHTS requires initCheckpoints");
        const loaded = await loadModelWeights(source, model, checkpointSpec.model);
        if (loaded === null)
            throw new Error(`no checkpoint in ${source}`);
        console.log(`loaded weights from ${source} step ${loaded.step}`);
    }
    if (startStep > steps) {
        console.log(`checkpoint step ${startStep - 1} is already at the ${steps} step target`);
        return;
    }

    const hellaswag = MONITOR ? await loadHellaSwagExamples() : null;
    const hellaswagSample = hellaswag === null ? null : hellaswag.slice(0, HELLASWAG_MONITOR_EXAMPLES);
    const metrics = MONITOR ? await MetricsLog.open(join(dataset.logs, "metrics.csv"), resumed) : null;
    model.train();
    const warmup = Math.min(WARMUP_STEPS, steps);
    console.log(`${dataset.name}  GPT-2  vocab ${VOCAB}  block ${BLOCK_SIZE}  batch ${BATCH_SIZE}  steps ${steps}  lr ${LEARNING_RATE}  warmup ${warmup}  min lr ${MIN_LEARNING_RATE}`);
    const writeCheckpoint = (step: number) => saveCheckpoint({
        root: dataset.checkpoints,
        step,
        seed,
        rng,
        model,
        optim,
        modelConfig: checkpointSpec.model,
        hyperparameters: checkpointSpec.hyperparameters,
    });

    const logRow = async (step: number, trainLoss: number | null, stepTimeMs: number | null): Promise<void> => {
        if (metrics === null || hellaswagSample === null) return;
        let loss = trainLoss;
        if (step === 0) {
            model.train();
            loss = await tensorScope(() => {
                optim.zeroGrad();
                const batch = fixedBatch(trainTokens, BATCH_SIZE, BLOCK_SIZE, trainMask);
                const probe = crossEntropy(
                    model.forward(idsToTensor(batch.input, BATCH_SIZE, BLOCK_SIZE)),
                    idsToTensor(batch.target, BATCH_SIZE, BLOCK_SIZE),
                    batch.lossMask,
                );
                probe.backward();
                return probe.itemAsync();
            });
        }
        if (loss === null)
            throw new Error("training loss is missing");
        const gradNorm = await tensorL2(parameterTensors(model, "grad"));
        const weightNorm = await tensorL2(parameterTensors(model, "value"));
        if (step === 0)
            optim.zeroGrad();
        model.eval();
        const valLoss = await tensorScope(() => windowLoss(model, validTokens, validMask));
        const accuracy = await hellaswagAccuracy(model, hellaswagSample, BLOCK_SIZE);
        model.train();
        const stepTokens = BATCH_SIZE * BLOCK_SIZE;
        const row: MetricRow = {
            step,
            trainLoss: loss,
            valLoss,
            learningRate: optim.lr,
            tokensSeen: step * stepTokens,
            tokensPerSec: stepTimeMs === null || stepTimeMs === 0 ? null : stepTokens / (stepTimeMs / 1000),
            stepTimeMs,
            gradNorm,
            weightNorm,
            peakMemoryMb: peakMemoryMb(),
            hellaswag: accuracy,
        };
        if (!Number.isFinite(row.trainLoss))
            throw new Error("training loss is missing");
        await metrics.write(row);
        const throughput = row.tokensPerSec === null ? "" : `  tokens/s ${row.tokensPerSec.toFixed(1)}`;
        console.log(`step ${step}  val ${valLoss.toFixed(4)}  hellaswag ${accuracy.toFixed(4)} (${hellaswagSample.length})${throughput}`);
    };

    try {
        if (SAVE_CHECKPOINTS && !resumed) {
            await writeCheckpoint(0);
            console.log("checkpoint step 0");
        }
        if (MONITOR && !resumed) {
            optim.lr = learningRateAt(0, steps);
            await logRow(0, null, null);
        }

        const sizes = EFFECTIVE_STEP_SIZES;
        const maxSize = sizes[sizes.length - 1];
        const interval = Math.max(maxSize, Math.ceil(steps / sizes.length / maxSize) * maxSize);
        const sizeAt = (s: number) => sizes[Math.min(sizes.length - 1, Math.floor((s - 1) / interval))];

        const started = performance.now();
        for (let step = startStep; step <= steps; step++) {
            const EFFECTIVE_STEP_SIZE = sizeAt(step);

            optim.lr = learningRateAt(step, steps);

            if (step % EFFECTIVE_STEP_SIZE == 1)
                optim.zeroGrad();

            const stepStarted = performance.now();
            const lossValue = await tensorScope(() => {
                const batch = sampleBatch(trainTokens, BATCH_SIZE, BLOCK_SIZE, rng, trainMask);
                const logits = model.forward(idsToTensor(batch.input, BATCH_SIZE, BLOCK_SIZE));
                const loss = crossEntropy(logits, idsToTensor(batch.target, BATCH_SIZE, BLOCK_SIZE), batch.lossMask);
                loss.div(EFFECTIVE_STEP_SIZE).backward();
                return loss.itemAsync();
            });
            const stepTimeMs = performance.now() - stepStarted;
            console.log(`step ${step}  loss ${lossValue.toFixed(4)}  lr ${optim.lr.toExponential(2)}`);

            if (step % EFFECTIVE_STEP_SIZE == 0)
                optim.step();

            if (MONITOR && shouldLogMetrics(step, steps, MONITOR_EVERY))
                await logRow(step, lossValue, stepTimeMs);

            if (SAVE_CHECKPOINTS && step % CHECKPOINT_EVERY === 0) {
                await writeCheckpoint(step);
                console.log(`checkpoint step ${step}`);
            }
        }
        const seconds = (performance.now() - started) / 1000;
        console.log(`finished ${steps} steps in ${seconds.toFixed(1)}s`);
        if (hellaswag !== null) {
            model.eval();
            const fullAccuracy = await hellaswagAccuracy(model, hellaswag, BLOCK_SIZE);
            model.train();
            await mkdir(dataset.logs, { recursive: true });
            await writeFile(join(dataset.logs, "hellaswag-full.txt"), `${hellaswag.length} ${fullAccuracy}\n`);
            console.log(`hellaswag full ${fullAccuracy.toFixed(4)} (${hellaswag.length} examples)`);
        }
    }
    finally {
        await metrics?.close();
    }
}
