import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { fileURLToPath } from "node:url";
import { initBackend } from "../src/backend/index.js";
import { destroyPool } from "../src/fast_ops.js";
import { Layer, Model } from "../src/model.js";
import { Tensor, tensorScope } from "../src/tensor.js";
import { TensorData, writeStorage } from "../src/tensor_data.js";
import * as layers from "../src/layers.js";
import type { KvSlot } from "../src/layers.js";
import { loadModelWeights } from "./checkpoint.js";
import { createGpt2Encoder, EOT } from "./gpt2_token_io.js";
import { gpt2ModelConfig } from "./gpt2_train.js";
import { encodeNextTurn, encodeTurns } from "./prepare_documents.js";

const WEIGHTS = fileURLToPath(new URL("./checkpoints/smol-smoltalk/", import.meta.url));
const TEMPERATURE = 1;
const WEIGHT_STD = 0.02;

type Turn = { role: string; content: string };

class ChatBlock extends Layer {
    readonly norm1: layers.LayerNorm;
    readonly attn: layers.MHAFlashAttention;
    readonly norm2: layers.LayerNorm;
    readonly mlp: layers.MLP;
    constructor(nEmbd: number, nHead: number, maxSeq: number, init: layers.WeightInit, residual: layers.WeightInit, dropout = 0) {
        super();
        this.norm1 = new layers.LayerNorm(nEmbd);
        this.attn = new layers.MHAFlashAttention(nEmbd, nHead, maxSeq, dropout, init, residual);
        this.norm2 = new layers.LayerNorm(nEmbd);
        this.mlp = new layers.MLP(nEmbd, 4, init, residual);
    }
    forward(input: Tensor): Tensor {
        const x = input.add(this.attn.forward(this.norm1.forward(input)));
        return x.add(this.mlp.forward(this.norm2.forward(x)));
    }
    forwardCached(input: Tensor, slot: KvSlot): Tensor {
        const x = input.add(this.attn.forward(this.norm1.forward(input), 0, slot));
        return x.add(this.mlp.forward(this.norm2.forward(x)));
    }
}

class ChatGPT2 extends Model {
    readonly embed: layers.Embedding;
    readonly blocks: ChatBlock[];
    readonly norm: layers.LayerNorm;
    readonly head: layers.Linear;
    readonly slots: { key: TensorData; value: TensorData }[];
    readonly maxSeq: number;
    length = 0;

    constructor(vocab: number, nEmbd: number, nHead: number, nLayer: number, maxSeq: number) {
        super();
        const init = layers.normalParameter(WEIGHT_STD);
        const residual = layers.normalParameter(WEIGHT_STD / Math.sqrt(2 * nLayer));
        this.maxSeq = maxSeq;
        this.embed = new layers.Embedding(vocab, nEmbd, init);
        this.blocks = [];
        this.slots = [];
        const headDim = nEmbd / nHead;
        for (let i = 0; i < nLayer; i++) {
            const block = new ChatBlock(nEmbd, nHead, maxSeq, init, residual);
            this.addModule(`block${i}`, block);
            this.blocks.push(block);
            this.slots.push({
                key: TensorData.fill([1, nHead, maxSeq, headDim], 0),
                value: TensorData.fill([1, nHead, maxSeq, headDim], 0),
            });
        }
        this.norm = new layers.LayerNorm(nEmbd);
        this.head = new layers.Linear(nEmbd, vocab, init);
    }

    forward(ids: Tensor): Tensor {
        const [batch, span] = ids.shape();
        if (batch !== 1) throw new Error("the chat cache holds one sequence");
        if (span < 1 || this.length + span > this.maxSeq) throw new Error("the chat cache is full");
        let hidden = this.embed.forward(ids);
        for (let i = 0; i < this.blocks.length; i++) {
            const slot = this.slots[i]!;
            hidden = this.blocks[i]!.forwardCached(hidden, {
                key: slot.key,
                value: slot.value,
                length: this.length,
            });
        }
        this.length += span;
        return this.head.forward(this.norm.forward(hidden));
    }
}

function isDirectRun(script: string): boolean {
    const entry = process.argv[1]?.replaceAll("\\", "/");
    return entry !== undefined && (entry.endsWith(`/${script}.ts`) || entry.endsWith(`/${script}.js`));
}

function promptIds(encoder: ReturnType<typeof createGpt2Encoder>, turns: Turn[]): number[] {
    const ids = encodeTurns(encoder, [...turns, { role: "assistant", content: "" }]);
    if (ids === undefined)
        throw new Error("conversation produced no tokens");
    return ids;
}

function pickToken(logits: Float32Array, start: number, vocab: number, temperature: number): number {
    if (!(temperature > 0)) {
        let best = 0;
        let bestValue = -Infinity;
        for (let i = 0; i < vocab; i++) {
            const value = logits[start + i]!;
            if (value > bestValue) {
                bestValue = value;
                best = i;
            }
        }
        return best;
    }

    let max = -Infinity;
    for (let i = 0; i < vocab; i++)
        max = Math.max(max, logits[start + i]! / temperature);

    const weights = new Float32Array(vocab);
    let sum = 0;
    for (let i = 0; i < vocab; i++) {
        const weight = Math.exp(logits[start + i]! / temperature - max);
        weights[i] = weight;
        sum += weight;
    }

    let draw = Math.random() * sum;
    for (let i = 0; i < vocab; i++) {
        draw -= weights[i]!;
        if (draw <= 0)
            return i;
    }
    return vocab - 1;
}

function createChatGpt2(): ChatGPT2 {
    const config = gpt2ModelConfig;
    return new ChatGPT2(config.vocab, config.nEmbd, config.nHead, config.nLayer, config.maxSeq);
}

async function sampleSpan(model: ChatGPT2, ids: number[], temperature: number): Promise<number> {
    return tensorScope(() => {
        const values = Float32Array.from(ids);
        const data = TensorData.empty([1, ids.length]);
        writeStorage(data._storage, values);
        const logits = model.forward(new Tensor(data));
        const [, time, vocab] = logits.shape();
        if (time !== ids.length)
            throw new Error(`logits cover ${time} positions, expected ${ids.length}`);
        return logits.toFloat32().then(flat => pickToken(flat, (time - 1) * vocab, vocab, temperature));
    });
}

async function chat(): Promise<void> {
    await initBackend({ backend: "auto" });
    const model = createChatGpt2();
    const loaded = await loadModelWeights(WEIGHTS, model, gpt2ModelConfig);
    if (loaded === null)
        throw new Error(`no checkpoint in ${WEIGHTS}`);
    model.eval();
    console.log(`loaded weights from ${WEIGHTS} step ${loaded.step}`);

    const encoder = createGpt2Encoder();
    const limit = gpt2ModelConfig.maxSeq;
    const ids: number[] = [];
    const rl = createInterface({ input: stdin, output: stdout });
    const abort = new AbortController();
    const stop = () => {
        if (abort.signal.aborted)
            process.exit(130);
        abort.abort();
    };
    rl.on("SIGINT", stop);
    process.on("SIGINT", stop);
    try {
        while (true) {
            const line = await rl.question("> ", { signal: abort.signal }).catch(() => undefined);
            if (line === undefined) return;
            if (line.length === 0) continue;
            const span = ids.length === 0
                ? promptIds(encoder, [{ role: "user", content: line }])
                : encodeNextTurn(encoder, line);
            if (ids.length + span.length >= limit) {
                console.log("context is full");
                return;
            }
            if (stdin.isTTY)
                stdin.setRawMode(false);
            let sample = await sampleSpan(model, span, TEMPERATURE);
            ids.push(...span);
            while (ids.length < limit) {
                await new Promise(resolve => setImmediate(resolve));
                if (abort.signal.aborted) {
                    stdout.write("\n");
                    return;
                }
                if (sample === EOT) break;
                ids.push(sample);
                stdout.write(encoder.decode([sample]));
                if (ids.length >= limit) break;
                sample = await sampleSpan(model, [sample], TEMPERATURE);
            }
            stdout.write("\n");
            if (ids.length >= limit) {
                console.log("context is full");
                return;
            }
        }
    }
    finally {
        process.off("SIGINT", stop);
        rl.close();
    }
}

if (isDirectRun("chat")) {
    try {
        await chat();
    }
    finally {
        destroyPool();
    }
}
