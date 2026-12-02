import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { fileURLToPath } from "node:url";
import { initBackend } from "../src/backend/index.js";
import { destroyPool } from "../src/fast_ops.js";
import { Tensor, tensorScope } from "../src/tensor.js";
import { TensorData, writeStorage } from "../src/tensor_data.js";
import { loadModelWeights } from "./checkpoint.js";
import { createGpt2Encoder, EOT } from "./gpt2_token_io.js";
import { createGpt2, gpt2ModelConfig, type GPT2 } from "./gpt2_train.js";
import { encodeTurns } from "./prepare_documents.js";

const WEIGHTS = fileURLToPath(new URL("./checkpoints/smol-smoltalk/", import.meta.url));
const TEMPERATURE = 1;

type Turn = { role: string; content: string };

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

async function nextToken(model: GPT2, ids: number[], temperature: number): Promise<number> {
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
    const model = createGpt2();
    const loaded = await loadModelWeights(WEIGHTS, model, gpt2ModelConfig);
    if (loaded === null)
        throw new Error(`no checkpoint in ${WEIGHTS}`);
    model.eval();
    console.log(`loaded weights from ${WEIGHTS} step ${loaded.step}`);

    const encoder = createGpt2Encoder();
    const limit = gpt2ModelConfig.maxSeq;
    const turns: Turn[] = [];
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
            turns.push({ role: "user", content: line });
            const ids = promptIds(encoder, turns);
            if (ids.length >= limit) {
                console.log("context is full");
                return;
            }
            if (stdin.isTTY)
                stdin.setRawMode(false);
            const reply: number[] = [];
            while (ids.length < limit) {
                const next = await nextToken(model, ids, TEMPERATURE);
                await new Promise(resolve => setImmediate(resolve));
                if (abort.signal.aborted) {
                    stdout.write("\n");
                    return;
                }
                if (next === EOT) break;
                ids.push(next);
                reply.push(next);
                stdout.write(encoder.decode([next]));
            }
            stdout.write("\n");
            turns.push({ role: "assistant", content: encoder.decode(reply) });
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
