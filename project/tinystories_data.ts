import { open } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const dataDirectory = fileURLToPath(new URL("./data/tinystories/", import.meta.url));

export type TokenSplit = "train" | "valid";

export type TokenBatch = {
    input: Float32Array;
    target: Float32Array;
    lossMask?: Float32Array;
};

export function tokenPath(split: TokenSplit): string {
    return join(dataDirectory, `${split}.bin`);
}

export function supervisionPath(tokenBinPath: string): string {
    if (!tokenBinPath.endsWith(".bin"))
        throw new Error(`${tokenBinPath} is not a token bin`);
    return `${tokenBinPath.slice(0, -".bin".length)}.mask`;
}

function missingFile(error: unknown): boolean {
    return typeof error === "object" && error !== null && "code" in error && error.code === "ENOENT";
}

export async function loadSupervision(path: string, tokens: number): Promise<Uint8Array | undefined> {
    const file = await open(path, "r").catch((error: unknown) => {
        if (missingFile(error)) return undefined;
        throw error;
    });
    if (file === undefined) return undefined;
    try {
        const { size } = await file.stat();
        if (size !== tokens)
            throw new Error(`${path} has ${size} mask bytes, expected ${tokens}`);
        const mask = new Uint8Array(size);
        const chunk = 64 * 1024 * 1024;
        let offset = 0;
        while (offset < mask.length) {
            const length = Math.min(chunk, mask.length - offset);
            const { bytesRead } = await file.read(mask, offset, length, offset);
            if (bytesRead === 0)
                throw new Error(`${path} ended after ${offset} of ${mask.length} bytes`);
            offset += bytesRead;
        }
        for (let i = 0; i < mask.length; i++) {
            const value = mask[i]!;
            if (value !== 0 && value !== 1)
                throw new Error(`${path} supervision ${value} is not 0 or 1`);
        }
        return mask;
    }
    finally {
        await file.close();
    }
}

export async function loadTokenFile(path: string): Promise<Uint16Array> {
    const file = await open(path, "r");
    try {
        const { size } = await file.stat();
        if (size === 0 || size % 2 !== 0)
            throw new Error(`${path} is not a flat uint16 token file`);
        const tokens = new Uint16Array(size / 2);
        const bytes = new Uint8Array(tokens.buffer);
        const chunk = 64 * 1024 * 1024;
        let offset = 0;
        while (offset < bytes.length) {
            const length = Math.min(chunk, bytes.length - offset);
            const { bytesRead } = await file.read(bytes, offset, length, offset);
            if (bytesRead === 0)
                throw new Error(`${path} ended after ${offset} of ${bytes.length} bytes`);
            offset += bytesRead;
        }
        return tokens;
    }
    finally {
        await file.close();
    }
}

// mulberry32. The saved state is the uint32 used by the next draw.
export class Random {
    private state: number;

    constructor(seed: number) {
        if (!Number.isFinite(seed))
            throw new Error("Random seed must be a finite number");
        this.state = seed >>> 0;
    }

    next(): number {
        this.state = (this.state + 0x6D2B79F5) >>> 0;
        let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    getState(): number {
        return this.state >>> 0;
    }

    setState(state: number): void {
        if (!Number.isFinite(state))
            throw new Error("Random state must be a finite number");
        this.state = state >>> 0;
    }
}

const SUPERVISED_SAMPLE_ATTEMPTS = 1024;

function sameSupervision(supervision: Uint8Array, tokens: number): void {
    if (supervision.length !== tokens)
        throw new Error(`supervision has ${supervision.length} bytes, expected ${tokens} tokens`);
}

// Supervision byte i marks token i. A loss position predicts token start + t + 1.
export function hasSupervisedTarget(supervision: Uint8Array, start: number, blockSize: number): boolean {
    const end = start + blockSize;
    for (let index = start + 1; index <= end; index++) {
        if (supervision[index] === 1) return true;
    }
    return false;
}

function findSupervisedStart(supervision: Uint8Array, blockSize: number, maxStart: number): number {
    let count = 0;
    for (let index = 1; index <= blockSize; index++) {
        if (supervision[index] === 1) count++;
    }
    if (count > 0) return 0;
    for (let start = 0; start < maxStart; start++) {
        if (supervision[start + 1] === 1) count--;
        if (supervision[start + 1 + blockSize] === 1) count++;
        if (count > 0) return start + 1;
    }
    return -1;
}

function drawStart(tokenCount: number, blockSize: number, random: Random, supervision?: Uint8Array): number {
    const maxStart = tokenCount - blockSize - 1;
    if (supervision === undefined)
        return Math.floor(random.next() * (maxStart + 1));
    for (let attempt = 0; attempt < SUPERVISED_SAMPLE_ATTEMPTS; attempt++) {
        const start = Math.floor(random.next() * (maxStart + 1));
        if (hasSupervisedTarget(supervision, start, blockSize))
            return start;
    }
    const start = findSupervisedStart(supervision, blockSize, maxStart);
    if (start < 0)
        throw new Error(`no supervised window in ${tokenCount} tokens`);
    return start;
}

// One training row is blockSize + 1 consecutive ids:
// input = ids[start : start + blockSize], target = ids[start + 1 : start + blockSize + 1].
// The loss mask uses that same shift: position t is supervised when token start + t + 1 is.
export function copyTokenWindow(
    tokens: Uint16Array,
    start: number,
    blockSize: number,
    input: Float32Array,
    target: Float32Array,
    row = 0,
    supervision?: Uint8Array,
    lossMask?: Float32Array,
): void {
    if (start < 0 || start + blockSize + 1 > tokens.length)
        throw new Error(`token window ${start} is outside a file of ${tokens.length} tokens`);
    if ((supervision === undefined) !== (lossMask === undefined))
        throw new Error("supervision and loss mask are set together");
    if (supervision !== undefined)
        sameSupervision(supervision, tokens.length);
    const offset = row * blockSize;
    for (let t = 0; t < blockSize; t++) {
        input[offset + t] = tokens[start + t]!;
        target[offset + t] = tokens[start + t + 1]!;
        if (lossMask !== undefined)
            lossMask[offset + t] = supervision![start + t + 1] === 1 ? 1 : 0;
    }
}

export function fixedBatch(tokens: Uint16Array, batchSize: number, blockSize: number, supervision?: Uint8Array): TokenBatch {
    if (!Number.isInteger(batchSize) || batchSize < 1)
        throw new Error("batchSize must be a positive integer");
    if (!Number.isInteger(blockSize) || blockSize < 1)
        throw new Error("blockSize must be a positive integer");
    if (supervision !== undefined)
        sameSupervision(supervision, tokens.length);
    const input = new Float32Array(batchSize * blockSize);
    const target = new Float32Array(batchSize * blockSize);
    if (supervision === undefined) {
        for (let row = 0; row < batchSize; row++)
            copyTokenWindow(tokens, row * blockSize, blockSize, input, target, row);
        return { input, target };
    }
    const maxStart = tokens.length - blockSize - 1;
    if (maxStart < 0)
        throw new Error(`need at least ${blockSize + 1} tokens, found ${tokens.length}`);
    const lossMask = new Float32Array(batchSize * blockSize);
    let start = 0;
    for (let row = 0; row < batchSize; row++) {
        while (start <= maxStart && !hasSupervisedTarget(supervision, start, blockSize))
            start += blockSize;
        if (start > maxStart)
            throw new Error(`need ${batchSize} supervised windows, found ${row}`);
        copyTokenWindow(tokens, start, blockSize, input, target, row, supervision, lossMask);
        start += blockSize;
    }
    return { input, target, lossMask };
}

export function sampleBatch(tokens: Uint16Array, batchSize: number, blockSize: number, random: Random, supervision?: Uint8Array): TokenBatch {
    if (!Number.isInteger(batchSize) || batchSize < 1)
        throw new Error("batchSize must be a positive integer");
    if (!Number.isInteger(blockSize) || blockSize < 1)
        throw new Error("blockSize must be a positive integer");
    if (supervision !== undefined)
        sameSupervision(supervision, tokens.length);
    const maxStart = tokens.length - blockSize - 1;
    if (maxStart < 0)
        throw new Error(`need at least ${blockSize + 1} tokens, found ${tokens.length}`);

    const input = new Float32Array(batchSize * blockSize);
    const target = new Float32Array(batchSize * blockSize);
    const lossMask = supervision === undefined ? undefined : new Float32Array(batchSize * blockSize);
    for (let row = 0; row < batchSize; row++) {
        const start = drawStart(tokens.length, blockSize, random, supervision);
        copyTokenWindow(tokens, start, blockSize, input, target, row, supervision, lossMask);
    }
    return lossMask === undefined ? { input, target } : { input, target, lossMask };
}
