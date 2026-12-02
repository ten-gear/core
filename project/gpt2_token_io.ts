import { mkdir, open, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import type { FileHandle } from "node:fs/promises";
import { availableParallelism } from "node:os";
import { dirname, join } from "node:path";
import { spawn } from "node:child_process";
import { Worker } from "node:worker_threads";
import { Tiktoken } from "js-tiktoken/lite";
import gpt2 from "js-tiktoken/ranks/gpt2";
import { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import type { TokenSplit } from "./tinystories_data.js";

export const SEPARATOR = "<|endoftext|>";
export const EOT = 50256;

export type SupervisedDocument = {
    ids: number[];
    supervision: Uint8Array;
};

export function maskPathFor(binPath: string): string {
    if (!binPath.endsWith(".bin"))
        throw new Error(`${binPath} is not a token bin`);
    return `${binPath.slice(0, -".bin".length)}.mask`;
}

const ENCODE_CHARS = 512 * 1024;
const TOKEN_BUFFER = 1 << 20;
const COPY_BUFFER = 8 * 1024 * 1024;
const ROW_WINDOW = 4096;
const ENCODE_WORKERS = Math.min(8, Math.max(1, availableParallelism() - 1));

export type ShardRecord = {
    name: string;
    bytes: number;
    tokens: number;
};

export type TokenMeta = {
    sourceBytes: number;
    tokens: number;
    encoding: "gpt2";
    eot: number;
    shards: ShardRecord[];
};

export type DocumentFormat = "fineweb-text" | "chat-messages";

export type ShardSource = {
    split: TokenSplit;
    name: string;
    bytes: number;
    url: string;
    format: DocumentFormat;
};

export type DownloadJob = {
    id: number;
    url: string;
    destination: string;
    bytes: number;
};

export type EncodeJob = {
    id: number;
    format: DocumentFormat;
    parquetPath: string;
    binPath: string;
    metaPath: string;
    name: string;
    sourceBytes: number;
    label: string;
};

export type DownloadResult = {
    id: number;
    ok: true;
} | {
    id: number;
    ok: false;
    error: string;
};

export type EncodeResult = {
    id: number;
    ok: true;
    record: ShardRecord;
} | {
    id: number;
    ok: false;
    error: string;
};

export function createGpt2Encoder(): Tiktoken {
    const encoder = new Tiktoken(gpt2);
    const special = gpt2.special_tokens[SEPARATOR];
    const encoded = encoder.encode(SEPARATOR, [SEPARATOR]);
    if (special !== EOT || encoded.length !== 1 || encoded[0] !== EOT)
        throw new Error(`GPT-2 encoder did not map ${SEPARATOR} to ${EOT}`);
    return encoder;
}

function run(command: string, args: string[]): Promise<void> {
    return new Promise((resolve, reject) => {
        const child = spawn(command, args, { stdio: "inherit" });
        child.on("error", reject);
        child.on("exit", (code) => {
            if (code === 0) resolve();
            else reject(new Error(`${command} exited with code ${code}`));
        });
    });
}

export async function download(url: string, destination: string, expectedBytes: number): Promise<void> {
    await mkdir(dirname(destination), { recursive: true });
    const current = await stat(destination).catch(() => undefined);
    if (current?.size === expectedBytes) {
        console.log(`already downloaded ${destination}`);
        return;
    }
    if (current && current.size > expectedBytes)
        await rm(destination);

    console.log(`downloading ${url}`);
    await run("curl.exe", [
        "-L",
        "--ssl-no-revoke",
        "--fail",
        "--retry", "8",
        "--retry-all-errors",
        "--retry-delay", "2",
        "-C", "-",
        "-o", destination,
        url,
    ]);

    const after = await stat(destination);
    if (after.size !== expectedBytes)
        throw new Error(`expected ${expectedBytes} bytes at ${destination}, received ${after.size}`);
}

class TokenWriter {
    tokens = 0;
    private count = 0;
    private position = 0;
    private readonly buffer = new Uint16Array(TOKEN_BUFFER);

    constructor(private readonly file: FileHandle) {}

    async push(ids: number[]): Promise<void> {
        for (let i = 0; i < ids.length; i++) {
            const id = ids[i]!;
            if (!Number.isInteger(id) || id < 0 || id > EOT)
                throw new Error(`token id ${id} is outside the GPT-2 vocabulary`);
            this.buffer[this.count++] = id;
            if (this.count === this.buffer.length)
                await this.flush();
        }
    }

    async finish(): Promise<void> {
        await this.flush();
        await this.file.close();
    }

    private async flush(): Promise<void> {
        if (this.count === 0) return;
        const view = new Uint8Array(this.buffer.buffer, 0, this.count * 2);
        let written = 0;
        while (written < view.length) {
            const { bytesWritten } = await this.file.write(view, written, view.length - written, this.position);
            if (bytesWritten === 0)
                throw new Error("failed to write token file");
            written += bytesWritten;
            this.position += bytesWritten;
        }
        this.tokens += this.count;
        this.count = 0;
    }
}

class MaskWriter {
    bytes = 0;
    private count = 0;
    private position = 0;
    private readonly buffer = new Uint8Array(TOKEN_BUFFER);

    constructor(private readonly file: FileHandle) {}

    async push(mask: Uint8Array): Promise<void> {
        for (let i = 0; i < mask.length; i++) {
            const value = mask[i]!;
            if (value !== 0 && value !== 1)
                throw new Error(`supervision ${value} is not 0 or 1`);
            this.buffer[this.count++] = value;
            if (this.count === this.buffer.length)
                await this.flush();
        }
    }

    async finish(): Promise<void> {
        await this.flush();
        await this.file.close();
    }

    private async flush(): Promise<void> {
        if (this.count === 0) return;
        const length = this.count;
        let written = 0;
        while (written < length) {
            const { bytesWritten } = await this.file.write(this.buffer, written, length - written, this.position);
            if (bytesWritten === 0)
                throw new Error("failed to write mask file");
            written += bytesWritten;
            this.position += bytesWritten;
        }
        this.bytes += length;
        this.count = 0;
    }
}

function shardBinPath(directory: string, name: string): string {
    return join(directory, "shards", `${name}.bin`);
}

function shardMetaPath(directory: string, name: string): string {
    return join(directory, "shards", `${name}.json`);
}

function isShardRecord(value: unknown): value is ShardRecord {
    if (typeof value !== "object" || value === null) return false;
    const shard = value as ShardRecord;
    return typeof shard.name === "string" && shard.name.length > 0
        && Number.isInteger(shard.bytes) && shard.bytes >= 0
        && Number.isInteger(shard.tokens) && shard.tokens >= 0;
}

function isTokenMeta(value: unknown): value is TokenMeta {
    if (typeof value !== "object" || value === null) return false;
    const meta = value as TokenMeta;
    return meta.encoding === "gpt2"
        && meta.eot === EOT
        && Number.isInteger(meta.sourceBytes) && meta.sourceBytes >= 0
        && Number.isInteger(meta.tokens) && meta.tokens >= 0
        && Array.isArray(meta.shards) && meta.shards.every(isShardRecord);
}

async function readTokenMeta(path: string): Promise<TokenMeta | undefined> {
    try {
        const parsed: unknown = JSON.parse(await readFile(path, "utf8"));
        return isTokenMeta(parsed) ? parsed : undefined;
    }
    catch {
        return undefined;
    }
}

async function writeTokenMeta(path: string, meta: TokenMeta): Promise<void> {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, JSON.stringify(meta, null, 2));
}

function sameShards(left: ShardRecord[], right: ShardRecord[]): boolean {
    if (left.length !== right.length) return false;
    for (let i = 0; i < left.length; i++) {
        const a = left[i]!;
        const b = right[i]!;
        if (a.name !== b.name || a.bytes !== b.bytes || a.tokens !== b.tokens) return false;
    }
    return true;
}

async function preview(encoder: Tiktoken, bin: string): Promise<void> {
    const file = await open(bin, "r");
    try {
        const bytes = new Uint8Array(64);
        const { bytesRead } = await file.read(bytes, 0, bytes.length, 0);
        const ids = Array.from(new Uint16Array(bytes.buffer, 0, Math.floor(bytesRead / 2)));
        console.log(`${bin} starts: ${JSON.stringify(encoder.decode(ids).slice(0, 180))}`);
    }
    finally {
        await file.close();
    }
}

export async function completedShard(binPath: string, metaPath: string, name: string, sourceBytes: number, requireMask = false): Promise<ShardRecord | undefined> {
    const existing = await readTokenMeta(metaPath);
    const binStat = await stat(binPath).catch(() => undefined);
    const shard = existing?.shards[0];
    if (!(existing && existing.sourceBytes === sourceBytes && existing.tokens > 0
        && existing.shards.length === 1 && shard?.name === name && shard.bytes === sourceBytes
        && shard.tokens === existing.tokens && binStat?.size === existing.tokens * 2))
        return undefined;
    if (requireMask) {
        const maskStat = await stat(maskPathFor(binPath)).catch(() => undefined);
        if (maskStat?.size !== existing.tokens) return undefined;
    }
    return shard;
}

export async function encodeShard(options: {
    encoder: Tiktoken;
    documents?: AsyncIterable<string>;
    supervised?: AsyncIterable<SupervisedDocument>;
    binPath: string;
    metaPath: string;
    name: string;
    sourceBytes: number;
    label: string;
}): Promise<ShardRecord> {
    if ((options.documents === undefined) === (options.supervised === undefined))
        throw new Error(`${options.label} needs text documents or supervised documents`);
    const masked = options.supervised !== undefined;
    const existing = await completedShard(options.binPath, options.metaPath, options.name, options.sourceBytes, masked);
    if (existing) {
        console.log(`${options.label}: ${existing.tokens.toLocaleString()} tokens already encoded`);
        return existing;
    }

    const tmp = `${options.binPath}.tmp`;
    const maskPath = maskPathFor(options.binPath);
    const maskTmp = `${maskPath}.tmp`;
    await mkdir(dirname(options.binPath), { recursive: true });
    await rm(tmp, { force: true });
    if (masked) await rm(maskTmp, { force: true });
    const writer = new TokenWriter(await open(tmp, "w"));
    const maskWriter = masked ? new MaskWriter(await open(maskTmp, "w")) : undefined;
    const pieces: string[] = [];
    let pieceChars = 0;
    let documents = 0;
    let closed = false;

    // Each piece ends with the special separator, so byte-pair encoding cannot merge across documents.
    const flushPieces = async (): Promise<void> => {
        if (pieceChars === 0) return;
        await writer.push(options.encoder.encode(pieces.join(""), [SEPARATOR]));
        pieces.length = 0;
        pieceChars = 0;
    };

    const report = (): void => {
        if (documents % 50_000 === 0)
            console.log(`${options.label}: documents ${documents.toLocaleString()}  tokens ${writer.tokens.toLocaleString()}`);
    };

    try {
        console.log(`${options.label}: encoding`);
        if (options.supervised !== undefined) {
            for await (const document of options.supervised) {
                if (document.ids.length === 0) continue;
                if (document.supervision.length !== document.ids.length)
                    throw new Error(`${options.label} supervision has ${document.supervision.length} bytes for ${document.ids.length} tokens`);
                await writer.push(document.ids);
                await maskWriter!.push(document.supervision);
                documents++;
                report();
            }
        }
        else {
            for await (const document of options.documents!) {
                if (document.length === 0) continue;
                const piece = document.endsWith(SEPARATOR) ? document : document + SEPARATOR;
                pieces.push(piece);
                pieceChars += piece.length;
                documents++;
                if (pieceChars >= ENCODE_CHARS)
                    await flushPieces();
                report();
            }
            await flushPieces();
        }
        await writer.finish();
        await maskWriter?.finish();
        closed = true;
        if (writer.tokens < 1)
            throw new Error(`${options.label} produced no tokens`);
        if (maskWriter !== undefined && maskWriter.bytes !== writer.tokens)
            throw new Error(`${options.label} mask has ${maskWriter.bytes} bytes for ${writer.tokens} tokens`);
    }
    catch (error) {
        if (!closed) {
            await writer.finish().catch(() => undefined);
            await maskWriter?.finish().catch(() => undefined);
        }
        await rm(tmp, { force: true });
        if (masked) await rm(maskTmp, { force: true });
        throw error;
    }

    await rm(options.binPath, { force: true });
    await rename(tmp, options.binPath);
    if (masked) {
        await rm(maskPath, { force: true });
        await rename(maskTmp, maskPath);
    }
    const record: ShardRecord = { name: options.name, bytes: options.sourceBytes, tokens: writer.tokens };
    const meta: TokenMeta = {
        sourceBytes: options.sourceBytes,
        tokens: writer.tokens,
        encoding: "gpt2",
        eot: EOT,
        shards: [record],
    };
    await writeTokenMeta(options.metaPath, meta);
    const written = masked ? `${options.binPath} and ${maskPath}` : options.binPath;
    console.log(`${options.label}: wrote ${writer.tokens.toLocaleString()} tokens to ${written}`);
    return record;
}

async function writeAt(file: FileHandle, buffer: Uint8Array, length: number, position: number): Promise<void> {
    let written = 0;
    while (written < length) {
        const { bytesWritten } = await file.write(buffer, written, length - written, position + written);
        if (bytesWritten === 0)
            throw new Error("failed to write token file");
        written += bytesWritten;
    }
}

async function copyFileInto(output: FileHandle, sourcePath: string, expected: number, position: number): Promise<number> {
    const info = await stat(sourcePath);
    if (info.size !== expected)
        throw new Error(`${sourcePath} is ${info.size} bytes, expected ${expected}`);
    const input = await open(sourcePath, "r");
    try {
        const chunk = new Uint8Array(COPY_BUFFER);
        let offset = 0;
        while (offset < info.size) {
            const length = Math.min(chunk.length, info.size - offset);
            const { bytesRead } = await input.read(chunk, 0, length, offset);
            if (bytesRead === 0)
                throw new Error(`${sourcePath} ended after ${offset} of ${info.size} bytes`);
            await writeAt(output, chunk, bytesRead, position);
            offset += bytesRead;
            position += bytesRead;
        }
    }
    finally {
        await input.close();
    }
    return position;
}

async function concatShards(options: {
    encoder: Tiktoken;
    directory: string;
    split: TokenSplit;
    shards: ShardRecord[];
    masked: boolean;
}): Promise<void> {
    if (options.shards.length === 0)
        throw new Error(`no ${options.split} shards to concatenate`);
    let sourceBytes = 0;
    let tokens = 0;
    for (const shard of options.shards) {
        sourceBytes += shard.bytes;
        tokens += shard.tokens;
    }
    const bin = join(options.directory, `${options.split}.bin`);
    const mask = maskPathFor(bin);
    const metaPath = join(options.directory, `${options.split}.json`);
    const existing = await readTokenMeta(metaPath);
    const binStat = await stat(bin).catch(() => undefined);
    const maskStat = options.masked ? await stat(mask).catch(() => undefined) : undefined;
    if (existing && existing.sourceBytes === sourceBytes && existing.tokens === tokens
        && sameShards(existing.shards, options.shards) && binStat?.size === tokens * 2
        && (!options.masked || maskStat?.size === tokens)) {
        console.log(`${options.split}: ${tokens.toLocaleString()} tokens already encoded`);
        return;
    }

    const tmp = `${bin}.tmp`;
    const maskTmp = `${mask}.tmp`;
    await rm(tmp, { force: true });
    if (options.masked) await rm(maskTmp, { force: true });
    const output = await open(tmp, "w");
    const maskOutput = options.masked ? await open(maskTmp, "w") : undefined;
    let position = 0;
    let maskPosition = 0;
    try {
        console.log(`${options.split}: concatenating ${options.shards.length} shards`);
        for (const shard of options.shards) {
            const shardBin = shardBinPath(options.directory, shard.name);
            console.log(`${options.split}: copying ${shard.name} (${shard.tokens.toLocaleString()} tokens)`);
            position = await copyFileInto(output, shardBin, shard.tokens * 2, position);
            if (maskOutput !== undefined)
                maskPosition = await copyFileInto(maskOutput, maskPathFor(shardBin), shard.tokens, maskPosition);
        }
        if (position !== tokens * 2)
            throw new Error(`${options.split} concatenated ${position} bytes, expected ${tokens * 2}`);
        if (options.masked && maskPosition !== tokens)
            throw new Error(`${options.split} concatenated ${maskPosition} mask bytes, expected ${tokens}`);
    }
    catch (error) {
        await output.close().catch(() => undefined);
        await maskOutput?.close().catch(() => undefined);
        await rm(tmp, { force: true });
        if (options.masked) await rm(maskTmp, { force: true });
        throw error;
    }
    await output.close();
    await maskOutput?.close();
    await rm(bin, { force: true });
    await rename(tmp, bin);
    if (options.masked) {
        await rm(mask, { force: true });
        await rename(maskTmp, mask);
    }
    await writeTokenMeta(metaPath, {
        sourceBytes,
        tokens,
        encoding: "gpt2",
        eot: EOT,
        shards: options.shards,
    });
    const written = options.masked ? `${bin} and ${mask}` : bin;
    console.log(`${options.split}: wrote ${tokens.toLocaleString()} tokens to ${written}`);
    await preview(options.encoder, bin);
}

export async function* readParquetRows(path: string, columns: string[]): AsyncGenerator<Record<string, unknown>> {
    const file = await asyncBufferFromFile(path);
    const metadata = await parquetMetadataAsync(file);
    const numRows = Number(metadata.num_rows);
    if (!Number.isSafeInteger(numRows) || numRows < 0)
        throw new Error(`${path} has an invalid row count`);
    console.log(`${path}: ${numRows.toLocaleString()} rows`);
    for (let rowStart = 0; rowStart < numRows; rowStart += ROW_WINDOW) {
        const rowEnd = Math.min(rowStart + ROW_WINDOW, numRows);
        const rows = await parquetReadObjects({
            file,
            metadata,
            columns,
            rowStart,
            rowEnd,
            compressors,
        });
        if (rows.length !== rowEnd - rowStart)
            throw new Error(`${path} returned ${rows.length} rows for ${rowStart}:${rowEnd}`);
        for (const row of rows) yield row;
    }
}

function openWorker(script: string): Worker {
    return new Worker(new URL(`./${script}`, import.meta.url), {
        execArgv: process.execArgv,
    });
}

function workerError(error: unknown): string {
    if (error instanceof Error) return error.stack ?? error.message;
    return String(error);
}

function shardStem(name: string): string {
    return name.slice(0, -".parquet".length);
}

// Downloads stay on one worker. Encode workers may finish out of order; records are stored by source index.
async function encodePending(directory: string, sources: ShardSource[], pending: number[], records: ShardRecord[]): Promise<void> {
    const downloadWorker = openWorker("prepare_download_worker.ts");
    const encodeWorkers = Array.from({ length: ENCODE_WORKERS }, () => openWorker("prepare_encode_worker.ts"));
    const workers = [downloadWorker, ...encodeWorkers];
    console.log(`download worker 1  encode workers ${ENCODE_WORKERS}`);
    try {
        await new Promise<void>((resolve, reject) => {
            let settled = false;
            let downloadBusy = false;
            let downloadCursor = 0;
            let encoded = 0;
            let inflightDownload = -1;
            const encodeQueue: number[] = [];
            const idle = [...encodeWorkers];

            const fail = (error: Error) => {
                if (settled) return;
                settled = true;
                reject(error);
            };
            const succeed = () => {
                if (settled) return;
                settled = true;
                resolve();
            };

            const pump = () => {
                if (settled) return;
                while (idle.length > 0 && encodeQueue.length > 0) {
                    const worker = idle.pop()!;
                    const index = encodeQueue.shift()!;
                    const source = sources[index]!;
                    const stem = shardStem(source.name);
                    const job: EncodeJob = {
                        id: index,
                        format: source.format,
                        parquetPath: join(directory, "parquet", source.name),
                        binPath: shardBinPath(directory, stem),
                        metaPath: shardMetaPath(directory, stem),
                        name: stem,
                        sourceBytes: source.bytes,
                        label: `${source.split} ${stem}`,
                    };
                    worker.postMessage(job);
                }
                if (!downloadBusy && downloadCursor < pending.length) {
                    downloadBusy = true;
                    const index = pending[downloadCursor]!;
                    downloadCursor++;
                    inflightDownload = index;
                    const source = sources[index]!;
                    const job: DownloadJob = {
                        id: index,
                        url: source.url,
                        destination: join(directory, "parquet", source.name),
                        bytes: source.bytes,
                    };
                    downloadWorker.postMessage(job);
                }
            };

            downloadWorker.on("message", (message: DownloadResult) => {
                if (settled) return;
                if (!message.ok) {
                    fail(new Error(message.error));
                    return;
                }
                if (message.id !== inflightDownload) {
                    fail(new Error(`download worker finished shard ${message.id} while ${inflightDownload} was in flight`));
                    return;
                }
                downloadBusy = false;
                inflightDownload = -1;
                encodeQueue.push(message.id);
                pump();
            });

            for (const worker of encodeWorkers) {
                worker.on("message", (message: EncodeResult) => {
                    if (settled) return;
                    if (!message.ok) {
                        fail(new Error(message.error));
                        return;
                    }
                    if (records[message.id] !== undefined) {
                        fail(new Error(`shard ${message.id} was encoded twice`));
                        return;
                    }
                    records[message.id] = message.record;
                    encoded++;
                    idle.push(worker);
                    if (encoded === pending.length) succeed();
                    else pump();
                });
            }

            for (const worker of workers) {
                worker.on("error", (error) => fail(error instanceof Error ? error : new Error(workerError(error))));
                worker.on("exit", (code) => {
                    if (!settled && code !== 0)
                        fail(new Error(`prepare worker exited with code ${code}`));
                });
            }

            pump();
        });
    }
    finally {
        await Promise.all(workers.map((worker) => worker.terminate()));
    }
}

export async function installShards(directory: string, sources: ShardSource[]): Promise<void> {
    const encoder = createGpt2Encoder();
    await mkdir(directory, { recursive: true });
    const seen = new Set<string>();
    const records: ShardRecord[] = [];
    const pending: number[] = [];
    for (let index = 0; index < sources.length; index++) {
        const source = sources[index]!;
        if (!source.name.endsWith(".parquet"))
            throw new Error(`${source.name} is not a parquet file`);
        if (seen.has(source.name))
            throw new Error(`duplicate shard ${source.name}`);
        seen.add(source.name);
        const stem = shardStem(source.name);
        const existing = await completedShard(
            shardBinPath(directory, stem),
            shardMetaPath(directory, stem),
            stem,
            source.bytes,
            source.format === "chat-messages",
        );
        if (existing) {
            console.log(`${source.split} ${stem}: ${existing.tokens.toLocaleString()} tokens already encoded`);
            records[index] = existing;
        }
        else {
            pending.push(index);
        }
    }
    if (pending.length > 0)
        await encodePending(directory, sources, pending, records);

    // Source order, not completion order. concatShards appends each split in this order.
    const grouped = new Map<TokenSplit, { shards: ShardRecord[]; masked: boolean }>();
    for (let index = 0; index < sources.length; index++) {
        const source = sources[index]!;
        const record = records[index];
        if (record === undefined)
            throw new Error(`missing encoded shard ${source.name}`);
        const masked = source.format === "chat-messages";
        const group = grouped.get(source.split);
        if (group === undefined) {
            grouped.set(source.split, { shards: [record], masked });
            continue;
        }
        if (group.masked !== masked)
            throw new Error(`${source.split} mixes chat-messages with other documents`);
        group.shards.push(record);
    }
    for (const split of ["train", "valid"] as const) {
        const group = grouped.get(split);
        if (group === undefined || group.shards.length === 0)
            throw new Error(`no ${split} shards`);
        await concatShards({ encoder, directory, split, shards: group.shards, masked: group.masked });
    }
}
