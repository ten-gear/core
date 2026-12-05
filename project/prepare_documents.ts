import { Tiktoken } from "js-tiktoken/lite";
import { EOT, readParquetRows, SEPARATOR, type DocumentFormat, type SupervisedDocument } from "./gpt2_token_io.js";

const ALLOWED_SPECIAL = [SEPARATOR];

export function documentsFor(format: DocumentFormat, path: string): AsyncIterable<string> {
    if (format === "fineweb-text") return finewebDocuments(path);
    if (format === "chat-messages")
        throw new Error("chat-messages are encoded with supervisedConversations");
    throw new Error(`unknown document format ${format}`);
}

async function* finewebDocuments(path: string): AsyncGenerator<string> {
    for await (const row of readParquetRows(path, ["text"])) {
        const text = row.text;
        if (text === null || text === undefined || text === "") continue;
        if (typeof text !== "string")
            throw new Error(`${path} text column is ${typeof text}, expected a string`);
        yield text;
    }
}

function describe(value: unknown): string {
    if (value === null) return "null";
    if (value === undefined) return "undefined";
    if (Array.isArray(value)) return `an array of ${value.length}`;
    if (typeof value === "object")
        return `an object with keys ${Object.keys(value).slice(0, 8).join(", ")}`;
    return typeof value;
}

type ChatMessage = { role: string; content: string };

function chatMessages(messages: unknown, path: string): ChatMessage[] {
    if (messages === null || messages === undefined) return [];
    if (!Array.isArray(messages))
        throw new Error(`${path} messages is ${describe(messages)}, expected a list of {role, content}`);
    const kept: ChatMessage[] = [];
    for (let i = 0; i < messages.length; i++) {
        const message: unknown = messages[i];
        if (typeof message !== "object" || message === null)
            throw new Error(`${path} message ${i} is ${describe(message)}, expected {role, content}`);
        const record = message as Record<string, unknown>;
        const role = record.role;
        const content = record.content;
        if (typeof role !== "string" || typeof content !== "string")
            throw new Error(`${path} message ${i} is ${describe(message)}, expected {role, content}`);
        if (role.length === 0 && content.length === 0) continue;
        kept.push({ role, content });
    }
    return kept;
}

function appendSegment(encoder: Tiktoken, text: string, supervised: boolean, ids: number[], flags: number[]): void {
    if (text.length === 0) return;
    const encoded = encoder.encode(text, ALLOWED_SPECIAL);
    const flag = supervised ? 1 : 0;
    for (let i = 0; i < encoded.length; i++) {
        ids.push(encoded[i]!);
        flags.push(flag);
    }
}

function encodeKept(encoder: Tiktoken, kept: ChatMessage[]): { ids: number[]; flags: number[] } {
    const ids: number[] = [];
    const flags: number[] = [];
    for (let i = 0; i < kept.length; i++) {
        if (i > 0) appendSegment(encoder, "\n", false, ids, flags);
        const message = kept[i]!;
        appendSegment(encoder, `${message.role}\n`, false, ids, flags);
        appendSegment(encoder, message.content, message.role === "assistant", ids, flags);
    }
    return { ids, flags };
}

// The tokens appended when a cached conversation gains another user turn:
// the joining newline, the user message, and the next assistant header.
export function encodeNextTurn(encoder: Tiktoken, content: string): number[] {
    const ids: number[] = [];
    const flags: number[] = [];
    appendSegment(encoder, "\n", false, ids, flags);
    appendSegment(encoder, "user\n", false, ids, flags);
    appendSegment(encoder, content, false, ids, flags);
    appendSegment(encoder, "\n", false, ids, flags);
    appendSegment(encoder, "assistant\n", false, ids, flags);
    return ids;
}

// Turn ids in training order, without the trailing <|endoftext|>.
export function encodeTurns(encoder: Tiktoken, messages: unknown, path = "conversation"): number[] | undefined {
    const kept = chatMessages(messages, path);
    if (kept.length === 0) return undefined;
    return encodeKept(encoder, kept).ids;
}

// Each role header, the newline between turns, and non-assistant content are unsupervised.
// Assistant content is supervised. The final <|endoftext|> is supervised only after an assistant turn.
export function encodeConversation(encoder: Tiktoken, messages: unknown, path = "conversation"): SupervisedDocument | undefined {
    const kept = chatMessages(messages, path);
    if (kept.length === 0) return undefined;
    const { ids, flags } = encodeKept(encoder, kept);
    ids.push(EOT);
    flags.push(kept[kept.length - 1]!.role === "assistant" ? 1 : 0);
    return { ids, supervision: Uint8Array.from(flags) };
}

export async function* supervisedConversations(path: string, encoder: Tiktoken): AsyncGenerator<SupervisedDocument> {
    for await (const row of readParquetRows(path, ["messages"])) {
        const document = encodeConversation(encoder, row.messages, path);
        if (document !== undefined) yield document;
    }
}
