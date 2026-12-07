import type { BinaryOp, ReduceOp, UnaryOp } from '../device_backend.js';

export const WORKGROUP_SIZE = 256;
export const MAX_DIMS = 16;

const unaryBody: Record<UnaryOp, string> = {
    neg: 'return -x;',
    inv: 'return 1.0 / x;',
    sigmoid: 'return select(exp(x) / (1.0 + exp(x)), 1.0 / (1.0 + exp(-x)), x >= 0.0);',
    relu: 'return max(x, 0.0);',
    gelu: `
        let z = x * 0.70710678118;
        let abs_z = abs(z);
        let t = 1.0 / (1.0 + 0.3275911 * abs_z);
        let erf_abs = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
            - 0.284496736) * t + 0.254829592) * t * exp(-abs_z * abs_z));
        let erf_value = select(-erf_abs, erf_abs, z >= 0.0);
        return 0.5 * x * (1.0 + erf_value);
    `,
    silu: `
        let s = select(exp(x) / (1.0 + exp(x)), 1.0 / (1.0 + exp(-x)), x >= 0.0);
        return x * s;
    `,
    log: 'return log(x);',
    exp: 'return exp(x);',
    sqrt: 'return sqrt(x);',
    id: 'return x;',
};

const binaryBody: Record<BinaryOp, string> = {
    add: 'return a + b;',
    sub: 'return a - b;',
    mul: 'return a * b;',
    div: 'return a / b;',
    lt: 'return select(0.0, 1.0, a < b);',
    eq: 'return select(0.0, 1.0, a == b);',
    isClose: 'return select(0.0, 1.0, abs(a - b) < 0.01);',
    geluBackward: `
        let z = b * 0.70710678118;
        let abs_z = abs(z);
        let t = 1.0 / (1.0 + 0.3275911 * abs_z);
        let erf_abs = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
            - 0.284496736) * t + 0.254829592) * t * exp(-abs_z * abs_z));
        let erf_value = select(-erf_abs, erf_abs, z >= 0.0);
        let cdf = 0.5 * (1.0 + erf_value);
        let pdf = 0.3989422804014327 * exp(-0.5 * b * b);
        return a * (cdf + b * pdf);
    `,
    siluBackward: `
        let s = select(exp(b) / (1.0 + exp(b)), 1.0 / (1.0 + exp(-b)), b >= 0.0);
        return a * s * (1.0 + b * (1.0 - s));
    `,
};

const reduceInfo: Record<ReduceOp, { body: string; identity: string }> = {
    sum: { body: 'return a + b;', identity: '0.0' },
    prod: { body: 'return a * b;', identity: '1.0' },
    max: { body: 'return max(a, b);', identity: '-3.402823466e+38' },
};

const INDEX_HELPERS = `
const MAX_DIMS: u32 = ${MAX_DIMS}u;

fn to_index(ordinal_in: u32, shape_offset: u32, rank: u32, out_index: ptr<function, array<u32, ${MAX_DIMS}>>) {
    var ordinal = ordinal_in;
    for (var rev: u32 = 0u; rev < rank; rev++) {
        let i = rank - 1u - rev;
        let size = params[shape_offset + i];
        (*out_index)[i] = ordinal % size;
        ordinal = ordinal / size;
    }
}

fn index_position(index: array<u32, ${MAX_DIMS}>, stride_offset: u32, rank: u32) -> u32 {
    var position = 0u;
    for (var i = 0u; i < rank; i++) {
        position += index[i] * params[stride_offset + i];
    }
    return position;
}

fn broadcast_position(big_index: array<u32, ${MAX_DIMS}>, big_rank: u32, shape_offset: u32, stride_offset: u32, rank: u32) -> u32 {
    let diff = big_rank - rank;
    var position = 0u;
    for (var i = 0u; i < rank; i++) {
        let index = select(big_index[i + diff], 0u, params[shape_offset + i] == 1u);
        position += index * params[stride_offset + i];
    }
    return position;
}
`;

export function alignedMapShader(op: UnaryOp): string {
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
struct Params { size: u32 }
@group(0) @binding(2) var<uniform> p: Params;
fn apply(x: f32) -> f32 { ${unaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = apply(input_data[gid]); }
}`;
}

export function inPlaceAlignedMapShader(op: UnaryOp): string {
    return `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
struct Params { size: u32 }
@group(0) @binding(1) var<uniform> p: Params;
fn apply(x: f32) -> f32 { ${unaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { data[gid] = apply(data[gid]); }
}`;
}

export function stridedMapShader(op: UnaryOp): string {
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
fn apply(x: f32) -> f32 { ${unaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let out_rank = params[1];
    let in_rank = params[2];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, out_rank, &index);
    let out_pos = index_position(index, ${4 + MAX_DIMS}u, out_rank);
    let in_pos = broadcast_position(index, out_rank, ${4 + MAX_DIMS * 2}u, ${4 + MAX_DIMS * 3}u, in_rank);
    output_data[out_pos] = apply(input_data[in_pos]);
}`;
}

export function alignedZipShader(op: BinaryOp): string {
    return `
@group(0) @binding(0) var<storage, read> a_data: array<f32>;
@group(0) @binding(1) var<storage, read> b_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
struct Params { size: u32 }
@group(0) @binding(3) var<uniform> p: Params;
fn apply(a: f32, b: f32) -> f32 { ${binaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = apply(a_data[gid], b_data[gid]); }
}`;
}

export type InPlaceZipAlias = 'left' | 'right' | 'both';

export function inPlaceAlignedZipShader(op: BinaryOp, alias: InPlaceZipAlias): string {
    if (alias === 'both') {
        return `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
struct Params { size: u32 }
@group(0) @binding(1) var<uniform> p: Params;
fn apply(a: f32, b: f32) -> f32 { ${binaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) {
        let v = data[gid];
        data[gid] = apply(v, v);
    }
}`;
    }
    const call = alias === 'left'
        ? 'apply(output_data[gid], other_data[gid])'
        : 'apply(other_data[gid], output_data[gid])';
    return `
@group(0) @binding(0) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(1) var<storage, read> other_data: array<f32>;
struct Params { size: u32 }
@group(0) @binding(2) var<uniform> p: Params;
fn apply(a: f32, b: f32) -> f32 { ${binaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = ${call}; }
}`;
}

export function stridedZipShader(op: BinaryOp): string {
    return `
@group(0) @binding(0) var<storage, read> a_data: array<f32>;
@group(0) @binding(1) var<storage, read> b_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
fn apply(a: f32, b: f32) -> f32 { ${binaryBody[op]} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let out_rank = params[1];
    let a_rank = params[2];
    let b_rank = params[3];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, out_rank, &index);
    let out_pos = index_position(index, ${4 + MAX_DIMS}u, out_rank);
    let a_pos = broadcast_position(index, out_rank, ${4 + MAX_DIMS * 2}u, ${4 + MAX_DIMS * 3}u, a_rank);
    let b_pos = broadcast_position(index, out_rank, ${4 + MAX_DIMS * 4}u, ${4 + MAX_DIMS * 5}u, b_rank);
    output_data[out_pos] = apply(a_data[a_pos], b_data[b_pos]);
}`;
}

export function reduceShader(op: ReduceOp): string {
    const { body, identity } = reduceInfo[op];
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
fn apply(a: f32, b: f32) -> f32 { ${body} }
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let out_ordinal = wid.y * nwg.x + wid.x;
    if (out_ordinal >= params[0]) { return; }
    let rank = params[1];
    let dim = params[2];
    let dim_size = params[3];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(out_ordinal, 4u, rank, &index);
    var value: f32 = ${identity};
    for (var j = tid; j < dim_size; j += ${WORKGROUP_SIZE}u) {
        index[dim] = j;
        value = apply(value, input_data[index_position(index, ${4 + MAX_DIMS * 3}u, rank)]);
    }
    partial[tid] = value;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] = apply(partial[tid], partial[tid + stride]); }
        workgroupBarrier();
    }
    if (tid == 0u) {
        index[dim] = 0u;
        output_data[index_position(index, ${4 + MAX_DIMS}u, rank)] = partial[0];
    }
}`;
}

const SOFTMAX_HELPERS = `
fn softmax_slice_position(row_in: u32, shape_offset: u32, stride_offset: u32, rank: u32, dim: u32) -> u32 {
    var row = row_in;
    var position = 0u;
    for (var rev = 0u; rev < rank; rev++) {
        let axis = rank - 1u - rev;
        if (axis == dim) { continue; }
        let index = row % params[shape_offset + axis];
        row = row / params[shape_offset + axis];
        position += index * params[stride_offset + axis];
    }
    return position;
}
`;

export function softmaxShader(logarithmic: boolean): string {
    const write = logarithmic
        ? 'output_data[out_base + col * out_stride] = input_data[input_base + col * input_stride] - (maximum + log(partial[0]));'
        : 'output_data[out_base + col * out_stride] = exp(input_data[input_base + col * input_stride] - maximum) / partial[0];';
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
${SOFTMAX_HELPERS}
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= params[0]) { return; }
    let dim_size = params[1];
    let rank = params[2];
    let dim = params[3];
    let input_base = softmax_slice_position(row, 4u, ${4 + MAX_DIMS * 2}u, rank, dim);
    let out_base = softmax_slice_position(row, 4u, ${4 + MAX_DIMS}u, rank, dim);
    let input_stride = params[${4 + MAX_DIMS * 2}u + dim];
    let out_stride = params[${4 + MAX_DIMS}u + dim];

    var local_max = -3.402823466e+38;
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        local_max = max(local_max, input_data[input_base + col * input_stride]);
    }
    partial[tid] = local_max;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] = max(partial[tid], partial[tid + stride]); }
        workgroupBarrier();
    }
    let maximum = partial[0];

    var local_sum = 0.0;
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        local_sum += exp(input_data[input_base + col * input_stride] - maximum);
    }
    partial[tid] = local_sum;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        ${write}
    }
}`;
}

export function softmaxBackwardShader(logarithmic: boolean): string {
    const accumulation = logarithmic
        ? 'local_sum += grad_output_data[grad_output_base + col * grad_output_stride];'
        : 'local_sum += grad_output_data[grad_output_base + col * grad_output_stride] * output_data[out_base + col * out_stride];';
    const write = logarithmic
        ? 'grad_input_data[grad_input_base + col * grad_input_stride] = dy - exp(y) * partial[0];'
        : 'grad_input_data[grad_input_base + col * grad_input_stride] = y * (dy - partial[0]);';
    return `
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> output_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input_data: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${SOFTMAX_HELPERS}
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= params[0]) { return; }
    let dim_size = params[1];
    let rank = params[2];
    let dim = params[3];
    let grad_input_base = softmax_slice_position(row, 4u, ${4 + MAX_DIMS}u, rank, dim);
    let grad_output_base = softmax_slice_position(row, 4u, ${4 + MAX_DIMS * 2}u, rank, dim);
    let out_base = softmax_slice_position(row, 4u, ${4 + MAX_DIMS * 3}u, rank, dim);
    let grad_input_stride = params[${4 + MAX_DIMS}u + dim];
    let grad_output_stride = params[${4 + MAX_DIMS * 2}u + dim];
    let out_stride = params[${4 + MAX_DIMS * 3}u + dim];

    var local_sum = 0.0;
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        ${accumulation}
    }
    partial[tid] = local_sum;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        let dy = grad_output_data[grad_output_base + col * grad_output_stride];
        let y = output_data[out_base + col * out_stride];
        ${write}
    }
}`;
}

export function ropeShader(backward: boolean): string {
    const sign = backward
        ? 'select(-1.0, 1.0, first_half)'
        : 'select(1.0, -1.0, first_half)';
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> sin_data: array<f32>;
@group(0) @binding(2) var<storage, read> cos_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let rank = params[1];
    let features = params[2];
    let half = params[3];
    let offset = params[4];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 5u, rank, &index);
    let col = index[rank - 1u];
    let first_half = col < half;
    let frequency = select(col - half, col, first_half);
    let partner = select(col - half, col + half, first_half);
    let position = index[rank - 2u] + offset;
    let out_pos = index_position(index, ${5 + MAX_DIMS}u, rank);
    let input_pos = index_position(index, ${5 + MAX_DIMS * 2}u, rank);
    let x0 = input_data[input_pos];
    index[rank - 1u] = partner;
    let x1 = input_data[index_position(index, ${5 + MAX_DIMS * 2}u, rank)];
    let sin_pos = position * params[${5 + MAX_DIMS * 3}u]
        + frequency * params[${5 + MAX_DIMS * 3 + 1}u];
    let cos_pos = position * params[${5 + MAX_DIMS * 3 + 2}u]
        + frequency * params[${5 + MAX_DIMS * 3 + 3}u];
    output_data[out_pos] = x0 * cos_data[cos_pos] + ${sign} * x1 * sin_data[sin_pos];
}`;
}

export const ATTENTION_TILE = 8;

export const WRITE_TIME_SLICE_SHADER = `
@group(0) @binding(0) var<storage, read> src_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst_data: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let heads = params[1];
    let span = params[2];
    let dim = params[3];
    let count = params[0] * heads * span * dim;
    let index = (wid.y * nwg.x + wid.x) * 64u + tid;
    if (index >= count) { return; }
    let feature = index % dim;
    let after_feature = index / dim;
    let time = after_feature % span;
    let after_time = after_feature / span;
    let head = after_time % heads;
    let batch = after_time / heads;
    let offset = params[4];
    let src_pos = batch * params[5] + head * params[6] + time * params[7] + feature * params[8];
    let dst_pos = batch * params[9] + head * params[10] + (offset + time) * params[11] + feature * params[12];
    dst_data[dst_pos] = src_data[src_pos];
}`;

export function attentionShader(headDim: number): string {
    return `
@group(0) @binding(0) var<storage, read> query_data: array<f32>;
@group(0) @binding(1) var<storage, read> key_data: array<f32>;
@group(0) @binding(2) var<storage, read> value_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> lse_data: array<f32>;
@group(0) @binding(5) var<storage, read> params: array<u32>;
var<workgroup> query_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> key_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> value_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> score_tile: array<f32, ${ATTENTION_TILE * ATTENTION_TILE}>;
@compute @workgroup_size(${ATTENTION_TILE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let batches = params[0];
    let heads = params[1];
    let time = params[2];
    let kv_len = params[25];
    let cache_offset = params[26];
    let query_tiles = (time + ${ATTENTION_TILE - 1}u) / ${ATTENTION_TILE}u;
    let wg = wid.y * nwg.x + wid.x;
    if (wg >= batches * heads * query_tiles) { return; }
    let query_tile_index = wg % query_tiles;
    let head = (wg / query_tiles) % heads;
    let batch = wg / (query_tiles * heads);
    let query_time = query_tile_index * ${ATTENTION_TILE}u + tid;
    let row_valid = query_time < time;
    let scale = bitcast<f32>(params[4]);
    let causal = params[5] != 0u;
    var accumulator: array<f32, ${headDim}>;
    var maximum = -3.402823466e+38;
    var denominator = 0.0;

    for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
        let row = index / ${headDim}u;
        let feature = index % ${headDim}u;
        let row_time = query_tile_index * ${ATTENTION_TILE}u + row;
        query_tile[index] = select(0.0, query_data[
            batch * params[13] + head * params[14] + row_time * params[15] + feature * params[16]
        ], row_time < time);
    }
    for (var feature = 0u; feature < ${headDim}u; feature++) {
        accumulator[feature] = 0.0;
    }
    workgroupBarrier();

    for (var key_start = 0u; key_start < kv_len; key_start += ${ATTENTION_TILE}u) {
        for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
            let row = index / ${headDim}u;
            let feature = index % ${headDim}u;
            let key_time = key_start + row;
            key_tile[index] = select(0.0, key_data[
                batch * params[17] + head * params[18] + key_time * params[19] + feature * params[20]
            ], key_time < kv_len);
            value_tile[index] = select(0.0, value_data[
                batch * params[21] + head * params[22] + key_time * params[23] + feature * params[24]
            ], key_time < kv_len);
        }
        workgroupBarrier();

        for (var key_row = 0u; key_row < ${ATTENTION_TILE}u; key_row++) {
            let key_time = key_start + key_row;
            var score = -3.402823466e+38;
            if (row_valid && key_time < kv_len && (!causal || key_time <= query_time + cache_offset)) {
                score = 0.0;
                for (var feature = 0u; feature < ${headDim}u; feature++) {
                    score += query_tile[tid * ${headDim}u + feature]
                        * key_tile[key_row * ${headDim}u + feature];
                }
                score *= scale;
            }
            score_tile[tid * ${ATTENTION_TILE}u + key_row] = score;
        }
        workgroupBarrier();

        if (row_valid) {
            var tile_maximum = -3.402823466e+38;
            for (var key_row = 0u; key_row < ${ATTENTION_TILE}u; key_row++) {
                tile_maximum = max(tile_maximum, score_tile[tid * ${ATTENTION_TILE}u + key_row]);
            }
            let next_maximum = max(maximum, tile_maximum);
            let previous_scale = exp(maximum - next_maximum);
            denominator *= previous_scale;
            for (var feature = 0u; feature < ${headDim}u; feature++) {
                accumulator[feature] *= previous_scale;
            }
            for (var key_row = 0u; key_row < ${ATTENTION_TILE}u; key_row++) {
                let score = score_tile[tid * ${ATTENTION_TILE}u + key_row];
                var probability_scale = 0.0;
                if (score > -3.4028230e+38) {
                    probability_scale = exp(score - next_maximum);
                }
                denominator += probability_scale;
                for (var feature = 0u; feature < ${headDim}u; feature++) {
                    accumulator[feature] += probability_scale
                        * value_tile[key_row * ${headDim}u + feature];
                }
            }
            maximum = next_maximum;
        }
        workgroupBarrier();
    }

    if (row_valid) {
        for (var feature = 0u; feature < ${headDim}u; feature++) {
            output_data[
                batch * params[6] + head * params[7] + query_time * params[8] + feature * params[9]
            ] = accumulator[feature] / denominator;
        }
        lse_data[batch * params[10] + head * params[11] + query_time * params[12]]
            = maximum + log(denominator);
    }
}`;
}

export function attentionBackwardQueryShader(headDim: number): string {
    return `
@group(0) @binding(0) var<storage, read_write> grad_query_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_out_data: array<f32>;
@group(0) @binding(2) var<storage, read> query_data: array<f32>;
@group(0) @binding(3) var<storage, read> key_data: array<f32>;
@group(0) @binding(4) var<storage, read> value_data: array<f32>;
@group(0) @binding(5) var<storage, read> output_data: array<f32>;
@group(0) @binding(6) var<storage, read> lse_data: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;
var<workgroup> query_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> grad_out_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> key_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> value_tile: array<f32, ${ATTENTION_TILE * headDim}>;
@compute @workgroup_size(${ATTENTION_TILE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let batches = params[0];
    let heads = params[1];
    let time = params[2];
    let query_tiles = (time + ${ATTENTION_TILE - 1}u) / ${ATTENTION_TILE}u;
    let wg = wid.y * nwg.x + wid.x;
    if (wg >= batches * heads * query_tiles) { return; }
    let query_tile_index = wg % query_tiles;
    let head = (wg / query_tiles) % heads;
    let batch = wg / (query_tiles * heads);
    let query_time = query_tile_index * ${ATTENTION_TILE}u + tid;
    let row_valid = query_time < time;
    let scale = bitcast<f32>(params[4]);
    let causal = params[5] != 0u;
    var accumulator: array<f32, ${headDim}>;
    var delta = 0.0;

    for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
        let row = index / ${headDim}u;
        let feature = index % ${headDim}u;
        let row_time = query_tile_index * ${ATTENTION_TILE}u + row;
        query_tile[index] = select(0.0, query_data[
            batch * params[14] + head * params[15] + row_time * params[16] + feature * params[17]
        ], row_time < time);
        grad_out_tile[index] = select(0.0, grad_out_data[
            batch * params[10] + head * params[11] + row_time * params[12] + feature * params[13]
        ], row_time < time);
    }
    for (var feature = 0u; feature < ${headDim}u; feature++) {
        accumulator[feature] = 0.0;
        if (row_valid) {
            delta += output_data[
                batch * params[26] + head * params[27] + query_time * params[28] + feature * params[29]
            ] * grad_out_tile[tid * ${headDim}u + feature];
        }
    }
    workgroupBarrier();

    for (var key_start = 0u; key_start < time; key_start += ${ATTENTION_TILE}u) {
        for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
            let row = index / ${headDim}u;
            let feature = index % ${headDim}u;
            let key_time = key_start + row;
            key_tile[index] = select(0.0, key_data[
                batch * params[18] + head * params[19] + key_time * params[20] + feature * params[21]
            ], key_time < time);
            value_tile[index] = select(0.0, value_data[
                batch * params[22] + head * params[23] + key_time * params[24] + feature * params[25]
            ], key_time < time);
        }
        workgroupBarrier();

        if (row_valid) {
            let row_lse = lse_data[
                batch * params[30] + head * params[31] + query_time * params[32]
            ];
            for (var key_row = 0u; key_row < ${ATTENTION_TILE}u; key_row++) {
                let key_time = key_start + key_row;
                if (key_time < time && (!causal || key_time <= query_time)) {
                    var query_key_dot = 0.0;
                    var grad_value_dot = 0.0;
                    for (var feature = 0u; feature < ${headDim}u; feature++) {
                        query_key_dot += query_tile[tid * ${headDim}u + feature]
                            * key_tile[key_row * ${headDim}u + feature];
                        grad_value_dot += grad_out_tile[tid * ${headDim}u + feature]
                            * value_tile[key_row * ${headDim}u + feature];
                    }
                    let probability = exp(scale * query_key_dot - row_lse);
                    let grad_score = probability * (grad_value_dot - delta);
                    for (var feature = 0u; feature < ${headDim}u; feature++) {
                        accumulator[feature] += scale * grad_score
                            * key_tile[key_row * ${headDim}u + feature];
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (row_valid) {
        for (var feature = 0u; feature < ${headDim}u; feature++) {
            grad_query_data[
                batch * params[6] + head * params[7] + query_time * params[8] + feature * params[9]
            ] = accumulator[feature];
        }
    }
}`;
}

export function attentionBackwardKeyValueShader(headDim: number): string {
    return `
@group(0) @binding(0) var<storage, read_write> grad_key_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad_value_data: array<f32>;
@group(0) @binding(2) var<storage, read> grad_out_data: array<f32>;
@group(0) @binding(3) var<storage, read> query_data: array<f32>;
@group(0) @binding(4) var<storage, read> key_data: array<f32>;
@group(0) @binding(5) var<storage, read> value_data: array<f32>;
@group(0) @binding(6) var<storage, read> output_data: array<f32>;
@group(0) @binding(7) var<storage, read> lse_data: array<f32>;
struct AttentionBackwardKeyValueParams {
    dimensions: vec4u,
    config: vec4u,
    grad_key_stride: vec4u,
    grad_value_stride: vec4u,
    grad_out_stride: vec4u,
    query_stride: vec4u,
    key_stride: vec4u,
    value_stride: vec4u,
    out_stride: vec4u,
    lse_stride: vec4u,
}
@group(0) @binding(8) var<uniform> p: AttentionBackwardKeyValueParams;
var<workgroup> key_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> value_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> query_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> grad_out_tile: array<f32, ${ATTENTION_TILE * headDim}>;
var<workgroup> delta_tile: array<f32, ${ATTENTION_TILE}>;
@compute @workgroup_size(${ATTENTION_TILE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let batches = p.dimensions.x;
    let heads = p.dimensions.y;
    let time = p.dimensions.z;
    let key_tiles = (time + ${ATTENTION_TILE - 1}u) / ${ATTENTION_TILE}u;
    let wg = wid.y * nwg.x + wid.x;
    if (wg >= batches * heads * key_tiles) { return; }
    let key_tile_index = wg % key_tiles;
    let head = (wg / key_tiles) % heads;
    let batch = wg / (key_tiles * heads);
    let key_time = key_tile_index * ${ATTENTION_TILE}u + tid;
    let row_valid = key_time < time;
    let scale = bitcast<f32>(p.config.x);
    let causal = p.config.y != 0u;
    var grad_key_accumulator: array<f32, ${headDim}>;
    var grad_value_accumulator: array<f32, ${headDim}>;

    for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
        let row = index / ${headDim}u;
        let feature = index % ${headDim}u;
        let row_time = key_tile_index * ${ATTENTION_TILE}u + row;
        key_tile[index] = select(0.0, key_data[
            batch * p.key_stride.x + head * p.key_stride.y
            + row_time * p.key_stride.z + feature * p.key_stride.w
        ], row_time < time);
        value_tile[index] = select(0.0, value_data[
            batch * p.value_stride.x + head * p.value_stride.y
            + row_time * p.value_stride.z + feature * p.value_stride.w
        ], row_time < time);
    }
    for (var feature = 0u; feature < ${headDim}u; feature++) {
        grad_key_accumulator[feature] = 0.0;
        grad_value_accumulator[feature] = 0.0;
    }
    workgroupBarrier();

    for (var query_start = 0u; query_start < time; query_start += ${ATTENTION_TILE}u) {
        for (var index = tid; index < ${ATTENTION_TILE * headDim}u; index += ${ATTENTION_TILE}u) {
            let row = index / ${headDim}u;
            let feature = index % ${headDim}u;
            let query_time = query_start + row;
            query_tile[index] = select(0.0, query_data[
                batch * p.query_stride.x + head * p.query_stride.y
                + query_time * p.query_stride.z + feature * p.query_stride.w
            ], query_time < time);
            grad_out_tile[index] = select(0.0, grad_out_data[
                batch * p.grad_out_stride.x + head * p.grad_out_stride.y
                + query_time * p.grad_out_stride.z + feature * p.grad_out_stride.w
            ], query_time < time);
        }
        let query_time_for_delta = query_start + tid;
        var delta = 0.0;
        if (query_time_for_delta < time) {
            for (var feature = 0u; feature < ${headDim}u; feature++) {
                delta += output_data[
                    batch * p.out_stride.x + head * p.out_stride.y
                    + query_time_for_delta * p.out_stride.z + feature * p.out_stride.w
                ] * grad_out_tile[tid * ${headDim}u + feature];
            }
        }
        delta_tile[tid] = delta;
        workgroupBarrier();

        if (row_valid) {
            for (var query_row = 0u; query_row < ${ATTENTION_TILE}u; query_row++) {
                let query_time = query_start + query_row;
                if (query_time < time && (!causal || key_time <= query_time)) {
                    var query_key_dot = 0.0;
                    var grad_value_dot = 0.0;
                    for (var feature = 0u; feature < ${headDim}u; feature++) {
                        query_key_dot += query_tile[query_row * ${headDim}u + feature]
                            * key_tile[tid * ${headDim}u + feature];
                        grad_value_dot += grad_out_tile[query_row * ${headDim}u + feature]
                            * value_tile[tid * ${headDim}u + feature];
                    }
                    let row_lse = lse_data[
                        batch * p.lse_stride.x + head * p.lse_stride.y
                        + query_time * p.lse_stride.z
                    ];
                    let probability = exp(scale * query_key_dot - row_lse);
                    let grad_score = probability * (grad_value_dot - delta_tile[query_row]);
                    for (var feature = 0u; feature < ${headDim}u; feature++) {
                        grad_key_accumulator[feature] += scale * grad_score
                            * query_tile[query_row * ${headDim}u + feature];
                        grad_value_accumulator[feature] += probability
                            * grad_out_tile[query_row * ${headDim}u + feature];
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (row_valid) {
        for (var feature = 0u; feature < ${headDim}u; feature++) {
            grad_key_data[
                batch * p.grad_key_stride.x + head * p.grad_key_stride.y
                + key_time * p.grad_key_stride.z + feature * p.grad_key_stride.w
            ] = grad_key_accumulator[feature];
            grad_value_data[
                batch * p.grad_value_stride.x + head * p.grad_value_stride.y
                + key_time * p.grad_value_stride.z + feature * p.grad_value_stride.w
            ] = grad_value_accumulator[feature];
        }
    }
}`;
}

export const GATHER_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> values_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let out_rank = params[1];
    let indicies_rank = params[2];
    let dim = params[3];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, out_rank, &index);
    // The output lives at the original coordinate. Replacing dim selects the value.
    let out_pos = index_position(index, ${4 + MAX_DIMS}u, out_rank);
    let gathered = i32(indicies_data[index_position(index, ${4 + MAX_DIMS * 2}u, indicies_rank)]);
    index[dim] = u32(gathered);
    output_data[out_pos] = values_data[index_position(index, ${4 + MAX_DIMS * 3}u, indicies_rank)];
}`;

export const SCATTER_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_data: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
fn atomic_add_f32(index: u32, add: f32) {
    var old = atomicLoad(&out_data[index]);
    loop {
        let updated = bitcast<u32>(bitcast<f32>(old) + add);
        let result = atomicCompareExchangeWeak(&out_data[index], old, updated);
        if result.exchanged { break; }
        old = result.old_value;
    }
}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let grad_rank = params[1];
    let indicies_rank = params[2];
    let dim = params[3];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, grad_rank, &index);
    let grad_pos = index_position(index, ${4 + MAX_DIMS}u, grad_rank);
    let gathered = i32(indicies_data[index_position(index, ${4 + MAX_DIMS * 2}u, indicies_rank)]);
    index[dim] = u32(gathered);
    atomic_add_f32(index_position(index, ${4 + MAX_DIMS * 3}u, grad_rank), grad_data[grad_pos]);
}`;

export const EMBEDDING_CONTIGUOUS_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> table_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
struct Params { size: u32, features: u32 }
@group(0) @binding(3) var<uniform> p: Params;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p.size) { return; }
    let row = gid / p.features;
    let col = gid % p.features;
    let token = u32(i32(indicies_data[row]));
    output_data[gid] = table_data[token * p.features + col];
}`;

export const EMBEDDING_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> table_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let out_rank = params[1];
    let indicies_rank = params[2];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, out_rank, &index);
    let out_pos = index_position(index, ${4 + MAX_DIMS}u, out_rank);
    let token = i32(indicies_data[index_position(index, ${4 + MAX_DIMS * 2}u, indicies_rank)]);
    let feature = index[out_rank - 1u];
    let table_pos = u32(token) * params[${4 + MAX_DIMS * 3}u] + feature * params[${4 + MAX_DIMS * 3 + 1}u];
    output_data[out_pos] = table_data[table_pos];
}`;

export const EMBEDDING_BACKWARD_CONTIGUOUS_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> table_data: array<atomic<u32>>;
struct Params { size: u32, features: u32 }
@group(0) @binding(3) var<uniform> p: Params;
fn atomic_add_f32(index: u32, add: f32) {
    var old = atomicLoad(&table_data[index]);
    loop {
        let updated = bitcast<u32>(bitcast<f32>(old) + add);
        let result = atomicCompareExchangeWeak(&table_data[index], old, updated);
        if result.exchanged { break; }
        old = result.old_value;
    }
}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p.size) { return; }
    let row = gid / p.features;
    let col = gid % p.features;
    let token = u32(i32(indicies_data[row]));
    atomic_add_f32(token * p.features + col, grad_data[gid]);
}`;

export const EMBEDDING_BACKWARD_SHADER = `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> table_data: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${INDEX_HELPERS}
fn atomic_add_f32(index: u32, add: f32) {
    var old = atomicLoad(&table_data[index]);
    loop {
        let updated = bitcast<u32>(bitcast<f32>(old) + add);
        let result = atomicCompareExchangeWeak(&table_data[index], old, updated);
        if result.exchanged { break; }
        old = result.old_value;
    }
}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= params[0]) { return; }
    let grad_rank = params[1];
    let indicies_rank = params[2];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, grad_rank, &index);
    let grad_pos = index_position(index, ${4 + MAX_DIMS}u, grad_rank);
    let token = i32(indicies_data[index_position(index, ${4 + MAX_DIMS * 2}u, indicies_rank)]);
    let feature = index[grad_rank - 1u];
    let table_pos = u32(token) * params[${4 + MAX_DIMS * 3}u] + feature * params[${4 + MAX_DIMS * 3 + 1}u];
    atomic_add_f32(table_pos, grad_data[grad_pos]);
}`;

const LAYERNORM_HELPERS = `
fn layernorm_row_position(row_in: u32, shape_offset: u32, stride_offset: u32, rank: u32) -> u32 {
    var row = row_in;
    var position = 0u;
    for (var rev = 0u; rev + 1u < rank; rev++) {
        let dim = rank - 2u - rev;
        let index = row % params[shape_offset + dim];
        row = row / params[shape_offset + dim];
        position += index * params[stride_offset + dim];
    }
    return position;
}
`;

export const LAYERNORM_SHADER = `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> gamma_data: array<f32>;
@group(0) @binding(2) var<storage, read> beta_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> mean_data: array<f32>;
@group(0) @binding(5) var<storage, read_write> inv_std_data: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;
${LAYERNORM_HELPERS}
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= params[0]) { return; }
    let features = params[1];
    let rank = params[2];
    let input_base = layernorm_row_position(row, ${4 + MAX_DIMS}u, ${4 + MAX_DIMS * 2}u, rank);
    let output_base = layernorm_row_position(row, ${4 + MAX_DIMS}u, 4u, rank);
    let input_feature_stride = params[${4 + MAX_DIMS * 2}u + rank - 1u];
    let output_feature_stride = params[4u + rank - 1u];

    var local_sum = 0.0;
    for (var col = tid; col < features; col += ${WORKGROUP_SIZE}u) {
        local_sum += input_data[input_base + col * input_feature_stride];
    }
    partial[tid] = local_sum;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    let row_mean = partial[0] / f32(features);

    var local_variance = 0.0;
    for (var col = tid; col < features; col += ${WORKGROUP_SIZE}u) {
        let centered = input_data[input_base + col * input_feature_stride] - row_mean;
        local_variance += centered * centered;
    }
    partial[tid] = local_variance;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    let row_inv_std = inverseSqrt(partial[0] / f32(features) + bitcast<f32>(params[3]));

    for (var col = tid; col < features; col += ${WORKGROUP_SIZE}u) {
        let x_hat = (input_data[input_base + col * input_feature_stride] - row_mean) * row_inv_std;
        output_data[output_base + col * output_feature_stride] =
            gamma_data[col * params[${4 + MAX_DIMS * 3}]] * x_hat
            + beta_data[col * params[${5 + MAX_DIMS * 3}]];
    }
    if (tid == 0u) {
        mean_data[row * params[${6 + MAX_DIMS * 3}]] = row_mean;
        inv_std_data[row * params[${7 + MAX_DIMS * 3}]] = row_inv_std;
    }
}`;

export const LAYERNORM_BACKWARD_INPUT_SHADER = `
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> gamma_data: array<f32>;
@group(0) @binding(3) var<storage, read> mean_data: array<f32>;
@group(0) @binding(4) var<storage, read> inv_std_data: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_input_data: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;
${LAYERNORM_HELPERS}
var<workgroup> partial_q: array<f32, ${WORKGROUP_SIZE}>;
var<workgroup> partial_q_x_hat: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= params[0]) { return; }
    let features = params[1];
    let rank = params[2];
    let grad_input_base = layernorm_row_position(row, ${4 + MAX_DIMS}u, 4u, rank);
    let grad_output_base = layernorm_row_position(row, ${4 + MAX_DIMS}u, ${4 + MAX_DIMS * 2}u, rank);
    let input_base = layernorm_row_position(row, ${4 + MAX_DIMS}u, ${4 + MAX_DIMS * 3}u, rank);
    let grad_input_feature_stride = params[4u + rank - 1u];
    let grad_output_feature_stride = params[${4 + MAX_DIMS * 2}u + rank - 1u];
    let input_feature_stride = params[${4 + MAX_DIMS * 3}u + rank - 1u];
    let row_mean = mean_data[row * params[${4 + MAX_DIMS * 4}]];
    let row_inv_std = inv_std_data[row * params[${5 + MAX_DIMS * 4}]];

    var local_q = 0.0;
    var local_q_x_hat = 0.0;
    for (var col = tid; col < features; col += ${WORKGROUP_SIZE}u) {
        let x_hat = (input_data[input_base + col * input_feature_stride] - row_mean) * row_inv_std;
        let q = grad_output_data[grad_output_base + col * grad_output_feature_stride]
            * gamma_data[col * params[${6 + MAX_DIMS * 4}]];
        local_q += q;
        local_q_x_hat += q * x_hat;
    }
    partial_q[tid] = local_q;
    partial_q_x_hat[tid] = local_q_x_hat;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial_q[tid] += partial_q[tid + stride];
            partial_q_x_hat[tid] += partial_q_x_hat[tid + stride];
        }
        workgroupBarrier();
    }
    let mean_q = partial_q[0] / f32(features);
    let mean_q_x_hat = partial_q_x_hat[0] / f32(features);
    for (var col = tid; col < features; col += ${WORKGROUP_SIZE}u) {
        let x_hat = (input_data[input_base + col * input_feature_stride] - row_mean) * row_inv_std;
        let q = grad_output_data[grad_output_base + col * grad_output_feature_stride]
            * gamma_data[col * params[${6 + MAX_DIMS * 4}]];
        grad_input_data[grad_input_base + col * grad_input_feature_stride] =
            row_inv_std * (q - mean_q - x_hat * mean_q_x_hat);
    }
}`;

export const LAYERNORM_BACKWARD_PARAMS_SHADER = `
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> mean_data: array<f32>;
@group(0) @binding(3) var<storage, read> inv_std_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_gamma_data: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_beta_data: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;
${LAYERNORM_HELPERS}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let col = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    let rows = params[0];
    let features = params[1];
    if (col >= features) { return; }
    let rank = params[2];
    let grad_output_feature_stride = params[${4 + MAX_DIMS}u + rank - 1u];
    let input_feature_stride = params[${4 + MAX_DIMS * 2}u + rank - 1u];
    var gamma_sum = 0.0;
    var beta_sum = 0.0;
    for (var row = 0u; row < rows; row++) {
        let grad_output_base = layernorm_row_position(row, 4u, ${4 + MAX_DIMS}u, rank);
        let input_base = layernorm_row_position(row, 4u, ${4 + MAX_DIMS * 2}u, rank);
        let dy = grad_output_data[grad_output_base + col * grad_output_feature_stride];
        let x_hat = (input_data[input_base + col * input_feature_stride]
            - mean_data[row * params[${4 + MAX_DIMS * 3}]])
            * inv_std_data[row * params[${5 + MAX_DIMS * 3}]];
        gamma_sum += dy * x_hat;
        beta_sum += dy;
    }
    grad_gamma_data[col * params[${6 + MAX_DIMS * 3}]] = gamma_sum;
    grad_beta_data[col * params[${7 + MAX_DIMS * 3}]] = beta_sum;
}`;

export const FILL_SHADER = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
struct Params { size: u32, value: f32 }
@group(0) @binding(1) var<uniform> p: Params;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { data[gid] = p.value; }
}`;

export const MATMUL_SHADER = `
const TILE: u32 = 16u;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
    let row = group.y * TILE + local.y;
    let col = group.x * TILE + local.x;
    let m = p[0]; let n = p[1]; let k = p[2];
    var total = 0.0;
    let tiles = (k + TILE - 1u) / TILE;
    for (var t = 0u; t < tiles; t++) {
        let ak = t * TILE + local.x;
        let bk = t * TILE + local.y;
        let lane = local.y * TILE + local.x;
        tile_a[lane] = 0.0;
        tile_b[lane] = 0.0;
        if (row < m && ak < k) { tile_a[lane] = a[p[9] + row * p[5] + ak * p[6]]; }
        if (bk < k && col < n) { tile_b[lane] = b[p[10] + bk * p[7] + col * p[8]]; }
        workgroupBarrier();
        for (var j = 0u; j < TILE; j++) {
            total += tile_a[local.y * TILE + j] * tile_b[j * TILE + local.x];
        }
        workgroupBarrier();
    }
    if (row < m && col < n) { out[p[11] + row * p[3] + col * p[4]] = total; }
}`;

export const CONV1D_SHADER = `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    let total_size = p[0] * p[1] * p[2];
    if (gid >= total_size) { return; }
    let ow = gid % p[2]; let oc = (gid / p[2]) % p[1]; let batch = gid / (p[1] * p[2]);
    var sum = 0.0;
    for (var ic = 0u; ic < p[3]; ic++) {
        for (var k = 0u; k < p[5]; k++) {
            let forward = ow + k;
            let valid_forward = forward < p[4];
            let valid_reverse = k <= ow && (ow - k) < p[4];
            if (select(valid_forward, valid_reverse, p[6] != 0u)) {
                let x = select(forward, ow - k, p[6] != 0u);
                sum += input_data[batch*p[10] + ic*p[11] + x*p[12]]
                     * weight[oc*p[13] + ic*p[14] + k*p[15]];
            }
        }
    }
    out[batch*p[7] + oc*p[8] + ow*p[9]] = sum;
}`;

export const CONV2D_SHADER = `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    let spatial = p[2] * p[3]; let total_size = p[0] * p[1] * spatial;
    if (gid >= total_size) { return; }
    let ow = gid % p[3]; let oh = (gid / p[3]) % p[2];
    let oc = (gid / spatial) % p[1]; let batch = gid / (p[1] * spatial);
    var sum = 0.0;
    for (var ic = 0u; ic < p[4]; ic++) {
        for (var kh = 0u; kh < p[7]; kh++) {
            for (var kw = 0u; kw < p[8]; kw++) {
                let fh = oh + kh; let fw = ow + kw;
                let vr = kh <= oh && kw <= ow && (oh-kh) < p[5] && (ow-kw) < p[6];
                let vf = fh < p[5] && fw < p[6];
                if (select(vf, vr, p[9] != 0u)) {
                    let ih = select(fh, oh-kh, p[9] != 0u); let iw = select(fw, ow-kw, p[9] != 0u);
                    sum += input_data[batch*p[14] + ic*p[15] + ih*p[16] + iw*p[17]]
                         * weight[oc*p[18] + ic*p[19] + kh*p[20] + kw*p[21]];
                }
            }
        }
    }
    out[batch*p[10] + oc*p[11] + oh*p[12] + ow*p[13]] = sum;
}`;

export const SGD_SHADER = `
@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p[0]) { param[gid] -= bitcast<f32>(p[1]) * grad[gid]; }
}`;

export const SGD_MOMENTUM_SHADER = `
@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocity: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p[0]) { return; }
    let lr = bitcast<f32>(p[1]); let beta = bitcast<f32>(p[2]);
    let next = beta * velocity[gid] + (1.0 - beta) * grad[gid];
    velocity[gid] = next;
    param[gid] -= lr * next;
}`;

export const ADAMW_SHADER = `
@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p[0]) { return; }
    let lr = bitcast<f32>(p[1]);
    let beta1 = bitcast<f32>(p[2]);
    let beta2 = bitcast<f32>(p[3]);
    let eps = bitcast<f32>(p[4]);
    let weight_decay = bitcast<f32>(p[5]);
    let bias1 = bitcast<f32>(p[6]);
    let bias2 = bitcast<f32>(p[7]);
    let g = grad[gid];
    let next_m = beta1 * m[gid] + (1.0 - beta1) * g;
    let next_v = beta2 * v[gid] + (1.0 - beta2) * g * g;
    m[gid] = next_m;
    v[gid] = next_v;
    param[gid] = param[gid] * (1.0 - lr * weight_decay) - lr * (next_m / bias1) / (sqrt(next_v / bias2) + eps);
}`;
