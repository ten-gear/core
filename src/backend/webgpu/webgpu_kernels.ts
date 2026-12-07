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

// Vectorized elementwise kernels bind arrays of vec4<f32> and apply the scalar
// operator per lane, so every operator body stays written once for f32.
function elementType(vector: boolean): string {
    return vector ? 'vec4<f32>' : 'f32';
}

function unaryFunctions(op: UnaryOp, vector: boolean): string {
    return `fn apply(x: f32) -> f32 { ${unaryBody[op]} }${vector ? `
fn apply_element(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(apply(x.x), apply(x.y), apply(x.z), apply(x.w)); }` : `
fn apply_element(x: f32) -> f32 { return apply(x); }`}`;
}

function binaryFunctions(op: BinaryOp, vector: boolean): string {
    return `fn apply(a: f32, b: f32) -> f32 { ${binaryBody[op]} }${vector ? `
fn apply_element(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(apply(a.x, b.x), apply(a.y, b.y), apply(a.z, b.z), apply(a.w, b.w));
}` : `
fn apply_element(a: f32, b: f32) -> f32 { return apply(a, b); }`}`;
}

// p.size counts elements of the bound array type (vec4s when vectorized).
export function alignedMapShader(op: UnaryOp, vector = false): string {
    const element = elementType(vector);
    return `
@group(0) @binding(0) var<storage, read> input_data: array<${element}>;
@group(0) @binding(1) var<storage, read_write> output_data: array<${element}>;
struct Params { size: u32 }
@group(0) @binding(2) var<uniform> p: Params;
${unaryFunctions(op, vector)}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = apply_element(input_data[gid]); }
}`;
}

export function inPlaceAlignedMapShader(op: UnaryOp, vector = false): string {
    return `
@group(0) @binding(0) var<storage, read_write> data: array<${elementType(vector)}>;
struct Params { size: u32 }
@group(0) @binding(1) var<uniform> p: Params;
${unaryFunctions(op, vector)}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { data[gid] = apply_element(data[gid]); }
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

export function alignedZipShader(op: BinaryOp, vector = false): string {
    const element = elementType(vector);
    return `
@group(0) @binding(0) var<storage, read> a_data: array<${element}>;
@group(0) @binding(1) var<storage, read> b_data: array<${element}>;
@group(0) @binding(2) var<storage, read_write> output_data: array<${element}>;
struct Params { size: u32 }
@group(0) @binding(3) var<uniform> p: Params;
${binaryFunctions(op, vector)}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = apply_element(a_data[gid], b_data[gid]); }
}`;
}

export type InPlaceZipAlias = 'left' | 'right' | 'both';

export function inPlaceAlignedZipShader(op: BinaryOp, alias: InPlaceZipAlias, vector = false): string {
    const element = elementType(vector);
    if (alias === 'both') {
        return `
@group(0) @binding(0) var<storage, read_write> data: array<${element}>;
struct Params { size: u32 }
@group(0) @binding(1) var<uniform> p: Params;
${binaryFunctions(op, vector)}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) {
        let v = data[gid];
        data[gid] = apply_element(v, v);
    }
}`;
    }
    const call = alias === 'left'
        ? 'apply_element(output_data[gid], other_data[gid])'
        : 'apply_element(other_data[gid], output_data[gid])';
    return `
@group(0) @binding(0) var<storage, read_write> output_data: array<${element}>;
@group(0) @binding(1) var<storage, read> other_data: array<${element}>;
struct Params { size: u32 }
@group(0) @binding(2) var<uniform> p: Params;
${binaryFunctions(op, vector)}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid < p.size) { output_data[gid] = ${call}; }
}`;
}

// [rows, cols] (op) [cols]: x walks columns (vec4s when vectorized), y walks
// rows. `row` names the broadcast operand. With `inPlace` the output aliases
// the full-size operand and is bound once as read_write.
export const ROW_BROADCAST_COLUMNS = 64;
export const ROW_BROADCAST_ROWS = 4;

export function rowBroadcastZipShader(op: BinaryOp, row: 'a' | 'b', vector: boolean, inPlace: boolean): string {
    const element = elementType(vector);
    const bindings = inPlace
        ? `@group(0) @binding(0) var<storage, read_write> output_data: array<${element}>;
@group(0) @binding(1) var<storage, read> row_data: array<${element}>;
@group(0) @binding(2) var<uniform> p: Params;`
        : `@group(0) @binding(0) var<storage, read> full_data: array<${element}>;
@group(0) @binding(1) var<storage, read> row_data: array<${element}>;
@group(0) @binding(2) var<storage, read_write> output_data: array<${element}>;
@group(0) @binding(3) var<uniform> p: Params;`;
    const full = inPlace ? 'output_data[index]' : 'full_data[index]';
    const broadcast = vector ? 'row_data[col]' : 'row_data[col * p.row_stride]';
    const call = row === 'b' ? `apply_element(${full}, ${broadcast})` : `apply_element(${broadcast}, ${full})`;
    return `
struct Params { rows: u32, cols: u32, row_stride: u32 }
${bindings}
${binaryFunctions(op, vector)}
@compute @workgroup_size(${ROW_BROADCAST_COLUMNS}, ${ROW_BROADCAST_ROWS})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let col = gid.x;
    let r = gid.y;
    if (col >= p.cols || r >= p.rows) { return; }
    let index = r * p.cols + col;
    output_data[index] = ${call};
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
    index[dim] = 0u;
    let base = index_position(index, ${4 + MAX_DIMS * 3}u, rank);
    let dim_stride = params[${4 + MAX_DIMS * 3}u + dim];
    var value: f32 = ${identity};
    for (var j = tid; j < dim_size; j += ${WORKGROUP_SIZE}u) {
        value = apply(value, input_data[base + j * dim_stride]);
    }
    partial[tid] = value;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] = apply(partial[tid], partial[tid + stride]); }
        workgroupBarrier();
    }
    if (tid == 0u) {
        output_data[index_position(index, ${4 + MAX_DIMS}u, rank)] = partial[0];
    }
}`;
}

export const REDUCE_CHUNK_ROWS = 32;

// Contiguous [outer, dim, inner] sums. dims: (outer, dim_size, inner, chunk_rows). x walks inner
// columns, y walks dim chunks, z walks outer; partials hold outer * chunks * inner floats.
export const REDUCE_SUM_PARTIAL_SHADER = `
struct ReduceParams { dims: vec4u, chunks: vec4u }
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial_data: array<f32>;
@group(0) @binding(2) var<uniform> p: ReduceParams;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
    let dim_size = p.dims.y;
    let inner = p.dims.z;
    let col = wid.x * ${WORKGROUP_SIZE}u + tid;
    if (col >= inner) { return; }
    let first = wid.y * p.dims.w;
    let last = min(dim_size, first + p.dims.w);
    var sum = 0.0;
    for (var j = first; j < last; j++) {
        sum += input_data[(wid.z * dim_size + j) * inner + col];
    }
    partial_data[(wid.z * p.chunks.x + wid.y) * inner + col] = sum;
}`;

export const REDUCE_SUM_FINALIZE_SHADER = `
struct ReduceParams { dims: vec4u, chunks: vec4u }
@group(0) @binding(0) var<storage, read> partial_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> p: ReduceParams;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
    let inner = p.dims.z;
    let col = wid.x * ${WORKGROUP_SIZE}u + tid;
    if (col >= inner) { return; }
    let chunks = p.chunks.x;
    var sum = 0.0;
    for (var c = 0u; c < chunks; c++) {
        sum += partial_data[(wid.y * chunks + c) * inner + col];
    }
    output_data[wid.y * inner + col] = sum;
}`;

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

// Running (max, sum of exp(x - max)) pairs, merged across the workgroup in a single tree pass.
const SOFTMAX_ONLINE = `
var<workgroup> partial_max: array<f32, ${WORKGROUP_SIZE}>;
var<workgroup> partial_sum: array<f32, ${WORKGROUP_SIZE}>;
fn online_merge(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let m = max(a.x, b.x);
    return vec2<f32>(m, a.y * exp(a.x - m) + b.y * exp(b.x - m));
}
fn online_push(state: vec2<f32>, x: f32) -> vec2<f32> {
    if (x > state.x) { return vec2<f32>(x, state.y * exp(state.x - x) + 1.0); }
    return vec2<f32>(state.x, state.y + exp(x - state.x));
}
fn online_push4(state: vec2<f32>, x: vec4<f32>) -> vec2<f32> {
    let m = max(max(x.x, x.y), max(x.z, x.w));
    let e = exp(x - vec4<f32>(m));
    return online_merge(state, vec2<f32>(m, e.x + e.y + e.z + e.w));
}
fn online_reduce(tid: u32, state: vec2<f32>) -> vec2<f32> {
    partial_max[tid] = state.x;
    partial_sum[tid] = state.y;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            let merged = online_merge(vec2<f32>(partial_max[tid], partial_sum[tid]),
                vec2<f32>(partial_max[tid + stride], partial_sum[tid + stride]));
            partial_max[tid] = merged.x;
            partial_sum[tid] = merged.y;
        }
        workgroupBarrier();
    }
    return vec2<f32>(partial_max[0], partial_sum[0]);
}
`;

function softmaxWrite(logarithmic: boolean, x: string): string {
    return logarithmic ? `${x} - (stats.x + log(stats.y))` : `exp(${x} - stats.x) / stats.y`;
}

export function softmaxShader(logarithmic: boolean): string {
    return `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;
${SOFTMAX_HELPERS}
${SOFTMAX_ONLINE}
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

    var state = vec2<f32>(-3.402823466e+38, 0.0);
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        state = online_push(state, input_data[input_base + col * input_stride]);
    }
    let stats = online_reduce(tid, state);
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        let x = input_data[input_base + col * input_stride];
        output_data[out_base + col * out_stride] = ${softmaxWrite(logarithmic, 'x')};
    }
}`;
}

// Contiguous last-dim rows; cols counts vec4s when vectorized.
export function softmaxContiguousShader(logarithmic: boolean, vector: boolean): string {
    const element = vector ? 'vec4<f32>' : 'f32';
    return `
struct Params { rows: u32, cols: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<${element}>;
@group(0) @binding(1) var<storage, read_write> output_data: array<${element}>;
@group(0) @binding(2) var<uniform> p: Params;
${SOFTMAX_ONLINE}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= p.rows) { return; }
    let base = row * p.cols;
    var state = vec2<f32>(-3.402823466e+38, 0.0);
    for (var col = tid; col < p.cols; col += ${WORKGROUP_SIZE}u) {
        state = ${vector ? 'online_push4' : 'online_push'}(state, input_data[base + col]);
    }
    let stats = online_reduce(tid, state);
    for (var col = tid; col < p.cols; col += ${WORKGROUP_SIZE}u) {
        let x = input_data[base + col];
        output_data[base + col] = ${softmaxWrite(logarithmic, 'x')};
    }
}`;
}

const SOFTMAX_BACKWARD_SUM = `
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
fn workgroup_total(tid: u32, value: f32) -> f32 {
    partial[tid] = value;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    return partial[0];
}
`;

function softmaxBackwardTerms(logarithmic: boolean): { accumulate: string; write: string } {
    return logarithmic
        ? { accumulate: 'dy', write: 'dy - exp(y) * total' }
        : { accumulate: 'dy * y', write: 'y * (dy - total)' };
}

export function softmaxBackwardShader(logarithmic: boolean): string {
    const { accumulate, write } = softmaxBackwardTerms(logarithmic);
    return `
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> output_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input_data: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
${SOFTMAX_HELPERS}
${SOFTMAX_BACKWARD_SUM}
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
        let dy = grad_output_data[grad_output_base + col * grad_output_stride];
        let y = output_data[out_base + col * out_stride];
        local_sum += ${accumulate};
    }
    let total = workgroup_total(tid, local_sum);
    for (var col = tid; col < dim_size; col += ${WORKGROUP_SIZE}u) {
        let dy = grad_output_data[grad_output_base + col * grad_output_stride];
        let y = output_data[out_base + col * out_stride];
        grad_input_data[grad_input_base + col * grad_input_stride] = ${write};
    }
}`;
}

export function softmaxBackwardContiguousShader(logarithmic: boolean): string {
    const { accumulate, write } = softmaxBackwardTerms(logarithmic);
    return `
struct Params { rows: u32, cols: u32 }
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> output_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input_data: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
${SOFTMAX_BACKWARD_SUM}
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let row = wid.y * nwg.x + wid.x;
    if (row >= p.rows) { return; }
    let base = row * p.cols;
    var local_sum = 0.0;
    for (var col = tid; col < p.cols; col += ${WORKGROUP_SIZE}u) {
        let dy = grad_output_data[base + col];
        let y = output_data[base + col];
        local_sum += ${accumulate};
    }
    let total = workgroup_total(tid, local_sum);
    for (var col = tid; col < p.cols; col += ${WORKGROUP_SIZE}u) {
        let dy = grad_output_data[base + col];
        let y = output_data[base + col];
        grad_input_data[base + col] = ${write};
    }
}`;
}

// Each invocation rotates the pair (col, col + half) so both halves share one sin/cos fetch.
function ropeRotate(backward: boolean): string {
    return backward
        ? 'first = x0 * c + x1 * s; second = x1 * c - x0 * s;'
        : 'first = x0 * c - x1 * s; second = x1 * c + x0 * s;';
}

// params: (pairs, rank, half, offset, pair shape, out stride, input stride, sin stride, cos stride),
// where pair shape is the input shape with its last dim halved.
export function ropeShader(backward: boolean): string {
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
    let half = params[2];
    let offset = params[3];
    var index: array<u32, ${MAX_DIMS}>;
    to_index(gid, 4u, rank, &index);
    let col = index[rank - 1u];
    let position = index[rank - 2u] + offset;
    let out_pos = index_position(index, ${4 + MAX_DIMS}u, rank);
    let input_pos = index_position(index, ${4 + MAX_DIMS * 2}u, rank);
    let out_half = half * params[${4 + MAX_DIMS}u + rank - 1u];
    let input_half = half * params[${4 + MAX_DIMS * 2}u + rank - 1u];
    let x0 = input_data[input_pos];
    let x1 = input_data[input_pos + input_half];
    let s = sin_data[position * params[${4 + MAX_DIMS * 3}u] + col * params[${4 + MAX_DIMS * 3 + 1}u]];
    let c = cos_data[position * params[${4 + MAX_DIMS * 3 + 2}u] + col * params[${4 + MAX_DIMS * 3 + 3}u]];
    var first: f32;
    var second: f32;
    ${ropeRotate(backward)}
    output_data[out_pos] = first;
    output_data[out_pos + out_half] = second;
}`;
}

// Contiguous [rows, sequence, 2 * half] input and output. dims: (pairs, half, sequence, offset).
export function ropeContiguousShader(backward: boolean): string {
    return `
struct RopeParams { dims: vec4u, trig: vec4u }
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> sin_data: array<f32>;
@group(0) @binding(2) var<storage, read> cos_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<uniform> p: RopeParams;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p.dims.x) { return; }
    let half = p.dims.y;
    let col = gid % half;
    let row = gid / half;
    let position = row % p.dims.z + p.dims.w;
    let index = row * 2u * half + col;
    let x0 = input_data[index];
    let x1 = input_data[index + half];
    let s = sin_data[position * p.trig.x + col * p.trig.y];
    let c = cos_data[position * p.trig.z + col * p.trig.w];
    var first: f32;
    var second: f32;
    ${ropeRotate(backward)}
    output_data[index] = first;
    output_data[index + half] = second;
}`;
}

export const WRITE_TIME_SLICE_WORKGROUP = 64;

// x walks features (vec4s when vectorized), y walks time, z walks batch * heads.
// dims: (heads, features, offset, 0). base: (time base, batch-head base, 0, 0).
export function writeTimeSliceShader(vector: boolean): string {
    const element = vector ? 'vec4<f32>' : 'f32';
    const scale = vector ? ' / 4u' : '';
    return `
struct WriteTimeSliceParams {
    dims: vec4u,
    src_stride: vec4u,
    dst_stride: vec4u,
    base: vec4u,
}
@group(0) @binding(0) var<storage, read> src_data: array<${element}>;
@group(0) @binding(1) var<storage, read_write> dst_data: array<${element}>;
@group(0) @binding(2) var<uniform> p: WriteTimeSliceParams;
@compute @workgroup_size(${WRITE_TIME_SLICE_WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let feature = gid.x;
    if (feature >= p.dims.y) { return; }
    let time = p.base.x + gid.y;
    let bh = p.base.y + gid.z;
    let head = bh % p.dims.x;
    let batch = bh / p.dims.x;
    let s = p.src_stride;
    let d = p.dst_stride;
    let src_pos = (batch * s.x + head * s.y + time * s.z)${scale} + feature * ${vector ? '1u' : 's.w'};
    let dst_pos = (batch * d.x + head * d.y + (p.dims.z + time) * d.z)${scale} + feature * ${vector ? '1u' : 'd.w'};
    dst_data[dst_pos] = src_data[src_pos];
}`;
}

// FlashAttention-2 on 128-thread workgroups. One workgroup owns a query tile and
// streams key/value tiles through shared memory; the score matrix is never
// stored. Every tile configuration stays under the 16KB workgroup-memory baseline
// and gives each thread 8 scalar output accumulators.
const ATTENTION_THREADS = 128;

const ATTENTION_SENTINELS = `
const NEG: f32 = -3.402823466e+38;
const MASKED: f32 = -1.0e38;
`;

// dims: (batches, heads, query_len, kv_len). config: (scale bits, causal, offset, splits).
// decode: (keys per split, 0, 0, 0).
const ATTENTION_PARAMS = `
struct AttentionParams {
    dims: vec4u,
    config: vec4u,
    out_stride: vec4u,
    lse_stride: vec4u,
    query_stride: vec4u,
    key_stride: vec4u,
    value_stride: vec4u,
    decode: vec4u,
}
`;

// dims: (batches, heads, time, 0). config: (scale bits, causal, 0, 0).
const ATTENTION_BACKWARD_PARAMS = `
struct AttentionBackwardParams {
    dims: vec4u,
    config: vec4u,
    grad_query_stride: vec4u,
    grad_key_stride: vec4u,
    grad_value_stride: vec4u,
    grad_out_stride: vec4u,
    query_stride: vec4u,
    key_stride: vec4u,
    value_stride: vec4u,
    out_stride: vec4u,
    lse_stride: vec4u,
}
`;

interface AttentionTile { rows: number; columns: number; pitch: number }

// Forward: query rows, key columns, and the transposed-key pitch.
const FORWARD_TILES: Record<number, AttentionTile> = {
    32: { rows: 32, columns: 32, pitch: 36 },
    64: { rows: 16, columns: 32, pitch: 36 },
    128: { rows: 8, columns: 16, pitch: 20 },
};

// dQ keeps Q and dO resident, so its key tiles are narrower than the forward's.
// The odd pitch makes both row and column reads of the transposed tile conflict-free.
const BACKWARD_QUERY_TILES: Record<number, AttentionTile> = {
    32: { rows: 32, columns: 16, pitch: 17 },
    64: { rows: 16, columns: 16, pitch: 17 },
    128: { rows: 8, columns: 8, pitch: 9 },
};

// dK/dV keeps transposed K and V resident; rows is the streamed query tile.
const BACKWARD_KEY_TILES: Record<number, AttentionTile> = {
    32: { rows: 16, columns: 32, pitch: 33 },
    64: { rows: 8, columns: 16, pitch: 17 },
    128: { rows: 4, columns: 8, pitch: 9 },
};

export const ATTENTION_DECODE_KEYS_PER_SPLIT = 64;
export const ATTENTION_DECODE_MAX_SPLITS = 16;

function attentionTile(tiles: Record<number, AttentionTile>, headDim: number): AttentionTile {
    const tile = tiles[headDim];
    if (!tile) throw new Error(`WebGPU attention supports head dimensions 32, 64, and 128, received ${headDim}`);
    return tile;
}

export function attentionForwardRows(headDim: number): number {
    return attentionTile(FORWARD_TILES, headDim).rows;
}

export function attentionBackwardQueryRows(headDim: number): number {
    return attentionTile(BACKWARD_QUERY_TILES, headDim).rows;
}

export function attentionBackwardKeyColumns(headDim: number): number {
    return attentionTile(BACKWARD_KEY_TILES, headDim).columns;
}

function unroll(count: number, body: (i: number) => string, separator = '\n'): string {
    return Array.from({ length: count }, (_, i) => body(i)).join(separator);
}

function position4(stride: string, time: string, feature: string): string {
    return `batch * p.${stride}.x + head * p.${stride}.y + (${time}) * p.${stride}.z + (${feature}) * p.${stride}.w`;
}

function loadRows(dst: string, src: string, stride: string, rows: number, headDim: number, start: string, limit: string): string {
    return `
    for (var load_index = tid; load_index < ${rows * headDim}u; load_index += ${ATTENTION_THREADS}u) {
        let load_time = ${start} + load_index / ${headDim}u;
        var load_value = 0.0;
        if (load_time < ${limit}) { load_value = ${src}[${position4(stride, 'load_time', `load_index % ${headDim}u`)}]; }
        ${dst}[load_index] = load_value;
    }`;
}

// dst[feature * pitch + column]. Global reads stay contiguous along the head dimension.
function loadTransposed(dst: string, src: string, stride: string, columns: number, pitch: number,
    headDim: number, start: string, limit: string): string {
    return `
    for (var load_index = tid; load_index < ${columns * headDim}u; load_index += ${ATTENTION_THREADS}u) {
        let load_column = load_index / ${headDim}u;
        let load_feature = load_index % ${headDim}u;
        let load_time = ${start} + load_column;
        var load_value = 0.0;
        if (load_time < ${limit}) { load_value = ${src}[${position4(stride, 'load_time', 'load_feature')}]; }
        ${dst}[load_feature * ${pitch}u + load_column] = load_value;
    }`;
}

const ATTENTION_ENTRY = `
@compute @workgroup_size(${ATTENTION_THREADS})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let wg = wid.y * nwg.x + wid.x;`;

export function attentionShader(headDim: number): string {
    const { rows, columns, pitch } = attentionTile(FORWARD_TILES, headDim);
    const outputs = (rows * headDim) / ATTENTION_THREADS;
    const outputStep = ATTENTION_THREADS / headDim;
    const scoreCount = (rows * columns) / ATTENTION_THREADS;
    const scoreStep = ATTENTION_THREADS / columns;
    const rowThreads = ATTENTION_THREADS / rows;
    const rowColumns = columns / rowThreads;
    return `
${ATTENTION_PARAMS}
${ATTENTION_SENTINELS}
@group(0) @binding(0) var<storage, read> query_data: array<f32>;
@group(0) @binding(1) var<storage, read> key_data: array<f32>;
@group(0) @binding(2) var<storage, read> value_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> lse_data: array<f32>;
@group(0) @binding(5) var<uniform> p: AttentionParams;
var<workgroup> query_tile: array<f32, ${rows * headDim}>;
var<workgroup> scores: array<f32, ${rows * columns}>;
var<workgroup> pack: array<f32, ${headDim * pitch}>;
var<workgroup> row_maximum: array<f32, ${rows}>;
var<workgroup> row_sum: array<f32, ${rows}>;
var<workgroup> row_rescale: array<f32, ${rows}>;
var<workgroup> row_partial: array<f32, ${ATTENTION_THREADS}>;
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let query_len = p.dims.z;
    let kv_len = p.dims.w;
    let scale = bitcast<f32>(p.config.x);
    let causal = p.config.y != 0u;
    let offset = p.config.z;
    let query_tiles = (query_len + ${rows - 1}u) / ${rows}u;
    if (wg >= p.dims.x * heads * query_tiles) { return; }
    let query_start = (wg % query_tiles) * ${rows}u;
    let head = (wg / query_tiles) % heads;
    let batch = wg / (query_tiles * heads);
    let query_last = query_start + ${rows - 1}u;
    ${loadRows('query_tile', 'query_data', 'query_stride', rows, headDim, 'query_start', 'query_len')}
    if (tid < ${rows}u) {
        row_maximum[tid] = NEG;
        row_sum[tid] = 0.0;
    }
    let feature = tid % ${headDim}u;
    let out_row = tid / ${headDim}u;
    let score_column = tid % ${columns}u;
    let score_row = tid / ${columns}u;
    let softmax_row = tid / ${rowThreads}u;
    let softmax_lane = tid % ${rowThreads}u;
    let softmax_base = softmax_row * ${columns}u + softmax_lane;
    ${unroll(outputs, i => `var acc${i} = 0.0;`, '\n    ')}
    workgroupBarrier();

    for (var key_start = 0u; key_start < kv_len; key_start += ${columns}u) {
        if (causal && key_start > query_last + offset) { break; }
        ${loadTransposed('pack', 'key_data', 'key_stride', columns, pitch, headDim, 'key_start', 'kv_len')}
        workgroupBarrier();

        ${unroll(scoreCount, i => `var dot${i} = 0.0;`, '\n        ')}
        for (var f = 0u; f < ${headDim}u; f++) {
            let right = pack[f * ${pitch}u + score_column];
            ${unroll(scoreCount, i => `dot${i} += query_tile[(score_row + ${i * scoreStep}u) * ${headDim}u + f] * right;`, '\n            ')}
        }
        let key_time = key_start + score_column;
        ${unroll(scoreCount, i => `{
            let row = score_row + ${i * scoreStep}u;
            let query_time = query_start + row;
            var score = dot${i} * scale;
            if (query_time >= query_len || key_time >= kv_len || (causal && key_time > query_time + offset)) { score = NEG; }
            scores[row * ${columns}u + score_column] = score;
        }`, '\n        ')}
        workgroupBarrier();

        var local_maximum = NEG;
        for (var j = 0u; j < ${rowColumns}u; j++) {
            local_maximum = max(local_maximum, scores[softmax_base + j * ${rowThreads}u]);
        }
        row_partial[tid] = local_maximum;
        workgroupBarrier();
        var tile_maximum = NEG;
        for (var lane = 0u; lane < ${rowThreads}u; lane++) {
            tile_maximum = max(tile_maximum, row_partial[softmax_row * ${rowThreads}u + lane]);
        }
        let previous = row_maximum[softmax_row];
        let next = max(previous, tile_maximum);
        var local_sum = 0.0;
        for (var j = 0u; j < ${rowColumns}u; j++) {
            let index = softmax_base + j * ${rowThreads}u;
            let score = scores[index];
            let probability = select(0.0, exp(score - next), score > MASKED);
            scores[index] = probability;
            local_sum += probability;
        }
        workgroupBarrier();
        row_partial[tid] = local_sum;
        workgroupBarrier();
        if (softmax_lane == 0u) {
            var tile_sum = 0.0;
            for (var lane = 0u; lane < ${rowThreads}u; lane++) {
                tile_sum += row_partial[softmax_row * ${rowThreads}u + lane];
            }
            let rescale = select(exp(previous - next), 0.0, previous <= MASKED);
            row_maximum[softmax_row] = next;
            row_rescale[softmax_row] = rescale;
            row_sum[softmax_row] = row_sum[softmax_row] * rescale + tile_sum;
        }
        // The transposed key in pack is consumed; reuse it as row-major V.
        ${loadRows('pack', 'value_data', 'value_stride', columns, headDim, 'key_start', 'kv_len')}
        workgroupBarrier();

        ${unroll(outputs, i => `acc${i} *= row_rescale[out_row + ${i * outputStep}u];`, '\n        ')}
        for (var key = 0u; key < ${columns}u; key++) {
            let v = pack[key * ${headDim}u + feature];
            ${unroll(outputs, i => `acc${i} += scores[(out_row + ${i * outputStep}u) * ${columns}u + key] * v;`, '\n            ')}
        }
        workgroupBarrier();
    }

    ${unroll(outputs, i => `{
        let row = out_row + ${i * outputStep}u;
        let query_time = query_start + row;
        if (query_time < query_len) {
            let denominator = row_sum[row];
            output_data[${position4('out_stride', 'query_time', 'feature')}] =
                select(acc${i} / denominator, 0.0, denominator == 0.0);
        }
    }`, '\n    ')}
    if (tid < ${rows}u) {
        let query_time = query_start + tid;
        if (query_time < query_len) {
            lse_data[batch * p.lse_stride.x + head * p.lse_stride.y + query_time * p.lse_stride.z] =
                row_maximum[tid] + log(row_sum[tid]);
        }
    }
}`;
}

// Single-query FlashDecoding. Each workgroup owns one (batch, head, split) slice of
// the key prefix and walks it 32 keys at a time: four threads per key for Q·K,
// then every thread owns one feature of a key group for P·V. With one split the
// result is final; otherwise (unnormalized output, max, sum) go to scratch.
export function attentionDecodeShader(headDim: number, split: boolean): string {
    attentionTile(FORWARD_TILES, headDim);
    const groups = ATTENTION_THREADS / headDim;
    const keysPerGroup = 32 / groups;
    const outputs = split
        ? `@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<uniform> p: AttentionParams;`
        : `@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> lse_data: array<f32>;
@group(0) @binding(5) var<uniform> p: AttentionParams;`;
    const write = split
        ? `
        let slot = (bh * splits + split) * ${headDim + 2}u;
        scratch[slot + tid] = total;
        if (tid == 0u) {
            scratch[slot + ${headDim}u] = maximum;
            scratch[slot + ${headDim + 1}u] = denominator;
        }`
        : `
        output_data[${position4('out_stride', '0u', 'tid')}] = select(total / denominator, 0.0, denominator == 0.0);
        if (tid == 0u) {
            lse_data[batch * p.lse_stride.x + head * p.lse_stride.y] = maximum + log(denominator);
        }`;
    return `
${ATTENTION_PARAMS}
${ATTENTION_SENTINELS}
@group(0) @binding(0) var<storage, read> query_data: array<f32>;
@group(0) @binding(1) var<storage, read> key_data: array<f32>;
@group(0) @binding(2) var<storage, read> value_data: array<f32>;
${outputs}
var<workgroup> query_vector: array<f32, ${headDim}>;
var<workgroup> partial: array<f32, ${ATTENTION_THREADS}>;
var<workgroup> block_scores: array<f32, 32>;
var<workgroup> block_probabilities: array<f32, 32>;
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let kv_len = p.dims.w;
    let scale = bitcast<f32>(p.config.x);
    let splits = p.config.w;
    let chunk = p.decode.x;
    if (wg >= p.dims.x * heads * splits) { return; }
    let split = wg % splits;
    let bh = wg / splits;
    let head = bh % heads;
    let batch = bh / heads;
    let start = split * chunk;
    let end = min(kv_len, start + chunk);
    for (var f = tid; f < ${headDim}u; f += ${ATTENTION_THREADS}u) {
        query_vector[f] = query_data[${position4('query_stride', '0u', 'f')}];
    }
    workgroupBarrier();

    let key_row = tid / 4u;
    let key_lane = tid % 4u;
    let feature = tid % ${headDim}u;
    let group = tid / ${headDim}u;
    var maximum = NEG;
    var denominator = 0.0;
    var acc = 0.0;
    for (var block = start; block < end; block += 32u) {
        let key_time = block + key_row;
        var key_dot = 0.0;
        if (key_time < end) {
            for (var f = key_lane; f < ${headDim}u; f += 4u) {
                key_dot += query_vector[f] * key_data[${position4('key_stride', 'key_time', 'f')}];
            }
        }
        partial[tid] = key_dot;
        workgroupBarrier();
        if (tid < 32u) {
            let lane = tid * 4u;
            let score = (partial[lane] + partial[lane + 1u]) + (partial[lane + 2u] + partial[lane + 3u]);
            block_scores[tid] = select(NEG, score * scale, block + tid < end);
        }
        workgroupBarrier();
        var tile_maximum = NEG;
        for (var key = 0u; key < 32u; key++) { tile_maximum = max(tile_maximum, block_scores[key]); }
        let next = max(maximum, tile_maximum);
        let rescale = select(exp(maximum - next), 0.0, maximum <= MASKED);
        if (tid < 32u) {
            let score = block_scores[tid];
            block_probabilities[tid] = select(0.0, exp(score - next), score > MASKED);
        }
        workgroupBarrier();
        var tile_sum = 0.0;
        for (var key = 0u; key < 32u; key++) { tile_sum += block_probabilities[key]; }
        denominator = denominator * rescale + tile_sum;
        acc *= rescale;
        for (var j = 0u; j < ${keysPerGroup}u; j++) {
            let key = group * ${keysPerGroup}u + j;
            let value_time = block + key;
            if (value_time < end) {
                acc += block_probabilities[key] * value_data[${position4('value_stride', 'value_time', 'feature')}];
            }
        }
        maximum = next;
    }
    partial[tid] = acc;
    workgroupBarrier();
    if (tid < ${headDim}u) {
        var total = 0.0;
        ${unroll(groups, g => `total += partial[${g * headDim}u + tid];`, '\n        ')}
        ${write}
    }
}`;
}

export function attentionDecodeCombineShader(headDim: number): string {
    return `
${ATTENTION_PARAMS}
${ATTENTION_SENTINELS}
@group(0) @binding(0) var<storage, read> scratch: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> lse_data: array<f32>;
@group(0) @binding(3) var<uniform> p: AttentionParams;
fn split_weight(slot: u32, maximum: f32) -> f32 {
    let split_maximum = scratch[slot + ${headDim}u];
    return select(exp(split_maximum - maximum), 0.0, split_maximum <= MASKED);
}
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let splits = p.config.w;
    if (wg >= p.dims.x * heads) { return; }
    let head = wg % heads;
    let batch = wg / heads;
    let base = wg * splits * ${headDim + 2}u;
    var maximum = NEG;
    for (var s = 0u; s < splits; s++) {
        maximum = max(maximum, scratch[base + s * ${headDim + 2}u + ${headDim}u]);
    }
    var denominator = 0.0;
    for (var s = 0u; s < splits; s++) {
        let slot = base + s * ${headDim + 2}u;
        denominator += scratch[slot + ${headDim + 1}u] * split_weight(slot, maximum);
    }
    for (var f = tid; f < ${headDim}u; f += ${ATTENTION_THREADS}u) {
        var total = 0.0;
        for (var s = 0u; s < splits; s++) {
            let slot = base + s * ${headDim + 2}u;
            total += scratch[slot + f] * split_weight(slot, maximum);
        }
        output_data[${position4('out_stride', '0u', 'f')}] = select(total / denominator, 0.0, denominator == 0.0);
    }
    if (tid == 0u) {
        lse_data[batch * p.lse_stride.x + head * p.lse_stride.y] = maximum + log(denominator);
    }
}`;
}

// D_i = sum(O_i * dO_i), 32 threads per row and four rows per workgroup.
export function attentionDeltaShader(headDim: number): string {
    return `
${ATTENTION_BACKWARD_PARAMS}
@group(0) @binding(0) var<storage, read> output_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_out_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> delta_data: array<f32>;
@group(0) @binding(3) var<uniform> p: AttentionBackwardParams;
var<workgroup> partial: array<f32, ${ATTENTION_THREADS}>;
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let time = p.dims.z;
    let rows = p.dims.x * heads * time;
    if (wg * 4u >= rows) { return; }
    let row = wg * 4u + tid / 32u;
    let lane = tid % 32u;
    var sum = 0.0;
    if (row < rows) {
        let token = row % time;
        let head = (row / time) % heads;
        let batch = row / (time * heads);
        for (var f = lane; f < ${headDim}u; f += 32u) {
            sum += output_data[${position4('out_stride', 'token', 'f')}]
                * grad_out_data[${position4('grad_out_stride', 'token', 'f')}];
        }
    }
    partial[tid] = sum;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
    }
    if (lane == 0u && row < rows) { delta_data[row] = partial[tid]; }
}`;
}

// Score ownership for the backward kernels: thread tid owns column tid % columns of
// rows tid / columns + i * (128 / columns). Tiles smaller than 128 scores leave
// the upper threads idle, so rows are clamped for shared reads and guarded for writes.
function scoreOwnership(rows: number, columns: number) {
    const count = Math.max(1, (rows * columns) / ATTENTION_THREADS);
    const step = ATTENTION_THREADS / columns;
    return {
        count,
        declare: unroll(count, i => `let score_row${i} = score_row + ${i * step}u;
    let read_row${i} = min(score_row${i}, ${rows - 1}u);`, '\n    '),
    };
}

export function attentionBackwardQueryShader(headDim: number): string {
    const { rows, columns, pitch } = attentionTile(BACKWARD_QUERY_TILES, headDim);
    const outputs = (rows * headDim) / ATTENTION_THREADS;
    const outputStep = ATTENTION_THREADS / headDim;
    const scores = scoreOwnership(rows, columns);
    return `
${ATTENTION_BACKWARD_PARAMS}
@group(0) @binding(0) var<storage, read_write> grad_query_data: array<f32>;
@group(0) @binding(1) var<storage, read> grad_out_data: array<f32>;
@group(0) @binding(2) var<storage, read> query_data: array<f32>;
@group(0) @binding(3) var<storage, read> key_data: array<f32>;
@group(0) @binding(4) var<storage, read> value_data: array<f32>;
@group(0) @binding(5) var<storage, read> lse_data: array<f32>;
@group(0) @binding(6) var<storage, read> delta_data: array<f32>;
@group(0) @binding(7) var<uniform> p: AttentionBackwardParams;
var<workgroup> query_tile: array<f32, ${rows * headDim}>;
var<workgroup> grad_out_tile: array<f32, ${rows * headDim}>;
var<workgroup> scores: array<f32, ${rows * columns}>;
var<workgroup> pack: array<f32, ${headDim * pitch}>;
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let time = p.dims.z;
    let scale = bitcast<f32>(p.config.x);
    let causal = p.config.y != 0u;
    let query_tiles = (time + ${rows - 1}u) / ${rows}u;
    if (wg >= p.dims.x * heads * query_tiles) { return; }
    let query_start = (wg % query_tiles) * ${rows}u;
    let head = (wg / query_tiles) % heads;
    let batch = wg / (query_tiles * heads);
    let query_last = query_start + ${rows - 1}u;
    ${loadRows('query_tile', 'query_data', 'query_stride', rows, headDim, 'query_start', 'time')}
    ${loadRows('grad_out_tile', 'grad_out_data', 'grad_out_stride', rows, headDim, 'query_start', 'time')}
    let feature = tid % ${headDim}u;
    let out_row = tid / ${headDim}u;
    let score_column = tid % ${columns}u;
    let score_row = tid / ${columns}u;
    ${scores.declare}
    ${unroll(scores.count, i => `var row_lse${i} = 0.0;
    var row_delta${i} = 0.0;
    if (score_row${i} < ${rows}u && query_start + score_row${i} < time) {
        let query_time = query_start + score_row${i};
        row_lse${i} = lse_data[batch * p.lse_stride.x + head * p.lse_stride.y + query_time * p.lse_stride.z];
        row_delta${i} = delta_data[(batch * heads + head) * time + query_time];
    }`, '\n    ')}
    ${unroll(outputs, i => `var acc${i} = 0.0;`, '\n    ')}
    workgroupBarrier();

    for (var key_start = 0u; key_start < time; key_start += ${columns}u) {
        if (causal && key_start > query_last) { break; }
        ${loadTransposed('pack', 'value_data', 'value_stride', columns, pitch, headDim, 'key_start', 'time')}
        workgroupBarrier();
        ${unroll(scores.count, i => `var grad_dot${i} = 0.0;`, '\n        ')}
        for (var f = 0u; f < ${headDim}u; f++) {
            let right = pack[f * ${pitch}u + score_column];
            ${unroll(scores.count, i => `grad_dot${i} += grad_out_tile[read_row${i} * ${headDim}u + f] * right;`, '\n            ')}
        }
        workgroupBarrier();

        ${loadTransposed('pack', 'key_data', 'key_stride', columns, pitch, headDim, 'key_start', 'time')}
        workgroupBarrier();
        ${unroll(scores.count, i => `var dot${i} = 0.0;`, '\n        ')}
        for (var f = 0u; f < ${headDim}u; f++) {
            let right = pack[f * ${pitch}u + score_column];
            ${unroll(scores.count, i => `dot${i} += query_tile[read_row${i} * ${headDim}u + f] * right;`, '\n            ')}
        }
        let key_time = key_start + score_column;
        ${unroll(scores.count, i => `if (score_row${i} < ${rows}u) {
            let query_time = query_start + score_row${i};
            var grad_score = 0.0;
            if (query_time < time && key_time < time && (!causal || key_time <= query_time)) {
                grad_score = exp(scale * dot${i} - row_lse${i}) * (grad_dot${i} - row_delta${i});
            }
            scores[score_row${i} * ${columns}u + score_column] = grad_score;
        }`, '\n        ')}
        workgroupBarrier();

        // dQ += dS @ K, reading K straight out of its transposed tile.
        for (var key = 0u; key < ${columns}u; key++) {
            let k_value = pack[feature * ${pitch}u + key];
            ${unroll(outputs, i => `acc${i} += scores[(out_row + ${i * outputStep}u) * ${columns}u + key] * k_value;`, '\n            ')}
        }
        workgroupBarrier();
    }

    ${unroll(outputs, i => `{
        let query_time = query_start + out_row + ${i * outputStep}u;
        if (query_time < time) {
            grad_query_data[${position4('grad_query_stride', 'query_time', 'feature')}] = scale * acc${i};
        }
    }`, '\n    ')}
}`;
}

export function attentionBackwardKeyValueShader(headDim: number): string {
    const { rows, columns, pitch } = attentionTile(BACKWARD_KEY_TILES, headDim);
    const keys = (columns * headDim) / ATTENTION_THREADS;
    const keyStep = ATTENTION_THREADS / headDim;
    const scores = scoreOwnership(rows, columns);
    return `
${ATTENTION_BACKWARD_PARAMS}
@group(0) @binding(0) var<storage, read_write> grad_key_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad_value_data: array<f32>;
@group(0) @binding(2) var<storage, read> grad_out_data: array<f32>;
@group(0) @binding(3) var<storage, read> query_data: array<f32>;
@group(0) @binding(4) var<storage, read> key_data: array<f32>;
@group(0) @binding(5) var<storage, read> value_data: array<f32>;
@group(0) @binding(6) var<storage, read> lse_data: array<f32>;
@group(0) @binding(7) var<storage, read> delta_data: array<f32>;
@group(0) @binding(8) var<uniform> p: AttentionBackwardParams;
var<workgroup> key_tile: array<f32, ${headDim * pitch}>;
var<workgroup> value_tile: array<f32, ${headDim * pitch}>;
var<workgroup> query_tile: array<f32, ${rows * headDim}>;
var<workgroup> grad_out_tile: array<f32, ${rows * headDim}>;
var<workgroup> scores: array<f32, ${rows * columns}>;
${ATTENTION_ENTRY}
    let heads = p.dims.y;
    let time = p.dims.z;
    let scale = bitcast<f32>(p.config.x);
    let causal = p.config.y != 0u;
    let key_tiles = (time + ${columns - 1}u) / ${columns}u;
    if (wg >= p.dims.x * heads * key_tiles) { return; }
    let key_start = (wg % key_tiles) * ${columns}u;
    let head = (wg / key_tiles) % heads;
    let batch = wg / (key_tiles * heads);
    ${loadTransposed('key_tile', 'key_data', 'key_stride', columns, pitch, headDim, 'key_start', 'time')}
    ${loadTransposed('value_tile', 'value_data', 'value_stride', columns, pitch, headDim, 'key_start', 'time')}
    let feature = tid % ${headDim}u;
    let key_group = tid / ${headDim}u;
    let score_column = tid % ${columns}u;
    let score_row = tid / ${columns}u;
    let key_time = key_start + score_column;
    ${scores.declare}
    ${unroll(keys, j => `var grad_key${j} = 0.0;
    var grad_value${j} = 0.0;`, '\n    ')}
    workgroupBarrier();

    let first_query = select(0u, (key_start / ${rows}u) * ${rows}u, causal);
    for (var query_start = first_query; query_start < time; query_start += ${rows}u) {
        ${loadRows('query_tile', 'query_data', 'query_stride', rows, headDim, 'query_start', 'time')}
        ${loadRows('grad_out_tile', 'grad_out_data', 'grad_out_stride', rows, headDim, 'query_start', 'time')}
        workgroupBarrier();

        ${unroll(scores.count, i => `var dot${i} = 0.0;
        var grad_dot${i} = 0.0;`, '\n        ')}
        for (var f = 0u; f < ${headDim}u; f++) {
            let k_value = key_tile[f * ${pitch}u + score_column];
            let v_value = value_tile[f * ${pitch}u + score_column];
            ${unroll(scores.count, i => `dot${i} += query_tile[read_row${i} * ${headDim}u + f] * k_value;
            grad_dot${i} += grad_out_tile[read_row${i} * ${headDim}u + f] * v_value;`, '\n            ')}
        }
        ${unroll(scores.count, i => `var probability${i} = 0.0;
        var grad_score${i} = 0.0;
        {
            let query_time = query_start + score_row${i};
            if (score_row${i} < ${rows}u && query_time < time && key_time < time && (!causal || key_time <= query_time)) {
                let row_lse = lse_data[batch * p.lse_stride.x + head * p.lse_stride.y + query_time * p.lse_stride.z];
                let row_delta = delta_data[(batch * heads + head) * time + query_time];
                probability${i} = exp(scale * dot${i} - row_lse);
                grad_score${i} = probability${i} * (grad_dot${i} - row_delta);
            }
            if (score_row${i} < ${rows}u) { scores[score_row${i} * ${columns}u + score_column] = probability${i}; }
        }`, '\n        ')}
        workgroupBarrier();

        let live = min(${rows}u, time - query_start);
        for (var row = 0u; row < live; row++) {
            let sample = grad_out_tile[row * ${headDim}u + feature];
            ${unroll(keys, j => `grad_value${j} += scores[row * ${columns}u + key_group + ${j * keyStep}u] * sample;`, '\n            ')}
        }
        workgroupBarrier();
        ${unroll(scores.count, i => `if (score_row${i} < ${rows}u) { scores[score_row${i} * ${columns}u + score_column] = grad_score${i}; }`, '\n        ')}
        workgroupBarrier();
        for (var row = 0u; row < live; row++) {
            let sample = query_tile[row * ${headDim}u + feature];
            ${unroll(keys, j => `grad_key${j} += scores[row * ${columns}u + key_group + ${j * keyStep}u] * sample;`, '\n            ')}
        }
        workgroupBarrier();
    }

    ${unroll(keys, j => `{
        let owned_time = key_start + key_group + ${j * keyStep}u;
        if (owned_time < time) {
            grad_key_data[${position4('grad_key_stride', 'owned_time', 'feature')}] = scale * grad_key${j};
            grad_value_data[${position4('grad_value_stride', 'owned_time', 'feature')}] = grad_value${j};
        }
    }`, '\n    ')}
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

export const EMBEDDING_COLUMNS = 64;

// x walks features (vec4s when vectorized), y walks rows. features counts vec4s when vectorized.
export function embeddingContiguousShader(vector: boolean): string {
    const element = elementType(vector);
    return `
@group(0) @binding(0) var<storage, read> indicies_data: array<f32>;
@group(0) @binding(1) var<storage, read> table_data: array<${element}>;
@group(0) @binding(2) var<storage, read_write> output_data: array<${element}>;
struct Params { rows: u32, features: u32 }
@group(0) @binding(3) var<uniform> p: Params;
@compute @workgroup_size(${EMBEDDING_COLUMNS})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let col = gid.x;
    let row = gid.y;
    if (col >= p.features || row >= p.rows) { return; }
    let token = u32(i32(indicies_data[row]));
    output_data[row * p.features + col] = table_data[token * p.features + col];
}`;
}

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
    workgroupBarrier();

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

// Contiguous rows of at most LAYERNORM_CACHED_FEATURES: every thread keeps its
// columns tid + 256 * i in registers so each row is read from global memory once.
export const LAYERNORM_CACHED_ITEMS = 8;
export const LAYERNORM_CACHED_FEATURES = WORKGROUP_SIZE * LAYERNORM_CACHED_ITEMS;

// dims: (rows, features, epsilon bits, 0). strides: (gamma, beta, mean, inv_std).
const LAYERNORM_CONTIGUOUS_PARAMS = `
struct LayernormParams {
    dims: vec4u,
    strides: vec4u,
}
`;

function workgroupSum(target: string, value: string, scratch = 'partial'): string {
    return `
    ${scratch}[tid] = ${value};
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { ${scratch}[tid] += ${scratch}[tid + stride]; }
        workgroupBarrier();
    }
    let ${target} = ${scratch}[0];
    workgroupBarrier();`;
}

const LAYERNORM_ROW = `
    let row = wid.y * nwg.x + wid.x;
    if (row >= p.dims.x) { return; }
    let features = p.dims.y;
    let base = row * features;`;

export const LAYERNORM_CONTIGUOUS_SHADER = `
${LAYERNORM_CONTIGUOUS_PARAMS}
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> gamma_data: array<f32>;
@group(0) @binding(2) var<storage, read> beta_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> mean_data: array<f32>;
@group(0) @binding(5) var<storage, read_write> inv_std_data: array<f32>;
@group(0) @binding(6) var<uniform> p: LayernormParams;
var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    ${LAYERNORM_ROW}
    ${unroll(LAYERNORM_CACHED_ITEMS, i => `let col${i} = tid + ${i * WORKGROUP_SIZE}u;
    var x${i} = 0.0;
    if (col${i} < features) { x${i} = input_data[base + col${i}]; }`, '\n    ')}
    ${workgroupSum('total', unroll(LAYERNORM_CACHED_ITEMS, i => `x${i}`, ' + '))}
    let row_mean = total / f32(features);
    var local_variance = 0.0;
    ${unroll(LAYERNORM_CACHED_ITEMS, i => `if (col${i} < features) { let centered = x${i} - row_mean; local_variance += centered * centered; }`, '\n    ')}
    ${workgroupSum('variance', 'local_variance')}
    let row_inv_std = inverseSqrt(variance / f32(features) + bitcast<f32>(p.dims.z));
    ${unroll(LAYERNORM_CACHED_ITEMS, i => `if (col${i} < features) {
        output_data[base + col${i}] = gamma_data[col${i} * p.strides.x] * (x${i} - row_mean) * row_inv_std
            + beta_data[col${i} * p.strides.y];
    }`, '\n    ')}
    if (tid == 0u) {
        mean_data[row * p.strides.z] = row_mean;
        inv_std_data[row * p.strides.w] = row_inv_std;
    }
}`;

// strides: (gamma, 0, mean, inv_std).
export const LAYERNORM_BACKWARD_INPUT_CONTIGUOUS_SHADER = `
${LAYERNORM_CONTIGUOUS_PARAMS}
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> gamma_data: array<f32>;
@group(0) @binding(3) var<storage, read> mean_data: array<f32>;
@group(0) @binding(4) var<storage, read> inv_std_data: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_input_data: array<f32>;
@group(0) @binding(6) var<uniform> p: LayernormParams;
var<workgroup> partial_q: array<f32, ${WORKGROUP_SIZE}>;
var<workgroup> partial_q_x_hat: array<f32, ${WORKGROUP_SIZE}>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    ${LAYERNORM_ROW}
    let row_mean = mean_data[row * p.strides.z];
    let row_inv_std = inv_std_data[row * p.strides.w];
    var local_q = 0.0;
    var local_q_x_hat = 0.0;
    ${unroll(LAYERNORM_CACHED_ITEMS, i => `let col${i} = tid + ${i * WORKGROUP_SIZE}u;
    var x_hat${i} = 0.0;
    var q${i} = 0.0;
    if (col${i} < features) {
        x_hat${i} = (input_data[base + col${i}] - row_mean) * row_inv_std;
        q${i} = grad_output_data[base + col${i}] * gamma_data[col${i} * p.strides.x];
        local_q += q${i};
        local_q_x_hat += q${i} * x_hat${i};
    }`, '\n    ')}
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
    ${unroll(LAYERNORM_CACHED_ITEMS, i => `if (col${i} < features) {
        grad_input_data[base + col${i}] = row_inv_std * (q${i} - mean_q - x_hat${i} * mean_q_x_hat);
    }`, '\n    ')}
}`;

// Parameter gradients for contiguous inputs in two stages: each (column block,
// row chunk) workgroup sums its rows into scratch, then one pass sums the chunks.
export const LAYERNORM_PARAMS_CHUNK_ROWS = 32;

// dims: (rows, features, rows per chunk, chunks). strides: (0, 0, mean, inv_std).
export const LAYERNORM_BACKWARD_PARAMS_PARTIAL_SHADER = `
${LAYERNORM_CONTIGUOUS_PARAMS}
@group(0) @binding(0) var<storage, read> grad_output_data: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> mean_data: array<f32>;
@group(0) @binding(3) var<storage, read> inv_std_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_data: array<f32>;
@group(0) @binding(5) var<uniform> p: LayernormParams;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
    let rows = p.dims.x;
    let features = p.dims.y;
    let col = wid.x * ${WORKGROUP_SIZE}u + tid;
    if (col >= features) { return; }
    let chunk = wid.y;
    let first = chunk * p.dims.z;
    let last = min(rows, first + p.dims.z);
    var gamma_sum = 0.0;
    var beta_sum = 0.0;
    for (var row = first; row < last; row++) {
        let dy = grad_output_data[row * features + col];
        let x_hat = (input_data[row * features + col] - mean_data[row * p.strides.z]) * inv_std_data[row * p.strides.w];
        gamma_sum += dy * x_hat;
        beta_sum += dy;
    }
    partial_data[chunk * features + col] = gamma_sum;
    partial_data[(p.dims.w + chunk) * features + col] = beta_sum;
}`;

// strides: (grad_gamma, grad_beta, 0, 0).
export const LAYERNORM_BACKWARD_PARAMS_FINALIZE_SHADER = `
${LAYERNORM_CONTIGUOUS_PARAMS}
@group(0) @binding(0) var<storage, read> partial_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad_gamma_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_beta_data: array<f32>;
@group(0) @binding(3) var<uniform> p: LayernormParams;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let features = p.dims.y;
    let chunks = p.dims.w;
    let col = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (col >= features) { return; }
    var gamma_sum = 0.0;
    var beta_sum = 0.0;
    for (var chunk = 0u; chunk < chunks; chunk++) {
        gamma_sum += partial_data[chunk * features + col];
        beta_sum += partial_data[(chunks + chunk) * features + col];
    }
    grad_gamma_data[col * p.strides.x] = gamma_sum;
    grad_beta_data[col * p.strides.y] = beta_sum;
}`;

export function fillShader(vector: boolean): string {
    return `${updateHeader(vector, 'value: f32', [['data', 'read_write']])}
    data[gid] = ${elementType(vector)}(p.value);
}`;
}

// Strides are (row, col, batch, base). The batch index is workgroup_id.z.
const MATMUL_PARAMS = `
struct MatmulParams {
    dims: vec4u,
    out_stride: vec4u,
    a_stride: vec4u,
    b_stride: vec4u,
}
`;

export const MATMUL_TILE = 64;
export const GEMV_MAX_ROWS = 4;
export const GEMV_COLUMNS = 64;
export const GEMV_COL_MAJOR_COLUMNS = 4;

// 64x64 output tile per 16x16 workgroup, 4x4 outputs per thread. Thread (tx, ty)
// owns rows ty + 16i and columns tx + 16j, so shared reads are conflict-free.
export function matmulShader(vectorA: boolean, vectorB: boolean): string {
    const loadA = vectorA
        ? `
        {
            let r = tid / 4u;
            let kk = (tid % 4u) * 4u;
            let gr = row0 + r;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if (gr < m && gk < k) { v = a[(a_base + gr * p.a_stride.x + gk) / 4u]; }
            let s = r * 17u + kk;
            tile_a[s] = v.x; tile_a[s + 1u] = v.y; tile_a[s + 2u] = v.z; tile_a[s + 3u] = v.w;
        }`
        : `
        for (var i = 0u; i < 4u; i++) {
            let index = tid + i * 256u;
            let r = index / 16u;
            let kk = index % 16u;
            let gr = row0 + r;
            let gk = k0 + kk;
            var v = 0.0;
            if (gr < m && gk < k) { v = a[a_base + gr * p.a_stride.x + gk * p.a_stride.y]; }
            tile_a[r * 17u + kk] = v;
        }`;
    const loadB = vectorB
        ? `
        {
            let kr = tid / 16u;
            let c = (tid % 16u) * 4u;
            let gk = k0 + kr;
            let gc = col0 + c;
            var v = vec4<f32>(0.0);
            if (gk < k && gc < n) { v = b[(b_base + gk * p.b_stride.x + gc) / 4u]; }
            let s = kr * 65u + c;
            tile_b[s] = v.x; tile_b[s + 1u] = v.y; tile_b[s + 2u] = v.z; tile_b[s + 3u] = v.w;
        }`
        : `
        for (var i = 0u; i < 4u; i++) {
            let index = tid + i * 256u;
            let kr = index / 64u;
            let c = index % 64u;
            let gk = k0 + kr;
            let gc = col0 + c;
            var v = 0.0;
            if (gk < k && gc < n) { v = b[b_base + gk * p.b_stride.x + gc * p.b_stride.y]; }
            tile_b[kr * 65u + c] = v;
        }`;
    const store = [0, 1, 2, 3].map(i => `
    {
        let row = row0 + ty + ${16 * i}u;
        if (row < m) {
            let base = out_base + row * p.out_stride.x;
            if (col0 + tx < n) { out[base + (col0 + tx) * p.out_stride.y] = acc${i}.x; }
            if (col0 + tx + 16u < n) { out[base + (col0 + tx + 16u) * p.out_stride.y] = acc${i}.y; }
            if (col0 + tx + 32u < n) { out[base + (col0 + tx + 32u) * p.out_stride.y] = acc${i}.z; }
            if (col0 + tx + 48u < n) { out[base + (col0 + tx + 48u) * p.out_stride.y] = acc${i}.w; }
        }
    }`).join('');
    return `
${MATMUL_PARAMS}
@group(0) @binding(0) var<storage, read> a: array<${vectorA ? 'vec4<f32>' : 'f32'}>;
@group(0) @binding(1) var<storage, read> b: array<${vectorB ? 'vec4<f32>' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: MatmulParams;
var<workgroup> tile_a: array<f32, ${64 * 17}>;
var<workgroup> tile_b: array<f32, ${16 * 65}>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) tid: u32) {
    let m = p.dims.x;
    let n = p.dims.y;
    let k = p.dims.z;
    let tx = lid.x;
    let ty = lid.y;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
    let a_base = p.a_stride.w + wid.z * p.a_stride.z;
    let b_base = p.b_stride.w + wid.z * p.b_stride.z;
    let out_base = p.out_stride.w + wid.z * p.out_stride.z;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < k; k0 += 16u) {
        ${loadA}
        ${loadB}
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            let bo = kk * 65u + tx;
            let bv = vec4<f32>(tile_b[bo], tile_b[bo + 16u], tile_b[bo + 32u], tile_b[bo + 48u]);
            acc0 += tile_a[ty * 17u + kk] * bv;
            acc1 += tile_a[(ty + 16u) * 17u + kk] * bv;
            acc2 += tile_a[(ty + 32u) * 17u + kk] * bv;
            acc3 += tile_a[(ty + 48u) * 17u + kk] * bv;
        }
        workgroupBarrier();
    }
    ${store}
}`;
}

// Up to four rows of A share one pass over B; vec4 lane r holds row r. Rows past
// m are clamped to m - 1 for the read and never stored.
const GEMV_ROWS = `
    let m = p.dims.x;
    let n = p.dims.y;
    let k = p.dims.z;
    let a_base = p.a_stride.w + wid.z * p.a_stride.z;
    let b_base = p.b_stride.w + wid.z * p.b_stride.z;
    let out_base = p.out_stride.w + wid.z * p.out_stride.z;
    let r1 = min(1u, m - 1u) * p.a_stride.x;
    let r2 = min(2u, m - 1u) * p.a_stride.x;
    let r3 = min(3u, m - 1u) * p.a_stride.x;
`;

const GEMV_STORE = `
        let out_offset = out_base + col * p.out_stride.y;
        out[out_offset] = total.x;
        if (m > 1u) { out[out_offset + p.out_stride.x] = total.y; }
        if (m > 2u) { out[out_offset + 2u * p.out_stride.x] = total.z; }
        if (m > 3u) { out[out_offset + 3u * p.out_stride.x] = total.w; }
`;

// B[k, n] with unit column stride: local.x walks 64 contiguous columns, local.y
// splits K four ways.
export const GEMV_ROW_MAJOR_SHADER = `
${MATMUL_PARAMS}
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: MatmulParams;
var<workgroup> partial: array<vec4<f32>, 256>;
@compute @workgroup_size(64, 4)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    ${GEMV_ROWS}
    let col = wid.x * 64u + lid.x;
    let b_col = b_base + min(col, n - 1u) * p.b_stride.y;
    var acc = vec4<f32>(0.0);
    for (var kk = lid.y; kk < k; kk += 4u) {
        let ao = a_base + kk * p.a_stride.y;
        let av = vec4<f32>(a[ao], a[ao + r1], a[ao + r2], a[ao + r3]);
        acc += av * b[b_col + kk * p.b_stride.x];
    }
    partial[lid.y * 64u + lid.x] = acc;
    workgroupBarrier();
    if (lid.y == 0u && col < n) {
        let total = partial[lid.x] + partial[64u + lid.x] + partial[128u + lid.x] + partial[192u + lid.x];
        ${GEMV_STORE}
    }
}`;

// B[k, n] with unit K stride (a transposed weight): each local.y row owns one
// output column and 64 threads reduce along K.
export function gemvColMajorShader(vector: boolean): string {
    const loop = vector
        ? `
    let k4 = k / 4u;
    let a0 = a_base / 4u;
    let b0 = b_col / 4u;
    for (var kk = lid.x; kk < k4; kk += 64u) {
        let bv = b[b0 + kk];
        acc += vec4<f32>(
            dot(a[a0 + kk], bv),
            dot(a[a0 + r1 / 4u + kk], bv),
            dot(a[a0 + r2 / 4u + kk], bv),
            dot(a[a0 + r3 / 4u + kk], bv));
    }`
        : `
    for (var kk = lid.x; kk < k; kk += 64u) {
        let ao = a_base + kk * p.a_stride.y;
        let av = vec4<f32>(a[ao], a[ao + r1], a[ao + r2], a[ao + r3]);
        acc += av * b[b_col + kk * p.b_stride.x];
    }`;
    const element = vector ? 'vec4<f32>' : 'f32';
    return `
${MATMUL_PARAMS}
@group(0) @binding(0) var<storage, read> a: array<${element}>;
@group(0) @binding(1) var<storage, read> b: array<${element}>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: MatmulParams;
var<workgroup> partial: array<vec4<f32>, 256>;
@compute @workgroup_size(64, 4)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    ${GEMV_ROWS}
    let col = wid.x * 4u + lid.y;
    let b_col = b_base + min(col, n - 1u) * p.b_stride.y;
    var acc = vec4<f32>(0.0);
    ${loop}
    let slot = lid.y * 64u + lid.x;
    partial[slot] = acc;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[slot] += partial[slot + stride]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && col < n) {
        let total = partial[slot];
        ${GEMV_STORE}
    }
}`;
}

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

// Optimizer and fill sizes count vec4s when vectorized.
function updateHeader(vector: boolean, fields: string, buffers: [string, 'read' | 'read_write'][]): string {
    const element = elementType(vector);
    const bindings = buffers.map(([name, access], i) =>
        `@group(0) @binding(${i}) var<storage, ${access}> ${name}: array<${element}>;`).join('\n');
    return `
struct Params { size: u32, ${fields} }
${bindings}
@group(0) @binding(${buffers.length}) var<uniform> p: Params;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32, @builtin(num_workgroups) nwg: vec3u) {
    let gid = (wid.y * nwg.x + wid.x) * ${WORKGROUP_SIZE}u + tid;
    if (gid >= p.size) { return; }`;
}

export function sgdShader(vector: boolean): string {
    return `${updateHeader(vector, 'lr: f32', [['param', 'read_write'], ['grad', 'read']])}
    param[gid] -= p.lr * grad[gid];
}`;
}

export function sgdMomentumShader(vector: boolean): string {
    return `${updateHeader(vector, 'lr: f32, beta: f32',
        [['param', 'read_write'], ['grad', 'read'], ['velocity', 'read_write']])}
    let next = p.beta * velocity[gid] + (1.0 - p.beta) * grad[gid];
    velocity[gid] = next;
    param[gid] -= p.lr * next;
}`;
}

export function adamwShader(vector: boolean): string {
    return `${updateHeader(vector,
        'lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, bias1: f32, bias2: f32',
        [['param', 'read_write'], ['grad', 'read'], ['m', 'read_write'], ['v', 'read_write']])}
    let g = grad[gid];
    let next_m = p.beta1 * m[gid] + (1.0 - p.beta1) * g;
    let next_v = p.beta2 * v[gid] + (1.0 - p.beta2) * g * g;
    m[gid] = next_m;
    v[gid] = next_v;
    param[gid] = param[gid] * (1.0 - p.lr * p.weight_decay) - p.lr * (next_m / p.bias1) / (sqrt(next_v / p.bias2) + p.eps);
}`;
}
