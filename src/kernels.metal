// The Metal kernels.
//
// Batches are row-major with one row per token. Buffers of f32 have room for a
// multiple of 16 rows, so kernels may read and write whole 8x8 blocks past the
// last token; what they find there never reaches the result.
//
// Every kernel assumes 32 lanes per SIMD-group, which the host checks.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint LANES = 32;

// ---- Weights ----
//
// Each kind of weights can do two things with 16 consecutive values of a row:
// expand them, or multiply them with 16 values of x.

struct MatrixSize {
    uint rows;
    uint cols;
    uint group;
    uint tokens;
};

struct F16 {
    static float widen(ushort bits) { return float(as_type<half>(bits)); }
};

struct Bf16 {
    static float widen(ushort bits) { return as_type<float>(uint(bits) << 16); }
};

struct Bf16Weights {
    device const ushort4 *values;
    uint cols;

    Bf16Weights(device const uchar *weights, device const ushort *, device const ushort *,
                constant MatrixSize &size)
        : values((device const ushort4 *)weights), cols(size.cols) {}

    void read(uint row, uint chunk, thread float4 *out) const {
        device const ushort4 *from = values + row * (cols / 4) + chunk * 4;
        for (uint i = 0; i < 4; i++) {
            out[i] = as_type<float4>(uint4(from[i]) << 16);
        }
    }

    // Puts 16 values of x in the order that `multiply` wants them, and returns
    // anything else it needs.
    static float arrange(device const float4 *x, thread float4 *out) {
        for (uint i = 0; i < 4; i++) {
            out[i] = x[i];
        }
        return 0;
    }

    float multiply(uint row, uint chunk, thread const float4 *x, float) const {
        float4 weights[4];
        read(row, chunk, weights);
        return dot(weights[0], x[0]) + dot(weights[1], x[1]) + dot(weights[2], x[2]) +
               dot(weights[3], x[3]);
    }
};

// 4-bit weights with a scale and a bias per group: see `Affine` in tensor.rs.
template <typename Scale>
struct AffineWeights {
    device const uint *codes;
    device const ushort *scales;
    device const ushort *biases;
    uint cols;
    uint group;

    AffineWeights(device const uchar *weights, device const ushort *scales,
                  device const ushort *biases, constant MatrixSize &size)
        : codes((device const uint *)weights), scales(scales), biases(biases), cols(size.cols),
          group(size.group) {}

    void read(uint row, uint chunk, thread float4 *out) const {
        device const uint *words = codes + row * (cols / 8) + chunk * 2;
        uint g = row * (cols / group) + chunk * 16 / group;
        float scale = Scale::widen(scales[g]), bias = Scale::widen(biases[g]);
        for (uint i = 0; i < 2; i++) {
            uchar4 pairs = as_type<uchar4>(words[i]);
            float4 low = float4(pairs & 15), high = float4(pairs >> 4);
            out[2 * i] = float4(low.x, high.x, low.y, high.y) * scale + bias;
            out[2 * i + 1] = float4(low.z, high.z, low.w, high.w) * scale + bias;
        }
    }

    // Even and odd values apart, to match the halves of each byte. Also returns
    // their sum, which is what the bias multiplies.
    static float arrange(device const float4 *x, thread float4 *out) {
        for (uint i = 0; i < 4; i += 2) {
            out[i] = float4(x[i].xz, x[i + 1].xz);
            out[i + 1] = float4(x[i].yw, x[i + 1].yw);
        }
        return dot(x[0] + x[1] + x[2] + x[3], float4(1));
    }

    float multiply(uint row, uint chunk, thread const float4 *x, float sum) const {
        device const uint *words = codes + row * (cols / 8) + chunk * 2;
        uint g = row * (cols / group) + chunk * 16 / group;
        uchar4 first = as_type<uchar4>(words[0]), second = as_type<uchar4>(words[1]);
        float products = dot(float4(first & 15), x[0]) + dot(float4(first >> 4), x[1]) +
                         dot(float4(second & 15), x[2]) + dot(float4(second >> 4), x[3]);
        return Scale::widen(scales[g]) * products + Scale::widen(biases[g]) * sum;
    }
};

// ---- Matrix multiplication ----

// One token. A SIMD-group computes four outputs, sharing what it reads of x.
template <typename Weights>
[[kernel]] void linear_one(constant MatrixSize &size [[buffer(0)]],
                           device const uchar *weights [[buffer(1)]],
                           device const ushort *scales [[buffer(2)]],
                           device const ushort *biases [[buffer(3)]],
                           device const float4 *x [[buffer(4)]],
                           device float *out [[buffer(5)]],
                           uint threadgroup_index [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint ROWS = 4;
    Weights matrix(weights, scales, biases, size);
    uint first_row = (threadgroup_index * simdgroups + simdgroup) * ROWS;
    if (first_row >= size.rows) {
        return;
    }
    // At the end of the matrix, repeat the last row rather than read past it.
    uint last = min(ROWS, size.rows - first_row) - 1;

    float4 sums = 0;
    for (uint chunk = lane; chunk < size.cols / 16; chunk += LANES) {
        float4 values[4];
        float sum = Weights::arrange(x + chunk * 4, values);
        for (uint i = 0; i < ROWS; i++) {
            sums[i] += matrix.multiply(first_row + min(i, last), chunk, values, sum);
        }
    }
    sums = simd_sum(sums);
    if (lane <= last) {
        out[first_row + lane] = sums[lane];
    }
}

// Many tokens. A threadgroup of four SIMD-groups computes 64 outputs for 32
// tokens, and each SIMD-group a quarter of that. The weights are expanded into
// threadgroup memory, 32 columns at a time, and used by all four. They go there as
// transposed 8x8 blocks, one after the other: first the 8 blocks of the first 8
// columns, then those of the next.
template <typename Weights>
[[kernel]] void linear_batch(constant MatrixSize &size [[buffer(0)]],
                             device const uchar *weights [[buffer(1)]],
                             device const ushort *scales [[buffer(2)]],
                             device const ushort *biases [[buffer(3)]],
                             device const float *x [[buffer(4)]],
                             device float *out [[buffer(5)]],
                             threadgroup float *expanded [[threadgroup(0)]],
                             threadgroup float *inputs [[threadgroup(1)]],
                             uint2 threadgroup_index [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint COLS = 32;
    Weights matrix(weights, scales, biases, size);
    uint group_row = threadgroup_index.x * 64;
    uint my_row = thread_index / 2;
    uint first_row = simdgroup % 2 * 32;
    uint first_token = threadgroup_index.y * 32 + simdgroup / 2 * 16;
    bool has_tokens = first_token < size.tokens;

    simdgroup_float8x8 sums[2][4];
    for (uint t = 0; t < 2; t++) {
        for (uint r = 0; r < 4; r++) {
            sums[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    for (uint col = 0; col < size.cols; col += COLS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 values[4] = {0, 0, 0, 0};
        if (group_row + my_row < size.rows) {
            matrix.read(group_row + my_row, col / 16 + thread_index % 2, values);
        }
        uint first_block = thread_index % 2 * 16 + my_row / 8;
        for (uint i = 0; i < 16; i++) {
            expanded[(first_block + i / 8 * 8) * 64 + i % 8 * 8 + my_row % 8] = values[i / 4][i % 4];
        }
        // The same for x, without transposing: 4 blocks for each 8 columns.
        uint my_token = thread_index / 4, my_col = thread_index % 4 * 8;
        uint token = threadgroup_index.y * 32 + my_token;
        threadgroup float4 *to =
            (threadgroup float4 *)inputs + ((my_col / 2 + my_token / 8) * 8 + my_token % 8) * 2;
        device const float4 *from =
            (device const float4 *)(x + token * size.cols + col + my_col);
        to[0] = token < size.tokens ? from[0] : float4(0);
        to[1] = token < size.tokens ? from[1] : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!has_tokens) {
            continue;
        }
        for (uint c = 0; c < COLS; c += 8) {
            // The two barriers order nothing in memory. They are here because the
            // kernel takes 5% less time with them on an M4.
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_float8x8 w[4], in[2];
            for (uint r = 0; r < 4; r++) {
                simdgroup_load(w[r], expanded + (c + first_row / 8 + r) * 64);
            }
            for (uint t = 0; t < 2; t++) {
                simdgroup_load(in[t], inputs + (c / 2 + simdgroup / 2 * 2 + t) * 64);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint t = 0; t < 2; t++) {
                for (uint r = 0; r < 4; r++) {
                    simdgroup_multiply_accumulate(sums[t][r], in[t], w[r], sums[t][r]);
                }
            }
        }
    }

    // Rows past the end of the matrix would land in the next token's output, so
    // a block with some of those goes through threadgroup memory.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *partial = expanded + simdgroup * 64;
    if (!has_tokens) {
        return;
    }
    for (uint t = 0; t < 2; t++) {
        for (uint r = 0; r < 4; r++) {
            uint row = group_row + first_row + r * 8;
            device float *to = out + (first_token + t * 8) * size.rows + row;
            if (row + 8 <= size.rows) {
                simdgroup_store(sums[t][r], to, size.rows);
            } else if (row < size.rows) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(sums[t][r], partial, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < 64; i += LANES) {
                    if (row + i % 8 < size.rows) {
                        to[i / 8 * size.rows + i % 8] = partial[i];
                    }
                }
            }
        }
    }
}

#define WEIGHTS(name, type)                                                                        \
    template [[host_name("linear_one_" name)]] [[kernel]] decltype(linear_one<type>)               \
        linear_one<type>;                                                                          \
    template [[host_name("linear_batch_" name)]] [[kernel]] decltype(linear_batch<type>)           \
        linear_batch<type>;

WEIGHTS("bf16", Bf16Weights)
WEIGHTS("affine_f16", AffineWeights<F16>)
WEIGHTS("affine_bf16", AffineWeights<Bf16>)

// ---- Element by element ----

[[kernel]] void add(device const float4 *x [[buffer(0)]],
                    device const float4 *y [[buffer(1)]],
                    device float4 *out [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = x[i] + y[i];
}

[[kernel]] void sigmoid_gate(device const float4 *x [[buffer(0)]],
                             device const float4 *gate [[buffer(1)]],
                             device float4 *out [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    out[i] = x[i] / (1 + exp(min(-gate[i], 80.0f)));
}

// Takes rows that alternate between `dim` values for one output and `dim` for the
// other apart.
[[kernel]] void split(constant uint &dim [[buffer(0)]],
                      device const float4 *x [[buffer(1)]],
                      device float4 *first [[buffer(2)]],
                      device float4 *second [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    uint width = dim / 4;
    uint from = i / width * width * 2 + i % width;
    first[i] = x[from];
    second[i] = x[from + width];
}

[[kernel]] void silu_gate(device const float4 *gate [[buffer(0)]],
                          device const float4 *up [[buffer(1)]],
                          device float4 *out [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    // The limit keeps exp finite. The result is 0 long before it.
    out[i] = gate[i] / (1 + exp(min(-gate[i], 80.0f))) * up[i];
}

// ---- Normalisation ----

struct NormParams {
    uint dim;
    float eps;
};

// One SIMD-group per row.
[[kernel]] void rms_norm(constant NormParams &p [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device const float4 *weight [[buffer(2)]],
                         device float4 *out [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.dim / 4;
    x += row * width;
    out += row * width;
    float sum = 0;
    for (uint i = lane; i < width; i += LANES) {
        sum += dot(x[i], x[i]);
    }
    float scale = rsqrt(simd_sum(sum) / float(p.dim) + p.eps);
    for (uint i = lane; i < width; i += LANES) {
        out[i] = x[i] * scale * weight[i];
    }
}

struct HeadParams {
    uint dim;
    uint rotary_dim;
    float eps;
};

// One SIMD-group per head: normalises it and rotates its first values, in place.
[[kernel]] void prepare_heads(constant HeadParams &p [[buffer(0)]],
                              device float4 *x [[buffer(1)]],
                              device const float4 *weight [[buffer(2)]],
                              device const float4 *rotation [[buffer(3)]],
                              uint2 position [[threadgroup_position_in_grid]],
                              uint2 grid [[threadgroups_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint head = position.x, token = position.y;
    uint half_width = p.dim / 8;
    x += (token * grid.x + head) * half_width * 2;
    uint half_rotated = p.rotary_dim / 8;
    rotation += token * half_rotated * 2;
    float sum = 0;
    for (uint i = lane; i < half_width; i += LANES) {
        sum += dot(x[i], x[i]) + dot(x[i + half_width], x[i + half_width]);
    }
    float scale = rsqrt(simd_sum(sum) / float(p.dim) + p.eps);
    for (uint i = 2 * half_rotated + lane; i < 2 * half_width; i += LANES) {
        x[i] = x[i] * scale * weight[i];
    }
    for (uint i = lane; i < half_rotated; i += LANES) {
        float4 a = x[i] * scale * weight[i];
        float4 b = x[i + half_rotated] * scale * weight[i + half_rotated];
        // Pairs of a cosine and a sine.
        float4 low = rotation[2 * i], high = rotation[2 * i + 1];
        float4 cosine = float4(low.xz, high.xz), sine = float4(low.yw, high.yw);
        x[i] = a * cosine - b * sine;
        x[i + half_rotated] = b * cosine + a * sine;
    }
}

// ---- Attention ----
//
// The cache is laid out as [kv_head][position][row]. A row holds one head's numbers
// in groups of 4, and `width` is how many groups those are.

struct AttentionParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint capacity;
    uint first_position;
    uint tokens;
};

// Stands for minus infinity, which fast maths may not handle.
constant float LOWEST = -1e30;

// Each kind of rows names the type that holds its numbers exactly. `unscaled` gives
// group `i` counted from the start of `row`, which may be in a later row. What it
// returns still has to be multiplied by the `scale` of the row that it is in.

// Rows of half4 or float4.
template <typename T>
struct Floats {
    typedef T Number;
    typedef vec<T, 4> Element;

    static uint row_length(uint width) { return width; }
    static float scale(device const Element *, uint) { return 1; }
    static Element unscaled(device const Element *rows, uint row, uint i, uint width) {
        return rows[row * width + i];
    }
};

// Rows of 8-bit codes from -127 to 127. A float that scales them all takes the place
// of one more group.
struct Bytes {
    typedef half Number;
    typedef char4 Element;

    static uint row_length(uint width) { return width + 1; }
    static float scale(device const Element *row, uint width) { return as_type<float>(row[width]); }
    static half4 unscaled(device const Element *rows, uint row, uint i, uint width) {
        return half4(rows[(row + i / width) * (width + 1) + i % width]);
    }
};

template <typename Number>
[[kernel]] void store_cache(constant AttentionParams &p [[buffer(0)]],
                            device const float4 *keys [[buffer(1)]],
                            device const float4 *values [[buffer(2)]],
                            device Number *cached_keys [[buffer(3)]],
                            device Number *cached_values [[buffer(4)]],
                            uint3 position [[thread_position_in_grid]]) {
    uint i = position.x, head = position.y, token = position.z;
    uint width = p.head_dim / 4;
    uint from = (token * p.kv_heads + head) * width + i;
    uint to = (head * p.capacity + p.first_position + token) * width + i;
    cached_keys[to] = Number(keys[from]);
    cached_values[to] = Number(values[from]);
}

// Writes a row of `Bytes`.
static void store_bytes(device const float4 *from, device char4 *to, uint width, uint lane) {
    float4 sizes = 0;
    for (uint i = lane; i < width; i += LANES) {
        sizes = max(sizes, abs(from[i]));
    }
    float scale = simd_max(max(max(sizes.x, sizes.y), max(sizes.z, sizes.w))) / 127;
    for (uint i = lane; i < width; i += LANES) {
        to[i] = scale > 0 ? char4(clamp(rint(from[i] / scale), -127.0f, 127.0f)) : char4(0);
    }
    if (lane == 0) {
        to[width] = as_type<char4>(scale);
    }
}

// One SIMD-group per head.
[[kernel]] void store_cache_byte(constant AttentionParams &p [[buffer(0)]],
                                 device const float4 *keys [[buffer(1)]],
                                 device const float4 *values [[buffer(2)]],
                                 device char4 *cached_keys [[buffer(3)]],
                                 device char4 *cached_values [[buffer(4)]],
                                 uint2 position [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint head = position.x, token = position.y;
    uint width = p.head_dim / 4;
    uint from = (token * p.kv_heads + head) * width;
    uint to = (head * p.capacity + p.first_position + token) * Bytes::row_length(width);
    store_bytes(keys + from, cached_keys + to, width, lane);
    store_bytes(values + from, cached_values + to, width, lane);
}

// One token. A threadgroup computes the heads that share a key-value head, so that
// each key and value is read from memory once for all of them. Its SIMD-groups take
// turns at the positions. Each keeps a softmax going over the scores it has seen:
// when a higher score turns up, everything so far is scaled down to match.
//
// Each lane has `PARTS` times 4 values of a head: 1 for heads of up to 128 values, and 2
// for up to 256.
template <typename Stored, uint PARTS>
[[kernel]] void attend_one(constant AttentionParams &p [[buffer(0)]],
                           device const float4 *queries [[buffer(1)]],
                           device const typename Stored::Element *keys [[buffer(2)]],
                           device const typename Stored::Element *values [[buffer(3)]],
                           device float4 *out [[buffer(4)]],
                           threadgroup float4 *partial [[threadgroup(0)]],
                           threadgroup float4 *totals [[threadgroup(1)]],
                           uint kv_head [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // Up to 4 heads that share. The host checks this.
    constexpr uint SHARING = 4;
    uint heads = p.heads / p.kv_heads;
    uint width = p.head_dim / 4;
    uint row_length = Stored::row_length(width);
    uint start = kv_head * p.capacity * row_length;
    uint first_head = kv_head * heads * width;
    float scale = rsqrt(float(p.head_dim));

    uint at[PARTS];
    bool used[PARTS];
    float4 query[PARTS][SHARING], sums[PARTS][SHARING];
#pragma unroll
    for (uint i = 0; i < PARTS; i++) {
        at[i] = lane + i * LANES;
        used[i] = at[i] < width;
#pragma unroll
        for (uint h = 0; h < SHARING; h++) {
            bool exists = used[i] && h < heads;
            query[i][h] = exists ? queries[first_head + at[i] + h * width] * scale : float4(0);
            sums[i][h] = 0;
        }
    }
    // One value for each head.
    float4 highest = LOWEST, total = 0;
    for (uint position = simdgroup; position <= p.first_position; position += simdgroups) {
        uint row = start + position * row_length;
        float4 score = 0;
#pragma unroll
        for (uint i = 0; i < PARTS; i++) {
            float4 key = used[i] ? float4(keys[row + at[i]]) : float4(0);
            score += float4(dot(query[i][0], key), dot(query[i][1], key), dot(query[i][2], key),
                            dot(query[i][3], key));
        }
        score = simd_sum(score) * Stored::scale(keys + row, width);
        float4 higher = max(highest, score);
        float4 rescale = exp(highest - higher), weight = exp(score - higher);
        highest = higher;
        total = total * rescale + weight;
        float value_scale = Stored::scale(values + row, width);
#pragma unroll
        for (uint i = 0; i < PARTS; i++) {
            float4 value = used[i] ? float4(values[row + at[i]]) : float4(0);
            value *= value_scale;
            for (uint h = 0; h < heads; h++) {
                sums[i][h] = sums[i][h] * rescale[h] + weight[h] * value;
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < PARTS; i++) {
        for (uint h = 0; used[i] && h < heads; h++) {
            partial[(simdgroup * heads + h) * width + at[i]] = sums[i][h];
        }
    }
    if (lane == 0) {
        totals[simdgroup * 2] = highest;
        totals[simdgroup * 2 + 1] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }
    highest = LOWEST;
    for (uint s = 0; s < simdgroups; s++) {
        highest = max(highest, totals[s * 2]);
    }
    total = 0;
    for (uint s = 0; s < simdgroups; s++) {
        total += totals[s * 2 + 1] * exp(totals[s * 2] - highest);
    }
#pragma unroll
    for (uint i = 0; i < PARTS; i++) {
        for (uint h = 0; used[i] && h < heads; h++) {
            float4 sum = 0;
            for (uint s = 0; s < simdgroups; s++) {
                float rescale = exp(totals[s * 2][h] - highest[h]);
                sum += partial[(s * heads + h) * width + at[i]] * rescale;
            }
            out[first_head + at[i] + h * width] = sum / total[h];
        }
    }
}

// Set when `attend_batch` is prepared, because matrices that a loop indexes only stay
// in registers if the compiler can unroll the loop.
constant uint HEAD_DIM [[function_constant(0)]];

// How far a score may rise above the one that a token's weights are relative to,
// before its running sums are scaled down. A weight is then at most e^16, which
// costs a float neither range nor precision.
constant float HEADROOM = 16;

// Many tokens. A threadgroup computes one head, and each team of its SIMD-groups 8
// tokens of that. The members of a team divide every query, key and value between them,
// at most 64 numbers each, so heads of up to 128 values need a team of 2, and up to 256
// a team of 4. Then they divide the tokens: each adds up the team's parts of the scores
// for some, and takes those through the softmax for all. It runs over 32 positions at a
// time, like the one in `attend_one`.
//
// Registers are what limits this kernel. If it needs more than there are, or indexes an
// array in them by a number that is only known when it runs, the GPU keeps a stack for
// every thread. Holding the queries in registers made it 23% slower and took 23 MB.
// The pipeline's `maxTotalThreadsPerThreadgroup` did not show it, but the process's
// footprint did.
//
// Keys and values stay in the type that holds them exactly, which is `half` for the
// 16-bit and the 8-bit cache. Queries, scores and sums are 32-bit.
template <typename Stored, uint TEAM>
[[kernel]] void attend_batch(constant AttentionParams &p [[buffer(0)]],
                             device const float *queries [[buffer(1)]],
                             device const typename Stored::Element *keys [[buffer(2)]],
                             device const typename Stored::Element *values [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             threadgroup typename Stored::Number *history [[threadgroup(0)]],
                             threadgroup float *scratch [[threadgroup(1)]],
                             uint2 threadgroup_index [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint simdgroups [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    typedef typename Stored::Number Number;
    typedef simdgroup_matrix<Number, 8, 8> Block;
    constexpr uint POSITIONS = 32, TOKENS = 8, KEY_BLOCKS = POSITIONS / 8;
    constexpr uint OWN = TOKENS / TEAM;
    // Of 8 numbers, for each member of the team. The host checks the head size.
    constexpr uint BLOCKS = 8;
    uint threads = simdgroups * LANES;
    uint team = simdgroup / TEAM, member = simdgroup % TEAM;
    uint group_tokens = simdgroups / TEAM * TOKENS;
    uint head = threadgroup_index.x;
    uint group_token = threadgroup_index.y * group_tokens;
    uint first_token = group_token + team * TOKENS;
    bool has_tokens = first_token < p.tokens;

    uint all_blocks = HEAD_DIM / 8, share = (all_blocks + TEAM - 1) / TEAM;
    uint first_block = member * share;
    uint blocks = min(share, all_blocks - first_block);

    uint width = HEAD_DIM / 4;
    uint stored_length = Stored::row_length(width);
    uint first_row = head / (p.heads / p.kv_heads) * p.capacity;
    uint end = p.first_position + min(group_token + group_tokens, p.tokens);
    uint row_length = p.heads * HEAD_DIM;
    uint first_query = first_token * row_length + head * HEAD_DIM + first_block * 8;
    float scale = rsqrt(float(HEAD_DIM));

    // Each SIMD-group's part of the scores. The weights of a team then replace those
    // of its first. After them comes a diagonal matrix that scales the team's sums.
    constexpr uint PART = TOKENS * POSITIONS;
    threadgroup float *part = scratch + simdgroup * PART;
    threadgroup float *weights = scratch + team * TEAM * PART;
    threadgroup float *factors = scratch + (simdgroups * POSITIONS + team * 8) * TOKENS;
    uint first_own = member * OWN;
    threadgroup vec<Number, 4> *copy = (threadgroup vec<Number, 4> *)history;
    threadgroup const Number *my_history = history + first_block * 8;

    simdgroup_float8x8 sums[BLOCKS];
#pragma unroll
    for (uint b = 0; b < BLOCKS; b++) {
        sums[b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    // For its own tokens, the score that has a weight of 1, and the sum of all weights.
    float base[OWN], totals[OWN];
#pragma unroll
    for (uint t = 0; t < OWN; t++) {
        base[t] = LOWEST;
        totals[t] = 0;
    }

    for (uint position = 0; position < end; position += POSITIONS) {
        uint row = first_row + position;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < POSITIONS * width; i += threads) {
            copy[i] = Stored::unscaled(keys, row, i, width);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_tokens) {
            simdgroup_float8x8 products[KEY_BLOCKS];
#pragma unroll
            for (uint k = 0; k < KEY_BLOCKS; k++) {
                products[k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
#pragma unroll
            for (uint b = 0; b < BLOCKS; b++) {
                if (b < blocks) {
                    // As in `linear_batch`, the barriers are only here for speed.
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_float8x8 query;
                    Block key[KEY_BLOCKS];
                    simdgroup_load(query, queries + first_query + b * 8, row_length);
#pragma unroll
                    for (uint k = 0; k < KEY_BLOCKS; k++) {
                        simdgroup_load(key[k], my_history + k * 8 * HEAD_DIM + b * 8, HEAD_DIM,
                                       ulong2(0, 0), true);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
                    for (uint k = 0; k < KEY_BLOCKS; k++) {
                        simdgroup_multiply_accumulate(products[k], query, key[k], products[k]);
                    }
                }
            }
#pragma unroll
            for (uint k = 0; k < KEY_BLOCKS; k++) {
                simdgroup_store(products[k], part + k * 8, POSITIONS);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < POSITIONS * width; i += threads) {
            copy[i] = Stored::unscaled(values, row, i, width);
        }
        if (has_tokens) {
            // Each lane has one position's scores.
            uint stored_row = (row + lane) * stored_length;
            float key_scale = scale * Stored::scale(keys + stored_row, width);
            float value_scale = Stored::scale(values + stored_row, width);
#pragma unroll
            for (uint t = 0; t < OWN; t++) {
                uint token = first_token + first_own + t;
                uint i = (first_own + t) * POSITIONS + lane;
                bool visible = position + lane <= p.first_position + token && token < p.tokens;
                float product = weights[i];
#pragma unroll
                for (uint m = 1; m < TEAM; m++) {
                    product += weights[i + m * PART];
                }
                float score = visible ? product * key_scale : LOWEST;
                float highest = simd_max(score);
                float factor = 1;
                if (highest > base[t] + HEADROOM) {
                    factor = exp(base[t] - highest);
                    base[t] = highest;
                }
                float weight = visible ? exp(score - base[t]) : 0;
                totals[t] = totals[t] * factor + simd_sum(weight);
                weights[i] = weight * value_scale;
                if (lane < 8) {
                    factors[(first_own + t) * 8 + lane] = lane == first_own + t ? factor : 0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!has_tokens) {
            continue;
        }

        if (position > 0 && simd_any(lane < 8 && factors[lane * 9] != 1)) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, factors, 8);
#pragma unroll
            for (uint b = 0; b < BLOCKS; b++) {
                sums[b] = diagonal * sums[b];
            }
        }
        simdgroup_float8x8 weight[KEY_BLOCKS];
#pragma unroll
        for (uint k = 0; k < KEY_BLOCKS; k++) {
            simdgroup_load(weight[k], weights + k * 8, POSITIONS);
        }
#pragma unroll
        for (uint b = 0; b < BLOCKS; b++) {
            if (b < blocks) {
                simdgroup_barrier(mem_flags::mem_none);
                Block value[KEY_BLOCKS];
#pragma unroll
                for (uint k = 0; k < KEY_BLOCKS; k++) {
                    simdgroup_load(value[k], my_history + k * 8 * HEAD_DIM + b * 8, HEAD_DIM);
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
                for (uint k = 0; k < KEY_BLOCKS; k++) {
                    simdgroup_multiply_accumulate(sums[b], weight[k], value[k], sums[b]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint t = 0; t < OWN; t++) {
        if (lane < 8) {
            bool on_diagonal = lane == first_own + t && totals[t] > 0;
            factors[(first_own + t) * 8 + lane] = on_diagonal ? 1 / totals[t] : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!has_tokens) {
        return;
    }
    simdgroup_float8x8 diagonal;
    simdgroup_load(diagonal, factors, 8);
#pragma unroll
    for (uint b = 0; b < BLOCKS; b++) {
        if (b < blocks) {
            simdgroup_store(diagonal * sums[b], out + first_query + b * 8, row_length);
        }
    }
}

#define ATTEND(name, type, parts)                                                                  \
    template [[host_name("attend_one_" name)]] [[kernel]] decltype(attend_one<type, parts>)        \
        attend_one<type, parts>;                                                                   \
    template [[host_name("attend_batch_" name)]] [[kernel]] decltype(attend_batch<type, 2 * parts>) \
        attend_batch<type, 2 * parts>;

ATTEND("half", Floats<half>, 1)
ATTEND("float", Floats<float>, 1)
ATTEND("byte", Bytes, 1)
ATTEND("half_wide", Floats<half>, 2)
ATTEND("float_wide", Floats<float>, 2)
ATTEND("byte_wide", Bytes, 2)

template [[host_name("store_cache_half")]] [[kernel]] decltype(store_cache<half4>)
    store_cache<half4>;
template [[host_name("store_cache_float")]] [[kernel]] decltype(store_cache<float4>)
    store_cache<float4>;

// ---- Recurrent layers ----
//
// `Backend::delta_rule`, in the order in which these kernels run. A token's queries,
// keys and values follow each other in a row of `mixed`.

struct DeltaParams {
    uint key_heads;
    uint key_dim;
    uint value_heads;
    uint value_dim;
    uint window;
    uint tokens;
};

static uint mixed_width(constant DeltaParams &p) {
    return (2 * p.key_heads * p.key_dim + p.value_heads * p.value_dim) / 4;
}

// Blends each number with those of the tokens before, then applies SiLU. `history` has
// the tokens before the first.
[[kernel]] void delta_convolve(constant DeltaParams &p [[buffer(0)]],
                               device const float4 *mixed [[buffer(1)]],
                               device const float4 *history [[buffer(2)]],
                               device const float *weights [[buffer(3)]],
                               device float4 *out [[buffer(4)]],
                               uint2 position [[thread_position_in_grid]]) {
    uint i = position.x, token = position.y;
    uint width = mixed_width(p), before = p.window - 1;
    float4 sum = 0;
    for (uint w = 0; w < p.window; w++) {
        uint row = token + w;
        float4 x = row < before ? history[row * width + i] : mixed[(row - before) * width + i];
        device const float *weight = weights + i * 4 * p.window + w;
        sum += x * float4(weight[0], weight[p.window], weight[2 * p.window], weight[3 * p.window]);
    }
    out[token * width + i] = sum / (1 + exp(min(-sum, 80.0f)));
}

// Moves `history` on to the last tokens. Each row comes from a later one, so a thread
// that goes through them in order can do it in place.
[[kernel]] void delta_history(constant DeltaParams &p [[buffer(0)]],
                              device const float4 *mixed [[buffer(1)]],
                              device float4 *history [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    uint width = mixed_width(p), before = p.window - 1;
    for (uint to = 0; to < before; to++) {
        uint row = to + p.tokens;
        history[to * width + i] =
            row < before ? history[row * width + i] : mixed[(row - before) * width + i];
    }
}

// Scales queries and keys to a length of 1, and queries also as attention does. One
// SIMD-group for each.
[[kernel]] void delta_normalise(constant DeltaParams &p [[buffer(0)]],
                                device float4 *mixed [[buffer(1)]],
                                uint2 position [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.key_dim / 4;
    device float4 *x = mixed + position.y * mixed_width(p) + position.x * width;
    float sum = 0;
    for (uint i = lane; i < width; i += LANES) {
        sum += dot(x[i], x[i]);
    }
    float scale = rsqrt(simd_sum(sum) + 1e-6f);
    if (position.x < p.key_heads) {
        scale *= rsqrt(float(p.key_dim));
    }
    for (uint i = lane; i < width; i += LANES) {
        x[i] *= scale;
    }
}

// For each token and value head, how much of a correction to write and how much of the
// memory to keep.
[[kernel]] void delta_factors(constant DeltaParams &p [[buffer(0)]],
                              device const float *write [[buffer(1)]],
                              device const float *decay [[buffer(2)]],
                              device const float2 *weights [[buffer(3)]],
                              device float2 *out [[buffer(4)]],
                              uint2 position [[thread_position_in_grid]]) {
    uint head = position.x, i = position.y * p.value_heads + head;
    float rate = weights[head].x, x = decay[i] + weights[head].y;
    float softplus = max(x, 0.0f) + log(1 + exp(-abs(x)));
    out[i] = float2(1 / (1 + exp(min(-write[i], 80.0f))), exp(-rate * softplus));
}

// The recurrence. Every column of a head's memory, which is one number of the values for
// all numbers of the key, goes its own way. So a SIMD-group takes one column and keeps it
// in registers for the whole batch: the memory is [value_head][value_dim][key_dim] here.
[[kernel]] void delta_rule(constant DeltaParams &p [[buffer(0)]],
                           device const float *mixed [[buffer(1)]],
                           device const float2 *factors [[buffer(2)]],
                           device float4 *memory [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           uint2 threadgroup_index [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint column = threadgroup_index.x * simdgroups + simdgroup, head = threadgroup_index.y;
    if (column >= p.value_dim) {
        return;
    }
    // Up to 128 numbers in a key, so that each lane has at most 4. The host checks this.
    uint width = p.key_dim / 4;
    bool used = lane < width;
    uint keys = p.key_heads * p.key_dim;
    uint first = head / (p.value_heads / p.key_heads) * p.key_dim;
    uint row_length = mixed_width(p) * 4;
    uint value = head * p.value_dim + column;
    device float4 *stored = memory + value * width + lane;
    device const float4 *query = (device const float4 *)(mixed + first) + lane;
    device const float4 *key = (device const float4 *)(mixed + keys + first) + lane;

    float4 state = used ? *stored : float4(0);
    for (uint token = 0; token < p.tokens; token++) {
        float2 factor = factors[token * p.value_heads + head];
        uint row = token * row_length / 4;
        float4 k = used ? key[row] : float4(0), q = used ? query[row] : float4(0);
        state *= factor.y;
        float held = simd_sum(dot(state, k));
        float change = (mixed[token * row_length + 2 * keys + value] - held) * factor.x;
        state += k * change;
        float read = simd_sum(dot(state, q));
        if (lane == 0) {
            out[token * p.value_heads * p.value_dim + value] = read;
        }
    }
    if (used) {
        *stored = state;
    }
}
