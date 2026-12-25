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
// threadgroup memory, 32 columns at a time, and used by all four.
template <typename Weights>
[[kernel]] void linear_batch(constant MatrixSize &size [[buffer(0)]],
                             device const uchar *weights [[buffer(1)]],
                             device const ushort *scales [[buffer(2)]],
                             device const ushort *biases [[buffer(3)]],
                             device const float *x [[buffer(4)]],
                             device float *out [[buffer(5)]],
                             threadgroup float *expanded [[threadgroup(0)]],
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
        threadgroup float4 *to = (threadgroup float4 *)expanded + thread_index * 4;
        for (uint i = 0; i < 4; i++) {
            to[i] = values[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!has_tokens) {
            continue;
        }
        for (uint c = 0; c < COLS; c += 8) {
            simdgroup_float8x8 w[4], inputs[2];
            for (uint r = 0; r < 4; r++) {
                simdgroup_load(w[r], expanded + (first_row + r * 8) * COLS + c, COLS, ulong2(0, 0),
                               true);
            }
            for (uint t = 0; t < 2; t++) {
                simdgroup_load(inputs[t], x + (first_token + t * 8) * size.cols + col + c,
                               size.cols);
            }
            for (uint t = 0; t < 2; t++) {
                for (uint r = 0; r < 4; r++) {
                    simdgroup_multiply_accumulate(sums[t][r], inputs[t], w[r], sums[t][r]);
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

// One SIMD-group per head: normalises it and rotates it in place.
[[kernel]] void prepare_heads(constant NormParams &p [[buffer(0)]],
                              device float4 *x [[buffer(1)]],
                              device const float4 *weight [[buffer(2)]],
                              device const float4 *rotation [[buffer(3)]],
                              uint2 position [[threadgroup_position_in_grid]],
                              uint2 grid [[threadgroups_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint head = position.x, token = position.y;
    uint half_width = p.dim / 8;
    x += (token * grid.x + head) * half_width * 2;
    rotation += token * half_width * 2;
    float sum = 0;
    for (uint i = lane; i < half_width; i += LANES) {
        sum += dot(x[i], x[i]) + dot(x[i + half_width], x[i + half_width]);
    }
    float scale = rsqrt(simd_sum(sum) / float(p.dim) + p.eps);
    for (uint i = lane; i < half_width; i += LANES) {
        float4 a = x[i] * scale * weight[i];
        float4 b = x[i + half_width] * scale * weight[i + half_width];
        // Pairs of a cosine and a sine.
        float4 low = rotation[2 * i], high = rotation[2 * i + 1];
        float4 cosine = float4(low.xz, high.xz), sine = float4(low.yw, high.yw);
        x[i] = a * cosine - b * sine;
        x[i + half_width] = b * cosine + a * sine;
    }
}

// ---- Attention ----
//
// The cache is laid out as [kv_head][position][head_dim], in half or float.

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

template <typename Stored>
[[kernel]] void store_cache(constant AttentionParams &p [[buffer(0)]],
                            device const float4 *keys [[buffer(1)]],
                            device const float4 *values [[buffer(2)]],
                            device Stored *cached_keys [[buffer(3)]],
                            device Stored *cached_values [[buffer(4)]],
                            uint3 position [[thread_position_in_grid]]) {
    uint i = position.x, head = position.y, token = position.z;
    uint width = p.head_dim / 4;
    uint from = (token * p.kv_heads + head) * width + i;
    uint to = (head * p.capacity + p.first_position + token) * width + i;
    cached_keys[to] = Stored(keys[from]);
    cached_values[to] = Stored(values[from]);
}

// One token. A threadgroup computes one head and its SIMD-groups take turns at
// the positions. Each keeps a softmax going over the scores it has seen: when a
// higher score turns up, everything so far is scaled down to match.
template <typename Stored>
[[kernel]] void attend_one(constant AttentionParams &p [[buffer(0)]],
                           device const float4 *queries [[buffer(1)]],
                           device const Stored *keys [[buffer(2)]],
                           device const Stored *values [[buffer(3)]],
                           device float4 *out [[buffer(4)]],
                           threadgroup float4 *partial [[threadgroup(0)]],
                           threadgroup float2 *totals [[threadgroup(1)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // Up to 512 values per head, 4 per lane at a time. The host checks this.
    constexpr uint STEPS = 4;
    uint width = p.head_dim / 4;
    uint steps = (width + LANES - 1) / LANES;
    uint start = head / (p.heads / p.kv_heads) * p.capacity * width;
    float scale = rsqrt(float(p.head_dim));

    float4 query[STEPS], sums[STEPS];
    for (uint s = 0; s < steps; s++) {
        uint i = lane + s * LANES;
        query[s] = i < width ? queries[head * width + i] * scale : float4(0);
        sums[s] = 0;
    }
    float highest = LOWEST, total = 0;
    for (uint position = simdgroup; position <= p.first_position; position += simdgroups) {
        uint row = start + position * width;
        float score = 0;
        for (uint i = lane, s = 0; i < width; i += LANES, s++) {
            score += dot(query[s], float4(keys[row + i]));
        }
        score = simd_sum(score);
        float higher = max(highest, score);
        float rescale = exp(highest - higher), weight = exp(score - higher);
        highest = higher;
        total = total * rescale + weight;
        for (uint i = lane, s = 0; i < width; i += LANES, s++) {
            sums[s] = sums[s] * rescale + weight * float4(values[row + i]);
        }
    }

    for (uint i = lane, s = 0; i < width; i += LANES, s++) {
        partial[simdgroup * width + i] = sums[s];
    }
    if (lane == 0) {
        totals[simdgroup] = float2(highest, total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }
    highest = LOWEST;
    for (uint s = 0; s < simdgroups; s++) {
        highest = max(highest, totals[s].x);
    }
    total = 0;
    for (uint s = 0; s < simdgroups; s++) {
        total += totals[s].y * exp(totals[s].x - highest);
    }
    for (uint i = lane; i < width; i += LANES) {
        float4 sum = 0;
        for (uint s = 0; s < simdgroups; s++) {
            sum += partial[s * width + i] * exp(totals[s].x - highest);
        }
        out[head * width + i] = sum / total;
    }
}

// Many tokens. A threadgroup of four SIMD-groups computes one head for 32
// tokens, and each SIMD-group 8 of them. Works through the positions 32 at a
// time with the same running softmax as `attend_one`, one for each token.
template <typename Stored>
[[kernel]] void attend_batch(constant AttentionParams &p [[buffer(0)]],
                             device const float *queries [[buffer(1)]],
                             device const Stored *keys [[buffer(2)]],
                             device const Stored *values [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             threadgroup float *history [[threadgroup(0)]],
                             threadgroup float *scratch [[threadgroup(1)]],
                             uint2 threadgroup_index [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint POSITIONS = 32;
    // Up to 128 values per head. The host checks this.
    constexpr uint BLOCKS = 16;
    uint head = threadgroup_index.x;
    uint group_token = threadgroup_index.y * 32;
    uint first_token = group_token + simdgroup * 8;
    uint blocks = p.head_dim / 8;
    uint start = head / (p.heads / p.kv_heads) * p.capacity * (p.head_dim / 4);
    uint end = p.first_position + min(group_token + 32, p.tokens);
    uint row_length = p.heads * p.head_dim;
    bool has_tokens = first_token < p.tokens;
    float scale = rsqrt(float(p.head_dim));
    threadgroup float *scores = scratch + simdgroup * 8 * POSITIONS;

    simdgroup_float8x8 query[BLOCKS], sums[BLOCKS];
    for (uint b = 0; b < blocks; b++) {
        sums[b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        if (has_tokens) {
            simdgroup_load(query[b], queries + first_token * row_length + head * p.head_dim + b * 8,
                           row_length);
        }
    }
    float highest[8], totals[8];
    for (uint t = 0; t < 8; t++) {
        highest[t] = LOWEST;
        totals[t] = 0;
    }

    for (uint position = 0; position < end; position += POSITIONS) {
        uint length = POSITIONS * p.head_dim / 4;
        threadgroup float4 *copy = (threadgroup float4 *)history;
        uint from = start + position * (p.head_dim / 4);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < length; i += 4 * LANES) {
            copy[i] = float4(keys[from + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_tokens) {
            for (uint k = 0; k < POSITIONS; k += 8) {
                simdgroup_float8x8 products = make_filled_simdgroup_matrix<float, 8>(0.0f);
                for (uint b = 0; b < blocks; b++) {
                    simdgroup_float8x8 key;
                    simdgroup_load(key, history + k * p.head_dim + b * 8, p.head_dim, ulong2(0, 0),
                                   true);
                    simdgroup_multiply_accumulate(products, query[b], key, products);
                }
                simdgroup_store(products, scores + k, POSITIONS);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < length; i += 4 * LANES) {
            copy[i] = float4(values[from + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!has_tokens) {
            continue;
        }

        // Each lane has one position's scores for all 8 tokens.
        float rescale[8];
        bool any_higher = false;
        for (uint t = 0; t < 8; t++) {
            uint token = first_token + t;
            bool visible = position + lane <= p.first_position + token && token < p.tokens;
            float score = visible ? scores[t * POSITIONS + lane] * scale : LOWEST;
            float higher = max(highest[t], simd_max(score));
            float weight = visible ? exp(score - higher) : 0;
            scores[t * POSITIONS + lane] = weight;
            rescale[t] = exp(highest[t] - higher);
            any_higher = any_higher || higher > highest[t];
            highest[t] = higher;
            totals[t] = totals[t] * rescale[t] + simd_sum(weight);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 weights[POSITIONS / 8];
        for (uint k = 0; k < POSITIONS / 8; k++) {
            simdgroup_load(weights[k], scores + k * 8, POSITIONS);
        }
        if (any_higher && position > 0) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 diagonal;
            for (uint i = lane; i < 64; i += LANES) {
                scores[i] = i / 8 == i % 8 ? rescale[i / 8] : 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(diagonal, scores, 8);
            for (uint b = 0; b < blocks; b++) {
                sums[b] = diagonal * sums[b];
            }
        }
        for (uint b = 0; b < blocks; b++) {
            for (uint k = 0; k < POSITIONS / 8; k++) {
                simdgroup_float8x8 value;
                simdgroup_load(value, history + k * 8 * p.head_dim + b * 8, p.head_dim);
                simdgroup_multiply_accumulate(sums[b], weights[k], value, sums[b]);
            }
        }
    }

    if (!has_tokens) {
        return;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += LANES) {
        bool used = i / 8 == i % 8 && totals[i / 8] > 0;
        scores[i] = used ? 1 / totals[i / 8] : 0;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 diagonal;
    simdgroup_load(diagonal, scores, 8);
    for (uint b = 0; b < blocks; b++) {
        simdgroup_store(diagonal * sums[b],
                        out + first_token * row_length + head * p.head_dim + b * 8, row_length);
    }
}

#define CACHE(name, type)                                                                          \
    template [[host_name("store_cache_" name)]] [[kernel]] decltype(store_cache<type>)             \
        store_cache<type>;                                                                         \
    template [[host_name("attend_one_" name)]] [[kernel]] decltype(attend_one<type>)               \
        attend_one<type>;                                                                          \
    template [[host_name("attend_batch_" name)]] [[kernel]] decltype(attend_batch<type>)           \
        attend_batch<type>;

CACHE("half", half4)
CACHE("float", float4)
