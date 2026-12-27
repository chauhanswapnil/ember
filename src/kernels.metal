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

// SIMD-groups in a threadgroup of `linear_batch`, and columns that it expands at a
// time. The host has the same two.
constant uint LINEAR_SIMDGROUPS = 4;
constant uint LINEAR_COLS = 32;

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
    constexpr uint COLS = LINEAR_COLS, TOKENS = LINEAR_SIMDGROUPS * 8;
    constexpr uint CHUNKS = COLS / 16, THREADS = LINEAR_SIMDGROUPS * LANES;
    Weights matrix(weights, scales, biases, size);
    uint group_row = threadgroup_index.x * 64;
    uint first_row = simdgroup % 2 * 32;
    uint first_token = threadgroup_index.y * TOKENS + simdgroup / 2 * 16;
    bool has_tokens = first_token < size.tokens;

    simdgroup_float8x8 sums[2][4];
    for (uint t = 0; t < 2; t++) {
        for (uint r = 0; r < 4; r++) {
            sums[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    for (uint col = 0; col < size.cols; col += COLS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < 64 * CHUNKS; i += THREADS) {
            uint row = i / CHUNKS, chunk = i % CHUNKS;
            float4 values[4] = {0, 0, 0, 0};
            if (group_row + row < size.rows && col + chunk * 16 < size.cols) {
                matrix.read(group_row + row, col / 16 + chunk, values);
            }
            uint first_block = chunk * 16 + row / 8;
#pragma unroll
            for (uint j = 0; j < 16; j++) {
                expanded[(first_block + j / 8 * 8) * 64 + j % 8 * 8 + row % 8] = values[j / 4][j % 4];
            }
        }
        // The same for x, without transposing.
        for (uint i = thread_index; i < TOKENS * COLS / 8; i += THREADS) {
            uint my_token = i / (COLS / 8), block = i % (COLS / 8);
            uint token = threadgroup_index.y * TOKENS + my_token;
            threadgroup float4 *to = (threadgroup float4 *)inputs +
                                     ((block * TOKENS / 8 + my_token / 8) * 8 + my_token % 8) * 2;
            device const float4 *from =
                (device const float4 *)(x + token * size.cols + col + block * 8);
            bool used = token < size.tokens && col + block * 8 < size.cols;
            to[0] = used ? from[0] : float4(0);
            to[1] = used ? from[1] : float4(0);
        }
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
                simdgroup_load(in[t], inputs + (c * TOKENS / 64 + simdgroup / 2 * 2 + t) * 64);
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
    // Up to 128 values per head, so that each lane has at most 4. The host checks this.
    bool used = lane < width;
    float4 values = used ? from[lane] : float4(0);
    float4 sizes = abs(values);
    float scale = simd_max(max(max(sizes.x, sizes.y), max(sizes.z, sizes.w))) / 127;
    if (used) {
        to[lane] = scale > 0 ? char4(clamp(rint(values / scale), -127.0f, 127.0f)) : char4(0);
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
template <typename Stored>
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
    // Up to 4 heads that share, and up to 128 values per head, so that each lane
    // has at most 4. The host checks this.
    constexpr uint SHARING = 4;
    uint heads = p.heads / p.kv_heads;
    uint width = p.head_dim / 4;
    bool used = lane < width;
    uint row_length = Stored::row_length(width);
    uint start = kv_head * p.capacity * row_length;
    uint first_head = kv_head * heads * width + lane;
    float scale = rsqrt(float(p.head_dim));

    float4 query[SHARING], sums[SHARING];
    for (uint h = 0; h < SHARING; h++) {
        query[h] = used && h < heads ? queries[first_head + h * width] * scale : float4(0);
        sums[h] = 0;
    }
    // One value for each head.
    float4 highest = LOWEST, total = 0;
    for (uint position = simdgroup; position <= p.first_position; position += simdgroups) {
        uint row = start + position * row_length;
        float4 key = used ? float4(keys[row + lane]) : float4(0);
        float4 score = simd_sum(
            float4(dot(query[0], key), dot(query[1], key), dot(query[2], key), dot(query[3], key)));
        score *= Stored::scale(keys + row, width);
        float4 higher = max(highest, score);
        float4 rescale = exp(highest - higher), weight = exp(score - higher);
        highest = higher;
        total = total * rescale + weight;
        float4 value = used ? float4(values[row + lane]) : float4(0);
        value *= Stored::scale(values + row, width);
        for (uint h = 0; h < heads; h++) {
            sums[h] = sums[h] * rescale[h] + weight[h] * value;
        }
    }

    if (used) {
        for (uint h = 0; h < heads; h++) {
            partial[(simdgroup * heads + h) * width + lane] = sums[h];
        }
    }
    if (lane == 0) {
        totals[simdgroup * 2] = highest;
        totals[simdgroup * 2 + 1] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0 || !used) {
        return;
    }
    highest = LOWEST;
    for (uint s = 0; s < simdgroups; s++) {
        highest = max(highest, totals[s * 2]);
    }
    total = 0;
    for (uint h = 0; h < heads; h++) {
        sums[h] = 0;
    }
    for (uint s = 0; s < simdgroups; s++) {
        float4 rescale = exp(totals[s * 2] - highest);
        total += totals[s * 2 + 1] * rescale;
        for (uint h = 0; h < heads; h++) {
            sums[h] += partial[(s * heads + h) * width + lane] * rescale[h];
        }
    }
    for (uint h = 0; h < heads; h++) {
        out[first_head + h * width] = sums[h] / total[h];
    }
}

// Set when `attend_batch` is prepared, because matrices that a loop indexes only stay
// in registers if the compiler can unroll the loop.
constant uint HEAD_DIM [[function_constant(0)]];

// How far a score may rise above the one that a token's weights are relative to,
// before its running sums are scaled down. A weight is then at most e^16, which
// costs a float neither range nor precision.
constant float HEADROOM = 16;

// Many tokens. A threadgroup computes one head, and each pair of its SIMD-groups 8
// tokens of that: one takes the first half of every query, key and value, and the
// other the rest. Each then adds up the two halves of the scores for 4 of the tokens,
// and takes those through the softmax for both. It runs over 32 positions at a time,
// like the one in `attend_one`.
//
// Registers are what limits this kernel. If it needs more than there are, or indexes an
// array in them by a number that is only known when it runs, the GPU keeps a stack for
// every thread. Holding the queries in registers made it 23% slower and took 23 MB.
// The attribute that Metal has for spotting this, `maxTotalThreadsPerThreadgroup`, did
// not change, but the process's footprint did.
//
// Keys and values stay in the type that holds them exactly, which is `half` for the
// 16-bit and the 8-bit cache. Queries, scores and sums are 32-bit.
template <typename Stored>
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
    constexpr uint OWN = TOKENS / 2;
    // Up to 128 values per head, so 64 for each half. The host checks this.
    constexpr uint BLOCKS = 8;
    uint threads = simdgroups * LANES;
    uint group_tokens = simdgroups / 2 * TOKENS;
    uint head = threadgroup_index.x;
    uint group_token = threadgroup_index.y * group_tokens;
    uint first_token = group_token + simdgroup / 2 * TOKENS;
    bool has_tokens = first_token < p.tokens;

    uint all_blocks = HEAD_DIM / 8, first_half = (all_blocks + 1) / 2;
    uint first_block = simdgroup % 2 * first_half;
    uint blocks = simdgroup % 2 == 0 ? first_half : all_blocks - first_half;

    uint width = HEAD_DIM / 4;
    uint stored_length = Stored::row_length(width);
    uint first_row = head / (p.heads / p.kv_heads) * p.capacity;
    uint end = p.first_position + min(group_token + group_tokens, p.tokens);
    uint row_length = p.heads * HEAD_DIM;
    uint first_query = first_token * row_length + head * HEAD_DIM + first_block * 8;
    float scale = rsqrt(float(HEAD_DIM));

    // Each SIMD-group's halves of the scores. The weights of a pair then replace those
    // of its first. After them comes a diagonal matrix that scales the pair's sums.
    threadgroup float *halves = scratch + simdgroup * TOKENS * POSITIONS;
    threadgroup float *weights = scratch + simdgroup / 2 * 2 * TOKENS * POSITIONS;
    threadgroup const float *other_halves = weights + TOKENS * POSITIONS;
    threadgroup float *factors = scratch + (simdgroups * POSITIONS + simdgroup / 2 * 8) * TOKENS;
    uint first_own = simdgroup % 2 * OWN;
    threadgroup vec<Number, 4> *copy = (threadgroup vec<Number, 4> *)history;
    threadgroup const Number *my_history = history + first_block * 8;

    simdgroup_float8x8 sums[BLOCKS];
#pragma unroll
    for (uint b = 0; b < BLOCKS; b++) {
        sums[b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    // For 4 of the tokens, the score that has a weight of 1, and the sum of all weights.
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
                    simdgroup_float8x8 query;
                    simdgroup_load(query, queries + first_query + b * 8, row_length);
#pragma unroll
                    for (uint k = 0; k < KEY_BLOCKS; k++) {
                        Block key;
                        simdgroup_load(key, my_history + k * 8 * HEAD_DIM + b * 8, HEAD_DIM,
                                       ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(products[k], query, key, products[k]);
                    }
                }
            }
#pragma unroll
            for (uint k = 0; k < KEY_BLOCKS; k++) {
                simdgroup_store(products[k], halves + k * 8, POSITIONS);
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
                float score = visible ? (weights[i] + other_halves[i]) * key_scale : LOWEST;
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
#pragma unroll
                for (uint k = 0; k < KEY_BLOCKS; k++) {
                    Block value;
                    simdgroup_load(value, my_history + k * 8 * HEAD_DIM + b * 8, HEAD_DIM);
                    simdgroup_multiply_accumulate(sums[b], weight[k], value, sums[b]);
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

#define ATTEND(name, type)                                                                         \
    template [[host_name("attend_one_" name)]] [[kernel]] decltype(attend_one<type>)               \
        attend_one<type>;                                                                          \
    template [[host_name("attend_batch_" name)]] [[kernel]] decltype(attend_batch<type>)           \
        attend_batch<type>;

ATTEND("half", Floats<half>)
ATTEND("float", Floats<float>)
ATTEND("byte", Bytes)

template [[host_name("store_cache_half")]] [[kernel]] decltype(store_cache<half4>)
    store_cache<half4>;
template [[host_name("store_cache_float")]] [[kernel]] decltype(store_cache<float4>)
    store_cache<float4>;
