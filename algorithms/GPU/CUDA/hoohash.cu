#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Constants
#define BLAKE3_VERSION_STRING "1.8.2"
#define BLAKE3_KEY_LEN 32
#define BLAKE3_OUT_LEN 32
#define BLAKE3_BLOCK_LEN 64
#define BLAKE3_CHUNK_LEN 1024
#define BLAKE3_MAX_DEPTH 54
#define BLAKE3_BLOCK_LEN_LOG2 6
#define BLAKE3_CHUNK_LEN_LOG2 10
#define DOMAIN_HASH_SIZE 32
#define RANDOM_TYPE_LEAN 0
#define RANDOM_TYPE_XOSHIRO 1
#define COMPLEX_TRANSFORM_MULTIPLIER 0.000001
#define PI 3.14159265358979323846

__device__ const uint32_t IV[8] = {0x6A09E667UL, 0xBB67AE85UL, 0x3C6EF372UL,
                                   0xA54FF53AUL, 0x510E527FUL, 0x9B05688CUL,
                                   0x1F83D9ABUL, 0x5BE0CD19UL};

enum blake3_flags
{
    CHUNK_START = 1 << 0,
    CHUNK_END = 1 << 1,
    PARENT = 1 << 2,
    ROOT = 1 << 3,
    KEYED_HASH = 1 << 4,
    DERIVE_KEY_CONTEXT = 1 << 5,
    DERIVE_KEY_MATERIAL = 1 << 6,
};

typedef struct
{
    uint32_t cv[8];
    uint64_t chunk_counter;
    uint8_t buf[BLAKE3_BLOCK_LEN];
    uint8_t buf_len;
    uint8_t blocks_compressed;
    uint8_t flags;
} blake3_chunk_state;

typedef struct
{
    uint32_t key[8];
    blake3_chunk_state chunk;
    uint8_t cv_stack_len;
    // Hoohash hashes at most 80 bytes (one chunk), so nothing is ever pushed.
    // 4 entries still cover inputs up to 8 chunks; the full 55-entry stack
    // cost 1760 bytes of local memory per thread.
    uint8_t cv_stack[4 * BLAKE3_OUT_LEN];
} blake3_hasher;

typedef struct
{
    uint32_t input_cv[8];
    uint64_t counter;
    char block[BLAKE3_BLOCK_LEN];
    char block_len;
    char flags;
} output_t;

__device__ const uint8_t MSG_SCHEDULE[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

__device__ void chunk_state_init(blake3_chunk_state *self, const uint32_t key[8],
                                 uint8_t flags)
{
    self->cv[0] = key[0];
    self->cv[1] = key[1];
    self->cv[2] = key[2];
    self->cv[3] = key[3];
    self->cv[4] = key[4];
    self->cv[5] = key[5];
    self->cv[6] = key[6];
    self->cv[7] = key[7];
    self->chunk_counter = 0;
    for (int i = 0; i < BLAKE3_BLOCK_LEN; i++)
    {
        self->buf[i] = 0;
    }
    self->buf_len = 0;
    self->blocks_compressed = 0;
    self->flags = flags;
}

__device__ size_t chunk_state_len(const blake3_chunk_state *self)
{
    return (BLAKE3_BLOCK_LEN * (size_t)self->blocks_compressed) +
           ((size_t)self->buf_len);
}

__device__ uint8_t chunk_state_maybe_start_flag(const blake3_chunk_state *self)
{
    return (self->blocks_compressed == 0) ? CHUNK_START : 0;
}

__device__ output_t make_output(const uint32_t input_cv[8],
                                const uint8_t block[BLAKE3_BLOCK_LEN],
                                uint8_t block_len, uint64_t counter, uint8_t flags)
{
    output_t ret;
    for (int i = 0; i < 8; i++)
    {
        ret.input_cv[i] = input_cv[i];
    }
    for (int i = 0; i < BLAKE3_BLOCK_LEN; i++)
    {
        ret.block[i] = block[i];
    }
    ret.block_len = block_len;
    ret.counter = counter;
    ret.flags = flags;
    return ret;
}

__device__ output_t chunk_state_output(const blake3_chunk_state *self)
{
    uint8_t block_flags =
        self->flags | chunk_state_maybe_start_flag(self) | CHUNK_END;
    return make_output(self->cv, self->buf, self->buf_len, self->chunk_counter,
                       block_flags);
}

__device__ uint32_t load32(const void *src)
{
    const uint8_t *p = (const uint8_t *)src;
    return ((uint32_t)(p[0]) << 0) | ((uint32_t)(p[1]) << 8) | ((uint32_t)(p[2]) << 16) |
           ((uint32_t)(p[3]) << 24);
}

__device__ uint32_t counter_low(uint64_t counter) { return (uint32_t)counter; }

__device__ uint32_t counter_high(uint64_t counter) { return (uint32_t)(counter >> 32); }

__device__ uint32_t rotr32(uint32_t w, uint32_t c) { return (w >> c) | (w << (32 - c)); }

__device__ void g(uint32_t *state, size_t a, size_t b, size_t c, size_t d, uint32_t x,
                  uint32_t y)
{
    state[a] = state[a] + state[b] + x;
    state[d] = rotr32(state[d] ^ state[a], 16);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 12);
    state[a] = state[a] + state[b] + y;
    state[d] = rotr32(state[d] ^ state[a], 8);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 7);
}

__device__ void round_fn(uint32_t state[16], const uint32_t *msg, size_t round)
{
    g(state, 0, 4, 8, 12, msg[MSG_SCHEDULE[round][0]],
      msg[MSG_SCHEDULE[round][1]]);
    g(state, 1, 5, 9, 13, msg[MSG_SCHEDULE[round][2]],
      msg[MSG_SCHEDULE[round][3]]);
    g(state, 2, 6, 10, 14, msg[MSG_SCHEDULE[round][4]],
      msg[MSG_SCHEDULE[round][5]]);
    g(state, 3, 7, 11, 15, msg[MSG_SCHEDULE[round][6]],
      msg[MSG_SCHEDULE[round][7]]);
    g(state, 0, 5, 10, 15, msg[MSG_SCHEDULE[round][8]],
      msg[MSG_SCHEDULE[round][9]]);
    g(state, 1, 6, 11, 12, msg[MSG_SCHEDULE[round][10]],
      msg[MSG_SCHEDULE[round][11]]);
    g(state, 2, 7, 8, 13, msg[MSG_SCHEDULE[round][12]],
      msg[MSG_SCHEDULE[round][13]]);
    g(state, 3, 4, 9, 14, msg[MSG_SCHEDULE[round][14]],
      msg[MSG_SCHEDULE[round][15]]);
}

__device__ void compress_pre(uint32_t state[16], const uint32_t cv[8],
                             const uint8_t block[BLAKE3_BLOCK_LEN], uint8_t block_len,
                             uint64_t counter, uint8_t flags)
{
    if (block_len > BLAKE3_BLOCK_LEN)
    {
        block_len = BLAKE3_BLOCK_LEN;
    }
    uint32_t block_words[16];
    for (int i = 0; i < 16; i++)
    {
        block_words[i] = load32(block + 4 * i);
    }
    for (int i = 0; i < 8; i++)
    {
        state[i] = cv[i];
        state[i + 8] = IV[i];
    }
    state[12] = counter_low(counter);
    state[13] = counter_high(counter);
    state[14] = (uint32_t)block_len;
    state[15] = (uint32_t)flags;
    for (int i = 0; i < 7; i++)
    {
        round_fn(state, block_words, i);
    }
}

__device__ void
blake3_compress_in_place_portable(uint32_t cv[8],
                                  const uint8_t block[BLAKE3_BLOCK_LEN],
                                  uint8_t block_len, uint64_t counter, uint8_t flags)
{
    uint32_t state[16];
    compress_pre(state, cv, block, block_len, counter, flags);
    for (int i = 0; i < 8; i++)
    {
        cv[i] = state[i] ^ state[i + 8];
    }
}

__device__ output_t parent_output(const uint8_t block[BLAKE3_BLOCK_LEN],
                                  const uint32_t key[8], uint8_t flags)
{
    return make_output(key, block, BLAKE3_BLOCK_LEN, 0, flags | PARENT);
}

__device__ void blake3_compress_in_place(uint32_t cv[8],
                                         const uint8_t block[BLAKE3_BLOCK_LEN],
                                         uint8_t block_len, uint64_t counter,
                                         uint8_t flags)
{
    blake3_compress_in_place_portable(cv, block, block_len, counter, flags);
}

__device__ void store32(void *dst, uint32_t w)
{
    uint8_t *p = (uint8_t *)dst;
    p[0] = (uint8_t)(w >> 0);
    p[1] = (uint8_t)(w >> 8);
    p[2] = (uint8_t)(w >> 16);
    p[3] = (uint8_t)(w >> 24);
}

__device__ void store_cv_words(uint8_t bytes_out[32], uint32_t cv_words[8])
{
    for (int i = 0; i < 8; i++)
    {
        store32(&bytes_out[i * 4], cv_words[i]);
    }
}

__device__ void output_chaining_value(const output_t *self, uint8_t cv[32])
{
    uint32_t cv_words[8];
    for (int i = 0; i < 8; i++)
    {
        cv_words[i] = self->input_cv[i];
    }
    blake3_compress_in_place(cv_words, (const uint8_t *)self->block,
                             self->block_len, self->counter, self->flags);
    store_cv_words(cv, cv_words);
}

__device__ unsigned int highest_one(uint64_t x)
{
    return sizeof(x) * 8 - __clzll(x); // Use OpenCL's clz (count leading zeros)
}

__device__ void hasher_merge_cv_stack(blake3_hasher *self, uint64_t total_len)
{
    size_t post_merge_stack_len = (size_t)highest_one(total_len | 1);
    while (self->cv_stack_len > post_merge_stack_len)
    {
        uint8_t *parent_node =
            &self->cv_stack[(self->cv_stack_len - 2) * BLAKE3_OUT_LEN];
        output_t output = parent_output(parent_node, self->key, self->chunk.flags);
        output_chaining_value(&output, parent_node);
        self->cv_stack_len -= 1;
    }
}

__device__ void hasher_push_cv(blake3_hasher *self, uint8_t new_cv[BLAKE3_OUT_LEN],
                               uint64_t chunk_counter)
{
    hasher_merge_cv_stack(self, chunk_counter);
    for (int i = 0; i < BLAKE3_OUT_LEN; i++)
    {
        self->cv_stack[self->cv_stack_len * BLAKE3_OUT_LEN + i] = new_cv[i];
    }
    self->cv_stack_len += 1;
}

__device__ size_t chunk_state_fill_buf(blake3_chunk_state *self, const uint8_t *input,
                                       size_t input_len)
{
    size_t take = BLAKE3_BLOCK_LEN - ((size_t)self->buf_len);
    if (take > input_len)
    {
        take = input_len;
    }
    uint8_t *dest = self->buf + ((size_t)self->buf_len);
    for (size_t i = 0; i < take; i++)
    {
        dest[i] = input[i];
    }
    self->buf_len += (uint8_t)take;
    return take;
}

__device__ void chunk_state_update(blake3_chunk_state *self, const char *input,
                                   size_t input_len)
{
    if (self->buf_len > 0)
    {
        size_t take =
            chunk_state_fill_buf(self, (const uint8_t *)input, input_len);
        input += take;
        input_len -= take;
        if (input_len > 0)
        {
            blake3_compress_in_place(
                self->cv, self->buf, BLAKE3_BLOCK_LEN, self->chunk_counter,
                self->flags | chunk_state_maybe_start_flag(self));
            self->blocks_compressed += 1;
            self->buf_len = 0;
            for (int i = 0; i < BLAKE3_BLOCK_LEN; i++)
            {
                self->buf[i] = 0;
            }
        }
    }
    while (input_len > BLAKE3_BLOCK_LEN)
    {
        blake3_compress_in_place(self->cv, (const uint8_t *)input,
                                 BLAKE3_BLOCK_LEN, self->chunk_counter,
                                 self->flags | chunk_state_maybe_start_flag(self));
        self->blocks_compressed += 1;
        input += BLAKE3_BLOCK_LEN;
        input_len -= BLAKE3_BLOCK_LEN;
    }
    chunk_state_fill_buf(self, (const uint8_t *)input, input_len);
}

__device__ void chunk_state_reset(blake3_chunk_state *self, const uint32_t key[8],
                                  uint64_t chunk_counter)
{
    self->cv[0] = key[0];
    self->cv[1] = key[1];
    self->cv[2] = key[2];
    self->cv[3] = key[3];
    self->cv[4] = key[4];
    self->cv[5] = key[5];
    self->cv[6] = key[6];
    self->cv[7] = key[7];
    self->chunk_counter = chunk_counter;
    self->blocks_compressed = 0;
    for (int i = 0; i < BLAKE3_BLOCK_LEN; i++)
    {
        self->buf[i] = 0;
    }
    self->buf_len = 0;
}

__device__ uint64_t round_down_to_power_of_2(uint64_t x)
{
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    return x - (x >> 1);
}

__device__ void hash_one_portable(const uint8_t *input, size_t blocks, const uint32_t key[8],
                                  uint64_t counter, uint8_t flags, uint8_t flags_start,
                                  uint8_t flags_end, uint8_t out[BLAKE3_OUT_LEN])
{
    uint32_t cv[8];
    for (int i = 0; i < 8; i++)
    {
        cv[i] = key[i];
    }
    uint8_t block_flags = flags | flags_start;
    while (blocks > 0)
    {
        if (blocks == 1)
        {
            block_flags |= flags_end;
        }
        blake3_compress_in_place_portable(cv, input, BLAKE3_BLOCK_LEN, counter,
                                          block_flags);
        input = &input[BLAKE3_BLOCK_LEN];
        blocks -= 1;
        block_flags = flags;
    }
    store_cv_words(out, cv);
}

__device__ void blake3_hash_many_portable(const uint8_t *const *inputs,
                                          size_t num_inputs, size_t blocks,
                                          const uint32_t key[8], uint64_t counter,
                                          bool increment_counter, uint8_t flags,
                                          uint8_t flags_start, uint8_t flags_end,
                                          uint8_t *out)
{
    while (num_inputs > 0)
    {
        hash_one_portable(inputs[0], blocks, key, counter, flags, flags_start,
                          flags_end, out);
        if (increment_counter)
        {
            counter += 1;
        }
        inputs += 1;
        num_inputs -= 1;
        out = &out[BLAKE3_OUT_LEN];
    }
}

__device__ void blake3_hash_many(const uint8_t *const *inputs, size_t num_inputs,
                                 size_t blocks, const uint32_t key[8], uint64_t counter,
                                 bool increment_counter, uint8_t flags,
                                 uint8_t flags_start, uint8_t flags_end, uint8_t *out)
{
    blake3_hash_many_portable(inputs, num_inputs, blocks, key, counter,
                              increment_counter, flags, flags_start, flags_end,
                              out);
}

__device__ size_t compress_parents_parallel(const uint8_t *child_chaining_values,
                                            size_t num_chaining_values,
                                            const uint32_t key[8], uint8_t flags,
                                            uint8_t *out)
{
    const uint8_t *parents_array[2];
    size_t parents_array_len = 0;
    while (num_chaining_values - (2 * parents_array_len) >= 2)
    {
        parents_array[parents_array_len] =
            &child_chaining_values[2 * parents_array_len * BLAKE3_OUT_LEN];
        parents_array_len += 1;
    }
    blake3_hash_many(parents_array, parents_array_len, 1, key, 0, false,
                     flags | PARENT, 0, 0, out);
    if (num_chaining_values > 2 * parents_array_len)
    {
        for (size_t i = 0; i < BLAKE3_OUT_LEN; i++)
        {
            out[parents_array_len * BLAKE3_OUT_LEN + i] =
                child_chaining_values[2 * parents_array_len * BLAKE3_OUT_LEN + i];
        }
        return parents_array_len + 1;
    }
    return parents_array_len;
}

__device__ size_t blake3_simd_degree(void) { return 1; }

__device__ size_t compress_chunks_parallel(const uint8_t *input, size_t input_len,
                                           const uint32_t key[8], uint64_t chunk_counter,
                                           uint8_t flags, uint8_t *out)
{
    const uint8_t *chunks_array[1];
    size_t input_position = 0;
    size_t chunks_array_len = 0;
    while (input_len - input_position >= BLAKE3_CHUNK_LEN)
    {
        chunks_array[chunks_array_len] = &input[input_position];
        input_position += BLAKE3_CHUNK_LEN;
        chunks_array_len += 1;
    }
    blake3_hash_many(chunks_array, chunks_array_len,
                     BLAKE3_CHUNK_LEN / BLAKE3_BLOCK_LEN, key, chunk_counter,
                     true, flags, CHUNK_START, CHUNK_END, out);
    if (input_len > input_position)
    {
        uint64_t counter = chunk_counter + (uint64_t)chunks_array_len;
        blake3_chunk_state chunk_state;
        chunk_state_init(&chunk_state, key, flags);
        chunk_state.chunk_counter = counter;
        chunk_state_update(&chunk_state,
                           (const char *)&input[input_position],
                           input_len - input_position);
        output_t output = chunk_state_output(&chunk_state);
        output_chaining_value(&output, &out[chunks_array_len * BLAKE3_OUT_LEN]);
        return chunks_array_len + 1;
    }
    return chunks_array_len;
}

__device__ size_t left_subtree_len(size_t input_len)
{
    size_t full_chunks = (input_len - 1) / BLAKE3_CHUNK_LEN;
    return round_down_to_power_of_2(full_chunks) * BLAKE3_CHUNK_LEN;
}

__device__ size_t blake3_compress_subtree_wide(const uint8_t *input, size_t input_len,
                                               const uint32_t key[8], uint64_t chunk_counter,
                                               uint8_t flags, uint8_t *out, bool use_tbb)
{
    if (input_len <= blake3_simd_degree() * BLAKE3_CHUNK_LEN)
    {
        return compress_chunks_parallel(input, input_len, key, chunk_counter, flags,
                                        out);
    }
    size_t left_input_len = left_subtree_len(input_len);
    size_t right_input_len = input_len - left_input_len;
    const uint8_t *right_input = &input[left_input_len];
    uint64_t right_chunk_counter =
        chunk_counter + (uint64_t)(left_input_len / BLAKE3_CHUNK_LEN);
    uint8_t cv_array[2 * 2 * BLAKE3_OUT_LEN];
    size_t degree = blake3_simd_degree();
    if (left_input_len > BLAKE3_CHUNK_LEN && degree == 1)
    {
        degree = 2;
    }
    uint8_t *right_cvs = &cv_array[degree * BLAKE3_OUT_LEN];
    size_t left_n = blake3_compress_subtree_wide(
        input, left_input_len, key, chunk_counter, flags, cv_array, use_tbb);
    size_t right_n = blake3_compress_subtree_wide(right_input, right_input_len,
                                                  key, right_chunk_counter, flags,
                                                  right_cvs, use_tbb);
    if (left_n == 1)
    {
        for (size_t i = 0; i < 2 * BLAKE3_OUT_LEN; i++)
        {
            out[i] = cv_array[i];
        }
        return 2;
    }
    size_t num_chaining_values = left_n + right_n;
    return compress_parents_parallel(cv_array, num_chaining_values, key, flags,
                                     out);
}

__device__ void compress_subtree_to_parent_node(const uint8_t *input,
                                                size_t input_len, const uint32_t key[8],
                                                uint64_t chunk_counter, uint8_t flags,
                                                uint8_t out[2 * BLAKE3_OUT_LEN],
                                                bool use_tbb)
{
    uint8_t cv_array[BLAKE3_OUT_LEN];
    size_t num_cvs = blake3_compress_subtree_wide(
        input, input_len, key, chunk_counter, flags, cv_array, use_tbb);
    for (size_t i = 0; i < 2 * BLAKE3_OUT_LEN; i++)
    {
        out[i] = cv_array[i];
    }
}

__device__ void blake3_hasher_update_base(blake3_hasher *self, const void *input,
                                          size_t input_len, bool use_tbb)
{
    if (input_len == 0)
    {
        return;
    }
    const char *input_bytes = (const char *)input;
    if (chunk_state_len(&self->chunk) > 0)
    {
        size_t take = BLAKE3_CHUNK_LEN - chunk_state_len(&self->chunk);
        if (take > input_len)
        {
            take = input_len;
        }
        uint8_t private_buffer[BLAKE3_CHUNK_LEN];
        for (size_t i = 0; i < take; i++)
        {
            private_buffer[i] = input_bytes[i];
        }
        chunk_state_update(&self->chunk, (const char *)private_buffer, take);
        input_bytes += take;
        input_len -= take;
        if (input_len > 0)
        {
            output_t output = chunk_state_output(&self->chunk);
            uint8_t chunk_cv[32];
            output_chaining_value(&output, chunk_cv);
            hasher_push_cv(self, chunk_cv, self->chunk.chunk_counter);
            chunk_state_reset(&self->chunk, self->key, self->chunk.chunk_counter + 1);
        }
        else
        {
            return;
        }
    }
    while (input_len > BLAKE3_CHUNK_LEN)
    {
        size_t subtree_len = round_down_to_power_of_2(input_len);
        uint64_t count_so_far = self->chunk.chunk_counter * BLAKE3_CHUNK_LEN;
        while ((((uint64_t)(subtree_len - 1)) & count_so_far) != 0)
        {
            subtree_len /= 2;
        }
        size_t subtree_chunks = subtree_len >> BLAKE3_CHUNK_LEN_LOG2;
        if (subtree_len <= BLAKE3_CHUNK_LEN)
        {
            blake3_chunk_state chunk_state;
            chunk_state_init(&chunk_state, self->key, self->chunk.flags);
            chunk_state.chunk_counter = self->chunk.chunk_counter;
            uint8_t private_buffer[BLAKE3_CHUNK_LEN];
            for (size_t i = 0; i < subtree_len; i++)
            {
                private_buffer[i] = input_bytes[i];
            }
            chunk_state_update(&chunk_state, (const char *)private_buffer,
                               subtree_len);
            output_t output = chunk_state_output(&chunk_state);
            uint8_t cv[BLAKE3_OUT_LEN];
            output_chaining_value(&output, cv);
            hasher_push_cv(self, cv, chunk_state.chunk_counter);
        }
        else
        {
            char cv_pair[2 * BLAKE3_OUT_LEN];
            uint8_t private_buffer[BLAKE3_CHUNK_LEN];
            for (size_t i = 0; i < subtree_len; i++)
            {
                private_buffer[i] = input_bytes[i];
            }
            compress_subtree_to_parent_node(
                private_buffer, subtree_len, self->key, self->chunk.chunk_counter,
                self->chunk.flags, (uint8_t *)cv_pair, use_tbb);
            hasher_push_cv(self, (uint8_t *)cv_pair,
                           self->chunk.chunk_counter);
            hasher_push_cv(self, (uint8_t *)&cv_pair[BLAKE3_OUT_LEN],
                           self->chunk.chunk_counter + (subtree_chunks / 2));
        }
        self->chunk.chunk_counter += subtree_chunks;
        input_bytes += subtree_len;
        input_len -= subtree_len;
    }
    if (input_len > 0)
    {
        // Stage through a small buffer in block-sized pieces (BLAKE3 streaming
        // gives the same result for any split) instead of a 1 KB local array.
        uint8_t private_buffer[BLAKE3_BLOCK_LEN];
        while (input_len > 0)
        {
            size_t take = input_len < BLAKE3_BLOCK_LEN ? input_len : BLAKE3_BLOCK_LEN;
            for (size_t i = 0; i < take; i++)
            {
                private_buffer[i] = input_bytes[i];
            }
            chunk_state_update(&self->chunk, (const char *)private_buffer, take);
            input_bytes += take;
            input_len -= take;
        }
        hasher_merge_cv_stack(self, self->chunk.chunk_counter);
    }
}

__device__ void hasher_init_base(blake3_hasher *self, const uint32_t key[8],
                                 uint8_t flags)
{
    for (int i = 0; i < 8; i++)
    {
        self->key[i] = key[i];
    }
    chunk_state_init(&self->chunk, key, flags);
    self->cv_stack_len = 0;
}

__device__ void blake3_hasher_init(blake3_hasher *self)
{
    uint32_t local_IV[8];
    for (int i = 0; i < 8; i++)
    {
        local_IV[i] = IV[i];
    }
    hasher_init_base(self, local_IV, 0);
}

__device__ void blake3_hasher_update(blake3_hasher *self,
                                     const void *input, uint64_t input_len)
{
    bool use_tbb = false;
    blake3_hasher_update_base(self, input, input_len, use_tbb);
}

__device__ void blake3_compress_xof_portable(const uint32_t cv[8],
                                             const uint8_t block[BLAKE3_BLOCK_LEN],
                                             uint8_t block_len, uint64_t counter,
                                             uint8_t flags, uint8_t out[64])
{
    uint32_t state[16];
    compress_pre(state, cv, block, block_len, counter, flags);
    for (int i = 0; i < 8; i++)
    {
        store32(&out[i * 4], state[i] ^ state[i + 8]);
        store32(&out[(i + 8) * 4], state[i + 8] ^ cv[i]);
    }
}

__device__ void blake3_compress_xof(const uint32_t cv[8],
                                    const uint8_t block[BLAKE3_BLOCK_LEN],
                                    uint8_t block_len, uint64_t counter, uint8_t flags,
                                    uint8_t out[64])
{
    blake3_compress_xof_portable(cv, block, block_len, counter, flags, out);
}

__device__ void blake3_xof_many(const uint32_t cv[8], const uint8_t block[BLAKE3_BLOCK_LEN],
                                uint8_t block_len, uint64_t counter, uint8_t flags, uint8_t out[64],
                                size_t outblocks)
{
    if (outblocks == 0)
    {
        return;
    }
    for (size_t i = 0; i < outblocks; ++i)
    {
        uint8_t private_out[64];
        blake3_compress_xof(cv, block, block_len, counter + i, flags, private_out);
        for (int j = 0; j < 64; j++)
        {
            out[64 * i + j] = private_out[j];
        }
    }
}

__device__ void output_root_bytes(const output_t *self, uint64_t seek, uint8_t *out,
                                  size_t out_len)
{
    if (out_len == 0)
    {
        return;
    }
    uint64_t output_block_counter = seek >> 6;
    size_t offset_within_block = seek & 63;
    uint8_t wide_buf[64];
    if (offset_within_block)
    {
        blake3_compress_xof(self->input_cv, (const uint8_t *)self->block,
                            self->block_len, output_block_counter,
                            self->flags | ROOT, wide_buf);
        const size_t available_bytes = 64 - offset_within_block;
        const size_t bytes = out_len > available_bytes ? available_bytes : out_len;
        for (size_t i = 0; i < bytes; i++)
        {
            out[i] = wide_buf[offset_within_block + i];
        }
        out += bytes;
        out_len -= bytes;
        output_block_counter += 1;
    }
    if (out_len / 64)
    {
        blake3_xof_many(self->input_cv, (const uint8_t *)self->block,
                        self->block_len, output_block_counter, self->flags | ROOT,
                        out, out_len / 64);
    }
    output_block_counter += out_len / 64;
    out += out_len & -64;
    out_len -= out_len & -64;
    if (out_len)
    {
        blake3_compress_xof(self->input_cv, (const uint8_t *)self->block,
                            self->block_len, output_block_counter,
                            self->flags | ROOT, wide_buf);
        for (size_t i = 0; i < out_len; i++)
        {
            out[i] = wide_buf[i];
        }
    }
}

__device__ void blake3_hasher_finalize_seek(const blake3_hasher *self, uint64_t seek,
                                            uint8_t *out, size_t out_len)
{
    if (out_len == 0)
    {
        return;
    }
    if (self->cv_stack_len == 0)
    {
        output_t output = chunk_state_output(&self->chunk);
        output_root_bytes(&output, seek, out, out_len);
        return;
    }
    output_t output;
    size_t cvs_remaining;
    if (chunk_state_len(&self->chunk) > 0)
    {
        cvs_remaining = self->cv_stack_len;
        output = chunk_state_output(&self->chunk);
    }
    else
    {
        cvs_remaining = self->cv_stack_len - 2;
        output = parent_output(&self->cv_stack[cvs_remaining * 32], self->key,
                               self->chunk.flags);
    }
    while (cvs_remaining > 0)
    {
        cvs_remaining -= 1;
        uint8_t parent_block[BLAKE3_BLOCK_LEN];
        for (int i = 0; i < 32; i++)
        {
            parent_block[i] = self->cv_stack[cvs_remaining * 32 + i];
        }
        output_chaining_value(&output, &parent_block[32]);
        output = parent_output(parent_block, self->key, self->chunk.flags);
    }
    output_root_bytes(&output, seek, out, out_len);
}

__device__ void blake3_hasher_finalize(const blake3_hasher *self, uint8_t *out,
                                       size_t out_len)
{
    blake3_hasher_finalize_seek(self, 0, out, out_len);
}

__device__ double MediumComplexNonLinear(double x)
{
    double s, c;
    sincos(x, &s, &c);
    return exp(s + c);
}

__device__ double IntermediateComplexNonLinear(double x)
{
    if (x == PI / 2 || x == 3 * PI / 2)
    {
        return 0; // Avoid singularity
    }
    return sin(x) * sin(x);
}

__device__ double HighComplexNonLinear(double x) { return 1.0 / sqrt(fabs(x) + 1); }

__device__ double ComplexNonLinear(double x)
{
    double transformFactorOne = (x * COMPLEX_TRANSFORM_MULTIPLIER) / 8.0 - floor((x * COMPLEX_TRANSFORM_MULTIPLIER) / 8.0);
    double transformFactorTwo = (x * COMPLEX_TRANSFORM_MULTIPLIER) / 4.0 - floor((x * COMPLEX_TRANSFORM_MULTIPLIER) / 4.0);
    // Same arithmetic as the reference 3x4 branch tree, but with one call site
    // per nonlinear function so diverged threads re-converge before the
    // expensive transcendental code.
    double a = 1 + transformFactorTwo;
    double arg;
    if (transformFactorTwo < 0.25)
        arg = x + a;
    else if (transformFactorTwo < 0.5)
        arg = x - a;
    else if (transformFactorTwo < 0.75)
        arg = x * a;
    else
        arg = x / a;
    if (transformFactorOne < 0.33)
        return MediumComplexNonLinear(arg);
    else if (transformFactorOne < 0.66)
        return IntermediateComplexNonLinear(arg);
    return HighComplexNonLinear(arg);
}

__device__ double TransformFactor(double x)
{
    // Multiplying by 2^-10 is bit-identical to dividing by 1024.0 and avoids
    // an fp64 division.
    const double inv_granularity = 1.0 / 1024.0;
    return x * inv_granularity - floor(x * inv_granularity);
}

__device__ double ForComplex(double forComplex)
{
    double complexValue;
    double rounds = 1.0;

    complexValue = ComplexNonLinear(forComplex);
    while (isnan(complexValue) || isinf(complexValue))
    {
        forComplex *= 0.1;
        if (forComplex <= 0.1)
        {
            return 0.0 * rounds;
        }
        rounds += 1.0;
        complexValue = ComplexNonLinear(forComplex);
    }

    return complexValue * rounds;
}

__device__ inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

__device__ inline uint64_t xoshiro256_next(ulong4 *s)
{
    const uint64_t result = rotl(s->y * 5, 7) * 9;
    const uint64_t t = s->y << 17;
    s->z ^= s->x;
    s->w ^= s->y;
    s->y ^= s->z;
    s->x ^= s->w;
    s->z ^= t;
    s->w = rotl(s->w, 45);
    return result;
}

__device__ void print_hash(unsigned char *hash)
{
    printf("%02x%02x%02x%02x%02x%02x%02x%02x"
           "%02x%02x%02x%02x%02x%02x%02x%02x"
           "%02x%02x%02x%02x%02x%02x%02x%02x"
           "%02x%02x%02x%02x%02x%02x%02x%02x\n",
           hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7],
           hash[8], hash[9], hash[10], hash[11], hash[12], hash[13], hash[14],
           hash[15], hash[16], hash[17], hash[18], hash[19], hash[20], hash[21],
           hash[22], hash[23], hash[24], hash[25], hash[26], hash[27], hash[28],
           hash[29], hash[30], hash[31]);
}

__device__ int compare_target(unsigned char *hash, unsigned char *target)
{
#pragma unroll
    for (size_t i = 0; i < DOMAIN_HASH_SIZE; i++)
    {
        if (hash[i] > target[i])
            return 1;
        if (hash[i] < target[i])
            return -1;
    }
    return 0;
}

// Fixed-point matrix step and lean BLAKE3, shared with the CPU model
// (tools/fastmath/model.c) that measures the fast kernel's error rate.
#include "../hoohash_fast.h"

// Nibble value as double: a constant-cache load instead of an int->fp64
// conversion (which runs at the slow fp64 rate).
__constant__ double NIBBLE_VALUE[16] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                                        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0};

__device__ int HoohashMatrixMultiplication(const double (*__restrict__ mat)[64],
                                           const uint8_t *hashBytes, uint8_t *output,
                                           uint64_t nonce)
{
    double product[64];
    uint8_t scaledValues[32] = {0};
    uint8_t result[32] = {0};
    uint32_t H[8] = {0};
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        H[i] = ((uint32_t)hashBytes[i * 4] << 24) | ((uint32_t)hashBytes[i * 4 + 1] << 16) |
               ((uint32_t)hashBytes[i * 4 + 2] << 8) | (uint32_t)hashBytes[i * 4 + 3];
    }
    double hashMod =
        (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
    double nonceMod = (nonce & 0xFF);
    double divider = 0.0001;
    double multiplier = 1234;
    // vector[2i] = hashBytes[i] >> 4, vector[2i+1] = hashBytes[i] & 0xF, packed
    // high-nibble-first into 4 words so the inner loop shifts nibbles out of a
    // register instead of indexing a local-memory array.
    uint64_t words[4];
#pragma unroll
    for (int q = 0; q < 4; q++)
    {
        uint64_t w = 0;
#pragma unroll
        for (int b = 0; b < 8; b++)
            w = (w << 8) | (uint64_t)hashBytes[q * 8 + b];
        words[q] = w;
    }

    double sw = 0.0;
    for (int i = 0; i < 64; i++)
    {
        double acc = 0.0; // product[i], kept in a register for the whole row
        uint64_t w = 0;
        for (int j = 0; j < 64; j++)
        {
            if ((j & 15) == 0)
                w = words[j >> 4];
            double v = NIBBLE_VALUE[(unsigned)(w >> 60)];
            w <<= 4;
            // Every thread reads the same element: read-only cache broadcast.
            double m = __ldg(&mat[i][j]);
            if (sw <= 0.02)
            {
                double matrixScaledByHash = m * hashMod;
                double matrixScaledByHashAndVector = matrixScaledByHash * v;
                double input = matrixScaledByHashAndVector + nonceMod;
                double transformedInput = ForComplex(input);
                double scaledByVector = transformedInput * v;
                double output = scaledByVector * multiplier;
                acc += output;
            }
            else
            {
                double matrixElementScaledByDivider = m * divider;
                double output = matrixElementScaledByDivider * v;
                acc += output;
            }
            sw = TransformFactor(acc);
        }
        product[i] = acc;
    }
#pragma unroll
    for (int i = 0; i < 64; i += 2)
    {
        uint64_t pval = (uint64_t)product[i] + (uint64_t)product[i + 1];
        scaledValues[i / 2] = (uint8_t)(pval & 0xFF);
    }
#pragma unroll
    for (int i = 0; i < 32; i++)
    {
        result[i] = hashBytes[i] ^ scaledValues[i];
    }
    hf_b3_hash32(result, output);
    return 0;
}

typedef struct CudaResult CudaResult;

// Result struct
struct CudaResult
{
    uint64_t nonce;
    unsigned char hash[32];
};

// Exact kernel (--hoohash-exact): the reference's IEEE FP64 matrix step.
extern "C" __global__ void Hoohash_hash_exact(
    uint64_t start_nonce,
    const unsigned char *previous_header,
    const int64_t *timestamp,
    const double (*__restrict__ matrix)[64],
    unsigned char *target,
    CudaResult *result)
{
    int nonceId = threadIdx.x + blockIdx.x * blockDim.x;
    uint64_t nonce = start_nonce + nonceId;
    // First pass: BLAKE3(header || timestamp || 32 zero bytes || nonce), with
    // the lean register BLAKE3 of hoohash_fast.h (the generic hasher's CV
    // stack cost ~170 registers and a 4 KB stack frame).
    unsigned char first_pass[DOMAIN_HASH_SIZE];
    hf_b3_first_pass(previous_header, (uint64_t)*timestamp, nonce, first_pass);

    unsigned char final_hash[DOMAIN_HASH_SIZE];
    HoohashMatrixMultiplication(matrix, first_pass, final_hash, nonce);
    unsigned char reversed_hash[DOMAIN_HASH_SIZE];
    for (int i = 0; i < DOMAIN_HASH_SIZE; i++)
    {
        reversed_hash[i] = final_hash[DOMAIN_HASH_SIZE - 1 - i];
    }

    if (compare_target(reversed_hash, target) <= 0)
    {
        // Try atomic write if better hash found
        if (atomicCAS((unsigned long long *)&result->nonce, 0ULL, (unsigned long long)nonce) == 0)
        {
            for (int i = 0; i < 32; i++)
            {
                result->hash[i] = final_hash[i];
            }
        }
    }
}

// ---- Fast kernel (default): fixed-point matrix step, ../hoohash_fast.h ----
// Approximate: about 1 hash in 6000 differs from the reference (CPU model,
// tools/fastmath/model.c, which runs the same hf_matrix_step), so the host
// re-checks every hit on the CPU before it submits it. The linear steps use
// no FP64 at all (consumer GPUs run FP64 at 1/32 - 1/64 rate); a nonlinear
// step keeps FP64 only for its input and argument.

// Linear steps per round before the threads that stopped at a nonlinear
// step evaluate it together (see hf_matrix_step).
#ifndef HF_NL_BATCH
#define HF_NL_BATCH 16
#endif

extern "C" __global__ void Hoohash_hash(
    uint64_t start_nonce,
    const unsigned char *previous_header,
    const int64_t *timestamp,
    const double *__restrict__ matrix,
    unsigned char *target,
    CudaResult *result)
{
    // The block's linear-term table, from the job matrix (32 KB).
    __shared__ hf_tab_t tab[4096];
    for (int k = threadIdx.x; k < 4096; k += blockDim.x)
        tab[k] = hf_tab_entry(matrix[k]);
    __syncthreads();

    int nonceId = threadIdx.x + blockIdx.x * blockDim.x;
    uint64_t nonce = start_nonce + nonceId;
    unsigned char first_pass[DOMAIN_HASH_SIZE];
    hf_b3_first_pass(previous_header, (uint64_t)*timestamp, nonce, first_pass);

    uint8_t mixed[DOMAIN_HASH_SIZE];
    hf_matrix_step(matrix, tab, first_pass, nonce, HF_NL_BATCH, mixed);

    unsigned char final_hash[DOMAIN_HASH_SIZE];
    hf_b3_hash32(mixed, final_hash);
    unsigned char reversed_hash[DOMAIN_HASH_SIZE];
    for (int i = 0; i < DOMAIN_HASH_SIZE; i++)
        reversed_hash[i] = final_hash[DOMAIN_HASH_SIZE - 1 - i];

    if (compare_target(reversed_hash, target) <= 0)
    {
        if (atomicCAS((unsigned long long *)&result->nonce, 0ULL, (unsigned long long)nonce) == 0)
        {
            for (int i = 0; i < 32; i++)
                result->hash[i] = final_hash[i];
        }
    }
}

// ---- PEPEPOW: the v1.1.0 matrix step on BLAKE3 of the 80-byte block header ----
// Same as Pepepow_hash in Hoohash.cl: the 32-bit nonce is written big-endian at
// offset 76; the matrix step's nonce is LE32 of those bytes (the CPU miner's
// le32dec of the BE-stored nonce); final_hash is compared without reversal and
// stored byte-reversed, so the host's compare_target() sees final_hash[0] first.
__device__ __forceinline__ void pepepow_first_pass(const unsigned char *header_template, uint32_t nonce32,
                                                   uint8_t first_pass[DOMAIN_HASH_SIZE], uint64_t *nonce_val)
{
    uint8_t header[80];
    for (int i = 0; i < 76; i++)
        header[i] = header_template[i];
    header[76] = (uint8_t)(nonce32 >> 24);
    header[77] = (uint8_t)(nonce32 >> 16);
    header[78] = (uint8_t)(nonce32 >> 8);
    header[79] = (uint8_t)nonce32;
    hf_b3_hash80(header, first_pass);
    *nonce_val = (uint64_t)__byte_perm(nonce32, 0, 0x0123); // byte swap
}

__device__ __forceinline__ void pepepow_report(const uint8_t final_hash[DOMAIN_HASH_SIZE], unsigned char *target,
                                               uint32_t nonce32, CudaResult *result)
{
    if (compare_target((unsigned char *)final_hash, target) <= 0)
    {
        if (atomicCAS((unsigned long long *)&result->nonce, 0ULL, (unsigned long long)nonce32) == 0)
        {
            for (int i = 0; i < 32; i++)
                result->hash[i] = final_hash[DOMAIN_HASH_SIZE - 1 - i];
        }
    }
}

// Fast kernel (default), as Hoohash_hash.
extern "C" __global__ void Pepepow_hash(
    uint64_t start_nonce,
    const unsigned char *header_template,
    const double *__restrict__ matrix,
    unsigned char *target,
    CudaResult *result)
{
    __shared__ hf_tab_t tab[4096];
    for (int k = threadIdx.x; k < 4096; k += blockDim.x)
        tab[k] = hf_tab_entry(matrix[k]);
    __syncthreads();

    uint32_t nonce32 = (uint32_t)(start_nonce + (uint64_t)(threadIdx.x + blockIdx.x * blockDim.x));
    uint8_t first_pass[DOMAIN_HASH_SIZE];
    uint64_t nonce_val;
    pepepow_first_pass(header_template, nonce32, first_pass, &nonce_val);

    uint8_t mixed[DOMAIN_HASH_SIZE], final_hash[DOMAIN_HASH_SIZE];
    hf_matrix_step(matrix, tab, first_pass, nonce_val, HF_NL_BATCH, mixed);
    hf_b3_hash32(mixed, final_hash);
    pepepow_report(final_hash, target, nonce32, result);
}

// Exact kernel (--hoohash-exact), as Hoohash_hash_exact.
extern "C" __global__ void Pepepow_hash_exact(
    uint64_t start_nonce,
    const unsigned char *header_template,
    const double (*__restrict__ matrix)[64],
    unsigned char *target,
    CudaResult *result)
{
    uint32_t nonce32 = (uint32_t)(start_nonce + (uint64_t)(threadIdx.x + blockIdx.x * blockDim.x));
    uint8_t first_pass[DOMAIN_HASH_SIZE];
    uint64_t nonce_val;
    pepepow_first_pass(header_template, nonce32, first_pass, &nonce_val);

    uint8_t final_hash[DOMAIN_HASH_SIZE];
    HoohashMatrixMultiplication(matrix, first_pass, final_hash, nonce_val);
    pepepow_report(final_hash, target, nonce32, result);
}
