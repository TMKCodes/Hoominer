#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL SELECT_ROUNDING_MODE rte
#pragma OPENCL FP_CONTRACT OFF

// HOOHASH_V2=1 builds the Hoohash v2 proposal (github.com/TMKCodes/hoohash,
// branch HoohashV2) instead of v1.1.0: the matrix step uses HooSin / HooCos /
// HooExp (fmod, +, -, * only) and folds all 64 bits of every product into the
// result, and the only kernel is HoohashV2_hash (same arguments as
// Hoohash_hash). Everything else, scheduling and tunables included, is shared.
// The host adds -DHOOHASH_V2=1 for --algorithm hoohashv2.
#ifndef HOOHASH_V2
#define HOOHASH_V2 0
#endif

// HOOHASH_FAST=1 (v1.1.0 only; the host adds it for Hoohash_hash and
// Pepepow_hash unless --hoohash-exact) computes the matrix step in fixed point instead of FP64
// where the result does not need FP64 (see "Fast matrix step" below). It is
// approximate: about 1 hash in 6000 differs from the reference, and the host
// re-checks every hit on the CPU. The linear-term table is then uint
// (units of 2^-22) instead of double.
#ifndef HOOHASH_FAST
#define HOOHASH_FAST 0
#endif
#if HOOHASH_V2
#undef HOOHASH_FAST
#define HOOHASH_FAST 0
#endif
// HOOHASH_R4=1 (fast kernel only): each work item runs four rows of its hash
// at a time (see HoohashMatrixMultiplicationWG4); the host's linear-term
// table then has the interleaved layout described there.
#ifndef HOOHASH_R4
#define HOOHASH_R4 0
#endif
#if !HOOHASH_FAST
#undef HOOHASH_R4
#define HOOHASH_R4 0
#endif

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

__constant uint IV[8] = {0x6A09E667UL, 0xBB67AE85UL, 0x3C6EF372UL,
                         0xA54FF53AUL, 0x510E527FUL, 0x9B05688CUL,
                         0x1F83D9ABUL, 0x5BE0CD19UL};

enum blake3_flags {
  CHUNK_START = 1 << 0,
  CHUNK_END = 1 << 1,
  PARENT = 1 << 2,
  ROOT = 1 << 3,
  KEYED_HASH = 1 << 4,
  DERIVE_KEY_CONTEXT = 1 << 5,
  DERIVE_KEY_MATERIAL = 1 << 6,
};

typedef struct {
  uint cv[8];
  ulong chunk_counter;
  uchar buf[BLAKE3_BLOCK_LEN];
  uchar buf_len;
  uchar blocks_compressed;
  uchar flags;
} blake3_chunk_state;

typedef struct {
  uint key[8];
  blake3_chunk_state chunk;
  uchar cv_stack_len;
  // Inputs here are at most 80 bytes (a single chunk), so no chaining value is
  // ever pushed and cv_stack_len stays 0. The full 55-entry stack (1760 bytes
  // of private memory per work item) is unnecessary.
  uchar cv_stack[2 * BLAKE3_OUT_LEN];
} blake3_hasher;

typedef struct {
  uint input_cv[8];
  ulong counter;
  uchar block[BLAKE3_BLOCK_LEN];
  uchar block_len;
  uchar flags;
} output_t;

__constant uchar MSG_SCHEDULE[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

uint clz_own(ulong x) {
  if (x == 0)
    return 64;
  uint n = 0;
  while (!(x & (1UL << 63))) {
    x <<= 1;
    n++;
  }
  return n;
}

void chunk_state_init(blake3_chunk_state *self, const uint key[8],
                      uchar flags) {
  self->cv[0] = key[0];
  self->cv[1] = key[1];
  self->cv[2] = key[2];
  self->cv[3] = key[3];
  self->cv[4] = key[4];
  self->cv[5] = key[5];
  self->cv[6] = key[6];
  self->cv[7] = key[7];
  self->chunk_counter = 0;
  for (int i = 0; i < BLAKE3_BLOCK_LEN; i++) {
    self->buf[i] = 0;
  }
  self->buf_len = 0;
  self->blocks_compressed = 0;
  self->flags = flags;
}

size_t chunk_state_len(const blake3_chunk_state *self) {
  return (BLAKE3_BLOCK_LEN * (size_t)self->blocks_compressed) +
         ((size_t)self->buf_len);
}

uchar chunk_state_maybe_start_flag(const blake3_chunk_state *self) {
  return (self->blocks_compressed == 0) ? CHUNK_START : 0;
}

output_t make_output(const uint input_cv[8],
                     const uchar block[BLAKE3_BLOCK_LEN], uchar block_len,
                     ulong counter, uchar flags) {
  output_t ret;
  for (int i = 0; i < 8; i++) {
    ret.input_cv[i] = input_cv[i];
  }
  for (int i = 0; i < BLAKE3_BLOCK_LEN; i++) {
    ret.block[i] = block[i];
  }
  ret.block_len = block_len;
  ret.counter = counter;
  ret.flags = flags;
  return ret;
}

output_t chunk_state_output(const blake3_chunk_state *self) {
  uchar block_flags =
      self->flags | chunk_state_maybe_start_flag(self) | CHUNK_END;
  return make_output(self->cv, self->buf, self->buf_len, self->chunk_counter,
                     block_flags);
}

uint load32(const void *src) {
  const uchar *p = (const uchar *)src;
  return ((uint)(p[0]) << 0) | ((uint)(p[1]) << 8) | ((uint)(p[2]) << 16) |
         ((uint)(p[3]) << 24);
}
// __attribute__((noinline))
uint counter_low(ulong counter) { return (uint)counter; }

// __attribute__((noinline))
uint counter_high(ulong counter) { return (uint)(counter >> 32); }

uint rotr32(uint w, uint c) { return (w >> c) | (w << (32 - c)); }

void g(uint *state, size_t a, size_t b, size_t c, size_t d, uint x, uint y) {
  state[a] = state[a] + state[b] + x;
  state[d] = rotr32(state[d] ^ state[a], 16);
  state[c] = state[c] + state[d];
  state[b] = rotr32(state[b] ^ state[c], 12);
  state[a] = state[a] + state[b] + y;
  state[d] = rotr32(state[d] ^ state[a], 8);
  state[c] = state[c] + state[d];
  state[b] = rotr32(state[b] ^ state[c], 7);
}

void round_fn(uint state[16], const uint *msg, size_t round) {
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

void compress_pre(uint state[16], const uint cv[8],
                  const uchar block[BLAKE3_BLOCK_LEN], uchar block_len,
                  ulong counter, uchar flags) {
  if (block_len > BLAKE3_BLOCK_LEN) {
    block_len = BLAKE3_BLOCK_LEN;
  }
  uint block_words[16];
  for (int i = 0; i < 16; i++) {
    block_words[i] = load32(block + 4 * i);
  }
  for (int i = 0; i < 8; i++) {
    state[i] = cv[i];
    state[i + 8] = IV[i];
  }
  state[12] = counter_low(counter);
  state[13] = counter_high(counter);
  state[14] = (uint)block_len;
  state[15] = (uint)flags;
  for (int i = 0; i < 7; i++) {
    round_fn(state, block_words, i);
  }
}

void blake3_compress_in_place_portable(uint cv[8],
                                       const uchar block[BLAKE3_BLOCK_LEN],
                                       uchar block_len, ulong counter,
                                       uchar flags) {
  uint state[16];
  compress_pre(state, cv, block, block_len, counter, flags);
  for (int i = 0; i < 8; i++) {
    cv[i] = state[i] ^ state[i + 8];
  }
}

output_t parent_output(const uchar block[BLAKE3_BLOCK_LEN], const uint key[8],
                       uchar flags) {
  return make_output(key, block, BLAKE3_BLOCK_LEN, 0, flags | PARENT);
}

void blake3_compress_in_place(uint cv[8], const uchar block[BLAKE3_BLOCK_LEN],
                              uchar block_len, ulong counter, uchar flags) {
  blake3_compress_in_place_portable(cv, block, block_len, counter, flags);
}

void store32(uchar *dst, uint w) {
  dst[0] = (uchar)(w >> 0);
  dst[1] = (uchar)(w >> 8);
  dst[2] = (uchar)(w >> 16);
  dst[3] = (uchar)(w >> 24);
}

void store_cv_words(uchar bytes_out[32], uint cv_words[8]) {
  for (int i = 0; i < 8; i++) {
    store32(&bytes_out[i * 4], cv_words[i]);
  }
}

void output_chaining_value(__private const output_t *self,
                           __private uchar cv[32]) {
  uint cv_words[8];
  for (int i = 0; i < 8; i++) {
    cv_words[i] = self->input_cv[i];
  }
  blake3_compress_in_place(cv_words, self->block, self->block_len,
                           self->counter, self->flags);
  store_cv_words(cv, cv_words);
}
// __attribute__((noinline))
uint highest_one(ulong x) {
  if (x == 0ul)
    return 0u;
  // clz(x) is defined for x!=0; return index (1..64)
  return 64u - (uint)clz_own(x);
}

void hasher_merge_cv_stack(blake3_hasher *self, ulong total_len) {
  size_t post_merge_stack_len = (size_t)highest_one(total_len | 1);
  while (self->cv_stack_len > post_merge_stack_len) {
    uchar *parent_node =
        &self->cv_stack[(self->cv_stack_len - 2) * BLAKE3_OUT_LEN];
    output_t output = parent_output(parent_node, self->key, self->chunk.flags);
    output_chaining_value(&output, parent_node);
    self->cv_stack_len -= 1;
  }
}

void hasher_push_cv(blake3_hasher *self, uchar new_cv[BLAKE3_OUT_LEN],
                    ulong chunk_counter) {
  hasher_merge_cv_stack(self, chunk_counter);
  for (int i = 0; i < BLAKE3_OUT_LEN; i++) {
    self->cv_stack[self->cv_stack_len * BLAKE3_OUT_LEN + i] = new_cv[i];
  }
  self->cv_stack_len += 1;
}

size_t chunk_state_fill_buf(blake3_chunk_state *self, const uchar *input,
                            size_t input_len) {
  size_t take = BLAKE3_BLOCK_LEN - ((size_t)self->buf_len);
  if (take > input_len) {
    take = input_len;
  }
  uchar *dest = self->buf + ((size_t)self->buf_len);
  for (size_t i = 0; i < take; i++) {
    dest[i] = input[i];
  }
  self->buf_len += (uchar)take;
  return take;
}

void chunk_state_update(blake3_chunk_state *self, const uchar *input,
                        size_t input_len) {
  if (self->buf_len > 0) {
    size_t take = chunk_state_fill_buf(self, (const uchar *)input, input_len);
    input += take;
    input_len -= take;
    if (input_len > 0) {
      blake3_compress_in_place(
          self->cv, self->buf, BLAKE3_BLOCK_LEN, self->chunk_counter,
          self->flags | chunk_state_maybe_start_flag(self));
      self->blocks_compressed += 1;
      self->buf_len = 0;
      for (int i = 0; i < BLAKE3_BLOCK_LEN; i++) {
        self->buf[i] = 0;
      }
    }
  }
  while (input_len > BLAKE3_BLOCK_LEN) {
    blake3_compress_in_place(self->cv, input, BLAKE3_BLOCK_LEN,
                             self->chunk_counter,
                             self->flags | chunk_state_maybe_start_flag(self));
    self->blocks_compressed += 1;
    input += BLAKE3_BLOCK_LEN;
    input_len -= BLAKE3_BLOCK_LEN;
  }
  chunk_state_fill_buf(self, (const uchar *)input, input_len);
}

void chunk_state_reset(blake3_chunk_state *self, const uint key[8],
                       ulong chunk_counter) {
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
  for (int i = 0; i < BLAKE3_BLOCK_LEN; i++) {
    self->buf[i] = 0;
  }
  self->buf_len = 0;
}
// __attribute__((noinline))
ulong round_down_to_power_of_2(ulong x) {
  if (x == 0ul)
    return 0ul;
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  x |= x >> 32;
  return x - (x >> 1);
}

void hash_one_portable(const uchar *input, size_t blocks, const uint key[8],
                       ulong counter, uchar flags, uchar flags_start,
                       uchar flags_end, uchar out[BLAKE3_OUT_LEN]) {
  uint cv[8];
  for (int i = 0; i < 8; i++) {
    cv[i] = key[i];
  }
  uchar block_flags = flags | flags_start;
  while (blocks > 0) {
    if (blocks == 1) {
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

#if defined(BLAKE3_ENABLE_TREEHASH)

void blake3_hash_many_portable(const uchar *const *inputs, size_t num_inputs,
                               size_t blocks, const uint key[8], ulong counter,
                               bool increment_counter, uchar flags,
                               uchar flags_start, uchar flags_end, uchar *out) {
  while (num_inputs > 0) {
    hash_one_portable(inputs[0], blocks, key, counter, flags, flags_start,
                      flags_end, out);
    if (increment_counter) {
      counter += 1;
    }
    inputs += 1;
    num_inputs -= 1;
    out = &out[BLAKE3_OUT_LEN];
  }
}

void blake3_hash_many(const uchar *const *inputs, size_t num_inputs,
                      size_t blocks, const uint key[8], ulong counter,
                      bool increment_counter, uchar flags, uchar flags_start,
                      uchar flags_end, uchar *out) {
  blake3_hash_many_portable(inputs, num_inputs, blocks, key, counter,
                            increment_counter, flags, flags_start, flags_end,
                            out);
}

size_t compress_parents_parallel(const uchar *child_chaining_values,
                                 size_t num_chaining_values, const uint key[8],
                                 uchar flags, uchar *out) {
  const uchar *parents_array[2];
  size_t parents_array_len = 0;
  while (num_chaining_values - (2 * parents_array_len) >= 2) {
    parents_array[parents_array_len] =
        &child_chaining_values[2 * parents_array_len * BLAKE3_OUT_LEN];
    parents_array_len += 1;
  }
  blake3_hash_many(parents_array, parents_array_len, 1, key, 0, false,
                   flags | PARENT, 0, 0, out);
  if (num_chaining_values > 2 * parents_array_len) {
    for (size_t i = 0; i < BLAKE3_OUT_LEN; i++) {
      out[parents_array_len * BLAKE3_OUT_LEN + i] =
          child_chaining_values[2 * parents_array_len * BLAKE3_OUT_LEN + i];
    }
    return parents_array_len + 1;
  }
  return parents_array_len;
}

size_t blake3_simd_degree(void) { return 1; }

size_t compress_chunks_parallel(const uchar *input, size_t input_len,
                                const uint key[8], ulong chunk_counter,
                                uchar flags, uchar *out) {
  const uchar *chunks_array[1];
  size_t input_position = 0;
  size_t chunks_array_len = 0;
  while (input_len - input_position >= BLAKE3_CHUNK_LEN) {
    chunks_array[chunks_array_len] = &input[input_position];
    input_position += BLAKE3_CHUNK_LEN;
    chunks_array_len += 1;
  }
  blake3_hash_many(chunks_array, chunks_array_len,
                   BLAKE3_CHUNK_LEN / BLAKE3_BLOCK_LEN, key, chunk_counter,
                   true, flags, CHUNK_START, CHUNK_END, out);
  if (input_len > input_position) {
    ulong counter = chunk_counter + (ulong)chunks_array_len;
    blake3_chunk_state chunk_state;
    chunk_state_init(&chunk_state, key, flags);
    chunk_state.chunk_counter = counter;
    chunk_state_update(&chunk_state, &input[input_position],
                       input_len - input_position);
    output_t output = chunk_state_output(&chunk_state);
    output_chaining_value(&output, &out[chunks_array_len * BLAKE3_OUT_LEN]);
    return chunks_array_len + 1;
  }
  return chunks_array_len;
}

size_t left_subtree_len(size_t input_len) {
  size_t full_chunks = (input_len - 1) / BLAKE3_CHUNK_LEN;
  return round_down_to_power_of_2(full_chunks) * BLAKE3_CHUNK_LEN;
}

size_t blake3_compress_subtree_wide(const uchar *input, size_t input_len,
                                    const uint key[8], ulong chunk_counter,
                                    uchar flags, uchar *out, bool use_tbb) {
  if (input_len <= blake3_simd_degree() * BLAKE3_CHUNK_LEN) {
    return compress_chunks_parallel(input, input_len, key, chunk_counter, flags,
                                    out);
  }
  size_t left_input_len = left_subtree_len(input_len);
  size_t right_input_len = input_len - left_input_len;
  const uchar *right_input = &input[left_input_len];
  ulong right_chunk_counter =
      chunk_counter + (ulong)(left_input_len / BLAKE3_CHUNK_LEN);
  uchar cv_array[2 * 2 * BLAKE3_OUT_LEN];
  size_t degree = blake3_simd_degree();
  if (left_input_len > BLAKE3_CHUNK_LEN && degree == 1) {
    degree = 2;
  }
  uchar *right_cvs = &cv_array[degree * BLAKE3_OUT_LEN];
  size_t left_n = blake3_compress_subtree_wide(
      input, left_input_len, key, chunk_counter, flags, cv_array, use_tbb);
  size_t right_n = blake3_compress_subtree_wide(right_input, right_input_len,
                                                key, right_chunk_counter, flags,
                                                right_cvs, use_tbb);
  if (left_n == 1) {
    for (size_t i = 0; i < 2 * BLAKE3_OUT_LEN; i++) {
      out[i] = cv_array[i];
    }
    return 2;
  }
  size_t num_chaining_values = left_n + right_n;
  return compress_parents_parallel(cv_array, num_chaining_values, key, flags,
                                   out);
}

void compress_subtree_to_parent_node(const uchar *input, size_t input_len,
                                     const uint key[8], ulong chunk_counter,
                                     uchar flags, uchar out[2 * BLAKE3_OUT_LEN],
                                     bool use_tbb) {
  uchar cv_array[2 * BLAKE3_OUT_LEN];
  size_t num_cvs = blake3_compress_subtree_wide(
      input, input_len, key, chunk_counter, flags, cv_array, use_tbb);
  for (size_t i = 0; i < 2 * BLAKE3_OUT_LEN; i++) {
    out[i] = cv_array[i];
  }
}

#endif

void blake3_hasher_update_base(blake3_hasher *self, __private void *input,
                               size_t input_len, bool use_tbb) {
  (void)use_tbb;
  if (input_len == 0) {
    return;
  }
  chunk_state_update(&self->chunk, (const uchar *)input, input_len);
}

void hasher_init_base(blake3_hasher *self, uint key[8], uchar flags) {
  for (int i = 0; i < 8; i++) {
    self->key[i] = key[i];
  }
  chunk_state_init(&self->chunk, key, flags);
  self->cv_stack_len = 0;
}

void blake3_hasher_init(blake3_hasher *self) {
  uint local_IV[8];
  for (int i = 0; i < 8; i++) {
    local_IV[i] = IV[i];
  }
  hasher_init_base(self, local_IV, 0);
}

void blake3_hasher_update(blake3_hasher *self, __private void *input,
                          ulong input_len) {
  bool use_tbb = false;
  blake3_hasher_update_base(self, input, input_len, use_tbb);
}

void blake3_compress_xof_portable(uint cv[8], uchar block[BLAKE3_BLOCK_LEN],
                                  uchar block_len, ulong counter, uchar flags,
                                  uchar out[64]) {
  uint state[16];
  compress_pre(state, cv, block, block_len, counter, flags);
  for (int i = 0; i < 8; i++) {
    store32(&out[i * 4], state[i] ^ state[i + 8]);
    store32(&out[(i + 8) * 4], state[i + 8] ^ cv[i]);
  }
}

void blake3_compress_xof(uint cv[8], uchar block[BLAKE3_BLOCK_LEN],
                         uchar block_len, ulong counter, uchar flags,
                         uchar out[64]) {
  blake3_compress_xof_portable(cv, block, block_len, counter, flags, out);
}

void blake3_xof_many(uint cv[8], uchar block[BLAKE3_BLOCK_LEN], uchar block_len,
                     ulong counter, uchar flags, uchar out[64],
                     size_t outblocks) {
  if (outblocks == 0) {
    return;
  }
  for (size_t i = 0; i < outblocks; ++i) {
    uchar private_out[64];
    blake3_compress_xof(cv, block, block_len, counter + i, flags, private_out);
    for (int j = 0; j < 64; j++) {
      out[64 * i + j] = private_out[j];
    }
  }
}

void output_root_bytes(__private output_t *self, ulong seek,
                       __private uchar *out, size_t out_len) {
  if (out_len == 0) {
    return;
  }
  ulong output_block_counter = seek >> 6;
  size_t offset_within_block = (size_t)(seek & 63ul);
  uchar wide_buf[64];
  if (offset_within_block) {
    blake3_compress_xof(self->input_cv, (uchar *)self->block, self->block_len,
                        output_block_counter, self->flags | ROOT, wide_buf);
    size_t available_bytes = 64 - offset_within_block;
    size_t bytes = out_len > available_bytes ? available_bytes : out_len;
    for (size_t i = 0; i < bytes; i++) {
      out[i] = wide_buf[offset_within_block + i];
    }
    out += bytes;
    out_len -= bytes;
    output_block_counter += 1;
  }
  if (out_len / 64) {
    blake3_xof_many(self->input_cv, (uchar *)self->block, self->block_len,
                    output_block_counter, self->flags | ROOT, out,
                    out_len / 64);
  }
  output_block_counter += out_len / 64;
  out += out_len & -64;
  out_len -= out_len & -64;
  if (out_len) {
    blake3_compress_xof(self->input_cv, (uchar *)self->block, self->block_len,
                        output_block_counter, self->flags | ROOT, wide_buf);
    for (size_t i = 0; i < out_len; i++) {
      out[i] = wide_buf[i];
    }
  }
}

void blake3_hasher_finalize_seek(blake3_hasher *self, ulong seek, uchar *out,
                                 size_t out_len) {
  if (out_len == 0) {
    return;
  }
  if (self->cv_stack_len == 0) {
    output_t output = chunk_state_output(&self->chunk);
    output_root_bytes(&output, seek, out, out_len);
    return;
  }
  output_t output;
  size_t cvs_remaining;
  if (chunk_state_len(&self->chunk) > 0) {
    cvs_remaining = self->cv_stack_len;
    output = chunk_state_output(&self->chunk);
  } else {
    cvs_remaining = self->cv_stack_len - 2;
    output = parent_output(&self->cv_stack[cvs_remaining * 32], self->key,
                           self->chunk.flags);
  }
  while (cvs_remaining > 0) {
    cvs_remaining -= 1;
    uchar parent_block[BLAKE3_BLOCK_LEN];
    for (int i = 0; i < 32; i++) {
      parent_block[i] = self->cv_stack[cvs_remaining * 32 + i];
    }
    output_chaining_value(&output, &parent_block[32]);
    output = parent_output(parent_block, self->key, self->chunk.flags);
  }
  output_root_bytes(&output, seek, out, out_len);
}

void blake3_hasher_finalize(blake3_hasher *self, uchar *out, size_t out_len) {
  blake3_hasher_finalize_seek(self, 0, out, out_len);
}

// Lean BLAKE3 for this kernel's fixed-size inputs (one chunk, chunk counter
// 0): the compression function of blake3_compress_in_place_portable on words
// held in registers (fully unrolled rounds, no byte buffers or hasher state),
// which keeps the work item's private state small (the generic hasher's
// buffers made the compiler spill ~100 VGPRs under the 64-VGPR cap).
// b3_compress_words(cv, m, len, flags): cv = the first 8 output words of
// compressing block m (16 little-endian words, zero-padded past len bytes)
// with chaining value cv, counter 0. For a one-chunk input of n <= 1024
// bytes, BLAKE3's 32-byte hash is: cv = IV; compress each full 64-byte block
// but the last (flags CHUNK_START on the first); compress the last block with
// its length and CHUNK_END | ROOT (plus CHUNK_START if it is the only one);
// the hash is cv as little-endian bytes (the first 32 bytes of the root XOF
// output, as blake3_hasher_finalize writes them).
#define B3_ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))
#define B3_G(a, b, c, d, x, y)                                                   \
  {                                                                              \
    a = a + b + (x);                                                             \
    d = B3_ROTR(d ^ a, 16);                                                      \
    c = c + d;                                                                   \
    b = B3_ROTR(b ^ c, 12);                                                      \
    a = a + b + (y);                                                             \
    d = B3_ROTR(d ^ a, 8);                                                       \
    c = c + d;                                                                   \
    b = B3_ROTR(b ^ c, 7);                                                       \
  }

inline void b3_iv(uint cv[8]) {
  cv[0] = 0x6A09E667u; cv[1] = 0xBB67AE85u; cv[2] = 0x3C6EF372u; cv[3] = 0xA54FF53Au;
  cv[4] = 0x510E527Fu; cv[5] = 0x9B05688Cu; cv[6] = 0x1F83D9ABu; cv[7] = 0x5BE0CD19u;
}

inline void b3_compress_words(uint cv[8], const uint min[16], uint block_len,
                              uint flags) {
  uint m[16];
  for (int i = 0; i < 16; i++)
    m[i] = min[i];
  uint s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3];
  uint s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
  uint s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
  uint s12 = 0u, s13 = 0u, s14 = block_len, s15 = flags; // counter 0
#pragma unroll
  for (int r = 0; r < 7; r++) {
    B3_G(s0, s4, s8, s12, m[0], m[1]);
    B3_G(s1, s5, s9, s13, m[2], m[3]);
    B3_G(s2, s6, s10, s14, m[4], m[5]);
    B3_G(s3, s7, s11, s15, m[6], m[7]);
    B3_G(s0, s5, s10, s15, m[8], m[9]);
    B3_G(s1, s6, s11, s12, m[10], m[11]);
    B3_G(s2, s7, s8, s13, m[12], m[13]);
    B3_G(s3, s4, s9, s14, m[14], m[15]);
    // Message permutation between rounds: m'[i] = m[P[i]] with
    // P = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8}, so round r
    // uses MSG_SCHEDULE[r] (P applied r times).
    uint t0 = m[2], t1 = m[6], t2 = m[3], t3 = m[10];
    uint t4 = m[7], t5 = m[0], t6 = m[4], t7 = m[13];
    uint t8 = m[1], t9 = m[11], t10 = m[12], t11 = m[5];
    uint t12 = m[9], t13 = m[14], t14 = m[15], t15 = m[8];
    m[0] = t0; m[1] = t1; m[2] = t2; m[3] = t3;
    m[4] = t4; m[5] = t5; m[6] = t6; m[7] = t7;
    m[8] = t8; m[9] = t9; m[10] = t10; m[11] = t11;
    m[12] = t12; m[13] = t13; m[14] = t14; m[15] = t15;
  }
  cv[0] = s0 ^ s8; cv[1] = s1 ^ s9; cv[2] = s2 ^ s10; cv[3] = s3 ^ s11;
  cv[4] = s4 ^ s12; cv[5] = s5 ^ s13; cv[6] = s6 ^ s14; cv[7] = s7 ^ s15;
}

// BLAKE3 of the 32 bytes in (one block), written to out.
inline void b3_hash32(const uchar in[32], uchar out[32]) {
  uint m[16], cv[8];
  for (int i = 0; i < 8; i++)
    m[i] = (uint)in[4 * i] | ((uint)in[4 * i + 1] << 8) |
           ((uint)in[4 * i + 2] << 16) | ((uint)in[4 * i + 3] << 24);
  for (int i = 8; i < 16; i++)
    m[i] = 0u;
  b3_iv(cv);
  b3_compress_words(cv, m, 32u, CHUNK_START | CHUNK_END | ROOT);
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 4; j++)
      out[4 * i + j] = (uchar)(cv[i] >> (8 * j));
}

void ConvertBytesToUint32Array(uint *H, uchar *bytes) {
  for (int i = 0; i < 8; i++) {
    H[i] = ((uint)bytes[i * 4] << 24) | ((uint)bytes[i * 4 + 1] << 16) |
           ((uint)bytes[i * 4 + 2] << 8) | (uint)bytes[i * 4 + 3];
  }
}

double MediumComplexNonLinear(double x) {
  double sin_x, cos_x;
  sin_x = sincos(x, &cos_x);
  return exp(sin_x + cos_x);
}

double IntermediateComplexNonLinear(double x) {
  if (x == PI / 2 || x == 3 * PI / 2) {
    return 0; // Avoid singularity
  }
  return sin(x) * sin(x);
}

// IEEE division and square root without the special-case steps, for operands
// where those steps are identities (AMD only; elsewhere plain / and sqrt).
// The compiler lowers fp64 n / d to
//   ds = div_scale(d, d, n); r = rcp(ds); e = fma(-ds, r, 1); r = fma(r, e, r);
//   e = fma(-ds, r, 1); r = fma(r, e, r); ns, vcc = div_scale(n, d, n);
//   q = ns * r; t = fma(-ds, q, ns); q = div_fmas(t, r, q); div_fixup(q, d, n)
// and sqrt(s) to a scale-by-2^256 test for s < 2^-767, rsq + 2 Newton steps
// (the fmas below), the inverse scale and a class test that returns s for
// +0 / +inf. Per the RDNA ISA definitions, div_scale returns its first
// operand with vcc = 0 unless n or d is 0, d or n / d is denormal, 1 / d is
// denormal, exp(n) - exp(d) >= 768 or n's biased exponent is <= 53;
// div_fmas with vcc = 0 is fma; div_fixup returns q for finite nonzero
// operands whose quotient neither overflows nor underflows. So for the
// operands below, these sequences are the same operations on the same values
// as / and sqrt, and give the same bits:
// - x / a: a = RN(1 + t2) in [1.75, 2] (t2 >= 0.75); x = mat * hashMod * v +
//   nonceMod is +0 or >= 2.3e-4 (smallest nonzero mat is 1e6 / (2^32 - 1)) and
//   < 2^57. For x = +0, / gives +0 via div_fixup; here q = +0, t = +0, +0.
// - 1 / sqrt(|arg| + 1): s = |arg| + 1 is in [1, 2^59), so no sqrt scaling and
//   no class case; 1 / g has d = g in [1, 2^30) and a normal quotient.
#if defined(__AMDGCN__) || defined(__AMDGPU__)
inline double hoohash_div_plain(double n, double d) {
  double r = __builtin_amdgcn_rcp(d);
  double e = fma(-d, r, 1.0);
  r = fma(r, e, r);
  e = fma(-d, r, 1.0);
  r = fma(r, e, r);
  double q = n * r;
  double t = fma(-d, q, n);
  return fma(t, r, q);
}
inline double hoohash_sqrt_plain(double s) {
  double y = __builtin_amdgcn_rsq(s);
  double g = s * y;
  double h = y * 0.5;
  double r = fma(-h, g, 0.5);
  g = fma(g, r, g);
  h = fma(h, r, h);
  double d = fma(-g, g, s);
  g = fma(d, h, g);
  d = fma(-g, g, s);
  return fma(d, h, g);
}
#define HOOHASH_DIV_XA(n, d) hoohash_div_plain(n, d)
// Fast kernel only: the same with one Newton step on a reciprocal seed, and
// the seed from fp32 (v_rcp_f32 at full rate instead of the fp64 v_rcp_f64):
// d truncated to fp32 by its bits (d in [1.75, 2) here: a normal float), and
// the fp32 reciprocal widened by its bits. Measured on gfx1032 for x / a in
// the ranges above (x = mat * hashMod * v + nonceMod, a in [1.75, 2)): equal
// to the IEEE quotient in 100,663,296 of 100,663,296 cases, as was one Newton
// step on rcp_f64 (no Newton step: 63% wrong). Not proven; a wrong quotient
// only makes that hash wrong, and the host re-checks every hit on the CPU.
inline double hoohash_div_fast(double n, double d) {
  float df = as_float((uint)(as_ulong(d) >> 29) - (896u << 23));
  double r = as_double(((ulong)as_uint(native_recip(df)) + (896ul << 23)) << 29);
  r = fma(r, fma(-d, r, 1.0), r);
  double q = n * r;
  return fma(fma(-d, q, n), r, q);
}
#define HOOHASH_DIV_XA_FAST(n, d) hoohash_div_fast(n, d)
#define HOOHASH_RSQRT1(x) hoohash_div_plain(1.0, hoohash_sqrt_plain(fabs(x) + 1))
#else
#define HOOHASH_DIV_XA(n, d) ((n) / (d))
#define HOOHASH_DIV_XA_FAST(n, d) ((n) / (d))
#define HOOHASH_RSQRT1(x) (1.0 / sqrt(fabs(x) + 1))
#endif

double HighComplexNonLinear(double x) { return HOOHASH_RSQRT1(x); }

#if HOOHASH_V2
// Hoohash v2: the reference's sin / cos / exp are HooSin / HooCos / HooExp,
// built from fmod, +, -, * only, so every IEEE FP64 implementation gives the
// same bits. Same constants and operation order as HooReduce, HooSinPoly,
// HooCosPoly and HooExp in hoohash_v2.c (src/hoohash_v2.c in Hoominer).
// - fmod is exact (the remainder is representable; OpenCL requires 0 ulp), +,
//   -, * are correctly rounded (round to nearest even, see the pragmas above).
// - No FMA: FP_CONTRACT is off, and each Horner step's multiply and add are
//   separate statements besides, so they are not fused even by a compiler that
//   ignores the pragma (clang fuses only within one expression by default).
#define HOO_TWO_PI 0x1.921fb54442d18p+2 // 2*pi rounded to double
#define HOO_PI 0x1.921fb54442d18p+1     // pi rounded to double
// Correctly rounded 1/n!
#define HOO_INV_F2 0x1.0000000000000p-1
#define HOO_INV_F3 0x1.5555555555555p-3
#define HOO_INV_F4 0x1.5555555555555p-5
#define HOO_INV_F5 0x1.1111111111111p-7
#define HOO_INV_F6 0x1.6c16c16c16c17p-10
#define HOO_INV_F7 0x1.a01a01a01a01ap-13
#define HOO_INV_F8 0x1.a01a01a01a01ap-16
#define HOO_INV_F9 0x1.71de3a556c734p-19
#define HOO_INV_F10 0x1.27e4fb7789f5cp-22
#define HOO_INV_F11 0x1.ae64567f544e4p-26
#define HOO_INV_F12 0x1.1eed8eff8d898p-29
#define HOO_INV_F13 0x1.6124613a86d09p-33
#define HOO_INV_F14 0x1.93974a8c07c9dp-37
#define HOO_INV_F15 0x1.ae7f3e733b81fp-41
#define HOO_INV_F16 0x1.ae7f3e733b81fp-45
#define HOO_INV_F17 0x1.952c77030ad4ap-49
#define HOO_INV_F18 0x1.6827863b97d97p-53
#define HOO_INV_F19 0x1.2f49b46814157p-57
#define HOO_INV_F20 0x1.e542ba4020225p-62
#define HOO_INV_F21 0x1.71b8ef6dcf572p-66
#define HOO_INV_F22 0x1.0ce396db7f853p-70
#define HOO_INV_F23 0x1.761b41316381ap-75
#define HOO_INV_F24 0x1.f2cf01972f578p-80
#define HOO_INV_F25 0x1.3f3ccdd165fa9p-84
// One Horner step: a = a * x + c (HOO_MA) or a = a * x - c (HOO_MS), two roundings.
#define HOO_MA(a, x, c) { a = a * (x); a = a + (c); }
#define HOO_MS(a, x, c) { a = a * (x); a = a - (c); }

// x reduced to [-pi, pi): fmod(x, 2pi) (+ 2pi if negative) - pi.
inline double HooReduce(double x) {
  double t = fmod(x, HOO_TWO_PI);
  if (t < 0.0) {
    t = t + HOO_TWO_PI;
  }
  return t - HOO_PI;
}

// sin(u), Taylor series to u^25.
inline double HooSinPoly(double u) {
  double u2 = u * u;
  double s = HOO_INV_F25;
  HOO_MS(s, u2, HOO_INV_F23)
  HOO_MA(s, u2, HOO_INV_F21)
  HOO_MS(s, u2, HOO_INV_F19)
  HOO_MA(s, u2, HOO_INV_F17)
  HOO_MS(s, u2, HOO_INV_F15)
  HOO_MA(s, u2, HOO_INV_F13)
  HOO_MS(s, u2, HOO_INV_F11)
  HOO_MA(s, u2, HOO_INV_F9)
  HOO_MS(s, u2, HOO_INV_F7)
  HOO_MA(s, u2, HOO_INV_F5)
  HOO_MS(s, u2, HOO_INV_F3)
  HOO_MA(s, u2, 1.0)
  return s * u;
}

// cos(u), Taylor series to u^24.
inline double HooCosPoly(double u) {
  double u2 = u * u;
  double c = HOO_INV_F24;
  HOO_MS(c, u2, HOO_INV_F22)
  HOO_MA(c, u2, HOO_INV_F20)
  HOO_MS(c, u2, HOO_INV_F18)
  HOO_MA(c, u2, HOO_INV_F16)
  HOO_MS(c, u2, HOO_INV_F14)
  HOO_MA(c, u2, HOO_INV_F12)
  HOO_MS(c, u2, HOO_INV_F10)
  HOO_MA(c, u2, HOO_INV_F8)
  HOO_MS(c, u2, HOO_INV_F6)
  HOO_MA(c, u2, HOO_INV_F4)
  HOO_MS(c, u2, HOO_INV_F2)
  HOO_MA(c, u2, 1.0)
  return c;
}

// exp(y), Taylor series to y^20 (y = HooSin + HooCos, |y| <= ~1.42).
inline double HooExp(double y) {
  double e = HOO_INV_F20;
  HOO_MA(e, y, HOO_INV_F19)
  HOO_MA(e, y, HOO_INV_F18)
  HOO_MA(e, y, HOO_INV_F17)
  HOO_MA(e, y, HOO_INV_F16)
  HOO_MA(e, y, HOO_INV_F15)
  HOO_MA(e, y, HOO_INV_F14)
  HOO_MA(e, y, HOO_INV_F13)
  HOO_MA(e, y, HOO_INV_F12)
  HOO_MA(e, y, HOO_INV_F11)
  HOO_MA(e, y, HOO_INV_F10)
  HOO_MA(e, y, HOO_INV_F9)
  HOO_MA(e, y, HOO_INV_F8)
  HOO_MA(e, y, HOO_INV_F7)
  HOO_MA(e, y, HOO_INV_F6)
  HOO_MA(e, y, HOO_INV_F5)
  HOO_MA(e, y, HOO_INV_F4)
  HOO_MA(e, y, HOO_INV_F3)
  HOO_MA(e, y, HOO_INV_F2)
  HOO_MA(e, y, 1.0)
  HOO_MA(e, y, 1.0)
  return e;
}
#endif

// The reference computes y = x * 1e-6, t1 = y/8 - floor(y/8),
// t2 = y/4 - floor(y/4), a = 1 + t2, and branches on t1 < 0.33, t1 < 0.66 and
// t2 < 0.25 / 0.5 / 0.75. Here only y is fp64; t1, t2 and a come from y's bits
// with integer ops (fp64 runs at 1/16 rate; these were 12 fp64 ops per call).
// Exact for every finite y >= 0 (x >= 0: all its terms are >= 0):
// - y = m * 2^(e-52), so y/8 = m * 2^(e-55). For e >= -9 its lowest bit is
//   >= 2^-64, so P = (m << (e + 9)) mod 2^64 is exactly t1 * 2^64 (bits shifted
//   out are integer parts; for e + 9 >= 64, y/8 is an integer and P = 0).
// - 0.33 = C * 2^-54 and 0.66 = D * 2^-53 (53-bit C, D), so t1 < 0.33 is the
//   exact integer test P < C << 10 = 0x547AE147AE147C00, and t1 < 0.66 is
//   P < D << 11 = 0xA8F5C28F5C28F800.
// - y/4 = 2 * (y/8), so Q = (P << 1) mod 2^64 is exactly t2 * 2^64; t2 < k/4
//   is Q >> 62 < k.
// - a = RN(1 + Q * 2^-64): the doubles in [1, 2) are 2^-52 apart, so the
//   fraction is Q >> 12, rounded to nearest even on bit 11 (round) and bits
//   0-10 (sticky); a carry out of the fraction gives 2.0 (exponent + 1),
//   which is RN as well.
// - e < -9 (y < 2^-9): y/8 < 0.33 and y/4 < 0.25 with floor 0, so
//   t1 < 0.33, t2 < 0.25 and a = 1 + y/4 (y * 0.25 rounds like y / 4.0).
//   This includes y = 0. Rare, so a branch.
// - x - a == x + (-a) (IEEE subtraction), so the first two branches share an add.
// Checked on the CPU against the reference arithmetic on 2e6 inputs: realistic x
// (mat * hashMod * v + nonceMod), y next to every threshold, rounding ties,
// tiny y and every exponent.
double ComplexNonLinear(double x) {
  double y = x * COMPLEX_TRANSFORM_MULTIPLIER;
  ulong yb = as_ulong(y);
  int sh = (int)((yb >> 52) & 0x7FFul) - 1023 + 9;
  ulong m = (yb & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  ulong P = sh < 64 ? m << (uint)sh : 0ul;
  ulong Q = P << 1;
  uint q2 = (uint)(Q >> 62);
  ulong frac = Q >> 12;
  ulong inc = (Q >> 11) & ((Q & 0x7FFul) != 0ul ? 1ul : frac) & 1ul;
  double a = as_double(0x3FF0000000000000ul + frac + inc);
  bool one33 = P < 0x547AE147AE147C00ul;
  bool one66 = P < 0xA8F5C28F5C28F800ul;
  if (sh < 0) {
    a = 1.0 + y * 0.25;
    q2 = 0u;
    one33 = true;
    one66 = true;
  }
  // Same arithmetic as the reference 3x4 branch tree, but with one call site
  // per nonlinear function: work items that take different argument branches
  // re-converge before the expensive transcendental code.
  double arg;
  if (q2 < 2u) {
    arg = x + as_double(as_ulong(a) | ((ulong)q2 << 63)); // x + a or x - a
  } else if (q2 == 2u) {
    arg = x * a;
  } else {
    arg = HOOHASH_DIV_XA(x, a);
  }
  // Medium (exp(sin+cos)) and Intermediate (sin^2) share one sincos, so a wave
  // with lanes in both runs the expensive argument reduction once, not twice.
  // Exact: OCML sin(x) and sincos(x) run the same reduction and kernels, so
  // they agree bit for bit (checked on 1.7e8 arguments, 0 mismatches).
  if (one66) {
#if HOOHASH_V2
    // v2, as V2MediumComplexNonLinear / V2IntermediateComplexNonLinear: one
    // reduction r = HooReduce(arg) shared by both.
    // Medium: HooExp(HooSin + HooCos) = HooExp(-HooSinPoly(r) - HooCosPoly(r)).
    // Intermediate: HooSin(arg)^2 with HooSin(arg) = -HooSinPoly(r).
    double r = HooReduce(arg);
    double sp = HooSinPoly(r);
    if (one33) {
      return HooExp(-sp - HooCosPoly(r));
    }
#else
    double cos_x;
    double sin_x = sincos(arg, &cos_x);
    if (one33) {
      return exp(sin_x + cos_x);
    }
#endif
    // arg == PI / 2 || arg == 3 * PI / 2 as an integer compare: equal finite
    // nonzero doubles have equal bits.
    if (as_ulong(arg) == as_ulong(PI / 2) || as_ulong(arg) == as_ulong(3 * PI / 2)) {
      return 0; // Avoid singularity
    }
#if HOOHASH_V2
    double s = -sp;
    return s * s;
#else
    return sin_x * sin_x;
#endif
  }
  return HighComplexNonLinear(arg);
}

double TransformFactor(double x) {
  // Multiplying by 2^-10 is bit-identical to dividing by 1024.0 (power-of-two
  // scaling rounds the same real value), and avoids an fp64 division.
  const double inv_granularity = 1.0 / 1024.0;
  return x * inv_granularity - floor(x * inv_granularity);
}

// Exactly `TransformFactor(x) <= 0.02` for x >= 0, with integer ops only.
// x/1024 is exact (power-of-two scaling) and y - floor(y) is exact for y >= 0,
// so the reference test is the exact real comparison
//   (x mod 1024) <= 1024 * double(0.02) = 0x147AE147AE147B * 2^-48.
// x = M * 2^(e-52) = (M << (e-4)) * 2^-48, so in 48-bit fixed point both sides
// are integers and x mod 1024 is the low 58 bits of M << (e-4). Shifted-out
// bits are multiples of 2^64, so they do not change the value mod 2^58.
// e < 4 means x < 16 < 20.48, which always passes (this includes 0 and -0).
inline bool hoohash_nl_needed(double x) {
  ulong b = as_ulong(x);
  int e = (int)((b >> 52) & 0x7FFul) - 1023;
  ulong m = (b & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  uint sh = (uint)clamp(e - 4, 0, 63);
  ulong r = (m << sh) & 0x3FFFFFFFFFFFFFFul;
  return e < 4 || r <= 0x147AE147AE147Bul;
}

// Same test for 0 <= x < 2^62 (used for row sums, < 2^23), in 6 VALU on AMD
// instead of 9: shift by e + 2 instead of e - 4, so the reduction mod 2^58
// becomes the natural wrap mod 2^64 and the compare moves to C << 6:
// - e >= 4: m << (e + 2) mod 2^64 = ((m << (e - 4)) mod 2^58) << 6 (r < 2^58,
//   so the << 6 neither wraps nor changes the order): r <= C iff that <= C << 6.
// - -2 <= e < 4: x < 16 always passes, and indeed m << (e + 2) < 2^58 <
//   C << 6 (= 20.48 * 2^54).
// - e < -2 (x < 0.25, including +0 and denormals): s = 0, m < 2^53 < C << 6.
// s = sub_sat(ebits, 1021) = max(ebits - 1021, 0) is e + 2 for e >= -2 and
// 0 below (one v_sub_nc_u32 with clamp; it was max(ebits, 1021) + 3, which
// is the same mod 64 since 1024 = 0 mod 64); the shift uses only the low 6
// bits of its count (OpenCL masks it to log2(64) bits, and v_lshlrev_b64 does
// the same). x >= 0, so hi >> 20 is ebits.
// CPU check against the reference TransformFactor(x) <= 0.02: 4.25e6 inputs
// (uniform, tiny, +-40 ulps around 1024k + {0, 20, 20.48, 21}), no mismatch.
inline bool hoohash_nl_needed23(double x) {
  uint hi = as_uint2(x).y, lo = as_uint2(x).x;
  uint s = sub_sat(hi >> 20, 1021u);
  ulong m = ((ulong)((hi & 0xFFFFFu) | 0x100000u) << 32) | lo;
  return (m << s) <= (0x147AE147AE147Bul << 6);
}

// The reference retries with forComplex * 0.1 while the result is NaN or inf,
// and returns complexValue * rounds. That never happens here: every input is
// finite (mat <= 1e6, hashMod < 2^32, v <= 15, nonceMod <= 255), every
// argument derived from it is finite (a = 1 + t2 is in [1, 2)), sin/cos of a
// finite argument are finite, exp(sin + cos) is in [e^-1.5, e^1.5], sin^2 is in
// [0, 1] and 1 / sqrt(|x| + 1) is in (0, 1]. So the loop body is unreachable
// and rounds stays 1.0 (x * 1.0 == x). Dropping it removes a second inlined
// copy of the whole ComplexNonLinear code. (The CPU reference would loop
// forever in that case, since it never recomputes the value.) The same holds
// for v2: HooReduce maps a finite argument into [-pi, pi), where the sin / cos
// polynomials stay within ~1e-14 of sin / cos, so HooExp's argument is in
// [-1.42, 1.42], where its polynomial is within ~1e-15 of exp (in [0.24, 4.12]),
// and HooSin^2 is in [0, 1]. These ranges also keep every term >= 0 and the
// row-sum bound below (< 2^23) valid.
double ForComplex(double forComplex) { return ComplexNonLinear(forComplex); }

#if HOOHASH_FAST
// ---- Fast matrix step (fixed point) ----
// The same arithmetic as algorithms/GPU/hoohash_fast.h (CUDA and the CPU model
// tools/fastmath/model.c, which measures the error rate); keep them in step.
// Per hash, row i adds 64 terms to product[i] (0 <= product < 2^23), and
// product[i] reaches the result only through TransformFactor(product) <= 0.02,
// i.e. (product mod 1024) <= 20.48, after every step, and floor(product) mod
// 256 at the row end. So the row sum is p = product * 2^22 mod 2^32 (a uint
// that wraps at 1024 by itself): the test is p <= HF_THR and the row value
// p >> 22. The host's table holds each linear term (mat * 0.0001) * v in
// units of 2^-22, rounded.
// The nonlinear term keeps the reference's FP64 for the input, t1 / t2, the
// branch and the argument a (chaotic: one ulp of a changes sin(a)); then a *
// 2/pi mod 4 is exact in integers, sin + cos = sqrt(2) sin(a + pi/4) and
// sin^2 = (1 - cos 2a) / 2 are one fixed-point polynomial each, exp is a
// polynomial for 2^w, and 1 / sqrt(|a| + 1) is an fp32 rsqrt for |a| >= 2^40
// (the term is then < 0.02), the reference's FP64 below that.
// CPU model, 2e6 random hashes: 0.017% differ from the reference.
#define HF_FRAC_BITS 22
#define HF_THR 85899345u // floor(20.48 * 2^22)

// Bits of 2/pi after 3 zero words: {0, 0, 0, 0xA2F9836E, 0x4E441529, 0xFC2757D1,
// 0xF534DDC0, 0xDB629599} (hf_reduce selects the words it needs).
// sin(pi/2 t) = t P(t^2), cos(pi/2 t) = C(t^2), |t| <= 1/2, scaled by
// sqrt(2) log2(e) (MED) or -1/2 (INT); coefficients 0, 1 in Q61, 2..5 in Q31.
#define HF_MED_S0 7389910001098968064L
#define HF_MED_S1 -3038978677915912704L
#define HF_MED_S2 349170497
#define HF_MED_S3 -20512935
#define HF_MED_S4 702906
#define HF_MED_S5 -15569
#define HF_MED_C0 4704562822716394496L
#define HF_MED_C1 -5804021742459899904L
#define HF_MED_C2 1111444209
#define HF_MED_C3 -91412566
#define HF_MED_C4 4027275
#define HF_MED_C5 -108883
#define HF_INT_S0 -1811004864519230976L
#define HF_INT_S1 744745899213588224L
#define HF_INT_S2 -85569306
#define HF_INT_S3 5026993
#define HF_INT_S4 -172257
#define HF_INT_S5 3815
#define HF_INT_C0 -1152921504606780288L
#define HF_INT_C1 1422359894478705920L
#define HF_INT_C2 -272375559
#define HF_INT_C3 22401978
#define HF_INT_C4 -986942
#define HF_INT_C5 26683
// 2^w = 1 + w L(w), |w| <= 1/2: L0 in Q62, L1..L7 in Q31.
#define HF_EXP_L0 3196577161246549504L
#define HF_EXP_L1 515882496
#define HF_EXP_L2 119194167
#define HF_EXP_L3 20654774
#define HF_EXP_L4 2863338
#define HF_EXP_L5 330795
#define HF_EXP_L6 32876
#define HF_EXP_L7 2830

// floor(g * u / 2^32), 0 <= u < 2^31.
inline long hf_mul64u31(long g, uint u) {
  return (long)(int)(g >> 32) * (long)(int)u + (long)mul_hi((uint)g, u);
}
// floor(v * t / 2^32), signed t.
inline long hf_mul64s32(long v, int t) {
  uint vl = (uint)v;
  long lo = (long)mul_hi(vl, (uint)t) - (t < 0 ? (long)vl : 0L);
  return (long)(int)(v >> 32) * (long)t + lo;
}

// (a * 2/pi mod 4) * 2^62 mod 2^64 for |a| < 2^59 (bits ab): the 96 bits of
// 2/pi at weights 2^-(e-1) .. 2^-(e+94) (e = E - 1075) times the mantissa,
// bits 32..95 of the product; error < 2^-41 in a * 2/pi. |a| < 2^-42: 0.
inline ulong hf_reduce(ulong ab) {
  uint E = (uint)(ab >> 52) & 0x7FFu;
  ulong m = (ab & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  uint p = E - 981u, w = p >> 5, s = 32u - (p & 31u);
  w = E < 981u ? 0u : w; // in bounds; the result is replaced below
  // HF_2PI_BITS[w .. w + 3] by selects (a per-lane load sat on the eval's
  // critical path): |a| < 2^57 (x < 2^57, a < 2), so E <= 1079 and w <= 3.
  uint b0 = w == 3u ? 0xA2F9836Eu : 0u;
  uint b1 = w == 3u ? 0x4E441529u : (w == 2u ? 0xA2F9836Eu : 0u);
  uint b2 = w == 3u ? 0xFC2757D1u : (w == 2u ? 0x4E441529u : (w == 1u ? 0xA2F9836Eu : 0u));
  uint b3 = w == 3u ? 0xF534DDC0u : (w == 2u ? 0xFC2757D1u : (w == 1u ? 0x4E441529u : 0xA2F9836Eu));
  uint c2 = (uint)(upsample(b0, b1) >> s);
  uint c1 = (uint)(upsample(b1, b2) >> s);
  uint c0 = (uint)(upsample(b2, b3) >> s);
  uint m1 = (uint)(m >> 32), m0 = (uint)m;
  ulong Q = (ulong)mul_hi(m0, c0) + (ulong)m0 * c1 + (ulong)m1 * c0 + ((ulong)(m0 * c2 + m1 * c1) << 32);
  Q = (ab >> 63) ? 0ul - Q : Q;
  return E < 981u ? 0ul : Q;
}

// scale * sin(pi/2 y) in Q61, y = Q 2^-62 mod 4; scale sqrt(2) log2(e) (med)
// or -1/2. Coefficients are selected per lane, so Medium and Intermediate
// lanes share one code path.
inline long hf_sinq(ulong Q, bool med) {
  uint qd = (uint)((Q + 0x2000000000000000ul) >> 62);
  long f = (long)(Q - ((ulong)qd << 62));
  int t = (int)(f >> 30);
  uint at = t < 0 ? 0u - (uint)t : (uint)t;
  uint tau = mul_hi(at, at);
  bool c = (qd & 1u) != 0u;
  int a5 = med ? (c ? HF_MED_C5 : HF_MED_S5) : (c ? HF_INT_C5 : HF_INT_S5);
  int a4 = med ? (c ? HF_MED_C4 : HF_MED_S4) : (c ? HF_INT_C4 : HF_INT_S4);
  int a3 = med ? (c ? HF_MED_C3 : HF_MED_S3) : (c ? HF_INT_C3 : HF_INT_S3);
  int a2 = med ? (c ? HF_MED_C2 : HF_MED_S2) : (c ? HF_INT_C2 : HF_INT_S2);
  long a1 = med ? (c ? HF_MED_C1 : HF_MED_S1) : (c ? HF_INT_C1 : HF_INT_S1);
  long a0 = med ? (c ? HF_MED_C0 : HF_MED_S0) : (c ? HF_INT_C0 : HF_INT_S0);
  int h = a4 + mul_hi(a5, (int)tau);
  h = a3 + mul_hi(h, (int)tau);
  h = a2 + mul_hi(h, (int)tau);
  long g = a1 + (((long)h * (long)(int)tau) >> 2);
  long v = a0 + hf_mul64u31(g, tau);
  v = c ? v : hf_mul64s32(v, t);
  return (qd & 2u) ? -v : v;
}

// 2^z in Q60 for z in Q61, |z| <= 2.05.
inline ulong hf_exp2_q61(long z) {
  int n = (int)((z + 0x1000000000000000L) >> 61);
  int w = (int)((z - ((long)n << 61)) >> 29);
  int h = HF_EXP_L6 + mul_hi(HF_EXP_L7, w);
  h = HF_EXP_L5 + mul_hi(h, w);
  h = HF_EXP_L4 + mul_hi(h, w);
  h = HF_EXP_L3 + mul_hi(h, w);
  h = HF_EXP_L2 + mul_hi(h, w);
  h = HF_EXP_L1 + mul_hi(h, w);
  long L = HF_EXP_L0 + (((long)h * (long)w) >> 1);
  ulong e = (ulong)(0x4000000000000000L + hf_mul64s32(L, w));
  return e >> (uint)(2 - n);
}

// round(F 2^-60 * M 2^22) mod 2^32, M < 2^15.
inline uint hf_term(ulong F, uint M) {
  ulong hi = (ulong)(uint)(F >> 32) * M;
  ulong lo = (ulong)(uint)F * M + 0x2000000000ul;
  return (uint)((hi + (lo >> 32)) >> 6);
}

// ForComplex(x) * v * 1234 in units of 2^-22 (mod 2^32), v = 1..15. t1, t2,
// a and the argument as in ComplexNonLinear above (exact).
uint hf_forcomplex_term(double x, uint v) {
  double y = x * COMPLEX_TRANSFORM_MULTIPLIER;
  ulong yb = as_ulong(y);
  int sh = (int)((yb >> 52) & 0x7FFul) - 1023 + 9;
  ulong m = (yb & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  ulong P = sh < 64 ? m << (uint)sh : 0ul;
  ulong Qt = P << 1;
  uint q2 = (uint)(Qt >> 62);
  ulong frac = Qt >> 12;
  ulong inc = (Qt >> 11) & ((Qt & 0x7FFul) != 0ul ? 1ul : frac) & 1ul;
  double a = as_double(0x3FF0000000000000ul + frac + inc);
  bool one33 = P < 0x547AE147AE147C00ul;
  bool one66 = P < 0xA8F5C28F5C28F800ul;
  if (sh < 0) {
    a = 1.0 + y * 0.25;
    q2 = 0u;
    one33 = true;
    one66 = true;
  }
  uint M = v * 1234u;
  ulong xb = as_ulong(x);
  if (!one66 && xb >= 0x4280000000000000ul) {
    // High with x >= 2^41, so |arg| >= 2^40 for every branch (a < 2): the
    // term (< 0.02) needs arg only to ~2^-22 relative, so fp32 from x and a
    // truncated to 24 bits (x +- a is x to 2^-40). Sorted High waves skip the
    // fp64 argument entirely.
    float xf = as_float((uint)(xb >> 29) - (896u << 23));
    float af = as_float((uint)(as_ulong(a) >> 29) - (896u << 23));
    float d = q2 < 2u ? xf : (q2 == 2u ? xf * af : xf * native_recip(af));
    return (uint)(native_rsqrt(d) * ((float)M * 4194304.0f) + 0.5f);
  }
  double arg;
  if (q2 < 3u) {
    // x + a, x - a or x * a in one fp64 op: fma(x, 1, +-a) and fma(x, a, +0)
    // round once, like the add and the multiply (arg is never 0).
    bool mul = q2 == 2u;
    arg = fma(x, mul ? a : 1.0, mul ? 0.0 : as_double(as_ulong(a) | ((ulong)q2 << 63)));
  } else {
    arg = HOOHASH_DIV_XA_FAST(x, a);
  }
  ulong ab = as_ulong(arg);
  ulong F;
  if (one66) {
    // Medium: exp(sin + cos) = 2^(log2(e) sqrt(2) sin(a + pi/4)), y + 1/2.
    // Intermediate: sin^2 = 1/2 + (-cos(2a) / 2), 2y + 1.
    ulong Q = hf_reduce(ab);
    ulong Qin = one33 ? Q + 0x2000000000000000ul : (Q << 1) + 0x4000000000000000ul;
    long s = hf_sinq(Qin, one33);
    if (one33) {
      F = hf_exp2_q61(s);
    } else {
      long s2 = 0x1000000000000000L + s;
      F = s2 > 0 ? (ulong)s2 >> 1 : 0ul;
      // arg == PI / 2 || arg == 3 * PI / 2 (the reference returns 0)
      if (ab == as_ulong(PI / 2) || ab == as_ulong(3 * PI / 2))
        F = 0ul;
    }
    return hf_term(F, M);
  }
  ulong aa = ab & 0x7FFFFFFFFFFFFFFFul;
  if (aa >= 0x4270000000000000ul) { // |a| >= 2^40
    float d = as_float((uint)(aa >> 29) - (896u << 23)); // |a| truncated to fp32
    return (uint)(native_rsqrt(d) * ((float)M * 4194304.0f) + 0.5f);
  }
  double r = HOOHASH_RSQRT1(arg);
  return (uint)(ulong)(r * (double)M * 4194304.0 + 0.5);
}

typedef uint hq_acc_t; // row sum, units of 2^-22 mod 2^32
typedef uint hq_tab_t; // linear-term table entry
#define HQ_ACC0 0u
#define HQ_NL(a) ((a) <= HF_THR)
#define HQ_ROWP(a) ((a) >> HF_FRAC_BITS)
// Byte offset of table entry 16 k + v from K = k << 7.
#define HQ_TAB_OFF(K, v) (((K) >> 1) | ((v) << 2))
// A queue entry's term (the eval stage stores the uint in the double's bits).
#define HQ_ENT_TERM(e) ((uint)as_ulong(e))
#else
typedef double hq_acc_t;
typedef double hq_tab_t;
#define HQ_ACC0 0.0
#define HQ_NL(a) hoohash_nl_needed23(a)
#define HQ_ROWP(a) HQ_ROW_VALUE(as_uint2(a).y, as_uint2(a).x)
#define HQ_TAB_OFF(K, v) ((K) | ((v) << 3))
#define HQ_ENT_TERM(e) (e)
#endif

ulong rotl(const ulong x, int k) { return (x << k) | (x >> (64 - k)); }

ulong xoshiro256_next(__global ulong4 *s) {
  // Unpack the ulong4 state
  ulong s0 = s->x;
  ulong s1 = s->y;
  ulong s2 = s->z;
  ulong s3 = s->w;

  const ulong result = rotl(s1 * 5, 7) * 9;

  const ulong t = s1 << 17;

  s2 ^= s0;
  s3 ^= s1;
  s1 ^= s2;
  s0 ^= s3;
  s2 ^= t;
  s3 = rotl(s3, 45);

  s->x = s0;
  s->y = s1;
  s->z = s2;
  s->w = s3;

  return result;
}

void print_hash(uchar *hash) {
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

int compare_target(uchar *hash, __global uchar *target) {
  for (size_t i = 0; i < DOMAIN_HASH_SIZE; i++) {
    if (hash[i] > target[i])
      return 1;
    if (hash[i] < target[i])
      return -1;
  }
  return 0;
}

// Nibble value as double; a constant-cache load instead of an int->fp64
// conversion (which runs at the slow fp64 rate on most GPUs).
__constant double NIBBLE_VALUE[16] = {0.0, 1.0, 2.0,  3.0,  4.0,  5.0,  6.0,  7.0,
                                      8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0};

// Lanes of a wave advance through the 4096-step chain independently. The
// cheap linear step runs in a loop that a lane leaves as soon as it needs the
// expensive nonlinear step; the nonlinear step then runs once for all lanes
// that are waiting. Without this, a wave runs the nonlinear code whenever any
// one lane needs it (~48% of steps for 32 lanes at ~2% per lane).
// NL_BATCH is for the per-work-item path (the fallback for work-groups above
// HOOHASH_WG_MAX, or with -DHOOHASH_WG_PATH=0), in both kernels. Any value
// >= 1 is exact (scheduling only); 0 would never advance lanes that do not
// need the nonlinear step, so the kernel would hang.
#ifndef NL_BATCH
#define NL_BATCH 32
#endif
#if NL_BATCH < 1
#error "NL_BATCH must be >= 1"
#endif

#define HOOHASH_STEPS 4096u

// Nibble k&63 of the hash: vector[2i] = hashBytes[i] >> 4, vector[2i+1] = & 0xF.
inline uint hoohash_nibble(uint k, ulong w0, ulong w1, ulong w2, ulong w3) {
  uint q = (k >> 4) & 3u;
  ulong w = q == 0 ? w0 : (q == 1 ? w1 : (q == 2 ? w2 : w3));
  return (uint)(w >> (60u - 4u * (k & 15u))) & 15u;
}

// (ulong)x mod 2^64 for finite 0 <= x < 2^64 (truncation), read from the bits.
// Only the low byte is used, and (a + b) & 0xFF depends only on the low bytes
// of a and b. Avoids the fp64 -> u64 conversion, which is ~5 slow fp64 ops.
// x = m * 2^(e-52); e < 0 means x < 1, so the result is 0 (also for -0).
inline ulong hoohash_trunc_u64(double x) {
  ulong b = as_ulong(x);
  int e = (int)((b >> 52) & 0x7FFul) - 1023;
  ulong m = (b & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  // Right shift only: a row sum is < 2^23 (see HOOHASH_ADVANCE_WG).
  ulong t = m >> (uint)clamp(52 - e, 0, 63);
  return e < 0 ? 0ul : t;
}

#if HOOHASH_V2
// v2: scaledValues[r] folds all 64 bits of a = bits(product[2r]) and
// b = bits(product[2r + 1]): v = a ^ rotl(b, 32); v ^= v >> 32; v ^= v >> 16;
// v ^= v >> 8; low byte. That byte is the XOR of all 8 bytes of v, which is
// the XOR of all 16 bytes of a and b (the rotation only reorders b's bytes).
// So a row is folded to the 32-bit hi ^ lo of its bits at its end, and a row
// pair's byte is the XOR of the 4 bytes of (fold(a) ^ fold(b)).
inline ulong hoohash_row_value(double x) {
  uint2 w = as_uint2(x);
  return (ulong)(w.x ^ w.y);
}
inline uint hoohash_fold8(uint x) {
  x ^= x >> 16;
  x ^= x >> 8;
  return x & 0xFFu;
}
#define HOOHASH_PAIR_BYTE(a, b) ((ulong)hoohash_fold8((uint)((a) ^ (b))))
#else
// v1.1.0: scaledValues[r] = ((ulong)product[2r] + (ulong)product[2r + 1]) & 0xFF.
#define hoohash_row_value(x) hoohash_trunc_u64(x)
#define HOOHASH_PAIR_BYTE(a, b) (((a) + (b)) & 0xFFul)
#endif

// After the step at k: end of row -> fold product[i] into the scaled bytes.
inline void hoohash_advance(uint *k, double *acc, ulong *prev, ulong *s0,
                            ulong *s1, ulong *s2, ulong *s3) {
  uint kk = *k;
  if ((kk & 63u) == 63u) {
    ulong p = hoohash_row_value(*acc);
    if (kk & 64u) {
      ulong b = HOOHASH_PAIR_BYTE(*prev, p);
      *s0 = (*s0 << 8) | (*s1 >> 56);
      *s1 = (*s1 << 8) | (*s2 >> 56);
      *s2 = (*s2 << 8) | (*s3 >> 56);
      *s3 = (*s3 << 8) | b;
    } else {
      *prev = p;
    }
    *acc = 0.0;
  }
  *k = kk + 1u;
}

// mat:     the job matrix (only read on the rare nonlinear path).
// mat_tab: mat_tab[16 * k + v] = (mat[k] * 0.0001) * v for v = 0..15, the
//          reference's linear term with the same two IEEE roundings,
//          precomputed on the host once per job (512 KB), read on the hot path.
//          The host allocates one more row (16 doubles, zero) after it, so the
//          work-group loop may prefetch "step 4096" without a bound check.
// batch:   linear steps per round (NL_BATCH, >= 1).
#if HOOHASH_FAST
// Fast version (see "Fast matrix step"): the same schedule, fixed-point sums.
void HoohashMatrixMultiplication(__global const double *restrict mat,
                                 __global const hq_tab_t *restrict mat_tab,
                                 const uchar *hashBytes, uchar *output,
                                 ulong nonce, const uint batch) {
  __private uchar result[32];
  uint H[8];
  for (int i = 0; i < 8; i++) {
    H[i] = ((uint)hashBytes[i * 4] << 24) | ((uint)hashBytes[i * 4 + 1] << 16) |
           ((uint)hashBytes[i * 4 + 2] << 8) | (uint)hashBytes[i * 4 + 3];
  }
  double hashMod =
      (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
  double nonceMod = (nonce & 0xFF);
  ulong words[4];
  for (int q = 0; q < 4; q++) {
    ulong w = 0;
    for (int b = 0; b < 8; b++) {
      w = (w << 8) | (ulong)hashBytes[q * 8 + b];
    }
    words[q] = w;
  }
  ulong w0 = words[0], w1 = words[1], w2 = words[2], w3 = words[3];

  ulong s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  uint prev = 0;
  uint acc = 0u; // product[k >> 6] * 2^22 mod 2^32
  bool nl = true;
  uint k = 0;
  while (k < HOOHASH_STEPS) {
    for (uint it = 0; it < batch && k < HOOHASH_STEPS; it++) {
      uint nib = hoohash_nibble(k, w0, w1, w2, w3);
      // v == 0 nonlinear steps add +0, the table's entry for v = 0.
      if (nl && nib != 0u)
        break;
#if HOOHASH_R4
      // The four-row layout: column J = k mod 1024, chain r = k / 1024.
      acc += mat_tab[((((k & 1023u) << 4) | nib) << 2) | (k >> 10)];
#else
      acc += mat_tab[16u * k + nib];
#endif
      nl = HQ_NL(acc);
      if ((k & 63u) == 63u) {
        uint p = HQ_ROWP(acc);
        if (k & 64u) {
          ulong b = (ulong)((prev + p) & 0xFFu);
          s0 = (s0 << 8) | (s1 >> 56);
          s1 = (s1 << 8) | (s2 >> 56);
          s2 = (s2 << 8) | (s3 >> 56);
          s3 = (s3 << 8) | b;
        } else {
          prev = p;
        }
        acc = 0u;
      }
      k++;
    }
    if (k < HOOHASH_STEPS && nl) {
      uint nib = hoohash_nibble(k, w0, w1, w2, w3);
      double input = (mat[k] * hashMod) * NIBBLE_VALUE[nib] + nonceMod;
      acc += hf_forcomplex_term(input, nib);
      nl = HQ_NL(acc);
      if ((k & 63u) == 63u) {
        uint p = HQ_ROWP(acc);
        if (k & 64u) {
          ulong b = (ulong)((prev + p) & 0xFFu);
          s0 = (s0 << 8) | (s1 >> 56);
          s1 = (s1 << 8) | (s2 >> 56);
          s2 = (s2 << 8) | (s3 >> 56);
          s3 = (s3 << 8) | b;
        } else {
          prev = p;
        }
        acc = 0u;
      }
      k++;
    }
  }
  for (int i = 0; i < 8; i++) {
    result[i] = hashBytes[i] ^ (uchar)(s0 >> (56 - 8 * i));
    result[8 + i] = hashBytes[8 + i] ^ (uchar)(s1 >> (56 - 8 * i));
    result[16 + i] = hashBytes[16 + i] ^ (uchar)(s2 >> (56 - 8 * i));
    result[24 + i] = hashBytes[24 + i] ^ (uchar)(s3 >> (56 - 8 * i));
  }
  b3_hash32(result, output);
}
#else
void HoohashMatrixMultiplication(__global const double *restrict mat,
                                 __global const hq_tab_t *restrict mat_tab,
                                 const uchar *hashBytes, uchar *output,
                                 ulong nonce, const uint batch) {
  __private uchar result[32];
  uint H[8];
  for (int i = 0; i < 8; i++) {
    H[i] = ((uint)hashBytes[i * 4] << 24) | ((uint)hashBytes[i * 4 + 1] << 16) |
           ((uint)hashBytes[i * 4 + 2] << 8) | (uint)hashBytes[i * 4 + 3];
  }
  double hashMod =
      (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
  double nonceMod = (nonce & 0xFF);
  double multiplier = 1234;
  ulong words[4];
  for (int q = 0; q < 4; q++) {
    ulong w = 0;
    for (int b = 0; b < 8; b++) {
      w = (w << 8) | (ulong)hashBytes[q * 8 + b];
    }
    words[q] = w;
  }
  ulong w0 = words[0], w1 = words[1], w2 = words[2], w3 = words[3];

  ulong s0 = 0, s1 = 0, s2 = 0, s3 = 0, prev = 0;
  double acc = 0.0; // product[k >> 6]
  bool nl = true; // TransformFactor(0.0) <= 0.02
  uint k = 0;
  while (k < HOOHASH_STEPS) {
    for (uint it = 0; it < batch && k < HOOHASH_STEPS; it++) {
      uint nib = hoohash_nibble(k, w0, w1, w2, w3);
      // A nonlinear step with v == 0 adds ForComplex(nonceMod) * 0 * 1234 =
      // +0 (ForComplex is finite and >= 0 for nonceMod in [0, 255]), the same
      // as the linear formula mat_scaled * 0, so it stays in this loop.
      if (nl && nib != 0u)
        break;
      double out = mat_tab[16u * k + nib];
      acc += out;
      nl = hoohash_nl_needed(acc);
      hoohash_advance(&k, &acc, &prev, &s0, &s1, &s2, &s3);
    }
    if (k < HOOHASH_STEPS && nl) {
      double v = NIBBLE_VALUE[hoohash_nibble(k, w0, w1, w2, w3)];
      double matrixScaledByHash = mat[k] * hashMod;
      double matrixScaledByHashAndVector = matrixScaledByHash * v;
      double input = matrixScaledByHashAndVector + nonceMod;
      double transformedInput = ForComplex(input);
      double scaledByVector = transformedInput * v;
      double out = scaledByVector * multiplier;
      acc += out;
      nl = hoohash_nl_needed(acc);
      hoohash_advance(&k, &acc, &prev, &s0, &s1, &s2, &s3);
    }
  }
  for (int i = 0; i < 8; i++) {
    result[i] = hashBytes[i] ^ (uchar)(s0 >> (56 - 8 * i));
    result[8 + i] = hashBytes[8 + i] ^ (uchar)(s1 >> (56 - 8 * i));
    result[16 + i] = hashBytes[16 + i] ^ (uchar)(s2 >> (56 - 8 * i));
    result[24 + i] = hashBytes[24 + i] ^ (uchar)(s3 >> (56 - 8 * i));
  }
  b3_hash32(result, output);
}
#endif

// Work-group version of the matrix step. The nonlinear step is shared by the
// whole work-group instead of each wave: lanes that need it queue their
// ForComplex input in local memory, bucketed by which nonlinear function it
// will take (Medium | Intermediate | High), and the work-group evaluates the
// queue densely packed. Waves then get full lanes of mostly one function,
// instead of running every function's code for a few lanes each. Exact:
// ForComplex runs unchanged on the same input; the bucket only decides which
// lane computes it.
// Larger work-groups fill the nonlinear queue more densely. Tuned on an
// RX 6600 XT (RDNA2, gfx1032) with the harness: 128 3.59, 256 5.52,
// 384 6.09, 512 6.25, 768 6.36 MH/s (at 80 VGPRs); 1024 at 64 VGPRs 6.66
// (two 1024-item work-groups per WGP: 16 waves/SIMD and 2 x 56 KB of LDS).
// The kernel declares its size with amdgpu_flat_work_group_size and the host
// uses the kernel's CL_KERNEL_WORK_GROUP_SIZE, above the device default 256.
// This tuning applies when the host passes -DHOOHASH_RDNA=1 (gfx10xx-gfx12xx);
// other AMD GPUs (GCN/CDNA: wave64, 64 KB LDS per CU) and other vendors keep
// 256 and no register cap. Override with -DHOOHASH_WG_MAX / -DHOOHASH_MAX_VGPR.
//
// Tunables (all exact for any value in range: they change scheduling and
// code generation only, never the arithmetic of a hash):
//   HOOHASH_WG_MAX    1..1024  work items per work-group the LDS queue holds
//                              (~60.25 * HOOHASH_WG_MAX + 64 bytes of LDS, or
//                              62 * HOOHASH_WG_MAX + 64 with HOOHASH_R4); larger
//                              work-groups take the per-work-item path.
//   HOOHASH_WG_LIMIT  1..1024  largest work-group declared to the AMD compiler
//                              (amdgpu_flat_work_group_size, which sets
//                              CL_KERNEL_WORK_GROUP_SIZE); default HOOHASH_WG_MAX.
//                              The host never launches more than this, nor
//                              more than HOOHASH_WG_MAX unless this is set.
//   HOOHASH_WG_PATH   0 / 1    0 compiles out the work-group path: every
//                              work-group takes the per-work-item path.
//   NL_BATCH_WG       >= 1     linear steps between work-group nonlinear phases
//                              (default; the nl_batch_wg kernel argument
//                              overrides it when non-zero).
//   NL_BATCH          >= 1     the same for the per-work-item path.
//   HOOHASH_MAX_VGPR  0, 1..   AMD register cap (0 = none).
//   HOOHASH_RDNA      0 / 1    selects the defaults above, nothing else.
#if (defined(__AMDGCN__) || defined(__AMDGPU__)) && defined(HOOHASH_RDNA) && HOOHASH_RDNA
#define HOOHASH_TUNE_RDNA 1
#else
#define HOOHASH_TUNE_RDNA 0
#endif
#ifndef HOOHASH_WG_MAX
#if HOOHASH_TUNE_RDNA
#define HOOHASH_WG_MAX 1024
#else
#define HOOHASH_WG_MAX 256
#endif
#endif
#ifndef HOOHASH_WG_LIMIT
#define HOOHASH_WG_LIMIT HOOHASH_WG_MAX
#endif
#ifndef HOOHASH_WG_PATH
#define HOOHASH_WG_PATH 1
#endif
#if HOOHASH_WG_MAX < 1 || HOOHASH_WG_MAX > 1024 || HOOHASH_WG_LIMIT < 1 || HOOHASH_WG_LIMIT > 1024
#error "HOOHASH_WG_MAX and HOOHASH_WG_LIMIT must be in 1..1024"
#endif
// After the step at k, work-group path: at the end of a row, fold product[i]
// into the result bytes. The reference's scaledValues[r] =
// ((ulong)product[2r] + (ulong)product[2r + 1]) & 0xFF needs only the low byte
// of floor(product). A row sum is at most 64 terms of at most
// 15 * 1234 * e^sqrt(2) < 76200 (linear terms <= 1500), so 0 <= acc < 2^23:
// with acc = M * 2^(E - 1075), floor(acc) = (M >> 30) >> (1045 - E) for
// 1023 <= E <= 1045 and 0 for E < 1023 (acc < 1). M >> 30 < 2^23 is one funnel
// shift of the high and low words. Without a branch: the shift is
// 1045 - max(E, 1014), which is 1045 - E for E >= 1023 and 23..31 below, where
// (M >> 30) >> 23..31 = 0 (M >> 30 < 2^23; also for acc = 0, E = 0, where the
// implicit bit makes it 2^22). The bytes collect in cur (the newest in the
// low byte) and every 4 row pairs cur is shifted into the result words
// w0..w7 (big-endian result bytes), so most row ends cost a few VALU ops.
// K = k << SH (the linear loop keeps k << 7, see below); SH = 0 is k itself.
// The tests use K1 = (k + 1) << SH: k ends a row iff (k + 1) & 63 == 0, the
// row is odd iff (k + 1) & 64 == 0 there, and k & 511 == 511 iff
// (k + 1) & 511 == 0. So the loop keeps only one copy of its step counter.
// HQ_ROW_VALUE(hi, lo) is what a row contributes, from acc's high / low words,
// and HQ_PAIR_BYTE the row pair's result byte: v1 the floor(acc) above (acc >= 0,
// so hi >> 20 is the biased exponent) and the low byte of the sum; v2 the
// 32-bit fold hi ^ lo and the XOR of the 4 bytes of both folds (see
// hoohash_row_value), which needs no bound on acc.
#if HOOHASH_V2
#define HQ_ROW_VALUE(hi, lo) ((hi) ^ (lo))
#define HQ_PAIR_BYTE(a, b) hoohash_fold8((a) ^ (b))
#else
#define HQ_ROW_VALUE(hi, lo) \
  ((((((hi) & 0xFFFFFu) | 0x100000u) << 2) | ((lo) >> 30)) >> (1045u - max((hi) >> 20, 1014u)))
#define HQ_PAIR_BYTE(a, b) (((a) + (b)) & 0xFFu)
#endif
#define HOOHASH_ADVANCE_WG_S(K, SH)                                              \
  {                                                                              \
    uint K1_ = (K) + (1u << (SH));                                               \
    if ((K1_ & (63u << (SH))) == 0u) {                                           \
      uint p_ = HQ_ROWP(acc);                                                    \
      uint ncur_ = (cur << 8) | HQ_PAIR_BYTE(prev, p_);                          \
      bool odd_ = (K1_ & (64u << (SH))) == 0u;                                   \
      cur = odd_ ? ncur_ : cur;                                                  \
      prev = p_; /* read at the next odd row only after the even row sets it */ \
      if ((K1_ & (511u << (SH))) == 0u) {                                        \
        w0 = w1; w1 = w2; w2 = w3; w3 = w4;                                      \
        w4 = w5; w5 = w6; w6 = w7; w7 = cur;                                     \
      }                                                                          \
      acc = HQ_ACC0;                                                             \
    }                                                                            \
    (K) = K1_;                                                                   \
  }
#define HOOHASH_ADVANCE_WG() HOOHASH_ADVANCE_WG_S(k, 0)

// Linear steps between nonlinear phases. RDNA at 1024 items (harness):
// 10 6.54, 12 6.65, 14 6.74, 16 6.67, 20 6.24 MH/s; after the linear-loop
// table and VALU trims: 12 7.46, 13 7.6, 14 7.53, 15 7.43; 256 items: 16 best.
// Any value >= 1 is exact; 0 would never advance lanes that do not need the
// nonlinear step, so the work-group would loop forever. This is the default:
// the kernel argument nl_batch_wg overrides it when non-zero, so the host's
// auto-tuner can try values without recompiling (a runtime loop bound
// measured the same as the constant, 7.54 vs 7.55 MH/s).
#ifndef NL_BATCH_WG
#if HOOHASH_TUNE_RDNA && HOOHASH_R4
#define NL_BATCH_WG 12 // four-row path, 1024 items: 8 22.2, 12 22.4 (before later changes), 13 slower
#elif HOOHASH_TUNE_RDNA
#define NL_BATCH_WG 13
#else
#define NL_BATCH_WG 16
#endif
#endif
#if NL_BATCH_WG < 1
#error "NL_BATCH_WG must be >= 1"
#endif

// Speculative High entries a batch can hold (see the dense pass).
#define HOOHASH_SPEC_H ((HOOHASH_WG_MAX + 3) / 4)

// Entry regions: [0, WG_MAX) holds Medium entries from the bottom and
// Intermediate entries from the top, [WG_MAX, 2 WG_MAX) High entries, then
// HOOHASH_SPEC_H speculative High entries (HQ_SPH(i)). Slots are < 4096.
#define HQ_SPH(i) (2u * HOOHASH_WG_MAX + (i))
#define HQ_ENTRIES (2 * HOOHASH_WG_MAX + HOOHASH_SPEC_H)

// Wave priority (AMD s_setprio; scheduling only, nothing elsewhere).
#if defined(__AMDGCN__) || defined(__AMDGPU__)
#define HQ_PRIO(p) __builtin_amdgcn_s_setprio(p)
#else
#define HQ_PRIO(p)
#endif

// Hash-word layout in hoohash_nl_queue.hw (see HoohashMatrixMultiplicationWG).
#if HOOHASH_WG_MAX == 1024
#define HQ_HW_STRIDE 256u
#define HQ_HW_LANE(l) (((l) & 255u) | (((l) >> 8) << 11))
#else
#define HQ_HW_STRIDE ((uint)HOOHASH_WG_MAX)
#define HQ_HW_LANE(l) (l)
#endif

#if HOOHASH_R4
// Queue capacity of the four-row path: HQ4_QLIM queued entries per batch (at
// most 4 per work item; a wave whose entries do not fit waits for the next
// batch), plus at most one speculative entry per queued one, so HQ4_CAP =
// 2 * HQ4_QLIM always holds both.
#define HQ4_QLIM ((uint)HOOHASH_WG_MAX)
#define HQ4_CAP (2u * HQ4_QLIM)
typedef struct {
  // Queue descriptors (hashMod << 32 | nonceMod << 22 | k << 10 | lid), which
  // the dense pass overwrites with the ForComplex input (double bits) and the
  // evaluating lane with the step's term.
  ulong u[HQ4_CAP];
  uint hw[8][HOOHASH_WG_MAX]; // hash words per lane, as in the one-row path
  ushort perm[2 * HQ4_CAP];   // bucket regions (M up, I down | H) -> entry
  ushort sp[HQ4_CAP];         // entry -> its speculative next-step entry (0xFFFF: none)
  uchar nb[HQ4_CAP];          // each entry's nibble v
  uint cnt[2][8];             // per parity: M, I, H, speculative, I with division, -, active, queued
} hoohash_nl_queue4;
#endif
typedef struct {
  // ForComplex inputs in the regions above. The evaluating lane overwrites
  // each entry with ForComplex(input) * v * 1234 (the step's term), and the
  // owner adds it from the slot the dense pass chose for it.
  double ent[HQ_ENTRIES];
  // Queue descriptors in arrival order: hashMod << 32 | nonceMod << 22 |
  // k << 10 | lid. The dense pass overwrites descriptor j with the slots it
  // chose: slot | spec slot << 12 | 1 << 31 if there is a speculative entry.
  ulong u[HOOHASH_WG_MAX];
  // Hash words per lane, nibble-reversed: nibble j of H[i] (from the top) is
  // at bits 4j..4j+3, so step k's nibble is at bit 4 * (k & 7) of word k >> 3.
  uint hw[8][HOOHASH_WG_MAX];
  uchar nb[HQ_ENTRIES]; // each entry's nibble v
  // Per batch parity: bucket sizes (M, I, H; speculative M / I entries are
  // counted with them), speculative High entries (can pass HOOHASH_SPEC_H),
  // unused, unused, active lanes, queued descriptors.
  uint cnt[2][8];
} hoohash_nl_queue;


// Bucket hint: about transformFactorOne = frac(input * 1e-6 / 8), from one
// fp64 mul and the fraction bits (integer ops). It only decides which lane
// evaluates the entry (ForComplex recomputes everything exactly), so a rare
// off-by-one-bucket near 0.33 / 0.66 costs time, never a wrong hash.
// y = m * 2^(e-52); its fraction is the low 52 bits of m << e.
inline uint hoohash_bucket_hint(double input) {
  ulong yb = as_ulong(input * (COMPLEX_TRANSFORM_MULTIPLIER / 8.0));
  int e = (int)((yb >> 52) & 0x7FFul) - 1023;
  ulong m = (yb & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  uint f = (uint)(((m << (uint)clamp(e, 0, 63)) & 0xFFFFFFFFFFFFFul) >> 20);
  f = e < 0 ? 0u : f; // y < 1: hint only
  return f < 0x547AE147u ? 0u : (f < 0xA8F5C28Fu ? 1u : 2u); // 0.33, 0.66 * 2^32
}
#if HOOHASH_R4
// The same with Intermediate split by its argument: bucket 3 when
// frac(y / 4) is in [3/4, 1), i.e. f in [3/8, 1/2), where the argument is
// x / a (the division), so the other Intermediate waves skip it.
inline uint hoohash_bucket_hint4(double input) {
  ulong yb = as_ulong(input * (COMPLEX_TRANSFORM_MULTIPLIER / 8.0));
  int e = (int)((yb >> 52) & 0x7FFul) - 1023;
  ulong m = (yb & 0xFFFFFFFFFFFFFul) | 0x10000000000000ul;
  uint f = (uint)(((m << (uint)clamp(e, 0, 63)) & 0xFFFFFFFFFFFFFul) >> 20);
  f = e < 0 ? 0u : f;
  uint b = f < 0x547AE147u ? 0u : (f < 0xA8F5C28Fu ? 1u : 2u);
  return (f >> 29) == 3u ? 3u : b;
}
#endif

// Every work item of the work-group must call this (it has barriers).
// nl_batch: linear steps between nonlinear phases (>= 1, uniform).
void HoohashMatrixMultiplicationWG(__global const double *restrict mat,
                                   __global const hq_tab_t *restrict mat_tab,
                                   const uchar *hashBytes, uchar *output,
                                   ulong nonce, __local hoohash_nl_queue *q,
                                   const uint nl_batch) {
  __private uchar result[32];
  uint H[8];
  for (int i = 0; i < 8; i++) {
    H[i] = ((uint)hashBytes[i * 4] << 24) | ((uint)hashBytes[i * 4 + 1] << 16) |
           ((uint)hashBytes[i * 4 + 2] << 8) | (uint)hashBytes[i * 4 + 3];
  }
  // hashMod and nonceMod as integers: only the dense pass converts them
  // (exactly, as the reference: u32 -> double).
  const uint hm = H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7];
  double multiplier = 1234;

  const uint lid = (uint)get_local_id(0);
  const uint lsz = (uint)get_local_size(0);
  const uint dlo = ((uint)(nonce & 0xFF) << 22) | lid; // lid < 1024
  // Hash word i of lane lid is hw0[i * HQ_HW_STRIDE + HQ_HW_LANE(lid)]: at
  // 1024 items the words are 256 uints (1 KB) apart and lane lid sits at
  // (lid & 255) + 2048 * (lid >> 8), so the byte offset of word (k >> 3) & 7
  // is K & 0x1C00 with K = k << 7 (see the linear loop), and the lane part
  // has no bit in 0x1C00. Lanes of a wave read consecutive words (no bank
  // conflicts); the 8 x 1024 words still fill the array exactly.
  __local uint *hw0 = &q->hw[0][0];
  const uint lw = HQ_HW_LANE(lid);
  for (int i = 0; i < 8; i++) {
    uint x = as_uint(as_uchar4(H[i]).s3210); // byte swap
    hw0[i * HQ_HW_STRIDE + lw] = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
  }
  __local const uint *hwl = hw0 + lw;
  // One v_and_or builds the address; the array's constant LDS offset goes
  // into the ds_read's immediate.
  const uint lid4 = lw << 2;
// OpenCL masks shift counts to 5 bits: x >> (kk << 2) == x >> (4 * (kk & 7)).
// On AMD, v_bfe_u32 uses only the low 5 bits of its offset as well, which
// the compiler does not exploit by itself (it keeps an extra AND).
#if defined(__AMDGCN__) || defined(__AMDGPU__)
#define HNIB_KB(KK) __builtin_amdgcn_ubfe(*(__local const uint *)((__local const uchar *)&q->hw[0][0] + (((KK) & 0x1C00u) | lid4)), (KK) >> 5, 4u)
#define HNIB(kk) __builtin_amdgcn_ubfe(hwl[__builtin_amdgcn_ubfe((kk), 3u, 3u) * HQ_HW_STRIDE], (kk) << 2, 4u)
#else
#define HNIB(kk) ((hwl[(((kk) >> 3) & 7u) * HQ_HW_STRIDE] >> ((kk) << 2)) & 15u)
#define HNIB_KB(KK) ((*(__local const uint *)((__local const uchar *)&q->hw[0][0] + (((KK) & 0x1C00u) | lid4)) >> ((KK) >> 5)) & 15u)
#endif
// Nibble of step KK >> 7 (K form, see the linear loop).
#if HOOHASH_WG_MAX == 1024
#define HNIB_K(KK) HNIB_KB(KK)
#else
#define HNIB_K(KK) HNIB((KK) >> 7)
#endif
// Nibble of step kk of lane ow (dense pass).
#define HNIB_OF(ow, kk) ((hw0[(((kk) >> 3) & 7u) * HQ_HW_STRIDE + HQ_HW_LANE(ow)] >> (((kk) & 7u) << 2)) & 15u)
  for (uint i = lid; i < 16u; i += lsz)
    q->cnt[i >> 3][i & 7u] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
  uint cur = 0, prev = 0;
  hq_acc_t acc = HQ_ACC0; // product[k >> 6] (fast: * 2^22 mod 2^32)
  bool nl = true;   // TransformFactor(0.0) <= 0.02
  uint k = 0;
  uint parity = 0;
  for (;;) {
    // Linear phase at wave priority 1 (AMD): waves stepping the chain are
    // issued ahead of the other work-group's queue / eval / apply waves
    // (harness +0.3%; favouring the eval waves instead lost 5%).
    HQ_PRIO(1);
    if (k < HOOHASH_STEPS) {
      // The next step's nibble and table entry are loaded one step ahead, so
      // the load latency overlaps a whole step.
      uint nib = HNIB(k);
      hq_tab_t t = mat_tab[16u * k + nib];
      // The loop runs on K = k << 7, the table byte offset 128 * k, from which
      // every per-step value is one op: the nibble's bit offset 4 * (k & 7) is
      // the low 5 bits of K >> 5 and, at 1024 items (hash words 1 KB apart),
      // the LDS byte offset of word (k >> 3) & 7 is K & 0x1C00.
      // At most nl_batch steps, and none past the last step: one compare per step.
      uint K = k << 7;
      const uint Kend = min(K + (nl_batch << 7), HOOHASH_STEPS << 7);
      while (K < Kend) {
        // v == 0 nonlinear steps add exactly +0 (see HoohashMatrixMultiplication).
        if (nl && nib != 0u)
          break;
        // No clamp at the last step: Kn = 4096 << 7 reads LDS word 0 (in
        // bounds) and the host's padding row after the table; that nib_n / t
        // is never used, since K then reaches Kend and k = 4096 ends the hash.
        uint Kn = K + 128u;
        uint nib_n = HNIB_K(Kn);
        acc += t;
        t = *(__global const hq_tab_t *)((__global const uchar *)mat_tab +
                                         HQ_TAB_OFF(Kn, nib_n));
        nl = HQ_NL(acc);
        HOOHASH_ADVANCE_WG_S(K, 7)
        nib = nib_n;
      }
      k = K >> 7;
    }
    HQ_PRIO(0);
    __local uint *c = q->cnt[parity];
    bool need = k < HOOHASH_STEPS && nl;
    // Queue stage, integer work only: a lane that needs the nonlinear step
    // appends a descriptor. The entry's fp64 work (the input
    // mat[k] * hashMod * v + nonceMod and the bucket hint, and the same for a
    // speculative step) runs in the dense pass, in about nU / 32 waves instead
    // of in every wave with a waiting lane: a wave32 fp64 op costs the same
    // however few lanes are active.
    uint ui = 0u;
    if (k < HOOHASH_STEPS)
      atomic_inc(&c[6]);
    if (need) {
      ui = atomic_inc(&c[7]);
      q->u[ui] = ((ulong)hm << 32) | ((k << 10) | dlo);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint nA = c[6], nU = c[7];
    // The other parity's counters were last read after the previous batch's
    // second barrier and are next incremented after this batch's third one.
    if (lid == 0u) {
      __local uint *c2 = q->cnt[parity ^ 1u];
      for (uint i = 0; i < 8u; i++)
        c2[i] = 0u;
    }
    if (nA == 0u)
      break; // uniform: every lane read the same counters
    // Dense pass: lane j turns descriptor j into its entry, with the
    // reference's arithmetic (mat[k] * hashMod) * v + nonceMod, and picks its
    // slot by the bucket hint.
    // Speculation: a ForComplex input does not depend on acc, only on k, v,
    // hashMod and nonceMod. After a High step acc grows by at most
    // 15 * 1234 / sqrt(|arg| + 1), which almost never leaves the nonlinear
    // window, so the next step is nonlinear too (P = 0.94 in a CPU simulation;
    // 0.02-0.04 after Medium / Intermediate). So after a High entry the lane
    // also queues step k + 1's entry (if its nibble is nonzero); the owner
    // uses the result only if the exact test after step k says step k + 1 is
    // nonlinear, otherwise step k + 1 is a linear step as usual.
    // Capacity: region [0, WG_MAX) gets one entry per Medium / Intermediate
    // lane plus at most one speculative entry per High lane, so at most the
    // work-group size (<= HOOHASH_WG_MAX) and its two ends never meet. High
    // entries fit their region; speculative High entries past HOOHASH_SPEC_H
    // are dropped (the step then runs in a later batch, as without speculation).
    if (lid < nU) {
      ulong d = q->u[lid];
      uint ow = (uint)d & 1023u, kk = ((uint)d >> 10) & 4095u;
      double hashMod = (double)(uint)(d >> 32);
      double nonceMod = (double)(((uint)d >> 22) & 255u);
      uint nib = HNIB_OF(ow, kk);
      double v = NIBBLE_VALUE[nib];
      double matrixScaledByHash = mat[kk] * hashMod;
      double matrixScaledByHashAndVector = matrixScaledByHash * v;
      double input = matrixScaledByHashAndVector + nonceMod;
      uint b = hoohash_bucket_hint(input);
      uint n = atomic_inc(&c[b]);
      uint slot = b == 0u ? n : (b == 1u ? HOOHASH_WG_MAX - 1u - n : HOOHASH_WG_MAX + n);
      q->ent[slot] = input;
      q->nb[slot] = (uchar)nib;
      uint r = slot;
      uint k2 = kk + 1u;
      if (b == 2u && k2 < HOOHASH_STEPS) {
        uint nib2 = HNIB_OF(ow, k2);
        if (nib2 != 0u) {
          double v2 = NIBBLE_VALUE[nib2];
          double ms2 = mat[k2] * hashMod;
          double msv2 = ms2 * v2;
          double input2 = msv2 + nonceMod;
          uint b2 = hoohash_bucket_hint(input2);
          uint n2 = atomic_inc(&c[b2 == 2u ? 3u : b2]);
          uint s2 = b2 == 0u ? n2 : (b2 == 1u ? HOOHASH_WG_MAX - 1u - n2 : HQ_SPH(n2));
          if (b2 < 2u || n2 < HOOHASH_SPEC_H) {
            q->ent[s2] = input2;
            q->nb[s2] = (uchar)nib2;
            r |= (s2 << 12) | 0x80000000u;
          }
        }
      }
      q->u[lid] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint nM = c[0], nI = c[1], nH = c[2];
    uint sH = min(c[3], (uint)HOOHASH_SPEC_H);
    // Evaluation order M | I | H | spec H: one boundary between sincos and High.
    uint e1 = nM, e2 = e1 + nI, e3 = e2 + nH;
    uint total = e3 + sH;
    for (uint j = lid; j < total; j += lsz) {
      uint p;
      if (j < e1)
        p = j;
      else if (j < e2)
        p = HOOHASH_WG_MAX - 1u - (j - e1);
      else if (j < e3)
        p = HOOHASH_WG_MAX + (j - e2);
      else
        p = HQ_SPH(j - e3);
      // The step's term, as the reference: (ForComplex(input) * v) * 1234.
      // Done here, in dense waves, instead of by the owner after the barrier.
#if HOOHASH_FAST
      // Fast: the term in units of 2^-22, stored in the entry's bits.
      q->ent[p] = as_double((ulong)hf_forcomplex_term(q->ent[p], (uint)q->nb[p]));
#else
      double v = NIBBLE_VALUE[q->nb[p]];
      double transformedInput = ForComplex(q->ent[p]);
      double scaledByVector = transformedInput * v;
      q->ent[p] = scaledByVector * multiplier;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (need) {
      uint r = (uint)q->u[ui];
      acc += HQ_ENT_TERM(q->ent[r & 0xFFFu]);
      nl = HQ_NL(acc);
      HOOHASH_ADVANCE_WG()
      // k is now the speculated step (k < HOOHASH_STEPS, nibble nonzero):
      // it is a nonlinear step iff nl.
      if ((r >> 31) != 0u && nl) {
        acc += HQ_ENT_TERM(q->ent[(r >> 12) & 0xFFFu]);
        nl = HQ_NL(acc);
        HOOHASH_ADVANCE_WG()
      }
    }
    parity ^= 1u;
  }
  ulong s0 = ((ulong)w0 << 32) | w1, s1 = ((ulong)w2 << 32) | w3;
  ulong s2 = ((ulong)w4 << 32) | w5, s3 = ((ulong)w6 << 32) | w7;
  for (int i = 0; i < 8; i++) {
    result[i] = hashBytes[i] ^ (uchar)(s0 >> (56 - 8 * i));
    result[8 + i] = hashBytes[8 + i] ^ (uchar)(s1 >> (56 - 8 * i));
    result[16 + i] = hashBytes[16 + i] ^ (uchar)(s2 >> (56 - 8 * i));
    result[24 + i] = hashBytes[24 + i] ^ (uchar)(s3 >> (56 - 8 * i));
  }
  b3_hash32(result, output);
}

#if HOOHASH_R4
// ---- Four rows per work item (fast kernel) ----
// Rows depend on each other only through one bit: the first step of row i + 1
// is nonlinear iff product[i] ends with TransformFactor <= 0.02. So a work
// item runs four chains of 16 consecutive rows (chain r: rows 16r .. 16r + 15)
// in lockstep over the 1024 column steps J = 16 * 64 .. : at J the chains are
// at rows 16r + (J >> 6), column J & 63. The column nibble is shared, so one
// nibble read, one address and one 16-byte load (host table entry
// tab[(16 J + v) * 4 + r]) serve four steps, and a row end is the end of the
// inner loop instead of a test in every step.
// Chain r > 0 needs the end bit of row 16r - 1 (the last row of chain r - 1)
// at its first step. It is taken as 0 (linear), which is wrong when that row
// ends in the window and v(column 0) != 0 (~2.8% per chain, 8.4% of hashes).
// Fix-up: a work item with a wrong guess runs row group 0 again (J = 1024 ..
// 1087, all four chains, the true start bits) through the same batches, and
// group 1 too (J = 1088 .. 1151) if a row-0 end bit changed; the host table
// repeats groups 0 and 1 at J = 1024 .. 1151 for this. A later row whose start
// bit then changes keeps its first value: tools/fastmath/model.c (hashes4)
// counts 0.029% of hashes differing from the one-row fast path.
#define HQ4_ANYNL(a) (min(min((a).x, (a).y), min((a).z, (a).w)) <= HF_THR)
#define HQ4_NLBITS(a)                                                         \
  ((uint)((a).x <= HF_THR) | ((uint)((a).y <= HF_THR) << 1) |                 \
   ((uint)((a).z <= HF_THR) << 2) | ((uint)((a).w <= HF_THR) << 3))
// All four rows ended (J is now a multiple of 64): pair bytes, the next rows'
// start bits, reset. At J = 1024 the main pass ends: a fix-up starts if a
// start guess was wrong (end bit of chain r - 1 set and v(0) != 0). At 1088
// (fix-up group 0 done) the pair-0 bytes take the new row-0 values
// (b - p0_old + p0_new), and group 1 follows if a row-0 end bit changed; at
// 1152 the pair-0 bytes are the new row 0 + row 1. p0 / e0 keep the first
// pass's row-0 values and end bits.
#define HQ4_TOP(s, b) s = ((s) & 0x00FFFFFFFFFFFFFFul) | ((ulong)((b) & 0xFFu) << 56)
#define HQ4_FOLD()                                                            \
  {                                                                           \
    uint4 p_ = (acc >> HF_FRAC_BITS) & 0xFFu;                                 \
    uint eb_ = HQ4_NLBITS(acc);                                               \
    if (J <= 1024u) {                                                         \
      if (J == 64u) {                                                         \
        p0 = p_.x | (p_.y << 8) | (p_.z << 16) | (p_.w << 24);                \
        e0 = eb_;                                                             \
      }                                                                       \
      if ((J & 64u) == 0u) { /* the finished rows were odd */                 \
        s0 = (s0 << 8) | ((prev + p_.x) & 0xFFu);                             \
        s1 = (s1 << 8) | (((prev >> 8) + p_.y) & 0xFFu);                      \
        s2 = (s2 << 8) | (((prev >> 16) + p_.z) & 0xFFu);                     \
        s3 = (s3 << 8) | (((prev >> 24) + p_.w) & 0xFFu);                     \
      } else {                                                                \
        prev = p_.x | (p_.y << 8) | (p_.z << 16) | (p_.w << 24);              \
      }                                                                       \
      sbm = eb_;                                                              \
      if (J == 1024u) {                                                       \
        uint mm_ = (eb_ << 1) & 0xEu;                                         \
        if (mm_ != 0u && HNIB(0u) != 0u) {                                    \
          jlim = 1088u;                                                       \
          sbm = 1u | mm_;                                                     \
        }                                                                     \
      }                                                                       \
    } else if (J == 1088u) {                                                  \
      HQ4_TOP(s0, (uint)(s0 >> 56) - (p0 & 0xFFu) + p_.x);                    \
      HQ4_TOP(s1, (uint)(s1 >> 56) - ((p0 >> 8) & 0xFFu) + p_.y);             \
      HQ4_TOP(s2, (uint)(s2 >> 56) - ((p0 >> 16) & 0xFFu) + p_.z);            \
      HQ4_TOP(s3, (uint)(s3 >> 56) - (p0 >> 24) + p_.w);                      \
      prev = p_.x | (p_.y << 8) | (p_.z << 16) | (p_.w << 24);                \
      if (eb_ != e0) {                                                        \
        jlim = 1152u;                                                         \
        sbm = eb_;                                                            \
      }                                                                       \
    } else {                                                                  \
      HQ4_TOP(s0, prev + p_.x);                                               \
      HQ4_TOP(s1, (prev >> 8) + p_.y);                                        \
      HQ4_TOP(s2, (prev >> 16) + p_.z);                                       \
      HQ4_TOP(s3, (prev >> 24) + p_.w);                                       \
    }                                                                         \
    acc = (uint4)(0u);                                                        \
  }
// Wave helpers: one queue reservation per wave32 wave (RDNA). The masks are
// 32 bits, so wave64 (GCN / CDNA, or RDNA built for wave64) and other
// targets use the per-work-item forms, where a "wave" is one work item.
// __builtin_amdgcn_wavefrontsize() is a compile-time constant (no macro for
// it is defined here), so the unused form is compiled out.
#if defined(__AMDGCN__) || defined(__AMDGPU__)
#define HQ4_W32 (__builtin_amdgcn_wavefrontsize() == 32)
#define HQ4_BALLOT(x)                                                         \
  (HQ4_W32 ? (uint)__builtin_amdgcn_ballot_w64((x) != 0u) : ((x) != 0u ? 1u : 0u))
#define HQ4_LANE_BELOW(mask) (HQ4_W32 ? __builtin_amdgcn_mbcnt_lo((mask), 0u) : 0u)
#define HQ4_FIRST(x) (HQ4_W32 ? __builtin_amdgcn_readfirstlane(x) : (x))
#else
#define HQ4_BALLOT(x) ((x) != 0u ? 1u : 0u)
#define HQ4_LANE_BELOW(mask) 0u
#define HQ4_FIRST(x) (x)
#endif
#define HQ4_TAB(J, v) (*(__global const uint4 *)((__global const uchar *)mat_tab + (((J) << 8) | ((v) << 4))))

void HoohashMatrixMultiplicationWG4(__global const double *restrict mat,
                                    __global const uint *restrict mat_tab,
                                    const uchar *hashBytes, uchar *output,
                                    ulong nonce, __local hoohash_nl_queue4 *q,
                                    const uint nl_batch) {
  __private uchar result[32];
  uint H[8];
  for (int i = 0; i < 8; i++) {
    H[i] = ((uint)hashBytes[i * 4] << 24) | ((uint)hashBytes[i * 4 + 1] << 16) |
           ((uint)hashBytes[i * 4 + 2] << 8) | (uint)hashBytes[i * 4 + 3];
  }
  const uint hm = H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7];
  const uint lid = (uint)get_local_id(0);
  const uint lsz = (uint)get_local_size(0);
  const uint dlo = ((uint)(nonce & 0xFF) << 22) | lid;
  __local uint *hw0 = &q->hw[0][0];
  const uint lw = HQ_HW_LANE(lid);
  for (int i = 0; i < 8; i++) {
    uint x = as_uint(as_uchar4(H[i]).s3210);
    hw0[i * HQ_HW_STRIDE + lw] = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
  }
  __local const uint *hwl = hw0 + lw;
  const uint lid4 = lw << 2;
  for (uint i = lid; i < 16u; i += lsz)
    q->cnt[i >> 3][i & 7u] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  ulong s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  uint4 acc = (uint4)(0u), t = (uint4)(0u);
  uint prev = 0u; // the even rows' bytes, chain r in byte r
  uint sbm = 1u; // start bits of the current rows (row 0: sw = 0; others taken as 0)
  uint J = 0;
  uint jlim = 1024u; // 1088 / 1152 during a fix-up
  uint p0 = 0u, e0 = 0u;
  uint parity = 0;
  // Invariant at the top of the linear phase: nib = v(J), t = tab(J, nib).
  uint nib = HNIB(0u);
  t = HQ4_TAB(0u, nib);
  bool pf = false; // rows ended, not yet folded (one fold site, here)
  for (;;) {
    if (pf) {
      HQ4_FOLD()
      pf = false;
    }
    HQ_PRIO(1);
    bool stop = false;
    if (J < jlim) {
      if ((J & 63u) == 0u) {
        // Row start: the start bits decide (v == 0 adds 0 either way).
        stop = sbm != 0u && nib != 0u;
        if (!stop) {
          acc = t;
          J++;
          nib = HNIB(J);
          t = HQ4_TAB(J, nib);
        }
      }
      if (!stop) {
        uint K = J << 7;
        const uint Kend = min(K + (nl_batch << 7), ((J | 63u) + 1u) << 7);
        while (K < Kend) {
          if (nib != 0u && HQ4_ANYNL(acc)) {
            stop = true;
            break;
          }
          uint Kn = K + 128u;
          uint nib_n = HNIB_K(Kn);
          acc += t;
          t = *(__global const uint4 *)((__global const uchar *)mat_tab + ((Kn << 1) | (nib_n << 4)));
          K = Kn;
          nib = nib_n;
        }
        J = K >> 7;
        pf = !stop && (J & 63u) == 0u;
      }
    }
    HQ_PRIO(0);
    __local uint *c = q->cnt[parity];
    uint m = 0u;
    // Any lane still active (a pending fold may start a fix-up): one plain
    // store per wave; same-address atomics from every lane serialise.
    {
      uint am = HQ4_BALLOT(J < jlim || pf);
      if (am != 0u && HQ4_LANE_BELOW(HQ4_BALLOT(1u)) == 0u)
        c[6] = 1u;
    }
    if (stop)
      m = (J & 63u) == 0u ? sbm : HQ4_NLBITS(acc);
    // Entry indices: one atomic per wave (lanes with different entry counts
    // would otherwise serialise on the counter). Chain r's entries of a wave
    // are contiguous: i_r = wbase + (entries of chains < r) + (lanes below
    // with chain r).
    uint b0 = HQ4_BALLOT(m & 1u), b1 = HQ4_BALLOT(m & 2u);
    uint b2 = HQ4_BALLOT(m & 4u), b3 = HQ4_BALLOT(m & 8u);
    uint o1 = popcount(b0), o2 = o1 + popcount(b1), o3 = o2 + popcount(b2);
    uint ntot = o3 + popcount(b3);
    uint wbase = 0u;
    if (ntot != 0u) {
      if (HQ4_LANE_BELOW(HQ4_BALLOT(1u)) == 0u)
        wbase = atomic_add(&c[7], ntot);
      wbase = HQ4_FIRST(wbase);
    }
    const bool ok = wbase + ntot <= HQ4_QLIM; // wave-uniform
    if (m != 0u && ok) {
      // The linear chains take their step now, and the next column's entry is
      // loaded while the nonlinear terms are computed.
      acc.x += (m & 1u) ? 0u : t.x;
      acc.y += (m & 2u) ? 0u : t.y;
      acc.z += (m & 4u) ? 0u : t.z;
      acc.w += (m & 8u) ? 0u : t.w;
      nib = HNIB(J + 1u);
      t = HQ4_TAB(J + 1u, nib);
    }
    if (m != 0u) {
      ulong dh = ((ulong)hm << 32) | (((J & 1023u) << 10) | dlo); // k = (J mod 1024) + 1024 r
      uint i0 = wbase + HQ4_LANE_BELOW(b0), i1 = wbase + o1 + HQ4_LANE_BELOW(b1);
      uint i2 = wbase + o2 + HQ4_LANE_BELOW(b2), i3 = wbase + o3 + HQ4_LANE_BELOW(b3);
      if ((m & 1u) && i0 < HQ4_QLIM) q->u[i0] = dh;
      if ((m & 2u) && i1 < HQ4_QLIM) q->u[i1] = dh | (1ul << 20);
      if ((m & 4u) && i2 < HQ4_QLIM) q->u[i2] = dh | (2ul << 20);
      if ((m & 8u) && i3 < HQ4_QLIM) q->u[i3] = dh | (3ul << 20);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint nA = c[6], nU = min(c[7], HQ4_QLIM);
    if (lid == 0u) {
      __local uint *c2 = q->cnt[parity ^ 1u];
      for (uint i = 0; i < 8u; i++)
        c2[i] = 0u;
    }
    if (nA == 0u)
      break;
    // Dense pass: the reference's input (mat[k] * hashMod) * v + nonceMod,
    // the bucket hint, and the entry's place in the evaluation order.
    for (uint e = lid; e < nU; e += lsz) {
      ulong d = q->u[e];
      uint ow = (uint)d & 1023u, kk = ((uint)d >> 10) & 4095u;
      double hashMod = (double)(uint)(d >> 32);
      double nonceMod = (double)(((uint)d >> 22) & 255u);
      uint k2 = kk + 1u;
      // Both matrix entries (adjacent, usually one cache line) and both
      // nibbles up front, so the speculative input does not wait behind the
      // first one's latency chain.
      double m1 = mat[kk], m2 = mat[min(k2, 4095u)];
      uint nib = HNIB_OF(ow, kk), nib2 = HNIB_OF(ow, k2);
      double matrixScaledByHash = m1 * hashMod;
      double matrixScaledByHashAndVector = matrixScaledByHash * NIBBLE_VALUE[nib];
      double input = matrixScaledByHashAndVector + nonceMod;
      uint b = hoohash_bucket_hint4(input);
      uint n = atomic_inc(&c[b == 3u ? 4u : b]);
      uint slot = b == 0u ? n : (b == 1u ? HQ4_CAP - 1u - n : (b == 2u ? HQ4_CAP + n : 2u * HQ4_CAP - 1u - n));
      q->u[e] = as_ulong(input);
      q->nb[e] = (uchar)nib;
      q->perm[slot] = (ushort)e;
      // Speculation: after a High step the chain's next step is nonlinear
      // too with P ~ 0.94 (the term is tiny), and its input does not depend
      // on acc. So the next step's entry is queued as well (same row, v != 0,
      // room left); the owner uses it iff the exact test says so.
      ushort spx = 0xFFFFu;
      if (b == 2u && (k2 & 63u) != 0u && nib2 != 0u) {
        double ms2 = m2 * hashMod;
        double msv2 = ms2 * NIBBLE_VALUE[nib2];
        double input2 = msv2 + nonceMod;
        uint b2 = hoohash_bucket_hint4(input2);
        uint si = nU + atomic_inc(&c[3]);
        uint n2 = atomic_inc(&c[b2 == 3u ? 4u : b2]);
        uint slot2 = b2 == 0u ? n2 : (b2 == 1u ? HQ4_CAP - 1u - n2 : (b2 == 2u ? HQ4_CAP + n2 : 2u * HQ4_CAP - 1u - n2));
        q->u[si] = as_ulong(input2);
        q->nb[si] = (uchar)nib2;
        q->perm[slot2] = (ushort)si;
        spx = (ushort)si;
      }
      q->sp[e] = spx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Order M | I | I with division | H (bucket regions: M up from 0, I down
    // from HQ4_CAP - 1, H up from HQ4_CAP, I/div down from 2 HQ4_CAP - 1).
    uint nM = c[0], nI = c[1];
    uint e1 = nM, e2 = nM + nI, e3 = e2 + c[4], total = e3 + c[2];
    for (uint s = lid; s < total; s += lsz) {
      uint pi = s < e1 ? s
                       : (s < e2 ? HQ4_CAP - 1u - (s - e1)
                                 : (s < e3 ? 2u * HQ4_CAP - 1u - (s - e2) : HQ4_CAP + (s - e3)));
      uint p = q->perm[pi];
      q->u[p] = (ulong)hf_forcomplex_term(as_double(q->u[p]), (uint)q->nb[p]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (m != 0u && ok) {
      uint4 a = (uint4)(0u), sx = (uint4)(0xFFFFu);
      if (m & 1u) { uint i = wbase + HQ4_LANE_BELOW(b0); a.x = (uint)q->u[i]; sx.x = q->sp[i]; }
      if (m & 2u) { uint i = wbase + o1 + HQ4_LANE_BELOW(b1); a.y = (uint)q->u[i]; sx.y = q->sp[i]; }
      if (m & 4u) { uint i = wbase + o2 + HQ4_LANE_BELOW(b2); a.z = (uint)q->u[i]; sx.z = q->sp[i]; }
      if (m & 8u) { uint i = wbase + o3 + HQ4_LANE_BELOW(b3); a.w = (uint)q->u[i]; sx.w = q->sp[i]; }
      acc += a;
      J++;
      pf = (J & 63u) == 0u;
      if (!pf) {
        // The next step (nib, t already loaded): take it now if every chain
        // that needs the nonlinear step there has its speculative entry.
        uint sm = (sx.x != 0xFFFFu ? 1u : 0u) | (sx.y != 0xFFFFu ? 2u : 0u) |
                  (sx.z != 0xFFFFu ? 4u : 0u) | (sx.w != 0xFFFFu ? 8u : 0u);
        uint m2 = nib != 0u ? HQ4_NLBITS(acc) : 0u;
        if (sm != 0u && m2 != 0u && (m2 & ~sm) == 0u) {
          uint4 a2 = t;
          if (m2 & 1u) a2.x = (uint)q->u[sx.x];
          if (m2 & 2u) a2.y = (uint)q->u[sx.y];
          if (m2 & 4u) a2.z = (uint)q->u[sx.z];
          if (m2 & 8u) a2.w = (uint)q->u[sx.w];
          acc += a2;
          J++;
          nib = HNIB(J);
          t = HQ4_TAB(J, nib);
          pf = (J & 63u) == 0u;
        }
      }
    }
    parity ^= 1u;
  }
  for (int i = 0; i < 8; i++) {
    result[i] = hashBytes[i] ^ (uchar)(s0 >> (56 - 8 * i));
    result[8 + i] = hashBytes[8 + i] ^ (uchar)(s1 >> (56 - 8 * i));
    result[16 + i] = hashBytes[16 + i] ^ (uchar)(s2 >> (56 - 8 * i));
    result[24 + i] = hashBytes[24 + i] ^ (uchar)(s3 >> (56 - 8 * i));
  }
  b3_hash32(result, output);
}
#endif

typedef struct {
  ulong nonce;
  uchar hash[32];
} Result;

// Register cap (RDNA tuning). Uncapped, the kernel needs ~124 VGPRs: 8 waves
// per SIMD, and a work-group waiting at a barrier leaves few waves to hide
// latency. The compiler spills the excess to scratch, almost all in the
// BLAKE3 and per-lane-fallback code that runs once per hash. At 256-item
// work-groups: 64 5.33, 72-80 5.57, 84-88 5.48, 96 5.50, uncapped 5.28 MH/s;
// at 1024: 48 6.53, 56 6.66, 64 6.66, 80 5.46. -DHOOHASH_MAX_VGPR=0 = no cap.
#ifndef HOOHASH_MAX_VGPR
#if HOOHASH_TUNE_RDNA
#define HOOHASH_MAX_VGPR 64
#else
#define HOOHASH_MAX_VGPR 0
#endif
#endif
#if HOOHASH_MAX_VGPR < 0
#error "HOOHASH_MAX_VGPR must be >= 0"
#endif
#if (defined(__AMDGCN__) || defined(__AMDGPU__)) && HOOHASH_MAX_VGPR > 0
#define HOOHASH_VGPR_ATTR __attribute__((amdgpu_num_vgpr(HOOHASH_MAX_VGPR)))
#else
#define HOOHASH_VGPR_ATTR
#endif
#if defined(__AMDGCN__) || defined(__AMDGPU__)
#define HOOHASH_KERNEL_ATTR HOOHASH_VGPR_ATTR __attribute__((amdgpu_flat_work_group_size(1, HOOHASH_WG_LIMIT)))
#else
#define HOOHASH_KERNEL_ATTR HOOHASH_VGPR_ATTR
#endif

#if HOOHASH_R4
#define HQ_WG_FN HoohashMatrixMultiplicationWG4
#define HQ_QUEUE_T hoohash_nl_queue4
#else
#define HQ_WG_FN HoohashMatrixMultiplicationWG
#define HQ_QUEUE_T hoohash_nl_queue
#endif
// Matrix step of both kernels. The work-group version needs a local queue
// entry per work item; larger work-groups (or -DHOOHASH_WG_PATH=0) use the
// per-work-item version. The branch is uniform for the whole launch, and every
// work item reaches it (the work-group version has barriers). Both versions
// compute the same hash; only `nonce & 0xFF` of the nonce is used. A macro,
// so the __local queue is declared in the kernel itself.
#if HOOHASH_WG_PATH
#define HOOHASH_MATRIX_STEP(mat, tab, first, out, nonce, nlb)                       do {                                                                             if (get_local_size(0) <= HOOHASH_WG_MAX)                                         HQ_WG_FN(mat, tab, first, out, nonce, &nl_queue,                                         (nlb) ? (nlb) : (uint)NL_BATCH_WG);            else                                                                             HoohashMatrixMultiplication(mat, tab, first, out, nonce, NL_BATCH);        } while (0)
#else
#define HOOHASH_MATRIX_STEP(mat, tab, first, out, nonce, nlb)                       do {                                                                             (void)(nlb);                                                                   (void)nl_queue_none;                                                           HoohashMatrixMultiplication(mat, tab, first, out, nonce, NL_BATCH);          } while (0)
#endif

// Hoohash: Hoohash_hash, or in a HOOHASH_V2 build HoohashV2_hash (the same
// kernel and arguments; the matrix step computes v2).
#if HOOHASH_V2
#define HOOHASH_KERNEL_NAME HoohashV2_hash
#else
#define HOOHASH_KERNEL_NAME Hoohash_hash
#endif
__kernel HOOHASH_KERNEL_ATTR void HOOHASH_KERNEL_NAME(const ulong local_size, const ulong start_nonce,
                           __global uchar *previous_header,
                           __global long *timestamp, __global const double *matrix,
                           __global uchar *target,
                           volatile __global Result *result,
                           __global const hq_tab_t *restrict matrix_scaled,
                           const uint nl_batch_wg) {
#if defined(PAL)
  int nonceId = get_group_id(0) * local_size + get_local_id(0);
#else
  int nonceId = get_global_id(0);
#endif

  ulong nonce = start_nonce + nonceId;
  // printf("Trying nonce %lu\n", nonce);

  // First pass: BLAKE3(header (32) || timestamp (8, little-endian) ||
  // 32 zero bytes || nonce (8, little-endian)), 80 bytes = one chunk of two
  // blocks: bytes 0..63 (the same for every work item) with CHUNK_START, then
  // bytes 64..79 (8 zero bytes and the nonce) with CHUNK_END | ROOT.
  uint b3m[16], b3cv[8];
  for (int i = 0; i < 8; i++)
    b3m[i] = (uint)previous_header[4 * i] | ((uint)previous_header[4 * i + 1] << 8) |
             ((uint)previous_header[4 * i + 2] << 16) |
             ((uint)previous_header[4 * i + 3] << 24);
  // timestamp_buf holds exactly one long; reading more is out of bounds.
  ulong ts = (ulong)timestamp[0];
  b3m[8] = (uint)ts;
  b3m[9] = (uint)(ts >> 32);
  for (int i = 10; i < 16; i++)
    b3m[i] = 0u;
  b3_iv(b3cv);
  b3_compress_words(b3cv, b3m, 64u, CHUNK_START);
  b3m[0] = 0u;
  b3m[1] = 0u;
  b3m[2] = (uint)nonce;
  b3m[3] = (uint)(nonce >> 32);
  for (int i = 4; i < 16; i++)
    b3m[i] = 0u;
  b3_compress_words(b3cv, b3m, 16u, CHUNK_END | ROOT);
  uchar first_pass[DOMAIN_HASH_SIZE];
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 4; j++)
      first_pass[4 * i + j] = (uchar)(b3cv[i] >> (8 * j));

  uchar final_hash[DOMAIN_HASH_SIZE];
#if HOOHASH_WG_PATH
  __local HQ_QUEUE_T nl_queue;
#else
  __local HQ_QUEUE_T *nl_queue_none = 0;
#endif
  HOOHASH_MATRIX_STEP(matrix, matrix_scaled, first_pass, final_hash, nonce, nl_batch_wg);
  // printf("Work item %d incremented nonces_processed\n", nonceId);
  uchar reversed_hash[DOMAIN_HASH_SIZE];
  for (size_t i = 0; i < DOMAIN_HASH_SIZE; i++) {
    reversed_hash[i] = final_hash[DOMAIN_HASH_SIZE - 1 - i];
  }
  if (compare_target(reversed_hash, target) <= 0) {
    if (atom_cmpxchg(&result->nonce, 0, nonce) == 0) {
      for (int i = 0; i < 32; i++) {
        result->hash[i] = final_hash[i];
      }
    }
  }
}

#if !HOOHASH_V2
// PEPEPOW: BLAKE3 of the 80-byte header with the nonce, then the same matrix
// step as Hoohash (same tunables, attributes and nl_batch_wg argument).
// (Not in a HOOHASH_V2 build: PEPEPOW uses the v1.1.0 matrix step.)
__kernel HOOHASH_KERNEL_ATTR void Pepepow_hash(const ulong local_size, const ulong start_nonce,
                           __global const uchar *header_template,
                           __global const double *matrix, __global uchar *target,
                           volatile __global Result *result,
                           __global const hq_tab_t *restrict matrix_scaled,
                           const uint nl_batch_wg) {
#if defined(PAL)
  int workId = get_group_id(0) * local_size + get_local_id(0);
#else
  int workId = get_global_id(0);
#endif

  uint nonce32 = (uint)(start_nonce + (ulong)workId);

  /* Copy 80-byte header template to private memory and inject BE32(nonce32)
   * at offset 76, matching the CPU miner's be32enc(&endiandata[19], nonce). */
  __private uchar header[80];
  for (int i = 0; i < 80; i++)
    header[i] = header_template[i];
  header[76] = (uchar)((nonce32 >> 24) & 0xFF);
  header[77] = (uchar)((nonce32 >> 16) & 0xFF);
  header[78] = (uchar)((nonce32 >> 8) & 0xFF);
  header[79] = (uchar)(nonce32 & 0xFF);

  /* BLAKE3(full 80-byte header with nonce injected) -> first_pass */
  blake3_hasher hasher;
  blake3_hasher_init(&hasher);
  blake3_hasher_update(&hasher, header, 80);
  uchar first_pass[DOMAIN_HASH_SIZE];
  blake3_hasher_finalize(&hasher, first_pass, DOMAIN_HASH_SIZE);

  /* nonce_val = LE32(header+76) = byte-swap of nonce32, matching the CPU's
   * le32dec of the BE-stored nonce value. */
  ulong nonce_val = ((ulong)header[76]) | ((ulong)header[77] << 8) |
                    ((ulong)header[78] << 16) | ((ulong)header[79] << 24);

  uchar final_hash[DOMAIN_HASH_SIZE];
#if HOOHASH_WG_PATH
  __local HQ_QUEUE_T nl_queue;
#else
  __local HQ_QUEUE_T *nl_queue_none = 0;
#endif
  HOOHASH_MATRIX_STEP(matrix, matrix_scaled, first_pass, final_hash, nonce_val, nl_batch_wg);

  /* Compare final_hash directly (no reversal), matching the CPU miner which
   * effectively compares final_hash[0] vs target[0] via its double-reversal:
   * hoohashv110_compute reverses, then CPU compare_target reads from the end.
   */
  if (compare_target(final_hash, target) <= 0) {
    if (atom_cmpxchg(&result->nonce, 0, (ulong)nonce32) == 0) {
      /* Store the byte-reversed hash so the host-side CPU compare_target
       * (which reads hash[31] first) also sees final_hash[0] first. */
      for (int i = 0; i < 32; i++)
        result->hash[i] = final_hash[DOMAIN_HASH_SIZE - 1 - i];
    }
  }
}
#endif
