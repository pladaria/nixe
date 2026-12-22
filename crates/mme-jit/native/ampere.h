// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "runtime.h"
#include <cstddef>

struct AmpereAlu {
  uint8_t op, dst, x, y;
  uint16_t imm;
};
struct AmpereInstruction {
  uint8_t end, predicate, predicate_reg;
  AmpereAlu alu[2];
  uint8_t output[2][2], loads[2];
};
struct alignas(16) AmpereStateBlock {
  uint64_t dirty[2];
  size_t count;
  uint64_t words[128];
};
static_assert(offsetof(AmpereStateBlock, count) == 16);
static_assert(offsetof(AmpereStateBlock, words) == 24);
struct AmpereInvocation {
  uint32_t regs[24];
  uint32_t carry, method, increment;
  uint32_t loops, loop_start, loop_end, next_pc, budget;
  uint32_t scratch_x, scratch_y;
  const uint32_t *params;
  size_t params_size, consumed;
  uint32_t *dram;
  size_t dram_size;
  const uint32_t *bank, *valid_bank;
  void *host;
  uint32_t (*emit)(AmpereInvocation *, uint32_t, uint32_t);
  uint32_t (*poll)(AmpereInvocation *);
  uint32_t start, error_pc, error_value;
  uint8_t end_next, stopped, cancel_end, padding;
  const uint64_t *owned;
  uint32_t (*resolve)(AmpereInvocation *, uint32_t);
  uint32_t state_value;
  uint32_t (*flush_batch)(AmpereInvocation *);
  const uint32_t *ordinary_bank;
  uint64_t queued[32];
  uint32_t queued_count, saved_output;
  uint64_t queued_total, batch_calls;
  const uint32_t *pure_bank;
  uint64_t deferred_state_reads;
  uint32_t *native_shadow;
  const uint32_t *native_owned;
  AmpereStateBlock *pending;
  const void *methods;
  uint32_t native_skipped;
  uint64_t native_words;
};
static_assert(sizeof(AmpereAlu) == 6);
static_assert(sizeof(AmpereInstruction) == 22);
static_assert(offsetof(AmpereInvocation, params) == 136);
static_assert(offsetof(AmpereInvocation, start) == 216);
static_assert(offsetof(AmpereInvocation, owned) == 232);
static_assert(offsetof(AmpereInvocation, flush_batch) == 256);
static_assert(offsetof(AmpereInvocation, queued) == 272);
static_assert(offsetof(AmpereInvocation, pure_bank) == 552);
static_assert(offsetof(AmpereInvocation, native_shadow) == 568);
static_assert(offsetof(AmpereInvocation, pending) == 584);
static_assert(offsetof(AmpereInvocation, methods) == 592);
static_assert(offsetof(AmpereInvocation, native_words) == 608);
static_assert(sizeof(AmpereInvocation) == 616);
using AmpereProgram = uint32_t (*)(AmpereInvocation *);
extern "C" bool nixe_ampere_mme_compile(void *, const AmpereInstruction *,
                                        const uint8_t *, size_t, bool, bool,
                                        AmpereProgram *, size_t *,
                                        NixeMmeCompileError *) noexcept;
