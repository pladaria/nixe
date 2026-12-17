#ifdef NIXE_PERFORMANCE_COUNTERS
#include <chrono>
#include <cstdint>
extern "C" void nixe_jit_measure_native_state(std::uint64_t nanoseconds, std::uint64_t bytes);
struct StateMeasurement {
  std::uint64_t bytes = 804;
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  ~StateMeasurement() {
    nixe_jit_measure_native_state(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - start)
                                      .count(),
                                  bytes);
  }
};
#endif
// Nixe's C ABI boundary. No C++ exceptions cross into Rust.
#include <array>
#include <cstring>
#include <dynarmic/interface/A64/a64.h>
#include <dynarmic/interface/exclusive_monitor.h>
#include <exception>
#include <memory>
#include <string>
#if defined(__linux__) && defined(__x86_64__)
#include <cerrno>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include "state.h"
#ifdef DYNARMIC_JIT_DIAGNOSTICS
#include "diagnostics.h"
#endif

using Dynarmic::HaltReason;
using Dynarmic::A64::Vector;
// Only copy into typed public API values; never alias a C array as std::array
// or access Dynarmic's private state. See interface/A64/a64.h in the vendor tree.
static_assert(sizeof(Vector) == 2 * sizeof(std::uint64_t));
static_assert(std::is_trivially_copyable_v<Vector>);
static_assert(sizeof(std::array<Vector, 32>) == sizeof(NixeState::vectors));
static_assert(sizeof(std::array<std::uint64_t, 31>) == sizeof(NixeState::x));
extern "C" {
struct NixeCallbacks {
  bool (*code)(void *, std::uint64_t, std::uint32_t *);
  bool (*memory)(void *, std::uint64_t, std::uint32_t, std::uint32_t, std::uint64_t *,
                 const std::uint64_t *);
  std::uint64_t (*counter)(void *);
  void (*instruction_cache)(void *);
};
struct NixeExit {
  std::uint32_t kind, detail;
  std::uint64_t pc;
};
}

namespace {
thread_local std::string last_error;

#if defined(__linux__) && defined(__x86_64__)
bool host_call_return_supported() {
  // Dropping guest call frames only restores the normal stack pointer.
  // Query the Linux UAPI directly for compatibility with older libc headers.
  // https://docs.kernel.org/arch/x86/shstk.html
  constexpr unsigned long shadow_stack_status = 0x5005;
  unsigned long features = 0;
  const long result = syscall(SYS_arch_prctl, shadow_stack_status, &features);
  return result == 0 ? (features & 1) == 0 : errno == EINVAL || errno == ENOSYS;
}
#endif

using BlockCache = std::shared_ptr<Dynarmic::A64::BlockCache>;

struct Core final : Dynarmic::A64::UserCallbacks {
  NixeCallbacks callbacks;
  void *context = nullptr; // Borrowed only for the duration of Run.
  std::uint64_t tpidr = 0, tpidrro = 0;
  NixeExit exit{};
  Dynarmic::ExclusiveMonitor monitor{1};
#ifdef DYNARMIC_JIT_DIAGNOSTICS
  std::unique_ptr<JitDiagnostics> diagnostics = JitDiagnostics::open();
#endif
  std::unique_ptr<Dynarmic::A64::Jit> jit;

  Core(NixeCallbacks cb, const BlockCache& blocks, std::uintptr_t arena, std::uintptr_t page_table, size_t address_bits,
       std::uint8_t page_table_read_marked_bit, std::uint32_t frequency, std::uint32_t ctr, std::uint32_t dczid,
       bool extended_isa, const std::uint64_t *counter_base, std::uint64_t counter_multiplier)
      : callbacks(cb) {
    Dynarmic::A64::UserConfig conf{};
    conf.callbacks = this;
    conf.block_cache = blocks;
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__sun__) && \
    !defined(__NetBSD__) && !defined(__DragonFly__) && !defined(__OpenBSD__)
    // Reserve enough per-core code space to retain the translated working set.
    // Backing pages become resident as code is emitted. Invalidation and
    // ownership stay local, including callbacks and patched branch targets.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/arm/dynarmic/arm_dynarmic_64.cpp#L374-L379
    conf.code_cache_size = 512U * 1024 * 1024;
#endif
#ifdef DYNARMIC_JIT_DIAGNOSTICS
    conf.diagnostics = diagnostics ? &diagnostics->counters : nullptr;
#endif
    conf.tpidr_el0 = &tpidr;
    conf.tpidrro_el0 = &tpidrro;
    conf.cntfrq_el0 = frequency;
    conf.cntpct_tsc_base = counter_base;
    conf.cntpct_tsc_multiplier = counter_multiplier;
    conf.ctr_el0 = ctr;
    conf.dczid_el0 = dczid;
    conf.wall_clock_cntpct = true;
    conf.enable_cycle_counting = false;
    // Normal execution uses the reference's non-recoverable memory policy.
    // Fatal/stopped callbacks still leave native code before any guest consumer.
    // Precise guest exception state is independent of the selected ARM ISA.
#if defined(__x86_64__) || defined(_M_X64)
    conf.check_memory_callback_abort = true;
#else
    conf.check_halt_on_memory_access = true;
#endif
    conf.hook_hint_instructions = false;
    conf.hook_unknown_hint_instructions = extended_isa;
    conf.enable_lse = extended_isa;
    conf.enable_rcpc = extended_isa;
    conf.enable_pauth = extended_isa;
    conf.hook_data_cache_operations = false;
    // Use Eden's defined choices for constrained-unpredictable encodings,
    // including overlapping status/data zero registers in STXR/STLXR.
    // https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/STLXR--Store-Release-Exclusive-Register-
    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/arm/dynarmic/arm_dynarmic_64.cpp
    conf.define_unpredictable_behaviour = true;
    conf.fastmem_pointer = arena;
    conf.global_monitor = &monitor;
    conf.processor_id = 0;
    conf.fastmem_exclusive_access = true;
    conf.unsafe_optimizations = true;
    conf.optimizations |= Dynarmic::OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
    // Share the process bank with standard Dynarmic page-table fallback, as
    // Eden's ArmDynarmic64::MakeJit. Each entry is a VA-relative RAM pointer;
    // marked cached/checked pages enter the memory owner's callbacks.
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/arm/dynarmic/arm_dynarmic_64.cpp#L199-L218
    conf.page_table = reinterpret_cast<void **>(page_table);
    conf.page_table_address_space_bits = address_bits;
    conf.page_table_pointer_mask = ~std::uint64_t{0xfff};
    conf.page_table_marked_bit = std::uint8_t{0};
    conf.page_table_read_marked_bit = page_table_read_marked_bit;
    conf.silently_mirror_page_table = false;
    conf.absolute_offset_page_table = true;
    conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
    conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
    // @SIMPLIFICATION Assume commercial software uses valid guest addresses and
    // omit runtime fastmem-width checks. The actual arena, page-table width,
    // page permissions and fault/coherency handling retain their real bounds.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/arm/dynarmic/arm_dynarmic_64.cpp#L454-L462
    conf.fastmem_address_space_bits = 64;
    conf.silently_mirror_fastmem = false;
    // A fault recompiles this site through the shared page-table pointer.
    // Untouched sites keep fastmem; unmarked pages use direct RAM pointers.
    conf.recompile_on_fastmem_failure = true;
    conf.recompile_on_exclusive_fastmem_failure = true;
    conf.spill_to_free_gpr = true;
    conf.scratch_copy_to_free_reg = true;
    conf.elide_redundant_zext = true;
    conf.compact_block_exits = true;
    conf.far_code = true;
    conf.fold_address_offsets = true;
    conf.reuse_host_flags = true;
    conf.halt_check_on_back_edges = true;
#if defined(__linux__) && defined(__x86_64__)
    conf.host_call_return = host_call_return_supported();
#endif
    jit = std::make_unique<Dynarmic::A64::Jit>(conf);
  }
  void stop(std::uint32_t kind, std::uint32_t detail, std::uint64_t pc) {
    if (exit.kind == 0)
      exit = {kind, detail, pc};
    jit->HaltExecution();
  }
  bool access(std::uint64_t addr, unsigned size, unsigned op, Vector &value,
              const std::uint64_t *expected = nullptr) {
    if (callbacks.memory(context, addr, size, op, value.data(), expected))
      return true;
    jit->HaltExecution(HaltReason::MemoryAbort);
    return false;
  }
  std::optional<std::uint32_t> MemoryReadCode(std::uint64_t addr) override {
    std::uint32_t word;
    if (callbacks.code(context, addr, &word))
      return word;
    return std::nullopt;
  }
#define READ(bits)                                                                                 \
  std::uint##bits##_t MemoryRead##bits(std::uint64_t addr) override {                              \
    Vector v{};                                                                                    \
    access(addr, bits / 8, 0, v);                                                                  \
    return static_cast<std::uint##bits##_t>(v[0]);                                                 \
  }
  READ(8);
  READ(16);
  READ(32);
  READ(64);
#undef READ
  Vector MemoryRead128(std::uint64_t addr) override {
    Vector v{};
    access(addr, 16, 0, v);
    return v;
  }
#define WRITE(bits)                                                                                \
  void MemoryWrite##bits(std::uint64_t addr, std::uint##bits##_t value) override {                 \
    Vector v{value, 0};                                                                            \
    access(addr, bits / 8, 1, v);                                                                  \
  }
  WRITE(8);
  WRITE(16);
  WRITE(32);
  WRITE(64);
#undef WRITE
  void MemoryWrite128(std::uint64_t addr, Vector v) override { access(addr, 16, 1, v); }
#define EXCLUSIVE(bits)                                                                            \
  bool MemoryWriteExclusive##bits(std::uint64_t addr, std::uint##bits##_t value,                   \
                                  std::uint##bits##_t expected) override {                         \
    Vector v{value, 0}, e{expected, 0};                                                            \
    return access(addr, bits / 8, 2, v, e.data()) && v[0] != 0;                                    \
  }
  EXCLUSIVE(8);
  EXCLUSIVE(16);
  EXCLUSIVE(32);
  EXCLUSIVE(64);
#undef EXCLUSIVE
  bool MemoryWriteExclusive128(std::uint64_t addr, Vector v, Vector e) override {
    return access(addr, 16, 2, v, e.data()) && v[0] != 0;
  }
  void InterpreterFallback(std::uint64_t pc, size_t) override { stop(1, 0, pc); }
  void CallSVC(std::uint32_t imm) override { stop(2, imm, jit->GetPC() - 4); }
  void ExceptionRaised(std::uint64_t pc, Dynarmic::A64::Exception exception) override {
    switch (exception) {
    case Dynarmic::A64::Exception::WaitForInterrupt:
    case Dynarmic::A64::Exception::WaitForEvent:
    case Dynarmic::A64::Exception::SendEvent:
    case Dynarmic::A64::Exception::SendEventLocal:
    case Dynarmic::A64::Exception::Yield:
      return;
    default:
      break;
    }
    stop(3, static_cast<unsigned>(exception), pc);
  }
  void InstructionCacheOperationRaised(Dynarmic::A64::InstructionCacheOperation op,
                                       std::uint64_t value) override {
    // Eden invalidates its current instruction page before processing IC.
    callbacks.instruction_cache(context);
    switch (op) {
    case Dynarmic::A64::InstructionCacheOperation::InvalidateByVAToPoU:
      jit->InvalidateCacheRange(value & ~std::uint64_t{63}, 64);
      break;
    case Dynarmic::A64::InstructionCacheOperation::InvalidateAllToPoU:
      jit->ClearCache();
      break;
    default:
      break;
    }
    jit->HaltExecution(HaltReason::CacheInvalidation);
  }
  void AddTicks(std::uint64_t) override { std::terminate(); }
  std::uint64_t GetTicksRemaining() override { std::terminate(); }
  std::uint64_t GetCNTPCT() override { return callbacks.counter(context); }
};
} // namespace
extern "C" {
#if defined(__x86_64__) || defined(_M_X64)
BlockCache *nixe_dynarmic_cache_create() noexcept {
  try {
    return new BlockCache(Dynarmic::A64::CreateBlockCache());
  } catch (const std::exception &e) {
    last_error = e.what();
    return nullptr;
  }
}
void nixe_dynarmic_cache_destroy(BlockCache *cache) noexcept { delete cache; }
bool nixe_dynarmic_resolve_fault(Core* core, std::uint64_t pc, std::uint64_t* call,
                                std::uint64_t* ret, bool (*recover_alias)(void*),
                                void* context) noexcept {
  return core->jit->ResolveFastmemFault(pc, *call, *ret, recover_alias, context);
}
#endif
const char *nixe_dynarmic_error() noexcept { return last_error.c_str(); }
void *nixe_dynarmic_create(NixeCallbacks cb,
#if defined(__x86_64__) || defined(_M_X64)
                           const BlockCache *cache,
#endif
                           std::uintptr_t arena, std::uintptr_t page_table,
                           size_t bits, std::uint8_t page_table_read_marked_bit,
                           std::uint32_t frequency, std::uint32_t ctr,
                           std::uint32_t dczid, bool extended_isa, const std::uint64_t *counter_base,
                           std::uint64_t counter_multiplier) noexcept {
  try {
#if !defined(__x86_64__) && !defined(_M_X64)
    const BlockCache disabled;
    const auto *cache = &disabled;
#endif
    return new Core(cb, *cache, arena, page_table, bits, page_table_read_marked_bit, frequency, ctr, dczid, extended_isa,
                    counter_base, counter_multiplier);
  } catch (const std::exception &e) {
    last_error = e.what();
    return nullptr;
  }
}
void nixe_dynarmic_destroy(Core *core) noexcept { delete core; }
void nixe_dynarmic_halt(Core *core) noexcept { core->jit->HaltExecution(); }
void nixe_dynarmic_clear_halt(Core *core) noexcept {
  core->jit->ClearHalt(HaltReason::UserDefined1 | HaltReason::MemoryAbort);
}
void nixe_dynarmic_clear_exclusive(Core *core) noexcept { core->jit->ClearExclusiveState(); }
bool nixe_dynarmic_invalidate(Core *core, std::uint64_t addr, size_t size) noexcept {
  try {
    if (size == 0)
      core->jit->ClearCache();
    else
      core->jit->InvalidateCacheRange(addr, size);
    return true;
  } catch (const std::exception &e) {
    last_error = e.what();
    return false;
  }
}
// Complete transfers occur at scheduler switches or explicit snapshot
// consumers. Ordinary SVCs access only their needed registers while this
// context stays native.
// https://git.eden-emu.dev/eden-emu/eden/raw/commit/67bada77f8a43a90da2e94e89b8e7da73c256989/src/core/arm/dynarmic/arm_dynarmic_64.cpp
void nixe_dynarmic_load(Core *core, const NixeState *state) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement;
#endif
  std::array<std::uint64_t, 31> registers;
  std::array<Vector, 32> vectors;
  std::memcpy(registers.data(), state->x, sizeof(state->x));
  std::memcpy(vectors.data(), state->vectors, sizeof(state->vectors));
  core->jit->SetRegisters(registers);
  core->jit->SetVectors(vectors);
  core->jit->SetPC(state->pc);
  core->jit->SetSP(state->sp);
  core->jit->SetPstate(state->nzcv);
  core->jit->SetFpcr(state->fpcr);
  core->jit->SetFpsr(state->fpsr);
  core->tpidr = state->tpidr;
  core->tpidrro = state->tpidrro;
}
void nixe_dynarmic_save(Core *core, NixeState *state) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement;
#endif
  const auto registers = core->jit->GetRegisters();
  const auto vectors = core->jit->GetVectors();
  std::memcpy(state->x, registers.data(), sizeof(state->x));
  std::memcpy(state->vectors, vectors.data(), sizeof(state->vectors));
  state->pc = core->jit->GetPC();
  state->sp = core->jit->GetSP();
  state->nzcv = core->jit->GetPstate();
  state->fpcr = core->jit->GetFpcr();
  state->fpsr = core->jit->GetFpsr();
  state->tpidr = core->tpidr;
  state->tpidrro = core->tpidrro;
}
// X0-X30, SP, PC, TPIDR_EL0, TPIDRRO_EL0, NZCV, FPCR, FPSR.
// Rust validates these identifiers; only the unique stopped-context owner
// calls.
std::uint64_t nixe_dynarmic_read(Core *core, std::uint32_t reg) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement{reg >= 35 ? 4u : 8u};
#endif
  if (reg < 31)
    return core->jit->GetRegister(reg);
  switch (reg) {
  case 31:
    return core->jit->GetSP();
  case 32:
    return core->jit->GetPC();
  case 33:
    return core->tpidr;
  case 34:
    return core->tpidrro;
  case 35:
    return core->jit->GetPstate();
  case 36:
    return core->jit->GetFpcr();
  case 37:
    return core->jit->GetFpsr();
  default:
    std::terminate();
  }
}
void nixe_dynarmic_write(Core *core, std::uint32_t reg, std::uint64_t value) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement{reg >= 35 ? 4u : 8u};
#endif
  if (reg < 31) {
    core->jit->SetRegister(reg, value);
    return;
  }
  switch (reg) {
  case 31:
    core->jit->SetSP(value);
    break;
  case 32:
    core->jit->SetPC(value);
    break;
  case 33:
    core->tpidr = value;
    break;
  case 34:
    core->tpidrro = value;
    break;
  case 35:
    core->jit->SetPstate(static_cast<std::uint32_t>(value));
    break;
  case 36:
    core->jit->SetFpcr(static_cast<std::uint32_t>(value));
    break;
  case 37:
    core->jit->SetFpsr(static_cast<std::uint32_t>(value));
    break;
  default:
    std::terminate();
  }
}
void nixe_dynarmic_read_vector(Core *core, std::uint32_t reg, std::uint64_t *value) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement{16};
#endif
  const auto vector = core->jit->GetVector(reg);
  std::memcpy(value, &vector, sizeof(vector));
}
void nixe_dynarmic_write_vector(Core *core, std::uint32_t reg,
                                const std::uint64_t *value) noexcept {
#ifdef NIXE_PERFORMANCE_COUNTERS
  StateMeasurement measurement{16};
#endif
  Vector vector;
  std::memcpy(&vector, value, sizeof(vector));
  core->jit->SetVector(reg, vector);
}
bool nixe_dynarmic_run(Core *core, void *context, NixeExit *result) noexcept {
  try {
    core->context = context;
    core->exit = {};
#ifdef DYNARMIC_JIT_DIAGNOSTICS
    if (core->diagnostics) core->diagnostics->enter();
#endif
    const auto halt = core->jit->Run();
#ifdef DYNARMIC_JIT_DIAGNOSTICS
    if (core->diagnostics) core->diagnostics->snapshot();
#endif
    if (Dynarmic::Has(halt, HaltReason::MemoryAbort) && core->exit.kind == 0) {
      core->exit = {4, 0, core->jit->GetPC()};
    }
    // Return with the faulting/SVC instruction selected. Runtime applies the
    // service continuation once; normalize here without a second FFI call.
    if (core->exit.kind == 1 || core->exit.kind == 2 ||
        (core->exit.kind == 3 &&
         (core->exit.detail <= 2 || core->exit.detail == 8 || core->exit.detail == 9))) {
      core->jit->SetPC(core->exit.pc);
    }
    *result = core->exit;
    core->context = nullptr;
    return true;
  } catch (const std::exception &e) {
    core->context = nullptr;
    last_error = e.what();
    return false;
  }
}
}
