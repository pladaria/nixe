/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>

#include <boost/container/small_vector.hpp>
#include <boost/smart_ptr/shared_ptr.hpp>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

class RegAlloc;
using FastmemFaultSites = boost::container::small_vector<unsigned, 2>;

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& labels, boost::container::stable_vector<DeferredEmit>& deferred_emits, boost::container::stable_vector<DeferredEmit>& cold_emits);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    bool CanOmitFastmemBoundsCheck(IR::Value address) const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
    std::span<const unsigned> fastmem_fault_sites;
};

class A64EmitX64 final : public EmitX64 {
public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    struct Body;
    // One translation attempt, including any prefix fetched while checking a
    // stale template. Unused words are never read or cleared.
    struct Source {
        std::array<u32, 128> words;
        size_t count = 0;
        std::optional<size_t> set;
        std::span<const unsigned> faults;
        bool missing = false;
        boost::shared_ptr<const Body> observed;
    };
    std::optional<BlockDescriptor> Reuse(IR::Block& block, IR::LocationDescriptor location, Source& source);
    BlockDescriptor Emit(IR::Block& block, const Source& source, const Body* cached = nullptr);

    void ClearCache() override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

    std::optional<FakeCall> ResolveFastmemFault(u64 rip, bool (*recover_alias)(void*), void* context);

protected:
    bool body_has_link = false;
    bool check_bit_in_zf = false;
    std::optional<IR::LocationDescriptor> host_call_return_target;
    const A64::UserConfig conf;
    A64::Jit* jit_interface;
    BlockRangeInformation<u64> block_ranges;

    struct FastDispatchEntry {
        u64 location_descriptor = 0xFFFF'FFFF'FFFF'FFFFull;
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    // Four entries share a cache line; full compilation-context tags guard every hit.
    static constexpr size_t fast_dispatch_table_size = 1 << 16;
    static constexpr size_t fast_dispatch_set_size = 4;
    static constexpr u64 fast_dispatch_table_mask = (fast_dispatch_table_size - fast_dispatch_set_size) * sizeof(FastDispatchEntry);
    alignas(64) std::array<FastDispatchEntry, fast_dispatch_table_size> fast_dispatch_table;
    void ClearFastDispatchTable();

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    MemoryFallbacks read_fallbacks{};
    MemoryFallbacks write_fallbacks{};
    MemoryFallbacks exclusive_write_fallbacks{};
    void GenFastmemFallbacks();

    const void* terminal_handler_pop_rsb_hint;
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    FastDispatchEntry& (*fast_dispatch_table_lookup)(u64) = nullptr;
    void GenTerminalHandlers();

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
    void EmitHostCall(IR::LocationDescriptor return_target);
    Xbyak::Address CheckBitAddress() const;
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    tsl::robin_map<IR::LocationDescriptor, FastmemFaultSites, CodeCacheHash> fastmem_faults;
    bool WasFastmemFaulted(const A64EmitContext& ctx, const DoNotFastmemMarker& marker) const {
        const auto& sites = ctx.fastmem_fault_sites;
        return std::find(sites.begin(), sites.end(), std::get<1>(marker)) != sites.end();
    }
    void RememberFastmemFault(const DoNotFastmemMarker& marker);
    struct FastmemSite {
        u64 location;
        u32 offset;
        u32 after;
        u32 name;
        FastmemOperand operand;
    };
    friend class A64::BlockCache;
    bool EmitInstructions(A64EmitContext& ctx);
    const u8* hot_begin = nullptr;
    std::vector<FastmemSite> fastmem_sites;
    void EmitFastmemSite(IR::LocationDescriptor block, const FastmemSite& site);
    void EmitMemoryAbort(u64 location);
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    FakeCall FastmemCallback(u64 rip);

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    void DeferFastmem(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* abort, Xbyak::Label* end,
                      CodePtr site, FastmemOperand operand);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst, const std::optional<DoNotFastmemMarker>& fastmem_marker);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst, const std::optional<DoNotFastmemMarker>& fastmem_marker);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    tsl::robin_map<u64, CodePtr, CodeCacheHash> exit_stubs;
    std::vector<std::pair<u64, Xbyak::Label*>> pending_exit_stubs;
    bool emitting_block = false;
    Xbyak::Label* PendingExitStub(const IR::LocationDescriptor& target);
    void FlushPendingExitStubs();
    void EmitUnlinkedExit(const IR::LocationDescriptor& target);
    void EmitCompactPatch(const IR::LocationDescriptor& target, CodePtr target_code_ptr, int condition);

    // Patching
    void InvalidateFastDispatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;
};

}  // namespace Dynarmic::Backend::X64
