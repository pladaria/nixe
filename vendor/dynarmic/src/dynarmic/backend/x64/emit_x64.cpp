// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/emit_x64.h"

#include <algorithm>
#include <iterator>

#include <mcl/assert.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/backend/x64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

EmitContext::EmitContext(RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& labels, boost::container::stable_vector<DeferredEmit>& deferred_emits, boost::container::stable_vector<DeferredEmit>& cold_emits)
        : reg_alloc(reg_alloc), block(block), deferred_emits(deferred_emits), cold_emits(cold_emits), labels(labels) {
    DEBUG_ASSERT(deferred_emits.empty() && cold_emits.empty());
}

EmitContext::~EmitContext() {
    deferred_emits.clear();
    cold_emits.clear();
}

void EmitContext::EraseInstruction(IR::Inst* inst) {
    block.Instructions().erase(inst);
    inst->ClearArgs();
}

EmitX64::EmitX64(BlockOfCode& code, HostLocSet gpr_candidates, bool spill_to_free_gpr, bool scratch_copy_to_free_reg)
        : code(code), reg_alloc(code, gpr_candidates, any_xmm, spill_to_free_gpr, scratch_copy_to_free_reg) {
    exception_handler.Register(code);
}

EmitX64::~EmitX64() = default;

bool IsZeroExtendedU32Producer(const IR::Inst* inst) {
    // These emitters always write a 32-bit destination, clearing its upper half.
    switch (inst->GetOpcode()) {
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::Add32:
    case IR::Opcode::Sub32:
    case IR::Opcode::ConditionalSelect32:
        return true;
    default:
        return false;
    }
}

std::optional<EmitX64::BlockDescriptor> EmitX64::GetBasicBlock(IR::LocationDescriptor descriptor) const {
    const auto& table = blocks[BlockShard(descriptor)];
    const auto it = table.find(descriptor);
    if (it == table.end() || !it->second.entrypoint)
        return std::nullopt;
    return BlockDescriptor{it->second.entrypoint, it->second.size};
}

void EmitX64::EmitVoid(EmitContext&, IR::Inst*) {
}

void EmitX64::EmitIdentity(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!args[0].IsImmediate()) {
        ctx.reg_alloc.DefineValue(inst, args[0]);
    }
}

void EmitX64::EmitBreakpoint(EmitContext&, IR::Inst*) {
    code.int3();
}

void EmitX64::EmitCallHostFunction(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, args[1], args[2], args[3]);
    code.mov(rax, args[0].GetImmediateU64());
    code.call(rax);
}

void EmitX64::PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target) {
    using namespace Xbyak::util;

    code.mov(index_reg.cvt32(), dword[r15 + code.GetJitStateInfo().offsetof_rsb_ptr]);

    code.mov(loc_desc_reg, target.Value());

    Link(target, PatchKind::MovRcx);

    code.mov(qword[r15 + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_location_descriptors], loc_desc_reg);
    code.mov(qword[r15 + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_codeptrs], rcx);

    code.add(index_reg.cvt32(), 1);
    code.and_(index_reg.cvt32(), u32(code.GetJitStateInfo().rsb_ptr_mask));
    code.mov(dword[r15 + code.GetJitStateInfo().offsetof_rsb_ptr], index_reg.cvt32());
}

void EmitX64::EmitVerboseDebuggingOutput(RegAlloc& reg_alloc) {
    code.sub(rsp, sizeof(RegisterData));
    code.stmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i], Xbyak::Reg64{i});
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i], Xbyak::Xmm{i});
    }
    code.lea(rax, ptr[code.SpillBase(sizeof(RegisterData))]);
    code.mov(xword[rsp + offsetof(RegisterData, spill)], rax);

    reg_alloc.EmitVerboseDebuggingOutput();

    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(Xbyak::Reg64{i}, qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i]);
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(Xbyak::Xmm{i}, xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i]);
    }
    code.ldmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    code.add(rsp, sizeof(RegisterData));
}

void EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u64 unique_hash_of_target = args[0].GetImmediateU64();

    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    const Xbyak::Reg64 loc_desc_reg = ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 index_reg = ctx.reg_alloc.ScratchGpr();

    PushRSBHelper(loc_desc_reg, index_reg, IR::LocationDescriptor{unique_hash_of_target});
}

void EmitX64::EmitGetCarryFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetOverflowFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetGEFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetUpperFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetLowerFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetNZFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    const Xbyak::Reg64 nz = ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(args[0]).changeBit(bitsize);
    code.test(value, value);
    code.lahf();
    code.movzx(eax, ah);
    ctx.reg_alloc.DefineValue(inst, nz);
}

void EmitX64::EmitGetNZCVFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    const Xbyak::Reg64 nzcv = ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(args[0]).changeBit(bitsize);
    code.test(value, value);
    code.lahf();
    code.mov(al, 0);
    ctx.reg_alloc.DefineValue(inst, nzcv);
}

void EmitX64::EmitGetCFlagFromNZCV(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
        const u32 value = (args[0].GetImmediateU32() >> 8) & 1;
        code.mov(result, value);
        ctx.reg_alloc.DefineValue(inst, result);
    } else {
        const Xbyak::Reg32 result = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
        code.shr(result, 8);
        code.and_(result, 1);
        ctx.reg_alloc.DefineValue(inst, result);
    }
}

void EmitX64::EmitNZCVFromPackedFlags(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.ScratchGpr().cvt32();
        u32 value = 0;
        value |= mcl::bit::get_bit<31>(args[0].GetImmediateU32()) ? (1 << 15) : 0;
        value |= mcl::bit::get_bit<30>(args[0].GetImmediateU32()) ? (1 << 14) : 0;
        value |= mcl::bit::get_bit<29>(args[0].GetImmediateU32()) ? (1 << 8) : 0;
        value |= mcl::bit::get_bit<28>(args[0].GetImmediateU32()) ? (1 << 0) : 0;
        code.mov(nzcv, value);
        ctx.reg_alloc.DefineValue(inst, nzcv);
    } else if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();

        code.shr(nzcv, 28);
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv, nzcv, tmp);

        ctx.reg_alloc.DefineValue(inst, nzcv);
    } else {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

        code.shr(nzcv, 28);
        code.imul(nzcv, nzcv, NZCV::to_x64_multiplier);
        code.and_(nzcv, NZCV::x64_mask);

        ctx.reg_alloc.DefineValue(inst, nzcv);
    }
}

void EmitX64::EmitAddCycles(size_t cycles) {
    ASSERT(cycles < std::numeric_limits<s32>::max());
    code.sub(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], static_cast<u32>(cycles));
}

Xbyak::Label EmitX64::EmitCond(IR::Cond cond) {
    Xbyak::Label pass;

    if (code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr()) {
        // Live CF has ARM carry polarity; HI/LS require its inverse on x86-64.
        if (cond == IR::Cond::HI || cond == IR::Cond::LS)
            code.cmc();
        code.nzcv_live_pos = nullptr;
    } else {
        code.mov(eax, dword[r15 + code.GetJitStateInfo().offsetof_cpsr_nzcv]);
        code.LoadRequiredFlagsForCondFromRax(cond);
    }

    switch (cond) {
    case IR::Cond::EQ:
        code.jz(pass);
        break;
    case IR::Cond::NE:
        code.jnz(pass);
        break;
    case IR::Cond::CS:
        code.jc(pass);
        break;
    case IR::Cond::CC:
        code.jnc(pass);
        break;
    case IR::Cond::MI:
        code.js(pass);
        break;
    case IR::Cond::PL:
        code.jns(pass);
        break;
    case IR::Cond::VS:
        code.jo(pass);
        break;
    case IR::Cond::VC:
        code.jno(pass);
        break;
    case IR::Cond::HI:
        code.ja(pass);
        break;
    case IR::Cond::LS:
        code.jna(pass);
        break;
    case IR::Cond::GE:
        code.jge(pass);
        break;
    case IR::Cond::LT:
        code.jl(pass);
        break;
    case IR::Cond::GT:
        code.jg(pass);
        break;
    case IR::Cond::LE:
        code.jle(pass);
        break;
    default:
        ASSERT_MSG(false, "Unknown cond {}", static_cast<size_t>(cond));
        break;
    }

    return pass;
}

EmitX64::BlockDescriptor EmitX64::RegisterBlock(const IR::LocationDescriptor& descriptor, CodePtr entrypoint, size_t size, CodePtr cold_begin, size_t cold_size) {
    if (PerfMapEnabled()) {
        const auto name = LocationDescriptorToFriendlyName(descriptor);
        PerfMapRegister(entrypoint, static_cast<const u8*>(entrypoint) + size, name);
        if (cold_size)
            PerfMapRegister(cold_begin, static_cast<const u8*>(cold_begin) + cold_size, name + "_cold");
    }
    auto& block = blocks[BlockShard(descriptor)][descriptor];
    ASSERT(size + cold_size <= UINT32_MAX);
    block.entrypoint = entrypoint;
    block.size = static_cast<u32>(size + cold_size);
    Patch(descriptor, block);
    return {entrypoint, block.size};
}

void EmitX64::EmitTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    std::visit([this, initial_location, is_single_step](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, IR::Term::LeafTerminal>) {
            EmitTerminal(x, initial_location, is_single_step);
        } else if constexpr (!std::is_same_v<T, IR::Term::Invalid>) {
            this->EmitTerminalImpl(x, initial_location, is_single_step);
        } else {
            ASSERT_MSG(false, "Invalid terminal");
        }
    },
               terminal);
}

void EmitX64::EmitTerminal(const IR::Term::LeafTerminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    std::visit([this, initial_location, is_single_step](const auto& x) {
        EmitTerminalImpl(x, initial_location, is_single_step);
    },
               terminal);
}

void EmitX64::EmitPatch(IR::LocationDescriptor target, PatchKind kind, CodePtr entrypoint) {
    switch (kind) {
    case PatchKind::Jg:
        EmitPatchJg(target, entrypoint);
        break;
    case PatchKind::Jz:
        EmitPatchJz(target, entrypoint);
        break;
    case PatchKind::Jmp:
        EmitPatchJmp(target, entrypoint);
        break;
    case PatchKind::MovRcx:
        EmitPatchMovRcx(entrypoint);
        break;
    }
}

void EmitX64::Link(IR::LocationDescriptor target, PatchKind kind) {
    auto& block = blocks[BlockShard(target)][target];
    const size_t offset = code.getCurr() - code.getCode();
    ASSERT(offset <= UINT32_MAX && links.size() < (UINT32_MAX >> 2));
    links.push_back({static_cast<u32>(offset), block.incoming});
    block.incoming = (static_cast<u32>(links.size()) << 2) | static_cast<u32>(kind);
    EmitPatch(target, kind, block.entrypoint);
}

void EmitX64::Patch(IR::LocationDescriptor target, const BlockEntry& block) {
    if (!block.incoming)
        return;
    const CodePtr saved = code.getCurr();
    for (u32 link = block.incoming; link;) {
        const auto& site = links[(link >> 2) - 1];
        code.SetCodePtr(code.getCode() + site.offset);
        EmitPatch(target, static_cast<PatchKind>(link & 3), block.entrypoint);
        link = site.previous;
    }
    code.SetCodePtr(saved);
}

void EmitX64::AddFastmemPatch(CodePtr site, CodePtr resume, void (*callback)(), const DoNotFastmemMarker& marker, bool recompile) {
    const u64 base = std::bit_cast<u64>(code.getCode());
    const auto offset = [base](auto address) {
        const u64 delta = std::bit_cast<u64>(address) - base;
        ASSERT(delta <= UINT32_MAX);
        return static_cast<u32>(delta);
    };
    const auto [location, name] = marker;
    ASSERT(name < (1u << 31));
    const FastmemPatchInfo patch{offset(site), offset(resume), offset(callback), name, recompile, location};
    const size_t region = patch.rip >> fastmem_region_shift;
    if (region >= fastmem_patches.size()) {
        fastmem_patches.resize(region + 1);
    }
    auto& entries = fastmem_patches[region];
    // Exclusive reads register immediately. Cold fallbacks for earlier sites
    // in the same block can arrive later. Keep the first entry for a site.
    if (entries.empty() || entries.back().rip < patch.rip) {
        entries.push_back(patch);
        return;
    }
    const auto pos = std::ranges::lower_bound(entries, patch.rip, {}, &FastmemPatchInfo::rip);
    if (pos->rip != patch.rip) {
        entries.insert(pos, patch);
    }
}

const EmitX64::FastmemPatchInfo* EmitX64::FindFastmemPatch(u64 offset) const {
    const u64 region = offset >> fastmem_region_shift;
    if (region >= fastmem_patches.size()) {
        return nullptr;
    }
    const auto& entries = fastmem_patches[region];
    const auto pos = std::ranges::lower_bound(entries, offset, {}, &FastmemPatchInfo::rip);
    return pos != entries.end() && pos->rip == offset ? &*pos : nullptr;
}

void EmitX64::ClearCache() {
    for (auto& table : blocks)
        table.clear();
    links.clear();
    fastmem_patches.clear();

    PerfMapClear(code.GetCodeBegin(), code.getCode() + code.GetTotalCodeSize());
}

void EmitX64::InvalidateBasicBlocks(const LocationDescriptorSet& locations) {
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    for (const auto& descriptor : locations) {
        auto& table = blocks[BlockShard(descriptor)];
        const auto it = table.find(descriptor);
        if (it == table.end() || !it->second.entrypoint)
            continue;

        // The callers remain live and must relink when this target returns.
        auto& block = it.value();
        block.entrypoint = nullptr;
        block.size = 0;
        Patch(descriptor, block);
        InvalidateFastDispatch(descriptor);
    }
}

}  // namespace Dynarmic::Backend::X64
