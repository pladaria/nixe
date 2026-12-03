// Adapt original Ampere instruction words to Nixe's existing Maxwell frontend.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/native_lowering.cpp
#include <cstring>
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

// Return the required output capacity in words, or zero on failure. Storage on
// both sides of the ABI remains owned by the allocator that created it.
extern "C" size_t nixe_lower_vertex(const u32* words, size_t count, u64* output,
                                    size_t capacity, u32* texture_bank) noexcept {
    try {
        std::vector<Shader::Ampere::Instruction> input(count);
        std::memcpy(input.data(), words, count * sizeof(input[0]));
        auto program = Shader::Ampere::LowerToMaxwell(input);
        if (!program || program.source_size != count * sizeof(input[0]))
            return 0;
        *texture_bank = program.required_texture_buffer;
        if (program.instructions.size() <= capacity)
            std::copy(program.instructions.begin(), program.instructions.end(), output);
        return program.instructions.size();
    } catch (...) {
        return 0;
    }
}
