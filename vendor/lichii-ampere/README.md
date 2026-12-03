# Ampere vertex instruction lowering

Nixe uses these headers to translate two Ampere vertex programs to Maxwell instructions on the proprietary NVIDIA Vulkan driver. Nixe compiles the result with its own Maxwell frontend and SPIR-V backend. The local change preserves the single-component store to attribute 0x5c for the primitive shading-rate table.

The headers retain their upstream copyright and license notices. [Upstream revision d17f0eee](https://github.com/zortos293/Lichii/tree/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere)
