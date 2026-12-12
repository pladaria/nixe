//! Immutable native vertex descriptions, shared by the channel and recorded commands.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/vertex_input_cache.h
use crate::native::vertex_format::Attribute;
use crate::{DeviceProfile, VulkanError, cache::GraphicsState};
use ash::vk;
use nixe_shader_recompiler::types::AttributeType;
use smallvec::SmallVec;
use std::sync::Arc;

pub(crate) struct VertexInput {
    pub(crate) bindings: SmallVec<[vk::VertexInputBindingDescription2EXT<'static>; 32]>,
    pub(crate) attributes: SmallVec<[vk::VertexInputAttributeDescription2EXT<'static>; 32]>,
    pub(in crate::native) types: [AttributeType; 32],
}
impl Default for VertexInput {
    fn default() -> Self {
        Self {
            bindings: SmallVec::new(),
            attributes: SmallVec::new(),
            types: [AttributeType::Disabled; 32],
        }
    }
}
impl VertexInput {
    pub(crate) fn host(state: &GraphicsState) -> Self {
        Self {
            types: [AttributeType::Disabled; 32],
            bindings: state
                .vertex_bindings
                .iter()
                .map(|binding| {
                    vk::VertexInputBindingDescription2EXT::default()
                        .binding(binding.binding)
                        .stride(binding.stride)
                        .input_rate(binding.rate)
                        .divisor(
                            state
                                .vertex_divisors
                                .iter()
                                .find(|&&(index, _)| index == binding.binding)
                                .map_or(1, |&(_, divisor)| divisor),
                        )
                })
                .collect(),
            attributes: state
                .vertex_attributes
                .iter()
                .map(|attribute| {
                    vk::VertexInputAttributeDescription2EXT::default()
                        .location(attribute.location)
                        .binding(attribute.binding)
                        .format(attribute.format)
                        .offset(attribute.offset)
                })
                .collect(),
        }
    }
    pub(crate) fn validate(&self, profile: &DeviceProfile) -> Result<(), VulkanError> {
        let limits = &profile.limits;
        if self.bindings.len() > limits.max_vertex_input_bindings as usize
            || self.attributes.len() > limits.max_vertex_input_attributes as usize
            || self.bindings.iter().any(|binding| {
                binding.binding >= limits.max_vertex_input_bindings
                    || binding.binding >= 32
                    || binding.stride > limits.max_vertex_input_binding_stride
            })
            || self.attributes.iter().any(|attribute| {
                attribute.location >= limits.max_vertex_input_attributes
                    || attribute.offset > limits.max_vertex_input_attribute_offset
                    || !self
                        .bindings
                        .iter()
                        .any(|binding| binding.binding == attribute.binding)
            })
        {
            return Err(VulkanError::InvalidResource(
                "vertex input exceeds native limits or selects an absent binding",
            ));
        }
        let mut seen = 0u32;
        for binding in &self.bindings {
            if !matches!(
                binding.input_rate,
                vk::VertexInputRate::VERTEX | vk::VertexInputRate::INSTANCE
            ) {
                return Err(VulkanError::InvalidResource("invalid vertex input rate"));
            }
            let bit = 1 << binding.binding;
            if seen & bit != 0 {
                return Err(VulkanError::InvalidResource("duplicate vertex binding"));
            }
            seen |= bit;
            validate_divisor(
                binding.input_rate == vk::VertexInputRate::INSTANCE,
                binding.divisor,
                profile,
            )?;
        }
        let mut locations = 0u32;
        for attribute in &self.attributes {
            if attribute.location >= 32 || locations & (1 << attribute.location) != 0 {
                return Err(VulkanError::InvalidResource(
                    "duplicate or unsupported host vertex location",
                ));
            }
            locations |= 1 << attribute.location;
            if !usize::try_from(attribute.format.as_raw())
                .ok()
                .and_then(|index| profile.formats.get(index))
                .map(|p| {
                    p.buffer_features
                        .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
                })
                .unwrap_or(false)
            {
                return Err(VulkanError::Compilation(
                    format!(
                        "vertex attribute {}: format {:?} lacks native VERTEX_BUFFER support",
                        attribute.location, attribute.format
                    )
                    .into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_host(
        &self,
        profile: &DeviceProfile,
        state: &GraphicsState,
    ) -> Result<(), VulkanError> {
        self.validate(profile)?;
        let mut seen = 0u32;
        for &(binding, _) in state.vertex_divisors.iter() {
            if binding >= 32
                || seen & (1 << binding) != 0
                || !self
                    .bindings
                    .iter()
                    .any(|b| b.binding == binding && b.input_rate == vk::VertexInputRate::INSTANCE)
            {
                return Err(VulkanError::InvalidResource(
                    "duplicate or absent instanced vertex divisor binding",
                ));
            }
            seen |= 1 << binding;
        }
        Ok(())
    }

    pub(in crate::native) fn used_bindings(&self, attributes: u32) -> u32 {
        self.attributes
            .iter()
            .filter(|a| attributes & (1 << a.location) != 0)
            .fold(0, |mask, a| mask | (1 << a.binding))
    }
    /// Static hosts consume these fields in their compiled key. Dynamic hosts
    /// keep the shared native description and never construct these arrays.
    pub(in crate::native) fn set_static(&self, state: &mut GraphicsState) {
        state.vertex_bindings = self
            .bindings
            .iter()
            .map(|b| crate::cache::VertexBinding {
                binding: b.binding,
                stride: b.stride,
                rate: b.input_rate,
            })
            .collect();
        state.vertex_attributes = self
            .attributes
            .iter()
            .map(|a| crate::cache::VertexAttribute {
                location: a.location,
                binding: a.binding,
                format: a.format,
                offset: a.offset,
            })
            .collect();
        state.vertex_divisors = self
            .bindings
            .iter()
            .filter(|b| b.input_rate == vk::VertexInputRate::INSTANCE)
            .map(|b| (b.binding, b.divisor))
            .collect();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Platform {
    Maxwell,
    Ampere,
}
#[derive(Clone, PartialEq, Eq)]
struct Key {
    attributes: [u32; 32],
    streams: [u32; 32],
    divisors: [u32; 32],
    instanced: u32,
    invalid_instances: u32,
    attributes_count: u32,
    bindings_count: u32,
    platform: Platform,
}
impl Key {
    fn capture(platform: Platform, read: impl Fn(u32) -> u32, profile: &DeviceProfile) -> Self {
        let mut instanced = 0;
        let mut invalid_instances = 0;
        for binding in 0..32 {
            let value = read(0x1880 + binding * 4);
            instanced |= u32::from(value != 0) << binding;
            invalid_instances |= u32::from(platform == Platform::Ampere && value > 1) << binding;
        }
        Self {
            attributes: std::array::from_fn(|i| read(0x1160 + i as u32 * 4)),
            streams: std::array::from_fn(|i| {
                read(0x1c00 + i as u32 * 16)
                    & if platform == Platform::Ampere {
                        0x1fff
                    } else {
                        0xfff
                    }
            }),
            divisors: std::array::from_fn(|i| {
                if instanced & (1 << i) != 0 {
                    read(0x1c0c + i as u32 * 16)
                } else {
                    1
                }
            }),
            instanced,
            invalid_instances,
            attributes_count: if platform == Platform::Ampere {
                32
            } else {
                profile.limits.max_vertex_input_attributes.min(32)
            },
            bindings_count: profile.limits.max_vertex_input_bindings.min(32),
            platform,
        }
    }
    fn hash(&self) -> u64 {
        // Same complete, direct-mapped identity as the reference; platform also
        // distinguishes its verified active-stream and boolean semantics.
        let mut hash = 0x9E3779B97F4A7C15u64
            ^ ((u64::from(self.attributes_count) << 32) | u64::from(self.bindings_count));
        let mut mix = |value: u64| {
            hash = (hash ^ value).wrapping_mul(0xFF51AFD7ED558CCD);
            hash ^= hash >> 32;
        };
        for i in (0..32).step_by(2) {
            for values in [&self.attributes, &self.streams, &self.divisors] {
                mix(u64::from(values[i]) | (u64::from(values[i + 1]) << 32));
            }
        }
        mix(u64::from(self.instanced) | (u64::from(self.invalid_instances) << 32));
        mix(u64::from(self.platform == Platform::Ampere));
        hash
    }
    fn build(&self, profile: &DeviceProfile) -> Result<VertexInput, VulkanError> {
        let mut input = VertexInput::default();
        let mut used = 0u32;
        for location in 0..self.attributes_count {
            let word = self.attributes[location as usize];
            let attribute = Attribute::from_guest(word);
            if !attribute.enabled()
                || (self.platform == Platform::Maxwell && attribute.buffer() >= self.bindings_count)
            {
                continue;
            }
            crate::native::vertex_format::reject_bgra(word, location)?;
            input.types[location as usize] = match attribute.kind() {
                3 => AttributeType::SignedInt,
                4 => AttributeType::UnsignedInt,
                5 if profile.emulate_scaled_formats => AttributeType::UnsignedScaled,
                6 if profile.emulate_scaled_formats => AttributeType::SignedScaled,
                _ => AttributeType::Float,
            };
            input.attributes.push(
                vk::VertexInputAttributeDescription2EXT::default()
                    .location(location)
                    .binding(attribute.buffer())
                    .format(attribute.format(profile, location)?)
                    .offset(attribute.offset()),
            );
            used |= 1 << attribute.buffer();
        }
        for binding in 0..32 {
            if self.platform == Platform::Ampere {
                if used & (1 << binding) == 0 {
                    continue;
                }
                validate_ampere_stream(binding, self.streams[binding as usize], profile)?;
                if self.invalid_instances & (1 << binding) != 0 {
                    return Err(VulkanError::Compilation(
                        format!("C797 vertex binding {binding}: invalid instance boolean").into(),
                    ));
                }
            } else if binding >= self.bindings_count {
                break;
            }
            let instance = self.instanced & (1 << binding) != 0;
            input.bindings.push(
                vk::VertexInputBindingDescription2EXT::default()
                    .binding(binding)
                    .stride(self.streams[binding as usize] & 0xfff)
                    .input_rate(if instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    })
                    .divisor(self.divisors[binding as usize]),
            );
        }
        input.validate(profile)?;
        Ok(input)
    }
}
struct Entry {
    hash: u64,
    key: Key,
    value: Arc<VertexInput>,
}
pub(in crate::native) struct VertexInputs {
    slots: Vec<Option<Entry>>,
    pub empty: Arc<VertexInput>,
    requests: u64,
    hits: u64,
}
impl Default for VertexInputs {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            empty: Arc::default(),
            requests: 0,
            hits: 0,
        }
    }
}
impl VertexInputs {
    pub fn get(
        &mut self,
        platform: Platform,
        read: impl Fn(u32) -> u32,
        profile: &DeviceProfile,
    ) -> Result<Arc<VertexInput>, VulkanError> {
        self.requests += 1;
        let key = Key::capture(platform, read, profile);
        let hash = key.hash();
        if self.slots.is_empty() {
            self.slots.resize_with(256, || None);
        }
        let slot = &mut self.slots[hash as usize % 256];
        if let Some(entry) = slot
            && entry.hash == hash
            && entry.key == key
        {
            self.hits += 1;
            return Ok(entry.value.clone());
        }
        let value = Arc::new(key.build(profile)?);
        *slot = Some(Entry {
            hash,
            key,
            value: value.clone(),
        });
        Ok(value)
    }
}
impl Drop for VertexInputs {
    fn drop(&mut self) {
        log::debug!(
            "Vulkan vertex input cache: requests={} hits={} builds={}",
            self.requests,
            self.hits,
            self.requests - self.hits
        );
    }
}

pub(in crate::native) fn validate_ampere_stream(
    binding: u32,
    stream: u32,
    profile: &DeviceProfile,
) -> Result<(), VulkanError> {
    if stream & 0x1000 == 0 {
        return Err(VulkanError::Compilation(
            format!("C797 vertex binding {binding}: active attribute has a disabled stream").into(),
        ));
    }
    if stream & 0xfff > profile.limits.max_vertex_input_binding_stride {
        return Err(VulkanError::InvalidResource(
            "vertex stride exceeds native limit",
        ));
    }
    Ok(())
}

fn validate_divisor(
    instanced: bool,
    divisor: u32,
    profile: &DeviceProfile,
) -> Result<(), VulkanError> {
    if instanced
        && ((divisor != 1 && !profile.dynamic_state.vertex_divisor)
            || (divisor == 0 && !profile.dynamic_state.vertex_zero_divisor)
            || (divisor > 1 && divisor > profile.dynamic_state.max_vertex_divisor))
    {
        return Err(VulkanError::Compilation(
            format!("unsupported native vertex instance divisor {divisor}").into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }
    #[test]
    fn immutable_descriptions_reuse_and_outlive_replaced_cache_entries()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let profile = device.profile();
        let mut words = vec![0; 0x2000 / 4];
        words[0x1160 / 4..0x1160 / 4 + 32].fill(64);
        words[0x1160 / 4] = (7 << 27) | (1 << 21);
        words[0x1c00 / 4] = 0x1010;
        let mut cache = VertexInputs::default();
        let first = cache.get(Platform::Ampere, |m| words[m as usize / 4], profile)?;
        let same = cache.get(Platform::Ampere, |m| words[m as usize / 4], profile)?;
        assert!(Arc::ptr_eq(&first, &same));
        assert_eq!(first.used_bindings(1), 1);
        assert_eq!(first.attributes[0].format, vk::Format::R32G32B32A32_SFLOAT);
        assert_eq!(first.types[0], AttributeType::Float);
        assert_eq!(first.types[1], AttributeType::Disabled);
        assert_eq!(first.bindings[0].stride, 16);
        cache.slots.clear();
        words[0x1c00 / 4] = 0x1020;
        let next = cache.get(Platform::Ampere, |m| words[m as usize / 4], profile)?;
        assert!(!Arc::ptr_eq(&first, &next));
        assert_eq!(next.bindings[0].stride, 32);
        assert_eq!(first.bindings[0].stride, 16);
        words[0x1880 / 4] = 1;
        words[0x1c0c / 4] = 1;
        let instance = cache.get(Platform::Ampere, |m| words[m as usize / 4], profile)?;
        assert_eq!(
            instance.bindings[0].input_rate,
            vk::VertexInputRate::INSTANCE
        );
        words[0x1880 / 4] = 2;
        assert!(
            cache
                .get(Platform::Ampere, |m| words[m as usize / 4], profile)
                .is_err()
        );
        // B197 accepts nonzero instancing while C797 requires a boolean. They
        // must never share a cache entry that bypasses C797's guest validation.
        let maxwell = cache.get(Platform::Maxwell, |m| words[m as usize / 4], profile)?;
        assert_eq!(
            maxwell.bindings[0].input_rate,
            vk::VertexInputRate::INSTANCE
        );
        device.validation_monitor().check()?;
        Ok(())
    }
}
