//! Image memory organization and component mapping.

/// Component selected for one output channel of an image view.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ComponentSwizzle {
    Zero,
    One,
    Red,
    Green,
    Blue,
    Alpha,
}

/// Four-channel component mapping applied by an image view.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Swizzle(pub [ComponentSwizzle; 4]);

impl Swizzle {
    pub const IDENTITY: Self = Self([
        ComponentSwizzle::Red,
        ComponentSwizzle::Green,
        ComponentSwizzle::Blue,
        ComponentSwizzle::Alpha,
    ]);
}

/// Storage geometry and distance between array layers. The tiling itself is
/// the same value consumed by physical footprints and DMA operations.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ImageMemoryLayout {
    pub storage: crate::physical::ImageStorage,
    pub layer_stride: u64,
}
