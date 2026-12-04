//! Immutable backend-independent GPU operations and submission ordering.

/// Neutral clear payload retaining the exact requested value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    Buffer(u32),
    Color([f32; 4]),
    Depth(f32),
    Stencil(u8),
    DepthStencil { depth: f32, stencil: u8 },
}

/// Primitive assembly mode expected by a graphics draw.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PrimitiveTopology {
    Points,
    Lines,
    LineStrip,
    Triangles,
    TriangleStrip,
    TriangleFan,
    /// Independent groups of four perimeter-ordered vertices.
    Quads,
    QuadStrip,
    Patches,
}

/// Window-space fragment bounds. Empty rectangles still execute vertex shaders.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScissorRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ScissorRect {
    /// Intersects with framebuffer bounds without changing viewport coordinates.
    #[must_use]
    pub fn clipped(self, width: u32, height: u32) -> Self {
        let x = self.x.min(width);
        let y = self.y.min(height);
        let end_x = self.x.saturating_add(self.width).min(width);
        let end_y = self.y.saturating_add(self.height).min(height);
        Self {
            x,
            y,
            width: end_x.saturating_sub(x),
            height: end_y.saturating_sub(y),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VertexComponentWidth {
    Bits8,
    Bits16,
    Bits32,
}

impl VertexComponentWidth {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Bits8 => 1,
            Self::Bits16 => 2,
            Self::Bits32 => 4,
        }
    }
}

/// Number of consecutive components in one scaled vertex attribute.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VertexComponentCount {
    One,
    Two,
    Three,
    Four,
}

impl VertexComponentCount {
    #[must_use]
    pub const fn get(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
        }
    }
}

/// Exact host-independent storage format of one vertex attribute.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VertexFormat {
    Uint8,
    Uint8x2,
    Uint8x4,
    Sint8x2,
    Sint8x4,
    Unorm8x2,
    Unorm8x4,
    Snorm8x2,
    Snorm8x4,
    Uint16x2,
    Uint16x4,
    Sint16x2,
    Sint16x4,
    Unorm16x2,
    Unorm16x4,
    Snorm16x2,
    Snorm16x4,
    Float16x2,
    Float16x4,
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Unorm10_10_10_2,
    Snorm10_10_10_2,
    /// Unsigned integer storage converted to equal-magnitude floating point.
    Uscaled {
        width: VertexComponentWidth,
        components: VertexComponentCount,
    },
    /// Signed integer storage converted to equal-magnitude floating point.
    Sscaled {
        width: VertexComponentWidth,
        components: VertexComponentCount,
    },
}

impl VertexFormat {
    #[must_use]
    pub const fn size(self) -> u64 {
        match self {
            Self::Uint8 => 1,
            Self::Uint8x2 | Self::Sint8x2 | Self::Unorm8x2 | Self::Snorm8x2 => 2,
            Self::Uint8x4
            | Self::Sint8x4
            | Self::Unorm8x4
            | Self::Snorm8x4
            | Self::Uint16x2
            | Self::Sint16x2
            | Self::Unorm16x2
            | Self::Snorm16x2
            | Self::Float16x2
            | Self::Float32
            | Self::Uint32
            | Self::Sint32
            | Self::Unorm10_10_10_2
            | Self::Snorm10_10_10_2 => 4,
            Self::Uint16x4
            | Self::Sint16x4
            | Self::Unorm16x4
            | Self::Snorm16x4
            | Self::Float16x4
            | Self::Float32x2
            | Self::Uint32x2
            | Self::Sint32x2 => 8,
            Self::Float32x3 | Self::Uint32x3 | Self::Sint32x3 => 12,
            Self::Float32x4 | Self::Uint32x4 | Self::Sint32x4 => 16,
            Self::Uscaled { width, components } | Self::Sscaled { width, components } => {
                width.bytes() * components.get() as u64
            }
        }
    }

    #[must_use]
    pub const fn scaled_layout(self) -> Option<(bool, VertexComponentWidth, VertexComponentCount)> {
        match self {
            Self::Uscaled { width, components } => Some((false, width, components)),
            Self::Sscaled { width, components } => Some((true, width, components)),
            _ => None,
        }
    }

    /// Returns the signedness, storage width, and component count for integer
    /// formats whose shader-visible vector must be reconstructed explicitly.
    #[must_use]
    pub const fn integer_layout(
        self,
    ) -> Option<(bool, VertexComponentWidth, VertexComponentCount)> {
        use VertexComponentCount::{Four, One, Three, Two};
        use VertexComponentWidth::{Bits8, Bits16, Bits32};
        match self {
            Self::Uint8 => Some((false, Bits8, One)),
            Self::Uint8x2 => Some((false, Bits8, Two)),
            Self::Uint8x4 => Some((false, Bits8, Four)),
            Self::Sint8x2 => Some((true, Bits8, Two)),
            Self::Sint8x4 => Some((true, Bits8, Four)),
            Self::Uint16x2 => Some((false, Bits16, Two)),
            Self::Uint16x4 => Some((false, Bits16, Four)),
            Self::Sint16x2 => Some((true, Bits16, Two)),
            Self::Sint16x4 => Some((true, Bits16, Four)),
            Self::Uint32 => Some((false, Bits32, One)),
            Self::Uint32x2 => Some((false, Bits32, Two)),
            Self::Uint32x3 => Some((false, Bits32, Three)),
            Self::Uint32x4 => Some((false, Bits32, Four)),
            Self::Sint32 => Some((true, Bits32, One)),
            Self::Sint32x2 => Some((true, Bits32, Two)),
            Self::Sint32x3 => Some((true, Bits32, Three)),
            Self::Sint32x4 => Some((true, Bits32, Four)),
            _ => None,
        }
    }

    #[must_use]
    pub const fn requires_vertex_pulling(self) -> bool {
        matches!(self, Self::Snorm10_10_10_2)
            || self.scaled_layout().is_some()
            || self.integer_layout().is_some()
    }
}

/// Host-independent depth comparison selected for a graphics draw.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DepthCompareOperation {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

/// Backend-independent device cache-maintenance operation.
///
/// This is an ordering command, not a model of any host GPU's physical cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheMaintenanceOperation {
    /// Discard device-side cached reads so later reads observe canonical memory.
    InvalidateDeviceReadCaches,
    /// Discard cached texture fetches so later sampling observes current data.
    InvalidateTextureReadCaches,
    /// Discard cached texture descriptors so later fetches observe current headers.
    InvalidateTextureHeaderCaches,
    /// Discard cached sampler descriptors so later sampling observes current state.
    InvalidateSamplerCaches,
    /// Discard selected shader-side caches without implying an idle wait.
    InvalidateShaderCaches {
        instruction: bool,
        global_data: bool,
        constant: bool,
    },
    /// Make dirty device writes visible before later work on the submission.
    FlushDirtyDeviceWrites,
}

/// Whether existing attachment contents participate in a render pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttachmentLoad {
    Load,
    Clear(ClearValue),
    Discard,
}

/// Whether attachment contents remain defined after a render pass.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AttachmentStore {
    Store,
    Discard,
}
