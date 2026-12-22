//! Render-target register constants and CLEAR_SURFACE encoding.

pub const MAXWELL_COLOR_TARGET_COUNT: usize = 8;

pub(super) const MAXWELL_THREE_D_COLOR_TARGET_BASE_METHOD: u32 = 0x0800;
pub(super) const MAXWELL_THREE_D_COLOR_TARGET_STRIDE: u32 = 0x40;
pub(super) const MAXWELL_THREE_D_COLOR_TARGET_LAYER_OFFSET: u32 = 0x20;
pub(super) const MAXWELL_THREE_D_COLOR_TARGET_LAYER_RESET: u32 = 0;
pub(super) const MAXWELL_THREE_D_COLOR_COMPRESSION_BASE_METHOD: u32 = 0x19e0;
pub(super) const MAXWELL_THREE_D_COLOR_COMPRESSION_STRIDE: u32 = 4;
pub(super) const MAXWELL_THREE_D_COLOR_COMPRESSION_RESET: u32 = 0;
pub(super) const MAXWELL_THREE_D_DEPTH_TARGET_LAYER_METHOD: u32 = 0x179c;
pub(super) const MAXWELL_THREE_D_DEPTH_TARGET_LAYER_RESET: u32 = 0;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MaxwellThreeDClearSurface {
    depth: bool,
    stencil: bool,
    color_mask: u8,
    color_target: u8,
    array_layer: u16,
}

impl MaxwellThreeDClearSurface {
    pub const fn parse(raw: u32) -> Option<Self> {
        let color_target = ((raw >> 6) & 0xf) as u8;
        if raw & !0x03ff_ffff != 0 || color_target as usize >= MAXWELL_COLOR_TARGET_COUNT {
            return None;
        }
        Some(Self {
            depth: raw & 1 != 0,
            stencil: raw & 2 != 0,
            color_mask: ((raw >> 2) & 0xf) as u8,
            color_target,
            array_layer: ((raw >> 10) & 0xffff) as u16,
        })
    }

    #[must_use]
    pub const fn depth(self) -> bool {
        self.depth
    }
    #[must_use]
    pub const fn stencil(self) -> bool {
        self.stencil
    }
    #[must_use]
    pub const fn color_mask(self) -> u8 {
        self.color_mask
    }
    #[must_use]
    pub const fn color_target(self) -> u8 {
        self.color_target
    }
    #[must_use]
    pub const fn array_layer(self) -> u16 {
        self.array_layer
    }
}
