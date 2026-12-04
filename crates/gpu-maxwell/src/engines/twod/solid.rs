//! Solid 2D rectangles. The second point's Y method launches a rectangle.
//!
//! NVIDIA defines the registers and formats; Nouveau submits two (x,y) points
//! for an exclusive-upper-bound rectangle, including repeated rectangle draws.
//! https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L699-L807
//! https://github.com/X11Libre/xf86-video-nouveau/blob/master/src/nv50_exa.c#L196-L241
use super::{
    blit::{BlitSurface, BlitSurfaceLayout},
    *,
};
use crate::{MaxwellEngineDispatchError, MaxwellMethodSource};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellTwoDSolidOperation {
    pub source: MaxwellMethodSource,
    pub destination: BlitSurface,
    pub compression: bool,
    pub zeta: bool,
    pub color: u32,
    pub rectangle: [u32; 4],
}

fn error(source: MaxwellMethodSource, reason: &'static str) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidTwoDMethodEncoding {
        source,
        method_name: "RENDER_SOLID_PRIM_POINT_Y",
        reason,
    }
}

fn launch(
    state: &MaxwellTwoDState,
    source: MaxwellMethodSource,
) -> Result<MaxwellTwoDSolidOperation, MaxwellEngineDispatchError> {
    let get =
        |word: Option<u32>| word.ok_or_else(|| error(source, "incomplete solid rectangle state"));
    if get(state.word(0x0580))? != 4 {
        return Err(error(source, "only solid RECT primitives are implemented"));
    }
    if state.word(0x02ac) != Some(3)
        || state.word(0x0290) != Some(0)
        || state.word(0x029c) != Some(0)
        || state.word(0x026c) != Some(1)
    {
        return Err(error(
            source,
            "solid rectangles require SRCCOPY, disabled clipping/keying and unconditional rendering",
        ));
    }
    let dst = state.words::<10>(0x0200);
    let format = get(dst[0])?;
    if !matches!(format, 0xcf | 0xd5) || get(state.word(0x0584))? != format {
        return Err(error(
            source,
            "solid rectangles require matching BGRA8/RGBA8 UNORM formats",
        ));
    }
    let width = get(dst[6])?;
    let height = get(dst[7])?;
    let layout = if get(dst[1])? == 1 {
        let pitch = get(dst[5])?;
        if width.checked_mul(4).is_none_or(|row| row > pitch) {
            return Err(error(
                source,
                "solid rectangle pitch is smaller than the row",
            ));
        }
        BlitSurfaceLayout::Pitch(pitch)
    } else {
        let block = get(dst[2])?;
        if block & !0x70 != 0 || (block >> 4) > 5 || get(dst[3])? != 1 || get(dst[4])? != 0 {
            return Err(error(
                source,
                "solid rectangles require single-layer 2D surfaces",
            ));
        }
        BlitSurfaceLayout::BlockLinear((block >> 4) as u8)
    };
    let mut rectangle = [0; 4];
    for (out, coordinate) in rectangle.iter_mut().zip(state.words::<4>(0x0600)) {
        *out = (get(*coordinate)? as i32).max(0) as u32;
    }
    rectangle[0] = rectangle[0].min(width);
    rectangle[2] = rectangle[2].min(width);
    rectangle[1] = rectangle[1].min(height);
    rectangle[3] = rectangle[3].min(height);
    Ok(MaxwellTwoDSolidOperation {
        source,
        destination: BlitSurface {
            address: (u64::from(get(dst[8])?) << 32) | u64::from(get(dst[9])?),
            width,
            height,
            format: format as u8,
            layout,
        },
        compression: state.word(0x02d4) == Some(1),
        zeta: get(state.word(0x02b8))? != 0,
        color: get(state.word(0x0540))?,
        rectangle,
    })
}

pub(super) fn apply<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    state: &mut MaxwellTwoDState,
    execution: &mut crate::execution::ChannelExecution<'_, L, H>,
) -> Option<Result<(), crate::engines::MaxwellEngineStreamError>> {
    let address = source.method().0;
    if matches!(address, 0x0604 | 0x060c) && state.word(0x0580) != Some(4) {
        return Some(Err((error(
            source,
            "only solid RECT primitives are implemented",
        ))
        .into()));
    }
    let mask = match address {
        0x02b8 => 1,
        0x02e8 | 0x0584 => 0xff,
        0x0540..=0x054c | 0x0600..=0x060c if address & 3 == 0 => u32::MAX,
        0x0588 => u32::MAX,
        0x0580 => 7,
        _ => return None,
    };
    if source.argument() & !mask != 0 {
        return Some(Err((error(source, "reserved bits are set")).into()));
    }
    // SET_SOLID_COLOR and COLOR(0) program the same rectangle color.
    state.write(
        if address == 0x0588 { 0x0540 } else { address },
        source.argument(),
    );
    Some((|| {
        if address == 0x060c {
            Ok(execution.solid(&launch(state, source)?)?)
        } else {
            Ok(())
        }
    })())
}
