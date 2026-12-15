//! Extended-range (HDR) output: what the app may ask for, what the surface took, and the
//! mapping between the two.
//!
//! HDR here is **scRGB**: an `Rgba16Float` surface in the `ExtendedSrgbLinear` colour space,
//! drawn in linear light. A float target carries the whole linear range without a PQ pass, the
//! shaders write linear light, and the compositor owns gamut mapping, tone mapping and HDR
//! metadata. `Rgb10a2Unorm` + PQ is deliberately not chosen: every pass would have to encode PQ
//! before blending, and translucent UI over video would band at the seams.

/// Whether a window may present extended-range HDR output.
///
/// Set before `run` with `App::hdr`, or switch it from a handler with `Tx::set_hdr`. HDR needs a
/// surface that offers `Rgba16Float` in `ExtendedSrgbLinear`; where it doesn't, the window stays
/// on its SDR surface and [`hdr_status`] says so.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hdr {
    /// Always present the SDR surface.
    #[default]
    Off,
    /// Present scRGB when the surface supports it, SDR otherwise.
    Auto,
}

/// What the last window to ask for a surface got.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HdrStatus {
    /// No window has configured its surface yet.
    #[default]
    Unknown,
    /// The window presents an SDR surface.
    Off,
    /// HDR was requested, but the surface offers no extended-range colour space.
    Unsupported,
    /// HDR was requested and the surface took the configuration but the driver refused it; the
    /// window fell back to SDR.
    Failed,
    /// The window presents extended-range linear (scRGB) output: 1.0 is 80 cd/m², and an SDR
    /// white is [`HDR_WHITE_SCALE`].
    Active {
        format: &'static str,
        color_space: &'static str,
    },
}

/// The last surface choice, for an app's settings and diagnostics. A window updates it when it
/// opens, when it is reconfigured, and when a driver refuses an HDR configuration.
static HDR_STATUS: std::sync::RwLock<HdrStatus> = std::sync::RwLock::new(HdrStatus::Unknown);

/// Reads [`HdrStatus`] without blocking on a writer for longer than the status write takes.
pub fn hdr_status() -> HdrStatus {
    *HDR_STATUS.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn set_hdr_status(status: HdrStatus) {
    let mut current = HDR_STATUS.write().unwrap_or_else(|poisoned| poisoned.into_inner());
    if *current != status {
        match status {
            HdrStatus::Active { format, color_space } => eprintln!("rune: HDR output on ({format}, {color_space})"),
            HdrStatus::Unsupported => eprintln!("rune: HDR was requested but this surface offers no extended-range colour space; using SDR"),
            HdrStatus::Failed => eprintln!("rune: HDR was requested but the driver refused the surface; using SDR"),
            HdrStatus::Off | HdrStatus::Unknown => {}
        }
        *current = status;
    }
}

/// SDR white in scRGB units: BT.2408 graphics white (203 cd/m²) over scRGB's 80 cd/m² unit. The
/// Wayland colour-management protocol suggests exactly this reference for Windows-scRGB, and
/// KWin maps SDR content against it; a UI drawn at 1.0 would be a dim 80 cd/m² otherwise.
pub const HDR_WHITE_SCALE: f32 = 203.0 / 80.0;

pub(crate) fn format_name(format: rune_gpu::TextureFormat) -> &'static str {
    match format {
        rune_gpu::TextureFormat::Rgba16Float => "Rgba16Float",
        rune_gpu::TextureFormat::Rgb10a2Unorm => "Rgb10a2Unorm",
        rune_gpu::TextureFormat::Bgra8Unorm => "Bgra8Unorm",
        rune_gpu::TextureFormat::Bgra8UnormSrgb => "Bgra8UnormSrgb",
        rune_gpu::TextureFormat::Rgba8Unorm => "Rgba8Unorm",
        rune_gpu::TextureFormat::Rgba8UnormSrgb => "Rgba8UnormSrgb",
        _ => "other",
    }
}

pub(crate) fn color_space_name(color_space: rune_gpu::SurfaceColorSpace) -> &'static str {
    match color_space {
        rune_gpu::SurfaceColorSpace::Auto => "Auto",
        rune_gpu::SurfaceColorSpace::Srgb => "Srgb",
        rune_gpu::SurfaceColorSpace::ExtendedSrgbLinear => "ExtendedSrgbLinear (scRGB)",
        rune_gpu::SurfaceColorSpace::ExtendedSrgb => "ExtendedSrgb",
        rune_gpu::SurfaceColorSpace::DisplayP3 => "DisplayP3",
        rune_gpu::SurfaceColorSpace::ExtendedDisplayP3 => "ExtendedDisplayP3",
        rune_gpu::SurfaceColorSpace::Bt2100Pq => "Bt2100Pq (HDR10)",
        rune_gpu::SurfaceColorSpace::Bt2100Hlg => "Bt2100Hlg",
    }
}

/// Puts the runtime into the mode a configured surface needs and records what it got, for the
/// app's settings and diagnostics. A window that asked for HDR and got SDR keeps the blend mode
/// the app chose; one that asked for nothing leaves an existing macOS wide-color surface alone.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn apply_hdr_output(rt: &mut crate::runtime::RuntimeCore, config: &rune_gpu::SurfaceConfiguration) {
    let requested = rt.hdr();
    if requested == Hdr::Off {
        // A surface that stopped asking for HDR returns to the app's blend mode.
        if rt.output_scale() != 1.0 {
            rt.force_srgb_blend(rt.blend_preference());
        }
        rt.set_output_scale(1.0);
        set_hdr_status(HdrStatus::Off);
        return;
    }
    if crate::window::is_wide_color_config(config) {
        rt.force_srgb_blend(false);
        rt.set_output_scale(HDR_WHITE_SCALE);
        set_hdr_status(HdrStatus::Active {
            format: format_name(config.format),
            color_space: color_space_name(config.color_space),
        });
    } else {
        rt.force_srgb_blend(rt.blend_preference());
        rt.set_output_scale(1.0);
        set_hdr_status(HdrStatus::Unsupported);
    }
}
