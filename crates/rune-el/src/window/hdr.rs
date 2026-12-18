//! Extended-range (HDR) output request/status types shared by the element, runtime and host crates.
//!
//! HDR here is **scRGB**: an `Rgba16Float` surface in the `ExtendedSrgbLinear` colour space,
//! drawn in linear light. The host-level apply/name helpers live in `rune-host`'s window module.

/// Whether a window may present extended-range HDR output.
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
    /// The window presents extended-range linear (scRGB) output: 1.0 is 80 cd/m2, and an SDR
    /// white is [`HDR_WHITE_SCALE`].
    Active {
        format: &'static str,
        color_space: &'static str,
    },
}

static HDR_STATUS: std::sync::RwLock<HdrStatus> = std::sync::RwLock::new(HdrStatus::Unknown);

/// Reads [`HdrStatus`] without blocking on a writer for longer than the status write takes.
pub fn hdr_status() -> HdrStatus {
    *HDR_STATUS.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Records the last surface choice for diagnostics.
#[doc(hidden)]
pub fn set_hdr_status(status: HdrStatus) {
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

/// SDR white in scRGB units: BT.2408 graphics white (203 cd/m2) over scRGB's 80 cd/m2 unit.
pub const HDR_WHITE_SCALE: f32 = 203.0 / 80.0;
