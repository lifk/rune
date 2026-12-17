//! Embedded WGSL shader sources and build-time BLAKE3 hashes (`build.rs`).
//!
//! Each shader file is embedded once (normalized LF on native; comment- and whitespace-stripped
//! on `wasm32`; pre-hashed `"b3:<64-hex>"` sentinels on WGSL-compiler-free direct native builds).
//! Classic and Windfoil uber sources are assembled on demand and cached in a `OnceLock` so
//! `clip.wgsl` and `shader.wgsl` are never duplicated in `.rodata`.

macro_rules! lean_native_select {
    (lean => $lean:expr, full => $full:expr $(,)?) => {{
        #[cfg(all(
            any(
                all(
                    target_vendor = "apple",
                    direct_metal,
                    feature = "metal-backend",
                    not(feature = "metal-wgsl-compiler"),
                    not(feature = "wgsl-compiler"),
                    not(feature = "wgpu-metal-fallback"),
                ),
                all(
                    target_os = "windows",
                    direct_dx12,
                    not(feature = "wgsl-compiler"),
                ),
                all(
                    any(target_os = "linux", target_os = "android"),
                    direct_vulkan,
                    not(feature = "wgsl-compiler"),
                ),
            ),
            not(feature = "gles"),
            not(feature = "test-gpu-noop"),
            not(test),
            not(feature = "test-hooks"),
        ))]
        {
            $lean
        }
        #[cfg(not(all(
            any(
                all(
                    target_vendor = "apple",
                    direct_metal,
                    feature = "metal-backend",
                    not(feature = "metal-wgsl-compiler"),
                    not(feature = "wgsl-compiler"),
                    not(feature = "wgpu-metal-fallback"),
                ),
                all(
                    target_os = "windows",
                    direct_dx12,
                    not(feature = "wgsl-compiler"),
                ),
                all(
                    any(target_os = "linux", target_os = "android"),
                    direct_vulkan,
                    not(feature = "wgsl-compiler"),
                ),
            ),
            not(feature = "gles"),
            not(feature = "test-gpu-noop"),
            not(test),
            not(feature = "test-hooks"),
        )))]
        {
            $full
        }
    }};
}

include!(concat!(env!("OUT_DIR"), "/uber_wgsl.rs"));

/// The uber fragment's last line. An HDR window's shader variant replaces it; the canonical WGSL
/// stays byte-for-byte what the precompiled Metal and DX12 libraries were built from, so only an
/// HDR renderer compiles its variant at run time.
pub(crate) const FINAL_RETURN: &str = "    return source;\n}";

/// The HDR window variant of an uber WGSL source: the window pass (`projection.z == 0`) scales
/// linear light by `projection.w` (SDR white in the surface's 80 cd/m² scRGB unit). An isolated
/// layer (`projection.z != 0`) keeps 1.0 = SDR white and is scaled when it is composited.
/// `None` when the fragment's final return moved, which a test catches.
pub(crate) fn hdr(base: &str) -> Option<String> {
    const SCALED: &str = "    // HDR (scRGB) window target: `projection.w` is SDR white in the surface's\n    // 80 cd/m² unit. An isolated layer keeps 1.0 = SDR white and is scaled when\n    // composited, so only the window pass applies it.\n    let scale = select(1.0, projection.w, projection.z == 0.0);\n    return vec4<f32>(source.rgb * scale, source.a);\n}";
    // A layer composite returns before the fragment's last line: it needs the same scale.
    const LAYER_RETURN: &str = "        return color * i.fill.a * clip_alpha_stops(screen, i.clip, i.fade, g.flags.zw) * hole_alpha(screen, i.radii);";
    const LAYER_SCALED: &str = "        let composed = color * i.fill.a * clip_alpha_stops(screen, i.clip, i.fade, g.flags.zw) * hole_alpha(screen, i.radii);\n        let layer_scale = select(1.0, projection.w, projection.z == 0.0);\n        return vec4<f32>(composed.rgb * layer_scale, composed.a);";
    if base.matches(FINAL_RETURN).count() != 1 || base.matches(LAYER_RETURN).count() != 1 {
        return None;
    }
    Some(base.replacen(FINAL_RETURN, SCALED, 1).replacen(LAYER_RETURN, LAYER_SCALED, 1))
}

#[cfg(test)]
mod hdr_tests {
    use super::*;

    #[test]
    fn the_hdr_variant_replaces_the_window_return_once() {
        let base = crate::variant::windfoil_wgsl();
        let out = hdr(base).expect("the uber fragment's final return moved");
        assert_eq!(out.matches(FINAL_RETURN).count(), 0);
        assert_eq!(out.matches("let scale = select(1.0, projection.w, projection.z == 0.0);").count(), 1);
        assert_eq!(out.matches("let layer_scale = select(1.0, projection.w, projection.z == 0.0);").count(), 1);
    }

    #[test]
    fn a_source_without_the_return_is_refused() {
        assert!(hdr("fn fs() {}").is_none());
        assert!(hdr(&format!("{FINAL_RETURN}{FINAL_RETURN}")).is_none(), "an ambiguous source is refused");
    }
}

/// `clip.wgsl` followed by `shader.wgsl`, assembled once on first shader compile (or its
/// pre-hashed `"b3:<hex>"` sentinel on WGSL-compiler-free direct native builds).
pub fn classic() -> &'static str {
    lean_native_select!(
        lean => CLASSIC_B3,
        full => {
            static CLASSIC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            CLASSIC.get_or_init(|| [CLIP, "\n", SHADER].concat()).as_str()
        },
    )
}

/// Classic with `outline.wgsl`'s glyph branch spliced in, followed by `outline.wgsl` (or its
/// pre-hashed `"b3:<hex>"` sentinel on WGSL-compiler-free direct native builds).
pub fn windfoil() -> &'static str {
    lean_native_select!(
        lean => WINDFOIL_B3,
        full => {
            static WINDFOIL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            WINDFOIL
                .get_or_init(|| {
                    [
                        CLIP,
                        "\n",
                        SHADER.replacen(GLYPH_BRANCH, OUTLINE_BRANCH, 1).as_str(),
                        "\n",
                        OUTLINE,
                    ]
                    .concat()
                })
                .as_str()
        },
    )
}

/// Pre-hashed `"b3:<64-hex>"` sentinel for Windfoil's dual-source subpixel variant on lean
/// native builds, or `None` when raw WGSL assembly is active.
#[inline]
pub fn dual_sentinel() -> Option<&'static str> {
    lean_native_select!(
        lean => Some(DUAL_B3),
        full => None,
    )
}

/// Pre-hashed `"b3:<64-hex>"` sentinel for Classic uber pinned to `kind` on lean native builds,
/// or `None` when raw WGSL assembly is active (or `kind` has no pinned variant).
#[inline]
pub fn pinned_classic_sentinel(kind: u32) -> Option<&'static str> {
    lean_native_select!(
        lean => pinned_classic_b3(kind),
        full => {
            let _ = kind;
            None
        },
    )
}

/// Pre-hashed `"b3:<64-hex>"` sentinel for Windfoil uber pinned to `kind` on lean native builds,
/// or `None` when raw WGSL assembly is active (or `kind` has no pinned variant).
#[inline]
pub fn pinned_windfoil_sentinel(kind: u32) -> Option<&'static str> {
    lean_native_select!(
        lean => pinned_windfoil_b3(kind),
        full => {
            let _ = kind;
            None
        },
    )
}

/// Specialized 24 B compact gray-glyph WGSL (`clip.wgsl` + `glyph_compact.wgsl`).
pub fn glyph_compact() -> &'static str {
    lean_native_select!(
        lean => GLYPH_COMPACT,
        full => {
            static COMPACT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            COMPACT.get_or_init(|| [CLIP, "\n", GLYPH_COMPACT].concat()).as_str()
        },
    )
}

/// Standalone SIMD32 unfaded 24 B compact gray-glyph WGSL (`glyph_compact_unfaded.wgsl`, no `clip.wgsl`).
pub fn glyph_compact_unfaded() -> &'static str {
    GLYPH_COMPACT_UNFADED
}

/// Specialized 24 B compact dual-source LCD-glyph WGSL (`enable dual_source_blending;` +
/// `clip.wgsl` + `glyph_compact_lcd.wgsl`).
pub fn glyph_compact_lcd() -> &'static str {
    lean_native_select!(
        lean => GLYPH_COMPACT_LCD,
        full => {
            static COMPACT_LCD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            COMPACT_LCD
                .get_or_init(|| ["enable dual_source_blending;\n", CLIP, "\n", GLYPH_COMPACT_LCD].concat())
                .as_str()
        },
    )
}

/// Standalone SIMD32 unfaded 24 B compact dual-source LCD-glyph WGSL (`enable dual_source_blending;`
/// + `glyph_compact_lcd_unfaded.wgsl`, no `clip.wgsl`).
pub fn glyph_compact_lcd_unfaded() -> &'static str {
    lean_native_select!(
        lean => GLYPH_COMPACT_LCD_UNFADED,
        full => {
            static COMPACT_LCD_UNFADED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            COMPACT_LCD_UNFADED
                .get_or_init(|| ["enable dual_source_blending;\n", GLYPH_COMPACT_LCD_UNFADED].concat())
                .as_str()
        },
    )
}

/// Specialized outline-free dual-source LCD atlas glyph WGSL (`enable dual_source_blending;` +
/// `clip.wgsl` + `glyph_lcd_atlas.wgsl`).
pub fn glyph_lcd_atlas() -> &'static str {
    lean_native_select!(
        lean => GLYPH_LCD_ATLAS,
        full => {
            static LCD_ATLAS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            LCD_ATLAS
                .get_or_init(|| ["enable dual_source_blending;\n", CLIP, "\n", GLYPH_LCD_ATLAS].concat())
                .as_str()
        },
    )
}

/// Batched blur-atlas pass WGSL (`blur_atlas.wgsl`).
pub fn blur_atlas() -> &'static str {
    BLUR_ATLAS
}

/// Batched blur-atlas composite WGSL (`clip.wgsl` + `blur_atlas_composite.wgsl`).
pub fn blur_atlas_composite() -> &'static str {
    lean_native_select!(
        lean => BLUR_ATLAS_COMPOSITE,
        full => {
            static BLUR_ATLAS_COMP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            BLUR_ATLAS_COMP
                .get_or_init(|| [CLIP, "\n", BLUR_ATLAS_COMPOSITE].concat())
                .as_str()
        },
    )
}

/// Build-time digest covering only the Classic and Windfoil uber shaders so the startup-critical
/// Vulkan uber pipeline cache (`vku-*.bin`) stays small and survives unrelated auxiliary shader edits.
#[cfg(any(target_os = "android", target_os = "linux", all(test, not(target_arch = "wasm32"))))]
pub fn vulkan_uber_shader_fingerprint() -> String {
    let mut h = rune_core::blake3::Hasher::new();
    for part in [CLASSIC_BLAKE3, WINDFOIL_BLAKE3] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Build-time digest covering Rune's 14 non-uber built-in WGSL shaders so the auxiliary Vulkan
/// pipeline cache (`vk-*.bin`) rotates automatically when any secondary or effect shader changes.
#[cfg(any(target_os = "android", target_os = "linux", all(test, not(target_arch = "wasm32"))))]
pub fn vulkan_shader_fingerprint() -> String {
    let mut h = rune_core::blake3::Hasher::new();
    for part in [
        IMAGE_FAST,
        RECT_OPAQUE,
        RECT_FAST,
        GLYPH_COMPACT,
        GLYPH_COMPACT_UNFADED,
        GLYPH_COMPACT_LCD,
        GLYPH_COMPACT_LCD_UNFADED,
        GLYPH_LCD_ATLAS,
        LAYER_BLUR,
        BLUR_ATLAS,
        BLUR_ATLAS_COMPOSITE,
        BACKDROP_BLUR,
        BACKDROP_COMPOSITE,
        SURFACE_ALPHA,
    ] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Whether two strings are equal, for constants.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}