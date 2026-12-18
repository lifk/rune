//! Cross-platform shader-module and render-pipeline helpers shared by `dxbc` on Windows and
//! mounted directly as `crate::dxbc` on non-Windows targets.
//!
//! Keeps `Shaders`, `RenderPipelineSpec`, the WGSL shader-module and render-pipeline helpers,
//! and (on Windows or non-`wasm32` unit tests) `pinned_spec_index` in one place so non-Windows
//! builds skip parsing `dxbc.rs`, `dxbc/passes.rs`, and `dxbc/fx_passes.rs` and never reference
//! `rune_gpu::builtin_dxbc`.

#![forbid(unsafe_code)]

/// Render pipeline descriptor helper for [`Shaders::create_render_pipeline`] and
/// [`create_render_pipeline_pair`].
#[doc(hidden)]
pub struct RenderPipelineSpec<'a> {
    pub label: Option<&'a str>,
    pub layout: Option<&'a rune_gpu::PipelineLayout>,
    pub vertex_entry: Option<&'a str>,
    pub vertex_buffers: &'a [Option<rune_gpu::VertexBufferLayout<'a>>],
    pub primitive: rune_gpu::PrimitiveState,
    pub fragment_entry: Option<&'a str>,
    pub fragment_constants: &'a [(&'a str, f64)],
    pub targets: &'a [Option<rune_gpu::ColorTargetState>],
    pub cache: Option<&'a rune_gpu::PipelineCache>,
}

/// Builds a render pipeline from a vertex/fragment shader pair.
#[doc(hidden)]
pub fn create_render_pipeline_pair(
    device: &rune_gpu::Device,
    vertex: &rune_gpu::ShaderModule,
    fragment: &rune_gpu::ShaderModule,
    precompiled: bool,
    spec: &RenderPipelineSpec<'_>,
) -> rune_gpu::RenderPipeline {
    crate::pipelines::cache::create_render_pipeline_with_meta(
        device,
        &rune_gpu::RenderPipelineDescriptor {
            label: spec.label,
            layout: spec.layout,
            vertex: rune_gpu::VertexState {
                module: vertex,
                entry_point: spec.vertex_entry,
                compilation_options: Default::default(),
                buffers: spec.vertex_buffers,
            },
            primitive: spec.primitive,
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(rune_gpu::FragmentState {
                module: fragment,
                entry_point: spec.fragment_entry,
                compilation_options: rune_gpu::PipelineCompilationOptions {
                    constants: spec.fragment_constants,
                    ..Default::default()
                },
                targets: spec.targets,
            }),
            multiview_mask: None,
            cache: spec.cache,
        },
        precompiled,
    )
}

/// Builds a render pipeline using `shader` for both vertex and fragment stages.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[doc(hidden)]
pub fn create_render_pipeline_with_shader(
    device: &rune_gpu::Device,
    shader: &rune_gpu::ShaderModule,
    precompiled: bool,
    spec: &RenderPipelineSpec<'_>,
) -> rune_gpu::RenderPipeline {
    create_render_pipeline_pair(device, shader, shader, precompiled, spec)
}

/// Creates a flat-core WGSL shader module on `device` without registering `uber_*` archives,
/// letting ThinLTO/FatLTO dead-strip the full uber archive in flat-only binaries.
fn gl_srgb_image_fast_wgsl<'a>(
    device: &rune_gpu::Device,
    wgsl: &'a str,
) -> std::borrow::Cow<'a, str> {
    use std::borrow::Cow;
    if rune_core::env::var_os("RUNE_GL_SRGB_IMAGE_FAST").is_none()
        || device.adapter_info().backend != rune_gpu::Backend::Gl
    {
        return Cow::Borrowed(wgsl);
    }
    const UBER_OLD: &str = "if (wrap < 3u && srgb_blend && gamut == 0u && !linear && g.pad.x > 0.5 && (opaque || !premultiplied)) {";
    const UBER_NEW: &str = "if (wrap < 3u && srgb_blend && gamut == 0u && !linear && opaque && !tinted && g.pad.y > 0.5) {
                        let lin_c = image_sample_clamped(uv_pos, lo, hi, false);
                        c = vec4<f32>(srgb_encode(lin_c.rgb), 1.0);
                        tapped = true;
                    } else if (wrap < 3u && srgb_blend && gamut == 0u && !linear && g.pad.x > 0.5 && (opaque || !premultiplied)) {";
    const FAST_OLD: &str =
        "            col = textureSampleLevel(images_plain, image_sampler, sample_uv, 0.0);
        } else {";
    const FAST_NEW: &str =
        "            col = textureSampleLevel(images_plain, image_sampler, sample_uv, 0.0);
        } else if (i.img_meta.z > 0.5 && g.pad.y > 0.5) {
            let tex_dim = vec2<f32>(textureDimensions(images, 0));
            let sample_uv = clamp(i.uv_xform.xy + uv_pos, i.uv_bounds.xy, i.uv_bounds.zw) / tex_dim;
            let lin_c = textureSampleLevel(images, image_sampler, sample_uv, 0.0);
            col = vec4<f32>(srgb_encode(lin_c.rgb), 1.0);
        } else {";
    let mut text = Cow::Borrowed(wgsl);
    if text.contains(UBER_OLD) {
        text = Cow::Owned(text.replace(UBER_OLD, UBER_NEW));
    }
    if text.contains(FAST_OLD) {
        text = Cow::Owned(text.replace(FAST_OLD, FAST_NEW));
    }
    text
}

/// GLES single-tap sRGB image fast path. On the direct GLES backend the image atlas has
/// hardware sRGB decoding but no plain alias view, so opaque image_fast draws sample once
/// through images and re-encode in the fragment shader when the host opts in.
fn apply_gl_image_fast(wgsl: &str) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    const OLD: &str =
        "            col = textureSampleLevel(images_plain, image_sampler, sample_uv, 0.0);
        } else {";
    const NEW: &str =
        "            col = textureSampleLevel(images_plain, image_sampler, sample_uv, 0.0);
        } else if (i.img_meta.z > 0.5 && g.pad.y > 0.5) {
            let tex_dim = vec2<f32>(textureDimensions(images, 0));
            let sample_uv = clamp(i.uv_xform.xy + uv_pos, i.uv_bounds.xy, i.uv_bounds.zw) / tex_dim;
            let lin_c = textureSampleLevel(images, image_sampler, sample_uv, 0.0);
            col = vec4<f32>(srgb_encode(lin_c.rgb), 1.0);
        } else {";
    if wgsl.contains(OLD) {
        Cow::Owned(wgsl.replace(OLD, NEW))
    } else {
        Cow::Borrowed(wgsl)
    }
}

pub fn gl_image_fast_wgsl<'a>(
    device: &rune_gpu::Device,
    wgsl: &'a str,
) -> std::borrow::Cow<'a, str> {
    if rune_core::env::var_os("RUNE_GL_SRGB_IMAGE_FAST").is_none()
        || device.adapter_info().backend != rune_gpu::Backend::Gl
    {
        return std::borrow::Cow::Borrowed(wgsl);
    }
    apply_gl_image_fast(wgsl)
}

#[cfg(test)]
mod gl_image_fast_tests {
    use super::apply_gl_image_fast;

    #[test]
    fn gl_image_fast_transforms_opaque_branch_without_mutating_source() {
        let source =
            "            col = textureSampleLevel(images_plain, image_sampler, sample_uv, 0.0);
        } else {
            // four tap fallback";
        let out = apply_gl_image_fast(source);
        assert!(out.contains("i.img_meta.z > 0.5 && g.pad.y > 0.5"));
        assert!(
            out.contains("let lin_c = textureSampleLevel(images, image_sampler, sample_uv, 0.0);")
        );
        assert!(source.contains("} else {"));
        let missing = apply_gl_image_fast("no pattern");
        assert!(!missing.contains("g.pad.y"));
    }
}

fn shader_from_flat_wgsl(
    device: &rune_gpu::Device,
    label: Option<&str>,
    wgsl: &str,
) -> rune_gpu::ShaderModule {
    let wgsl = gl_srgb_image_fast_wgsl(device, wgsl);
    device.create_shader_module(rune_gpu::ShaderModuleDescriptor {
        label,
        source: rune_gpu::ShaderSource::Wgsl(wgsl.as_ref().into()),
    })
}

/// Creates a WGSL shader module on `device`, ensuring `rune-gpu`'s lazy uber archive is
/// registered first so all built-in shaders resolve from precompiled bytecode.
#[doc(hidden)]
pub fn shader_from_wgsl(
    device: &rune_gpu::Device,
    label: Option<&str>,
    wgsl: &str,
) -> rune_gpu::ShaderModule {
    #[cfg(any(feature = "uber-shaders", test))]
    rune_gpu::register_uber_shader_library();
    shader_from_flat_wgsl(device, label, wgsl)
}

/// The uber shader's modules: one WGSL (or metallib) module for both stages, or one
/// precompiled module per stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shaders {
    pub vertex: rune_gpu::ShaderModule,
    pub fragment: rune_gpu::ShaderModule,
    #[doc(hidden)]
    pub precompiled: bool,
}

impl Shaders {
    pub fn one(module: rune_gpu::ShaderModule) -> Self {
        Self {
            vertex: module.clone(),
            fragment: module,
            precompiled: true,
        }
    }

    /// Creates a single WGSL `ShaderModule` for both stages, registering `uber_*` archives.
    pub fn from_wgsl(device: &rune_gpu::Device, label: Option<&str>, wgsl: &str) -> Self {
        let module = shader_from_wgsl(device, label, wgsl);
        Self {
            vertex: module.clone(),
            fragment: module,
            precompiled: false,
        }
    }

    /// Creates a single flat-core WGSL `ShaderModule` for both stages without registering
    /// `uber_*` archives, so flat-only callers let ThinLTO/FatLTO dead-strip `UBER_ARCHIVE`.
    pub fn from_flat_wgsl(device: &rune_gpu::Device, label: Option<&str>, wgsl: &str) -> Self {
        let module = shader_from_flat_wgsl(device, label, wgsl);
        Self {
            vertex: module.clone(),
            fragment: module,
            precompiled: false,
        }
    }

    /// Creates a single WGSL `ShaderModule` for both stages of a built-in `effects_*` shader,
    /// registering the lazy effects archive without pulling `uber_*` archives into callers.
    #[inline]
    #[doc(hidden)]
    pub fn from_effect_wgsl(device: &rune_gpu::Device, label: Option<&str>, wgsl: &str) -> Self {
        rune_gpu::register_effects_metallib();
        Self::from_flat_wgsl(device, label, wgsl)
    }

    /// Builds a render pipeline using `self.vertex` and `self.fragment`.
    #[doc(hidden)]
    pub fn create_render_pipeline(
        &self,
        device: &rune_gpu::Device,
        spec: &RenderPipelineSpec<'_>,
    ) -> rune_gpu::RenderPipeline {
        create_render_pipeline_pair(device, &self.vertex, &self.fragment, self.precompiled, spec)
    }
}

/// Maps a runtime pinned pipeline slot (`variant::PINNED_SLOT_*`) to its index in `DXBC_PINNED`,
/// returning `None` for non-DX12 slots (and keeping slot 6 `Layer` distinct from `Kind::Triangle` 6).
#[cfg(any(target_os = "windows", all(test, not(target_arch = "wasm32"))))]
pub fn pinned_spec_index(slot: usize) -> Option<usize> {
    crate::variant::DXBC_PINNED
        .iter()
        .position(|spec| spec.slot == slot)
}
