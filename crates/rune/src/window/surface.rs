//! Window GPU surface configuration, pacing, backoff, presentation tracking and platform handles.

#[cfg(not(target_arch = "wasm32"))]
use crate::render::Gpu;
use crate::render::Renderer;
use crate::runtime::RuntimeCore;

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod backoff;
pub(in crate::window) mod configure;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod corners;
#[cfg(target_os = "macos")]
pub(in crate::window) mod launch_drawables;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod loop_frame;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod native;
pub(in crate::window) mod pacing;
pub(in crate::window) mod presented;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod redraw;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) mod win;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use backoff::{Backoff, BackoffEffect, BackoffEvent};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use configure::{ConfigureError, configure, configure_checked};
#[cfg(test)]
pub(crate) use configure::{ConfigureErrorKind, classify_scope_error};
#[cfg(target_arch = "wasm32")]
pub(crate) use configure::configure_then;
#[cfg(target_os = "macos")]
pub(crate) use launch_drawables::LaunchDrawables;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use loop_frame::LoopFrame;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use native::Native;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use pacing::{
    HiddenPace, TimerFrame, acquire, acquire_checked, poll_timer_deadline_core,
    timer_deadline_core, timer_wants_frame_core,
};
pub(crate) use pacing::{Missed, TIMER_FRAME};
#[cfg(target_os = "windows")]
pub(crate) use pacing::{motion_wake_wall_core, poll_wake_wall_core};
#[cfg(test)]
pub(crate) use pacing::{
    HIDDEN_REFRESH, OCCLUDED_MAX, OCCLUDED_RETRY, TIMEOUT_RETRY, TIMER_FRAME_STALL, timer_deadline,
    timer_wants_frame, wall_wake_deadline,
};
pub(crate) use presented::Presented;
#[cfg(test)]
pub(in crate::window) use presented::composing;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use redraw::{Redraw, RedrawEffect, RedrawEvent};
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use win::{SurfaceRetries, SurfaceStep, SURFACE_TRIES, Win};

#[cfg(test)]
#[path = "surface/backoff_tests.rs"]
mod backoff_tests;
#[cfg(all(test, target_os = "macos"))]
#[path = "surface/occluded_surface_tests.rs"]
mod occluded_surface_tests;

/// Frames a window's swap chain may hold that the compositor hasn't shown. Windows: one, so a
/// frame shows at the first composition after it's done, and the window waits for room itself
/// (`slot`) rather than in `acquire`. Elsewhere two.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const FRAME_LATENCY: u32 = if cfg!(target_os = "windows") { 1 } else { 2 };

/// Resolves an optional `frame_latency` request for a platform whose default is
/// `default_latency`: only macOS honours `requested` (clamped to `1..=2`, where `1` = 2
/// drawables and `2` = 3 drawables); Windows, Linux, and the web ignore it and keep
/// `default_latency`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const fn effective_frame_latency(
    requested: Option<u32>,
    is_macos: bool,
    default_latency: u32,
) -> u32 {
    if !is_macos {
        return default_latency;
    }
    match requested {
        Some(n) if n <= 1 => 1,
        Some(_) => 2,
        None => default_latency,
    }
}

/// The frame latency a surface asked for `requested` gets on the current platform:
/// macOS clamps `requested` to `1..=2` (default `2`); Windows and Linux ignore it and keep
/// `FRAME_LATENCY`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const fn frame_latency(requested: Option<u32>) -> u32 {
    effective_frame_latency(requested, cfg!(target_os = "macos"), FRAME_LATENCY)
}

/// The largest 2D surface side accepted while no GPU device is attached yet (Windows CPU boot, or
/// between surfaces): matches D3D12 and Metal's 2D texture limit, large enough for multi-monitor
/// desktops while rejecting wrapped negative Windows client sizes (such as `65527` for `-9`).
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) const CPU_MAX_SURFACE_DIM: u32 = 16_384;

/// The largest 2D surface side the active GPU accepts, or `CPU_MAX_SURFACE_DIM` while no GPU is
/// attached yet.
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) fn max_surface_dim(gpu: Option<&Gpu>) -> u32 {
    gpu.map_or(CPU_MAX_SURFACE_DIM, |gpu| gpu.device.limits().max_texture_dimension_2d.max(1))
}

/// The physical drawable size for a platform-reported extent under `max_dim`.
///
/// Windows can report a transient negative client extent wrapped to `u16` (in `WM_SIZE`, e.g.
/// `65527` for `-9`) or `u32` (from `GetClientRect`), exceeding `max_texture_dimension_2d`. When
/// a window already has a drawable (`Some(prev)`), a zero or out-of-range size is ignored so the
/// surface, viewport and CPU buffer keep the previous size until a valid resize arrives; when
/// creating a surface (`None`), each edge is clamped to `1..=max_dim`.
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) fn drawable_size(current: Option<(u32, u32)>, reported: (u32, u32), max_dim: u32) -> (u32, u32) {
    let max_dim = max_dim.max(1);
    if reported.0 > 0 && reported.1 > 0 && reported.0 <= max_dim && reported.1 <= max_dim {
        return reported;
    }
    match current {
        Some(prev) => (prev.0.clamp(1, max_dim), prev.1.clamp(1, max_dim)),
        None => (reported.0.clamp(1, max_dim), reported.1.clamp(1, max_dim)),
    }
}

/// A vsynced sRGB (or non-sRGB when `srgb_blend` is set) configuration for the surface, and the
/// first alpha mode it supports that composites translucent pixels.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn surface_config(surface: &wgpu::Surface, adapter: &wgpu::Adapter, (width, height): (u32, u32), srgb_blend: bool)
    -> Option<(wgpu::SurfaceConfiguration, Option<wgpu::CompositeAlphaMode>)> {
    surface_config_hdr(surface, adapter, (width, height), srgb_blend, crate::window::Hdr::Off)
        .map(|(config, alpha, _)| (config, alpha))
}

/// [`surface_config`] with this window's HDR preference. The returned output says whether the
/// surface is HDR, so the caller can put the runtime into linear blending and scale its white.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn surface_config_hdr(surface: &wgpu::Surface, adapter: &wgpu::Adapter, (width, height): (u32, u32),
    srgb_blend: bool, hdr: crate::window::Hdr)
    -> Option<(wgpu::SurfaceConfiguration, Option<wgpu::CompositeAlphaMode>, crate::window::SurfaceOutput)> {
    let (width, height) = drawable_size(None, (width, height), adapter.limits().max_texture_dimension_2d);
    // Asked once: Mesa's Wayland surfaces answer every capability query with another round trip.
    let caps = surface.get_capabilities(adapter);
    let output = crate::window::choose_output(&caps, srgb_blend, hdr);
    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: output.format,
        color_space: output.color_space,
        width,
        height,
        desired_maximum_frame_latency: 2,
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: wgpu::CompositeAlphaMode::Auto,
        view_formats: Vec::new(),
    };
    if !output.hdr && srgb_blend {
        // Gamma blending into an sRGB format's non-sRGB twin, or an sRGB-encoded view of it.
        let non_srgb = output.format.remove_srgb_suffix();
        if non_srgb != output.format && !caps.formats.contains(&non_srgb) {
            config.view_formats = vec![non_srgb];
        }
    }
    // Backdrop copies read the drawable mid-frame (`ActivePass::split`: backdrop blur, effect
    // backdrops, rune-fx blend modes). On Metal it costs `framebufferOnly`, but without it they
    // quietly fall back.
    config.usage |= caps.usages & wgpu::TextureUsages::COPY_SRC;
    // A frame that redrew part of itself is copied in whole from the one the renderer keeps
    // (`render::damaged`).
    config.usage |= caps.usages & wgpu::TextureUsages::COPY_DST;
    config.desired_maximum_frame_latency = FRAME_LATENCY;
    Some((config, crate::render::translucency::mode_of(&caps, adapter), output))
}

/// Follows a blend switch (`Tx::set_srgb_blend`) on a configured surface: reconfigures it for
/// `rt`'s mode at its size and alpha mode, rebuilds `renderer` when its target format changes,
/// and rebuilds the `alpha` pass (when there is one) for the new format. Returns false when the
/// surface can't be configured.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn reblend_core(surface: &wgpu::Surface, gpu: &Gpu, config: &mut wgpu::SurfaceConfiguration,
    renderer: &mut Renderer, alpha: &mut Option<crate::render::surface_alpha::AlphaSurface>, rt: &mut RuntimeCore) -> bool {
    // The app's own blend mode picks the SDR format, so negotiate with it rather than with a
    // blend a previous HDR configuration forced.
    let preference = rt.blend_preference();
    let Some((next, _, output)) = surface_config_hdr(surface, &gpu.adapter, (config.width, config.height), preference, rt.hdr()) else { return false };
    if output.hdr {
        rt.force_srgb_blend(false);
        rt.set_output_scale(crate::window::HDR_WHITE_SCALE);
    } else {
        rt.force_srgb_blend(preference);
        rt.set_output_scale(1.0);
    }
    if (config.format, config.color_space, &config.view_formats) != (next.format, next.color_space, &next.view_formats) {
        (config.format, config.color_space, config.view_formats) = (next.format, next.color_space, next.view_formats);
        if let Err(error) = configure(surface, gpu, config) {
            eprintln!("rune: could not reconfigure a surface for a blend switch: {error}");
            crate::window::set_hdr_status(crate::window::HdrStatus::Failed);
            return false;
        }
    }
    let target = output.target(rt.srgb_blend());
    rebuild_renderer_core(&gpu.device, renderer, target, rt);
    if alpha.is_some() {
        *alpha = Some(crate::render::surface_alpha::AlphaSurface::new(&gpu.device, target, (config.width, config.height)));
    }
    crate::window::set_hdr_status(if output.hdr {
        crate::window::HdrStatus::Active {
            format: crate::window::format_name(output.format),
            color_space: crate::window::color_space_name(output.color_space),
        }
    } else if rt.hdr() == crate::window::Hdr::Off {
        crate::window::HdrStatus::Off
    } else {
        crate::window::HdrStatus::Unsupported
    });
    true
}

/// Switches `renderer` to `target` when its format changed, keeping its atlases, layer targets
/// and extra pipelines, and sets its blend mode to `rt`'s.
pub(crate) fn rebuild_renderer_core(device: &wgpu::Device, renderer: &mut Renderer, target: wgpu::TextureFormat, rt: &mut RuntimeCore) {
    renderer.set_format(device, target);
    renderer.set_srgb_blend(rt.srgb_blend());
    renderer.set_output_scale(rt.output_scale());
    renderer.set_hdr_request(rt.hdr());
    // Before the first frame, so its glyph masks go to the GPU fill when the renderer has one.
    renderer.attach_text(&mut rt.text.atlas);
}
