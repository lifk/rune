//! One event loop, independent window lifetime hosts. App/AppHandle and multi-window
//! factories share the same input, rendering, activation and close/reopen paths.

use std::sync::{Arc, Mutex, Weak, atomic::{AtomicBool, AtomicU32, Ordering}};
#[cfg(not(target_arch = "wasm32"))]
use std::{cell::RefCell, rc::Rc};
#[cfg(test)]
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use crate::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::event::{StartCause, WindowEvent};
use winit::event::{MouseButton, TouchPhase};
#[cfg(not(target_arch = "wasm32"))]
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy};
#[cfg(not(target_arch = "wasm32"))]
use winit::window::WindowId;
use winit::window::Window;
use winit::raw_window_handle::HasWindowHandle;

use crate::app::WindowRequest;
#[cfg(all(test, target_os = "linux", feature = "test-gpu-noop"))]
use crate::frame::surface_stats::SurfaceMeter;
use crate::frame::surface_stats::SurfaceStats;
#[cfg(not(target_arch = "wasm32"))]
use crate::render::Gpu;
#[cfg(test)]
use crate::runtime::Runtime;
use crate::runtime::{AppDriver, RuntimeCore};
#[cfg(not(target_arch = "wasm32"))]
use crate::tooling::Args;
#[cfg(not(target_arch = "wasm32"))]
use crate::windows::WindowSpec;
use crate::windows::{AnyWindowSpec, Display};
#[cfg(test)]
use crate::el::Tx;
#[cfg(test)]
use crate::tooling::Chrome;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod app_drag;
#[cfg(not(target_arch = "wasm32"))]
mod app_events;
mod backdrop;
#[cfg(not(target_arch = "wasm32"))]
mod chrome;
mod hdr;
mod color_scheme;
mod cpu_first;
#[cfg(all(any(debug_assertions, test), not(target_arch = "wasm32"), not(target_os = "android")))]
pub(crate) mod dev_state;
pub(crate) mod display_queue;
pub(crate) mod displays;
#[cfg(not(target_arch = "wasm32"))]
mod driver_bridge;
mod event_loop;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use event_loop::{ExitAction, exit_action};
#[cfg(not(target_arch = "wasm32"))]
mod file_drop;

/// A TV/console UI scale: the logical viewport height in points. Zero means the display's own
/// scale factor. Set before `run`; the runtime scale becomes the window's physical height
/// divided by this, so a 720 design is 1.5x at 1080p and 3x at 4K with one number.
static DESIGN_HEIGHT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Set the design height for a UI that should keep a fixed logical viewport (a 10-foot layout).
/// `None` returns to the display's scale factor. Call before the app runs; a later call applies
/// on the next resize. Headless renders keep using `Env::scale`/`--scale`.
pub fn set_design_height(height: Option<f32>) {
    let bits = height
        .filter(|h| h.is_finite() && *h > 0.0)
        .map_or(0, f32::to_bits);
    DESIGN_HEIGHT.store(bits, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn design_height() -> Option<f32> {
    let bits = DESIGN_HEIGHT.load(std::sync::atomic::Ordering::Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

/// The scale a window's points are drawn at: its physical height over the design height when
/// one is set, else the display's own factor.
pub(crate) fn window_scale(window: &winit::window::Window) -> f32 {
    if let Some(design) = design_height() {
        let physical = window.inner_size().height as f32;
        if physical >= 1.0 {
            return (physical / design).clamp(0.5, 8.0);
        }
    }
    window.scale_factor() as f32
}

pub use hdr::{HDR_WHITE_SCALE, Hdr, HdrStatus, hdr_status};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use hdr::apply_hdr_output;
pub(crate) use hdr::set_hdr_status;
pub(crate) mod geometry;
pub(crate) mod handle;
mod handler;
mod helpers;
#[cfg(not(target_arch = "wasm32"))]
mod host;
mod keyboard_dispatch;
mod keys;
#[cfg(not(target_arch = "wasm32"))]
mod panic_trap;
pub(crate) mod placement;
mod pointer_dispatch;
#[cfg(not(target_arch = "wasm32"))]
mod pointer_lock;
mod resize_sync;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod retire;
#[cfg(not(target_arch = "wasm32"))]
mod session_lock;
pub mod spec;
mod startup;
mod state;
mod surface;
pub(crate) mod titlebar;
mod wake;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(any(target_os = "macos", all(test, not(target_arch = "wasm32"))))]
mod macos;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod warm_frame;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod wayland_wake;
#[cfg(target_os = "windows")]
mod win32;
pub(crate) mod wm_state;
/// `crate::warm_gpu_cache` on Windows (`win32::handover`).
#[cfg(target_os = "windows")]
pub(crate) fn warm_gpu_cache() -> Result<(), String> { win32::handover::warm_gpu_cache() }

pub use backdrop::WindowBackdrop;
pub use color_scheme::ColorScheme;
pub(crate) use color_scheme::{app_color_scheme, set_app_color_scheme_state};
#[cfg(target_os = "macos")]
pub(crate) use color_scheme::{MacSystemDarkCache, parse_macos_interface_style};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use color_scheme::{
    ThemePlatform, resolve_theme_changed_dark, resolve_window_dark, sync_window_theme,
    window_theme_for_platform,
};
pub use cpu_first::CpuFirst;
#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(unused_imports))]
pub(crate) use cpu_first::WebStart;
pub use handle::WindowHandle;
pub use keyboard_dispatch::KeyboardDispatch;
#[cfg(target_os = "macos")]
pub(crate) use keyboard_dispatch::should_redraw_after_polled_keys;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use keyboard_dispatch::step_immediate_input_core;
pub use pointer_dispatch::PointerDispatch;
pub use resize_sync::ResizeSync;
#[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
#[cfg_attr(any(target_os = "android", target_os = "ios"), allow(unused_imports))]
pub use event_loop::run;
#[cfg(test)]
pub(crate) use event_loop::finish_run;
pub(crate) use event_loop::run_windows;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use file_drop::{DROP_SAMPLE, FileDrop, FileStep};
#[cfg(any(test, target_arch = "wasm32", target_os = "ios", all(unix, not(target_os = "macos"), not(target_os = "android"))))]
pub(crate) use keys::consumed_from;
#[cfg(any(test, all(unix, not(target_os = "macos"), not(target_os = "ios"), not(target_os = "android"))))]
pub(crate) use keys::pick_typed_text;
#[cfg(all(unix, not(target_os = "macos"), not(target_os = "ios"), not(target_os = "android")))]
pub(crate) use keys::typed_text;
#[cfg(test)]
pub(crate) use keys::map_key;
pub(crate) use keys::{consumed_mods, key_base, map_key_event, map_mods, platform_text};
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) use keys::web_key_base_str;
pub(crate) use state::frame;
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use state::heap_trim::test_support as heap_trim_test;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use state::rest;
pub(crate) use state::hold as frame_hold;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use state::{FrameHoldEffect, FrameHoldEvent, FrameHoldState, HoldFacts, Rest, RestEffect, RestEvent};
pub(crate) use state::{Life, Minimize, MinimizeEvent, Sight};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use surface::{
    Backoff, BackoffEffect, BackoffEvent, ConfigureError, HiddenPace, acquire_checked, blend_target, configure,
    frame_latency, is_wide_color_config, reblend_core, poll_timer_deadline_core, surface_generation,
    timer_deadline_core, timer_wants_frame_core,
};
#[cfg(not(target_arch = "wasm32"))]
#[cfg_attr(any(target_os = "macos", target_os = "ios", target_os = "android"), allow(unused_imports))]
pub(crate) use surface::{pacing_for_present_mode, poll_pace};
#[cfg(any(target_vendor = "apple", target_os = "android"))]
pub(crate) use surface::surface_config;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use surface::surface_config_with;
pub(crate) use surface::{Missed, Presented, TIMER_FRAME, rebuild_renderer_core};
#[cfg_attr(not(any(test, target_os = "windows", target_os = "linux", target_arch = "wasm32")), allow(unused_imports))]
pub(crate) use surface::cpu_takes_atlases_back;
#[cfg(target_arch = "wasm32")]
pub(crate) use surface::configure_then;
pub(crate) use surface::damage;
#[cfg(target_os = "macos")]
pub(crate) use surface::native::Prime;
#[cfg(target_os = "macos")]
pub(crate) use surface::{HiddenDrawable, HiddenDrawableEffect, HiddenDrawableEvent};
#[cfg(test)]
pub(crate) use surface::{
    ConfigureErrorKind, classify_scope_error,
    HIDDEN_REFRESH, OCCLUDED_MAX, OCCLUDED_RETRY, TIMEOUT_RETRY, TIMER_FRAME_STALL, TimerFrame,
    timer_deadline, timer_wants_frame, wall_wake_deadline,
};
#[cfg(all(test, target_os = "linux", feature = "test-gpu-noop"))]
use surface::acquire;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use driver_bridge::DriverBridge;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use surface::{SurfaceParams, alpha_pass, build_renderer, configure_surface, drawable_size, max_surface_dim};
#[cfg(target_os = "windows")]
pub(crate) use win32::resize_sync::valid_rects as win32_valid_rects;
#[cfg(target_os = "windows")]
pub(crate) use win32::slot;

#[cfg(not(target_arch = "wasm32"))]
use host::Host;
#[cfg(test)]
use chrome::uses_drag_regions;
#[cfg(test)]
use host::setup_waker;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use host::app::{TypedWindowApp, WindowApp};
#[cfg(test)]
use state::{WakeFacts, WakeWork};
#[cfg(all(test, target_os = "macos"))]
pub(crate) use surface::LaunchDrawables;
#[cfg(test)]
use surface::{SurfaceRetries, composing};

/// Records a presented frame and wakes Windows' deferred ICU word segmenter on the first one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn frame_presented() {
    if crate::marks::presented() {
        #[cfg(all(target_os = "windows", not(feature = "segmenter-dictionaries")))]
        crate::platform::win32::segmenter::first_frame_presented();
    }
}

// The loop's pieces live in their own modules; these names stay where every host and the
// loop itself already reach them.
#[cfg(test)]
pub(crate) use helpers::covered_step;
#[cfg(test)]
pub(in crate::window) use startup::collect_startup_errors;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use helpers::gesture_phase;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use helpers::{backing_scale, is_wayland, screen_origin, sync_screen_origin_core, touch_core};
pub(crate) use helpers::pointer_button;
#[cfg(any(target_arch = "wasm32", all(test, target_os = "windows")))]
pub(crate) use helpers::touch_core_at;
pub(in crate::window) use startup::Factory;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::window) use startup::{Windows, start_all};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use startup::{Start, start, start_shared};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use wake::AnyHost;
#[cfg(not(any(target_os = "macos", target_arch = "wasm32")))]
pub(crate) use wake::ParkedGpuInfo;
pub(crate) use wake::{WakeEvent, WakeGate};

#[cfg(test)]
mod dispatch_env_tests;
#[cfg(test)]
mod gpu_surface_tests;
#[cfg(test)]
mod tests;