//! Scroll viewports, wheel and touch scrolling, scroll anchoring, reveal/keep requests, sticky
//! headers and scroll-watch notifications.
use super::*;

#[doc(hidden)] pub mod anchor;
#[doc(hidden)] pub mod bottom;
#[doc(hidden)] pub mod drag_edge;
#[doc(hidden)] pub mod drawn;
#[doc(hidden)] pub mod edge;
#[doc(hidden)] pub mod fling;
#[doc(hidden)] pub mod mode;
#[doc(hidden)] pub mod nudge;
#[doc(hidden)] pub mod offset;
#[doc(hidden)] pub mod requests;
#[doc(hidden)] pub mod reveal;
#[doc(hidden)] pub mod snap;
#[doc(hidden)] pub mod sticky;
#[doc(hidden)] pub mod stop;
#[doc(hidden)] pub mod touch;
#[doc(hidden)] pub mod trackpad;
#[doc(hidden)] pub mod watch;
#[doc(hidden)] pub mod wheel;
#[doc(hidden)] pub mod x;


/// Explicit whole-physical-pixel scroll snapping (RUNE_SCROLL_PIXEL_SNAP=1).
fn scroll_pixel_snap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        rune_core::env::var("RUNE_SCROLL_PIXEL_SNAP").is_some_and(|v| {
            let v = v.trim();
            v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes")
        })
    })
}

/// Quantizes an instant/reduced-motion scroll target onto whole device pixels so nested
/// horizontal rails keep one stable inherited pixel phase and PaintKeep scroll-shift reuse hits.
#[doc(hidden)]
pub(crate) fn snap_scroll_pixel_offset(offset: f64, max: f64, scale: f32, reduced_motion: bool) -> f64 {
    if !reduced_motion || !scroll_pixel_snap_enabled() || !offset.is_finite() {
        return offset;
    }
    let s = f64::from(scale);
    if !s.is_finite() || s <= 0.0 {
        return offset;
    }
    // Bias half-pixel ties toward the upper pixel so f32 layout noise (`raw * s` = 247.5 +/- 1e-5)
    // cannot flip snap_scroll_pixel_offset between adjacent pixels on consecutive follow-up passes.
    let snapped = ((offset * s + 1e-4).round()) / s;
    if snapped.is_finite() { snapped.clamp(0.0, max) } else { offset }
}
