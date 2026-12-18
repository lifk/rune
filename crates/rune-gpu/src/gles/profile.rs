//! Opt-in GLES backend frame profiling (`RUNE_GLES_PROFILE=1`).
//!
//! Counters are always compiled but the hot path checks one cached bool before touching
//! atomics. Present resets and prints one line per presented frame, so the host's existing log
//! captures backend cost without per-draw logging.

use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

fn emit(line: &str) {
    if let Some(path) = std::env::var_os("RUNE_GLES_PROFILE_FILE") {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{line}");
            return;
        }
    }
    eprintln!("{line}");
}

pub(crate) struct GlesProfile {
    enabled: bool,
    pub(crate) draws: AtomicU64,
    pub(crate) passes: AtomicU64,
    pub(crate) program_binds: AtomicU64,
    pub(crate) bind_group_sets: AtomicU64,
    pub(crate) state_calls: AtomicU64,
    pub(crate) temp_fbos: AtomicU64,
    pub(crate) temp_textures: AtomicU64,
    pub(crate) copies: AtomicU64,
    pub(crate) upload_bytes: AtomicU64,
    pub(crate) shader_compiles: AtomicU64,
    pub(crate) shader_compile_ns: AtomicU64,
    pub(crate) exec_ns: AtomicU64,
    pub(crate) lock_wait_ns: AtomicU64,
    pub(crate) present_cpu_ns: AtomicU64,
    pub(crate) present_blit_ns: AtomicU64,
    pub(crate) swap_ns: AtomicU64,
}

impl GlesProfile {
    pub(crate) fn new() -> Self {
        let enabled = std::env::var_os("RUNE_GLES_PROFILE").is_some_and(|v| v != "0");
        Self {
            enabled,
            draws: AtomicU64::new(0),
            passes: AtomicU64::new(0),
            program_binds: AtomicU64::new(0),
            bind_group_sets: AtomicU64::new(0),
            state_calls: AtomicU64::new(0),
            temp_fbos: AtomicU64::new(0),
            temp_textures: AtomicU64::new(0),
            copies: AtomicU64::new(0),
            upload_bytes: AtomicU64::new(0),
            shader_compiles: AtomicU64::new(0),
            shader_compile_ns: AtomicU64::new(0),
            exec_ns: AtomicU64::new(0),
            lock_wait_ns: AtomicU64::new(0),
            present_cpu_ns: AtomicU64::new(0),
            present_blit_ns: AtomicU64::new(0),
            swap_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub(crate) fn count(&self, counter: &AtomicU64) {
        if self.enabled {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add(&self, counter: &AtomicU64, value: u64) {
        if self.enabled && value != 0 {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }

    pub(crate) fn end_frame(&self, size: (u32, u32), swap_interval: i32) {
        if !self.enabled {
            return;
        }
        let draws = self.draws.swap(0, Ordering::Relaxed);
        let lock_wait = self.lock_wait_ns.swap(0, Ordering::Relaxed);
        if draws == 0 && self.exec_ns.load(Ordering::Relaxed) == 0 && lock_wait == 0 {
            return;
        }
        let passes = self.passes.swap(0, Ordering::Relaxed);
        let programs = self.program_binds.swap(0, Ordering::Relaxed);
        let groups = self.bind_group_sets.swap(0, Ordering::Relaxed);
        let states = self.state_calls.swap(0, Ordering::Relaxed);
        let fbos = self.temp_fbos.swap(0, Ordering::Relaxed);
        let textures = self.temp_textures.swap(0, Ordering::Relaxed);
        let copies = self.copies.swap(0, Ordering::Relaxed);
        let uploads = self.upload_bytes.swap(0, Ordering::Relaxed);
        let compiles = self.shader_compiles.swap(0, Ordering::Relaxed);
        let compile_ns = self.shader_compile_ns.swap(0, Ordering::Relaxed);
        let exec_ns = self.exec_ns.swap(0, Ordering::Relaxed);
        let present_ns = self.present_cpu_ns.swap(0, Ordering::Relaxed);
        let present_blit_ns = self.present_blit_ns.swap(0, Ordering::Relaxed);
        let swap_ns = self.swap_ns.swap(0, Ordering::Relaxed);
        emit(&format!(
            "rune: gles profile {}x{} draws={} passes={} programs={} groups={} states={} fbos={} textures={} copies={} upload={} lock_wait_ms={:.2} exec_ms={:.2} present_ms={:.2} blit_ms={:.2} swap_ms={:.2} shader_ms={:.2} compiles={} swap_interval={}",
            size.0,
            size.1,
            draws,
            passes,
            programs,
            groups,
            states,
            fbos,
            textures,
            copies,
            uploads,
            lock_wait as f64 / 1_000_000.0,
            exec_ns as f64 / 1_000_000.0,
            present_ns as f64 / 1_000_000.0,
            present_blit_ns as f64 / 1_000_000.0,
            swap_ns as f64 / 1_000_000.0,
            compile_ns as f64 / 1_000_000.0,
            compiles,
            swap_interval,
        ));
    }
}

/// Logs the driver/extension facts that determine which GLES fast paths are available.
pub(crate) fn log_context(gl: &glow::Context, srgb_blend: bool) {
    use glow::HasContext as _;
    let vendor = unsafe { gl.get_parameter_string(glow::VENDOR) };
    let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
    let version = unsafe { gl.get_parameter_string(glow::VERSION) };
    let extensions = unsafe { gl.get_parameter_string(glow::EXTENSIONS) };
    let has = |name: &str| extensions.split_whitespace().any(|e| e == name);
    emit(&format!(
        "rune: gles context vendor={:?} renderer={:?} version={:?} srgb_blend={} ext_timer_query={} ext_texture_view={} ext_clear_texture={} ext_srgb_write_control={}",
        vendor,
        renderer,
        version,
        srgb_blend,
        has("GL_EXT_disjoint_timer_query") || has("GL_EXT_disjoint_timer_query_webgl2"),
        has("GL_EXT_texture_view") || has("GL_OES_texture_view"),
        has("GL_EXT_clear_texture"),
        has("GL_EXT_sRGB_write_control"),
    ));
}
