//! EGL 1.4+ and Wayland EGL window helpers for Rune's direct GLES backend.
//!
//! On Tizen the embedded window is a Wayland surface owned by the host. The Tizen EGL stack
//! exposes window-capable configs only on the EGLDisplay returned by eglGetDisplay(wl_display)
//! (EGL_EXT_platform_wayland is absent), and its Wayland window configs do not advertise
//! EGL_NATIVE_RENDERABLE or EGL_PBUFFER_BIT. Config selection therefore enumerates window
//! configs directly instead of requiring an offscreen tier.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::os::raw::c_char;
use std::sync::{Arc, LazyLock, Mutex};

use glow::HasContext as _;
use khronos_egl as egl;

pub(crate) const EGL_NONE: egl::Int = 0;
const EGL_CONFIG_CAVEAT: egl::Int = 0x3027;
const EGL_NON_CONFORMANT: egl::Int = 0x3051;
const EGL_RED_SIZE: egl::Int = 0x3024;
const EGL_GREEN_SIZE: egl::Int = 0x3023;
const EGL_BLUE_SIZE: egl::Int = 0x3022;
const EGL_ALPHA_SIZE: egl::Int = 0x3021;
const EGL_DEPTH_SIZE: egl::Int = 0x3025;
const EGL_STENCIL_SIZE: egl::Int = 0x3026;
const EGL_SAMPLES: egl::Int = 0x3032;
const EGL_OPENGL_ES3_BIT_KHR: egl::Int = 0x0040;

pub(crate) type EglDynamic = egl::DynamicInstance<egl::EGL1_4>;

pub(crate) struct GlesDisplay {
    pub(crate) egl: Arc<EglDynamic>,
    pub(crate) display: egl::Display,
    pub(crate) version: (i32, i32),
    pub(crate) extensions: String,
    pub(crate) config: egl::Config,
    pub(crate) config_has_alpha: bool,
    pub(crate) config_is_window: bool,
    pub(crate) has_srgb: bool,
}

static DISPLAY_REFS: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);

fn acquire_display(egl: &EglDynamic, display: egl::Display) -> Result<(i32, i32), egl::Error> {
    let key = display.as_ptr() as usize;
    {
        let mut refs = DISPLAY_REFS.lock().unwrap_or_else(|e| e.into_inner());
        *refs.entry(key).or_insert(0) += 1;
    }
    match egl.initialize(display) {
        Ok(version) => Ok(version),
        Err(err) => {
            release_display(egl, display);
            Err(err)
        }
    }
}

fn release_display(egl: &EglDynamic, display: egl::Display) {
    let key = display.as_ptr() as usize;
    let terminate = {
        let mut refs = DISPLAY_REFS.lock().unwrap_or_else(|e| e.into_inner());
        match refs.get_mut(&key) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                refs.remove(&key);
                true
            }
            None => true,
        }
    };
    if terminate {
        let _ = egl.terminate(display);
    }
}

// SAFETY: EGLDisplay handles are process-global connection handles; every EGL/GL call that uses
// them is serialized by the owning device context mutex.
unsafe impl Send for GlesDisplay {}
unsafe impl Sync for GlesDisplay {}

impl std::fmt::Debug for GlesDisplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlesDisplay")
            .field("version", &self.version)
            .field("has_alpha", &self.config_has_alpha)
            .field("window", &self.config_is_window)
            .finish()
    }
}

fn load_egl_instance() -> Result<Arc<EglDynamic>, String> {
    for name in ["libEGL.so.1", "libEGL.so"] {
        // SAFETY: loading the platform EGL library is the documented dynamic entry point.
        if let Ok(inst) = unsafe { EglDynamic::load_required_from_filename(name) } {
            return Ok(Arc::new(inst));
        }
    }
    Err("unable to load libEGL.so.1 or libEGL.so".to_owned())
}

fn config_attrib(egl: &EglDynamic, display: egl::Display, config: egl::Config, a: egl::Int) -> i32 {
    egl.get_config_attrib(display, config, a).unwrap_or(-1)
}

fn choose_config(
    egl: &EglDynamic,
    display: egl::Display,
    want_window: bool,
) -> Result<(egl::Config, bool, bool), String> {
    let count = egl
        .get_config_count(display)
        .map_err(|e| format!("eglGetConfigCount failed: {e}"))?;
    let mut configs = vec![unsafe { std::mem::zeroed::<egl::Config>() }; count];
    let mut found = 0i32;
    egl.get_configs(display, &mut configs)
        .map_err(|e| format!("eglGetConfigs failed: {e}"))?;
    let _ = &mut found;
    let mut best_window: Option<((i32, i32), egl::Config, bool)> = None;
    let mut best_pbuffer: Option<((i32, i32), egl::Config, bool)> = None;
    for &config in &configs {
        if config == unsafe { std::mem::zeroed() } {
            continue;
        }
        let surface_type = config_attrib(egl, display, config, egl::SURFACE_TYPE);
        let renderable = config_attrib(egl, display, config, egl::RENDERABLE_TYPE);
        let r = config_attrib(egl, display, config, EGL_RED_SIZE);
        let g = config_attrib(egl, display, config, EGL_GREEN_SIZE);
        let b = config_attrib(egl, display, config, EGL_BLUE_SIZE);
        let a = config_attrib(egl, display, config, EGL_ALPHA_SIZE);
        let depth = config_attrib(egl, display, config, EGL_DEPTH_SIZE);
        let stencil = config_attrib(egl, display, config, EGL_STENCIL_SIZE);
        let samples = config_attrib(egl, display, config, EGL_SAMPLES);
        let conformant = config_attrib(egl, display, config, egl::CONFORMANT);
        let caveat = config_attrib(egl, display, config, EGL_CONFIG_CAVEAT);
        if r < 8 || g < 8 || b < 8 {
            continue;
        }
        if samples > 0 {
            continue;
        }
        let has_es3 = (renderable & EGL_OPENGL_ES3_BIT_KHR) != 0;
        let has_es2 = (renderable & egl::OPENGL_ES2_BIT) != 0;
        let is_window = (surface_type & egl::WINDOW_BIT) != 0;
        let is_pbuffer = (surface_type & egl::PBUFFER_BIT) != 0;
        // Score tuple: higher is better. ES3-capable configs win, conformant configs win,
        // alpha-capable configs win (Tizen transparent swapchain), no depth/stencil wins.
        let score = |es_rank: i32, alpha: i32| -> (i32, i32) {
            let mut s = es_rank * 1000 + alpha * 200;
            if conformant & EGL_NON_CONFORMANT == 0 {
                s += 100;
            }
            if caveat == EGL_NONE {
                s += 50;
            }
            if depth == 0 {
                s += 5;
            }
            if stencil == 0 {
                s += 5;
            }
            (s, alpha)
        };
        if is_window && want_window {
            let es_rank = if has_es3 { 4 } else if has_es2 { 2 } else { 0 };
            let alpha = if a >= 8 { 8 } else { a.max(0) };
            let sc = score(es_rank, alpha);
            if best_window.is_none_or(|(old, _, _)| sc.0 > old.0 || (sc.0 == old.0 && sc.1 > old.1)) {
                best_window = Some((sc, config, a >= 8));
            }
        }
        if is_pbuffer {
            let es_rank = if has_es3 { 4 } else if has_es2 { 2 } else { 0 };
            let alpha = if a >= 8 { 8 } else { a.max(0) };
            let sc = score(es_rank, alpha);
            if best_pbuffer.is_none_or(|(old, _, _)| sc.0 > old.0 || (sc.0 == old.0 && sc.1 > old.1)) {
                best_pbuffer = Some((sc, config, a >= 8));
            }
        }
    }
    if let Some(((s, _), config, has_alpha)) = best_window {
        if s >= 200 {
            return Ok((config, has_alpha, true));
        }
        if let Some((_, config, has_alpha)) = best_pbuffer {
            return Ok((config, has_alpha, false));
        }
        return Ok((config, has_alpha, true));
    }
    if let Some((_, config, has_alpha)) = best_pbuffer {
        return Ok((config, has_alpha, false));
    }
    Err("no acceptable EGL config (ES2/ES3 RGBA8) found".to_owned())
}

fn load_wayland_egl_lib() -> Result<Arc<WaylandEglLib>, String> {
    let mut last = String::new();
    for name in ["libwayland-egl.so.1", "libwayland-egl.so"] {
        let cname = CString::new(name).map_err(|_| "invalid library name".to_owned())?;
        // SAFETY: dlopen returns a handle owned by the process; we keep it alive for the backend.
        let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            last = format!("{name}: dlopen failed");
            continue;
        }
        let load = |sym: &[u8]| -> Result<*mut c_void, String> {
            // SAFETY: symbols are resolved from the handle just loaded.
            let ptr = unsafe { libc::dlsym(handle, sym.as_ptr().cast::<c_char>()) };
            if ptr.is_null() {
                Err(format!("missing symbol {}", String::from_utf8_lossy(&sym[..sym.len() - 1])))
            } else {
                Ok(ptr)
            }
        };
        let create = load(b"wl_egl_window_create\0");
        let resize = load(b"wl_egl_window_resize\0");
        let destroy = load(b"wl_egl_window_destroy\0");
        match (create, resize, destroy) {
            (Ok(create), Ok(resize), Ok(destroy)) => {
                // SAFETY: the symbols have the documented libwayland-egl ABI signatures.
                let create: unsafe extern "C" fn(*mut c_void, i32, i32) -> *mut c_void =
                    unsafe { std::mem::transmute(create) };
                // SAFETY: documented wl_egl_window_resize signature.
                let resize: unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32) =
                    unsafe { std::mem::transmute(resize) };
                // SAFETY: documented wl_egl_window_destroy signature.
                let destroy: unsafe extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(destroy) };
                return Ok(Arc::new(WaylandEglLib {
                    handle,
                    create,
                    resize,
                    destroy,
                }));
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                // SAFETY: closing a handle opened by dlopen above.
                unsafe { libc::dlclose(handle) };
                last = format!("{name}: {e}");
            }
        }
    }
    Err(format!("unable to load libwayland-egl: {last}"))
}

pub(crate) struct WaylandEglLib {
    handle: *mut c_void,
    create: unsafe extern "C" fn(*mut c_void, i32, i32) -> *mut c_void,
    resize: unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32),
    destroy: unsafe extern "C" fn(*mut c_void),
}

impl Drop for WaylandEglLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by dlopen and is not used after this drop.
            unsafe { libc::dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// SAFETY: function pointers and a dlopen handle are process-global and used under the device's
// context mutex.
unsafe impl Send for WaylandEglLib {}
unsafe impl Sync for WaylandEglLib {}

pub(crate) struct WaylandEglWindow {
    lib: Arc<WaylandEglLib>,
    raw: *mut c_void,
}

impl WaylandEglWindow {
    pub(crate) fn create(wl_surface: *mut c_void, width: u32, height: u32) -> Result<Self, String> {
        if wl_surface.is_null() {
            return Err("null wl_surface".to_owned());
        }
        let lib = load_wayland_egl_lib()?;
        // SAFETY: caller passes a live wl_surface; width/height are positive.
        let raw = unsafe { (lib.create)(wl_surface, width.max(1) as i32, height.max(1) as i32) };
        if raw.is_null() {
            return Err("wl_egl_window_create returned null".to_owned());
        }
        Ok(Self { lib, raw })
    }

    pub(crate) fn resize(&self, width: u32, height: u32) {
        // SAFETY: self.raw is a live wl_egl_window owned by this wrapper.
        unsafe { (self.lib.resize)(self.raw, width.max(1) as i32, height.max(1) as i32, 0, 0) };
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for WaylandEglWindow {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by wl_egl_window_create and is not destroyed elsewhere.
            unsafe { (self.lib.destroy)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

// SAFETY: only used on the owning UI thread while the EGL display/context mutex is held.
unsafe impl Send for WaylandEglWindow {}

impl GlesDisplay {
    pub(crate) fn new(wl_display: Option<*mut c_void>) -> Result<Arc<Self>, String> {
        let egl = load_egl_instance()?;
        // SAFETY: raw display handles are supplied by the host and valid for the instance
        // lifetime; EGL_DEFAULT_DISPLAY sends null on systems without a Wayland display.
        let display = unsafe {
            match wl_display {
                Some(ptr) => egl.get_display(ptr),
                None => egl.get_display(std::ptr::null_mut()),
            }
        }
        .ok_or_else(|| "eglGetDisplay failed".to_owned())?;
        let version = acquire_display(&egl, display)
            .map_err(|e| format!("eglInitialize failed: {e}"))?;
        let extensions = egl
            .query_string(Some(display), egl::EXTENSIONS)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let have_wayland = wl_display.is_some();
        let config_result = choose_config(&egl, display, have_wayland).or_else(|first| {
            choose_config(&egl, display, !have_wayland)
                .map_err(|second| format!("{first}; fallback: {second}"))
        });
        let (config, config_has_alpha, config_is_window) = match config_result {
            Ok(config) => config,
            Err(err) => {
                release_display(&egl, display);
                return Err(err);
            }
        };
        let has_srgb = version >= (1, 5)
            || extensions.split_whitespace().any(|e| e == "EGL_KHR_gl_colorspace");
        Ok(Arc::new(Self {
            egl,
            display,
            version,
            extensions,
            config,
            config_has_alpha,
            config_is_window,
            has_srgb,
        }))
    }

    pub(crate) fn has_extension(&self, name: &str) -> bool {
        self.extensions.split_whitespace().any(|e| e == name)
    }

    pub(crate) fn create_window_surface(
        &self,
        wl_egl_window: *mut c_void,
    ) -> Result<egl::Surface, String> {
        if wl_egl_window.is_null() {
            return Err("null wl_egl_window".to_owned());
        }
        // SAFETY: wl_egl_window was created from the live wl_surface owned by the host.
        unsafe {
            self.egl
                .create_window_surface(self.display, self.config, wl_egl_window, None)
        }
        .map_err(|e| format!("eglCreateWindowSurface failed: {e}"))
    }
}

impl Drop for GlesDisplay {
    fn drop(&mut self) {
        // Contexts and surfaces are dropped before their display in every owner; release
        // EGL's per-display resources when the last owner of this display goes away.
        release_display(&self.egl, self.display);
    }
}

pub(crate) struct GlesContext {
    pub(crate) display: Arc<GlesDisplay>,
    pub(crate) context: egl::Context,
    pub(crate) pbuffer: Option<egl::Surface>,
    pub(crate) glow: glow::Context,
    pub(crate) vao: glow::NativeVertexArray,
}

// SAFETY: all EGL/GL calls are serialized by the owning device's context mutex, and the
// context is made current on the calling thread before every call.
unsafe impl Send for GlesContext {}
unsafe impl Sync for GlesContext {}

impl GlesContext {
    pub(crate) fn new(display: Arc<GlesDisplay>) -> Result<Self, String> {
        let egl = &display.egl;
        egl.bind_api(egl::OPENGL_ES_API)
            .map_err(|e| format!("eglBindAPI failed: {e}"))?;
        let attrs_major = [egl::CONTEXT_MAJOR_VERSION, 3, egl::NONE];
        let attrs_minor = [egl::CONTEXT_MAJOR_VERSION, 3, egl::CONTEXT_MINOR_VERSION, 0, egl::NONE];
        let context = egl
            .create_context(display.display, display.config, None, &attrs_major)
            .or_else(|_| egl.create_context(display.display, display.config, None, &attrs_minor))
            .map_err(|e| format!("eglCreateContext GLES 3 failed: {e}"))?;
        let can_surfaceless = display.version >= (1, 5)
            || display.has_extension("EGL_KHR_surfaceless_context");
        let pbuffer = if can_surfaceless {
            None
        } else {
            let attrs = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
            match egl.create_pbuffer_surface(display.display, display.config, &attrs) {
                Ok(surface) => Some(surface),
                Err(e) => {
                    let _ = egl.destroy_context(display.display, context);
                    return Err(format!("eglCreatePbufferSurface failed: {e}"));
                }
            }
        };
        let pb = pbuffer.as_ref().copied();
        if let Err(e) = egl.make_current(display.display, pb, pb, Some(context)) {
            if let Some(surface) = pbuffer {
                let _ = egl.destroy_surface(display.display, surface);
            }
            let _ = egl.destroy_context(display.display, context);
            return Err(format!("eglMakeCurrent failed: {e}"));
        }
        // glow::Context queries GL_VERSION and extensions on construction, so the context must
        // already be current here.
        let egl_for_load = Arc::clone(&display.egl);
        let glow = unsafe {
            glow::Context::from_loader_function(move |name| {
                let Ok(cstr) = CString::new(name) else { return std::ptr::null() };
                match egl_for_load.get_proc_address(cstr.to_str().unwrap_or("")) {
                    Some(f) => f as *const c_void,
                    None => std::ptr::null(),
                }
            })
        };
        let gl_version = glow.version();
        if gl_version.is_embedded && gl_version.major < 3 {
            let _ = egl.make_current(display.display, None, None, None);
            let _ = egl.destroy_context(display.display, context);
            return Err(format!(
                "GLES 3.0 or newer required, driver returned GLES {}.{}",
                gl_version.major, gl_version.minor
            ));
        }
        let vao = unsafe { glow.create_vertex_array() }
            .map_err(|e| format!("glGenVertexArrays failed: {e}"))?;
        unsafe { glow.bind_vertex_array(Some(vao)) };
        if display.has_srgb {
            // Desktop OpenGL needs this to encode draws into sRGB attachments; GLES ignores or
            // accepts it and always converts sRGB render targets.
            unsafe { glow.enable(glow::FRAMEBUFFER_SRGB) };
        }
        let created = Self {
            display,
            context,
            pbuffer,
            glow,
            vao,
        };
        created.unmake_current();
        Ok(created)
    }

    pub(crate) fn make_current(&self, surface: Option<egl::Surface>) -> Result<(), String> {
        let egl = &self.display.egl;
        let (draw, read) = match surface {
            Some(s) => (Some(s), Some(s)),
            None => (self.pbuffer, self.pbuffer),
        };
        egl.make_current(self.display.display, draw, read, Some(self.context))
            .map_err(|e| format!("eglMakeCurrent failed: {e}"))
    }

    /// Releases the context from the current thread so the device lock can migrate it to another
    /// thread (for example an image-upload worker). EGL contexts may only be current on one
    /// thread at a time.
    pub(crate) fn unmake_current(&self) {
        let _ = self
            .display
            .egl
            .make_current(self.display.display, None, None, None);
    }
}

impl Drop for GlesContext {
    fn drop(&mut self) {
        // Delete geometry state while the context can still be current, then make sure the
        // context is not current on any thread before deleting its handles.
        if self.make_current(None).is_ok() {
            unsafe { self.glow.delete_vertex_array(self.vao) };
        }
        self.unmake_current();
        if let Some(surface) = self.pbuffer.take() {
            let _ = self.display.egl.destroy_surface(self.display.display, surface);
        }
        let _ = self
            .display
            .egl
            .destroy_context(self.display.display, self.context);
    }
}

pub(crate) fn last_egl_error(egl: &EglDynamic) -> Option<egl::Error> {
    egl.get_error()
}

pub(crate) fn cstr_from_ptr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: GL/EGL error strings are NUL-terminated when non-null.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}
