//! First-party direct GLES/EGL backend for Tizen (and Linux Wayland GLES hosts).
//!
//! The backend is compiled only when the gles-tizen feature is enabled. It loads EGL and GLES
//! at runtime through khronos-egl and glow, uses the Wayland wl_display registered by the
//! embedded host for EGL config selection, creates wl_egl_window surfaces directly, compiles
//! WGSL through naga to GLSL ES 300/310, and executes recorded command buffers synchronously
//! against the GLES context.

#![allow(unsafe_code)]
#![allow(dead_code)]

mod capture;
pub mod command;
pub mod egl;
pub mod profile;
pub mod resources;
pub mod shader;

use core::cell::Cell;
use core::fmt;
use core::future::{Ready, ready};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use glow::HasContext as _;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::error_hub::ErrorHub;
use crate::error_hub::{ErrorScopeGuard, UncapturedErrorHandler};
use crate::types::{
    AdapterInfo, AllocatorReport, Backend, Backends, BufferAddress, BufferDescriptor, BufferSize,
    CompositeAlphaMode, DeviceDescriptor, DeviceKey, DeviceLostReason, DeviceType, DisplayHdrInfo,
    ErrorFilter, Extent3d, Features, InstanceDescriptor, InternalCounters, Limits, PollError,
    PollStatus, PollType, PresentMode, PresentationTimestamp, QuerySetDescriptor,
    RequestAdapterError, RequestAdapterOptions, RequestDeviceError, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, SubmissionIndex, SurfaceCapabilities, SurfaceColorSpace,
    SurfaceColorSpaces, SurfaceConfiguration, SurfaceFormatCapabilities, SurfaceTarget,
    SurfaceTargetUnsafe, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureDimension,
    TextureFormat, TextureFormatFeatures, TextureUsages, TextureViewDescriptor,
    WgslLanguageFeatures,
};

use self::command::{
    BindGroupDescriptor, BindGroupLayoutDescriptor, CommandBuffer, CommandEncoder,
    ComputePipelineDescriptor, PipelineLayoutDescriptor, RenderPipelineDescriptor,
};
use self::egl::{GlesContext, GlesDisplay, WaylandEglWindow};
use self::resources::{
    BindGroup, BindGroupLayout, Buffer, ComputePipeline, ExternalTexture, GlesBindGroupInner,
    GlesBoundResource, GlesPipelineLayoutInner, GlesRenderPipelineInner, GlesShaderStage,
    GlesTextureInner, LayoutInfo, LayoutSlotInfo, PipelineCache, PipelineLayout, QuerySet,
    QueueWriteBufferView, RenderPipeline, Sampler, ShaderModule, SlotClass, Texture, TextureView,
    binding_class, create_texture_inner,
};

pub(crate) struct GlLock<'a> {
    shared: &'a GlesDeviceShared,
    _guard: MutexGuard<'a, ()>,
}

impl std::ops::Deref for GlLock<'_> {
    type Target = glow::Context;
    fn deref(&self) -> &glow::Context {
        &self.shared.context.glow
    }
}

impl GlLock<'_> {
    pub(crate) fn set_surface(&self, surface: Option<khronos_egl::Surface>) -> Result<(), String> {
        self.shared.context.make_current(surface)
    }
}

thread_local! {
    /// Address of the GlesDeviceShared whose GL context is held by the current thread, or 0.
    static CURRENT_GL_OWNER: Cell<usize> = const { Cell::new(0) };
}

impl Drop for GlLock<'_> {
    fn drop(&mut self) {
        self.shared.context.unmake_current();
        CURRENT_GL_OWNER.with(|owner| owner.set(0));
    }
}

/// Whether RUNE_GLES_LOG was set at startup (cached; never read the environment per draw).
pub(crate) fn gles_log_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUNE_GLES_LOG").is_some())
}

pub(crate) struct GlesDeviceShared {
    pub(crate) key: DeviceKey,
    pub(crate) hub: Arc<ErrorHub>,
    pub(crate) adapter_info: AdapterInfo,
    pub(crate) features: Features,
    pub(crate) limits: Limits,
    pub(crate) context: GlesContext,
    gl_lock: Mutex<()>,
    pub(crate) max_texture_size: u32,
    pub(crate) max_color_attachments: u32,
    next_submission: AtomicU64,
    pub(crate) enabled_attribs: AtomicU32,
    pub(crate) profile: profile::GlesProfile,
    pub(crate) pool: resources::GlesPool,
    pub(crate) ui_thread: std::thread::ThreadId,
    pub(crate) program_cache: Mutex<HashMap<u64, Weak<shader::GlesProgramInner>>>,
}

impl fmt::Debug for GlesDeviceShared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesDeviceShared")
            .field("key", &self.key)
            .field("adapter", &self.adapter_info.name)
            .finish()
    }
}

impl Drop for GlesDeviceShared {
    fn drop(&mut self) {
        let _ = self.with_gl(|gl| self.pool.clear_gl(gl));
    }
}

impl GlesDeviceShared {
    pub(crate) fn lock_gl(&self) -> Result<GlLock<'_>, String> {
        self.lock_gl_with_surface(None)
    }

    pub(crate) fn lock_gl_with_surface(
        &self,
        surface: Option<khronos_egl::Surface>,
    ) -> Result<GlLock<'_>, String> {
        let guard = self.gl_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.context.make_current(surface)?;
        CURRENT_GL_OWNER.with(|owner| owner.set(self as *const Self as usize));
        Ok(GlLock {
            shared: self,
            _guard: guard,
        })
    }

    /// Runs a GL deletion or query callback with the context locked and current. When the
    /// calling thread already holds this device's GL lock (resource drops during command
    /// execution), the callback runs directly on the already-current context instead of
    /// deadlocking on the non-reentrant lock.
    pub(crate) fn with_gl<R>(&self, f: impl FnOnce(&glow::Context) -> R) -> Option<R> {
        let me = self as *const Self as usize;
        if CURRENT_GL_OWNER.with(|owner| owner.get()) == me {
            return Some(f(&self.context.glow));
        }
        let gl = self.lock_gl().ok()?;
        Some(f(&gl))
    }

    /// Worker image uploads release the GL lock between small bands and sleep briefly so their
    /// GPU command stream cannot outrun the UI frame and block present's final blit.
    pub(crate) fn throttle_background_upload(&self) {
        if std::thread::current().id() != self.ui_thread {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.hub.is_lost()
    }
}

// ---------------------------------------------------------------------------------------------
// Instance and adapter
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Instance {
    id: DeviceKey,
    display: Option<Arc<GlesDisplay>>,
    info: Option<AdapterInfo>,
    features: Features,
    limits: Limits,
    max_texture_size: u32,
    error: Option<Arc<str>>,
}

impl fmt::Debug for Instance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesInstance")
            .field("available", &self.display.is_some())
            .field("error", &self.error)
            .finish()
    }
}

impl PartialEq for Instance {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for Instance {}

impl Default for Instance {
    fn default() -> Self {
        Self::new(InstanceDescriptor::new_without_display_handle())
    }
}

fn raw_wl_display(desc: &InstanceDescriptor) -> Option<*mut std::ffi::c_void> {
    let handle = desc.display.as_ref()?.display_handle().ok()?;
    match handle.as_raw() {
        RawDisplayHandle::Wayland(wayland) => Some(wayland.display.as_ptr()),
        _ => None,
    }
}

impl Instance {
    #[must_use]
    pub fn new(desc: InstanceDescriptor) -> Self {
        let id = DeviceKey::next();
        if !desc.backends.contains(Backends::GL) {
            return Self {
                id,
                display: None,
                info: None,
                features: Features::empty(),
                limits: Limits::downlevel_defaults(),
                max_texture_size: 0,
                error: Some(Arc::from(
                    "GLES backend not selected by instance descriptor",
                )),
            };
        }
        let display_ptr = raw_wl_display(&desc);
        match GlesDisplay::new(display_ptr) {
            Ok(display) => {
                let probe = GlesContext::new(Arc::clone(&display));
                match probe {
                    Ok(context) => {
                        if let Err(err) = context.make_current(None) {
                            eprintln!("rune: gles: {err}");
                            return Self {
                                id,
                                display: None,
                                info: None,
                                features: Features::empty(),
                                limits: Limits::downlevel_defaults(),
                                max_texture_size: 0,
                                error: Some(Arc::from(err)),
                            };
                        }
                        let gl = &context.glow;
                        let version = gl.version().clone();
                        let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
                        let vendor = unsafe { gl.get_parameter_string(glow::VENDOR) };
                        let gl_version = unsafe { gl.get_parameter_string(glow::VERSION) };
                        let soft = renderer.to_ascii_lowercase().contains("llvmpipe")
                            || renderer.to_ascii_lowercase().contains("softpipe")
                            || renderer.to_ascii_lowercase().contains("swiftshader");
                        let max_tex = unsafe { gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) }
                            .max(2048) as u32;
                        let max_attachments = unsafe {
                            gl.get_parameter_i32(glow::MAX_COLOR_ATTACHMENTS)
                        }
                        .clamp(1, 8) as u32;
                        let mut limits = Limits::downlevel_defaults();
                        limits.max_texture_dimension_1d = max_tex;
                        limits.max_texture_dimension_2d = max_tex;
                        limits.max_color_attachments = max_attachments;
                        limits.max_color_attachment_bytes_per_sample = 16;
                        let features = Features::empty();
                        let mut info = AdapterInfo::new(
                            if soft {
                                DeviceType::Cpu
                            } else {
                                DeviceType::IntegratedGpu
                            },
                            Backend::Gl,
                        );
                        info.name = renderer;
                        info.driver = vendor;
                        info.driver_info =
                            format!("{gl_version}; GLES {}.{}", version.major, version.minor);
                        info.subgroup_min_size = 0;
                        info.subgroup_max_size = 0;
                        drop(context);
                        return Self {
                            id,
                            display: Some(display),
                            info: Some(info),
                            features,
                            limits,
                            max_texture_size: max_tex,
                            error: None,
                        };
                    }
                    Err(err) => {
                        eprintln!("rune: gles: {err}");
                        return Self {
                            id,
                            display: None,
                            info: None,
                            features: Features::empty(),
                            limits: Limits::downlevel_defaults(),
                            max_texture_size: 0,
                            error: Some(Arc::from(err)),
                        };
                    }
                }
            }
            Err(err) => {
                eprintln!("rune: gles: {err}");
                Self {
                    id,
                    display: None,
                    info: None,
                    features: Features::empty(),
                    limits: Limits::downlevel_defaults(),
                    max_texture_size: 0,
                    error: Some(Arc::from(err)),
                }
            }
        }
    }

    #[must_use]
    pub fn is_direct_driver_instance(&self) -> bool {
        false
    }

    #[must_use]
    pub const fn enabled_backend_features() -> Backends {
        Backends::GL
    }

    #[must_use]
    pub fn enumerate_adapters(&self, backends: Backends) -> Ready<Vec<Adapter>> {
        let wanted = backends.contains(Backends::GL)
            || backends.contains(Backends::VULKAN)
            || backends.is_empty();
        match (&self.display, &self.info) {
            (Some(display), Some(info)) if wanted => ready(vec![Adapter {
                display: Arc::clone(display),
                info: info.clone(),
                features: self.features,
                limits: self.limits.clone(),
                max_texture_size: self.max_texture_size,
            }]),
            _ => ready(Vec::new()),
        }
    }

    pub fn request_adapter(
        &self,
        _options: &RequestAdapterOptions<&Surface<'_>>,
    ) -> Ready<Result<Adapter, RequestAdapterError>> {
        match (&self.display, &self.info) {
            (Some(display), Some(info)) => ready(Ok(Adapter {
                display: Arc::clone(display),
                info: info.clone(),
                features: self.features,
                limits: self.limits.clone(),
                max_texture_size: self.max_texture_size,
            })),
            _ => {
                let mut message = String::from("GLES adapter unavailable");
                if let Some(err) = &self.error {
                    message.push_str(": ");
                    message.push_str(err);
                }
                ready(Err(RequestAdapterError::NotFound {
                    active_backends: Backends::GL,
                    requested_backends: Backends::GL,
                    supported_backends: Backends::GL,
                    no_fallback_backends: Backends::empty(),
                    no_adapter_backends: Backends::GL,
                    incompatible_surface_backends: Backends::empty(),
                }))
            }
        }
    }

    pub fn create_surface<'window>(
        &self,
        target: impl Into<SurfaceTarget<'window>>,
    ) -> Result<Surface<'window>, crate::types::CreateSurfaceError> {
        let owned_target = target.into();
        let window = match &owned_target {
            SurfaceTarget::DisplayAndWindow(w) => w
                .window_handle()
                .map_err(|e| crate::types::CreateSurfaceError::from_message(e.to_string()))?
                .as_raw(),
            SurfaceTarget::Window(w) => w
                .window_handle()
                .map_err(|e| crate::types::CreateSurfaceError::from_message(e.to_string()))?
                .as_raw(),
        };
        let display = self.display.clone().ok_or_else(|| {
            crate::types::CreateSurfaceError::from_message("GLES display unavailable for surface")
        })?;
        let wl_surface = match window {
            RawWindowHandle::Wayland(w) => w.surface.as_ptr() as usize,
            _ => {
                return Err(crate::types::CreateSurfaceError::from_message(
                    "GLES backend supports Wayland surfaces only",
                ));
            }
        };
        Ok(Surface::new(display, wl_surface, Some(owned_target)))
    }

    /// # Safety
    /// Raw handles in target must outlive the returned surface.
    pub unsafe fn create_surface_unsafe(
        &self,
        target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'static>, crate::types::CreateSurfaceError> {
        let SurfaceTargetUnsafe::RawHandle {
            raw_window_handle, ..
        } = target;
        let display = self.display.clone().ok_or_else(|| {
            crate::types::CreateSurfaceError::from_message("GLES display unavailable for surface")
        })?;
        let wl_surface = match raw_window_handle {
            RawWindowHandle::Wayland(w) => w.surface.as_ptr() as usize,
            _ => {
                return Err(crate::types::CreateSurfaceError::from_message(
                    "GLES backend supports Wayland surfaces only",
                ));
            }
        };
        Ok(Surface::new(display, wl_surface, None))
    }

    #[must_use]
    pub fn wgsl_language_features(&self) -> WgslLanguageFeatures {
        WgslLanguageFeatures::empty()
    }

    #[must_use]
    pub fn poll_all(&self, _force_wait: bool) -> bool {
        true
    }
}

#[derive(Clone)]
pub struct Adapter {
    display: Arc<GlesDisplay>,
    info: AdapterInfo,
    features: Features,
    limits: Limits,
    max_texture_size: u32,
}

impl fmt::Debug for Adapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesAdapter")
            .field("info", &self.info)
            .finish()
    }
}

impl Adapter {
    #[must_use]
    pub fn get_info(&self) -> AdapterInfo {
        self.info.clone()
    }
    #[must_use]
    pub fn features(&self) -> Features {
        self.features
    }
    #[must_use]
    pub fn limits(&self) -> Limits {
        self.limits.clone()
    }
    #[must_use]
    pub fn is_surface_supported(&self, surface: &Surface<'_>) -> bool {
        Arc::ptr_eq(&self.display, &surface.inner.display)
    }
    #[must_use]
    pub fn get_presentation_timestamp(&self) -> PresentationTimestamp {
        PresentationTimestamp(0)
    }
    #[must_use]
    pub const fn pipeline_cache_props(&self) -> (u32, u32, [u8; 16]) {
        (0, 0, [0; 16])
    }

    #[must_use]
    pub fn get_texture_format_features(&self, format: TextureFormat) -> TextureFormatFeatures {
        if resources::map_gl_internal_format(format).is_none() {
            return TextureFormatFeatures {
                allowed_usages: TextureUsages::empty(),
                flags: crate::types::TextureFormatFeatureFlags::empty(),
            };
        }
        format.guaranteed_format_features(self.features)
    }

    pub fn request_device(
        &self,
        desc: &DeviceDescriptor<crate::types::Label<'_>>,
    ) -> Ready<Result<(Device, Queue), RequestDeviceError>> {
        let missing = desc.required_features - self.features;
        if !missing.is_empty() {
            return ready(Err(RequestDeviceError::from_message(format!(
                "GLES adapter lacks required features: {missing:?}"
            ))));
        }
        if !desc.required_limits.check_limits(&self.limits) {
            return ready(Err(RequestDeviceError::from_message(format!(
                "GLES adapter limits do not satisfy requested limits: adapter {:?}, requested {:?}",
                self.limits, desc.required_limits
            ))));
        }
        let context = match GlesContext::new(Arc::clone(&self.display)) {
            Ok(c) => c,
            Err(err) => return ready(Err(RequestDeviceError::from_message(err))),
        };
        let gl_lock = Mutex::new(());
        let limits = desc.required_limits.clone();
        let max_color_attachments = limits.max_color_attachments;
        let max_texture_size = self.max_texture_size.min(limits.max_texture_dimension_2d);
        let shared = Arc::new(GlesDeviceShared {
            key: DeviceKey::next(),
            hub: ErrorHub::new(),
            adapter_info: self.info.clone(),
            features: desc.required_features,
            limits,
            context,
            gl_lock,
            max_texture_size,
            max_color_attachments,
            next_submission: AtomicU64::new(0),
            enabled_attribs: AtomicU32::new(0),
            profile: profile::GlesProfile::new(),
            pool: resources::GlesPool::new(),
            ui_thread: std::thread::current().id(),
            program_cache: Mutex::new(HashMap::new()),
        });
        if shared.profile.enabled() {
            if let Ok(gl) = shared.lock_gl() {
                profile::log_context(&gl, shared.context.display.has_srgb);
            }
        }
        let _ = &self.max_texture_size;
        ready(Ok((
            Device {
                shared: Arc::clone(&shared),
            },
            Queue { shared },
        )))
    }
}

// ---------------------------------------------------------------------------------------------
// Device and queue
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<GlesDeviceShared>,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesDevice")
            .field("key", &self.key())
            .finish()
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for Device {}
impl core::hash::Hash for Device {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl Device {
    #[must_use]
    pub fn key(&self) -> DeviceKey {
        self.shared.key
    }
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.shared.is_lost()
    }
    #[must_use]
    pub fn error_gen(&self) -> u64 {
        self.shared.hub.error_gen()
    }
    #[must_use]
    pub fn features(&self) -> Features {
        self.shared.features
    }
    #[must_use]
    pub fn limits(&self) -> Limits {
        self.shared.limits.clone()
    }
    #[must_use]
    pub fn adapter_info(&self) -> AdapterInfo {
        self.shared.adapter_info.clone()
    }
    #[must_use]
    pub fn has_external_semaphore_fd(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_external_memory_dma_buf(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_image_drm_format_modifier(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_android_hardware_buffer(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_sampler_ycbcr_conversion(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_queue_family_foreign(&self) -> bool {
        false
    }
    #[must_use]
    pub fn instance_api_version(&self) -> u32 {
        0
    }
    #[must_use]
    pub fn try_raw_vk_instance(&self) -> Option<&rune_vk_ffi::Instance> {
        None
    }
    #[must_use]
    pub fn try_raw_physical_device(&self) -> Option<rune_vk_ffi::PhysicalDevice> {
        None
    }
    #[must_use]
    pub fn try_raw_vk_device(&self) -> Option<&rune_vk_ffi::Device> {
        None
    }
    #[must_use]
    pub fn try_graphics_queue_family(&self) -> Option<u32> {
        None
    }
    #[must_use]
    pub fn raw_vk_instance(&self) -> &rune_vk_ffi::Instance {
        panic!("GLES device has no Vulkan instance")
    }
    #[must_use]
    pub fn raw_physical_device(&self) -> rune_vk_ffi::PhysicalDevice {
        panic!("GLES device has no Vulkan physical device")
    }
    #[must_use]
    pub fn raw_vk_device(&self) -> &rune_vk_ffi::Device {
        panic!("GLES device has no Vulkan device")
    }
    #[must_use]
    pub fn graphics_queue_family(&self) -> u32 {
        panic!("GLES device has no Vulkan queue family")
    }

    pub fn push_error_scope(&self, filter: ErrorFilter) -> ErrorScopeGuard {
        self.shared.hub.push_error_scope(filter)
    }
    pub fn on_uncaptured_error(&self, handler: Arc<dyn UncapturedErrorHandler>) {
        self.shared.hub.on_uncaptured_error(handler);
    }
    pub fn set_device_lost_callback(
        &self,
        cb: impl FnOnce(DeviceLostReason, String) + Send + 'static,
    ) {
        self.shared.hub.set_device_lost_callback(Box::new(cb));
    }
    pub fn destroy(&self) {
        // Drop all GL objects through resource drops; mark the hub for deferred loss delivery.
        self.shared.hub.destroy();
    }
    #[must_use]
    pub fn get_internal_counters(&self) -> InternalCounters {
        InternalCounters {
            core: Default::default(),
            hal: Default::default(),
        }
    }
    #[must_use]
    pub fn generate_allocator_report(&self) -> Option<AllocatorReport> {
        None
    }

    pub fn poll(&self, poll_type: PollType) -> Result<PollStatus, PollError> {
        let _ = poll_type;
        self.shared.hub.fire_pending_destroy_on_poll();
        Ok(PollStatus::QueueEmpty)
    }

    #[must_use]
    pub fn create_buffer(&self, desc: &BufferDescriptor<crate::types::Label<'_>>) -> Buffer {
        Buffer::new(Arc::clone(&self.shared), desc)
    }

    #[must_use]
    pub fn create_texture(
        &self,
        desc: &crate::types::TextureDescriptor<crate::types::Label<'_>, &[TextureFormat]>,
    ) -> Texture {
        let hub = Arc::clone(&self.shared.hub);
        if desc.size.width > self.shared.max_texture_size
            || desc.size.height > self.shared.max_texture_size
        {
            self.shared.hub.report_validation(format!(
                "texture size {}x{} exceeds max texture size {}",
                desc.size.width, desc.size.height, self.shared.max_texture_size
            ));
        }
        let inner = create_texture_inner(Arc::clone(&self.shared), desc);
        Texture { inner, hub }
    }

    /// # Safety
    /// Caller guarantees raw_image and drop_callback lifetimes as for the Vulkan backend.
    pub unsafe fn texture_from_vk_image(
        &self,
        _raw_image: rune_vk_ffi::Image,
        desc: &crate::types::TextureDescriptor<crate::types::Label<'_>, &[TextureFormat]>,
        _drop_callback: Option<Box<dyn FnOnce() + Send + Sync>>,
    ) -> Texture {
        self.create_texture(desc)
    }

    /// # Safety
    /// Caller guarantees raw_image and drop_callback lifetimes as for the Vulkan backend.
    pub unsafe fn texture_from_vk_image_with_components(
        &self,
        _raw_image: rune_vk_ffi::Image,
        desc: &crate::types::TextureDescriptor<crate::types::Label<'_>, &[TextureFormat]>,
        _drop_callback: Option<Box<dyn FnOnce() + Send + Sync>>,
        _view_components: rune_vk_ffi::ComponentMapping,
        _initial_layout: rune_vk_ffi::ImageLayout,
    ) -> Texture {
        self.create_texture(desc)
    }

    #[must_use]
    pub fn create_sampler(&self, desc: &SamplerDescriptor<crate::types::Label<'_>>) -> Sampler {
        Sampler::new(Arc::clone(&self.shared), desc)
    }

    #[must_use]
    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        BindGroupLayout::new(desc.entries, Vec::new())
    }

    #[must_use]
    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        let mut entries = Vec::with_capacity(desc.layout.inner.entries.len());
        for layout_entry in &desc.layout.inner.entries {
            let res = desc
                .entries
                .iter()
                .find(|e| e.binding == layout_entry.binding);
            let bound = match res {
                None => None,
                Some(entry) => match &entry.resource {
                    command::BindingResource::Buffer(b) => {
                        if b.buffer.is_valid() {
                            Some(GlesBoundResource::Buffer {
                                buffer: Arc::clone(&b.buffer.inner),
                                offset: b.offset,
                                size: b.size.map(|s| s.get()).unwrap_or(0),
                            })
                        } else {
                            None
                        }
                    }
                    command::BindingResource::Sampler(s) => {
                        (*s.inner.gl.lock().unwrap_or_else(|e| e.into_inner()))
                            .map(GlesBoundResource::Sampler)
                    }
                    command::BindingResource::TextureView(v) => {
                        Some(GlesBoundResource::TextureView((*v).clone()))
                    }
                    command::BindingResource::ExternalTexture(e) => {
                        Some(GlesBoundResource::External(e.params.clone()))
                    }
                    command::BindingResource::BufferArray(_)
                    | command::BindingResource::SamplerArray(_)
                    | command::BindingResource::TextureViewArray(_) => {
                        self.shared.hub.report_validation(
                            "GLES backend does not support binding resource arrays",
                        );
                        None
                    }
                },
            };
            if bound.is_none() {
                self.shared.hub.report_validation(format!(
                    "bind group missing resource for binding {}",
                    layout_entry.binding
                ));
            }
            entries.push(bound);
        }
        BindGroup {
            inner: Arc::new(GlesBindGroupInner { entries }),
        }
    }

    #[must_use]
    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        let mut binding_map: naga::back::glsl::BindingMap = Default::default();
        let mut groups = Vec::with_capacity(desc.bind_group_layouts.len());
        let mut group_infos = Vec::with_capacity(desc.bind_group_layouts.len());
        let (
            mut uniform_slot,
            mut storage_slot,
            mut texture_slot,
            mut sampler_slot,
            mut image_slot,
        ) = (0u8, 0u8, 0u8, 0u8, 0u8);
        for (group_index, group_opt) in desc.bind_group_layouts.iter().enumerate() {
            let Some(group_layout) = group_opt else {
                groups.push(None);
                group_infos.push(None);
                continue;
            };
            let mut infos = Vec::with_capacity(group_layout.inner.entries.len());
            let mut dynamic_index_in_group = 0u32;
            for entry in &group_layout.inner.entries {
                let class = binding_class(entry.ty);
                let (slot, counter) = match class {
                    SlotClass::UniformBuffer => (&mut uniform_slot, 0),
                    SlotClass::StorageBuffer => (&mut storage_slot, 0),
                    SlotClass::Texture => (&mut texture_slot, 0),
                    SlotClass::Sampler => (&mut sampler_slot, 0),
                    SlotClass::StorageImage => (&mut image_slot, 0),
                    SlotClass::ExternalTexture => (&mut texture_slot, 0),
                };
                let _ = counter;
                let assigned = *slot;
                if assigned == u8::MAX {
                    self.shared
                        .hub
                        .report_validation("GLES pipeline layout exceeded binding slot limit");
                } else {
                    *slot = slot.saturating_add(1);
                }
                let dynamic_index = match entry.ty {
                    crate::types::BindingType::Buffer {
                        has_dynamic_offset: true,
                        ..
                    } => {
                        let idx = dynamic_index_in_group;
                        dynamic_index_in_group += 1;
                        Some(idx)
                    }
                    _ => None,
                };
                infos.push(LayoutSlotInfo {
                    binding: entry.binding,
                    class,
                    slot: assigned,
                    dynamic_index,
                });
                binding_map.insert(
                    naga::ResourceBinding {
                        group: group_index as u32,
                        binding: entry.binding,
                    },
                    assigned,
                );
            }
            groups.push(Some((*group_layout).clone()));
            group_infos.push(Some(infos));
        }
        PipelineLayout {
            inner: Arc::new(GlesPipelineLayoutInner {
                groups,
                group_infos,
                layout: LayoutInfo { binding_map },
                immediate_size: desc.immediate_size,
            }),
        }
    }

    #[must_use]
    pub fn create_shader_module(&self, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        match desc.source {
            ShaderSource::Wgsl(src) => {
                if src.starts_with("b3:") {
                    self.shared.hub.report_validation(
                        "GLES backend received a precompiled shader sentinel without WGSL source; enable wgsl-compiler",
                    );
                    ShaderModule {
                        shared: Arc::clone(&self.shared),
                        source: None,
                        module: None,
                        module_info: None,
                        label: desc.label.map(str::to_owned),
                    }
                } else {
                    match naga::front::wgsl::parse_str(src.as_ref()) {
                        Ok(module) => {
                            let mut validator = naga::valid::Validator::new(
                                naga::valid::ValidationFlags::all(),
                                naga::valid::Capabilities::all(),
                            );
                            match validator.validate(&module) {
                                Ok(info) => ShaderModule {
                                    shared: Arc::clone(&self.shared),
                                    source: Some(Arc::from(src.as_ref())),
                                    module: Some(Arc::new(module)),
                                    module_info: Some(Arc::new(info)),
                                    label: desc.label.map(str::to_owned),
                                },
                                Err(err) => {
                                    if gles_log_enabled() {
                                        eprintln!("rune: gles shader validation failed: {err:?}");
                                    }
                                    self.shared.hub.report_validation(format!(
                                        "WGSL validation failed: {err:?}"
                                    ));
                                    ShaderModule {
                                        shared: Arc::clone(&self.shared),
                                        source: None,
                                        module: None,
                                        module_info: None,
                                        label: desc.label.map(str::to_owned),
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            if gles_log_enabled() {
                                eprintln!("rune: gles shader parse failed: {err:?}");
                            }
                            self.shared
                                .hub
                                .report_validation(format!("WGSL parse failed: {err:?}"));
                            ShaderModule {
                                shared: Arc::clone(&self.shared),
                                source: None,
                                module: None,
                                module_info: None,
                                label: desc.label.map(str::to_owned),
                            }
                        }
                    }
                }
            }
            ShaderSource::Dummy(_) => ShaderModule {
                shared: Arc::clone(&self.shared),
                source: None,
                module: None,
                module_info: None,
                label: desc.label.map(str::to_owned),
            },
        }
    }

    #[must_use]
    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let layout = desc
            .layout
            .map(|l| Arc::clone(&l.inner))
            .unwrap_or_else(|| {
                Arc::new(GlesPipelineLayoutInner {
                    groups: Vec::new(),
                    group_infos: Vec::new(),
                    layout: LayoutInfo::default(),
                    immediate_size: 0,
                })
            });
        let Some(vertex_source) = desc.vertex.module.source.as_deref() else {
            self.shared
                .hub
                .report_validation("render pipeline requires a valid vertex shader module");
            return RenderPipeline { inner: None };
        };
        let (Some(vertex_module), Some(vertex_info)) = (
            desc.vertex.module.module.as_deref(),
            desc.vertex.module.module_info.as_deref(),
        ) else {
            self.shared
                .hub
                .report_validation("render pipeline requires a valid vertex shader module");
            return RenderPipeline { inner: None };
        };
        if let Some(fragment) = &desc.fragment {
            for (index, target) in fragment.targets.iter().enumerate() {
                let Some(target) = target else { continue };
                let features = target
                    .format
                    .guaranteed_format_features(self.shared.features);
                if !features
                    .allowed_usages
                    .contains(TextureUsages::RENDER_ATTACHMENT)
                    || resources::map_gl_internal_format(target.format).is_none()
                {
                    self.shared.hub.report_validation(format!(
                        "render pipeline color target {index} format {:?} is not renderable",
                        target.format
                    ));
                    return RenderPipeline { inner: None };
                }
            }
        }
        if let Some(ds) = &desc.depth_stencil {
            let features = ds.format.guaranteed_format_features(self.shared.features);
            if !features
                .allowed_usages
                .contains(TextureUsages::RENDER_ATTACHMENT)
                || resources::map_gl_internal_format(ds.format).is_none()
            {
                self.shared.hub.report_validation(format!(
                    "render pipeline depth-stencil format {:?} is not renderable",
                    ds.format
                ));
                return RenderPipeline { inner: None };
            }
        }
        let mut stages = vec![GlesShaderStage {
            stage: naga::ShaderStage::Vertex,
            source: vertex_source,
            module: vertex_module,
            module_info: vertex_info,
            entry_point: desc.vertex.entry_point,
            source_label: desc.vertex.module.label.as_deref().unwrap_or("vertex"),
            constants: desc.vertex.compilation_options.constants,
        }];
        let fragment = desc.fragment.as_ref().and_then(|f| {
            let src = f.module.source.as_deref()?;
            let module = f.module.module.as_deref()?;
            let info = f.module.module_info.as_deref()?;
            Some(GlesShaderStage {
                stage: naga::ShaderStage::Fragment,
                source: src,
                module,
                module_info: info,
                entry_point: f.entry_point,
                source_label: f.module.label.as_deref().unwrap_or("fragment"),
                constants: f.compilation_options.constants,
            })
        });
        if desc.fragment.is_some() && fragment.is_none() {
            self.shared
                .hub
                .report_validation("render pipeline requires a valid fragment shader module");
            return RenderPipeline { inner: None };
        }
        if let Some(f) = fragment {
            stages.push(f);
        }
        let program = {
            let Ok(gl_lock) = self.shared.lock_gl() else {
                return RenderPipeline { inner: None };
            };
            shader::compile_program(&self.shared, &gl_lock, &layout, &stages)
        };
        let program = match program {
            Ok(p) => p,
            Err(err) => {
                if gles_log_enabled() {
                    eprintln!(
                        "rune: gles render pipeline {:?} failed: {err}",
                        desc.label.unwrap_or("")
                    );
                }
                self.shared
                    .hub
                    .report_internal(format!("GLES render pipeline: {err}"));
                return RenderPipeline { inner: None };
            }
        };
        let layouts = layout.groups.clone();
        let vertex_buffers = desc
            .vertex
            .buffers
            .iter()
            .map(|b| resources::OwnedVertexBufferLayout::from_layout(b.as_ref()))
            .collect();
        let color_targets = desc
            .fragment
            .as_ref()
            .map(|f| f.targets.iter().map(Clone::clone).collect())
            .unwrap_or_default();
        RenderPipeline {
            inner: Some(Arc::new(GlesRenderPipelineInner {
                shared: Arc::clone(&self.shared),
                label: desc.label.unwrap_or("").to_owned(),
                program,
                pipeline_layout: Arc::clone(&layout),
                layouts,
                topology: desc.primitive.topology,
                front_face: desc.primitive.front_face,
                cull_mode: desc.primitive.cull_mode,
                polygon_mode: desc.primitive.polygon_mode,
                strip_index_format: desc.primitive.strip_index_format,
                vertex_buffers,
                color_targets,
                depth_stencil: desc.depth_stencil.clone(),
                alpha_to_coverage: desc.multisample.alpha_to_coverage_enabled,
            })),
        }
    }

    #[must_use]
    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        let layout = desc
            .layout
            .map(|l| Arc::clone(&l.inner))
            .unwrap_or_else(|| {
                Arc::new(GlesPipelineLayoutInner {
                    groups: Vec::new(),
                    group_infos: Vec::new(),
                    layout: LayoutInfo::default(),
                    immediate_size: 0,
                })
            });
        let layouts = layout.groups.clone();
        ComputePipeline {
            inner: Arc::new(resources::GlesComputePipelineInner {
                shared: Arc::clone(&self.shared),
                program: None,
                layouts,
            }),
        }
    }

    #[must_use]
    pub fn create_pipeline_cache(
        &self,
        _desc: &crate::types::PipelineCacheDescriptor<'_>,
    ) -> PipelineCache {
        PipelineCache
    }

    #[must_use]
    pub fn create_query_set(&self, desc: &QuerySetDescriptor<crate::types::Label<'_>>) -> QuerySet {
        QuerySet {
            ty: desc.ty,
            count: desc.count,
        }
    }

    #[must_use]
    pub fn create_external_texture(
        &self,
        desc: &crate::types::ExternalTextureDescriptor<crate::types::Label<'_>>,
        _planes: &[&TextureView],
    ) -> ExternalTexture {
        ExternalTexture::new(desc)
    }

    #[must_use]
    pub fn create_command_encoder(
        &self,
        _desc: &crate::types::CommandEncoderDescriptor<crate::types::Label<'_>>,
    ) -> CommandEncoder {
        CommandEncoder::new(Arc::clone(&self.shared.hub))
    }

    pub unsafe fn start_graphics_debugger_capture(&self) {}
    pub unsafe fn stop_graphics_debugger_capture(&self) {}
}

#[derive(Clone)]
pub struct Queue {
    pub(crate) shared: Arc<GlesDeviceShared>,
}

impl fmt::Debug for Queue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesQueue").finish()
    }
}

impl Queue {
    pub fn write_buffer(&self, buffer: &Buffer, offset: BufferAddress, data: &[u8]) {
        if !buffer.is_valid() {
            return;
        }
        // Large worker writes are split so the UI thread can take the single GL lock between
        // chunks instead of waiting for a multi-megabyte upload to finish.
        const CHUNK: usize = 256 * 1024;
        if data.len() <= CHUNK {
            buffer.inner.write_bytes(offset, data);
            return;
        }
        let mut at = 0usize;
        while at < data.len() {
            let end = (at + CHUNK).min(data.len());
            buffer.inner.write_bytes(offset + at as u64, &data[at..end]);
            at = end;
            if at < data.len() {
                self.shared.throttle_background_upload();
            }
        }
    }

    pub fn write_buffer_with<'a>(
        &'a self,
        buffer: &'a Buffer,
        offset: BufferAddress,
        size: BufferSize,
    ) -> QueueWriteBufferView<'a> {
        QueueWriteBufferView::new(self, buffer, offset, size.get() as usize)
    }

    pub fn write_texture(
        &self,
        texture: TexelCopyTextureInfo<&Texture>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        if texture.texture.inner.gl_texture().is_none() {
            return;
        }
        let view = texture
            .texture
            .create_view(&TextureViewDescriptor::default());
        let inner = &texture.texture.inner;
        let bit = if texture.mip_level < 64 {
            1u64 << texture.mip_level
        } else {
            0
        };
        let level_w = (inner.size.width.max(1) >> texture.mip_level.min(31)).max(1);
        let level_h = (inner.size.height.max(1) >> texture.mip_level.min(31)).max(1);
        let full = texture.origin.x == 0
            && texture.origin.y == 0
            && texture.origin.z == 0
            && size.width >= level_w
            && size.height >= level_h
            && size.depth_or_array_layers >= 1;
        if !full && bit != 0 {
            if let Ok(gl_lock) = self.shared.lock_gl() {
                inner.ensure_levels_initialized(&gl_lock, bit);
            }
        }
        let row_bytes = size
            .width
            .max(1)
            .saturating_mul(texture.texture.inner.format.block_copy_size(None).unwrap_or(4));
        let stride = layout.bytes_per_row.map(|b| b as usize).unwrap_or(row_bytes as usize);
        let height = size.height.max(1);
        // Image workers upload through the shared context. Bound each GL lock hold so the UI
        // thread's present/render can interleave between bands instead of stalling for the
        // whole upload.
        const BAND_BYTES: usize = 128 * 1024;
        let band_rows = if stride == 0 {
            height
        } else {
            ((BAND_BYTES / stride).max(1) as u32).min(height)
        };
        if band_rows >= height || data.len() <= BAND_BYTES {
            let Ok(gl_lock) = self.shared.lock_gl() else {
                return;
            };
            command::upload_texture_rows(
                &self.shared,
                &gl_lock,
                &view,
                texture.mip_level,
                texture.origin,
                size,
                data,
                layout.bytes_per_row,
                layout.rows_per_image,
            );
            drop(gl_lock);
            if full && bit != 0 {
                inner.mark_levels_initialized(bit);
            }
            return;
        }
        let mut y = 0u32;
        while y < height {
            let rows = band_rows.min(height - y);
            let start = y as usize * stride;
            let end = ((y + rows) as usize * stride).min(data.len());
            if start >= end {
                break;
            }
            let Ok(gl_lock) = self.shared.lock_gl() else {
                return;
            };
            command::upload_texture_rows(
                &self.shared,
                &gl_lock,
                &view,
                texture.mip_level,
                crate::types::Origin3d {
                    x: texture.origin.x,
                    y: texture.origin.y.saturating_add(y),
                    z: texture.origin.z,
                },
                Extent3d {
                    width: size.width,
                    height: rows,
                    depth_or_array_layers: size.depth_or_array_layers,
                },
                &data[start..end],
                layout.bytes_per_row,
                layout.rows_per_image,
            );
            drop(gl_lock);
            y += rows;
            if y < height {
                self.shared.throttle_background_upload();
            }
        }
        if full && bit != 0 {
            inner.mark_levels_initialized(bit);
        }
    }

    pub fn submit<I: IntoIterator<Item = CommandBuffer>>(
        &self,
        command_buffers: I,
    ) -> SubmissionIndex {
        for mut cb in command_buffers {
            command::execute_commands(&self.shared, &mut cb.commands);
            for callback in cb.callbacks.drain(..) {
                callback();
            }
        }
        let serial = self.shared.next_submission.fetch_add(1, Ordering::AcqRel) + 1;
        SubmissionIndex::new(serial)
    }

    pub fn present(&self, texture: SurfaceTexture) {
        texture.present();
    }

    pub fn add_vk_wait_semaphore(
        &self,
        _semaphore: rune_vk_ffi::Semaphore,
        _value: Option<u64>,
        _stage_mask: rune_vk_ffi::PipelineStageFlags,
    ) {
    }

    #[must_use]
    pub fn get_timestamp_period(&self) -> f32 {
        1.0
    }

    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        callback();
    }
}

// ---------------------------------------------------------------------------------------------
// Surface
// ---------------------------------------------------------------------------------------------

pub(crate) struct SwapchainTarget {
    pub(crate) shared: Arc<GlesDeviceShared>,
    pub(crate) egl_surface: khronos_egl::Surface,
    pub(crate) texture: Arc<GlesTextureInner>,
    pub(crate) fbo: glow::Framebuffer,
    pub(crate) generation: u64,
    pub(crate) size: (u32, u32),
    pub(crate) swap_interval: i32,
}

// SAFETY: EGLSurface handles are only used while the owning device context mutex is held.
unsafe impl Send for SwapchainTarget {}
unsafe impl Sync for SwapchainTarget {}

impl Drop for SwapchainTarget {
    fn drop(&mut self) {
        let fbo = self.fbo;
        self.shared.with_gl(|gl| unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.delete_framebuffer(fbo);
        });
    }
}

struct SurfaceState {
    config: Option<SurfaceConfiguration>,
    wl_window: Option<WaylandEglWindow>,
    egl_surface: Option<khronos_egl::Surface>,
    target: Option<Arc<SwapchainTarget>>,
    bound_device: Option<Arc<GlesDeviceShared>>,
    generation: u64,
}

pub(crate) struct GlesSurfaceInner {
    pub(crate) display: Arc<GlesDisplay>,
    wl_surface: usize,
    state: Mutex<SurfaceState>,
}

// SAFETY: raw Wayland handles are owned by the host and only used on the UI thread under EGL/GL locks.
unsafe impl Send for GlesSurfaceInner {}
unsafe impl Sync for GlesSurfaceInner {}

impl fmt::Debug for GlesSurfaceInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesSurfaceInner")
            .field("wl_surface", &self.wl_surface)
            .finish()
    }
}

impl GlesSurfaceInner {
    fn display_config(&self, device: &Arc<GlesDeviceShared>) -> Option<SurfaceConfiguration> {
        let _ = device;
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .clone()
    }
}

pub struct Surface<'window> {
    pub(crate) inner: Arc<GlesSurfaceInner>,
    _target: Option<SurfaceTarget<'window>>,
}

impl fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesSurface").finish()
    }
}

impl<'window> Surface<'window> {
    pub(crate) fn new(
        display: Arc<GlesDisplay>,
        wl_surface: usize,
        target: Option<SurfaceTarget<'window>>,
    ) -> Self {
        Self {
            inner: Arc::new(GlesSurfaceInner {
                display,
                wl_surface,
                state: Mutex::new(SurfaceState {
                    config: None,
                    wl_window: None,
                    egl_surface: None,
                    target: None,
                    bound_device: None,
                    generation: 0,
                }),
            }),
            _target: target,
        }
    }

    #[must_use]
    pub fn get_capabilities(&self, _adapter: &Adapter) -> SurfaceCapabilities {
        let display = &self.inner.display;
        let formats = vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8UnormSrgb];
        let color_spaces = SurfaceColorSpaces::SRGB;
        let format_capabilities = formats
            .iter()
            .map(|&format| SurfaceFormatCapabilities {
                format,
                color_spaces,
            })
            .collect();
        let alpha_modes = if display.config_has_alpha {
            vec![
                CompositeAlphaMode::PreMultiplied,
                CompositeAlphaMode::Opaque,
            ]
        } else {
            vec![CompositeAlphaMode::Opaque]
        };
        let present_modes = if display.config_is_window {
            vec![PresentMode::Fifo, PresentMode::Immediate]
        } else {
            vec![PresentMode::Fifo]
        };
        SurfaceCapabilities {
            formats,
            format_capabilities,
            present_modes,
            alpha_modes,
            usages: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        }
    }

    #[must_use]
    pub fn get_default_config(
        &self,
        adapter: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        let caps = self.get_capabilities(adapter);
        let format = *caps.formats.first()?;
        let present_mode = *caps.present_modes.first()?;
        let alpha_mode = *caps.alpha_modes.first()?;
        Some(SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: SurfaceColorSpace::Auto,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        })
    }

    #[must_use]
    pub fn display_hdr_info(&self, _adapter: &Adapter) -> DisplayHdrInfo {
        DisplayHdrInfo::default()
    }

    pub fn configure(&self, device: &Device, config: &SurfaceConfiguration) {
        if device.shared.is_lost() {
            return;
        }
        if resources::map_gl_internal_format(config.format).is_none() {
            device.shared.hub.report_validation(format!(
                "GLES surface format {:?} is not supported",
                config.format
            ));
            return;
        }
        let display = Arc::clone(&self.inner.display);
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let wl_window = match state.wl_window.as_ref() {
            Some(window) => {
                window.resize(config.width, config.height);
                None
            }
            None => {
                // SAFETY: wl_surface was supplied by the host and outlives the surface wrapper.
                match WaylandEglWindow::create(
                    self.inner.wl_surface as *mut std::ffi::c_void,
                    config.width,
                    config.height,
                ) {
                    Ok(window) => Some(window),
                    Err(err) => {
                        device
                            .shared
                            .hub
                            .report_internal(format!("GLES surface window: {err}"));
                        return;
                    }
                }
            }
        };
        if let Some(window) = wl_window {
            match display.create_window_surface(window.raw()) {
                Ok(surface) => {
                    state.wl_window = Some(window);
                    state.egl_surface = Some(surface);
                }
                Err(err) => {
                    device.shared.hub.report_internal(err);
                    return;
                }
            }
        } else if state.egl_surface.is_none() {
            let Some(window) = state.wl_window.as_ref() else {
                device
                    .shared
                    .hub
                    .report_internal("GLES surface has no Wayland window");
                return;
            };
            match display.create_window_surface(window.raw()) {
                Ok(surface) => state.egl_surface = Some(surface),
                Err(err) => {
                    device.shared.hub.report_internal(err);
                    return;
                }
            }
        }
        let Some(egl_surface) = state.egl_surface else {
            device
                .shared
                .hub
                .report_internal("GLES surface has no EGL surface");
            return;
        };
        let swap_interval = if config.present_mode == PresentMode::Immediate {
            0
        } else {
            1
        };
        if let Ok(gl_lock) = device.shared.lock_gl() {
            let _ = gl_lock.set_surface(Some(egl_surface));
            let _ = display.egl.swap_interval(display.display, swap_interval);
            let _ = gl_lock.set_surface(None);
        }
        // Rendering targets an internal texture (matching wgpu-hal GLES) so Naga's Y-flipped
        // clip space maps WebGPU row 0 to GL row 0. Present blits it flipped into the EGL
        // window, and sRGB configs get hardware encoding into the texture attachment.
        state.target.take();
        let dims = (config.width.max(1), config.height.max(1));
        let texture = create_texture_inner(
            Arc::clone(&device.shared),
            &crate::types::TextureDescriptor {
                label: Some("swapchain"),
                size: Extent3d {
                    width: dims.0,
                    height: dims.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: config.format,
                usage: config.usage | TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &config.view_formats,
            },
        );
        let Some(tex) = texture.gl_texture() else {
            device
                .shared
                .hub
                .report_internal("GLES swapchain texture creation failed");
            return;
        };
        let fbo = {
            let Ok(gl_lock) = device.shared.lock_gl() else {
                device
                    .shared
                    .hub
                    .report_internal("GLES swapchain framebuffer lock failed");
                return;
            };
            let gl = &*gl_lock;
            let Ok(fbo) = (unsafe { gl.create_framebuffer() }) else {
                device
                    .shared
                    .hub
                    .report_oom("GLES create_framebuffer failed");
                return;
            };
            unsafe {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(tex),
                    0,
                );
                gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            }
            let status = unsafe { gl.check_framebuffer_status(glow::FRAMEBUFFER) };
            unsafe {
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                if status != glow::FRAMEBUFFER_COMPLETE {
                    gl.delete_framebuffer(fbo);
                }
            }
            if status != glow::FRAMEBUFFER_COMPLETE {
                device.shared.hub.report_internal(format!(
                    "GLES swapchain framebuffer incomplete: 0x{status:x}"
                ));
                return;
            }
            fbo
        };
        let generation = state.generation.wrapping_add(1);
        state.target = Some(Arc::new(SwapchainTarget {
            shared: Arc::clone(&device.shared),
            egl_surface,
            texture,
            fbo,
            generation,
            size: dims,
            swap_interval,
        }));
        state.config = Some(config.clone());
        state.bound_device = Some(Arc::clone(&device.shared));
        state.generation = generation;
    }

    pub fn unconfigure(&self) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.target.take();
        state.config = None;
        let bound = state.bound_device.take();
        if let Some(device) = bound {
            if let Ok(gl_lock) = device.lock_gl() {
                let _ = gl_lock.set_surface(None);
            }
        }
        if let Some(egl_surface) = state.egl_surface.take() {
            let _ = self
                .inner
                .display
                .egl
                .destroy_surface(self.inner.display.display, egl_surface);
        }
        state.wl_window.take();
        state.generation = state.generation.wrapping_add(1);
    }

    #[must_use]
    pub fn presents_rects(&self) -> bool {
        false
    }
    pub fn set_present_rects(&self, _rects: &[[i32; 4]]) {}
    #[must_use]
    pub const fn take_present_uncommitted(&self) -> bool {
        false
    }
    pub fn set_next_acquire_timeout(&self, _timeout: Option<std::time::Duration>) -> bool {
        false
    }

    #[must_use]
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(_config) = state.config.clone() else {
            return CurrentSurfaceTexture::Validation;
        };
        let Some(device) = state.bound_device.clone() else {
            return CurrentSurfaceTexture::Validation;
        };
        let Some(frame) = state.target.clone() else {
            return CurrentSurfaceTexture::Lost;
        };
        drop(state);
        let hub = Arc::clone(&device.hub);
        let inner = Arc::clone(&frame.texture);
        let texture = Texture {
            inner,
            hub: Arc::clone(&hub),
        };
        CurrentSurfaceTexture::Success(SurfaceTexture {
            texture,
            suboptimal: false,
            frame,
            device,
            hub,
        })
    }
}

impl Drop for Surface<'_> {
    fn drop(&mut self) {
        self.unconfigure();
    }
}

pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

pub struct SurfaceTexture {
    pub texture: Texture,
    pub suboptimal: bool,
    frame: Arc<SwapchainTarget>,
    device: Arc<GlesDeviceShared>,
    hub: Arc<ErrorHub>,
}

impl fmt::Debug for SurfaceTexture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesSurfaceTexture")
            .field("suboptimal", &self.suboptimal)
            .finish()
    }
}
impl PartialEq for SurfaceTexture {
    fn eq(&self, other: &Self) -> bool {
        self.texture == other.texture && self.suboptimal == other.suboptimal
    }
}
impl Eq for SurfaceTexture {}

impl SurfaceTexture {
    pub fn present(self) {
        let _ = &self.hub;
        let profile = &self.device.profile;
        let present_start = profile.enabled().then(std::time::Instant::now);
        let Ok(gl_lock) = self
            .device
            .lock_gl_with_surface(Some(self.frame.egl_surface))
        else {
            return;
        };
        let lock_acquired = profile.enabled().then(std::time::Instant::now);
        if let (Some(start), Some(lock)) = (present_start, lock_acquired) {
            profile.add(
                &profile.lock_wait_ns,
                lock.saturating_duration_since(start).as_nanos() as u64,
            );
        }
        let blit_start = profile.enabled().then(std::time::Instant::now);
        let display = &self.device.context.display;
        let gl: &glow::Context = &gl_lock;
        let (w, h) = (
            self.frame.size.0.max(1) as i32,
            self.frame.size.1.max(1) as i32,
        );
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.frame.fbo));
            gl.read_buffer(glow::COLOR_ATTACHMENT0);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
            gl.disable(glow::SCISSOR_TEST);
            gl.color_mask(true, true, true, true);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            if display.has_srgb {
                gl.disable(glow::FRAMEBUFFER_SRGB);
            }
            // Tell tile-based GPUs (Mali-G51) that we are overwriting the entire default
            // framebuffer so they skip loading the previous frame's tiles from DRAM.
            gl.invalidate_framebuffer(
                glow::DRAW_FRAMEBUFFER,
                &[glow::COLOR, glow::DEPTH, glow::STENCIL],
            );
            // The swapchain texture stores WebGPU row 0 at GL row 0 (fragment output Y was
            // flipped by Naga). Blit with reversed Y so the window renders upright.
            gl.blit_framebuffer(
                0,
                h,
                w,
                0,
                0,
                0,
                w,
                h,
                glow::COLOR_BUFFER_BIT,
                glow::NEAREST,
            );
            // Opt-in 640x360 frame capture (no-op when RUNE_GLES_CAPTURE_PORT is unset).
            capture::maybe_capture_frame(gl, self.frame.fbo, w, h);
            // Discard transient swapchain FBO tiles after present so Mali skips writing them back.
            gl.invalidate_framebuffer(glow::READ_FRAMEBUFFER, &[glow::COLOR_ATTACHMENT0]);
            if display.has_srgb {
                gl.enable(glow::FRAMEBUFFER_SRGB);
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        let swap_start = profile.enabled().then(std::time::Instant::now);
        if let (Some(blit), Some(swap)) = (blit_start, swap_start) {
            profile.add(
                &profile.present_blit_ns,
                swap.saturating_duration_since(blit).as_nanos() as u64,
            );
        }
        let _ = display
            .egl
            .swap_buffers(display.display, self.frame.egl_surface);
        if profile.enabled() {
            let now = std::time::Instant::now();
            if let (Some(start), Some(swap)) = (present_start, swap_start) {
                let swap_ns = now.saturating_duration_since(swap).as_nanos() as u64;
                let total_ns = now.saturating_duration_since(start).as_nanos() as u64;
                profile.add(&profile.swap_ns, swap_ns);
                profile.add(&profile.present_cpu_ns, total_ns.saturating_sub(swap_ns));
            }
        }
        // `gl_lock` drops right here and calls `unmake_current()` once (no redundant pbuffer bind).
        drop(gl_lock);
        profile.end_frame(self.frame.size, self.frame.swap_interval);
    }
}

// ---------------------------------------------------------------------------------------------
// Facade exports mirroring the other direct backends
// ---------------------------------------------------------------------------------------------

pub mod exports {
    pub use raw_window_handle as rwh;

    pub type TextureDescriptor<'a> =
        crate::types::TextureDescriptor<crate::types::Label<'a>, &'a [crate::types::TextureFormat]>;
    pub type ExternalTextureDescriptor<'a> =
        crate::types::ExternalTextureDescriptor<crate::types::Label<'a>>;
    pub type CommandEncoderDescriptor<'a> =
        crate::types::CommandEncoderDescriptor<crate::types::Label<'a>>;

    pub use super::command::{
        BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindingResource,
        BufferBinding, CommandBuffer, CommandEncoder, ComputePass, ComputePassDescriptor,
        ComputePassTimestampWrites, ComputePipelineDescriptor, FragmentState,
        PipelineLayoutDescriptor, RenderPass, RenderPassColorAttachment,
        RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPassTimestampWrites,
        RenderPipelineDescriptor, VertexState,
    };
    pub use super::resources::{
        BindGroup, BindGroupLayout, Buffer, BufferSlice, BufferView, BufferViewMut,
        ComputePipeline, ExternalTexture, PipelineCache, PipelineLayout, QuerySet,
        QueueWriteBufferView, RenderPipeline, Sampler, ShaderModule, Texture, TextureView,
    };
    pub use super::{
        Adapter, CurrentSurfaceTexture, Device, Instance, Queue, Surface, SurfaceTexture,
    };
    pub use crate::error_hub::{ErrorScopeGuard, UncapturedErrorHandler};

    pub mod util {
        use super::{Buffer, Device};
        use crate::types::{BufferDescriptor, BufferUsages, Label};

        #[derive(Clone, Debug)]
        pub struct BufferInitDescriptor<'a> {
            pub label: Label<'a>,
            pub contents: &'a [u8],
            pub usage: BufferUsages,
        }

        pub trait DeviceExt {
            fn create_buffer_init(&self, descriptor: &BufferInitDescriptor<'_>) -> Buffer;
        }

        impl DeviceExt for Device {
            fn create_buffer_init(&self, descriptor: &BufferInitDescriptor<'_>) -> Buffer {
                let len = descriptor.contents.len() as u64;
                let padded = (len + 3) & !3;
                let buffer = self.create_buffer(&BufferDescriptor {
                    label: descriptor.label,
                    size: padded,
                    usage: descriptor.usage,
                    mapped_at_creation: true,
                });
                if !buffer.is_valid() {
                    return buffer;
                }
                if padded > 0 {
                    if let Ok(mut view) = buffer.slice(..padded).get_mapped_range_mut() {
                        view[..descriptor.contents.len()].copy_from_slice(descriptor.contents);
                        view[descriptor.contents.len()..].fill(0);
                    }
                }
                buffer.unmap();
                buffer
            }
        }
    }
}
