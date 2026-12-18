//! Concrete resource handles for Rune's direct GLES backend.

use core::fmt;
use core::ops::{Bound, Deref, DerefMut, Range, RangeBounds};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use glow::HasContext as _;

use crate::error_hub::ErrorHub;
use crate::types::{
    AddressMode, BindGroupLayoutEntry, BindingType, BufferAddress, BufferAsyncError,
    BufferBindingType, BufferDescriptor, BufferSize, BufferUsages, ColorTargetState,
    CompareFunction, CompilationInfo, DepthStencilState, Extent3d, ExternalTextureDescriptor,
    ExternalTextureParams, Face, FilterMode, FrontFace, IndexFormat, Label, MapMode, MapRangeError,
    MipmapFilterMode, PolygonMode, PrimitiveTopology, QueryType, SamplerBorderColor,
    SamplerDescriptor, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, TextureViewDimension, VertexAttribute, VertexBufferLayout,
    VertexStepMode,
};

use super::command::{BindingResource, BufferBinding};
use super::shader::GlesProgramInner;

#[derive(Clone, Default)]
pub(crate) struct LayoutInfo {
    pub(crate) binding_map: naga::back::glsl::BindingMap,
}

#[derive(Clone, Copy)]
pub(crate) struct LayoutSlotInfo {
    pub(crate) binding: u32,
    pub(crate) class: SlotClass,
    pub(crate) slot: u8,
    pub(crate) dynamic_index: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct GlesShaderStage<'a> {
    pub(crate) stage: naga::ShaderStage,
    pub(crate) source: &'a str,
    pub(crate) module: &'a naga::Module,
    pub(crate) module_info: &'a naga::valid::ModuleInfo,
    pub(crate) entry_point: Option<&'a str>,
    pub(crate) source_label: &'a str,
    pub(crate) constants: &'a [(&'a str, f64)],
}

pub(crate) fn resolve_bounds<S: RangeBounds<BufferAddress>>(bounds: S, total: u64) -> Range<u64> {
    let start = match bounds.start_bound() {
        Bound::Included(&s) => s.min(total),
        Bound::Excluded(&s) => s.saturating_add(1).min(total),
        Bound::Unbounded => 0,
    };
    let end = match bounds.end_bound() {
        Bound::Included(&e) => e.saturating_add(1).min(total),
        Bound::Excluded(&e) => e.min(total),
        Bound::Unbounded => total,
    };
    start..end.max(start)
}

// ---------------------------------------------------------------------------------------------
// Device caches
// ---------------------------------------------------------------------------------------------

pub(crate) struct PooledFbo {
    pub(crate) fbo: glow::Framebuffer,
    pub(crate) signature: Option<u64>,
}

/// Reusable GL framebuffer names. All GL access is serialized by the device lock.
pub(crate) struct GlesPool {
    pub(crate) fbos: Mutex<Vec<PooledFbo>>,
}

impl GlesPool {
    pub(crate) fn new() -> Self {
        Self {
            fbos: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn clear_gl(&self, gl: &glow::Context) {
        let entries = std::mem::take(&mut *self.fbos.lock().unwrap_or_else(|e| e.into_inner()));
        for entry in entries {
            unsafe { gl.delete_framebuffer(entry.fbo) };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TextureAliasKey {
    pub(crate) format: TextureFormat,
    pub(crate) base_mip: u32,
    pub(crate) mip_count: u32,
}

pub(crate) struct TextureAlias {
    pub(crate) texture: glow::NativeTexture,
    pub(crate) generation: u64,
    pub(crate) level_count: u32,
}

// ---------------------------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------------------------

pub(crate) struct GlesBufferInner {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) gl: Mutex<Option<glow::NativeBuffer>>,
    pub(crate) data: Mutex<Vec<u8>>,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsages,
    pub(crate) destroyed: AtomicBool,
    pub(crate) label: String,
}

impl GlesBufferInner {
    pub(crate) fn new(
        shared: Arc<super::GlesDeviceShared>,
        desc: &BufferDescriptor<Label<'_>>,
    ) -> Arc<Self> {
        let gl_name = {
            let lock = shared.lock_gl();
            match lock {
                Ok(gl) => {
                    let buf = unsafe { gl.create_buffer() };
                    match buf {
                        Ok(buf) => {
                            unsafe {
                                gl.bind_buffer(glow::ARRAY_BUFFER, Some(buf));
                                gl.buffer_data_size(
                                    glow::ARRAY_BUFFER,
                                    desc.size as i32,
                                    glow::DYNAMIC_DRAW,
                                );
                                // WebGPU buffers are zero-initialized; glBufferData with only a
                                // size leaves the GLES contents undefined.
                                let mut offset = 0usize;
                                let size = desc.size as usize;
                                while offset < size {
                                    let n = (size - offset).min(ZERO_BLOCK.len());
                                    gl.buffer_sub_data_u8_slice(
                                        glow::ARRAY_BUFFER,
                                        offset as i32,
                                        &ZERO_BLOCK[..n],
                                    );
                                    offset += n;
                                }
                                gl.bind_buffer(glow::ARRAY_BUFFER, None);
                            }
                            Some(buf)
                        }
                        Err(err) => {
                            shared
                                .hub
                                .report_oom(format!("GLES create_buffer failed: {err}"));
                            None
                        }
                    }
                }
                Err(err) => {
                    shared.hub.report_internal(err.to_string());
                    None
                }
            }
        };
        let size = usize::try_from(desc.size).unwrap_or(0);
        Arc::new(Self {
            shared,
            gl: Mutex::new(gl_name),
            data: Mutex::new(vec![0u8; size]),
            size: desc.size,
            usage: desc.usage,
            destroyed: AtomicBool::new(false),
            label: desc.label.unwrap_or("buffer").to_owned(),
        })
    }

    pub(crate) fn gl_buffer(&self) -> Option<glow::NativeBuffer> {
        *self.gl.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn upload_all(&self) {
        const CHUNK: usize = 256 * 1024;
        let Some(buf) = self.gl_buffer() else { return };
        let total = self.data.lock().unwrap_or_else(|e| e.into_inner()).len();
        if total == 0 {
            return;
        }
        let mut chunk = vec![0u8; total.min(CHUNK)];
        let mut at = 0usize;
        while at < total {
            let n = (total - at).min(CHUNK);
            {
                let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
                chunk[..n].copy_from_slice(&data[at..at + n]);
            }
            let Ok(gl) = self.shared.lock_gl() else {
                return;
            };
            unsafe {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(buf));
                gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, at as i32, &chunk[..n]);
                gl.bind_buffer(glow::ARRAY_BUFFER, None);
            }
            at += n;
            if at < total {
                std::thread::yield_now();
            }
        }
    }

    pub(crate) fn upload_range(&self, offset: u64, bytes: &[u8]) {
        let Some(buf) = self.gl_buffer() else { return };
        let Ok(gl) = self.shared.lock_gl() else {
            return;
        };
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buf));
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, offset as i32, bytes);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
    }

    fn update_shadow(&self, offset: u64, bytes: &[u8]) -> usize {
        let mut data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let start = offset as usize;
        if start >= data.len() {
            return 0;
        }
        let n = bytes.len().min(data.len() - start);
        data[start..start + n].copy_from_slice(&bytes[..n]);
        n
    }

    pub(crate) fn write_bytes(&self, offset: u64, bytes: &[u8]) {
        const CHUNK: usize = 256 * 1024;
        let n = self.update_shadow(offset, bytes);
        if n == 0 {
            return;
        }
        let mut at = 0usize;
        while at < n {
            let end = (at + CHUNK).min(n);
            self.upload_range(offset + at as u64, &bytes[at..end]);
            at = end;
            if at < n {
                std::thread::yield_now();
            }
        }
    }

    /// Writes into the shadow and uploads through an already-locked, current GL context.
    /// Used while executing commands that hold the device GL lock.
    pub(crate) fn write_bytes_current(&self, gl: &glow::Context, offset: u64, bytes: &[u8]) {
        let n = self.update_shadow(offset, bytes);
        if n == 0 {
            return;
        }
        let Some(buf) = self.gl_buffer() else { return };
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buf));
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, offset as i32, &bytes[..n]);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
    }

    pub(crate) fn read_bytes(&self, offset: u64, size: u64) -> Vec<u8> {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let start = (offset as usize).min(data.len());
        let end = start.saturating_add(size as usize).min(data.len());
        data[start..end].to_vec()
    }

    pub(crate) fn destroy_gl(&self) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(buf) = self.gl.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.shared.with_gl(|gl| unsafe { gl.delete_buffer(buf) });
        }
    }
}

impl Drop for GlesBufferInner {
    fn drop(&mut self) {
        self.destroy_gl();
    }
}

#[derive(Clone)]
pub struct Buffer {
    pub(crate) inner: Arc<GlesBufferInner>,
    pub(crate) hub: Arc<ErrorHub>,
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesBuffer")
            .field("size", &self.inner.size)
            .field("usage", &self.inner.usage)
            .finish()
    }
}

impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for Buffer {}

impl Buffer {
    pub(crate) fn new(
        shared: Arc<super::GlesDeviceShared>,
        desc: &BufferDescriptor<Label<'_>>,
    ) -> Self {
        let hub = Arc::clone(&shared.hub);
        if desc.usage.is_empty() {
            hub.report_validation("buffer usage must not be empty");
            return Self::invalid(Arc::clone(&shared), desc.size, desc.usage, &hub);
        }
        if desc
            .usage
            .contains(BufferUsages::MAP_READ | BufferUsages::MAP_WRITE)
        {
            hub.report_validation("buffer usage must not combine MAP_READ and MAP_WRITE");
            return Self::invalid(Arc::clone(&shared), desc.size, desc.usage, &hub);
        }
        if desc.size > shared.limits.max_buffer_size {
            hub.report_oom(format!("buffer size {} exceeds max_buffer_size", desc.size));
            return Self::invalid(Arc::clone(&shared), desc.size, desc.usage, &hub);
        }
        let inner = GlesBufferInner::new(shared, desc);
        if inner.gl_buffer().is_none() {
            return Self { inner, hub };
        }
        Self { inner, hub }
    }

    fn invalid(
        shared: Arc<super::GlesDeviceShared>,
        size: u64,
        usage: BufferUsages,
        hub: &Arc<ErrorHub>,
    ) -> Self {
        Self {
            inner: Arc::new(GlesBufferInner {
                shared,
                gl: Mutex::new(None),
                data: Mutex::new(Vec::new()),
                size,
                usage,
                destroyed: AtomicBool::new(true),
                label: "invalid".to_owned(),
            }),
            hub: Arc::clone(hub),
        }
    }

    #[must_use]
    pub fn size(&self) -> BufferAddress {
        self.inner.size
    }
    #[must_use]
    pub fn usage(&self) -> BufferUsages {
        self.inner.usage
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.inner.gl_buffer().is_some() && !self.inner.destroyed.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn slice<S: RangeBounds<BufferAddress>>(&self, bounds: S) -> BufferSlice<'_> {
        let range = resolve_bounds(bounds, self.inner.size);
        BufferSlice {
            buffer: self,
            offset: range.start,
            size: range.end.saturating_sub(range.start),
        }
    }

    #[must_use]
    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        BindingResource::Buffer(self.as_entire_buffer_binding())
    }

    #[must_use]
    pub fn as_entire_buffer_binding(&self) -> BufferBinding<'_> {
        BufferBinding {
            buffer: self,
            offset: 0,
            size: BufferSize::new(self.inner.size),
        }
    }

    pub fn map_async<S: RangeBounds<BufferAddress>>(
        &self,
        mode: MapMode,
        bounds: S,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + Send + Sync + 'static,
    ) {
        let _ = (mode, bounds);
        if !self.is_valid() {
            callback(Err(BufferAsyncError));
            return;
        }
        callback(Ok(()));
    }

    pub fn get_mapped_range<S: RangeBounds<BufferAddress>>(
        &self,
        bounds: S,
    ) -> Result<BufferView, MapRangeError> {
        let range = resolve_bounds(bounds, self.inner.size);
        let bytes = self.inner.read_bytes(range.start, range.end - range.start);
        Ok(BufferView { bytes })
    }

    pub fn get_mapped_range_mut<S: RangeBounds<BufferAddress>>(
        &self,
        bounds: S,
    ) -> Result<BufferViewMut, MapRangeError> {
        let range = resolve_bounds(bounds, self.inner.size);
        let bytes = self.inner.read_bytes(range.start, range.end - range.start);
        Ok(BufferViewMut {
            inner: Arc::clone(&self.inner),
            offset: range.start,
            bytes,
        })
    }

    pub fn unmap(&self) {
        self.inner.upload_all();
    }

    pub fn destroy(&self) {
        self.inner.destroy_gl();
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BufferSlice<'a> {
    pub(crate) buffer: &'a Buffer,
    pub(crate) offset: BufferAddress,
    pub(crate) size: BufferAddress,
}

impl<'a> BufferSlice<'a> {
    #[inline]
    #[must_use]
    pub fn buffer(&self) -> &'a Buffer {
        self.buffer
    }
    #[inline]
    #[must_use]
    pub fn offset(&self) -> BufferAddress {
        self.offset
    }
    #[inline]
    #[must_use]
    pub fn size(&self) -> BufferAddress {
        self.size
    }

    pub fn map_async(
        &self,
        mode: MapMode,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + Send + Sync + 'static,
    ) {
        let _ = mode;
        if !self.buffer.is_valid() {
            callback(Err(BufferAsyncError));
            return;
        }
        callback(Ok(()));
    }

    pub fn get_mapped_range(&self) -> Result<BufferView, MapRangeError> {
        Ok(BufferView {
            bytes: self.buffer.inner.read_bytes(self.offset, self.size),
        })
    }

    pub fn get_mapped_range_mut(&self) -> Result<BufferViewMut, MapRangeError> {
        Ok(BufferViewMut {
            inner: Arc::clone(&self.buffer.inner),
            offset: self.offset,
            bytes: self.buffer.inner.read_bytes(self.offset, self.size),
        })
    }
}

#[derive(Debug)]
pub struct BufferView {
    bytes: Vec<u8>,
}

impl Deref for BufferView {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct BufferViewMut {
    inner: Arc<GlesBufferInner>,
    offset: u64,
    bytes: Vec<u8>,
}

impl fmt::Debug for BufferViewMut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesBufferViewMut")
            .field("offset", &self.offset)
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl BufferViewMut {
    #[inline]
    pub fn slice<I: core::slice::SliceIndex<[u8], Output = [u8]>>(
        &mut self,
        bounds: I,
    ) -> crate::types::WriteOnly<'_, [u8]> {
        crate::types::WriteOnly::new(&mut self.bytes[bounds])
    }
}

impl Deref for BufferViewMut {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl DerefMut for BufferViewMut {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for BufferViewMut {
    fn drop(&mut self) {
        if self.inner.destroyed.load(Ordering::Acquire) {
            return;
        }
        self.inner.write_bytes(self.offset, &self.bytes);
    }
}

pub struct QueueWriteBufferView<'a> {
    queue: &'a super::Queue,
    buffer: &'a Buffer,
    offset: BufferAddress,
    bytes: Vec<u8>,
}

impl<'a> QueueWriteBufferView<'a> {
    pub(crate) fn new(
        queue: &'a super::Queue,
        buffer: &'a Buffer,
        offset: BufferAddress,
        len: usize,
    ) -> Self {
        Self {
            queue,
            buffer,
            offset,
            bytes: vec![0u8; len],
        }
    }
}

impl Deref for QueueWriteBufferView<'_> {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl DerefMut for QueueWriteBufferView<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for QueueWriteBufferView<'_> {
    fn drop(&mut self) {
        self.queue
            .write_buffer(self.buffer, self.offset, &self.bytes);
    }
}

// ---------------------------------------------------------------------------------------------
// Texture and sampler
// ---------------------------------------------------------------------------------------------

pub(crate) struct GlesTextureInner {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) kind: Mutex<Option<glow::NativeTexture>>,
    pub(crate) size: Extent3d,
    pub(crate) mip_level_count: u32,
    pub(crate) sample_count: u32,
    pub(crate) dimension: TextureDimension,
    pub(crate) format: TextureFormat,
    pub(crate) usage: TextureUsages,
    pub(crate) view_formats: Vec<TextureFormat>,
    pub(crate) is_srgb: bool,
    pub(crate) aliases: Mutex<HashMap<TextureAliasKey, TextureAlias>>,
    pub(crate) content_generation: AtomicU64,
    pub(crate) initialized_levels: AtomicU64,
    /// Packed `(TEXTURE_BASE_LEVEL, TEXTURE_MAX_LEVEL)` last written for sampled binds, or
    /// `u64::MAX` when the GL texture still has its creation defaults.
    pub(crate) sampled_levels: AtomicU64,
}

impl GlesTextureInner {
    pub(crate) fn gl_texture(&self) -> Option<glow::NativeTexture> {
        *self.kind.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn generation(&self) -> u64 {
        self.content_generation.load(Ordering::Acquire)
    }

    pub(crate) fn touch(&self) -> u64 {
        self.content_generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub(crate) fn levels_mask(&self) -> u64 {
        let levels = self.mip_level_count.min(64);
        if levels >= 64 {
            u64::MAX
        } else {
            (1u64 << levels) - 1
        }
    }

    pub(crate) fn mark_levels_initialized(&self, mask: u64) {
        if mask != 0 {
            self.initialized_levels.fetch_or(mask, Ordering::AcqRel);
        }
    }

    /// Ensures the selected mip levels have defined contents (zero initially, or whatever a
    /// full upload/render wrote). Clears only missing levels, using a pooled FBO and restoring
    /// the caller framebuffer bindings; returns true when GL state was touched.
    pub(crate) fn ensure_levels_initialized(
        &self,
        gl: &glow::Context,
        mask: u64,
    ) -> bool {
        let need = mask & !self.initialized_levels.load(Ordering::Acquire);
        if need == 0 {
            return false;
        }
        let Some(tex) = self.gl_texture() else {
            return false;
        };
        let Some((_internal, gl_fmt, gl_ty)) = map_gl_internal_format(self.format) else {
            return false;
        };
        clear_texture_levels(
            &self.shared,
            gl,
            tex,
            self.size.width.max(1),
            self.size.height.max(1),
            self.mip_level_count,
            self.format,
            gl_fmt,
            gl_ty,
            need,
        );
        self.initialized_levels.fetch_or(need, Ordering::AcqRel);
        true
    }

    pub(crate) fn destroy_gl(&self) {
        let aliases: Vec<glow::NativeTexture> =
            std::mem::take(&mut *self.aliases.lock().unwrap_or_else(|e| e.into_inner()))
                .into_values()
                .map(|alias| alias.texture)
                .collect();
        let kind = self.kind.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(tex) = kind {
            self.shared.with_gl(|gl| unsafe {
                for alias in aliases {
                    gl.delete_texture(alias);
                }
                gl.delete_texture(tex);
            });
        }
    }
}

impl Drop for GlesTextureInner {
    fn drop(&mut self) {
        self.destroy_gl();
    }
}

#[derive(Clone)]
pub struct Texture {
    pub(crate) inner: Arc<GlesTextureInner>,
    pub(crate) hub: Arc<ErrorHub>,
}

impl fmt::Debug for Texture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesTexture")
            .field("format", &self.inner.format)
            .field("size", &self.inner.size)
            .finish()
    }
}

impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for Texture {}

impl Texture {
    #[must_use]
    pub fn size(&self) -> Extent3d {
        self.inner.size
    }
    #[must_use]
    pub fn width(&self) -> u32 {
        self.inner.size.width
    }
    #[must_use]
    pub fn height(&self) -> u32 {
        self.inner.size.height
    }
    #[must_use]
    pub fn depth_or_array_layers(&self) -> u32 {
        self.inner.size.depth_or_array_layers
    }
    #[must_use]
    pub fn mip_level_count(&self) -> u32 {
        self.inner.mip_level_count
    }
    #[must_use]
    pub fn sample_count(&self) -> u32 {
        self.inner.sample_count
    }
    #[must_use]
    pub fn dimension(&self) -> TextureDimension {
        self.inner.dimension
    }
    #[must_use]
    pub fn format(&self) -> TextureFormat {
        self.inner.format
    }
    #[must_use]
    pub fn usage(&self) -> TextureUsages {
        self.inner.usage
    }

    #[must_use]
    pub fn as_image_copy(&self) -> crate::types::TexelCopyTextureInfo<&Self> {
        crate::types::TexelCopyTextureInfo {
            texture: self,
            mip_level: 0,
            origin: crate::types::Origin3d::ZERO,
            aspect: crate::types::TextureAspect::All,
        }
    }

    #[must_use]
    pub fn create_view(&self, desc: &TextureViewDescriptor<Label<'_>>) -> TextureView {
        let format = desc.format.unwrap_or(self.inner.format);
        let base = desc
            .base_mip_level
            .min(self.inner.mip_level_count.saturating_sub(1));
        let count = desc
            .mip_level_count
            .unwrap_or(self.inner.mip_level_count.saturating_sub(base))
            .max(1);
        TextureView {
            texture: self.clone(),
            format,
            dimension: desc.dimension,
            base_mip_level: base,
            mip_level_count: count,
            base_array_layer: desc.base_array_layer,
            array_layer_count: desc.array_layer_count,
        }
    }

    pub fn destroy(&self) {
        self.inner.destroy_gl();
    }
}

#[derive(Clone)]
pub struct TextureView {
    pub(crate) texture: Texture,
    pub(crate) format: TextureFormat,
    pub(crate) dimension: Option<TextureViewDimension>,
    pub(crate) base_mip_level: u32,
    pub(crate) mip_level_count: u32,
    pub(crate) base_array_layer: u32,
    pub(crate) array_layer_count: Option<u32>,
}

impl fmt::Debug for TextureView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesTextureView")
            .field("format", &self.format)
            .finish()
    }
}

impl TextureView {
    /// Pixel dimensions of the mip level this view renders at (2D/array levels all share it).
    pub(crate) fn target_size(&self) -> (u32, u32) {
        let shift = self.base_mip_level.min(31);
        let w = (self.texture.width() >> shift).max(1);
        let h = (self.texture.height() >> shift).max(1);
        (w, h)
    }

    pub(crate) fn mip_size(&self, level: u32) -> (u32, u32) {
        let shift = (self.base_mip_level.saturating_add(level)).min(31);
        let w = (self.texture.width() >> shift).max(1);
        let h = (self.texture.height() >> shift).max(1);
        (w, h)
    }
}

impl PartialEq for TextureView {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.texture.inner, &other.texture.inner)
            && self.format == other.format
            && self.base_mip_level == other.base_mip_level
            && self.base_array_layer == other.base_array_layer
    }
}
impl Eq for TextureView {}

impl TextureView {
    #[inline]
    #[must_use]
    pub fn texture(&self) -> &Texture {
        &self.texture
    }
}

pub(crate) struct GlesSamplerInner {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) gl: Mutex<Option<glow::NativeSampler>>,
}

#[derive(Clone)]
pub struct Sampler {
    pub(crate) inner: Arc<GlesSamplerInner>,
}

impl fmt::Debug for Sampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesSampler").finish()
    }
}

impl PartialEq for Sampler {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for Sampler {}

impl Sampler {
    pub(crate) fn new(
        shared: Arc<super::GlesDeviceShared>,
        desc: &SamplerDescriptor<Label<'_>>,
    ) -> Self {
        let raw = match shared.lock_gl() {
            Ok(gl) => unsafe {
                let s = gl.create_sampler();
                match s {
                    Ok(s) => {
                        let min = match (desc.min_filter, desc.mipmap_filter) {
                            (FilterMode::Nearest, MipmapFilterMode::Nearest) => glow::NEAREST,
                            (FilterMode::Nearest, MipmapFilterMode::Linear) => {
                                glow::NEAREST_MIPMAP_LINEAR
                            }
                            (FilterMode::Linear, MipmapFilterMode::Nearest) => {
                                glow::LINEAR_MIPMAP_NEAREST
                            }
                            (FilterMode::Linear, MipmapFilterMode::Linear) => {
                                glow::LINEAR_MIPMAP_LINEAR
                            }
                        };
                        let mag = match desc.mag_filter {
                            FilterMode::Nearest => glow::NEAREST,
                            FilterMode::Linear => glow::LINEAR,
                        };
                        gl.sampler_parameter_i32(s, glow::TEXTURE_MIN_FILTER, min as i32);
                        gl.sampler_parameter_i32(s, glow::TEXTURE_MAG_FILTER, mag as i32);
                        let map_addr = |m: AddressMode| match m {
                            AddressMode::ClampToEdge => glow::CLAMP_TO_EDGE,
                            AddressMode::Repeat => glow::REPEAT,
                            AddressMode::MirrorRepeat => glow::MIRRORED_REPEAT,
                            AddressMode::ClampToBorder => glow::CLAMP_TO_BORDER,
                        };
                        gl.sampler_parameter_i32(
                            s,
                            glow::TEXTURE_WRAP_S,
                            map_addr(desc.address_mode_u) as i32,
                        );
                        gl.sampler_parameter_i32(
                            s,
                            glow::TEXTURE_WRAP_T,
                            map_addr(desc.address_mode_v) as i32,
                        );
                        gl.sampler_parameter_i32(
                            s,
                            glow::TEXTURE_WRAP_R,
                            map_addr(desc.address_mode_w) as i32,
                        );
                        if let Some(border) = desc.border_color {
                            let c = match border {
                                SamplerBorderColor::TransparentBlack | SamplerBorderColor::Zero => {
                                    [0.0, 0.0, 0.0, 0.0]
                                }
                                SamplerBorderColor::OpaqueBlack => [0.0, 0.0, 0.0, 1.0],
                                SamplerBorderColor::OpaqueWhite => [1.0, 1.0, 1.0, 1.0],
                            };
                            gl.sampler_parameter_f32_slice(s, glow::TEXTURE_BORDER_COLOR, &c);
                        }
                        gl.sampler_parameter_f32(s, glow::TEXTURE_MIN_LOD, desc.lod_min_clamp);
                        gl.sampler_parameter_f32(s, glow::TEXTURE_MAX_LOD, desc.lod_max_clamp);
                        if desc.anisotropy_clamp > 1 {
                            gl.sampler_parameter_i32(
                                s,
                                glow::TEXTURE_MAX_ANISOTROPY,
                                desc.anisotropy_clamp as i32,
                            );
                        }
                        if let Some(compare) = desc.compare {
                            gl.sampler_parameter_i32(
                                s,
                                glow::TEXTURE_COMPARE_MODE,
                                glow::COMPARE_REF_TO_TEXTURE as i32,
                            );
                            let func = match compare {
                                CompareFunction::Never => glow::NEVER,
                                CompareFunction::Less => glow::LESS,
                                CompareFunction::Equal => glow::EQUAL,
                                CompareFunction::LessEqual => glow::LEQUAL,
                                CompareFunction::Greater => glow::GREATER,
                                CompareFunction::NotEqual => glow::NOTEQUAL,
                                CompareFunction::GreaterEqual => glow::GEQUAL,
                                CompareFunction::Always => glow::ALWAYS,
                            };
                            gl.sampler_parameter_i32(s, glow::TEXTURE_COMPARE_FUNC, func as i32);
                        }
                        Some(s)
                    }
                    Err(e) => {
                        shared
                            .hub
                            .report_internal(format!("GLES create_sampler failed: {e}"));
                        None
                    }
                }
            },
            Err(e) => {
                shared.hub.report_internal(e.to_string());
                None
            }
        };
        Self {
            inner: Arc::new(GlesSamplerInner {
                shared,
                gl: Mutex::new(raw),
            }),
        }
    }
}

impl Drop for GlesSamplerInner {
    fn drop(&mut self) {
        if let Some(s) = self.gl.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.shared.with_gl(|gl| unsafe { gl.delete_sampler(s) });
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shader modules, layouts, bind groups, pipelines
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct ShaderModule {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) source: Option<Arc<str>>,
    pub(crate) module: Option<Arc<naga::Module>>,
    pub(crate) module_info: Option<Arc<naga::valid::ModuleInfo>>,
    pub(crate) label: Option<String>,
}

impl fmt::Debug for ShaderModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesShaderModule").finish()
    }
}

impl PartialEq for ShaderModule {
    fn eq(&self, other: &Self) -> bool {
        match (&self.source, &other.source) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}
impl Eq for ShaderModule {}

impl ShaderModule {
    pub fn get_compilation_info(&self) -> core::future::Ready<CompilationInfo> {
        core::future::ready(CompilationInfo {
            messages: Vec::new(),
        })
    }
}

#[derive(Clone)]
pub struct BindGroupLayout {
    pub(crate) inner: Arc<GlesBindGroupLayoutInner>,
}

pub(crate) struct GlesBindGroupLayoutInner {
    pub(crate) entries: Vec<BindGroupLayoutEntry>,
    /// Per entry in layout order: assigned slot and dynamic offset index.
    pub(crate) slots: Vec<(u8, Option<u32>)>,
}

impl fmt::Debug for BindGroupLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesBindGroupLayout").finish()
    }
}
impl PartialEq for BindGroupLayout {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for BindGroupLayout {}

impl BindGroupLayout {
    pub(crate) fn new(entries: &[BindGroupLayoutEntry], slots: Vec<(u8, Option<u32>)>) -> Self {
        Self {
            inner: Arc::new(GlesBindGroupLayoutInner {
                entries: entries.to_vec(),
                slots,
            }),
        }
    }
}

#[derive(Clone)]
pub struct PipelineLayout {
    pub(crate) inner: Arc<GlesPipelineLayoutInner>,
}

pub(crate) struct GlesPipelineLayoutInner {
    pub(crate) groups: Vec<Option<BindGroupLayout>>,
    pub(crate) group_infos: Vec<Option<Vec<LayoutSlotInfo>>>,
    pub(crate) layout: LayoutInfo,
    pub(crate) immediate_size: u32,
}

impl fmt::Debug for PipelineLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesPipelineLayout").finish()
    }
}
impl PartialEq for PipelineLayout {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for PipelineLayout {}

#[derive(Clone)]
pub struct BindGroup {
    pub(crate) inner: Arc<GlesBindGroupInner>,
}

pub(crate) struct GlesBindGroupInner {
    pub(crate) entries: Vec<Option<GlesBoundResource>>,
}

#[derive(Clone)]
pub(crate) enum GlesBoundResource {
    Buffer {
        buffer: Arc<GlesBufferInner>,
        offset: u64,
        size: u64,
    },
    Sampler(glow::NativeSampler),
    TextureView(TextureView),
    External(crate::types::ExternalTextureParams),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotClass {
    UniformBuffer,
    StorageBuffer,
    Texture,
    Sampler,
    StorageImage,
    ExternalTexture,
}

impl fmt::Debug for BindGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesBindGroup").finish()
    }
}
impl PartialEq for BindGroup {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for BindGroup {}

pub struct QueueWriteBufferViewMarker;

#[derive(Clone)]
pub struct PipelineCache;

impl fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GlesPipelineCache")
    }
}
impl PipelineCache {
    #[must_use]
    pub fn get_data(&self) -> Option<Vec<u8>> {
        None
    }
}

#[derive(Clone)]
pub struct ExternalTexture {
    pub(crate) params: ExternalTextureParams,
}

impl fmt::Debug for ExternalTexture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesExternalTexture").finish()
    }
}
impl ExternalTexture {
    pub fn destroy(&self) {}
    pub(crate) fn new(desc: &ExternalTextureDescriptor<Label<'_>>) -> Self {
        Self {
            params: ExternalTextureParams::from_desc(desc),
        }
    }
}

#[derive(Clone)]
pub struct QuerySet {
    pub(crate) ty: QueryType,
    pub(crate) count: u32,
}

impl fmt::Debug for QuerySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesQuerySet")
            .field("ty", &self.ty)
            .field("count", &self.count)
            .finish()
    }
}

// ---------------------------------------------------------------------------------------------
// Render pipeline snapshot
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct OwnedVertexBufferLayout {
    pub(crate) array_stride: u64,
    pub(crate) step_mode: VertexStepMode,
    pub(crate) attributes: Vec<VertexAttribute>,
}

impl OwnedVertexBufferLayout {
    pub(crate) fn from_layout(layout: Option<&VertexBufferLayout<'_>>) -> Option<Self> {
        layout.map(|l| Self {
            array_stride: l.array_stride,
            step_mode: l.step_mode,
            attributes: l.attributes.to_vec(),
        })
    }
}

pub(crate) struct GlesRenderPipelineInner {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) label: String,
    pub(crate) program: Arc<GlesProgramInner>,
    pub(crate) pipeline_layout: Arc<GlesPipelineLayoutInner>,
    pub(crate) layouts: Vec<Option<BindGroupLayout>>,
    pub(crate) topology: PrimitiveTopology,
    pub(crate) front_face: FrontFace,
    pub(crate) cull_mode: Option<Face>,
    pub(crate) polygon_mode: PolygonMode,
    pub(crate) strip_index_format: Option<IndexFormat>,
    pub(crate) vertex_buffers: Vec<Option<OwnedVertexBufferLayout>>,
    pub(crate) color_targets: Vec<Option<ColorTargetState>>,
    pub(crate) depth_stencil: Option<DepthStencilState>,
    pub(crate) alpha_to_coverage: bool,
}

#[derive(Clone)]
pub struct RenderPipeline {
    pub(crate) inner: Option<Arc<GlesRenderPipelineInner>>,
}

impl fmt::Debug for RenderPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesRenderPipeline").finish()
    }
}
impl PartialEq for RenderPipeline {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}
impl Eq for RenderPipeline {}

impl RenderPipeline {
    #[must_use]
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        self.inner
            .as_ref()
            .and_then(|inner| inner.layouts.get(index as usize))
            .and_then(Clone::clone)
            .unwrap_or_else(|| BindGroupLayout::new(&[], Vec::new()))
    }
}

pub(crate) struct GlesComputePipelineInner {
    pub(crate) shared: Arc<super::GlesDeviceShared>,
    pub(crate) program: Option<glow::NativeProgram>,
    pub(crate) layouts: Vec<Option<BindGroupLayout>>,
}

#[derive(Clone)]
pub struct ComputePipeline {
    pub(crate) inner: Arc<GlesComputePipelineInner>,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesComputePipeline").finish()
    }
}
impl PartialEq for ComputePipeline {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}
impl Eq for ComputePipeline {}

impl ComputePipeline {
    #[must_use]
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        self.inner
            .layouts
            .get(index as usize)
            .and_then(Clone::clone)
            .unwrap_or_else(|| BindGroupLayout::new(&[], Vec::new()))
    }
}

impl Drop for GlesComputePipelineInner {
    fn drop(&mut self) {
        if let Some(program) = self.program.take() {
            self.shared
                .with_gl(|gl| unsafe { gl.delete_program(program) });
        }
    }
}

pub(crate) fn binding_class(ty: BindingType) -> SlotClass {
    match ty {
        BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            ..
        } => SlotClass::UniformBuffer,
        BindingType::Buffer {
            ty: BufferBindingType::Storage { .. },
            ..
        } => SlotClass::StorageBuffer,
        BindingType::Texture { .. } => SlotClass::Texture,
        BindingType::Sampler(_) => SlotClass::Sampler,
        BindingType::StorageTexture { .. } => SlotClass::StorageImage,
        BindingType::ExternalTexture => SlotClass::ExternalTexture,
    }
}

pub(crate) fn map_gl_internal_format(format: TextureFormat) -> Option<(u32, u32, u32)> {
    use TextureFormat as F;
    let v = match format {
        F::R8Unorm => (glow::R8, glow::RED, glow::UNSIGNED_BYTE),
        F::R8Snorm => (glow::R8_SNORM, glow::RED, glow::BYTE),
        F::R8Uint => (glow::R8UI, glow::RED_INTEGER, glow::UNSIGNED_BYTE),
        F::R8Sint => (glow::R8I, glow::RED_INTEGER, glow::BYTE),
        F::R16Unorm => (glow::R16, glow::RED, glow::UNSIGNED_SHORT),
        F::R16Snorm => (glow::R16_SNORM, glow::RED, glow::SHORT),
        F::R16Float => (glow::R16F, glow::RED, glow::HALF_FLOAT),
        F::R16Uint => (glow::R16UI, glow::RED_INTEGER, glow::UNSIGNED_SHORT),
        F::R16Sint => (glow::R16I, glow::RED_INTEGER, glow::SHORT),
        F::Rg8Unorm => (glow::RG8, glow::RG, glow::UNSIGNED_BYTE),
        F::Rg8Snorm => (glow::RG8_SNORM, glow::RG, glow::BYTE),
        F::Rg8Uint => (glow::RG8UI, glow::RG_INTEGER, glow::UNSIGNED_BYTE),
        F::Rg8Sint => (glow::RG8I, glow::RG_INTEGER, glow::BYTE),
        F::Rg16Unorm => (glow::RG16, glow::RG, glow::UNSIGNED_SHORT),
        F::Rg16Snorm => (glow::RG16_SNORM, glow::RG, glow::SHORT),
        F::Rg16Float => (glow::RG16F, glow::RG, glow::HALF_FLOAT),
        F::Rgba8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
        F::Rgba8UnormSrgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE),
        F::Rgba8Snorm => (glow::RGBA8_SNORM, glow::RGBA, glow::BYTE),
        F::Rgba8Uint => (glow::RGBA8UI, glow::RGBA_INTEGER, glow::UNSIGNED_BYTE),
        F::Rgba8Sint => (glow::RGBA8I, glow::RGBA_INTEGER, glow::BYTE),
        F::Bgra8Unorm => (glow::RGBA8, glow::BGRA, glow::UNSIGNED_BYTE),
        F::Bgra8UnormSrgb => (glow::SRGB8_ALPHA8, glow::BGRA, glow::UNSIGNED_BYTE),
        F::Rgb10a2Unorm => (
            glow::RGB10_A2,
            glow::RGBA,
            glow::UNSIGNED_INT_2_10_10_10_REV,
        ),
        F::Rgb10a2Uint => (
            glow::RGB10_A2UI,
            glow::RGBA_INTEGER,
            glow::UNSIGNED_INT_2_10_10_10_REV,
        ),
        F::Rgba16Float => (glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT),
        F::Rgba16Unorm => (glow::RGBA16, glow::RGBA, glow::UNSIGNED_SHORT),
        F::Rgba16Snorm => (glow::RGBA16_SNORM, glow::RGBA, glow::SHORT),
        F::Rgba32Uint => (glow::RGBA32UI, glow::RGBA_INTEGER, glow::UNSIGNED_INT),
        F::Rgba32Sint => (glow::RGBA32I, glow::RGBA_INTEGER, glow::INT),
        F::Rgba32Float => (glow::RGBA32F, glow::RGBA, glow::FLOAT),
        F::R32Uint => (glow::R32UI, glow::RED_INTEGER, glow::UNSIGNED_INT),
        F::R32Sint => (glow::R32I, glow::RED_INTEGER, glow::INT),
        F::R32Float => (glow::R32F, glow::RED, glow::FLOAT),
        F::Rg32Uint => (glow::RG32UI, glow::RG_INTEGER, glow::UNSIGNED_INT),
        F::Rg32Sint => (glow::RG32I, glow::RG_INTEGER, glow::INT),
        F::Rg32Float => (glow::RG32F, glow::RG, glow::FLOAT),
        F::Depth16Unorm => (
            glow::DEPTH_COMPONENT16,
            glow::DEPTH_COMPONENT,
            glow::UNSIGNED_SHORT,
        ),
        F::Depth32Float => (glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
        F::Depth24Plus => (
            glow::DEPTH_COMPONENT24,
            glow::DEPTH_COMPONENT,
            glow::UNSIGNED_INT,
        ),
        F::Depth24PlusStencil8 => (
            glow::DEPTH24_STENCIL8,
            glow::DEPTH_STENCIL,
            glow::UNSIGNED_INT_24_8,
        ),
        F::Stencil8 => (
            glow::STENCIL_INDEX8,
            glow::STENCIL_INDEX,
            glow::UNSIGNED_BYTE,
        ),
        F::Rgba16Uint => (glow::RGBA16UI, glow::RGBA_INTEGER, glow::UNSIGNED_SHORT),
        F::Rgba16Sint => (glow::RGBA16I, glow::RGBA_INTEGER, glow::SHORT),
        F::Rg16Uint => (glow::RG16UI, glow::RG_INTEGER, glow::UNSIGNED_SHORT),
        F::Rg16Sint => (glow::RG16I, glow::RG_INTEGER, glow::SHORT),
        _ => return None,
    };
    Some(v)
}

const ZERO_BLOCK: [u8; 256 * 1024] = [0; 256 * 1024];

fn clear_texture_levels(
    shared: &Arc<super::GlesDeviceShared>,
    gl: &glow::Context,
    tex: glow::NativeTexture,
    width: u32,
    height: u32,
    levels: u32,
    fmt: TextureFormat,
    gl_fmt: u32,
    gl_ty: u32,
    mask: u64,
) {
    use glow::HasContext as _;
    let draw_binding = unsafe { gl.get_parameter_i32(glow::DRAW_FRAMEBUFFER_BINDING) };
    let read_binding = unsafe { gl.get_parameter_i32(glow::READ_FRAMEBUFFER_BINDING) };
    let native_fbo = |id: i32| {
        std::num::NonZeroU32::new(id as u32).map(glow::NativeFramebuffer)
    };
    let renderable = fmt
        .guaranteed_format_features(shared.features)
        .allowed_usages
        .contains(TextureUsages::RENDER_ATTACHMENT);
    if renderable {
        let pooled = shared
            .pool
            .fbos
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .map(|entry| entry.fbo);
        let fbo = match pooled {
            Some(fbo) => fbo,
            None => match unsafe { gl.create_framebuffer() } {
                Ok(fbo) => fbo,
                Err(_) => return,
            },
        };
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            gl.disable(glow::SCISSOR_TEST);
            for level in 0..levels {
                if level >= 64 || (mask & (1u64 << level)) == 0 {
                    continue;
                }
                let level = level as i32;
                if fmt.is_depth_stencil_format() {
                    let attachment = if fmt.has_stencil_aspect() && fmt.has_depth_aspect() {
                        glow::DEPTH_STENCIL_ATTACHMENT
                    } else if fmt.has_stencil_aspect() {
                        glow::STENCIL_ATTACHMENT
                    } else {
                        glow::DEPTH_ATTACHMENT
                    };
                    gl.framebuffer_texture_2d(
                        glow::FRAMEBUFFER,
                        attachment,
                        glow::TEXTURE_2D,
                        Some(tex),
                        level,
                    );
                    gl.draw_buffers(&[glow::NONE]);
                    gl.depth_mask(true);
                    gl.stencil_mask(0xff);
                    gl.clear_depth(0.0);
                    gl.clear_stencil(0);
                    let mut bits = 0;
                    if fmt.has_depth_aspect() {
                        bits |= glow::DEPTH_BUFFER_BIT;
                    }
                    if fmt.has_stencil_aspect() {
                        bits |= glow::STENCIL_BUFFER_BIT;
                    }
                    gl.clear(bits);
                } else {
                    gl.framebuffer_texture_2d(
                        glow::FRAMEBUFFER,
                        glow::COLOR_ATTACHMENT0,
                        glow::TEXTURE_2D,
                        Some(tex),
                        level,
                    );
                    gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
                    gl.color_mask(true, true, true, true);
                    gl.clear_color(0.0, 0.0, 0.0, 0.0);
                    gl.clear(glow::COLOR_BUFFER_BIT);
                }
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        unsafe {
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, native_fbo(draw_binding));
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, native_fbo(read_binding));
        }
        let mut pool = shared.pool.fbos.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 16 {
            pool.push(PooledFbo {
                fbo,
                signature: None,
            });
        } else {
            drop(pool);
            unsafe { gl.delete_framebuffer(fbo) };
        }
        return;
    }
    let bpp = fmt.block_copy_size(None).unwrap_or(4) as usize;
    unsafe {
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
        for level in 0..levels {
            if level >= 64 || (mask & (1u64 << level)) == 0 {
                continue;
            }
            let w = (width >> level).max(1);
            let h = (height >> level).max(1);
            let row_bytes = w as usize * bpp;
            let mut y = 0u32;
            while y < h {
                let rows = if row_bytes == 0 {
                    h - y
                } else {
                    (ZERO_BLOCK.len() / row_bytes).clamp(1, (h - y) as usize) as u32
                };
                let bytes = (row_bytes * rows as usize).min(ZERO_BLOCK.len());
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    level as i32,
                    0,
                    y as i32,
                    w as i32,
                    rows.min(h - y) as i32,
                    gl_fmt,
                    gl_ty,
                    glow::PixelUnpackData::Slice(Some(&ZERO_BLOCK[..bytes])),
                );
                y += rows;
            }
        }
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, native_fbo(draw_binding));
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, native_fbo(read_binding));
    }
}

pub(crate) fn create_texture_inner(
    shared: Arc<super::GlesDeviceShared>,
    desc: &TextureDescriptor<Label<'_>, &[TextureFormat]>,
) -> Arc<GlesTextureInner> {
    let fmt = desc.format;
    let inner_format = map_gl_internal_format(fmt);
    let mut raw = None;
    if let Some((internal, gl_fmt, gl_ty)) = inner_format {
        if let Ok(gl) = shared.lock_gl() {
            match unsafe { gl.create_texture() } {
                Ok(tex) => {
                    // Integer textures are only complete with NEAREST filtering; samplers used
                    // with integer bindings are non-filtering too. Default float/depth textures
                    // to linear filtering as WebGPU's default sampler does.
                    let is_integer = matches!(
                        fmt,
                        TextureFormat::R8Uint
                            | TextureFormat::R8Sint
                            | TextureFormat::Rg8Uint
                            | TextureFormat::Rg8Sint
                            | TextureFormat::R16Uint
                            | TextureFormat::R16Sint
                            | TextureFormat::Rg16Uint
                            | TextureFormat::Rg16Sint
                            | TextureFormat::Rgba8Uint
                            | TextureFormat::Rgba8Sint
                            | TextureFormat::R32Uint
                            | TextureFormat::R32Sint
                            | TextureFormat::Rg32Uint
                            | TextureFormat::Rg32Sint
                            | TextureFormat::Rgba16Uint
                            | TextureFormat::Rgba16Sint
                            | TextureFormat::Rgba32Uint
                            | TextureFormat::Rgba32Sint
                            | TextureFormat::Rgb10a2Uint
                    );
                    let base_filter = if is_integer {
                        glow::NEAREST
                    } else {
                        glow::LINEAR
                    };
                    unsafe {
                        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                        gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_WRAP_S,
                            glow::CLAMP_TO_EDGE as i32,
                        );
                        gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_WRAP_T,
                            glow::CLAMP_TO_EDGE as i32,
                        );
                        gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_MIN_FILTER,
                            base_filter as i32,
                        );
                        gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_MAG_FILTER,
                            base_filter as i32,
                        );
                        let levels = desc.mip_level_count.max(1);
                        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_BASE_LEVEL, 0);
                        gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_MAX_LEVEL,
                            levels.saturating_sub(1) as i32,
                        );
                        gl.tex_storage_2d(
                            glow::TEXTURE_2D,
                            levels as i32,
                            internal,
                            desc.size.width.max(1) as i32,
                            desc.size.height.max(1) as i32,
                        );
                        let _ = (gl_fmt, gl_ty);
                        gl.bind_texture(glow::TEXTURE_2D, None);
                    }
                    raw = Some(tex);
                }
                Err(err) => shared
                    .hub
                    .report_oom(format!("GLES create_texture failed: {err}")),
            }
        }
    } else {
        shared.hub.report_validation(format!(
            "GLES backend does not support texture format {fmt:?}"
        ));
    }
    Arc::new(GlesTextureInner {
        shared,
        kind: Mutex::new(raw),
        size: desc.size,
        mip_level_count: desc.mip_level_count.max(1),
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: fmt,
        usage: desc.usage,
        view_formats: desc.view_formats.to_vec(),
        is_srgb: fmt.is_srgb(),
        aliases: Mutex::new(HashMap::new()),
        content_generation: AtomicU64::new(0),
        initialized_levels: AtomicU64::new(0),
        sampled_levels: AtomicU64::new(u64::MAX),
    })
}
