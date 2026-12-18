//! Descriptors, command recording, and synchronous GLES execution for the direct GLES backend.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Range, RangeBounds};
use core::sync::atomic::{AtomicBool, Ordering};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use glow::HasContext as _;

use crate::error_hub::ErrorHub;
use crate::types::{
    BlendFactor, BlendOperation, BlendState, BufferAddress, BufferAsyncError, BufferSize,
    BufferTransition, Color, ColorTargetState, ColorWrites, CompareFunction, DepthStencilState,
    DynamicOffset, Extent3d, Face, FrontFace, ImageSubresourceRange, IndexFormat, LoadOp, MapMode,
    MultisampleState, Operations, Origin3d, PrimitiveTopology, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureFormat, TextureTransition,
    VertexBufferLayout, VertexFormat, VertexStepMode,
};

use super::GlesDeviceShared;
use super::resources::{
    BindGroup, BindGroupLayout, Buffer, BufferSlice, ComputePipeline, GlesBoundResource,
    GlesBufferInner, GlesTextureInner, PipelineCache, PipelineLayout, PooledFbo, QuerySet,
    RenderPipeline, Sampler, ShaderModule, SlotClass, Texture, TextureAlias, TextureAliasKey,
    TextureView, map_gl_internal_format,
};

// ---------------------------------------------------------------------------------------------
// Descriptors (matching the wgpu facade)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BindGroupLayoutDescriptor<'a> {
    pub label: Option<&'a str>,
    pub entries: &'a [crate::types::BindGroupLayoutEntry],
}

#[derive(Clone, Debug)]
pub struct BufferBinding<'a> {
    pub buffer: &'a Buffer,
    pub offset: BufferAddress,
    pub size: Option<BufferSize>,
}

#[derive(Clone, Debug)]
pub enum BindingResource<'a> {
    Buffer(BufferBinding<'a>),
    BufferArray(&'a [BufferBinding<'a>]),
    Sampler(&'a Sampler),
    SamplerArray(&'a [&'a Sampler]),
    TextureView(&'a TextureView),
    TextureViewArray(&'a [&'a TextureView]),
    ExternalTexture(&'a super::resources::ExternalTexture),
}

#[derive(Clone, Debug)]
pub struct BindGroupEntry<'a> {
    pub binding: u32,
    pub resource: BindingResource<'a>,
}

#[derive(Clone, Debug)]
pub struct BindGroupDescriptor<'a> {
    pub label: Option<&'a str>,
    pub layout: &'a BindGroupLayout,
    pub entries: &'a [BindGroupEntry<'a>],
}

#[derive(Clone, Debug)]
pub struct PipelineLayoutDescriptor<'a> {
    pub label: Option<&'a str>,
    pub bind_group_layouts: &'a [Option<&'a BindGroupLayout>],
    pub immediate_size: u32,
}

#[derive(Clone, Debug)]
pub struct VertexState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: crate::types::PipelineCompilationOptions<'a>,
    pub buffers: &'a [Option<VertexBufferLayout<'a>>],
}

#[derive(Clone, Debug)]
pub struct FragmentState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: crate::types::PipelineCompilationOptions<'a>,
    pub targets: &'a [Option<ColorTargetState>],
}

#[derive(Clone, Debug)]
pub struct RenderPipelineDescriptor<'a> {
    pub label: Option<&'a str>,
    pub layout: Option<&'a PipelineLayout>,
    pub vertex: VertexState<'a>,
    pub primitive: crate::types::PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    pub multisample: MultisampleState,
    pub fragment: Option<FragmentState<'a>>,
    pub multiview_mask: Option<NonZeroU32>,
    pub cache: Option<&'a PipelineCache>,
}

#[derive(Clone, Debug)]
pub struct ComputePipelineDescriptor<'a> {
    pub label: Option<&'a str>,
    pub layout: Option<&'a PipelineLayout>,
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: crate::types::PipelineCompilationOptions<'a>,
    pub cache: Option<&'a PipelineCache>,
}

#[derive(Clone, Debug)]
pub struct RenderPassColorAttachment<'tex> {
    pub view: &'tex TextureView,
    pub depth_slice: Option<u32>,
    pub resolve_target: Option<&'tex TextureView>,
    pub ops: Operations<Color>,
}

#[derive(Clone, Debug)]
pub struct RenderPassDepthStencilAttachment<'tex> {
    pub view: &'tex TextureView,
    pub depth_ops: Option<Operations<f32>>,
    pub stencil_ops: Option<Operations<u32>>,
}

#[derive(Clone, Debug)]
pub struct RenderPassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Clone, Default, Debug)]
pub struct RenderPassDescriptor<'a> {
    pub label: Option<&'a str>,
    pub color_attachments: &'a [Option<RenderPassColorAttachment<'a>>],
    pub depth_stencil_attachment: Option<RenderPassDepthStencilAttachment<'a>>,
    pub timestamp_writes: Option<RenderPassTimestampWrites<'a>>,
    pub occlusion_query_set: Option<&'a QuerySet>,
    pub multiview_mask: Option<NonZeroU32>,
}

#[derive(Clone, Debug)]
pub struct ComputePassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Clone, Default, Debug)]
pub struct ComputePassDescriptor<'a> {
    pub label: Option<&'a str>,
    pub timestamp_writes: Option<ComputePassTimestampWrites<'a>>,
}

// ---------------------------------------------------------------------------------------------
// Recorded commands
// ---------------------------------------------------------------------------------------------

pub(crate) struct PassColorAttachment {
    pub(crate) view: TextureView,
    pub(crate) resolve_target: Option<TextureView>,
    pub(crate) ops: Operations<Color>,
}

pub(crate) struct PassDepthAttachment {
    pub(crate) view: TextureView,
    pub(crate) depth_ops: Option<Operations<f32>>,
    pub(crate) stencil_ops: Option<Operations<u32>>,
}

pub(crate) struct PassRecord {
    pub(crate) label: Option<String>,
    pub(crate) color_attachments: Vec<Option<PassColorAttachment>>,
    pub(crate) depth_stencil_attachment: Option<PassDepthAttachment>,
}

#[derive(Clone)]
pub(crate) struct VertexBufferSnapshot {
    pub(crate) buffer: Arc<GlesBufferInner>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

#[derive(Clone)]
pub(crate) struct IndexBufferSnapshot {
    pub(crate) buffer: Arc<GlesBufferInner>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) format: IndexFormat,
}

#[derive(Clone)]
pub(crate) struct BoundGroupSnapshot {
    pub(crate) index: u32,
    pub(crate) group: BindGroup,
    pub(crate) dynamic_offsets: Vec<u32>,
}

pub(crate) struct DrawRecord {
    pub(crate) pipeline: RenderPipeline,
    pub(crate) bind_groups: Vec<BoundGroupSnapshot>,
    pub(crate) vertex_buffers: Vec<Option<VertexBufferSnapshot>>,
    pub(crate) index_buffer: Option<IndexBufferSnapshot>,
    pub(crate) viewport: [f32; 6],
    pub(crate) scissor: [u32; 4],
    pub(crate) blend_constant: Color,
    pub(crate) stencil_reference: u32,
    pub(crate) draw: DrawKind,
}

pub(crate) enum DrawKind {
    Arrays {
        first_vertex: u32,
        vertex_count: u32,
        first_instance: u32,
        instance_count: u32,
    },
    Indexed {
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
        first_instance: u32,
        instance_count: u32,
    },
    ArraysIndirect {
        buffer: Arc<GlesBufferInner>,
        offset: u64,
    },
    IndexedIndirect {
        buffer: Arc<GlesBufferInner>,
        offset: u64,
    },
}

pub(crate) enum Command {
    CopyBufferToBuffer {
        source: Arc<GlesBufferInner>,
        source_offset: u64,
        destination: Arc<GlesBufferInner>,
        destination_offset: u64,
        size: u64,
    },
    CopyBufferToTexture {
        source: Arc<GlesBufferInner>,
        layout: TexelCopyBufferLayout,
        destination: TextureView,
        destination_mip: u32,
        destination_origin: Origin3d,
        copy_size: Extent3d,
    },
    CopyTextureToBuffer {
        source: TextureView,
        source_mip: u32,
        source_origin: Origin3d,
        destination: Arc<GlesBufferInner>,
        layout: TexelCopyBufferLayout,
        copy_size: Extent3d,
    },
    CopyTextureToTexture {
        source: TextureView,
        source_mip: u32,
        source_origin: Origin3d,
        destination: TextureView,
        destination_mip: u32,
        destination_origin: Origin3d,
        copy_size: Extent3d,
    },
    ClearBuffer {
        buffer: Arc<GlesBufferInner>,
        offset: u64,
        size: Option<u64>,
    },
    ClearTexture {
        texture: Texture,
        range: ImageSubresourceRange,
    },
    BeginRenderPass(PassRecord),
    Draw(DrawRecord),
    EndRenderPass,
    MapBufferOnSubmit {
        buffer: Arc<GlesBufferInner>,
        offset: u64,
        size: u64,
        callback: Box<dyn FnOnce(Result<(), BufferAsyncError>) + Send + 'static>,
    },
}

pub struct CommandBuffer {
    pub(crate) commands: Vec<Command>,
    pub(crate) callbacks: Vec<Box<dyn FnOnce() + Send + 'static>>,
}

impl fmt::Debug for CommandBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesCommandBuffer")
            .field("commands", &self.commands.len())
            .finish()
    }
}

struct EncoderState {
    commands: Vec<Command>,
    callbacks: Vec<Box<dyn FnOnce() + Send + 'static>>,
}

pub struct CommandEncoder {
    id: u64,
    state: Arc<Mutex<EncoderState>>,
    active_pass: Arc<AtomicBool>,
    hub: Arc<ErrorHub>,
}

impl fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlesCommandEncoder")
            .field("id", &self.id)
            .finish()
    }
}

impl PartialEq for CommandEncoder {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for CommandEncoder {}
impl core::hash::Hash for CommandEncoder {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

static NEXT_ENCODER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl CommandEncoder {
    pub(crate) fn new(hub: Arc<ErrorHub>) -> Self {
        Self {
            id: NEXT_ENCODER_ID.fetch_add(1, Ordering::Relaxed),
            state: Arc::new(Mutex::new(EncoderState {
                commands: Vec::new(),
                callbacks: Vec::new(),
            })),
            active_pass: Arc::new(AtomicBool::new(false)),
            hub,
        }
    }

    fn push(&self, command: Command) {
        if self.active_pass.load(Ordering::Acquire) {
            self.hub
                .report_validation("CommandEncoder: cannot record commands while a pass is active");
            return;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(command);
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        source: &Buffer,
        source_offset: BufferAddress,
        destination: &Buffer,
        destination_offset: BufferAddress,
        copy_size: impl Into<Option<BufferAddress>>,
    ) {
        if !source.is_valid() || !destination.is_valid() {
            return;
        }
        let size = copy_size
            .into()
            .unwrap_or_else(|| source.inner.size.saturating_sub(source_offset));
        self.push(Command::CopyBufferToBuffer {
            source: Arc::clone(&source.inner),
            source_offset,
            destination: Arc::clone(&destination.inner),
            destination_offset,
            size,
        });
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        source: TexelCopyBufferInfo<&Buffer>,
        destination: TexelCopyTextureInfo<&Texture>,
        copy_size: Extent3d,
    ) {
        if !source.buffer.is_valid() {
            return;
        }
        self.push(Command::CopyBufferToTexture {
            source: Arc::clone(&source.buffer.inner),
            layout: source.layout,
            destination: destination.texture.create_view(&Default::default()),
            destination_mip: destination.mip_level,
            destination_origin: destination.origin,
            copy_size,
        });
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        source: TexelCopyTextureInfo<&Texture>,
        destination: TexelCopyBufferInfo<&Buffer>,
        copy_size: Extent3d,
    ) {
        if !destination.buffer.is_valid() {
            return;
        }
        self.push(Command::CopyTextureToBuffer {
            source: source.texture.create_view(&Default::default()),
            source_mip: source.mip_level,
            source_origin: source.origin,
            destination: Arc::clone(&destination.buffer.inner),
            layout: destination.layout,
            copy_size,
        });
    }

    pub fn copy_texture_to_texture(
        &mut self,
        source: TexelCopyTextureInfo<&Texture>,
        destination: TexelCopyTextureInfo<&Texture>,
        copy_size: Extent3d,
    ) {
        self.push(Command::CopyTextureToTexture {
            source: source.texture.create_view(&Default::default()),
            source_mip: source.mip_level,
            source_origin: source.origin,
            destination: destination.texture.create_view(&Default::default()),
            destination_mip: destination.mip_level,
            destination_origin: destination.origin,
            copy_size,
        });
    }

    pub fn clear_buffer(
        &mut self,
        buffer: &Buffer,
        offset: BufferAddress,
        size: Option<BufferAddress>,
    ) {
        if !buffer.is_valid() {
            return;
        }
        self.push(Command::ClearBuffer {
            buffer: Arc::clone(&buffer.inner),
            offset,
            size,
        });
    }

    pub fn clear_texture(&mut self, texture: &Texture, range: &ImageSubresourceRange) {
        self.push(Command::ClearTexture {
            texture: texture.clone(),
            range: range.clone(),
        });
    }

    pub fn write_timestamp(&mut self, _query_set: &QuerySet, _query_index: u32) {}

    pub fn resolve_query_set(
        &mut self,
        _query_set: &QuerySet,
        _query_range: Range<u32>,
        destination: &Buffer,
        destination_offset: BufferAddress,
    ) {
        let _ = (destination, destination_offset);
    }

    pub fn map_buffer_on_submit<S: RangeBounds<BufferAddress>>(
        &mut self,
        buffer: &Buffer,
        _mode: MapMode,
        bounds: S,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + Send + 'static,
    ) {
        if !buffer.is_valid() {
            callback(Err(BufferAsyncError));
            return;
        }
        let range = super::resources::resolve_bounds(bounds, buffer.inner.size);
        self.push(Command::MapBufferOnSubmit {
            buffer: Arc::clone(&buffer.inner),
            offset: range.start,
            size: range.end - range.start,
            callback: Box::new(callback),
        });
    }

    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .callbacks
            .push(Box::new(callback));
    }

    pub fn transition_resources<'a>(
        &mut self,
        _buffer_transitions: impl Iterator<Item = BufferTransition<&'a Buffer>>,
        _texture_transitions: impl Iterator<Item = TextureTransition<&'a Texture>>,
    ) {
    }

    /// Raw Vulkan command escape hatch; unavailable on GLES.
    pub unsafe fn with_raw_vk_cmd<R>(
        &mut self,
        _f: impl FnOnce(&rune_vk_ffi::Device, rune_vk_ffi::CommandBuffer) -> R,
    ) -> Option<R> {
        None
    }

    pub fn push_debug_group(&mut self, _label: &str) {}
    pub fn pop_debug_group(&mut self) {}
    pub fn insert_debug_marker(&mut self, _label: &str) {}

    pub fn begin_render_pass<'a>(&'a mut self, desc: &RenderPassDescriptor<'_>) -> RenderPass<'a> {
        if self
            .active_pass
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.hub
                .report_validation("CommandEncoder::begin_render_pass: another pass is active");
            return RenderPass::invalid(Arc::clone(&self.state), Arc::clone(&self.hub));
        }
        let mut color_attachments = Vec::with_capacity(desc.color_attachments.len());
        let mut target_size = (0u32, 0u32);
        for slot in desc.color_attachments {
            match slot {
                Some(att) => {
                    if target_size.0 == 0 {
                        target_size = att.view.target_size();
                    }
                    color_attachments.push(Some(PassColorAttachment {
                        view: att.view.clone(),
                        resolve_target: att.resolve_target.cloned(),
                        ops: att.ops,
                    }));
                }
                None => color_attachments.push(None),
            }
        }
        let depth_stencil_attachment = desc.depth_stencil_attachment.as_ref().map(|ds| {
            if target_size.0 == 0 {
                target_size = ds.view.target_size();
            }
            PassDepthAttachment {
                view: ds.view.clone(),
                depth_ops: ds.depth_ops,
                stencil_ops: ds.stencil_ops,
            }
        });
        // Recording the begin command must bypass push(): active_pass was just set to true
        // above, and that guard only rejects commands issued while a pass is already open.
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(Command::BeginRenderPass(PassRecord {
                label: desc.label.map(str::to_owned),
                color_attachments,
                depth_stencil_attachment,
            }));
        RenderPass {
            state: Arc::clone(&self.state),
            active_pass: Arc::clone(&self.active_pass),
            hub: Arc::clone(&self.hub),
            active: true,
            pipeline: None,
            bind_groups: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            viewport: None,
            scissor: None,
            blend_constant: Color::TRANSPARENT,
            stencil_reference: 0,
            target_size,
            _marker: PhantomData,
        }
    }

    pub fn begin_compute_pass<'a>(
        &'a mut self,
        _desc: &ComputePassDescriptor<'_>,
    ) -> ComputePass<'a> {
        ComputePass {
            hub: Arc::clone(&self.hub),
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub fn finish(self) -> CommandBuffer {
        if self.active_pass.load(Ordering::Acquire) {
            self.hub
                .report_validation("CommandEncoder::finish: a pass is still active");
            return CommandBuffer {
                commands: Vec::new(),
                callbacks: Vec::new(),
            };
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        CommandBuffer {
            commands: core::mem::take(&mut guard.commands),
            callbacks: core::mem::take(&mut guard.callbacks),
        }
    }
}

pub struct RenderPass<'a> {
    state: Arc<Mutex<EncoderState>>,
    active_pass: Arc<AtomicBool>,
    hub: Arc<ErrorHub>,
    active: bool,
    pipeline: Option<RenderPipeline>,
    bind_groups: Vec<BoundGroupSnapshot>,
    vertex_buffers: Vec<Option<VertexBufferSnapshot>>,
    index_buffer: Option<IndexBufferSnapshot>,
    viewport: Option<[f32; 6]>,
    scissor: Option<[u32; 4]>,
    blend_constant: Color,
    stencil_reference: u32,
    target_size: (u32, u32),
    _marker: PhantomData<&'a mut CommandEncoder>,
}

impl<'a> RenderPass<'a> {
    fn invalid(state: Arc<Mutex<EncoderState>>, hub: Arc<ErrorHub>) -> Self {
        Self {
            state,
            active_pass: Arc::new(AtomicBool::new(false)),
            hub,
            active: false,
            pipeline: None,
            bind_groups: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            viewport: None,
            scissor: None,
            blend_constant: Color::TRANSPARENT,
            stencil_reference: 0,
            target_size: (0, 0),
            _marker: PhantomData,
        }
    }

    fn push(&self, command: Command, active_pass: Option<Arc<AtomicBool>>) {
        if let Some(flag) = active_pass {
            if flag.load(Ordering::Acquire) {
                self.hub
                    .report_validation("CommandEncoder: a pass is already active");
            }
            return;
        }
        if self.active {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commands
                .push(command);
        }
    }

    fn push_draw(&mut self, draw: DrawKind) {
        if !self.active {
            return;
        }
        let Some(pipeline) = self.pipeline.clone() else {
            return;
        };
        let Some(pipeline_inner) = pipeline.inner.as_ref() else {
            return;
        };
        let vertex_count = pipeline_inner
            .vertex_buffers
            .len()
            .max(self.vertex_buffers.len());
        let mut vertex_buffers = vec![None; vertex_count];
        for (i, slot) in self.vertex_buffers.iter().enumerate().take(vertex_count) {
            if let Some(v) = slot {
                vertex_buffers[i] = Some(VertexBufferSnapshot {
                    buffer: Arc::clone(&v.buffer),
                    offset: v.offset,
                    size: v.size,
                });
            }
        }
        let viewport = self.viewport.unwrap_or([
            0.0,
            0.0,
            self.target_size.0 as f32,
            self.target_size.1 as f32,
            0.0,
            1.0,
        ]);
        let scissor = self
            .scissor
            .unwrap_or([0, 0, self.target_size.0, self.target_size.1]);
        let record = DrawRecord {
            pipeline,
            bind_groups: self.bind_groups.clone(),
            vertex_buffers,
            index_buffer: self.index_buffer.clone(),
            viewport,
            scissor,
            blend_constant: self.blend_constant,
            stencil_reference: self.stencil_reference,
            draw,
        };
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(Command::Draw(record));
    }

    #[must_use]
    pub fn forget_lifetime(self) -> RenderPass<'static> {
        let me = core::mem::ManuallyDrop::new(self);
        // SAFETY: we move out every field exactly once and suppress the Drop of the original.
        let state = unsafe { core::ptr::read(&me.state) };
        let active_pass = unsafe { core::ptr::read(&me.active_pass) };
        let hub = unsafe { core::ptr::read(&me.hub) };
        let active = unsafe { core::ptr::read(&me.active) };
        let pipeline = unsafe { core::ptr::read(&me.pipeline) };
        let bind_groups = unsafe { core::ptr::read(&me.bind_groups) };
        let vertex_buffers = unsafe { core::ptr::read(&me.vertex_buffers) };
        let index_buffer = unsafe { core::ptr::read(&me.index_buffer) };
        let viewport = unsafe { core::ptr::read(&me.viewport) };
        let scissor = unsafe { core::ptr::read(&me.scissor) };
        let blend_constant = unsafe { core::ptr::read(&me.blend_constant) };
        let stencil_reference = unsafe { core::ptr::read(&me.stencil_reference) };
        let target_size = unsafe { core::ptr::read(&me.target_size) };
        RenderPass {
            state,
            active_pass,
            hub,
            active,
            pipeline,
            bind_groups,
            vertex_buffers,
            index_buffer,
            viewport,
            scissor,
            blend_constant,
            stencil_reference,
            target_size,
            _marker: PhantomData,
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.pipeline = Some(pipeline.clone());
    }

    pub fn set_bind_group<'b>(
        &mut self,
        index: u32,
        bind_group: impl Into<Option<&'b BindGroup>>,
        offsets: &[DynamicOffset],
    ) {
        self.bind_groups.retain(|g| g.index != index);
        if let Some(group) = bind_group.into() {
            let dynamic_offsets = offsets.to_vec();
            self.bind_groups.push(BoundGroupSnapshot {
                index,
                group: group.clone(),
                dynamic_offsets,
            });
        }
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer_slice: BufferSlice<'_>) {
        if !buffer_slice.buffer.is_valid() {
            return;
        }
        if self.vertex_buffers.len() <= slot as usize {
            self.vertex_buffers.resize(slot as usize + 1, None);
        }
        self.vertex_buffers[slot as usize] = Some(VertexBufferSnapshot {
            buffer: Arc::clone(&buffer_slice.buffer.inner),
            offset: buffer_slice.offset,
            size: buffer_slice.size,
        });
    }

    pub fn set_index_buffer(&mut self, buffer_slice: BufferSlice<'_>, index_format: IndexFormat) {
        if !buffer_slice.buffer.is_valid() {
            return;
        }
        self.index_buffer = Some(IndexBufferSnapshot {
            buffer: Arc::clone(&buffer_slice.buffer.inner),
            offset: buffer_slice.offset,
            size: buffer_slice.size,
            format: index_format,
        });
    }

    pub fn set_immediates(&mut self, _offset: u32, _data: &[u8]) {}

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, min_depth: f32, max_depth: f32) {
        self.viewport = Some([x, y, w.max(0.0), h.max(0.0), min_depth, max_depth]);
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.scissor = Some([x, y, w, h]);
    }

    pub fn set_blend_constant(&mut self, color: Color) {
        self.blend_constant = color;
    }

    pub fn set_stencil_reference(&mut self, reference: u32) {
        self.stencil_reference = reference;
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.push_draw(DrawKind::Arrays {
            first_vertex: vertices.start,
            vertex_count: vertices.end.saturating_sub(vertices.start),
            first_instance: instances.start,
            instance_count: instances.end.saturating_sub(instances.start),
        });
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.push_draw(DrawKind::Indexed {
            first_index: indices.start,
            index_count: indices.end.saturating_sub(indices.start),
            base_vertex,
            first_instance: instances.start,
            instance_count: instances.end.saturating_sub(instances.start),
        });
    }

    pub fn draw_indirect(&mut self, indirect_buffer: &Buffer, indirect_offset: BufferAddress) {
        if !indirect_buffer.is_valid() {
            return;
        }
        self.push_draw(DrawKind::ArraysIndirect {
            buffer: Arc::clone(&indirect_buffer.inner),
            offset: indirect_offset,
        });
    }

    pub fn draw_indexed_indirect(
        &mut self,
        indirect_buffer: &Buffer,
        indirect_offset: BufferAddress,
    ) {
        if !indirect_buffer.is_valid() {
            return;
        }
        self.push_draw(DrawKind::IndexedIndirect {
            buffer: Arc::clone(&indirect_buffer.inner),
            offset: indirect_offset,
        });
    }

    pub fn multi_draw_indirect(
        &mut self,
        _indirect_buffer: &Buffer,
        _indirect_offset: BufferAddress,
        _count: u32,
    ) {
    }
    pub fn multi_draw_indexed_indirect(
        &mut self,
        _indirect_buffer: &Buffer,
        _indirect_offset: BufferAddress,
        _count: u32,
    ) {
    }
    pub fn begin_occlusion_query(&mut self, _query_index: u32) {}
    pub fn end_occlusion_query(&mut self) {}
    pub fn push_debug_group(&mut self, _label: &str) {}
    pub fn pop_debug_group(&mut self) {}
    pub fn insert_debug_marker(&mut self, _label: &str) {}
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(Command::EndRenderPass);
        self.active_pass.store(false, Ordering::Release);
    }
}

pub struct ComputePass<'a> {
    hub: Arc<ErrorHub>,
    _marker: PhantomData<&'a mut CommandEncoder>,
}

impl ComputePass<'_> {
    pub fn forget_lifetime(self) -> ComputePass<'static> {
        ComputePass {
            hub: Arc::clone(&self.hub),
            _marker: PhantomData,
        }
    }
    pub fn set_pipeline(&mut self, _pipeline: &ComputePipeline) {}
    pub fn set_bind_group<'b>(
        &mut self,
        _index: u32,
        _bind_group: impl Into<Option<&'b BindGroup>>,
        _offsets: &[DynamicOffset],
    ) {
    }
    pub fn set_immediates(&mut self, _offset: u32, _data: &[u8]) {}
    pub fn dispatch_workgroups(&mut self, _x: u32, _y: u32, _z: u32) {}
    pub fn dispatch_workgroups_indirect(&mut self, _buffer: &Buffer, _offset: BufferAddress) {}
    pub fn write_timestamp(&mut self, _query_set: &QuerySet, _query_index: u32) {}
    pub fn push_debug_group(&mut self, _label: &str) {}
    pub fn pop_debug_group(&mut self) {}
    pub fn insert_debug_marker(&mut self, _label: &str) {}
}

// ---------------------------------------------------------------------------------------------
// Helper conversions
// ---------------------------------------------------------------------------------------------

fn map_topology(t: PrimitiveTopology) -> u32 {
    match t {
        PrimitiveTopology::PointList => glow::POINTS,
        PrimitiveTopology::LineList => glow::LINES,
        PrimitiveTopology::LineStrip => glow::LINE_STRIP,
        PrimitiveTopology::TriangleList => glow::TRIANGLES,
        PrimitiveTopology::TriangleStrip => glow::TRIANGLE_STRIP,
    }
}

fn map_blend_factor(f: BlendFactor) -> u32 {
    match f {
        BlendFactor::Zero => glow::ZERO,
        BlendFactor::One => glow::ONE,
        BlendFactor::Src => glow::SRC_COLOR,
        BlendFactor::OneMinusSrc => glow::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => glow::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => glow::ONE_MINUS_SRC_ALPHA,
        BlendFactor::Dst => glow::DST_COLOR,
        BlendFactor::OneMinusDst => glow::ONE_MINUS_DST_COLOR,
        BlendFactor::DstAlpha => glow::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => glow::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturated => glow::SRC_ALPHA_SATURATE,
        BlendFactor::Constant => glow::CONSTANT_COLOR,
        BlendFactor::OneMinusConstant => glow::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::Src1 => glow::SRC1_COLOR,
        BlendFactor::OneMinusSrc1 => glow::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => glow::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => glow::ONE_MINUS_SRC1_ALPHA,
    }
}

fn map_blend_op(op: BlendOperation) -> u32 {
    match op {
        BlendOperation::Add => glow::FUNC_ADD,
        BlendOperation::Subtract => glow::FUNC_SUBTRACT,
        BlendOperation::ReverseSubtract => glow::FUNC_REVERSE_SUBTRACT,
        BlendOperation::Min => glow::MIN,
        BlendOperation::Max => glow::MAX,
    }
}

fn apply_blend_state(gl: &glow::Context, blend: Option<BlendState>) {
    match blend {
        None => unsafe { gl.disable(glow::BLEND) },
        Some(blend) => unsafe {
            gl.enable(glow::BLEND);
            let (c, a) = (blend.color, blend.alpha);
            if c.operation == a.operation {
                gl.blend_equation(map_blend_op(c.operation));
            } else {
                gl.blend_equation_separate(map_blend_op(c.operation), map_blend_op(a.operation));
            }
            if c.src_factor == a.src_factor && c.dst_factor == a.dst_factor {
                gl.blend_func(
                    map_blend_factor(c.src_factor),
                    map_blend_factor(c.dst_factor),
                );
            } else {
                gl.blend_func_separate(
                    map_blend_factor(c.src_factor),
                    map_blend_factor(c.dst_factor),
                    map_blend_factor(a.src_factor),
                    map_blend_factor(a.dst_factor),
                );
            }
        },
    }
}

fn map_compare(c: CompareFunction) -> u32 {
    match c {
        CompareFunction::Never => glow::NEVER,
        CompareFunction::Less => glow::LESS,
        CompareFunction::Equal => glow::EQUAL,
        CompareFunction::LessEqual => glow::LEQUAL,
        CompareFunction::Greater => glow::GREATER,
        CompareFunction::NotEqual => glow::NOTEQUAL,
        CompareFunction::GreaterEqual => glow::GEQUAL,
        CompareFunction::Always => glow::ALWAYS,
    }
}

fn vertex_format(format: VertexFormat) -> Option<(i32, u32, bool, bool)> {
    use VertexFormat as V;
    // (component count, GL type, normalized, integer)
    Some(match format {
        V::Uint8 => (1, glow::UNSIGNED_BYTE, false, true),
        V::Uint8x2 => (2, glow::UNSIGNED_BYTE, false, true),
        V::Uint8x4 => (4, glow::UNSIGNED_BYTE, false, true),
        V::Sint8 => (1, glow::BYTE, false, true),
        V::Sint8x2 => (2, glow::BYTE, false, true),
        V::Sint8x4 => (4, glow::BYTE, false, true),
        V::Unorm8 => (1, glow::UNSIGNED_BYTE, true, false),
        V::Unorm8x2 => (2, glow::UNSIGNED_BYTE, true, false),
        V::Unorm8x4 => (4, glow::UNSIGNED_BYTE, true, false),
        V::Snorm8 => (1, glow::BYTE, true, false),
        V::Snorm8x2 => (2, glow::BYTE, true, false),
        V::Snorm8x4 => (4, glow::BYTE, true, false),
        V::Uint16 => (1, glow::UNSIGNED_SHORT, false, true),
        V::Uint16x2 => (2, glow::UNSIGNED_SHORT, false, true),
        V::Uint16x4 => (4, glow::UNSIGNED_SHORT, false, true),
        V::Sint16 => (1, glow::SHORT, false, true),
        V::Sint16x2 => (2, glow::SHORT, false, true),
        V::Sint16x4 => (4, glow::SHORT, false, true),
        V::Unorm16 => (1, glow::UNSIGNED_SHORT, true, false),
        V::Unorm16x2 => (2, glow::UNSIGNED_SHORT, true, false),
        V::Unorm16x4 => (4, glow::UNSIGNED_SHORT, true, false),
        V::Snorm16 => (1, glow::SHORT, true, false),
        V::Snorm16x2 => (2, glow::SHORT, true, false),
        V::Snorm16x4 => (4, glow::SHORT, true, false),
        V::Float16 => (1, glow::HALF_FLOAT, false, false),
        V::Float16x2 => (2, glow::HALF_FLOAT, false, false),
        V::Float16x4 => (4, glow::HALF_FLOAT, false, false),
        V::Float32 => (1, glow::FLOAT, false, false),
        V::Float32x2 => (2, glow::FLOAT, false, false),
        V::Float32x3 => (3, glow::FLOAT, false, false),
        V::Float32x4 => (4, glow::FLOAT, false, false),
        V::Uint32 => (1, glow::UNSIGNED_INT, false, true),
        V::Uint32x2 => (2, glow::UNSIGNED_INT, false, true),
        V::Uint32x3 => (3, glow::UNSIGNED_INT, false, true),
        V::Uint32x4 => (4, glow::UNSIGNED_INT, false, true),
        V::Sint32 => (1, glow::INT, false, true),
        V::Sint32x2 => (2, glow::INT, false, true),
        V::Sint32x3 => (3, glow::INT, false, true),
        V::Sint32x4 => (4, glow::INT, false, true),
        V::Unorm10_10_10_2 => (4, glow::UNSIGNED_INT_2_10_10_10_REV, true, false),
        V::Unorm8x4Bgra => (4, glow::UNSIGNED_BYTE, true, false),
        V::Float64 | V::Float64x2 | V::Float64x3 | V::Float64x4 => return None,
    })
}

fn gl_native_texture(inner: &GlesTextureInner) -> Option<glow::NativeTexture> {
    inner.gl_texture()
}

struct AliasAttachment {
    attachment: u32,
    texture: glow::NativeTexture,
    key: TextureAliasKey,
    target: TextureView,
}

struct ActivePassExec {
    fbo: Option<glow::Framebuffer>,
    fbo_signature: Option<u64>,
    resolve: Vec<(u32, TextureView)>,
    aliases: Vec<AliasAttachment>,
    touched: Vec<Texture>,
    size: (u32, u32),
}

const MAX_TEXTURE_UNITS: usize = 32;
const MAX_VERTEX_BUFFERS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
struct AttribKey {
    pipeline: usize,
    first_instance: u32,
    base_vertex: i32,
    buffer_count: usize,
    buffers: [Option<(Option<glow::NativeBuffer>, u64)>; MAX_VERTEX_BUFFERS],
}

struct ExecState {
    enabled_attribs: u32,
    program: Option<glow::NativeProgram>,
    first_instance: Option<(glow::NativeProgram, u32)>,
    viewport: Option<[i32; 4]>,
    depth_range: Option<[f32; 2]>,
    scissor: Option<[i32; 4]>,
    scissor_enabled: Option<bool>,
    front_face: Option<u32>,
    cull: Option<Option<u32>>,
    depth_test: Option<bool>,
    depth_func: Option<u32>,
    depth_mask: Option<bool>,
    stencil_test: Option<bool>,
    color_mask: Option<[bool; 4]>,
    blend: Option<Option<BlendState>>,
    blend_color: Option<[f32; 4]>,
    active_texture: Option<u32>,
    bound_textures: Vec<Option<Option<glow::NativeTexture>>>,
    bound_samplers: Vec<Option<Option<glow::NativeSampler>>>,
    uniform_binds: Vec<Option<(glow::NativeBuffer, i32, i32)>>,
    storage_binds: Vec<Option<(glow::NativeBuffer, i32, i32)>>,
    array_buffer: Option<Option<glow::NativeBuffer>>,
    element_buffer: Option<Option<glow::NativeBuffer>>,
    attribs: Option<AttribKey>,
    active_pass: Option<ActivePassExec>,
}

impl ExecState {
    fn new(shared: &GlesDeviceShared) -> Self {
        Self {
            enabled_attribs: shared.enabled_attribs.load(Ordering::Acquire),
            program: None,
            first_instance: None,
            viewport: None,
            depth_range: None,
            scissor: None,
            scissor_enabled: None,
            front_face: None,
            cull: None,
            depth_test: None,
            depth_func: None,
            depth_mask: None,
            stencil_test: None,
            color_mask: None,
            blend: None,
            blend_color: None,
            active_texture: None,
            bound_textures: Vec::new(),
            bound_samplers: Vec::new(),
            uniform_binds: Vec::new(),
            storage_binds: Vec::new(),
            array_buffer: None,
            element_buffer: None,
            attribs: None,
            active_pass: None,
        }
    }

    fn invalidate_draw_state(&mut self) {
        self.viewport = None;
        self.depth_range = None;
        self.scissor = None;
        self.scissor_enabled = None;
        self.front_face = None;
        self.cull = None;
        self.depth_test = None;
        self.depth_func = None;
        self.depth_mask = None;
        self.stencil_test = None;
        self.color_mask = None;
        self.blend = None;
        self.blend_color = None;
        self.active_texture = None;
        self.bound_textures.clear();
        self.array_buffer = None;
        self.element_buffer = None;
    }

    fn invalidate_textures(&mut self) {
        self.active_texture = None;
        self.bound_textures.clear();
    }
}

fn acquire_framebuffer(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
) -> Option<(glow::Framebuffer, Option<u64>)> {
    if let Some(entry) = shared
        .pool
        .fbos
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
    {
        return Some((entry.fbo, entry.signature));
    }
    match unsafe { gl.create_framebuffer() } {
        Ok(fbo) => {
            shared.profile.count(&shared.profile.temp_fbos);
            Some((fbo, None))
        }
        Err(err) => {
            shared
                .hub
                .report_oom(format!("GLES create_framebuffer failed: {err}"));
            None
        }
    }
}

fn release_framebuffer(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    fbo: glow::Framebuffer,
    signature: Option<u64>,
) {
    let mut pool = shared.pool.fbos.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < 16 {
        pool.push(PooledFbo { fbo, signature });
    } else {
        drop(pool);
        unsafe { gl.delete_framebuffer(fbo) };
    }
}

fn replace_alias_contents(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    view: &TextureView,
    alias_tex: glow::NativeTexture,
    levels: u32,
    restore_read_fbo: Option<glow::Framebuffer>,
) -> bool {
    let Some(src_tex) = gl_native_texture(&view.texture.inner) else {
        return false;
    };
    let Some((read_fbo, _)) = acquire_framebuffer(shared, gl) else {
        return false;
    };
    unsafe {
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(alias_tex));
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(read_fbo));
        for level in 0..levels {
            let (lw, lh) = view.mip_size(level);
            gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(src_tex),
                (view.base_mip_level + level) as i32,
            );
            gl.read_buffer(glow::COLOR_ATTACHMENT0);
            gl.bind_texture(glow::TEXTURE_2D, Some(alias_tex));
            gl.copy_tex_sub_image_2d(
                glow::TEXTURE_2D,
                level as i32,
                0,
                0,
                0,
                0,
                lw as i32,
                lh as i32,
            );
        }
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, restore_read_fbo);
        gl.bind_texture(glow::TEXTURE_2D, None);
    }
    release_framebuffer(shared, gl, read_fbo, None);
    shared.profile.count(&shared.profile.copies);
    true
}

fn get_or_create_alias(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    view: &TextureView,
    key: TextureAliasKey,
    load_contents: bool,
    restore_read_fbo: Option<glow::Framebuffer>,
) -> Option<(glow::NativeTexture, bool)> {
    let inner = &view.texture.inner;
    if load_contents {
        inner.ensure_levels_initialized(gl, view_level_mask(view));
    }
    let source_gen = inner.generation();
    let existing = inner
        .aliases
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .map(|alias| (alias.texture, alias.generation));
    if let Some((tex, generation)) = existing {
        let touched = if generation == source_gen {
            false
        } else if load_contents {
            let levels = key.mip_count.max(1);
            if !replace_alias_contents(shared, gl, view, tex, levels, restore_read_fbo) {
                return None;
            }
            true
        } else {
            false
        };
        if touched {
            if let Some(alias) = inner
                .aliases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&key)
            {
                alias.generation = source_gen;
            }
        }
        return Some((tex, touched));
    }
    let (internal, _fmt, _ty) = map_gl_internal_format(key.format)?;
    let levels = key.mip_count.max(1);
    let (w, h) = view.mip_size(0);

    let tex = unsafe { gl.create_texture().ok()? };
    shared.profile.count(&shared.profile.temp_textures);
    let filter = if key.format.is_integer_format() {
        glow::NEAREST
    } else {
        glow::LINEAR
    };
    unsafe {
        gl.active_texture(glow::TEXTURE0);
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
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter as i32);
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
            w as i32,
            h as i32,
        );
        gl.bind_texture(glow::TEXTURE_2D, None);
    }
    if load_contents && !replace_alias_contents(shared, gl, view, tex, levels, restore_read_fbo) {
        unsafe { gl.delete_texture(tex) };
        return None;
    }
    let generation = if load_contents { source_gen } else { u64::MAX };
    inner
        .aliases
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            key,
            TextureAlias {
                texture: tex,
                generation,
                level_count: levels,
            },
        );
    Some((tex, true))
}

fn bind_texture_2d(
    state: &mut ExecState,
    gl: &glow::Context,
    unit: u32,
    texture: Option<glow::NativeTexture>,
) -> bool {
    let slot = unit as usize;
    if slot >= MAX_TEXTURE_UNITS {
        return false;
    }
    if state
        .bound_textures
        .get(slot)
        .is_some_and(|entry| *entry == Some(texture))
    {
        return false;
    }
    if state.active_texture != Some(unit) {
        unsafe { gl.active_texture(glow::TEXTURE0 + unit) };
        state.active_texture = Some(unit);
    }
    unsafe { gl.bind_texture(glow::TEXTURE_2D, texture) };
    if state.bound_textures.len() <= slot {
        state.bound_textures.resize(slot + 1, None);
    }
    state.bound_textures[slot] = Some(texture);
    true
}

fn bind_sampler(
    state: &mut ExecState,
    gl: &glow::Context,
    unit: u32,
    sampler: Option<glow::NativeSampler>,
) -> bool {
    let slot = unit as usize;
    if slot >= MAX_TEXTURE_UNITS {
        return false;
    }
    if state
        .bound_samplers
        .get(slot)
        .is_some_and(|entry| *entry == Some(sampler))
    {
        return false;
    }
    unsafe { gl.bind_sampler(unit, sampler) };
    if state.bound_samplers.len() <= slot {
        state.bound_samplers.resize(slot + 1, None);
    }
    state.bound_samplers[slot] = Some(sampler);
    true
}

fn bind_buffer_range_cached(
    state: &mut ExecState,
    gl: &glow::Context,
    target: u32,
    slot: u32,
    buffer: glow::NativeBuffer,
    start: i32,
    len: i32,
) -> bool {
    if slot >= 64 {
        unsafe { gl.bind_buffer_range(target, slot, Some(buffer), start, len) };
        return true;
    }
    let index = slot as usize;
    let is_uniform = target == glow::UNIFORM_BUFFER;
    let cache = if is_uniform {
        &mut state.uniform_binds
    } else {
        &mut state.storage_binds
    };
    if cache.get(index).copied().flatten() == Some((buffer, start, len)) {
        return false;
    }
    unsafe { gl.bind_buffer_range(target, slot, Some(buffer), start, len) };
    if cache.len() <= index {
        cache.resize(index + 1, None);
    }
    cache[index] = Some((buffer, start, len));
    true
}

fn bind_array_buffer(
    state: &mut ExecState,
    gl: &glow::Context,
    buffer: Option<glow::NativeBuffer>,
) -> bool {
    if state.array_buffer == Some(buffer) {
        return false;
    }
    unsafe { gl.bind_buffer(glow::ARRAY_BUFFER, buffer) };
    state.array_buffer = Some(buffer);
    true
}

fn texture_format_gl(format: TextureFormat) -> Option<(u32, u32, u32)> {
    super::resources::map_gl_internal_format(format)
}

fn view_level_mask(view: &TextureView) -> u64 {
    let base = view.base_mip_level.min(63);
    let count = view.mip_level_count.max(1).min(64 - base);
    if count >= 64 {
        u64::MAX
    } else {
        ((1u64 << count) - 1) << base
    }
}

fn level_bit(level: u32) -> u64 {
    if level < 64 {
        1u64 << level
    } else {
        0
    }
}

fn execute_draw(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    state: &mut ExecState,
    rec: &DrawRecord,
) {
    let Some(pipeline_arc) = &rec.pipeline.inner else {
        return;
    };
    let pipeline = &**pipeline_arc;
    let program = &pipeline.program;
    let profile = &shared.profile;
    if profile.enabled() {
        profile.count(&profile.draws);
    }
    if state.program != Some(program.program) {
        if profile.enabled() {
            profile.count(&profile.program_binds);
        }
        unsafe { gl.use_program(Some(program.program)) };
        state.program = Some(program.program);
    }
    // Bind groups: uniform buffers, storage buffers, samplers and textures.
    let mut samplers: [Option<glow::NativeSampler>; MAX_TEXTURE_UNITS] = [None; MAX_TEXTURE_UNITS];
    let mut views: [Option<TextureView>; MAX_TEXTURE_UNITS] = std::array::from_fn(|_| None);
    for bg in &rec.bind_groups {
        if profile.enabled() {
            profile.count(&profile.bind_group_sets);
        }
        let Some(slots) = pipeline
            .pipeline_layout
            .group_infos
            .get(bg.index as usize)
            .and_then(|g| g.as_ref())
        else {
            continue;
        };
        for (slot_info, resource_opt) in slots.iter().zip(bg.group.inner.entries.iter()) {
            let Some(resource) = resource_opt else {
                continue;
            };
            match (slot_info.class, resource) {
                (
                    SlotClass::UniformBuffer,
                    GlesBoundResource::Buffer {
                        buffer,
                        offset,
                        size,
                    },
                ) => {
                    if let Some(buf) = buffer.gl_buffer() {
                        let dyn_off = slot_info
                            .dynamic_index
                            .and_then(|i| bg.dynamic_offsets.get(i as usize).copied())
                            .unwrap_or(0) as u64;
                        let mut start = *offset + dyn_off;
                        let buffer_size = buffer.size;
                        let mut len = if *size == 0 {
                            buffer_size.saturating_sub(start)
                        } else {
                            *size
                        };
                        if start > buffer_size {
                            start = buffer_size;
                        }
                        if len > buffer_size.saturating_sub(start) {
                            len = buffer_size.saturating_sub(start);
                        }
                        let len = len.min(i32::MAX as u64) as i32;
                        let changed = bind_buffer_range_cached(
                            state,
                            gl,
                            glow::UNIFORM_BUFFER,
                            slot_info.slot as u32,
                            buf,
                            start as i32,
                            len,
                        );
                        if changed && profile.enabled() {
                            profile.count(&profile.state_calls);
                        }
                    }
                }
                (
                    SlotClass::StorageBuffer,
                    GlesBoundResource::Buffer {
                        buffer,
                        offset,
                        size,
                    },
                ) => {
                    if let Some(buf) = buffer.gl_buffer() {
                        let dyn_off = slot_info
                            .dynamic_index
                            .and_then(|i| bg.dynamic_offsets.get(i as usize).copied())
                            .unwrap_or(0) as u64;
                        let start = *offset + dyn_off;
                        let len = if *size == 0 {
                            buffer.size.saturating_sub(start)
                        } else {
                            *size
                        };
                        let changed = bind_buffer_range_cached(
                            state,
                            gl,
                            glow::SHADER_STORAGE_BUFFER,
                            slot_info.slot as u32,
                            buf,
                            start.min(i32::MAX as u64) as i32,
                            len.min(i32::MAX as u64) as i32,
                        );
                        if changed && profile.enabled() {
                            profile.count(&profile.state_calls);
                        }
                    }
                }
                (SlotClass::Sampler, GlesBoundResource::Sampler(sampler)) => {
                    let idx = slot_info.slot as usize;
                    if idx < MAX_TEXTURE_UNITS {
                        samplers[idx] = Some(*sampler);
                    }
                }
                (
                    SlotClass::Texture | SlotClass::StorageImage | SlotClass::ExternalTexture,
                    GlesBoundResource::TextureView(view),
                ) => {
                    let idx = slot_info.slot as usize;
                    if idx < MAX_TEXTURE_UNITS {
                        views[idx] = Some(view.clone());
                    }
                }
                _ => {}
            }
        }
    }
    let mut ensured_gl = false;
    for view in views.iter().flatten() {
        if view
            .texture
            .inner
            .ensure_levels_initialized(gl, view_level_mask(view))
        {
            ensured_gl = true;
        }
    }
    if ensured_gl {
        state.invalidate_draw_state();
    }
    // Bind sampler objects to the texture units the program maps to them.
    for (tex_slot, sampler_slot) in program.sampler_map.iter().enumerate() {
        let sampler = sampler_slot.and_then(|s| samplers.get(s as usize).copied().flatten());
        let changed = bind_sampler(state, gl, tex_slot as u32, sampler);
        if changed && profile.enabled() {
            profile.count(&profile.state_calls);
        }
    }
    // Resolve every sampled texture. A full-base view binds the texture directly; sRGB/linear
    // or mip/array view aliases are cached on the source texture and copied only when the
    // source content generation changed.
    let restore_read_fbo = state.active_pass.as_ref().and_then(|p| p.fbo);
    let mut resolved: [Option<glow::NativeTexture>; MAX_TEXTURE_UNITS] = [None; MAX_TEXTURE_UNITS];
    let mut fallback_levels: [Option<(i32, i32)>; MAX_TEXTURE_UNITS] = [None; MAX_TEXTURE_UNITS];
    let mut level_windows: [Option<(u32, u32)>; MAX_TEXTURE_UNITS] = [None; MAX_TEXTURE_UNITS];
    let mut touched_aliases = false;
    for slot in 0..MAX_TEXTURE_UNITS {
        let Some(view) = views[slot].as_ref() else {
            continue;
        };
        // Without texture views GLES can bind a same-format view directly: a full view uses
        // the texture's whole range, and a sampled-only texture's mip subrange points
        // TEXTURE_BASE_LEVEL/MAX_LEVEL at that level (the image mip path on Tizen). Partial
        // mip views of render-attachment textures keep copied single-level aliases: those
        // textures are rendered at other mip levels in the same frame (backdrop blur
        // ping-pongs mips), and mutating their level range is undefined feedback on GLES.
        let same_format = view.format == view.texture.format();
        let full = same_format
            && view.base_mip_level == 0
            && view.mip_level_count >= view.texture.mip_level_count();
        let sampled_only = same_format
            && !view
                .texture
                .usage()
                .contains(crate::TextureUsages::RENDER_ATTACHMENT);
        if full || sampled_only {
            let last_level = view.texture.mip_level_count().saturating_sub(1);
            let base = view.base_mip_level.min(last_level);
            let count = view.mip_level_count.max(1);
            let max = base.saturating_add(count.saturating_sub(1)).min(last_level);
            resolved[slot] = gl_native_texture(&view.texture.inner);
            level_windows[slot] = Some((base, max));
        } else {
            let key = TextureAliasKey {
                format: view.format,
                base_mip: view.base_mip_level,
                mip_count: view.mip_level_count.max(1),
            };
            if let Some((alias, touched)) =
                get_or_create_alias(shared, gl, view, key, true, restore_read_fbo)
            {
                resolved[slot] = Some(alias);
                touched_aliases |= touched;
                if !touched {
                    // Cached alias creation may have used unit 0 on an earlier draw.
                    if state.bound_textures.get(slot).is_some() {
                        // no external texture bind happened when untouched
                    }
                }
            } else {
                resolved[slot] = gl_native_texture(&view.texture.inner);
                fallback_levels[slot] = Some((
                    view.base_mip_level as i32,
                    (view.base_mip_level + view.mip_level_count.saturating_sub(1)) as i32,
                ));
            }
        }
    }
    if touched_aliases {
        state.invalidate_textures();
    }
    // Bind only after every alias is resolved: alias creation uses texture unit 0 and would
    // otherwise clobber a unit already bound in this draw.
    for slot in 0..MAX_TEXTURE_UNITS {
        let Some(tex) = resolved[slot] else { continue };
        let changed = bind_texture_2d(state, gl, slot as u32, Some(tex));
        let levels_changed = fallback_levels[slot].is_some();
        if let Some((base, max)) = fallback_levels[slot] {
            unsafe {
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_BASE_LEVEL, base);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, max);
            }
        }
        let mut window_changed = false;
        if let (Some((base, max)), Some(view)) = (level_windows[slot], views[slot].as_ref()) {
            let inner = &view.texture.inner;
            let packed = ((base as u64) << 32) | u64::from(max);
            if inner.sampled_levels.load(Ordering::Acquire) != packed {
                if state.active_texture != Some(slot as u32) {
                    unsafe { gl.active_texture(glow::TEXTURE0 + slot as u32) };
                    state.active_texture = Some(slot as u32);
                }
                unsafe {
                    gl.tex_parameter_i32(
                        glow::TEXTURE_2D,
                        glow::TEXTURE_BASE_LEVEL,
                        base as i32,
                    );
                    gl.tex_parameter_i32(
                        glow::TEXTURE_2D,
                        glow::TEXTURE_MAX_LEVEL,
                        max as i32,
                    );
                }
                inner.sampled_levels.store(packed, Ordering::Release);
                window_changed = true;
            }
        }
        if (changed || levels_changed || window_changed) && profile.enabled() {
            profile.count(&profile.state_calls);
        }
    }

    unsafe {
        let vp = [
            rec.viewport[0] as i32,
            rec.viewport[1] as i32,
            rec.viewport[2].max(0.0) as i32,
            rec.viewport[3].max(0.0) as i32,
        ];
        if state.viewport != Some(vp) {
            gl.viewport(vp[0], vp[1], vp[2], vp[3]);
            state.viewport = Some(vp);
        }
        let dr = [rec.viewport[4], rec.viewport[5]];
        if state.depth_range != Some(dr) {
            gl.depth_range_f32(dr[0], dr[1]);
            state.depth_range = Some(dr);
        }
        let sc = [
            rec.scissor[0] as i32,
            rec.scissor[1] as i32,
            rec.scissor[2] as i32,
            rec.scissor[3] as i32,
        ];
        if state.scissor != Some(sc) {
            gl.scissor(sc[0], sc[1], sc[2], sc[3]);
            state.scissor = Some(sc);
        }
        if state.scissor_enabled != Some(true) {
            gl.enable(glow::SCISSOR_TEST);
            state.scissor_enabled = Some(true);
        }
        let front_face = match pipeline.front_face {
            // Mirror old wgpu-hal GLES: ADJUST_COORDINATE_SPACE flips Y in clip space.
            FrontFace::Cw => glow::CCW,
            FrontFace::Ccw => glow::CW,
        };
        if state.front_face != Some(front_face) {
            gl.front_face(front_face);
            state.front_face = Some(front_face);
        }
        let cull = pipeline.cull_mode.map(|cull| match cull {
            Face::Front => glow::FRONT,
            Face::Back => glow::BACK,
        });
        if state.cull != Some(cull) {
            if let Some(face) = cull {
                gl.enable(glow::CULL_FACE);
                gl.cull_face(face);
            } else {
                gl.disable(glow::CULL_FACE);
            }
            state.cull = Some(cull);
        }
        let depth_enabled = pipeline.depth_stencil.is_some();
        if state.depth_test != Some(depth_enabled) {
            if depth_enabled {
                gl.enable(glow::DEPTH_TEST);
            } else {
                gl.disable(glow::DEPTH_TEST);
            }
            state.depth_test = Some(depth_enabled);
        }
        if let Some(ds) = &pipeline.depth_stencil {
            let func = map_compare(ds.depth_compare.unwrap_or_default());
            if state.depth_func != Some(func) {
                gl.depth_func(func);
                state.depth_func = Some(func);
            }
            let mask = ds.depth_write_enabled.unwrap_or_default();
            if state.depth_mask != Some(mask) {
                gl.depth_mask(mask);
                state.depth_mask = Some(mask);
            }
        } else if state.depth_mask != Some(true) {
            gl.depth_mask(true);
            state.depth_mask = Some(true);
        }
        if state.stencil_test != Some(false) {
            gl.disable(glow::STENCIL_TEST);
            state.stencil_test = Some(false);
        }
        let color_mask = match pipeline.color_targets.first().and_then(|t| t.as_ref()) {
            Some(t) => [
                t.write_mask.contains(ColorWrites::RED),
                t.write_mask.contains(ColorWrites::GREEN),
                t.write_mask.contains(ColorWrites::BLUE),
                t.write_mask.contains(ColorWrites::ALPHA),
            ],
            None => [true, true, true, true],
        };
        if state.color_mask != Some(color_mask) {
            gl.color_mask(color_mask[0], color_mask[1], color_mask[2], color_mask[3]);
            state.color_mask = Some(color_mask);
        }
        let blend = pipeline
            .color_targets
            .first()
            .and_then(|t| t.as_ref())
            .and_then(|t| t.blend);
        if state.blend != Some(blend) {
            apply_blend_state(gl, blend);
            state.blend = Some(blend);
        }
        let blend_color = [
            rec.blend_constant.r as f32,
            rec.blend_constant.g as f32,
            rec.blend_constant.b as f32,
            rec.blend_constant.a as f32,
        ];
        if state.blend_color != Some(blend_color) {
            gl.blend_color(
                blend_color[0],
                blend_color[1],
                blend_color[2],
                blend_color[3],
            );
            state.blend_color = Some(blend_color);
        }
    }

    // Vertex attributes.
    let (first_instance, base_vertex) = match &rec.draw {
        DrawKind::Arrays { first_instance, .. } => (*first_instance, 0),
        DrawKind::Indexed {
            first_instance,
            base_vertex,
            ..
        } => (*first_instance, *base_vertex),
        _ => (0, 0),
    };
    let cacheable = rec.vertex_buffers.len() <= MAX_VERTEX_BUFFERS;
    let mut attrib_key = AttribKey {
        pipeline: Arc::as_ptr(pipeline_arc) as usize,
        first_instance,
        base_vertex,
        buffer_count: rec.vertex_buffers.len(),
        buffers: [None; MAX_VERTEX_BUFFERS],
    };
    if cacheable {
        for (slot, vb) in rec.vertex_buffers.iter().enumerate() {
            attrib_key.buffers[slot] = vb.as_ref().map(|vb| (vb.buffer.gl_buffer(), vb.offset));
        }
    }
    let attribs_hit = cacheable && state.attribs == Some(attrib_key);
    if !attribs_hit {
        let mut used_attribs = 0u32;
        let mut ok = true;
        for (slot, layout_opt) in pipeline.vertex_buffers.iter().enumerate() {
            let Some(layout) = layout_opt else { continue };
            let Some(vb) = rec.vertex_buffers.get(slot).and_then(|v| v.as_ref()) else {
                continue;
            };
            let Some(buf) = vb.buffer.gl_buffer() else {
                ok = false;
                break;
            };
            if bind_array_buffer(state, gl, Some(buf)) && profile.enabled() {
                profile.count(&profile.state_calls);
            }
            let signed_base_offset = vb.offset as i64
                + if layout.step_mode == VertexStepMode::Instance {
                    first_instance as i64 * layout.array_stride as i64
                } else {
                    base_vertex as i64 * layout.array_stride as i64
                };
            let base_offset = signed_base_offset.max(0) as u64;
            for attr in &layout.attributes {
                let Some((count, ty, normalized, integer)) = vertex_format(attr.format) else {
                    ok = false;
                    break;
                };
                let location = attr.shader_location;
                used_attribs |= 1u32.checked_shl(location).unwrap_or(0);
                let offset = (base_offset + attr.offset).min(i32::MAX as u64) as i32;
                let stride = layout.array_stride.min(i32::MAX as u64) as i32;
                unsafe {
                    if integer {
                        gl.vertex_attrib_pointer_i32(location, count, ty, stride, offset);
                    } else {
                        gl.vertex_attrib_pointer_f32(
                            location, count, ty, normalized, stride, offset,
                        );
                    }
                    gl.vertex_attrib_divisor(
                        location,
                        if layout.step_mode == VertexStepMode::Instance {
                            1
                        } else {
                            0
                        },
                    );
                    gl.enable_vertex_attrib_array(location);
                }
            }
            if !ok {
                break;
            }
        }
        // Disable stale attributes from earlier draws.
        let previous_attribs = state.enabled_attribs;
        let mut stale = previous_attribs & !used_attribs;
        while stale != 0 {
            let idx = stale.trailing_zeros();
            unsafe { gl.disable_vertex_attrib_array(idx) };
            stale &= !(1u32 << idx);
        }
        state.enabled_attribs = used_attribs;
        shared
            .enabled_attribs
            .store(used_attribs, Ordering::Release);
        state.attribs = if ok && cacheable {
            Some(attrib_key)
        } else {
            None
        };
        if profile.enabled() {
            profile.count(&profile.state_calls);
        }
        if !ok {
            return;
        }
    }

    if let Some(loc) = &program.first_instance_location {
        let key = (program.program, first_instance);
        if state.first_instance != Some(key) {
            unsafe { gl.uniform_1_u32(Some(loc), first_instance) };
            state.first_instance = Some(key);
        }
    }

    let mode = map_topology(pipeline.topology);
    if super::gles_log_enabled() {
        let err = unsafe { gl.get_error() };
        eprintln!(
            "rune: gles draw {:?} vp={:?} sc={:?} attribs=0x{:x} groups={} err_before=0x{:x}",
            pipeline.label,
            rec.viewport,
            rec.scissor,
            state.enabled_attribs,
            rec.bind_groups.len(),
            err
        );
    }
    match &rec.draw {
        DrawKind::Arrays {
            first_vertex,
            vertex_count,
            instance_count,
            ..
        } => {
            if *instance_count > 0 && *vertex_count > 0 {
                unsafe {
                    gl.draw_arrays_instanced(
                        mode,
                        *first_vertex as i32,
                        *vertex_count as i32,
                        *instance_count as i32,
                    );
                    if super::gles_log_enabled() {
                        let e = gl.get_error();
                        if e != glow::NO_ERROR {
                            eprintln!("rune: gles draw_array error 0x{e:x} {:?}", pipeline.label);
                        }
                    }
                }
            }
        }
        DrawKind::Indexed {
            first_index,
            index_count,
            instance_count,
            ..
        } => {
            if *instance_count == 0 || *index_count == 0 {
                return;
            }
            let Some(idx) = &rec.index_buffer else { return };
            let Some(ibuf) = idx.buffer.gl_buffer() else {
                return;
            };
            let index_size = idx.format.byte_size() as u64;
            let offset = idx.offset + *first_index as u64 * index_size;
            let (itype, elem_bytes) = match idx.format {
                IndexFormat::Uint16 => (glow::UNSIGNED_SHORT, 2u64),
                IndexFormat::Uint32 => (glow::UNSIGNED_INT, 4u64),
            };
            let _ = elem_bytes;
            if state.element_buffer != Some(Some(ibuf)) {
                unsafe { gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ibuf)) };
                state.element_buffer = Some(Some(ibuf));
            }
            unsafe {
                gl.draw_elements_instanced(
                    mode,
                    *index_count as i32,
                    itype,
                    offset as i32,
                    *instance_count as i32,
                );
                if super::gles_log_enabled() {
                    let e = gl.get_error();
                    if e != glow::NO_ERROR {
                        eprintln!("rune: gles draw_indexed error 0x{e:x} {:?}", pipeline.label);
                    }
                }
            }
        }
        DrawKind::ArraysIndirect { .. } | DrawKind::IndexedIndirect { .. } => {
            // Indirect draws are not used by the Rune UI; direct instanced draws are the hot path.
        }
    }
}

fn attach_texture_to_fbo(
    gl: &glow::Context,
    fbo: glow::Framebuffer,
    attachment: u32,
    tex: glow::NativeTexture,
    level: u32,
) -> bool {
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            attachment,
            glow::TEXTURE_2D,
            Some(tex),
            level as i32,
        );
    }
    true
}

fn begin_render_pass_exec(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    rec: &PassRecord,
) -> Option<ActivePassExec> {
    shared.profile.count(&shared.profile.passes);
    let mut size = (0u32, 0u32);
    for att in rec.color_attachments.iter().flatten() {
        if size.0 == 0 {
            size = att.view.target_size();
        }
    }
    if let Some(ds) = &rec.depth_stencil_attachment {
        if size.0 == 0 {
            size = ds.view.target_size();
        }
    }

    let (fbo, mut fbo_signature) = acquire_framebuffer(shared, gl)?;
    let mut buffers = Vec::new();
    let mut resolve = Vec::new();
    let mut aliases: Vec<AliasAttachment> = Vec::new();
    let mut touched: Vec<Texture> = Vec::new();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    use std::hash::{Hash, Hasher};
    let mut failed = false;
    for (i, att) in rec.color_attachments.iter().enumerate() {
        if let Some(att) = att {
            let (tex, level) = if att.view.format != att.view.texture.format() {
                let load_contents = matches!(att.ops.load, LoadOp::Load);
                let key = TextureAliasKey {
                    format: att.view.format,
                    base_mip: att.view.base_mip_level,
                    mip_count: 1,
                };
                let Some((alias, _)) =
                    get_or_create_alias(shared, gl, &att.view, key, load_contents, None)
                else {
                    shared
                        .hub
                        .report_validation("GLES render pass color alias failed");
                    failed = true;
                    break;
                };
                aliases.push(AliasAttachment {
                    attachment: i as u32,
                    texture: alias,
                    key,
                    target: att.view.clone(),
                });
                (alias, 0)
            } else {
                let Some(tex) = gl_native_texture(&att.view.texture.inner) else {
                    shared
                        .hub
                        .report_validation("GLES render pass color attachment has no texture");
                    failed = true;
                    break;
                };
                if matches!(att.ops.load, LoadOp::Load) {
                    att.view
                        .texture
                        .inner
                        .ensure_levels_initialized(gl, level_bit(att.view.base_mip_level));
                }
                att.view
                    .texture
                    .inner
                    .mark_levels_initialized(level_bit(att.view.base_mip_level));
                touched.push(att.view.texture.clone());
                (tex, att.view.base_mip_level)
            };
            let (w, h) = att.view.target_size();
            (
                i,
                tex,
                level,
                att.view.format,
                w,
                h,
                if let Some(rt) = &att.resolve_target {
                    Some((rt.texture.width(), rt.texture.height()))
                } else {
                    None
                },
            )
                .hash(&mut hasher);
            if !attach_texture_to_fbo(gl, fbo, glow::COLOR_ATTACHMENT0 + i as u32, tex, level) {
                shared
                    .hub
                    .report_validation("GLES render pass color attachment has no texture");
                failed = true;
                break;
            }
            buffers.push(glow::COLOR_ATTACHMENT0 + i as u32);
            if let Some(rt) = &att.resolve_target {
                resolve.push((i as u32, rt.clone()));
            }
        }
    }
    if !failed {
        if let Some(ds) = &rec.depth_stencil_attachment {
            let attachment = if ds.view.format.has_stencil_aspect() {
                glow::DEPTH_STENCIL_ATTACHMENT
            } else {
                glow::DEPTH_ATTACHMENT
            };
            if let Some(tex) = gl_native_texture(&ds.view.texture.inner) {
                let needs_load = ds
                    .depth_ops
                    .is_some_and(|o| matches!(o.load, LoadOp::Load))
                    || ds
                        .stencil_ops
                        .is_some_and(|o| matches!(o.load, LoadOp::Load));
                if needs_load {
                    ds.view.texture.inner.ensure_levels_initialized(
                        gl,
                        level_bit(ds.view.base_mip_level),
                    );
                }
                let (w, h) = ds.view.target_size();
                (0x8000u32, tex, ds.view.base_mip_level, ds.view.format, w, h).hash(&mut hasher);
                if !attach_texture_to_fbo(gl, fbo, attachment, tex, ds.view.base_mip_level) {
                    shared
                        .hub
                        .report_validation("GLES render pass depth attachment has no texture");
                    failed = true;
                } else {
                    ds.view
                        .texture
                        .inner
                        .mark_levels_initialized(level_bit(ds.view.base_mip_level));
                    touched.push(ds.view.texture.clone());
                }
            } else {
                shared
                    .hub
                    .report_validation("GLES render pass depth attachment has no texture");
                failed = true;
            }
        }
    }
    if failed {
        release_framebuffer(shared, gl, fbo, None);
        return None;
    }
    let signature = hasher.finish();
    unsafe {
        if !buffers.is_empty() {
            gl.draw_buffers(&buffers);
        } else {
            gl.draw_buffers(&[glow::NONE]);
        }
        if fbo_signature != Some(signature) {
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                gl.delete_framebuffer(fbo);
                shared
                    .hub
                    .report_internal(format!("GLES framebuffer incomplete: 0x{status:x}"));
                return None;
            }
            fbo_signature = Some(signature);
        }
        gl.viewport(0, 0, size.0 as i32, size.1 as i32);
        gl.disable(glow::SCISSOR_TEST);
        gl.color_mask(true, true, true, true);
    }
    for (i, att) in rec.color_attachments.iter().enumerate() {
        let Some(att) = att else { continue };
        if let LoadOp::Clear(c) = att.ops.load {
            unsafe {
                gl.clear_buffer_f32_slice(
                    glow::COLOR,
                    i as u32,
                    &[c.r as f32, c.g as f32, c.b as f32, c.a as f32],
                );
            }
        }
    }
    if let Some(ds) = &rec.depth_stencil_attachment {
        if let Some(ops) = ds.depth_ops {
            if let LoadOp::Clear(d) = ops.load {
                unsafe {
                    gl.depth_mask(true);
                    gl.clear_depth(d as f64);
                    gl.clear(glow::DEPTH_BUFFER_BIT);
                }
            }
        }
        if let Some(ops) = ds.stencil_ops {
            if let LoadOp::Clear(s) = ops.load {
                unsafe {
                    gl.clear_stencil(s as i32);
                    gl.clear(glow::STENCIL_BUFFER_BIT);
                }
            }
        }
    }
    Some(ActivePassExec {
        fbo: Some(fbo),
        fbo_signature,
        resolve,
        aliases,
        touched,
        size,
    })
}

fn end_render_pass_exec(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    exec: &mut ActivePassExec,
) {
    // Resolve attachments: blit each drawn target to its resolve target.
    unsafe { gl.disable(glow::SCISSOR_TEST) };
    for (index, target) in exec.resolve.clone() {
        let Some((resolve_fbo, _)) = acquire_framebuffer(shared, gl) else {
            continue;
        };
        let Some(target_tex) = gl_native_texture(&target.texture.inner) else {
            release_framebuffer(shared, gl, resolve_fbo, None);
            continue;
        };
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, exec.fbo);
            gl.read_buffer(glow::COLOR_ATTACHMENT0 + index);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(resolve_fbo));
            gl.framebuffer_texture_2d(
                glow::DRAW_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(target_tex),
                target.base_mip_level as i32,
            );
            gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            gl.blit_framebuffer(
                0,
                0,
                exec.size.0 as i32,
                exec.size.1 as i32,
                0,
                0,
                target.target_size().0 as i32,
                target.target_size().1 as i32,
                glow::COLOR_BUFFER_BIT,
                glow::NEAREST,
            );
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        shared.profile.count(&shared.profile.copies);
        release_framebuffer(shared, gl, resolve_fbo, None);
        target
            .texture
            .inner
            .mark_levels_initialized(level_bit(target.base_mip_level));
        target.texture.inner.touch();
    }
    if let Some(fbo) = exec.fbo {
        for alias in &exec.aliases {
            let Some(target_tex) = gl_native_texture(&alias.target.texture.inner) else {
                continue;
            };
            let (w, h) = alias.target.target_size();
            unsafe {
                gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(fbo));
                gl.read_buffer(glow::COLOR_ATTACHMENT0 + alias.attachment);
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(target_tex));
                gl.copy_tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    alias.target.base_mip_level as i32,
                    0,
                    0,
                    0,
                    0,
                    w as i32,
                    h as i32,
                );
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            alias
                .target
                .texture
                .inner
                .mark_levels_initialized(level_bit(alias.target.base_mip_level));
            let new_generation = alias.target.texture.inner.touch();
            if let Some(entry) = alias
                .target
                .texture
                .inner
                .aliases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&alias.key)
            {
                entry.generation = new_generation;
            }
            shared.profile.count(&shared.profile.copies);
        }
        unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, None) };
        release_framebuffer(shared, gl, fbo, exec.fbo_signature);
    }
    for tex in exec.touched.drain(..) {
        tex.inner.touch();
    }
    exec.aliases.clear();
    exec.resolve.clear();
    exec.fbo = None;
}

pub(crate) fn upload_texture_rows(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    texture: &TextureView,
    mip: u32,
    origin: Origin3d,
    size: Extent3d,
    data: &[u8],
    bytes_per_row: Option<u32>,
    rows_per_image: Option<u32>,
) {
    texture.texture.inner.touch();
    shared
        .profile
        .add(&shared.profile.upload_bytes, data.len() as u64);
    let Some(tex) = gl_native_texture(&texture.texture.inner) else {
        return;
    };
    let Some((_internal, format, ty)) = texture_format_gl(texture.format) else {
        return;
    };

    let bx = texture.format.block_copy_size(None).unwrap_or(4);
    let width = size.width.max(1);
    let height = size.height.max(1);
    let row_bytes = (width * bx) as usize;
    let stride = bytes_per_row.map(|b| b as usize).unwrap_or(row_bytes);
    unsafe {
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
        if stride == row_bytes || height <= 1 {
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            let needed = (row_bytes * height as usize).min(data.len());
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                mip as i32,
                origin.x as i32,
                origin.y as i32,
                width as i32,
                height as i32,
                format,
                ty,
                glow::PixelUnpackData::Slice(Some(&data[..needed])),
            );
        } else if stride % bx as usize == 0 {
            let row_len = (stride / bx as usize) as i32;
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, row_len);
            let needed = (stride * (height as usize - 1) + row_bytes).min(data.len());
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                mip as i32,
                origin.x as i32,
                origin.y as i32,
                width as i32,
                height as i32,
                format,
                ty,
                glow::PixelUnpackData::Slice(Some(&data[..needed])),
            );
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
        } else {
            for row in 0..height as usize {
                let start = row * stride;
                if start + row_bytes > data.len() {
                    break;
                }
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    mip as i32,
                    origin.x as i32,
                    (origin.y as usize + row) as i32,
                    width as i32,
                    1,
                    format,
                    ty,
                    glow::PixelUnpackData::Slice(Some(&data[start..start + row_bytes])),
                );
            }
        }
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        gl.bind_texture(glow::TEXTURE_2D, None);
    }
    let _ = rows_per_image;
}

fn execute_upload_commands(shared: &Arc<GlesDeviceShared>, commands: &mut Vec<Command>) {
    let profile = &shared.profile;
    let started = profile.enabled().then(std::time::Instant::now);
    for command in commands.drain(..) {
        let Command::CopyBufferToTexture {
            source,
            layout,
            destination,
            destination_mip,
            destination_origin,
            copy_size,
        } = command
        else {
            continue;
        };
        let row_bytes = layout.bytes_per_row.unwrap_or(
            copy_size.width * destination.format.block_copy_size(None).unwrap_or(4),
        );
        let height = copy_size.height.max(1);
        let total_bytes = row_bytes as usize * height as usize;
        let bytes = source.read_bytes(layout.offset, total_bytes as u64);
        let inner = &destination.texture.inner;
        let bit = level_bit(destination_mip);
        let level_w = (inner.size.width.max(1) >> destination_mip.min(31)).max(1);
        let level_h = (inner.size.height.max(1) >> destination_mip.min(31)).max(1);
        let full = destination_origin.x == 0
            && destination_origin.y == 0
            && destination_origin.z == 0
            && copy_size.width >= level_w
            && copy_size.height >= level_h
            && copy_size.depth_or_array_layers >= 1;
        if !full && bit != 0 {
            if let Ok(gl_lock) = shared.lock_gl() {
                inner.ensure_levels_initialized(&gl_lock, bit);
            }
        }
        let stride = layout.bytes_per_row.map(|b| b as usize).unwrap_or(row_bytes as usize);
        const BAND_BYTES: usize = 256 * 1024;
        let band_rows = if stride == 0 {
            height
        } else {
            ((BAND_BYTES / stride).max(1) as u32).min(height)
        };
        if copy_size.depth_or_array_layers > 1 || band_rows >= height {
            let Ok(gl_lock) = shared.lock_gl() else {
                continue;
            };
            upload_texture_rows(
                shared,
                &gl_lock,
                &destination,
                destination_mip,
                destination_origin,
                copy_size,
                &bytes,
                layout.bytes_per_row,
                layout.rows_per_image,
            );
            drop(gl_lock);
        } else {
            let mut y = 0u32;
            while y < height {
                let rows = band_rows.min(height - y);
                let start = y as usize * stride;
                let end = ((y + rows) as usize * stride).min(bytes.len());
                if start >= end {
                    break;
                }
                let Ok(gl_lock) = shared.lock_gl() else {
                    break;
                };
                upload_texture_rows(
                    shared,
                    &gl_lock,
                    &destination,
                    destination_mip,
                    Origin3d {
                        x: destination_origin.x,
                        y: destination_origin.y.saturating_add(y),
                        z: destination_origin.z,
                    },
                    Extent3d {
                        width: copy_size.width,
                        height: rows,
                        depth_or_array_layers: 1,
                    },
                    &bytes[start..end],
                    layout.bytes_per_row,
                    layout.rows_per_image,
                );
                drop(gl_lock);
                y += rows;
                if y < height {
                    shared.throttle_background_upload();
                }
            }
        }
        if full && bit != 0 {
            inner.mark_levels_initialized(bit);
        }
    }
    if let Some(start) = started {
        profile.add(&profile.exec_ns, start.elapsed().as_nanos() as u64);
    }
}

pub(crate) fn execute_commands(
    shared: &Arc<GlesDeviceShared>,
    commands: &mut Vec<Command>,
) {
    if !commands.is_empty()
        && commands
            .iter()
            .all(|c| matches!(c, Command::CopyBufferToTexture { .. }))
    {
        execute_upload_commands(shared, commands);
        return;
    }
    let profile = &shared.profile;
    let wait_start = profile.enabled().then(std::time::Instant::now);
    let Ok(gl_lock) = shared.lock_gl() else {
        return;
    };
    let exec_start = wait_start.map(|start| {
        let now = std::time::Instant::now();
        profile.add(
            &profile.lock_wait_ns,
            now.saturating_duration_since(start).as_nanos() as u64,
        );
        now
    });
    let gl = &shared.context.glow;
    let mut state = ExecState::new(shared);
    let mut deferred_callbacks: Vec<
        Box<dyn FnOnce(Result<(), BufferAsyncError>) + Send + 'static>,
    > = Vec::new();
    for command in commands.drain(..) {
        match command {
            Command::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            } => {
                let bytes = source.read_bytes(source_offset, size);
                destination.write_bytes_current(gl, destination_offset, &bytes);
                state.invalidate_draw_state();
            }
            Command::ClearBuffer {
                buffer,
                offset,
                size,
            } => {
                let len = size.unwrap_or_else(|| buffer.size.saturating_sub(offset));
                let zeros = vec![0u8; len as usize];
                buffer.write_bytes_current(gl, offset, &zeros);
                state.invalidate_draw_state();
            }
            Command::ClearTexture { texture, range } => {
                let Some(tex) = texture.inner.gl_texture() else {
                    continue;
                };
                texture
                    .inner
                    .ensure_levels_initialized(gl, texture.inner.levels_mask());
                let Some((fbo, _)) = acquire_framebuffer(shared, gl) else {
                    continue;
                };
                let levels = if range.mip_level_count == Some(1) || range.mip_level_count == Some(0)
                {
                    (range.base_mip_level..=range.base_mip_level).collect::<Vec<_>>()
                } else {
                    (range.base_mip_level..texture.mip_level_count()).collect()
                };
                let layer_end = match range.array_layer_count {
                    Some(n) => range.base_array_layer.saturating_add(n),
                    None => texture.depth_or_array_layers(),
                };
                let layers = range.base_array_layer..layer_end;
                for mip in levels {
                    for _layer in layers.clone() {
                        unsafe {
                            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                            gl.framebuffer_texture_2d(
                                glow::FRAMEBUFFER,
                                glow::COLOR_ATTACHMENT0,
                                glow::TEXTURE_2D,
                                Some(tex),
                                mip as i32,
                            );
                            gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
                            gl.color_mask(true, true, true, true);
                            gl.disable(glow::SCISSOR_TEST);
                            gl.clear_color(0.0, 0.0, 0.0, 0.0);
                            gl.clear(glow::COLOR_BUFFER_BIT);
                        }
                    }
                }
                unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, None) };
                release_framebuffer(shared, gl, fbo, None);
                texture.inner.touch();
                state.invalidate_draw_state();
            }
            Command::CopyBufferToTexture {
                source,
                layout,
                destination,
                destination_mip,
                destination_origin,
                copy_size,
            } => {
                let row_bytes = layout.bytes_per_row.unwrap_or(
                    copy_size.width * destination.format.block_copy_size(None).unwrap_or(4),
                );
                let height = copy_size.height.max(1) as usize;
                let total_bytes = row_bytes as usize * height;
                let bytes = source.read_bytes(layout.offset, total_bytes as u64);
                let inner = &destination.texture.inner;
                let bit = level_bit(destination_mip);
                let level_w = (inner.size.width.max(1) >> destination_mip.min(31)).max(1);
                let level_h = (inner.size.height.max(1) >> destination_mip.min(31)).max(1);
                let full = destination_origin.x == 0
                    && destination_origin.y == 0
                    && destination_origin.z == 0
                    && copy_size.width >= level_w
                    && copy_size.height >= level_h
                    && copy_size.depth_or_array_layers >= 1;
                if !full && bit != 0 {
                    inner.ensure_levels_initialized(gl, bit);
                }
                upload_texture_rows(
                    shared,
                    gl,
                    &destination,
                    destination_mip,
                    destination_origin,
                    copy_size,
                    &bytes,
                    Some(layout.bytes_per_row.unwrap_or(row_bytes)),
                    layout.rows_per_image,
                );
                if full && bit != 0 {
                    inner.mark_levels_initialized(bit);
                }
                state.invalidate_draw_state();
            }
            Command::CopyTextureToBuffer {
                source,
                source_mip,
                source_origin,
                destination,
                layout,
                copy_size,
            } => {
                let Some(tex) = gl_native_texture(&source.texture.inner) else {
                    continue;
                };
                source
                    .texture
                    .inner
                    .ensure_levels_initialized(gl, level_bit(source_mip));
                let Some((_internal, format, ty)) = texture_format_gl(source.format) else {
                    continue;
                };
                let Some((fbo, _)) = acquire_framebuffer(shared, gl) else {
                    continue;
                };
                let bx = source.format.block_copy_size(None).unwrap_or(4);
                let width = copy_size.width.max(1);
                let height = copy_size.height.max(1);
                let row_bytes = (width * bx) as usize;
                let mut pixels = vec![0u8; row_bytes * height as usize];
                unsafe {
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                    gl.framebuffer_texture_2d(
                        glow::FRAMEBUFFER,
                        glow::COLOR_ATTACHMENT0,
                        glow::TEXTURE_2D,
                        Some(tex),
                        source_mip as i32,
                    );
                    gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
                    gl.read_buffer(glow::COLOR_ATTACHMENT0);
                    gl.disable(glow::SCISSOR_TEST);
                    gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
                    gl.read_pixels(
                        source_origin.x as i32,
                        source_origin.y as i32,
                        width as i32,
                        height as i32,
                        format,
                        ty,
                        glow::PixelPackData::Slice(Some(&mut pixels)),
                    );
                    gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                }
                release_framebuffer(shared, gl, fbo, None);
                let dst_stride = layout
                    .bytes_per_row
                    .map(|b| b as usize)
                    .unwrap_or(row_bytes);
                if dst_stride == row_bytes {
                    destination.write_bytes_current(gl, layout.offset, &pixels);
                } else {
                    for row in 0..height as usize {
                        destination.write_bytes_current(
                            gl,
                            layout.offset + (row * dst_stride) as u64,
                            &pixels[row * row_bytes..(row + 1) * row_bytes],
                        );
                    }
                }
                state.invalidate_draw_state();
            }
            Command::CopyTextureToTexture {
                source,
                source_mip,
                source_origin,
                destination,
                destination_mip,
                destination_origin,
                copy_size,
            } => {
                let (Some(src), Some(dst)) = (
                    gl_native_texture(&source.texture.inner),
                    gl_native_texture(&destination.texture.inner),
                ) else {
                    continue;
                };
                source
                    .texture
                    .inner
                    .ensure_levels_initialized(gl, level_bit(source_mip));
                destination
                    .texture
                    .inner
                    .ensure_levels_initialized(gl, level_bit(destination_mip));
                let Some((read_fbo, _)) = acquire_framebuffer(shared, gl) else {
                    continue;
                };
                let (w, h) = (
                    copy_size.width.max(1) as i32,
                    copy_size.height.max(1) as i32,
                );
                if super::gles_log_enabled() {
                    eprintln!(
                        "rune: gles copy_tex src=({}x{} {:?} m{}) dst=({}x{} {:?} m{}) from=({},{}) to=({},{}) size=({},{})",
                        source.texture.width(),
                        source.texture.height(),
                        source.format,
                        source.texture.mip_level_count(),
                        destination.texture.width(),
                        destination.texture.height(),
                        destination.format,
                        destination.texture.mip_level_count(),
                        source_origin.x,
                        source_origin.y,
                        destination_origin.x,
                        destination_origin.y,
                        copy_size.width,
                        copy_size.height,
                    );
                }
                unsafe {
                    gl.disable(glow::SCISSOR_TEST);
                    gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(read_fbo));
                    gl.framebuffer_texture_2d(
                        glow::READ_FRAMEBUFFER,
                        glow::COLOR_ATTACHMENT0,
                        glow::TEXTURE_2D,
                        Some(src),
                        source_mip as i32,
                    );
                    gl.read_buffer(glow::COLOR_ATTACHMENT0);
                    gl.active_texture(glow::TEXTURE0);
                    gl.bind_texture(glow::TEXTURE_2D, Some(dst));
                    gl.copy_tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        destination_mip as i32,
                        destination_origin.x as i32,
                        destination_origin.y as i32,
                        source_origin.x as i32,
                        source_origin.y as i32,
                        w,
                        h,
                    );
                    if super::gles_log_enabled() {
                        let e = gl.get_error();
                        if e != glow::NO_ERROR {
                            eprintln!("rune: gles copy_tex error 0x{e:x}");
                        }
                    }
                    gl.bind_texture(glow::TEXTURE_2D, None);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                }
                release_framebuffer(shared, gl, read_fbo, None);
                destination.texture.inner.touch();
                profile.count(&profile.copies);
                state.invalidate_draw_state();
            }
            Command::BeginRenderPass(rec) => {
                if let Some(mut old) = state.active_pass.take() {
                    end_render_pass_exec(shared, gl, &mut old);
                }
                state.invalidate_draw_state();
                state.active_pass = begin_render_pass_exec(shared, gl, &rec);
            }
            Command::Draw(rec) => {
                execute_draw(shared, gl, &mut state, &rec);
            }
            Command::EndRenderPass => {
                if let Some(mut exec) = state.active_pass.take() {
                    end_render_pass_exec(shared, gl, &mut exec);
                }
                state.invalidate_draw_state();
            }
            Command::MapBufferOnSubmit {
                buffer,
                offset,
                size,
                callback,
            } => {
                let _ = buffer.read_bytes(offset, size);
                deferred_callbacks.push(callback);
            }
        }
    }
    if let Some(mut exec) = state.active_pass.take() {
        end_render_pass_exec(shared, gl, &mut exec);
    }
    drop(gl_lock);
    for callback in deferred_callbacks {
        callback(Ok(()));
    }
    if let Some(start) = exec_start {
        profile.add(&profile.exec_ns, start.elapsed().as_nanos() as u64);
    }
}
