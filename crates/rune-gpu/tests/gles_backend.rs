//! Minimal direct-GLES backend tests that run whenever `gles-tizen` is enabled.
#![cfg(all(any(target_os = "linux", target_os = "android"), feature = "gles-tizen"))]

use rune_gpu::{BindGroupLayoutDescriptor, BufferDescriptor, BufferUsages, ColorTargetState, ColorWrites, CommandEncoderDescriptor, DeviceDescriptor, Extent3d, FragmentState, Instance, InstanceDescriptor, LoadOp, Operations, PipelineLayoutDescriptor, RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, VertexState};

#[test]
fn fragment_position_matches_webgpu_top_left_in_readback() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default()))
        .expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc))
        .expect("GLES device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("frag position probe"),
        source: ShaderSource::Wgsl(
            r#"
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(pos.x / 4.0, pos.y / 4.0, 0.0, 1.0);
}
"#.into(),
        ),
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("frag position pipeline"),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: ColorWrites::ALL })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("frag position target"),
        size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("frag position readback"),
        size: 4 * 4 * 4,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(rune_gpu::Color::TRANSPARENT), store: StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        rune_gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
        },
        Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
    let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    let top_left = &bytes[0..4];
    let top_right = &bytes[12..16];
    let bottom_left = &bytes[48..52];
    assert!(top_left[0] < 40 && top_left[1] < 40, "top-left should be small x/y, got {top_left:?}");
    assert!(top_right[0] > 200 && top_right[1] < 40, "top-right should be large x/small y, got {top_right:?}");
    assert!(bottom_left[0] < 40 && bottom_left[1] > 200, "bottom-left should be small x/large y, got {bottom_left:?}");
}

#[test]
fn integer_texture_and_group1_uniform_work() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default()))
        .expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc))
        .expect("GLES device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("int probe"),
        source: ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var int_tex: texture_2d<u32>;
@group(1) @binding(0) var<uniform> k: vec4<f32>;
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let t = textureLoad(int_tex, vec2<i32>(1, 1), 0);
    return vec4<f32>(f32(t.x) / 255.0, f32(t.y) / 255.0, k.z, 1.0);
}
"#.into(),
        ),
    });
    let bgl0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[rune_gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: rune_gpu::ShaderStages::FRAGMENT,
            ty: rune_gpu::BindingType::Texture { sample_type: rune_gpu::TextureSampleType::Uint, view_dimension: rune_gpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        }],
    });
    let bgl1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[rune_gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: rune_gpu::ShaderStages::FRAGMENT,
            ty: rune_gpu::BindingType::Buffer { ty: rune_gpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("int probe pipe"), layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(),
            targets: &[Some(ColorTargetState { format: TextureFormat::Rgba32Float, blend: None, write_mask: ColorWrites::ALL })] }),
        primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None,
    });
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("int tex"), size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 }, mip_level_count: 1,
        sample_count: 1, dimension: TextureDimension::D2, format: TextureFormat::Rgba32Uint,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST, view_formats: &[],
    });
    let mut pixels = vec![0u32; 16];
    pixels[0] = 10; pixels[4] = 11; pixels[8] = 12; pixels[12] = 20;
    pixels[1] = 1; pixels[5] = 1; pixels[9] = 1; pixels[13] = 2;
    queue.write_texture(tex.as_image_copy(), bytemuck::cast_slice(&pixels),
        rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * 16), rows_per_image: Some(2) },
        Extent3d { width: 2, height: 2, depth_or_array_layers: 1 });
    let view = tex.create_view(&Default::default());
    let bg0 = device.create_bind_group(&rune_gpu::BindGroupDescriptor { label: None, layout: &bgl0,
        entries: &[rune_gpu::BindGroupEntry { binding: 0, resource: rune_gpu::BindingResource::TextureView(&view) }] });
    let ubuf = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
    queue.write_buffer(&ubuf, 0, bytemuck::cast_slice(&[9.0f32, 0.0, 0.75, 1.0]));
    let bg1 = device.create_bind_group(&rune_gpu::BindGroupDescriptor { label: None, layout: &bgl1,
        entries: &[rune_gpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
    let target = device.create_texture(&TextureDescriptor {
        label: Some("int target"), size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 }, mip_level_count: 1,
        sample_count: 1, dimension: TextureDimension::D2, format: TextureFormat::Rgba32Float,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC, view_formats: &[],
    });
    let tview = target.create_view(&Default::default());
    let readback = device.create_buffer(&BufferDescriptor { label: None, size: 2 * 2 * 16, usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor { label: None,
            color_attachments: &[Some(RenderPassColorAttachment { view: &tview, depth_slice: None, resolve_target: None,
                ops: Operations { load: LoadOp::Clear(rune_gpu::Color::TRANSPARENT), store: StoreOp::Store } })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg0, &[]);
        pass.set_bind_group(1, &bg1, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(target.as_image_copy(), rune_gpu::TexelCopyBufferInfo { buffer: &readback,
        layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * 16), rows_per_image: Some(2) } },
        Extent3d { width: 2, height: 2, depth_or_array_layers: 1 });
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
    let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    let px: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[0..16]);
    assert!((px[0] - 20.0 / 255.0).abs() < 1e-4, "r {px:?}");
    assert!((px[1] - 2.0 / 255.0).abs() < 1e-4, "g {px:?}");
    assert!((px[2] - 0.75).abs() < 1e-4, "b {px:?}");
}


#[test]
fn copy_texture_to_texture_preserves_vertical_rows_and_offsets() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default())).expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc)).expect("GLES device");
    let make = |format: TextureFormat, w: u32, h: u32, usage: TextureUsages| device.create_texture(&TextureDescriptor {
        label: Some("copy probe"), size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: TextureDimension::D2, format, usage, view_formats: &[],
    });
    let usage = TextureUsages::COPY_SRC | TextureUsages::COPY_DST;
    for (format, bpp) in [(TextureFormat::Rgba8Unorm, 4usize), (TextureFormat::R8Unorm, 1usize)] {
        let src = make(format, 4, 4, usage);
        let dst = make(format, 4, 4, usage);
        let mut data = vec![0u8; 4 * 4 * bpp];
        for y in 0..4u32 { for x in 0..4u32 { for c in 0..bpp { data[((y * 4 + x) as usize) * bpp + c] = (y * 40 + x * 7 + c as u32 * 3 + 10) as u8; } } }
        queue.write_texture(src.as_image_copy(), &data,
            rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * bpp as u32), rows_per_image: Some(4) },
            Extent3d { width: 4, height: 4, depth_or_array_layers: 1 });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_texture(
            rune_gpu::TexelCopyTextureInfo { texture: &src, mip_level: 0, origin: rune_gpu::Origin3d { x: 0, y: 1, z: 0 }, aspect: rune_gpu::TextureAspect::All },
            rune_gpu::TexelCopyTextureInfo { texture: &dst, mip_level: 0, origin: rune_gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: rune_gpu::TextureAspect::All },
            Extent3d { width: 4, height: 2, depth_or_array_layers: 1 });
        let out = device.create_buffer(&BufferDescriptor { label: None, size: (16 * bpp) as u64, usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            rune_gpu::TexelCopyTextureInfo { texture: &dst, mip_level: 0, origin: rune_gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: rune_gpu::TextureAspect::All },
            rune_gpu::TexelCopyBufferInfo { buffer: &out, layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * bpp as u32), rows_per_image: Some(4) } },
            Extent3d { width: 4, height: 4, depth_or_array_layers: 1 });
        queue.submit([enc.finish()]);
        out.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
        let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
        let got = out.slice(..).get_mapped_range().expect("mapped");
        for y in 0..2usize {
            let want = &data[((y + 1) * 4 * bpp)..((y + 2) * 4 * bpp)];
            let got_row = &got[(y * 4 * bpp)..((y + 1) * 4 * bpp)];
            assert_eq!(got_row, want, "{format:?} dst row {y} mismatch: got {got_row:?} want {want:?}");
        }
    }
}

#[test]
fn state_cache_dynamic_offsets_and_scissor_draws_stay_correct() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default())).expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc)).expect("GLES device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("dynamic offset probe"),
        source: ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var<uniform> color: vec4<f32>;
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    return color;
}
"#.into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[rune_gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: rune_gpu::ShaderStages::FRAGMENT,
            ty: rune_gpu::BindingType::Buffer {
                ty: rune_gpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: Some(std::num::NonZeroU64::new(16).unwrap_or_else(|| unreachable!())),
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("dynamic offset pipeline"),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: Some(rune_gpu::BlendState::REPLACE),
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let colors = device.create_buffer(&BufferDescriptor {
        label: Some("dynamic colors"),
        size: 32,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&colors, 0, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
    let bind = device.create_bind_group(&rune_gpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[rune_gpu::BindGroupEntry {
            binding: 0,
            resource: rune_gpu::BindingResource::Buffer(rune_gpu::BufferBinding {
                buffer: &colors,
                offset: 0,
                size: std::num::NonZeroU64::new(16),
            }),
        }],
    });
    let target = device.create_texture(&TextureDescriptor {
        label: Some("scissor target"),
        size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let readback = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(rune_gpu::Color::BLACK), store: StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_scissor_rect(0, 0, 2, 4);
        pass.set_bind_group(0, &bind, &[0]);
        pass.draw(0..3, 0..1);
        pass.set_scissor_rect(2, 0, 2, 4);
        pass.set_bind_group(0, &bind, &[16]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        rune_gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
        },
        Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
    let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    for row in 0..4usize {
        let left = &bytes[row * 16..row * 16 + 4];
        let right = &bytes[row * 16 + 8..row * 16 + 12];
        assert!(left[0] > 240 && left[1] < 16 && left[2] < 16, "row {row} left {left:?}");
        assert!(right[0] < 16 && right[1] > 240 && right[2] < 16, "row {row} right {right:?}");
    }
}

#[test]
fn partial_mip_view_alias_refreshes_after_source_upload() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default())).expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc)).expect("GLES device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("mip view probe"),
        source: ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    let t = textureLoad(src, vec2<i32>(0, 0), 0);
    return vec4<f32>(t.x, 0.0, 0.0, 1.0);
}
"#.into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            rune_gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Texture {
                    sample_type: rune_gpu::TextureSampleType::Float { filterable: true },
                    view_dimension: rune_gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            rune_gpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Sampler(rune_gpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("mip view pipeline"),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let source = device.create_texture(&TextureDescriptor {
        label: Some("mip source"),
        size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 2,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mip_view = source.create_view(&rune_gpu::TextureViewDescriptor {
        base_mip_level: 1,
        mip_level_count: Some(1),
        ..Default::default()
    });
    let sampler = device.create_sampler(&Default::default());
    let bind = device.create_bind_group(&rune_gpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            rune_gpu::BindGroupEntry { binding: 0, resource: rune_gpu::BindingResource::TextureView(&mip_view) },
            rune_gpu::BindGroupEntry { binding: 1, resource: rune_gpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let target = device.create_texture(&TextureDescriptor {
        label: Some("mip target"),
        size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let readback = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let sample = |red: u8| {
        let data = [red, 10, 20, 255, red, 10, 20, 255, red, 10, 20, 255, red, 10, 20, 255];
        queue.write_texture(
            rune_gpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 1,
                origin: rune_gpu::Origin3d::ZERO,
                aspect: rune_gpu::TextureAspect::All,
            },
            &data,
            rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(2) },
            Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(rune_gpu::Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            rune_gpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: rune_gpu::Origin3d::ZERO,
                aspect: rune_gpu::TextureAspect::All,
            },
            rune_gpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(2) },
            },
            Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
        let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
        let bytes = readback.slice(..).get_mapped_range().expect("mapped");
        bytes[0]
    };
    let first = sample(40);
    assert!((first as i32 - 40).abs() <= 2, "first mip view sample {first}");
    let second = sample(200);
    assert!((second as i32 - 200).abs() <= 2, "updated mip view sample {second}");

    // Binding the full view after a mip sub-view resets the sampled level window instead of
    // leaving TEXTURE_BASE_LEVEL on the previous sub-view's level.
    let full_view = source.create_view(&Default::default());
    let full_bind = device.create_bind_group(&rune_gpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            rune_gpu::BindGroupEntry { binding: 0, resource: rune_gpu::BindingResource::TextureView(&full_view) },
            rune_gpu::BindGroupEntry { binding: 1, resource: rune_gpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let mut mip0 = vec![0u8; 4 * 4 * 4];
    for px in mip0.chunks_exact_mut(4) {
        px.copy_from_slice(&[180, 10, 20, 255]);
    }
    queue.write_texture(
        rune_gpu::TexelCopyTextureInfo {
            texture: &source,
            mip_level: 0,
            origin: rune_gpu::Origin3d::ZERO,
            aspect: rune_gpu::TextureAspect::All,
        },
        &mip0,
        rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
        Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(rune_gpu::Color::BLACK), store: StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &full_bind, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        rune_gpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: rune_gpu::Origin3d::ZERO,
            aspect: rune_gpu::TextureAspect::All,
        },
        rune_gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(2) },
        },
        Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
    let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    assert!((i32::from(bytes[0]) - 180).abs() <= 2, "full view reset sample {}", bytes[0]);
}

#[test]
fn lazy_texture_initialization_zeros_unwritten_pixels_and_chunks_large_uploads() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = rune_core::task::block_on(instance.request_adapter(&Default::default())).expect("GLES adapter");
    let mut desc = DeviceDescriptor::default();
    desc.required_limits = adapter.limits();
    let (device, queue) = rune_core::task::block_on(adapter.request_device(&desc)).expect("GLES device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("lazy zero probe"),
        source: ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(pos.xy), 0);
}
"#.into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            rune_gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Texture {
                    sample_type: rune_gpu::TextureSampleType::Float { filterable: true },
                    view_dimension: rune_gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            rune_gpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Sampler(rune_gpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("lazy zero pipeline"),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: ColorWrites::ALL })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let source = device.create_texture(&TextureDescriptor {
        label: Some("lazy source"),
        size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = source.create_view(&Default::default());
    let sampler = device.create_sampler(&Default::default());
    let bind = device.create_bind_group(&rune_gpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            rune_gpu::BindGroupEntry { binding: 0, resource: rune_gpu::BindingResource::TextureView(&view) },
            rune_gpu::BindGroupEntry { binding: 1, resource: rune_gpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let target = device.create_texture(&TextureDescriptor {
        label: Some("lazy target"),
        size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let readback = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let draw_and_read = |expect_first: u8| {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(rune_gpu::Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            rune_gpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
            },
            Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(rune_gpu::MapMode::Read, |_| {});
        let _ = device.poll(rune_gpu::PollType::wait_indefinitely());
        let bytes = readback.slice(..).get_mapped_range().expect("mapped");
        assert_eq!(bytes[0], expect_first, "first pixel");
        bytes
    };
    let bytes = draw_and_read(0);
    assert!(bytes.iter().all(|&b| b == 0), "fresh texture must read zero");
    // Partial upload: one pixel written, all unwritten texels stay zero.
    queue.write_texture(
        rune_gpu::TexelCopyTextureInfo {
            texture: &source,
            mip_level: 0,
            origin: rune_gpu::Origin3d { x: 1, y: 1, z: 0 },
            aspect: rune_gpu::TextureAspect::All,
        },
        &[200, 100, 50, 255],
        rune_gpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    let bytes = draw_and_read(0);
    assert_eq!(&bytes[0..4], &[0, 0, 0, 0]);
    assert_eq!(&bytes[(1 * 4 + 1) * 4..(1 * 4 + 1) * 4 + 4], &[200, 100, 50, 255]);
    assert_eq!(&bytes[(1 * 4 + 2) * 4..(1 * 4 + 2) * 4 + 4], &[0, 0, 0, 0]);
}
