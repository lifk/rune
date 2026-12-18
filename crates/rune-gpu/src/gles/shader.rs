//! Naga WGSL to GLSL ES 300/310 compiler for Rune's direct GLES backend.
//!
//! Built-in Rune shaders are raw WGSL when the wgsl-compiler feature is enabled (which the
//! gles feature turns on). Naga's GLSL writer applies the same ADJUST_COORDINATE_SPACE flip
//! wgpu's GLES backend used, keeping WebGPU framebuffer and texture conventions consistent.
//! Resource bindings are remapped by uniform/block name after link, matching old wgpu-hal's
//! ES 3.0 path and tolerating drivers that ignore layout(binding) qualifiers.

use std::sync::Arc;

use glow::HasContext as _;
use naga::back::glsl::{self, Version, WriterFlags};
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::resources::{GlesPipelineLayoutInner, GlesShaderStage};
use super::GlesDeviceShared;

pub(crate) struct GlesProgramInner {
    pub(crate) shared: Arc<GlesDeviceShared>,
    pub(crate) program: glow::Program,
    pub(crate) sampler_map: Vec<Option<u8>>,
    pub(crate) first_instance_location: Option<glow::UniformLocation>,
}

impl std::fmt::Debug for GlesProgramInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlesProgram").field("program", &self.program).finish()
    }
}

impl Drop for GlesProgramInner {
    fn drop(&mut self) {
        self.shared.with_gl(|gl| unsafe { gl.delete_program(self.program) });
    }
}

struct StageCompileResult {
    module: naga::Module,
    reflection: glsl::ReflectionInfo,
    shader: glow::Shader,
    stage: naga::ShaderStage,
}

fn choose_entry_point(
    module: &naga::Module,
    stage: naga::ShaderStage,
    requested: Option<&str>,
) -> Result<String, String> {
    if let Some(name) = requested {
        if module
            .entry_points
            .iter()
            .any(|ep| ep.stage == stage && ep.name == name)
        {
            return Ok(name.to_owned());
        }
        return Err(format!("entry point {name:?} for {stage:?} not found in WGSL module"));
    }
    let mut iter = module.entry_points.iter().filter(|ep| ep.stage == stage);
    let Some(first) = iter.next() else {
        return Err(format!("WGSL module has no {stage:?} entry point"));
    };
    if let Some(second) = iter.next() {
        // Prefer the conventional default names when several stages/entry points exist.
        let default = match stage {
            naga::ShaderStage::Vertex => "vs_main",
            naga::ShaderStage::Fragment => "fs_main",
            naga::ShaderStage::Compute => "main",
            _ => "main",
        };
        if let Some(ep) = module
            .entry_points
            .iter()
            .find(|ep| ep.stage == stage && ep.name == default)
        {
            return Ok(ep.name.clone());
        }
        return Err(format!(
            "WGSL module has multiple {stage:?} entry points without a requested name (first {:?}, second {:?})",
            first.name, second.name
        ));
    }
    Ok(first.name.clone())
}

fn compile_stage(
    gl: &glow::Context,
    layout: &GlesPipelineLayoutInner,
    stage_info: GlesShaderStage<'_>,
    glsl_version: Version,
) -> Result<StageCompileResult, String> {
    let naga_stage = stage_info.stage;
    let label = stage_info.source_label.to_owned();
    let module = naga::front::wgsl::parse_str(stage_info.source)
        .map_err(|e| format!("{label}: WGSL parse failed: {e:?}"))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&module)
        .map_err(|e| format!("{label}: WGSL validation failed: {e:?}"))?;
    let entry_name = choose_entry_point(&module, naga_stage, stage_info.entry_point)?;
    let constants: naga::back::PipelineConstants = stage_info
        .constants
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((naga_stage, entry_name.as_str())),
        &constants,
    )
    .map_err(|e| format!("{label}: pipeline constants failed: {e:?}"))?;
    let module = module.into_owned();
    let info = info.into_owned();

    let options = glsl::Options {
        version: glsl_version,
        writer_flags: WriterFlags::ADJUST_COORDINATE_SPACE,
        binding_map: layout.layout.binding_map.clone(),
        zero_initialize_workgroup_memory: false,
    };
    let pipeline_options = glsl::PipelineOptions {
        shader_stage: naga_stage,
        entry_point: entry_name.clone(),
        multiview: None,
    };
    let policies = BoundsCheckPolicies {
        index: BoundsCheckPolicy::Unchecked,
        buffer: BoundsCheckPolicy::Unchecked,
        image_load: BoundsCheckPolicy::Unchecked,
        binding_array: BoundsCheckPolicy::Unchecked,
    };
    let mut source = String::new();
    let mut writer = glsl::Writer::new(
        &mut source,
        &module,
        &info,
        &options,
        &pipeline_options,
        policies,
    )
    .map_err(|e| format!("{label}: Naga GLSL writer rejected the module: {e:?}"))?;
    let reflection = writer
        .write()
        .map_err(|e| format!("{label}: Naga GLSL emit failed: {e:?}"))?;

    let gl_type = match naga_stage {
        naga::ShaderStage::Vertex => glow::VERTEX_SHADER,
        naga::ShaderStage::Fragment => glow::FRAGMENT_SHADER,
        naga::ShaderStage::Compute => glow::COMPUTE_SHADER,
        _ => return Err(format!("{label}: unsupported shader stage {naga_stage:?}")),
    };
    let shader = unsafe { gl.create_shader(gl_type) }
        .map_err(|e| format!("{label}: glCreateShader failed: {e}"))?;
    unsafe {
        gl.shader_source(shader, &source);
        gl.compile_shader(shader);
    }
    if !unsafe { gl.get_shader_compile_status(shader) } {
        let log = unsafe { gl.get_shader_info_log(shader) };
        unsafe { gl.delete_shader(shader) };
        return Err(format!("{label}: GLSL compile failed: {log}\n--- GLSL ---\n{source}"));
    }
    // The processed module is kept only long enough to resolve reflection handles below.
    Ok(StageCompileResult {
        module,
        reflection,
        shader,
        stage: naga_stage,
    })
}

pub(crate) fn compile_program(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    layout: &GlesPipelineLayoutInner,
    stages: &[GlesShaderStage<'_>],
) -> Result<Arc<GlesProgramInner>, String> {
    if stages.is_empty() {
        return Err("no shader stages supplied".to_owned());
    }
    let version = gl.version();
    let glsl_version = if version.is_embedded {
        match (version.major, version.minor) {
            (major, minor) if (major, minor) >= (3, 2) => Version::new_gles(320),
            (major, minor) if (major, minor) >= (3, 1) => Version::new_gles(310),
            _ => Version::new_gles(300),
        }
    } else {
        Version::new_gles(300)
    };
    if stages.iter().any(|s| s.stage == naga::ShaderStage::Compute) && glsl_version < Version::new_gles(310) {
        return Err("compute shaders require OpenGL ES 3.1 or newer".to_owned());
    }

    let mut compiled: Vec<StageCompileResult> = Vec::new();
    let result = (|| -> Result<Arc<GlesProgramInner>, String> {
        let program = unsafe { gl.create_program() }
            .map_err(|e| format!("glCreateProgram failed: {e}"))?;
        let mut sampler_map: Vec<Option<u8>> = vec![None; 16];
        let mut uniform_blocks: Vec<(String, u8)> = Vec::new();
        let mut sampler_uniforms: Vec<(String, u8)> = Vec::new();
        let mut storage_buffers: Vec<(String, u8)> = Vec::new();

        for stage_info in stages {
            let stage = compile_stage(gl, layout, *stage_info, glsl_version).inspect_err(|_| {
                unsafe { gl.delete_program(program) };
            })?;
            let module = &stage.module;
            for (handle, name) in stage.reflection.uniforms.iter() {
                let Ok(var) = module.global_variables.try_get(*handle) else { continue };
                let Some(br) = var.binding else { continue };
                let Some(&slot) = layout.layout.binding_map.get(&br) else { continue };
                match var.space {
                    naga::AddressSpace::Uniform => uniform_blocks.push((name.clone(), slot)),
                    naga::AddressSpace::Storage { .. } => storage_buffers.push((name.clone(), slot)),
                    _ => {}
                }
            }
            for (name, mapping) in stage.reflection.texture_mapping.iter() {
                let Ok(var) = module.global_variables.try_get(mapping.texture) else { continue };
                let Some(tex_br) = var.binding else { continue };
                let Some(&tex_slot) = layout.layout.binding_map.get(&tex_br) else { continue };
                if let Some(sampler_handle) = mapping.sampler {
                    if let Ok(sam_var) = module.global_variables.try_get(sampler_handle) {
                        if let Some(sam_br) = sam_var.binding {
                            if let Some(&sam_slot) = layout.layout.binding_map.get(&sam_br) {
                                let idx = tex_slot as usize;
                                if sampler_map.len() <= idx {
                                    sampler_map.resize(idx + 1, None);
                                }
                                sampler_map[idx] = Some(sam_slot);
                            }
                        }
                    }
                }
                sampler_uniforms.push((name.clone(), tex_slot));
            }
            if stage.stage == naga::ShaderStage::Vertex {
                for (name, loc) in stage.reflection.varying.iter() {
                    unsafe { gl.bind_attrib_location(program, loc.location, name) };
                }
            }
            unsafe { gl.attach_shader(program, stage.shader) };
            compiled.push(stage);
        }

        unsafe { gl.link_program(program) };
        if !unsafe { gl.get_program_link_status(program) } {
            let log = unsafe { gl.get_program_info_log(program) };
            unsafe { gl.delete_program(program) };
            return Err(format!("GLSL link failed: {log}"));
        }
        for stage in &compiled {
            unsafe {
                gl.detach_shader(program, stage.shader);
                gl.delete_shader(stage.shader);
            }
        }
        compiled.clear();

        unsafe { gl.use_program(Some(program)) };
        for (name, slot) in &uniform_blocks {
            if let Some(index) = unsafe { gl.get_uniform_block_index(program, name) } {
                unsafe { gl.uniform_block_binding(program, index, *slot as u32) };
            }
        }
        for (name, slot) in &storage_buffers {
            if let Some(index) = unsafe { gl.get_shader_storage_block_index(program, name) } {
                unsafe { gl.shader_storage_block_binding(program, index, *slot as u32) };
            }
        }
        for (name, slot) in &sampler_uniforms {
            if let Some(location) = unsafe { gl.get_uniform_location(program, name) } {
                unsafe { gl.uniform_1_i32(Some(&location), *slot as i32) };
            }
        }
        let first_instance_location =
            unsafe { gl.get_uniform_location(program, naga::back::glsl::FIRST_INSTANCE_BINDING) };

        Ok(Arc::new(GlesProgramInner {
            shared: Arc::clone(shared),
            program,
            sampler_map,
            first_instance_location,
        }))
    })();

    if result.is_err() {
        for stage in compiled {
            unsafe {
                gl.delete_shader(stage.shader);
            }
        }
    }
    result
}
