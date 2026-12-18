//! Naga WGSL to GLSL ES 300/310 compiler for Rune's direct GLES backend.
//!
//! Built-in Rune shaders are raw WGSL when the wgsl-compiler feature is enabled (which the
//! gles feature turns on). Naga's GLSL writer applies the same ADJUST_COORDINATE_SPACE flip
//! wgpu's GLES backend used, keeping WebGPU framebuffer and texture conventions consistent.
//! Resource bindings are remapped by uniform/block name after link, matching old wgpu-hal's
//! ES 3.0 path and tolerating drivers that ignore layout(binding) qualifiers.
//!
//! Parsed/validated WGSL modules live on `ShaderModule`; compiled programs are cached in
//! memory by shader contents, entry points, constants and binding map, and optionally on disk
//! through `glGetProgramBinary`/`glProgramBinary` (`RUNE_GLES_CACHE_DIR` or the user cache dir).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use glow::HasContext as _;
use naga::back::glsl::{self, Version, WriterFlags};
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

use super::GlesDeviceShared;
use super::resources::{GlesPipelineLayoutInner, GlesShaderStage};

pub(crate) struct GlesProgramInner {
    pub(crate) shared: Arc<GlesDeviceShared>,
    pub(crate) program: glow::Program,
    pub(crate) sampler_map: Vec<Option<u8>>,
    pub(crate) first_instance_location: Option<glow::UniformLocation>,
}

impl std::fmt::Debug for GlesProgramInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlesProgram")
            .field("program", &self.program)
            .finish()
    }
}

impl Drop for GlesProgramInner {
    fn drop(&mut self) {
        self.shared
            .with_gl(|gl| unsafe { gl.delete_program(self.program) });
    }
}

#[derive(Clone, Copy)]
struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
    fn str(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.bytes(value.as_bytes());
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

struct StageCompileResult {
    module: naga::Module,
    reflection: glsl::ReflectionInfo,
    shader: glow::Shader,
    stage: naga::ShaderStage,
}

#[derive(Default)]
struct ProgramMeta {
    sampler_map: Vec<Option<u8>>,
    uniform_blocks: Vec<(String, u8)>,
    sampler_uniforms: Vec<(String, u8)>,
    storage_buffers: Vec<(String, u8)>,
    first_instance: Option<u32>,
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
        return Err(format!(
            "entry point {name:?} for {stage:?} not found in WGSL module"
        ));
    }
    let mut iter = module.entry_points.iter().filter(|ep| ep.stage == stage);
    let Some(first) = iter.next() else {
        return Err(format!("WGSL module has no {stage:?} entry point"));
    };
    if let Some(second) = iter.next() {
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
    let module = stage_info.module;
    let info = stage_info.module_info;
    let entry_name = choose_entry_point(module, naga_stage, stage_info.entry_point)?;
    let constants: naga::back::PipelineConstants = stage_info
        .constants
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        module,
        info,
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
        return Err(format!(
            "{label}: GLSL compile failed: {log}\n--- GLSL ---\n{source}"
        ));
    }
    Ok(StageCompileResult {
        module,
        reflection,
        shader,
        stage: naga_stage,
    })
}

fn glsl_version(gl: &glow::Context) -> Version {
    let version = gl.version();
    if version.is_embedded {
        match (version.major, version.minor) {
            (major, minor) if (major, minor) >= (3, 2) => Version::new_gles(320),
            (major, minor) if (major, minor) >= (3, 1) => Version::new_gles(310),
            _ => Version::new_gles(300),
        }
    } else {
        Version::new_gles(300)
    }
}

fn cache_dir() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("RUNE_GLES_CACHE_DIR") {
        if value == "0" || value.is_empty() {
            return None;
        }
        return Some(PathBuf::from(value));
    }
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .map(|base| base.join("rune-gles"))
}

fn program_cache_key(
    gl: &glow::Context,
    layout: &GlesPipelineLayoutInner,
    stages: &[GlesShaderStage<'_>],
    version: Version,
) -> u64 {
    let mut hash = Fnv64::new();
    hash.str("rune-gles-program-v2");
    hash.str(&format!("{version:?}"));
    let gl_version = gl.version();
    hash.u32(gl_version.major);
    hash.u32(gl_version.minor);
    hash.u32(gl_version.is_embedded as u32);
    unsafe {
        hash.str(&gl.get_parameter_string(glow::VENDOR));
        hash.str(&gl.get_parameter_string(glow::RENDERER));
        hash.str(&gl.get_parameter_string(glow::VERSION));
    }
    hash.u32(stages.len() as u32);
    for stage in stages {
        hash.str(&format!("{:?}", stage.stage));
        hash.str(stage.source);
        hash.str(stage.entry_point.unwrap_or(""));
        let mut constants: Vec<(&str, f64)> = stage.constants.to_vec();
        constants.sort_by(|a, b| a.0.cmp(b.0));
        hash.u32(constants.len() as u32);
        for (name, value) in constants {
            hash.str(name);
            hash.u64(value.to_bits());
        }
    }
    let mut bindings: Vec<(String, u8)> = layout
        .layout
        .binding_map
        .iter()
        .map(|(handle, slot)| (format!("{handle:?}"), *slot))
        .collect();
    bindings.sort();
    hash.u32(bindings.len() as u32);
    for (handle, slot) in bindings {
        hash.str(&handle);
        hash.u32(slot as u32);
    }
    hash.u32(layout.immediate_size);
    hash.finish()
}

fn apply_bindings(gl: &glow::Context, program: glow::Program, meta: &ProgramMeta) {
    unsafe { gl.use_program(Some(program)) };
    for (name, slot) in &meta.uniform_blocks {
        if let Some(index) = unsafe { gl.get_uniform_block_index(program, name) } {
            unsafe { gl.uniform_block_binding(program, index, *slot as u32) };
        }
    }
    for (name, slot) in &meta.storage_buffers {
        if let Some(index) = unsafe { gl.get_shader_storage_block_index(program, name) } {
            unsafe { gl.shader_storage_block_binding(program, index, *slot as u32) };
        }
    }
    for (name, slot) in &meta.sampler_uniforms {
        if let Some(location) = unsafe { gl.get_uniform_location(program, name) } {
            unsafe { gl.uniform_1_i32(Some(&location), *slot as i32) };
        }
    }
    unsafe { gl.use_program(None) };
}

fn compile_program_fresh(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    layout: &GlesPipelineLayoutInner,
    stages: &[GlesShaderStage<'_>],
    version: Version,
    retrieve_binary: bool,
) -> Result<
    (
        Arc<GlesProgramInner>,
        ProgramMeta,
        Option<glow::ProgramBinary>,
    ),
    String,
> {
    if stages.iter().any(|s| s.stage == naga::ShaderStage::Compute)
        && version < Version::new_gles(310)
    {
        return Err("compute shaders require OpenGL ES 3.1 or newer".to_owned());
    }
    let mut compiled: Vec<StageCompileResult> = Vec::new();
    let program =
        unsafe { gl.create_program() }.map_err(|e| format!("glCreateProgram failed: {e}"))?;
    let result = (|| -> Result<(Arc<GlesProgramInner>, ProgramMeta, Option<glow::ProgramBinary>), String> {
        let mut meta = ProgramMeta::default();
        let mut sampler_map: Vec<Option<u8>> = vec![None; 16];
        for stage_info in stages {
            let stage = compile_stage(gl, layout, *stage_info, version).inspect_err(|_| {
                unsafe { gl.delete_program(program) };
            })?;
            let module = &stage.module;
            for (handle, name) in stage.reflection.uniforms.iter() {
                let Ok(var) = module.global_variables.try_get(*handle) else { continue };
                let Some(br) = var.binding else { continue };
                let Some(&slot) = layout.layout.binding_map.get(&br) else { continue };
                match var.space {
                    naga::AddressSpace::Uniform => meta.uniform_blocks.push((name.clone(), slot)),
                    naga::AddressSpace::Storage { .. } => meta.storage_buffers.push((name.clone(), slot)),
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
                meta.sampler_uniforms.push((name.clone(), tex_slot));
            }
            if stage.stage == naga::ShaderStage::Vertex {
                for (name, loc) in stage.reflection.varying.iter() {
                    unsafe { gl.bind_attrib_location(program, loc.location, name) };
                }
            }
            unsafe { gl.attach_shader(program, stage.shader) };
            compiled.push(stage);
        }

        if retrieve_binary {
            unsafe { gl.program_binary_retrievable_hint(program, true) };
        }
        unsafe { gl.link_program(program) };
        if !unsafe { gl.get_program_link_status(program) } {
            let log = unsafe { gl.get_program_info_log(program) };
            compiled.clear();
            unsafe { gl.delete_program(program) };
            return Err(format!("GLSL link failed: {log}"));
        }
        for stage in compiled.drain(..) {
            unsafe {
                gl.detach_shader(program, stage.shader);
                gl.delete_shader(stage.shader);
            }
        }
        meta.sampler_map = sampler_map;
        apply_bindings(gl, program, &meta);
        let first_instance_location =
            unsafe { gl.get_uniform_location(program, naga::back::glsl::FIRST_INSTANCE_BINDING) };
        meta.first_instance = first_instance_location.as_ref().map(|loc| loc.0);
        let binary = if retrieve_binary {
            unsafe { gl.get_program_binary(program) }
        } else {
            None
        };
        let inner = Arc::new(GlesProgramInner {
            shared: Arc::clone(shared),
            program,
            sampler_map: meta.sampler_map.clone(),
            first_instance_location,
        });
        Ok((inner, meta, binary))
    })();
    if result.is_err() {
        for stage in compiled {
            unsafe { gl.delete_shader(stage.shader) };
        }
    }
    result
}

fn push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_string(buf: &mut Vec<u8>, value: &str) {
    push_u32(buf, value.len() as u32);
    buf.extend_from_slice(value.as_bytes());
}

fn serialize_meta(meta: &ProgramMeta) -> Vec<u8> {
    let mut buf = Vec::new();
    push_u32(&mut buf, meta.sampler_map.len() as u32);
    for entry in &meta.sampler_map {
        match entry {
            Some(slot) => {
                buf.push(1);
                buf.push(*slot);
            }
            None => buf.push(0),
        }
    }
    for list in [
        &meta.uniform_blocks,
        &meta.storage_buffers,
        &meta.sampler_uniforms,
    ] {
        push_u32(&mut buf, list.len() as u32);
        for (name, slot) in list {
            push_string(&mut buf, name);
            buf.push(*slot);
        }
    }
    match meta.first_instance {
        Some(location) => {
            buf.push(1);
            push_u32(&mut buf, location);
        }
        None => buf.push(0),
    }
    buf
}

fn read_u32(data: &[u8], at: &mut usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    let bytes = data.get(*at..end)?;
    *at = end;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_string(data: &[u8], at: &mut usize) -> Option<String> {
    let len = read_u32(data, at)? as usize;
    if len > data.len() {
        return None;
    }
    let end = at.checked_add(len)?;
    let bytes = data.get(*at..end)?;
    *at = end;
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

fn parse_meta(data: &[u8]) -> Option<ProgramMeta> {
    let mut at = 0usize;
    let map_len = read_u32(data, &mut at)? as usize;
    if map_len > 64 {
        return None;
    }
    let mut meta = ProgramMeta::default();
    for _ in 0..map_len {
        let tag = *data.get(at)?;
        at += 1;
        if tag == 0 {
            meta.sampler_map.push(None);
        } else if tag == 1 {
            let slot = *data.get(at)?;
            at += 1;
            meta.sampler_map.push(Some(slot));
        } else {
            return None;
        }
    }
    let lists = 3;
    for list_index in 0..lists {
        let count = read_u32(data, &mut at)? as usize;
        if count > 4096 {
            return None;
        }
        let mut list = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_string(data, &mut at)?;
            let slot = *data.get(at)?;
            at += 1;
            list.push((name, slot));
        }
        match list_index {
            0 => meta.uniform_blocks = list,
            1 => meta.storage_buffers = list,
            _ => meta.sampler_uniforms = list,
        }
    }
    let tag = *data.get(at)?;
    at += 1;
    if tag == 1 {
        meta.first_instance = Some(read_u32(data, &mut at)?);
    } else if tag != 0 {
        return None;
    }
    Some(meta)
}

fn save_program_binary(path: &Path, meta: &ProgramMeta, binary: &glow::ProgramBinary) {
    if binary.buffer.is_empty() {
        return;
    }
    if let Some(dir) = path.parent() {
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }
    }
    let meta_bytes = serialize_meta(meta);
    let mut contents = Vec::with_capacity(13 + meta_bytes.len() + binary.buffer.len());
    contents.extend_from_slice(b"RGPA1");
    push_u32(&mut contents, binary.format);
    push_u32(&mut contents, meta_bytes.len() as u32);
    contents.extend_from_slice(&meta_bytes);
    contents.extend_from_slice(&binary.buffer);
    let _ = std::fs::write(path, contents);
}

fn load_program_binary(
    shared: &Arc<GlesDeviceShared>,
    gl: &glow::Context,
    path: &Path,
    key: u64,
) -> Option<Arc<GlesProgramInner>> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 13 || &data[..5] != b"RGPA1" {
        return None;
    }
    let mut at = 5usize;
    let format = read_u32(&data, &mut at)?;
    let meta_len = read_u32(&data, &mut at)? as usize;
    let meta_end = at.checked_add(meta_len)?;
    let meta_bytes = data.get(at..meta_end)?;
    let meta = parse_meta(meta_bytes)?;
    let binary = data.get(meta_end..)?;
    if binary.is_empty() {
        return None;
    }
    let program = unsafe { gl.create_program() }.ok()?;
    for _ in 0..8 {
        if unsafe { gl.get_error() } == glow::NO_ERROR {
            break;
        }
    }
    unsafe {
        gl.program_binary(
            program,
            &glow::ProgramBinary {
                buffer: binary.to_vec(),
                format,
            },
        );
    }
    let error = unsafe { gl.get_error() };
    let linked = unsafe { gl.get_program_link_status(program) };
    if error != glow::NO_ERROR || !linked {
        unsafe { gl.delete_program(program) };
        return None;
    }
    apply_bindings(gl, program, &meta);
    let first_instance_location = meta.first_instance.map(glow::NativeUniformLocation);
    let inner = Arc::new(GlesProgramInner {
        shared: Arc::clone(shared),
        program,
        sampler_map: meta.sampler_map,
        first_instance_location,
    });
    shared
        .program_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, Arc::downgrade(&inner));
    Some(inner)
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
    let version = glsl_version(gl);
    let key = program_cache_key(gl, layout, stages, version);
    if let Some(existing) = shared
        .program_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .and_then(Weak::upgrade)
    {
        return Ok(existing);
    }
    let profile = &shared.profile;
    let started = profile.enabled().then(std::time::Instant::now);
    let cache_path = cache_dir().map(|dir| dir.join(format!("{key:016x}.bin")));
    if let Some(path) = cache_path.as_deref() {
        if let Some(loaded) = load_program_binary(shared, gl, path, key) {
            if super::gles_log_enabled() {
                eprintln!(
                    "rune: gles program cache hit {key:016x} path={}",
                    path.display()
                );
            }
            if let Some(start) = started {
                profile.add(
                    &profile.shader_compile_ns,
                    start.elapsed().as_nanos() as u64,
                );
            }
            return Ok(loaded);
        }
    }
    let retrieve_binary = cache_path.is_some();
    let (program, meta, binary) =
        compile_program_fresh(shared, gl, layout, stages, version, retrieve_binary)?;
    if let (Some(path), Some(binary)) = (cache_path.as_deref(), binary.as_ref()) {
        save_program_binary(path, &meta, binary);
        if super::gles_log_enabled() {
            eprintln!(
                "rune: gles program cache save {key:016x} path={} bytes={}",
                path.display(),
                binary.buffer.len()
            );
        }
    } else if super::gles_log_enabled() && cache_path.is_some() {
        eprintln!(
            "rune: gles program cache unavailable for {key:016x} (driver returned no binary)"
        );
    }
    shared
        .program_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, Arc::downgrade(&program));
    if let Some(start) = started {
        profile.count(&profile.shader_compiles);
        profile.add(
            &profile.shader_compile_ns,
            start.elapsed().as_nanos() as u64,
        );
    }
    Ok(program)
}
