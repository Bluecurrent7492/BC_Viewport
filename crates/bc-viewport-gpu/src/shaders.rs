// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Frozen bind group 0, shaded/ghost pipelines and storage-backed edge quads.

use crate::{GpuBackendAdapter, GpuError};
use bc_viewport_types::{
    CameraUniform, ClipPlaneUniform, DisplayMode, MaterialThemeUniform, RevisionBlendUniform,
    ThemeKind, ThemePalette,
};
use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

pub const SHARED_WGSL: &str = include_str!("../shaders/shared.wgsl");
pub const BACKGROUND_WGSL: &str = include_str!("../shaders/background.wgsl");
pub const MESH_SHADED_WGSL: &str = include_str!("../shaders/mesh_shaded.wgsl");
pub const PICKING_ID_WGSL: &str = include_str!("../shaders/picking_id.wgsl");
pub const EDGE_WGSL: &str = include_str!("../shaders/edge_instanced.wgsl");

pub(crate) fn edge_source() -> String {
    format!(
        "const EDGE_DEPTH_CORE_COVERAGE: f32 = {};\nconst TRANSPARENT_EDGE_ALPHA_MIN: f32 = {};\n{SHARED_WGSL}\n{EDGE_WGSL}",
        crate::constants::EDGE_DEPTH_CORE_COVERAGE,
        bc_viewport_types::ViewportParams::BASELINE.transparent_edge_alpha_min
    )
}

pub fn edge_body_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("edge endpoints group 1"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(32),
            },
            count: None,
        }],
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EdgeSettings {
    pub width_px: f32,
    pub bias: f32,
    pub pull_k: f32,
    pub ortho_height: f32,
}

pub struct EdgePipelines {
    pub depth: wgpu::RenderPipeline,
    pub wire: wgpu::RenderPipeline,
    pub ghost: wgpu::RenderPipeline,
    pub depth_core: wgpu::RenderPipeline,
    pub settings: wgpu::Buffer,
    pub group: wgpu::BindGroup,
}

impl EdgePipelines {
    pub fn new(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Result<Self, GpuError> {
        Self::new_with_color_format(
            backend,
            bindings,
            depth_format,
            sample_count,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .map_err(Into::into)
    }

    /// Uses the same linear shader outputs for either sRGB surface channel order.
    pub fn new_with_color_format(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, crate::ColorTargetError> {
        crate::validate_color_format(color_format)?;
        Self::edge_with_format(
            backend,
            bindings,
            depth_format,
            sample_count,
            color_format,
            "vs_main",
        )
        .map_err(Into::into)
    }

    pub(crate) fn edge_with_format(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
        vertex: &str,
    ) -> Result<Self, GpuError> {
        backend.validation.scoped(&backend.device, || {
            let device = &backend.device;
            let body = edge_body_layout(device);
            let settings_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("edge settings group 2"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(16),
                        },
                        count: None,
                    }],
                });
            let settings = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("edge settings"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("edge settings"),
                layout: &settings_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: settings.as_entire_binding(),
                }],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("edge layout"),
                bind_group_layouts: &[Some(&bindings.layout), Some(&body), Some(&settings_layout)],
                immediate_size: 0,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("screen-space edge quads"),
                source: wgpu::ShaderSource::Wgsl(edge_source().into()),
            });
            backend.validation.compilation_info(&shader);
            let create = |wire, ghost, depth_only: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("edge quads"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        compilation_options: Default::default(),
                        buffers: &[Some(MeshInstance::layout())],
                    },
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(depth_only),
                        depth_compare: Some(if wire {
                            wgpu::CompareFunction::Always
                        } else {
                            wgpu::CompareFunction::GreaterEqual
                        }),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: sample_count,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(if depth_only { "fs_depth" } else { "fs_main" }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: if depth_only {
                                None
                            } else {
                                Some(if ghost {
                                    wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
                                } else {
                                    wgpu::BlendState::ALPHA_BLENDING
                                })
                            },
                            write_mask: if depth_only {
                                wgpu::ColorWrites::empty()
                            } else {
                                wgpu::ColorWrites::ALL
                            },
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            Self {
                depth: create(false, false, false),
                wire: create(true, false, false),
                ghost: create(false, true, false),
                depth_core: create(false, false, true),
                settings,
                group,
            }
        })
    }
}

/// Background tokens remain sRGB; unlike the linear material uniform.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BackgroundUniform {
    pub vp_top: [f32; 4],
    pub vp_bot: [f32; 4],
    pub viewport_size: [f32; 4],
}

impl BackgroundUniform {
    pub fn new(theme: ThemeKind, width: u32, height: u32) -> Self {
        let palette = ThemePalette::for_kind(theme);
        let rgba = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
        Self {
            vp_top: rgba(palette.vp_top),
            vp_bot: rgba(palette.vp_bot),
            viewport_size: [width as f32, height as f32, 0.0, 0.0],
        }
    }
}

/// Interleaved mesh vertex. Triangles are expanded on upload so face IDs
/// remain unambiguous even when the source shares a vertex between faces.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub local_face_id: u32,
}

/// Model columns, padded inverse-transpose normal columns, linear STEP RGB,
/// flags and handedness. Padding keeps the normal columns 16-byte spaced.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshInstance {
    pub model: [[f32; 4]; 4],
    pub normal: [[f32; 4]; 3],
    pub step_rgb: [f32; 3],
    pub flags: u32,
    pub mirrored: u32,
    /// Instance opacity in `[0, 1]` (shader location 13). `1.0` = opaque path;
    /// `< 1.0` instances are routed to the OIT batch list.
    pub alpha: f32,
    pub instance_id: u32,
    pub _pad: [u32; 1],
}

impl MeshVertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Uint32];
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        }
    }
}

impl MeshInstance {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [wgpu::VertexAttribute; 12] = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 48,
                shader_location: 6,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 64,
                shader_location: 7,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 80,
                shader_location: 8,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 96,
                shader_location: 9,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 112,
                shader_location: 10,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 124,
                shader_location: 11,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 128,
                shader_location: 12,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 132,
                shader_location: 13,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 136,
                shader_location: 14,
            },
        ];
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRIBUTES,
        }
    }
}

/// All pipelines use this layout. The second group differs only at binding 2,
/// permanently neutral for section-excluded draws.
pub struct FrameBindings {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    pub unclipped_group: wgpu::BindGroup,
    buffers: [wgpu::Buffer; 5],
}

impl FrameBindings {
    pub fn update_style(&self, queue: &wgpu::Queue, style: &crate::renderer::FrameStyle) {
        let material =
            MaterialThemeUniform::new(style.theme, style.display_mode, style.use_step_color);
        queue.write_buffer(&self.buffers[1], 0, bytemuck::bytes_of(&material));
        queue.write_buffer(
            &self.buffers[3],
            0,
            bytemuck::bytes_of(&style.revision_blend),
        );
    }
    pub fn new(device: &wgpu::Device) -> Self {
        let camera = CameraUniform::zeroed();
        let material = MaterialThemeUniform::default();
        let clip = ClipPlaneUniform::default();
        let revision = RevisionBlendUniform::default();
        let background = BackgroundUniform::new(ThemeKind::default(), 1, 1);
        let contents: [&[u8]; 5] = [
            bytemuck::bytes_of(&camera),
            bytemuck::bytes_of(&material),
            bytemuck::bytes_of(&clip),
            bytemuck::bytes_of(&revision),
            bytemuck::bytes_of(&background),
        ];
        let entries: Vec<_> = contents
            .iter()
            .enumerate()
            .map(|(i, bytes)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(bytes.len() as u64),
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shared group 0"),
            entries: &entries,
        });
        let buffers = contents.map(|bytes| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frame uniform"),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let neutral_clip = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("section-excluded neutral clip"),
            contents: bytemuck::bytes_of(&clip),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = |unclipped| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: if unclipped && i == 2 {
                        neutral_clip.as_entire_binding()
                    } else {
                        buffer.as_entire_binding()
                    },
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frame group 0"),
                layout: &layout,
                entries: &entries,
            })
        };
        let normal_group = group(false);
        let unclipped_group = group(true);
        Self {
            layout,
            group: normal_group,
            unclipped_group,
            buffers,
        }
    }

    pub fn update(
        &self,
        queue: &wgpu::Queue,
        camera: &CameraUniform,
        theme: ThemeKind,
        use_step_color: bool,
        clip: &ClipPlaneUniform,
        size: [u32; 2],
    ) {
        let material = MaterialThemeUniform::new(theme, DisplayMode::Shaded, use_step_color);
        let background = BackgroundUniform::new(theme, size[0], size[1]);
        for (index, bytes) in [
            (0, bytemuck::bytes_of(camera)),
            (1, bytemuck::bytes_of(&material)),
            (2, bytemuck::bytes_of(clip)),
            (4, bytemuck::bytes_of(&background)),
        ] {
            queue.write_buffer(&self.buffers[index], 0, bytes);
        }
    }
}

pub struct ShadedPipelines {
    pub background: wgpu::RenderPipeline,
    pub mesh: wgpu::RenderPipeline,
    pub ghost: wgpu::RenderPipeline,
}

impl ShadedPipelines {
    pub fn new(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Result<Self, GpuError> {
        Self::new_with_bias(
            backend,
            bindings,
            depth_format,
            sample_count,
            Default::default(),
        )
    }

    /// Face-side offset, added to raster depth. Negative pushes faces away
    /// under GreaterEqual Reversed-Z. Constant uses depth-format resolution
    /// units, slope_scale multiplies max(abs(dz/dx), abs(dz/dy)); clamp0 is off.
    pub(crate) fn new_with_bias(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        face_bias: wgpu::DepthBiasState,
    ) -> Result<Self, GpuError> {
        Self::with_format_and_bias(
            backend,
            bindings,
            depth_format,
            sample_count,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            face_bias,
            |pipelines, _| pipelines,
        )
    }

    /// Target-format variant; non-sRGB attachments are rejected before allocation.
    pub fn new_with_color_format(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, crate::ColorTargetError> {
        crate::validate_color_format(color_format)?;
        Self::with_format_and_bias(
            backend,
            bindings,
            depth_format,
            sample_count,
            color_format,
            Default::default(),
            |pipelines, _| pipelines,
        )
        .map_err(Into::into)
    }

    /// Unclipped opaque mesh pipeline that culls back faces, for callers that
    /// draw closed bodies themselves. Only valid for scenes without mirrored
    /// instances and views whose near and far planes do not cut the bodies.
    pub fn back_culled_mesh_with_color_format(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<wgpu::RenderPipeline, crate::ColorTargetError> {
        crate::validate_color_format(color_format)?;
        Self::with_format_and_bias(
            backend,
            bindings,
            depth_format,
            sample_count,
            color_format,
            Default::default(),
            |_, unclipped| unclipped().1,
        )
        .map_err(Into::into)
    }

    pub(crate) fn for_renderer(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<(Self, wgpu::RenderPipeline, wgpu::RenderPipeline), GpuError> {
        Self::with_format_and_bias(
            backend,
            bindings,
            depth_format,
            sample_count,
            color_format,
            Default::default(),
            |pipelines, unclipped| {
                let (two_sided, back_culled) = unclipped();
                (pipelines, two_sided, back_culled)
            },
        )
    }

    fn with_format_and_bias<T>(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
        face_bias: wgpu::DepthBiasState,
        finish: impl FnOnce(Self, &dyn Fn() -> (wgpu::RenderPipeline, wgpu::RenderPipeline)) -> T,
    ) -> Result<T, GpuError> {
        crate::validate_color_format(color_format).map_err(|e| GpuError(e.to_string()))?;
        backend.validation.scoped(&backend.device, || {
            let device = &backend.device;
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shared pipeline layout"),
                bind_group_layouts: &[Some(&bindings.layout)],
                immediate_size: 0,
            });
            let create = |name, source: &str, is_background, fragment, cull_mode| {
                let ghost = fragment == "fs_ghost";
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(format!("{SHARED_WGSL}\n{source}").into()),
                });
                backend.validation.compilation_info(&shader);
                let mesh_buffers = [Some(MeshVertex::layout()), Some(MeshInstance::layout())];
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: if is_background { &[] } else { &mesh_buffers },
                    },
                    primitive: wgpu::PrimitiveState {
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(!is_background && !ghost),
                        depth_compare: Some(if is_background {
                            wgpu::CompareFunction::Always
                        } else {
                            wgpu::CompareFunction::GreaterEqual
                        }),
                        stencil: Default::default(),
                        bias: if !is_background && !ghost {
                            face_bias
                        } else {
                            Default::default()
                        },
                    }),
                    multisample: wgpu::MultisampleState {
                        count: sample_count,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: ghost.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let pipelines = Self {
                background: create(
                    "reference UI background",
                    BACKGROUND_WGSL,
                    true,
                    "fs_main",
                    None,
                ),
                mesh: create(
                    "reference UI shaded",
                    MESH_SHADED_WGSL,
                    false,
                    "fs_main",
                    None,
                ),
                ghost: create(
                    "reference UI ghost",
                    MESH_SHADED_WGSL,
                    false,
                    "fs_ghost",
                    None,
                ),
            };
            finish(pipelines, &|| {
                let unclipped = |name, cull_mode| {
                    create(
                        name,
                        MESH_SHADED_WGSL,
                        false,
                        "fs_main_unclipped",
                        cull_mode,
                    )
                };
                (
                    unclipped("unclipped shaded", None),
                    unclipped("unclipped shaded back-culled", Some(wgpu::Face::Back)),
                )
            })
        })
    }
}

/// DX12 consumes HLSL generated from the same WGSL; every entry point must
/// translate for each stage it declares.
#[cfg(test)]
pub(crate) fn assert_hlsl(module: &wgpu::naga::Module, info: &wgpu::naga::valid::ModuleInfo) {
    use wgpu::naga::back::hlsl;
    let mut text = String::new();
    let reflection = hlsl::Writer::new(&mut text, &hlsl::Options::default(), &Default::default())
        .write(module, info, None)
        .unwrap();
    assert!(!text.is_empty());
    assert_eq!(
        reflection.entry_point_names.len(),
        module.entry_points.len()
    );
    for entry in reflection.entry_point_names {
        entry.unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of};
    use wgpu::naga;

    #[test]
    fn wgsl_vulkan_11_msl_and_hlsl() {
        for source in [
            format!("{SHARED_WGSL}\n{BACKGROUND_WGSL}"),
            format!("{SHARED_WGSL}\n{MESH_SHADED_WGSL}"),
            format!("{SHARED_WGSL}\n{PICKING_ID_WGSL}"),
            edge_source(),
        ] {
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
            let options = naga::back::spv::Options {
                lang_version: (1, 3),
                ..Default::default()
            };
            let words = naga::back::spv::write_vec(&module, &info, &options, None).unwrap();
            assert_eq!(words[1], 0x0001_0300);
            let mut options = naga::back::msl::Options {
                lang_version: (2, 0),
                fake_missing_bindings: false,
                ..Default::default()
            };
            for entry in &module.entry_points {
                let mut resources = naga::back::msl::EntryPointResources {
                    sizes_buffer: Some(7),
                    ..Default::default()
                };
                for binding in 0..5 {
                    resources.resources.insert(
                        naga::ResourceBinding { group: 0, binding },
                        naga::back::msl::BindTarget {
                            buffer: Some(binding as u8),
                            ..Default::default()
                        },
                    );
                }
                for (group, buffer) in [(1, 5), (2, 6)] {
                    resources.resources.insert(
                        naga::ResourceBinding { group, binding: 0 },
                        naga::back::msl::BindTarget {
                            buffer: Some(buffer),
                            ..Default::default()
                        },
                    );
                }
                options
                    .per_entry_point_map
                    .insert(entry.name.clone(), resources);
            }
            let (text, translation) =
                naga::back::msl::write_string(&module, &info, &options, &Default::default())
                    .unwrap();
            assert!(!text.is_empty());
            for entry in translation.entry_point_names {
                entry.unwrap();
            }
            assert_hlsl(&module, &info);
        }
    }

    #[test]
    fn uniform_layouts_match_wgsl() {
        let module = naga::front::wgsl::parse_str(SHARED_WGSL).unwrap();
        let contracts = [
            (
                "CameraUniform",
                size_of::<CameraUniform>(),
                align_of::<CameraUniform>(),
                vec![0, 64, 128, 192, 208, 224, 240, 256],
            ),
            (
                "MaterialThemeUniform",
                size_of::<MaterialThemeUniform>(),
                align_of::<MaterialThemeUniform>(),
                vec![0, 16, 32, 48, 64, 80, 84, 88, 92],
            ),
            (
                "ClipPlaneUniform",
                size_of::<ClipPlaneUniform>(),
                align_of::<ClipPlaneUniform>(),
                vec![0, 48, 52, 56, 60],
            ),
            (
                "RevisionBlendUniform",
                size_of::<RevisionBlendUniform>(),
                align_of::<RevisionBlendUniform>(),
                vec![0, 4, 8, 12],
            ),
            (
                "BackgroundUniform",
                size_of::<BackgroundUniform>(),
                align_of::<BackgroundUniform>(),
                vec![
                    offset_of!(BackgroundUniform, vp_top),
                    offset_of!(BackgroundUniform, vp_bot),
                    offset_of!(BackgroundUniform, viewport_size),
                ],
            ),
        ];
        for (name, size, align, offsets) in contracts {
            assert_eq!(align, 16);
            let ty = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap()
                .1;
            let naga::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("struct")
            };
            assert_eq!(*span as usize, size, "{name}");
            assert_eq!(
                members
                    .iter()
                    .map(|m| m.offset as usize)
                    .collect::<Vec<_>>(),
                offsets,
                "{name}"
            );
        }
        assert_eq!(size_of::<MeshVertex>(), 28);
        assert_eq!(size_of::<MeshInstance>(), 144);
        assert_eq!(offset_of!(MeshInstance, normal), 64);
        assert_eq!(offset_of!(MeshInstance, step_rgb), 112);
        assert_eq!(offset_of!(MeshInstance, flags), 124);
        assert_eq!(offset_of!(MeshInstance, mirrored), 128);
        assert_eq!(offset_of!(MeshInstance, alpha), 132);
        assert_eq!(offset_of!(MeshInstance, instance_id), 136);
        assert_eq!(offset_of!(MeshInstance, _pad), 140);
        assert_eq!(align_of::<MeshInstance>(), 16);
        let layout = MeshInstance::layout();
        assert_eq!(layout.attributes.len(), 12);
        assert_eq!(layout.attributes[11].offset, 136);
        assert_eq!(layout.attributes[11].shader_location, 14);
        assert_eq!(layout.attributes[11].format, wgpu::VertexFormat::Uint32);
    }

    #[test]
    fn metal_pipelines_are_clean() {
        let backend = GpuBackendAdapter::new().unwrap();
        let bindings = FrameBindings::new(&backend.device);
        let depth = if backend.report.depth32_stencil8 {
            wgpu::TextureFormat::Depth32FloatStencil8
        } else {
            wgpu::TextureFormat::Depth24PlusStencil8
        };
        let ShadedPipelines {
            background: _,
            mesh: _,
            ghost: _,
        } = ShadedPipelines::new(&backend, &bindings, depth, 1).unwrap();
        assert_eq!(
            backend.validation.errors(),
            0,
            "{:?}",
            backend.validation.messages()
        );
        assert_eq!(
            backend.validation.warnings(),
            0,
            "{:?}",
            backend.validation.messages()
        );
        println!("pipelines: validation errors=0 warnings=0");
    }
}
