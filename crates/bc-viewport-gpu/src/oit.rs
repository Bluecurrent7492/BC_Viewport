// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Two-tier OIT, inserted after ghosts and before overlays.
//!
//! Tier A is a lock-free linked-list A-buffer: 12-byte nodes contain straight
//! display-sRGB RGBA8, f32 reversed depth and a next index. Resolve retains the
//! nearest eight (depth descending, packed RGBA descending breaks ties).
//! `.opaqueRecovery` recovers ALL remaining allocated nodes as one tail:
//! alpha-weighted display colour and product transmittance, behind the eight
//! exact layers. Integer two-word sums of RGB8*alpha8, alpha8, and rounded
//! -ln(1-alpha)*4096 make this bit-deterministic in any list traversal order.
//! Alpha=1 tails explicitly have zero transmittance. Pool exhaustion drops
//! excess nodes without accessing them and reports drops; selection of dropped
//! nodes is not order independent. Determinism is guaranteed within the pool.
//!
//! Each stored display colour is decoded ONCE before linear premultiplication
//! and over-compositing. Tail colour is averaged in display space then decoded
//! once. The final linear premultiplied result blends One/OneMinusSrcAlpha;
//! the sRGB attachment performs its one hardware encode. Tier B accumulates
//! decoded linear colours. Neither tier double-encodes or blends sRGB bytes.
//!
//! Production Tier A uses SINGLE-SAMPLE geometry. The bounded Metal experiment
//! found no SHADER_EARLY_DEPTH_TEST support and four storage-write invocations
//! per pixel at 4x even without multisample texture reads. For 4x input depth,
//! one fullscreen pass resolves the farthest (minimum Reversed-Z) sample into
//! private Depth32Float. The caller's original depth texture must include
//! TEXTURE_BINDING usage at BOTH 1x and 4x, and COPY_SRC at 1x; OIT creates a depth-only view.
//! This retains nodes visible in ANY sample. Composite runs once per sample,
//! filters against the ORIGINAL sample's opaque depth, then selects its eight
//! nearest layers and tail. This preserves opaque sample coverage, including
//! internal opaque and edge-core boundaries, without duplicating nodes.
//! Transparent geometry/colour/depth remain pixel-centre sampled: transparent
//! silhouettes and sloping intersections retain a <=1-pixel approximation.
//!
//! Collect manually textureLoads single-sample opaque depth and discards when
//! fragment z < opaque z, BEFORE any storage write. Equality passes with zero
//! epsilon, matching GreaterEqual. A depth-only snapshot supplies shader reads
//! while the original/resolved candidate stays in Load/Store attachment layout.
//! The original 4x sample texture remains unchanged for per-sample compositing.
//! One collect pass draws the whole transparent list, instanced once per batch,
//! followed by one composite and (at 4x only) preceded by one depth resolve.
//! There are no per-triangle passes, masks or spinlocks. Tier-A geometry is
//! pixel-rate; BOTH tiers use sample-rate COMPOSITING at 4x via sample_index.
//! Composite blends each sample's result into its original opaque colour.
//! Tier B keeps accumulation/revealage multisampled through that composite:
//! averaging the two MRTs first would incorrectly shade opaque-only samples.
//! Tier A's gate requires MULTISAMPLED_SHADING; Tier B requires it only for
//! a requested 4x target, never at 1x. Tier B always requires INDEPENDENT_BLEND
//! for its distinct MRT blends. Its 1x shader has no sample-rate inputs.
//! Its private targets cost 9 bytes/pixel/sample (Rgba16Float + R8Unorm):
//! 8,294,400 bytes at 1280x720 1x, or 33,177,600 bytes at 4x, before padding.
//! There are no separate single-sample accumulation/revealage resolve targets.
//!
//! Constants: eight exact layers; K=16 pooled nodes/pixel, capped by BOTH device
//! storage binding and buffer limits; tail optical-depth scale 4096; WBOIT
//! weight cap 300 (f16 headroom). At 1280x720 the uncapped node pool is
//! 176,947,200 bytes, plus 3,686,400-byte heads, the same-size immutable clear
//! source, 16-byte counters and 16-byte extent. At 4x, add 4 bytes/pixel
//! for resolved depth, before implementation-dependent texture padding
//! (3,686,400 bytes at 1280x720). A 128 MiB binding
//! limit caps the pool to 134,217,720 bytes / 11,184,810 nodes. Per frame,
//! copy all-ones heads and clear counters; nodes need not be cleared.
//! With that cap, total owned storage is 141,590,552 bytes at 1x or
//! 145,276,952 bytes at 4x (no visibility/dummy textures).

use crate::scene_gpu::{BodyBuffers, GpuDrawBatch};
use crate::shaders::{FrameBindings, MeshInstance, MeshVertex, SHARED_WGSL};
use crate::{GpuBackendAdapter, GpuError};
use bc_viewport_types::{OitMode, ViewportParams};
use wgpu::util::DeviceExt;

/// Exact layer count, single-sourced from the baseline parameters.
pub const EXACT_LAYERS: u32 = ViewportParams::BASELINE.oit_tier_a_layers;
pub(crate) const POOL_LAYERS: u32 = 16;
const OPTICAL_DEPTH_SCALE: f32 = 4096.0;

#[derive(Clone, Copy, Debug)]
pub struct OitConfig {
    pub width: u32,
    pub height: u32,
    pub sample_count: u32,
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    /// Maximum node-pool bytes (heads/counters are separate). None preserves
    /// device-limit sizing. Below one 12-byte node, Auto degrades to Tier B;
    /// explicit ExactTierA returns the existing unsupported-tier error.
    pub pool_budget_bytes: Option<u64>,
}

/// Node count rounded down to whole 12-byte nodes and clamped to device limits.
/// The dimension/layer product uses u128 (at most 96 bits for three u32s),
/// then clamps to the budget, both byte limits and u32 node-index capacity.
pub fn pool_capacity_for(config: &OitConfig, binding_limit: u64, buffer_limit: u64) -> u32 {
    clamped_pool_capacity(
        config.width,
        config.height,
        POOL_LAYERS,
        config.pool_budget_bytes.unwrap_or(u64::MAX),
        binding_limit,
        buffer_limit,
    )
}

fn clamped_pool_capacity(
    width: u32,
    height: u32,
    layers: u32,
    budget: u64,
    binding_limit: u64,
    buffer_limit: u64,
) -> u32 {
    (u128::from(width) * u128::from(height) * u128::from(layers))
        .min(u128::from(binding_limit / 12))
        .min(u128::from(buffer_limit / 12))
        .min(u128::from(budget / 12))
        .min(u128::from(u32::MAX)) as u32
}

#[cfg(test)]
mod budget_arithmetic_tests {
    use super::*;

    #[test]
    fn extreme_pool_dimensions_clamp_without_overflow() {
        let config = OitConfig {
            width: u32::MAX,
            height: u32::MAX,
            sample_count: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            depth_format: wgpu::TextureFormat::Depth32Float,
            pool_budget_bytes: Some(u64::MAX),
        };
        assert_eq!(pool_capacity_for(&config, u64::MAX, u64::MAX), u32::MAX);
        assert_eq!(pool_capacity_for(&config, 1000, 2000), 83);
        assert_eq!(pool_capacity_for(&config, 0, u64::MAX), 0);
        assert_eq!(pool_capacity_for(&config, u64::MAX, 0), 0);
        for (width, height, layers, expected) in [
            (0, u32::MAX, u32::MAX, 0),
            (u32::MAX, 0, u32::MAX, 0),
            (u32::MAX, u32::MAX, 0, 0),
            (1, 1, 1, 1),
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            (1280, 720, 16, 14_745_600),
        ] {
            assert_eq!(
                clamped_pool_capacity(width, height, layers, u64::MAX, u64::MAX, u64::MAX),
                expected
            );
        }
        let mut previous = 0;
        for (budget, expected) in [
            (0, 0),
            (1, 0),
            (11, 0),
            (12, 1),
            (13, 1),
            (24, 2),
            (25, 2),
            (u64::MAX, u32::MAX),
        ] {
            let actual =
                clamped_pool_capacity(u32::MAX, u32::MAX, u32::MAX, budget, u64::MAX, u64::MAX);
            assert_eq!(actual, expected);
            assert!(actual >= previous, "increasing budget reduced capacity");
            previous = actual;
        }
        let mut previous_limit_capacity = 0;
        for limit in [0, 1, 11, 12, 24, 1000, u64::MAX] {
            let cap =
                clamped_pool_capacity(u32::MAX, u32::MAX, u32::MAX, u64::MAX, limit, u64::MAX);
            assert!(u64::from(cap) * 12 <= limit);
            assert!(
                cap >= previous_limit_capacity,
                "increasing device limit reduced capacity"
            );
            previous_limit_capacity = cap;
            assert_eq!(
                cap,
                clamped_pool_capacity(u32::MAX, u32::MAX, u32::MAX, u64::MAX, u64::MAX, limit)
            );
        }
        for (size, expected) in [(0, 0), (1, 256), (16, 4096), (u32::MAX, u32::MAX)] {
            assert_eq!(
                clamped_pool_capacity(size, 16, 16, u64::MAX, u64::MAX, u64::MAX),
                expected
            );
            assert_eq!(
                clamped_pool_capacity(16, size, 16, u64::MAX, u64::MAX, u64::MAX),
                expected
            );
            assert_eq!(
                clamped_pool_capacity(16, 16, size, u64::MAX, u64::MAX, u64::MAX),
                expected
            );
        }
        println!(
            "extreme dimension/layer/budget cases exact; monotone budget nodes=0,0,0,1,1,2,2,4294967295; normal 1280x720x16=14745600"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OitTier {
    ExactA,
    WboitB,
}

/// All attachments remain valid for later passes. `color` is the multisample
/// view when present; `resolve` is its single-sample destination (None at 1x).
/// Tier A requires `depth.texture()` to have TEXTURE_BINDING usage at 1x/4x.
/// At 1x it also requires COPY_SRC for the shader-read depth snapshot.
pub struct OitFrame<'a> {
    pub bodies: &'a [BodyBuffers],
    pub instances: &'a wgpu::Buffer,
    pub transparent: &'a [GpuDrawBatch],
    pub bindings: &'a FrameBindings,
    pub color: &'a wgpu::TextureView,
    pub resolve: Option<&'a wgpu::TextureView>,
    pub depth: &'a wgpu::TextureView,
}

/// Capability only, independent of viewport dimensions. Extent allocation
/// constraints are additionally checked by `new`; Auto falls back to B only
/// when B's independent capability gate succeeds, otherwise it returns an error.
pub fn tier_a_supported(backend: &GpuBackendAdapter) -> bool {
    let limits = backend.device.limits();
    backend.adapter.get_downlevel_capabilities().flags.contains(
        wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE
            | wgpu::DownlevelFlags::MULTISAMPLED_SHADING,
    ) && limits.max_storage_buffers_per_shader_stage >= 3
        && limits.max_storage_buffer_binding_size >= 12
        && limits.max_buffer_size >= 16
        && limits.max_bind_groups >= 2
}

/// Viewport-independent gate for the requested 1x or 4x Tier-B sample count.
pub fn tier_b_supported(backend: &GpuBackendAdapter, sample_count: u32) -> bool {
    tier_b_missing(
        backend,
        sample_count,
        backend.adapter.get_downlevel_capabilities().flags,
    )
    .is_none()
}

fn tier_b_missing(
    backend: &GpuBackendAdapter,
    sample_count: u32,
    flags: wgpu::DownlevelFlags,
) -> Option<&'static str> {
    let limits = backend.device.limits();
    if ![1, 4].contains(&sample_count) {
        return Some("WboitTierB requires sample_count 1 or 4");
    }
    if !flags.contains(wgpu::DownlevelFlags::INDEPENDENT_BLEND) {
        return Some("WboitTierB requires DownlevelFlags::INDEPENDENT_BLEND");
    }
    if sample_count > 1 && !flags.contains(wgpu::DownlevelFlags::MULTISAMPLED_SHADING) {
        return Some("WboitTierB requires DownlevelFlags::MULTISAMPLED_SHADING");
    }
    if limits.max_color_attachments < 2 {
        return Some("WboitTierB requires max_color_attachments >= 2");
    }
    // Rgba16Float (8 bytes, aligned to 2) then R8Unorm (1 byte, aligned to 1).
    if limits.max_color_attachment_bytes_per_sample < 9 {
        return Some("WboitTierB requires max_color_attachment_bytes_per_sample >= 9");
    }
    if limits.max_bind_groups < 2 || limits.max_sampled_textures_per_shader_stage < 2 {
        return Some(
            "WboitTierB requires max_bind_groups >= 2 and max_sampled_textures_per_shader_stage >= 2",
        );
    }
    for format in [
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureFormat::R8Unorm,
    ] {
        let features = backend.adapter.get_texture_format_features(format);
        if !features
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING)
            || !features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE)
        {
            return Some(
                "WboitTierB requires blendable, renderable, sampleable Rgba16Float and R8Unorm",
            );
        }
        if !features.flags.sample_count_supported(sample_count) {
            return Some("WboitTierB formats do not support the requested sample_count");
        }
    }
    None
}

const MESH: &str = include_str!("../shaders/oit_mesh.wgsl");
const FULLSCREEN: &str = include_str!("../shaders/oit_fullscreen.wgsl");
const STORAGE: &str = include_str!("../shaders/oit_storage.wgsl");
const COLLECT: &str = include_str!("../shaders/oit_tier_a_collect.wgsl");
const RESOLVE: &str = include_str!("../shaders/oit_resolve.wgsl");
fn exact_resolve_source(samples: u32) -> String {
    format!(
        "const OPTICAL_DEPTH_SCALE: f32 = {OPTICAL_DEPTH_SCALE:.1};\n{FULLSCREEN}\n{STORAGE}\n{}\n{RESOLVE}",
        sample_depth_source(samples)
    )
}
const ACCUM: &str = include_str!("../shaders/oit_tier_b_accum.wgsl");
const B_RESOLVE: &str = include_str!("../shaders/oit_tier_b_resolve.wgsl");
fn tier_b_resolve_source(samples: u32) -> String {
    if samples == 4 {
        B_RESOLVE
            .replace(
                "@builtin(position) p: vec4<f32>",
                "@builtin(position) p: vec4<f32>, @builtin(sample_index) sample: u32",
            )
            .replace("texture_2d<f32>", "texture_multisampled_2d<f32>")
            .replace("vec2<i32>(p.xy), 0)", "vec2<i32>(p.xy), i32(sample))")
    } else {
        B_RESOLVE.to_owned()
    }
}
const DEPTH_RESOLVE: &str = include_str!("../shaders/oit_depth_resolve.wgsl");
fn sample_depth_source(samples: u32) -> &'static str {
    if samples == 4 {
        include_str!("../shaders/oit_sample_depth.wgsl")
    } else {
        "fn oit_sample_visible(z: f32, pixel: vec2<i32>, sample: u32) -> bool { return true; }"
    }
}

struct DepthResolve {
    view: wgpu::TextureView,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

struct Exact {
    nodes: wgpu::Buffer,
    heads: wgpu::Buffer,
    head_clear: wgpu::Buffer,
    counters: wgpu::Buffer,
    size: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    collect: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
    capacity: u32,
    depth_resolve: Option<DepthResolve>,
    sampled_depth: wgpu::TextureView,
}

struct Weighted {
    accum: wgpu::TextureView,
    reveal: wgpu::TextureView,
    group: wgpu::BindGroup,
    collect: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
}

enum Resources {
    A(Exact),
    B(Weighted),
}

pub struct OitRenderer {
    backend: GpuBackendAdapter,
    config: OitConfig,
    mode: OitMode,
    resources: Resources,
    #[cfg(test)]
    stats: OitStats,
}

/// Counts actual OIT render-pass/draw encoding sites, excluding caller passes.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OitStats {
    pub passes: u32,
    pub draws: u32,
    pub geometry_draws: u32,
}

fn texture(
    device: &wgpu::Device,
    config: &OitConfig,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("OIT private target"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | if samples == 1
                    && matches!(
                        format,
                        wgpu::TextureFormat::Depth32Float
                            | wgpu::TextureFormat::Depth32FloatStencil8
                            | wgpu::TextureFormat::Depth24PlusStencil8
                    )
                {
                    wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn target(
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState {
        format,
        blend,
        write_mask: wgpu::ColorWrites::ALL,
    })
}

#[allow(clippy::too_many_arguments)]
fn pipeline(
    backend: &GpuBackendAdapter,
    frame: &FrameBindings,
    config: &OitConfig,
    extra: Option<&wgpu::BindGroupLayout>,
    source: &str,
    mesh: bool,
    targets: &[Option<wgpu::ColorTargetState>],
    depth: DepthMode,
) -> wgpu::RenderPipeline {
    let device = &backend.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("OIT WGSL"),
        source: wgpu::ShaderSource::Wgsl(format!("{SHARED_WGSL}\n{source}").into()),
    });
    backend.validation.compilation_info(&shader);
    let mut layouts = vec![Some(&frame.layout)];
    if let Some(extra) = extra {
        layouts.push(Some(extra));
    }
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("OIT layout"),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let buffers = [Some(MeshVertex::layout()), Some(MeshInstance::layout())];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("OIT pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: if mesh { &buffers } else { &[] },
        },
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: (!matches!(depth, DepthMode::None)).then_some(wgpu::DepthStencilState {
            format: config.depth_format,
            depth_write_enabled: Some(matches!(depth, DepthMode::Write)),
            depth_compare: Some(if matches!(depth, DepthMode::Write) {
                wgpu::CompareFunction::Always
            } else {
                wgpu::CompareFunction::GreaterEqual
            }),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: config.sample_count,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[derive(Clone, Copy)]
enum DepthMode {
    None,
    Test,
    Write,
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn texture_entry(binding: u32, multisampled: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}
fn attachment<'a>(
    view: &'a wgpu::TextureView,
    resolve: Option<&'a wgpu::TextureView>,
    load: wgpu::LoadOp<wgpu::Color>,
) -> Option<wgpu::RenderPassColorAttachment<'a>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: resolve,
        ops: wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        },
    })
}

#[cfg(test)]
#[path = "oit_tests.rs"]
mod tests;
/// Preserve each present aspect in writable attachment layout. Collect
/// pipelines still disable depth writes; Load/Store avoids a read-only-layout
/// transition whose store operation Vulkan synchronization validation rejects.
pub(crate) fn load_store_depth(
    view: &wgpu::TextureView,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: match view.texture().format() {
            wgpu::TextureFormat::Depth32FloatStencil8
            | wgpu::TextureFormat::Depth24PlusStencil8 => Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            _ => None,
        },
    }
}
fn draw_batch(pass: &mut wgpu::RenderPass<'_>, frame: &OitFrame<'_>, batch: &GpuDrawBatch) {
    let body = frame
        .bodies
        .iter()
        .find(|b| b.body_def_id == batch.body_def_id)
        .expect("OIT batches must reference uploaded bodies");
    pass.set_vertex_buffer(0, body.vertices.slice(..));
    pass.set_vertex_buffer(1, frame.instances.slice(..));
    pass.set_index_buffer(body.indices.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..body.index_count, 0, batch.instances.clone());
}

impl OitRenderer {
    pub fn new(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        config: &OitConfig,
        mode: OitMode,
    ) -> Result<Self, GpuError> {
        Self::new_selected(
            backend,
            bindings,
            config,
            mode,
            tier_a_supported(backend),
            backend.adapter.get_downlevel_capabilities().flags,
        )
    }

    fn new_selected(
        backend: &GpuBackendAdapter,
        bindings: &FrameBindings,
        config: &OitConfig,
        mode: OitMode,
        supported: bool,
        tier_b_flags: wgpu::DownlevelFlags,
    ) -> Result<Self, GpuError> {
        let limits = backend.device.limits();
        let pixels = u64::from(config.width) * u64::from(config.height);
        if config.width == 0
            || config.height == 0
            || config.width > limits.max_texture_dimension_2d
            || config.height > limits.max_texture_dimension_2d
            || ![1, 4].contains(&config.sample_count)
            || crate::validate_color_format(config.color_format).is_err()
        {
            return Err(GpuError(
                "OIT needs a nonzero supported extent, 1x/4x and RGBA8/BGRA8 sRGB".into(),
            ));
        }
        let supported = supported
            && pixels * 4 <= limits.max_storage_buffer_binding_size
            && pixels * 4 <= limits.max_buffer_size
            && pool_capacity_for(
                config,
                limits.max_storage_buffer_binding_size,
                limits.max_buffer_size,
            ) > 0;
        if mode == OitMode::ExactTierA && !supported {
            return Err(GpuError(
                "ExactTierA requires FRAGMENT_WRITABLE_STORAGE, MULTISAMPLED_SHADING and sufficient storage-buffer limits".into(),
            ));
        }
        let exact = mode != OitMode::WboitTierB && supported;
        if !exact {
            if let Some(reason) = tier_b_missing(backend, config.sample_count, tier_b_flags) {
                return Err(GpuError(if mode == OitMode::Auto {
                    format!(
                        "Auto has no supported OIT tier: ExactTierA lacks required fragment storage/sample-shading capabilities or limits; {reason}"
                    )
                } else {
                    reason.to_owned()
                }));
            }
        }
        let resources = backend.validation.scoped(&backend.device, || {
            if exact {
                Resources::A(Self::exact(backend, bindings, config))
            } else {
                Resources::B(Self::weighted(backend, bindings, config))
            }
        })?;
        Ok(Self {
            backend: backend.clone(),
            config: *config,
            mode,
            resources,
            #[cfg(test)]
            stats: OitStats::default(),
        })
    }

    pub fn tier(&self) -> OitTier {
        match self.resources {
            Resources::A(_) => OitTier::ExactA,
            Resources::B(_) => OitTier::WboitB,
        }
    }

    pub fn resize(&mut self, bindings: &FrameBindings, config: &OitConfig) -> Result<(), GpuError> {
        *self = Self::new(&self.backend, bindings, config, self.mode)?;
        Ok(())
    }

    /// Counter words: attempted nodes, dropped nodes, reserved, reserved.
    /// COPY_SRC permits asynchronous diagnostic readback; no frame stalls.
    pub fn tier_a_counters(&self) -> Option<&wgpu::Buffer> {
        match &self.resources {
            Resources::A(a) => Some(&a.counters),
            Resources::B(_) => None,
        }
    }
    pub fn pool_capacity(&self) -> u32 {
        match &self.resources {
            Resources::A(a) => a.capacity,
            Resources::B(_) => 0,
        }
    }

    fn exact(backend: &GpuBackendAdapter, frame: &FrameBindings, config: &OitConfig) -> Exact {
        let device = &backend.device;
        let limits = device.limits();
        let pixels = u64::from(config.width) * u64::from(config.height);
        let capacity = pool_capacity_for(
            config,
            limits.max_storage_buffer_binding_size,
            limits.max_buffer_size,
        );
        let storage = |label, bytes| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let nodes = storage("OIT 12B nodes", u64::from(capacity) * 12);
        let heads = storage("OIT heads", pixels * 4);
        let counters = storage("OIT counters", 16);
        let head_clear = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("OIT head sentinel"),
            contents: bytemuck::cast_slice(&vec![u32::MAX; pixels as usize]),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let size = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("OIT extent"),
            contents: bytemuck::cast_slice(&[config.width, config.height, 0, capacity]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("OIT A storage layout"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_entry(3, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: config.sample_count == 4,
                    },
                    count: None,
                },
            ],
        });
        let geometry_config = OitConfig {
            sample_count: 1,
            depth_format: if config.sample_count > 1 {
                wgpu::TextureFormat::Depth32Float
            } else {
                config.depth_format
            },
            ..*config
        };
        let collect = pipeline(
            backend,
            frame,
            &geometry_config,
            Some(&layout),
            &format!("{MESH}\n{STORAGE}\n{COLLECT}"),
            true,
            &[],
            DepthMode::Test,
        );
        let resolve = pipeline(
            backend,
            frame,
            config,
            Some(&layout),
            &exact_resolve_source(config.sample_count),
            false,
            &[target(
                config.color_format,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            )],
            DepthMode::None,
        );
        let depth_resolve = (config.sample_count > 1).then(|| {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("OIT opaque depth sampling"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: true,
                    },
                    count: None,
                }],
            });
            let view = texture(device, config, wgpu::TextureFormat::Depth32Float, 1);
            let pipeline = pipeline(
                backend,
                frame,
                &geometry_config,
                Some(&layout),
                &format!("{FULLSCREEN}\n{DEPTH_RESOLVE}"),
                false,
                &[],
                DepthMode::Write,
            );
            DepthResolve {
                view,
                layout,
                pipeline,
            }
        });
        let sampled_depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("OIT candidate depth shader snapshot"),
                size: wgpu::Extent3d {
                    width: config.width,
                    height: config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: geometry_config.depth_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            });
        Exact {
            nodes,
            heads,
            head_clear,
            counters,
            size,
            layout,
            collect,
            resolve,
            capacity,
            depth_resolve,
            sampled_depth,
        }
    }

    fn weighted(
        backend: &GpuBackendAdapter,
        frame: &FrameBindings,
        config: &OitConfig,
    ) -> Weighted {
        let device = &backend.device;
        let accum = texture(
            device,
            config,
            wgpu::TextureFormat::Rgba16Float,
            config.sample_count,
        );
        let reveal = texture(
            device,
            config,
            wgpu::TextureFormat::R8Unorm,
            config.sample_count,
        );
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("OIT B textures"),
            entries: &[
                texture_entry(0, config.sample_count == 4),
                texture_entry(1, config.sample_count == 4),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("OIT B resolve"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&accum),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&reveal),
                },
            ],
        });
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let multiplicative = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::OneMinusSrc,
            operation: wgpu::BlendOperation::Add,
        };
        let collect = pipeline(
            backend,
            frame,
            config,
            None,
            &format!("{MESH}\n{ACCUM}"),
            true,
            &[
                target(
                    wgpu::TextureFormat::Rgba16Float,
                    Some(wgpu::BlendState {
                        color: additive,
                        alpha: additive,
                    }),
                ),
                target(
                    wgpu::TextureFormat::R8Unorm,
                    Some(wgpu::BlendState {
                        color: multiplicative,
                        alpha: multiplicative,
                    }),
                ),
            ],
            DepthMode::Test,
        );
        let resolve = pipeline(
            backend,
            frame,
            config,
            Some(&layout),
            &format!(
                "{FULLSCREEN}\n{}",
                tier_b_resolve_source(config.sample_count)
            ),
            false,
            &[target(
                config.color_format,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            )],
            DepthMode::None,
        );
        Weighted {
            accum,
            reveal,
            group,
            collect,
            resolve,
        }
    }

    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, frame: &OitFrame<'_>) {
        #[cfg(test)]
        {
            self.stats = OitStats::default();
        }
        match &self.resources {
            Resources::A(a) => {
                assert!(
                    frame
                        .depth
                        .texture()
                        .usage()
                        .contains(wgpu::TextureUsages::TEXTURE_BINDING),
                    "Tier A requires opaque depth TEXTURE_BINDING usage at 1x and 4x"
                );
                let source = frame
                    .depth
                    .texture()
                    .create_view(&wgpu::TextureViewDescriptor {
                        aspect: wgpu::TextureAspect::DepthOnly,
                        ..Default::default()
                    });
                let depth = if let Some(resolve) = &a.depth_resolve {
                    let group = self
                        .backend
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("OIT source opaque depth"),
                            layout: &resolve.layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&source),
                            }],
                        });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("OIT farthest-sample candidate depth resolve"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &resolve.view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(&resolve.pipeline);
                    pass.set_bind_group(0, &frame.bindings.group, &[]);
                    pass.set_bind_group(1, &group, &[]);
                    pass.draw(0..3, 0..1);
                    #[cfg(test)]
                    {
                        self.stats.passes += 1;
                        self.stats.draws += 1;
                    }
                    drop(pass);
                    &resolve.view
                } else {
                    &source
                };
                // A writable-layout attachment cannot alias a sampled binding,
                // even when the pipeline disables depth writes. Copy only the
                // single-sample candidate; retain the original MSAA samples.
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: depth.texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: a.sampled_depth.texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                );
                let group = self
                    .backend
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("OIT A storage and opaque depth"),
                        layout: &a.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: a.nodes.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: a.heads.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: a.counters.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: a.size.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&a.sampled_depth),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(
                                    if self.config.sample_count == 1 {
                                        &a.sampled_depth
                                    } else {
                                        &source
                                    },
                                ),
                            },
                        ],
                    });
                encoder.copy_buffer_to_buffer(
                    &a.head_clear,
                    0,
                    &a.heads,
                    0,
                    u64::from(self.config.width) * u64::from(self.config.height) * 4,
                );
                encoder.clear_buffer(&a.counters, 0, None);
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("OIT instanced lock-free collect"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(load_store_depth(
                            a.depth_resolve
                                .as_ref()
                                .map_or(frame.depth, |resolve| &resolve.view),
                        )),
                        ..Default::default()
                    });
                    pass.set_pipeline(&a.collect);
                    pass.set_bind_group(0, &frame.bindings.group, &[]);
                    pass.set_bind_group(1, &group, &[]);
                    #[cfg(test)]
                    {
                        self.stats.passes += 1;
                    }
                    for batch in frame.transparent {
                        draw_batch(&mut pass, frame, batch);
                        #[cfg(test)]
                        {
                            self.stats.draws += 1;
                            self.stats.geometry_draws += 1;
                        }
                    }
                }
                Self::composite(encoder, frame, &a.resolve, &group);
            }
            Resources::B(b) => {
                {
                    let colors = [
                        attachment(
                            &b.accum,
                            None,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        ),
                        attachment(&b.reveal, None, wgpu::LoadOp::Clear(wgpu::Color::WHITE)),
                    ];
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("OIT WBOIT accumulation"),
                        color_attachments: &colors,
                        depth_stencil_attachment: Some(load_store_depth(frame.depth)),
                        ..Default::default()
                    });
                    pass.set_pipeline(&b.collect);
                    pass.set_bind_group(0, &frame.bindings.group, &[]);
                    #[cfg(test)]
                    {
                        self.stats.passes += 1;
                    }
                    for batch in frame.transparent {
                        draw_batch(&mut pass, frame, batch);
                        #[cfg(test)]
                        {
                            self.stats.draws += 1;
                            self.stats.geometry_draws += 1;
                        }
                    }
                }
                Self::composite(encoder, frame, &b.resolve, &b.group);
            }
        }
        #[cfg(test)]
        {
            self.stats.passes += 1;
            self.stats.draws += 1;
        }
    }

    #[cfg(test)]
    pub fn stats(&self) -> OitStats {
        self.stats
    }

    fn composite(
        encoder: &mut wgpu::CommandEncoder,
        frame: &OitFrame<'_>,
        pipeline: &wgpu::RenderPipeline,
        group: &wgpu::BindGroup,
    ) {
        let colors = [attachment(frame.color, frame.resolve, wgpu::LoadOp::Load)];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("OIT composite over opaque"),
            color_attachments: &colors,
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &frame.bindings.group, &[]);
        pass.set_bind_group(1, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
