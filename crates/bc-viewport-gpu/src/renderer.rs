// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Blocking headless sRGB renderer, finite Reversed-Z, and extension pass slots.

use crate::oit::{OitConfig, OitFrame, OitRenderer, OitTier};
use crate::scene_gpu::{BodyBuffers, GpuDrawBatch, GpuSceneBuffers};
use crate::shaders::{EdgePipelines, EdgeSettings, ShadedPipelines};
use crate::{FrameBindings, GpuBackendAdapter, GpuError};
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    scene::SceneStore,
};
use bc_viewport_types::{
    ClipPlaneUniform, DisplayMode, InstanceId, OitMode, RevisionBlendUniform, ThemeKind,
};

#[derive(Clone, Debug)]
pub struct FrameStyle {
    pub theme: ThemeKind,
    pub use_step_color: bool,
    pub clip: ClipPlaneUniform,
    pub display_mode: DisplayMode,
    pub oit_mode: OitMode,
    pub revision_blend: RevisionBlendUniform,
    pub instance_alpha: Vec<(InstanceId, f32)>,
    pub device_pixel_ratio: f32,
    /// Optional OIT node-pool budget; None preserves device-limit behaviour.
    pub pool_budget_bytes: Option<u64>,
}

impl Default for FrameStyle {
    fn default() -> Self {
        Self {
            theme: ThemeKind::default(),
            use_step_color: false,
            clip: ClipPlaneUniform::default(),
            display_mode: DisplayMode::ShadedWithEdges,
            oit_mode: OitMode::Auto,
            revision_blend: RevisionBlendUniform::default(),
            instance_alpha: Vec::new(),
            device_pixel_ratio: 1.0,
            pool_budget_bytes: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// Top-left origin, tightly packed sRGB RGBA8 (alpha is linear).
    pub pixels: Vec<u8>,
}

/// Only closed-solid draw ranges are supplied to the stencil-cap extension.
pub struct StencilCapContext<'a> {
    pub bodies: &'a [BodyBuffers],
    pub instance_buffer: &'a wgpu::Buffer,
    pub opaque_closed: &'a [GpuDrawBatch],
    pub section_excluded_closed: &'a [GpuDrawBatch],
    pub bindings: &'a FrameBindings,
}

/// Object-safe extension point for section caps. Implementations encode
/// into the existing pass after section-excluded geometry, before overlays.
/// Core installs `NoopStencilCapHook`; open-shell ranges are never supplied.
pub trait StencilCapHook {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, context: &StencilCapContext<'_>);
}

#[derive(Default)]
pub struct NoopStencilCapHook;

impl StencilCapHook for NoopStencilCapHook {
    fn render(&mut self, _: &mut wgpu::RenderPass<'_>, _: &StencilCapContext<'_>) {}
}

/// Object-safe extension point for the final overlay slot. Core installs
/// NoopOverlayPass; extensions may encode into the final resumed pass.
pub trait OverlayPass {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, bindings: &FrameBindings);
}

#[derive(Default)]
pub struct NoopOverlayPass;

impl OverlayPass for NoopOverlayPass {
    fn render(&mut self, _: &mut wgpu::RenderPass<'_>, _: &FrameBindings) {}
}

/// Separate-pass OIT integration contract. The main pass has stored colour,
/// depth and stencil. `color` is the multisampled view when MSAA is enabled.
/// If attaching original `depth`, preserve both aspects with Load/Store,
/// disable pipeline depth/stencil writes, and match `sample_count`.
/// Built-in TierA collects at1x; for MSAA it reduces the farthest sample for
/// collection, then tests original opaque depth per sample during compositing.
/// Leave colour/depth stored for overlays.
/// No intermediate pass resolves: the overlay slot performs the sole resolve.
pub struct OitPassContext<'a> {
    pub color: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    pub sample_count: u32,
    pub bindings: &'a FrameBindings,
    pub scene: &'a GpuSceneBuffers,
}

/// Optional override of the built-in OIT slot. None selects lazy built-in OIT.
pub trait OitPass {
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, context: &OitPassContext<'_>);
}

#[derive(Clone, Copy, Debug)]
pub struct RenderTargetReport {
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub sample_count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub background_draws: usize,
    pub opaque_draws: usize,
    pub section_draws: usize,
    pub ghost_draws: usize,
    /// Includes ghost wires; also included in ghost_draws, not double-counted
    /// in total_draws. Instance count is unique drawn instances, not invocations.
    pub edge_draws: usize,
    pub total_draws: usize,
    pub instances_drawn: usize,
    pub transparent_batches: Vec<GpuDrawBatch>,
    pub oit_tier: Option<OitTier>,
    pub oit_passes: usize,
    pub oit_draws: usize,
    /// Extra opaque-line core protection, only when OIT and coloured edges run.
    pub edge_depth_passes: usize,
    pub edge_depth_draws: usize,
}

pub struct HeadlessRenderer {
    backend: GpuBackendAdapter,
    width: u32,
    height: u32,
    report: RenderTargetReport,
    bindings: FrameBindings,
    pipelines: ShadedPipelines,
    edges: EdgePipelines,
    edge_bias: f32,
    edge_pull_k: f32,
    stats: FrameStats,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    msaa_view: Option<wgpu::TextureView>,
    depth_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_bytes_per_row: u32,
    scene: Option<GpuSceneBuffers>,
    stencil_cap: Box<dyn StencilCapHook>,
    overlay: Box<dyn OverlayPass>,
    oit: Option<Box<dyn OitPass>>,
    oit_renderer: Option<OitRenderer>,
    oit_mode_cache: Option<OitMode>,
    oit_extent: [u32; 2],
    oit_budget_cache: Option<u64>,
}

impl HeadlessRenderer {
    pub fn scene_buffers(&self) -> Option<&GpuSceneBuffers> {
        self.scene.as_ref()
    }

    pub fn backend(&self) -> &GpuBackendAdapter {
        &self.backend
    }

    pub fn new(backend: &GpuBackendAdapter, width: u32, height: u32) -> Result<Self, GpuError> {
        Self::new_with_color_format(backend, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(Into::into)
    }

    /// Render to either native BGRA8 sRGB or headless RGBA8 sRGB.
    /// Readback always returns RGBA channel order.
    pub fn new_with_color_format(
        backend: &GpuBackendAdapter,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, crate::ColorTargetError> {
        crate::validate_color_format(color_format)?;
        let device = &backend.device;
        let limits = device.limits();
        if width == 0
            || height == 0
            || width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
        {
            return Err(
                GpuError("Render extent must be nonzero and within device limits".into()).into(),
            );
        }
        let padded_bytes_per_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback_size = u64::from(padded_bytes_per_row) * u64::from(height);
        if readback_size > limits.max_buffer_size {
            return Err(GpuError("Readback exceeds max_buffer_size".into()).into());
        }
        let depth_format = if backend.report.depth32_stencil8 {
            wgpu::TextureFormat::Depth32FloatStencil8
        } else {
            wgpu::TextureFormat::Depth24PlusStencil8
        };
        let color_features = backend.adapter.get_texture_format_features(color_format);
        let depth_features = backend.adapter.get_texture_format_features(depth_format);
        let sample_count = if color_features.flags.sample_count_supported(4)
            && depth_features.flags.sample_count_supported(4)
            && color_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
        {
            4
        } else {
            1
        };
        let report = RenderTargetReport {
            color_format,
            depth_format,
            sample_count,
        };
        let (bindings, color, color_view, msaa_view, depth_view, readback) =
            backend.validation.scoped(device, || {
                let bindings = FrameBindings::new(device);
                let texture = |label, format, count, usage| {
                    device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: count,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage,
                        view_formats: &[],
                    })
                };
                let color = texture(
                    "resolved sRGB",
                    color_format,
                    1,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                );
                let color_view = color.create_view(&Default::default());
                let msaa_view = (sample_count == 4).then(|| {
                    texture(
                        "MSAA sRGB",
                        color_format,
                        4,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    )
                    .create_view(&Default::default())
                });
                let depth_view = texture(
                    "Reversed-Z depth stencil",
                    depth_format,
                    sample_count,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                )
                .create_view(&Default::default());
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("padded readback"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (bindings, color, color_view, msaa_view, depth_view, readback)
            })?;
        let pipelines = ShadedPipelines::new_with_color_format(
            backend,
            &bindings,
            depth_format,
            sample_count,
            color_format,
        )?;
        let edges = EdgePipelines::new_with_color_format(
            backend,
            &bindings,
            depth_format,
            sample_count,
            color_format,
        )?;
        Ok(Self {
            backend: backend.clone(),
            width,
            height,
            report,
            bindings,
            pipelines,
            edges,
            // Measurements found no common box/Spindle window. Keep the neutral bias
            // rather than silently deploying the leaking box-only candidate.
            edge_bias: 0.0,
            edge_pull_k: 0.0,
            stats: FrameStats::default(),
            color,
            color_view,
            msaa_view,
            depth_view,
            readback,
            padded_bytes_per_row,
            scene: None,
            stencil_cap: Box::new(NoopStencilCapHook),
            overlay: Box::new(NoopOverlayPass),
            oit: None,
            oit_renderer: None,
            oit_mode_cache: None,
            oit_extent: [0; 2],
            oit_budget_cache: None,
        })
    }

    pub fn target_report(&self) -> RenderTargetReport {
        self.report
    }

    pub fn last_stats(&self) -> FrameStats {
        self.stats.clone()
    }

    pub fn set_stencil_cap_hook(&mut self, hook: Box<dyn StencilCapHook>) {
        self.stencil_cap = hook;
    }

    pub fn set_overlay_pass(&mut self, overlay: Box<dyn OverlayPass>) {
        self.overlay = overlay;
    }

    pub fn set_oit_pass(&mut self, pass: Option<Box<dyn OitPass>>) {
        self.oit = pass;
    }

    /// Resize main targets now, but retain OIT allocations untouched until a
    /// later transparent frame actually needs the new extent.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        if [width, height] == [self.width, self.height] {
            return Ok(());
        }
        let mut next =
            Self::new_with_color_format(&self.backend, width, height, self.report.color_format)?;
        next.scene = self.scene.take();
        next.oit_renderer = self.oit_renderer.take();
        next.oit_mode_cache = self.oit_mode_cache.take();
        next.oit_extent = self.oit_extent;
        next.oit_budget_cache = self.oit_budget_cache;
        next.edge_bias = self.edge_bias;
        next.edge_pull_k = self.edge_pull_k;
        std::mem::swap(&mut next.stencil_cap, &mut self.stencil_cap);
        std::mem::swap(&mut next.overlay, &mut self.overlay);
        std::mem::swap(&mut next.oit, &mut self.oit);
        *self = next;
        Ok(())
    }

    fn prepare_builtin_oit(
        &mut self,
        mode: OitMode,
        pool_budget_bytes: Option<u64>,
    ) -> Result<(), GpuError> {
        // Texture sampling is only enabled once transparency may run. A new
        // opaque-only renderer never allocates sampled depth or OIT resources.
        if !self
            .depth_view
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            self.depth_view = self.backend.validation.scoped(&self.backend.device, || {
                self.backend
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("OIT-readable opaque depth"),
                        size: wgpu::Extent3d {
                            width: self.width,
                            height: self.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: self.report.sample_count,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.report.depth_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | if self.report.sample_count == 1 {
                                wgpu::TextureUsages::COPY_SRC
                            } else {
                                wgpu::TextureUsages::empty()
                            },
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            })?;
        }
        let config = OitConfig {
            width: self.width,
            height: self.height,
            sample_count: self.report.sample_count,
            color_format: self.report.color_format,
            depth_format: self.report.depth_format,
            pool_budget_bytes,
        };
        if self.oit_mode_cache != Some(mode) || self.oit_budget_cache != pool_budget_bytes {
            self.oit_renderer = Some(OitRenderer::new(
                &self.backend,
                &self.bindings,
                &config,
                mode,
            )?);
            self.oit_mode_cache = Some(mode);
            self.oit_budget_cache = pool_budget_bytes;
        } else if self.oit_extent != [self.width, self.height] {
            self.oit_renderer
                .as_mut()
                .expect("cached OIT mode")
                .resize(&self.bindings, &config)?;
        }
        self.oit_extent = [self.width, self.height];
        Ok(())
    }

    /// Encode, submit and wait for completion; never copies or maps readback.
    pub fn render_frame(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<(), GpuError> {
        if style.clip.active_count > 3 || style.clip.planes.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(GpuError(
                "Clip planes must be finite with active_count <= 3".into(),
            ));
        }
        if !style.device_pixel_ratio.is_finite() || style.device_pixel_ratio <= 0.0 {
            return Err(GpuError(
                "Device pixel ratio must be finite and positive".into(),
            ));
        }
        if let Some(gpu) = &mut self.scene {
            gpu.sync_with_alpha(scene, &style.instance_alpha)?;
        } else {
            let mut gpu = GpuSceneBuffers::new(&self.backend, scene)?;
            gpu.sync_with_alpha(scene, &style.instance_alpha)?;
            self.scene = Some(gpu);
        }
        let built_in_oit = self.oit.is_none()
            && style.display_mode != DisplayMode::Wireframe
            && !self
                .scene
                .as_ref()
                .expect("scene uploaded")
                .batches
                .transparent
                .is_empty();
        if built_in_oit {
            self.prepare_builtin_oit(style.oit_mode, style.pool_budget_bytes)?;
        }
        let viewport = ViewportRect::try_new(self.width as f64, self.height as f64)
            .map_err(|e| GpuError(e.to_string()))?;
        let ortho_height = camera.ortho_height() as f32;
        let camera = camera.to_uniform(viewport);
        let backend = &self.backend;
        let gpu = self.scene.as_ref().expect("scene uploaded");
        let face_count = |batches: &[GpuDrawBatch]| {
            if style.display_mode == DisplayMode::Wireframe {
                0
            } else {
                batches.len()
            }
        };
        let opaque_draws =
            face_count(&gpu.batches.opaque_closed) + face_count(&gpu.batches.opaque_open);
        let section_draws = face_count(&gpu.batches.section_excluded_closed)
            + face_count(&gpu.batches.section_excluded_open);
        let mut edge_draws = if style.display_mode == DisplayMode::Shaded {
            0
        } else {
            [
                &gpu.batches.opaque_closed,
                &gpu.batches.opaque_open,
                &gpu.batches.section_excluded_closed,
                &gpu.batches.section_excluded_open,
            ]
            .into_iter()
            .flatten()
            .filter(|b| gpu.bodies[b.body_def_id.0 as usize].edge_segment_count > 0)
            .count()
        };
        let protect_edges = style.display_mode == DisplayMode::ShadedWithEdges
            && edge_draws > 0
            && !gpu.batches.transparent.is_empty()
            && (built_in_oit || self.oit.is_some());
        let edge_depth_draws = if protect_edges { edge_draws } else { 0 };
        if style.display_mode != DisplayMode::Shaded {
            edge_draws += gpu
                .batches
                .transparent
                .iter()
                .filter(|b| gpu.bodies[b.body_def_id.0 as usize].edge_segment_count > 0)
                .count();
        }
        let ghost_edges = if style.display_mode == DisplayMode::Shaded {
            0
        } else {
            gpu.batches
                .ghost
                .iter()
                .filter(|b| gpu.bodies[b.body_def_id.0 as usize].edge_segment_count > 0)
                .count()
        };
        let ghost_draws = face_count(&gpu.batches.ghost) + ghost_edges;
        let oit_tier =
            built_in_oit.then(|| self.oit_renderer.as_ref().expect("prepared OIT").tier());
        // TierA/4x reduces the FARTHEST opaque sample for candidate collection;
        // composite tests the original opaque depth per sample. Unit tests
        // compare collect+composite+reduction counts with encoding counters.
        let farthest_depth_reduction =
            usize::from(oit_tier == Some(OitTier::ExactA) && self.report.sample_count == 4);
        let oit_passes = if built_in_oit {
            2 + farthest_depth_reduction
        } else {
            0
        };
        let oit_draws = if built_in_oit {
            gpu.batches.transparent.len() + 1 + farthest_depth_reduction
        } else {
            0
        };
        self.stats = FrameStats {
            background_draws: 1,
            opaque_draws,
            section_draws,
            edge_draws: edge_draws + ghost_edges,
            ghost_draws,
            total_draws: 1
                + opaque_draws
                + section_draws
                + edge_draws
                + ghost_draws
                + oit_draws
                + edge_depth_draws,
            instances_drawn: [
                &gpu.batches.opaque_closed,
                &gpu.batches.opaque_open,
                &gpu.batches.section_excluded_closed,
                &gpu.batches.section_excluded_open,
                &gpu.batches.ghost,
            ]
            .into_iter()
            .flatten()
            .map(|b| b.instances.len())
            .sum::<usize>()
                + if built_in_oit || style.display_mode != DisplayMode::Shaded {
                    gpu.batches
                        .transparent
                        .iter()
                        .map(|b| b.instances.len())
                        .sum::<usize>()
                } else {
                    0
                },
            transparent_batches: gpu.batches.transparent.clone(),
            oit_tier,
            oit_passes,
            oit_draws,
            edge_depth_passes: usize::from(protect_edges),
            edge_depth_draws,
        };
        let stencil_cap = &mut self.stencil_cap;
        let overlay = &mut self.overlay;
        let oit = &mut self.oit;
        let oit_renderer = &mut self.oit_renderer;
        let submission = backend.validation.scoped(&backend.device, || {
            self.bindings.update(
                &backend.queue,
                &camera,
                style.theme,
                style.use_step_color,
                &style.clip,
                [self.width, self.height],
            );
            self.bindings.update_style(&backend.queue, style);
            backend.queue.write_buffer(
                &self.edges.settings,
                0,
                bytemuck::bytes_of(&EdgeSettings {
                    width_px: bc_viewport_types::ViewportParams::BASELINE.edge_width_logical_px
                        * style.device_pixel_ratio,
                    bias: self.edge_bias,
                    pull_k: self.edge_pull_k,
                    ortho_height,
                }),
            );
            let mut encoder =
                backend
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Background -> 1 -> 2 -> 3 -> 4a -> OIT -> 4c"),
                    });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Background -> Pass1 -> Pass2 -> Pass3 -> Ghost"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: self.msaa_view.as_ref().unwrap_or(&self.color_view),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0),
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &self.bindings.group, &[]);
                pass.set_pipeline(&self.pipelines.background);
                pass.draw(0..3, 0..1);
                pass.set_pipeline(&self.pipelines.mesh);
                if style.display_mode != DisplayMode::Wireframe {
                    draw_batches(&mut pass, gpu, &gpu.batches.opaque_closed);
                    draw_batches(&mut pass, gpu, &gpu.batches.opaque_open);
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    &gpu.batches.opaque_closed,
                    &self.edges,
                    style.display_mode,
                    false,
                );
                draw_edges(
                    &mut pass,
                    gpu,
                    &gpu.batches.opaque_open,
                    &self.edges,
                    style.display_mode,
                    false,
                );
                pass.set_bind_group(0, &self.bindings.unclipped_group, &[]);
                pass.set_pipeline(&self.pipelines.mesh);
                if style.display_mode != DisplayMode::Wireframe {
                    draw_batches(&mut pass, gpu, &gpu.batches.section_excluded_closed);
                    draw_batches(&mut pass, gpu, &gpu.batches.section_excluded_open);
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    &gpu.batches.section_excluded_closed,
                    &self.edges,
                    style.display_mode,
                    false,
                );
                draw_edges(
                    &mut pass,
                    gpu,
                    &gpu.batches.section_excluded_open,
                    &self.edges,
                    style.display_mode,
                    false,
                );
                pass.set_bind_group(0, &self.bindings.group, &[]);
                stencil_cap.render(
                    &mut pass,
                    &StencilCapContext {
                        bodies: &gpu.bodies,
                        instance_buffer: &gpu.instances,
                        opaque_closed: &gpu.batches.opaque_closed,
                        section_excluded_closed: &gpu.batches.section_excluded_closed,
                        bindings: &self.bindings,
                    },
                );
                // Pass 4a: ghost surfaces and wires see opaque depth but never
                // modify it. Back surfaces remain visible through front ones.
                if style.display_mode != DisplayMode::Wireframe {
                    pass.set_pipeline(&self.pipelines.ghost);
                    draw_batches(&mut pass, gpu, &gpu.batches.ghost);
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    &gpu.batches.ghost,
                    &self.edges,
                    style.display_mode,
                    true,
                );
            }
            if protect_edges {
                // Colour edge quads deliberately do not write depth. Protect
                // only their >=50% coverage cores from translucent layers behind
                // them; keep the AA fringe non-occluding. Same projection/bias.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("OIT-only opaque edge-core depth"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: self.msaa_view.as_ref().unwrap_or(&self.color_view),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &self.bindings.group, &[]);
                for batches in [&gpu.batches.opaque_closed, &gpu.batches.opaque_open] {
                    draw_edge_batches(
                        &mut pass,
                        gpu,
                        batches,
                        &self.edges.depth_core,
                        &self.edges.group,
                    );
                }
                pass.set_bind_group(0, &self.bindings.unclipped_group, &[]);
                for batches in [
                    &gpu.batches.section_excluded_closed,
                    &gpu.batches.section_excluded_open,
                ] {
                    draw_edge_batches(
                        &mut pass,
                        gpu,
                        batches,
                        &self.edges.depth_core,
                        &self.edges.group,
                    );
                }
            }
            // Pass 4b: custom override or lazy built-in OIT, original depth
            // stored/read-only. No OIT composite resolves the MSAA colour.
            if let Some(oit) = oit {
                oit.record(
                    &mut encoder,
                    &OitPassContext {
                        color: self.msaa_view.as_ref().unwrap_or(&self.color_view),
                        depth: &self.depth_view,
                        sample_count: self.report.sample_count,
                        bindings: &self.bindings,
                        scene: gpu,
                    },
                );
            } else if built_in_oit {
                let renderer = oit_renderer.as_mut().expect("prepared OIT");
                renderer.record(
                    &mut encoder,
                    &OitFrame {
                        bodies: &gpu.bodies,
                        instances: &gpu.instances,
                        transparent: &gpu.batches.transparent,
                        bindings: &self.bindings,
                        color: self.msaa_view.as_ref().unwrap_or(&self.color_view),
                        resolve: None,
                        depth: &self.depth_view,
                    },
                );
                #[cfg(test)]
                {
                    let actual = renderer.stats();
                    assert_eq!(actual.passes as usize, oit_passes);
                    assert_eq!(actual.draws as usize, oit_draws);
                }
            }
            {
                // Pass 4c always resumes stored attachments. Resolve exactly
                // once per frame here, even with no overlay draws.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Pass4c overlay / final resolve"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: self.msaa_view.as_ref().unwrap_or(&self.color_view),
                        depth_slice: None,
                        resolve_target: self.msaa_view.as_ref().map(|_| &self.color_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &self.bindings.group, &[]);
                if style.display_mode != DisplayMode::Shaded {
                    // reference UI translucent outlines follow their faces. Unlike
                    // opaque Wireframe lines, these test the stored opaque depth.
                    draw_edge_batches(
                        &mut pass,
                        gpu,
                        &gpu.batches.transparent,
                        &self.edges.depth,
                        &self.edges.group,
                    );
                }
                overlay.render(&mut pass, &self.bindings);
            }
            backend.queue.submit([encoder.finish()])
        })?;
        backend
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| GpuError(e.to_string()))?;
        self.check_errors()
    }

    fn check_errors(&self) -> Result<(), GpuError> {
        if self.backend.validation.errors() != 0 {
            return Err(GpuError(format!(
                "GPU errors: {:?}",
                self.backend.validation.messages()
            )));
        }
        Ok(())
    }

    /// Preserves the blocking readback API on top of render_frame.
    pub fn render_rgba8(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<RgbaImage, GpuError> {
        self.render_frame(scene, camera, style)?;
        let backend = &self.backend;
        let submission = backend.validation.scoped(&backend.device, || {
            let mut encoder =
                backend
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("RGBA8 readback only"),
                    });
            encoder.copy_texture_to_buffer(
                self.color.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.padded_bytes_per_row),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            backend.queue.submit([encoder.finish()])
        })?;
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        backend
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| GpuError(e.to_string()))?;
        receive
            .recv()
            .map_err(|e| GpuError(e.to_string()))?
            .map_err(|e| GpuError(e.to_string()))?;
        let mapped = self
            .readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| GpuError(e.to_string()))?;
        let mut pixels = unpack_rows(&mapped, self.width, self.height, self.padded_bytes_per_row);
        if self.report.color_format == wgpu::TextureFormat::Bgra8UnormSrgb {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        drop(mapped);
        self.readback.unmap();
        self.check_errors()?;
        Ok(RgbaImage {
            width: self.width,
            height: self.height,
            pixels,
        })
    }
}

fn draw_batches(pass: &mut wgpu::RenderPass<'_>, gpu: &GpuSceneBuffers, batches: &[GpuDrawBatch]) {
    for batch in batches {
        let body = &gpu.bodies[batch.body_def_id.0 as usize];
        pass.set_vertex_buffer(1, gpu.instances.slice(..));
        pass.set_vertex_buffer(0, body.vertices.slice(..));
        pass.set_index_buffer(body.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..body.index_count, 0, batch.instances.clone());
    }
}

fn draw_edges(
    pass: &mut wgpu::RenderPass<'_>,
    gpu: &GpuSceneBuffers,
    batches: &[GpuDrawBatch],
    pipelines: &EdgePipelines,
    mode: DisplayMode,
    is_ghost: bool,
) {
    if mode == DisplayMode::Shaded || batches.is_empty() {
        return;
    }
    // Always-pass, non-writing wire quads avoid depth-writing AA fringe halos.
    let pipeline = if is_ghost {
        &pipelines.ghost
    } else if mode == DisplayMode::Wireframe {
        &pipelines.wire
    } else {
        &pipelines.depth
    };
    draw_edge_batches(pass, gpu, batches, pipeline, &pipelines.group);
}

fn draw_edge_batches(
    pass: &mut wgpu::RenderPass<'_>,
    gpu: &GpuSceneBuffers,
    batches: &[GpuDrawBatch],
    pipeline: &wgpu::RenderPipeline,
    settings: &wgpu::BindGroup,
) {
    if batches.is_empty() {
        return;
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(2, settings, &[]);
    pass.set_vertex_buffer(0, gpu.instances.slice(..));
    for batch in batches {
        let body = &gpu.bodies[batch.body_def_id.0 as usize];
        if body.edge_segment_count == 0 {
            continue;
        }
        pass.set_bind_group(1, &body.edge_group, &[]);
        pass.draw(0..body.edge_segment_count * 6, batch.instances.clone());
    }
}

fn unpack_rows(mapped: &[u8], width: u32, height: u32, pitch: u32) -> Vec<u8> {
    let row_bytes = width as usize * 4;
    let mut pixels = Vec::with_capacity(row_bytes * height as usize);
    for row in mapped.chunks_exact(pitch as usize).take(height as usize) {
        pixels.extend_from_slice(&row[..row_bytes]);
    }
    pixels
}

#[cfg(test)]
#[path = "edge_measurement.rs"]
mod edge_measurement;

#[cfg(test)]
#[path = "ghost_tests.rs"]
mod ghost_tests;

#[cfg(test)]
#[path = "headless_oit_tests.rs"]
mod headless_oit_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_core::scene::RevisionView;
    use bc_viewport_fixtures::spindle_unit_a_rev_c;
    use bc_viewport_types::{InstanceId, ThemePalette};

    fn expected_background(x: u32, y: u32, width: u32, height: u32, theme: ThemeKind) -> [u8; 4] {
        let p = ThemePalette::for_kind(theme);
        let dx = (x as f32 + 0.5 - 0.5 * width as f32) / (1.2 * width as f32);
        let dy = (y as f32 + 0.5 - 0.18 * height as f32) / (0.9 * height as f32);
        let t = (dx.hypot(dy) / 0.78).clamp(0.0, 1.0);
        let mut rgba = [255; 4];
        for (channel, value) in rgba.iter_mut().enumerate().take(3) {
            *value =
                ((p.vp_top[channel] * (1.0 - t) + p.vp_bot[channel] * t) * 255.0).round() as u8;
        }
        rgba
    }

    #[test]
    fn unaligned_readback_matches_studio_background() {
        let backend = GpuBackendAdapter::new().unwrap();
        let mut renderer = HeadlessRenderer::new(&backend, 333, 197).unwrap();
        for theme in [ThemeKind::Dark, ThemeKind::Light] {
            let image = renderer
                .render_rgba8(
                    &SceneStore::new(),
                    &CameraCore::default(),
                    &FrameStyle {
                        theme,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(image.pixels.len(), 333 * 197 * 4);
            // The sRGB render target encodes linear → 8-bit in hardware (D3D documents
            // a 0.6 ULP allowance; Metal's exact bound is unverified). Measured on the
            // reference GPU: one-level errors are symmetric (high ≈ low), so there is no
            // systematic bias. Anything beyond 1/255 is a real colour error.
            let (mut max_diff, mut high, mut low) = (0u8, 0usize, 0usize);
            for y in 0..197 {
                for x in 0..333 {
                    let index = (y * 333 + x) as usize * 4;
                    let expected = expected_background(x, y, 333, 197, theme);
                    for c in 0..4 {
                        let actual = image.pixels[index + c];
                        max_diff = max_diff.max(actual.abs_diff(expected[c]));
                        high += usize::from(actual > expected[c]);
                        low += usize::from(actual < expected[c]);
                    }
                }
            }
            println!(
                "{theme:?}: max_channel_diff={max_diff}/255, one level high={high}, one level low={low}, of {}",
                333 * 197 * 4
            );
            assert!(max_diff <= 1, "{theme:?} background max diff {max_diff}");
        }
        assert_eq!(backend.validation.errors(), 0);
        assert_eq!(backend.validation.warnings(), 0);
        println!("333x197 readback: dark/light background within 1/255 PASS; errors=0 warnings=0");
    }

    #[test]
    fn spindle_frame_and_pass_slots_are_clean() {
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        let mut camera = CameraCore::default();
        camera
            .fit_aabb(
                &scene.world_aabb(RevisionView::New),
                ViewportRect::try_new(640.0, 360.0).unwrap(),
                1.0,
            )
            .unwrap();
        let mut renderer = HeadlessRenderer::new(&backend, 640, 360).unwrap();
        let image = renderer
            .render_rgba8(&scene, &camera, &FrameStyle::default())
            .unwrap();
        assert_eq!(renderer.last_stats().section_draws, 0);
        let mesh_pixels = image
            .pixels
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, pixel)| {
                let expected = expected_background(
                    *i as u32 % 640,
                    *i as u32 / 640,
                    640,
                    360,
                    ThemeKind::Dark,
                );
                pixel.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
            })
            .count();
        assert!(mesh_pixels > 1000, "mesh must actually be drawn");
        let colored = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    use_step_color: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(image.pixels, colored.pixels);
        // Reject the whole world, then exempt one visible instance from clipping.
        let clip = ClipPlaneUniform {
            planes: [[0.0, 0.0, 0.0, 1.0]; 3],
            active_count: 1,
            _pad: [0; 3],
        };
        let clipped = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    clip,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(image.pixels, clipped.pixels);
        for y in 0..360 {
            for x in 0..640 {
                let offset = ((y * 640 + x) * 4) as usize;
                let expected = expected_background(x, y, 640, 360, ThemeKind::Dark);
                assert!(
                    clipped.pixels[offset..offset + 4]
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a.abs_diff(b) <= 1),
                    "non-exempt instance escaped clipping"
                );
            }
        }
        scene
            .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], true))
            .unwrap()
            .unwrap();
        let excluded = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    clip,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(excluded.pixels, clipped.pixels);
        assert_eq!(renderer.last_stats().section_draws, 1);
        println!(
            "target: {:?}; mesh pixels={mesh_pixels}; errors={} warnings={}",
            renderer.target_report(),
            backend.validation.errors(),
            backend.validation.warnings()
        );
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
    }

    #[test]
    fn display_modes_have_required_draws() {
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        let mut camera = CameraCore::default();
        camera
            .fit_aabb(
                &scene.world_aabb(RevisionView::New),
                ViewportRect::try_new(320.0, 240.0).unwrap(),
                1.0,
            )
            .unwrap();
        let mut renderer = HeadlessRenderer::new(&backend, 320, 240).unwrap();
        let mut outputs = Vec::new();
        for display_mode in [
            DisplayMode::ShadedWithEdges,
            DisplayMode::Shaded,
            DisplayMode::Wireframe,
        ] {
            outputs.push(
                renderer
                    .render_rgba8(
                        &scene,
                        &camera,
                        &FrameStyle {
                            display_mode,
                            ..Default::default()
                        },
                    )
                    .unwrap(),
            );
            let stats = renderer.last_stats();
            match display_mode {
                DisplayMode::Shaded => {
                    assert_eq!(stats.edge_draws, 0);
                    assert_eq!(stats.opaque_draws, 18);
                }
                DisplayMode::Wireframe => {
                    assert_eq!(stats.opaque_draws + stats.section_draws, 0);
                    assert_eq!(stats.edge_draws, 18);
                }
                DisplayMode::ShadedWithEdges => {
                    assert_eq!(stats.opaque_draws, 18);
                    assert_eq!(stats.edge_draws, 18);
                }
            }
            println!("Gate3.2 {display_mode:?}: {stats:?}");
        }
        assert_ne!(outputs[0], outputs[1]);
        assert_ne!(outputs[1], outputs[2]);
        assert_eq!(backend.validation.errors(), 0);
        assert_eq!(backend.validation.warnings(), 0);
    }

    #[test]
    fn w2_shaded_four_golden_rgba_unchanged() {
        // Independent decoded RGBA identities, shared with hook/explode
        // regressions. No dependency on generated local PNG artifacts.
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        let mut camera = CameraCore::default();
        camera
            .home(
                &scene.world_aabb(RevisionView::New),
                ViewportRect::try_new(1280.0, 720.0).unwrap(),
            )
            .unwrap();
        let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
        for (theme, use_step_color, expected) in crate::golden_baseline::W2_HASHES {
            let image = renderer
                .render_rgba8(
                    &scene,
                    &camera,
                    &FrameStyle {
                        theme,
                        use_step_color,
                        display_mode: DisplayMode::Shaded,
                        ..Default::default()
                    },
                )
                .unwrap();
            let hash = crate::golden_baseline::rgba_fnv64(&image.pixels);
            assert_eq!(hash, expected, "{theme:?} STEP={use_step_color}");
            assert_eq!(renderer.last_stats().edge_draws, 0);
            // Optional raw artifact for the external PNG byte-identity check;
            // the caller owns a uniquely allocated scratch directory.
            if let Some(directory) = std::env::var_os("BC_VIEWPORT_W2_RGBA_DIR") {
                std::fs::write(
                    std::path::Path::new(&directory)
                        .join(format!("{theme:?}_{use_step_color}.rgba")),
                    &image.pixels,
                )
                .unwrap();
            }
            println!("golden {theme:?} STEP={use_step_color}: RGBA FNV={hash:016x} unchanged");
        }
        if let Some(path) = std::env::var_os("BC_VIEWPORT_P6_RGBA") {
            let image = renderer
                .render_rgba8(&scene, &camera, &FrameStyle::default())
                .unwrap();
            std::fs::write(path, &image.pixels).unwrap();
        }
    }
}
