// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Blocking headless sRGB renderer, finite Reversed-Z, and extension pass slots.

use crate::oit::{OitConfig, OitFrame, OitRenderer, OitTier};
use crate::scene_gpu::{BatchClass, BodyBuffers, GpuDrawBatch, GpuSceneBuffers};
use crate::shaders::{EdgePipelines, EdgeSettings, ShadedPipelines};
use crate::surface::{FrameGuard, FrameSink, NativeImage, SurfaceTarget};
use crate::{FrameBindings, GpuBackendAdapter, GpuError, ValidationLog};
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    cull::{FrustumCuller, edge_margin_px},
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

#[derive(Default)]
struct CullLists {
    mesh: [Vec<GpuDrawBatch>; 6],
    edge: [Vec<GpuDrawBatch>; 6],
}

impl CullLists {
    fn fill(&mut self, gpu: &GpuSceneBuffers, mesh: &FrustumCuller, edge: &FrustumCuller) {
        for class in BatchClass::ALL {
            gpu.cull_batches(class, mesh, &mut self.mesh[class as usize]);
            gpu.cull_batches(class, edge, &mut self.edge[class as usize]);
        }
    }

    fn mesh(&self, class: BatchClass) -> &[GpuDrawBatch] {
        &self.mesh[class as usize]
    }

    fn edge(&self, class: BatchClass) -> &[GpuDrawBatch] {
        &self.edge[class as usize]
    }
}

/// Frame graph state shared by offscreen and swapchain presentation: pipelines,
/// bindings, MSAA/depth attachments, scene, hooks, OIT cache and stats. The
/// colour attachment is the only difference between the two callers, so
/// `render_into_view` takes it as the resolve target.
pub(crate) struct RenderCore {
    pub(crate) backend: GpuBackendAdapter,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) report: RenderTargetReport,
    pub(crate) bindings: FrameBindings,
    pub(crate) pipelines: ShadedPipelines,
    pub(crate) mesh_unclipped: wgpu::RenderPipeline,
    pub(crate) mesh_back_culled: wgpu::RenderPipeline,
    pub(crate) edges: EdgePipelines,
    pub(crate) edge_bias: f32,
    pub(crate) edge_pull_k: f32,
    stats: FrameStats,
    pub(crate) msaa_view: Option<wgpu::TextureView>,
    pub(crate) depth_view: wgpu::TextureView,
    pub(crate) scene: Option<GpuSceneBuffers>,
    cull: CullLists,
    culling_enabled: bool,
    backface_culling_enabled: bool,
    backface_culling_applied: bool,
    stencil_cap: Box<dyn StencilCapHook>,
    overlay: Box<dyn OverlayPass>,
    oit: Option<Box<dyn OitPass>>,
    pub(crate) oit_renderer: Option<OitRenderer>,
    oit_mode_cache: Option<OitMode>,
    pub(crate) oit_extent: [u32; 2],
    oit_budget_cache: Option<u64>,
}

pub struct HeadlessRenderer {
    core: RenderCore,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl HeadlessRenderer {
    pub fn scene_buffers(&self) -> Option<&GpuSceneBuffers> {
        self.core.scene.as_ref()
    }

    pub fn backend(&self) -> &GpuBackendAdapter {
        &self.core.backend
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
        // The original pre-split precedence: format, then extent, then the
        // headless readback budget; each check must reject on its own terms.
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
        // Checked u64 arithmetic: the row pitch must never overflow, so an
        // oversized request reports the budget error instead of panicking.
        let padded_bytes_per_row = (u64::from(width) * 4)
            .div_ceil(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
            .checked_mul(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
            .ok_or_else(|| GpuError("Readback row pitch overflow".to_string()))?;
        let readback_size = padded_bytes_per_row
            .checked_mul(u64::from(height))
            .ok_or_else(|| GpuError("Readback size overflow".to_string()))?;
        let padded_bytes_per_row = u32::try_from(padded_bytes_per_row)
            .map_err(|_| GpuError("Readback exceeds max_buffer_size".to_string()))?;
        if readback_size > limits.max_buffer_size {
            return Err(GpuError("Readback exceeds max_buffer_size".into()).into());
        }
        let core = RenderCore::new(backend, width, height, color_format)?;
        let staged = ValidationLog::scopes_checked(backend, || {
            let color = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("resolved sRGB"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let color_view = color.create_view(&Default::default());
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("padded readback"),
                size: readback_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (color, color_view, readback)
        });
        let (color, color_view, readback) = match staged {
            Ok(staged) => staged,
            Err(e) => return Err(GpuError(e.0).into()),
        };
        Ok(Self {
            core,
            color,
            color_view,
            readback,
            padded_bytes_per_row,
        })
    }

    pub fn target_report(&self) -> RenderTargetReport {
        self.core.report
    }

    pub fn last_stats(&self) -> FrameStats {
        self.core.stats.clone()
    }

    pub fn set_stencil_cap_hook(&mut self, hook: Box<dyn StencilCapHook>) {
        self.core.stencil_cap = hook;
    }

    pub fn set_overlay_pass(&mut self, overlay: Box<dyn OverlayPass>) {
        self.core.overlay = overlay;
    }

    pub fn set_oit_pass(&mut self, pass: Option<Box<dyn OitPass>>) {
        self.core.oit = pass;
    }

    /// Resize main targets now, but retain OIT allocations untouched until a
    /// later transparent frame actually needs the new extent.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        // The single loss source, consulted before the same-size fast path so a
        // loss seen by an earlier frame is never reported as a successful no-op.
        if let Some(reason) = self.core.backend.is_lost() {
            return Err(GpuError(format!("device lost: {reason}")));
        }
        if [width, height] == [self.core.width, self.core.height] {
            return Ok(());
        }
        let mut next = Self::new_with_color_format(
            &self.core.backend,
            width,
            height,
            self.core.report.color_format,
        )?;
        next.core.take_state_from(&mut self.core);
        *self = next;
        Ok(())
    }

    /// Encode, submit and wait for completion; never copies or maps readback.
    pub fn render_frame(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<(), GpuError> {
        let submission = self
            .core
            .render_into_view(scene, camera, style, &self.color_view)?;
        self.core.wait(submission)?;
        self.core.check_errors()
    }

    pub fn render_frame_before_submit(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
        before_submit: impl FnOnce(),
    ) -> Result<(), GpuError> {
        self.core.prepare_frame(scene, style)?;
        let submission =
            self.core
                .record_frame_with_hook(camera, style, &self.color_view, before_submit)?;
        self.core.wait(submission)?;
        self.core.check_errors()
    }
}

/// Presents the shared frame graph to a native `SurfaceTarget` swapchain.
/// Picking and capture go through [`Self::sync_scene`], which never acquires a
/// swapchain image, so acquire failures cannot disturb selection state.
pub struct SurfaceRenderer {
    core: RenderCore,
    target: SurfaceTarget,
}

impl SurfaceRenderer {
    /// Builds pipelines and attachments for the target's chosen colour format
    /// and extent. The target must already be configured.
    pub fn new(target: SurfaceTarget) -> Result<Self, GpuError> {
        let config = target.config();
        let core = RenderCore::new(target.backend(), config.width, config.height, config.format)?;
        Ok(Self { core, target })
    }

    pub fn target(&self) -> &SurfaceTarget {
        &self.target
    }

    pub fn target_report(&self) -> RenderTargetReport {
        self.core.report
    }

    pub fn backend(&self) -> &GpuBackendAdapter {
        &self.core.backend
    }

    pub fn scene_buffers(&self) -> Option<&GpuSceneBuffers> {
        self.core.scene.as_ref()
    }

    pub fn last_stats(&self) -> FrameStats {
        self.core.stats.clone()
    }

    pub fn set_stencil_cap_hook(&mut self, hook: Box<dyn StencilCapHook>) {
        self.core.stencil_cap = hook;
    }

    pub fn set_overlay_pass(&mut self, overlay: Box<dyn OverlayPass>) {
        self.core.overlay = overlay;
    }

    pub fn set_oit_pass(&mut self, pass: Option<Box<dyn OitPass>>) {
        self.core.oit = pass;
    }

    /// Uploads GPU scene buffers without acquiring a swapchain image.
    pub fn sync_scene(&mut self, scene: &SceneStore, style: &FrameStyle) -> Result<(), GpuError> {
        self.target.ensure_usable()?;
        self.core.sync_scene(scene, style)
    }

    /// All-or-nothing: the replacement attachments and the surface configure
    /// must both succeed before the new extent is published. Scene buffers,
    /// hooks and the OIT cache survive, exactly as in `HeadlessRenderer::resize`.
    /// An already-unusable target fails before the same-size fast path, so a
    /// dead swapchain is never reported as a successful no-op.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        // Usability and device loss are checked before the same-size fast path
        // and before any allocation, so a loss observed by an earlier present or
        // acquire is still reported by an otherwise-no-op resize.
        self.target.ensure_usable()?;
        if let Some(reason) = self.core.backend.is_lost() {
            return Err(GpuError(format!("device lost: {reason}")));
        }
        if [width, height] == self.target.extent() {
            return Ok(());
        }
        // Build the new attachments first: on failure nothing else has changed.
        let mut core = RenderCore::new(
            &self.core.backend,
            width,
            height,
            self.core.report.color_format,
        )?;
        // Reconfigures the swapchain, or restores the previous extent if the
        // configure fails, so the pair moves together or not at all.
        self.target.resize(width, height)?;
        core.take_state_from(&mut self.core);
        self.core = core;
        Ok(())
    }

    /// One frame from the current scene buffer state: prepare (scene sync, clip
    /// and pixel-ratio checks, OIT resources), acquire, draw through the shared
    /// graph into the swapchain view, submit and present. All preparation runs
    /// through the shared `drive_frame`, so a rejected frame never strands a
    /// swapchain image.
    pub fn render_and_present(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<(), GpuError> {
        let mark = self.core.backend.validation.mark();
        // Terminal is decided before anything is prepared or acquired, and the
        // error already carries the preserved reason.
        self.target.ensure_usable()?;
        let mut sink = SurfaceFrame {
            core: &mut self.core,
            scene,
            camera,
            style,
            mark,
        };
        self.target.present_frame(&mut sink)
    }

    /// One frame drawn by the caller into the swapchain image.
    ///
    /// Acquires an image (with the same recovery and terminal rules as
    /// [`Self::render_and_present`]), hands its view and size to `draw`, waits for
    /// the submission `draw` returns, then presents. The view is released before
    /// the image is presented, so `draw` must not keep it. The image has the
    /// renderer's colour format and extent; `draw` must submit its work itself
    /// and return that submission. The renderer's own scene, passes and
    /// preparation are not used.
    pub fn present_with<F>(&mut self, draw: F) -> Result<(), GpuError>
    where
        F: FnOnce(&wgpu::TextureView, [u32; 2]) -> Result<wgpu::SubmissionIndex, GpuError>,
    {
        let mark = self.core.backend.validation.mark();
        self.target.ensure_usable()?;
        let mut sink = CallerFrame {
            core: &self.core,
            mark,
            draw: Some(draw),
        };
        self.target.present_frame(&mut sink)
    }
}

/// The swapchain frame path as a `FrameSink`: `prepare` is everything
/// `render_into_view` can reject before an image exists, `draw` is the graph
/// itself.
struct SurfaceFrame<'a> {
    core: &'a mut RenderCore,
    scene: &'a SceneStore,
    camera: &'a CameraCore,
    style: &'a FrameStyle,
    mark: usize,
}

impl FrameSink<NativeImage> for SurfaceFrame<'_> {
    fn prepare(&mut self) -> Result<(), GpuError> {
        self.core.prepare_frame(self.scene, self.style)
    }

    fn draw(&mut self, frame: FrameGuard<'_, NativeImage>) -> Result<(), GpuError> {
        let size = frame.size();
        if size != [self.core.width, self.core.height]
            || frame.format() != self.core.report.color_format
        {
            return Err(GpuError(format!(
                "swapchain image {size:?} {:?} does not match the renderer's {}x{} {:?}",
                frame.format(),
                self.core.width,
                self.core.height,
                self.core.report.color_format
            )));
        }
        // The view ends with this block, before the image is presented.
        let submission = {
            let view = frame.view();
            self.core.record_frame(self.camera, self.style, &view)?
        };
        finish_frame(self.core, self.mark, frame, submission)
    }
}

/// Waits for `submission`, presents the frame and reports GPU errors seen since
/// `mark`. The caller must already have released every view it took from `frame`.
fn finish_frame(
    core: &RenderCore,
    mark: usize,
    frame: FrameGuard<'_, NativeImage>,
    submission: wgpu::SubmissionIndex,
) -> Result<(), GpuError> {
    core.wait(submission)?;
    // Presenting consumes the frame, so its `Drop` records no abandonment and
    // the borrow of the target ends here.
    frame.present();
    let errors = core.backend.validation.since(mark);
    if errors
        .iter()
        .any(|m| m.message_type == wgpu::CompilationMessageType::Error)
    {
        return Err(GpuError(format!("GPU errors: {errors:?}")));
    }
    Ok(())
}

/// The swapchain frame path with a caller-supplied draw.
struct CallerFrame<'a, F> {
    core: &'a RenderCore,
    mark: usize,
    draw: Option<F>,
}

impl<F> FrameSink<NativeImage> for CallerFrame<'_, F>
where
    F: FnOnce(&wgpu::TextureView, [u32; 2]) -> Result<wgpu::SubmissionIndex, GpuError>,
{
    fn prepare(&mut self) -> Result<(), GpuError> {
        Ok(())
    }

    fn draw(&mut self, frame: FrameGuard<'_, NativeImage>) -> Result<(), GpuError> {
        let size = frame.size();
        if size != [self.core.width, self.core.height]
            || frame.format() != self.core.report.color_format
        {
            return Err(GpuError(format!(
                "swapchain image {size:?} {:?} does not match the renderer's {}x{} {:?}",
                frame.format(),
                self.core.width,
                self.core.height,
                self.core.report.color_format
            )));
        }
        let draw = self
            .draw
            .take()
            .ok_or_else(|| GpuError("the frame was already drawn".into()))?;
        // The view ends with this block, before the image is presented.
        let submission = {
            let view = frame.view();
            draw(&view, size)?
        };
        finish_frame(self.core, self.mark, frame, submission)
    }
}

impl RenderCore {
    pub(crate) fn new(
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
        // The complete staged construction — bindings, textures, pipelines and
        // edges — runs under Validation+OutOfMemory+Internal with loss judged
        // once before and once after. Nothing is published on failure.
        let staged = ValidationLog::scopes_checked(backend, || {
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
            let pipelines = ShadedPipelines::for_renderer(
                backend,
                &bindings,
                depth_format,
                sample_count,
                color_format,
            );
            let edges = EdgePipelines::edge_with_format(
                backend,
                &bindings,
                depth_format,
                sample_count,
                color_format,
                "vs_indexed",
            );
            (bindings, msaa_view, depth_view, pipelines, edges)
        });
        let (bindings, msaa_view, depth_view, pipelines, edges) = match staged {
            Ok(staged) => staged,
            Err(e) => {
                return Err(GpuError(e.0).into());
            }
        };
        let ((pipelines, mesh_unclipped, mesh_back_culled), edges) = (
            match pipelines {
                Ok(p) => p,
                Err(e) => return Err(GpuError(e.to_string()).into()),
            },
            match edges {
                Ok(e) => e,
                Err(e) => return Err(GpuError(e.to_string()).into()),
            },
        );
        Ok(Self {
            backend: backend.clone(),
            width,
            height,
            report,
            bindings,
            pipelines,
            mesh_unclipped,
            mesh_back_culled,
            edges,
            // Measurements found no common box/Spindle window. Keep the neutral bias
            // rather than silently deploying the leaking box-only candidate.
            edge_bias: 0.0,
            edge_pull_k: 0.0,
            stats: FrameStats::default(),
            msaa_view,
            depth_view,
            scene: None,
            cull: CullLists::default(),
            culling_enabled: true,
            backface_culling_enabled: false,
            backface_culling_applied: false,
            stencil_cap: Box::new(NoopStencilCapHook),
            overlay: Box::new(NoopOverlayPass),
            oit: None,
            oit_renderer: None,
            oit_mode_cache: None,
            oit_extent: [0; 2],
            oit_budget_cache: None,
        })
    }

    /// Carries scene buffers, hooks, OIT cache and edge tuning onto a rebuilt
    /// core. Frame statistics restart, exactly as before.
    pub(crate) fn take_state_from(&mut self, from: &mut Self) {
        self.scene = from.scene.take();
        self.oit_renderer = from.oit_renderer.take();
        self.oit_mode_cache = from.oit_mode_cache.take();
        self.oit_extent = from.oit_extent;
        self.oit_budget_cache = from.oit_budget_cache;
        self.edge_bias = from.edge_bias;
        self.edge_pull_k = from.edge_pull_k;
        self.backface_culling_enabled = from.backface_culling_enabled;
        std::mem::swap(&mut self.stencil_cap, &mut from.stencil_cap);
        std::mem::swap(&mut self.overlay, &mut from.overlay);
        std::mem::swap(&mut self.oit, &mut from.oit);
    }

    /// Uploads GPU scene buffers without touching a swapchain image, so picking
    /// and capture work on a surface handle without presenting.
    pub(crate) fn sync_scene(
        &mut self,
        scene: &SceneStore,
        style: &FrameStyle,
    ) -> Result<(), GpuError> {
        if let Some(gpu) = &mut self.scene {
            gpu.sync_with_alpha(scene, &style.instance_alpha)?;
        } else {
            let mut gpu = GpuSceneBuffers::for_renderer(&self.backend, scene, true)?;
            gpu.sync_with_alpha(scene, &style.instance_alpha)?;
            self.scene = Some(gpu);
        }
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

    /// Encodes the whole graph into `resolve` and submits it once:
    /// `Background -> Pass1 -> Pass2 -> Pass3 (StencilCapHook) -> Ghost ->
    /// EdgeDepthProtect -> OIT -> Pass4c (OverlayPass + a single MSAA resolve)`.
    /// `resolve` is the swapchain view for presentation, or the offscreen
    /// readback colour texture when headless.
    pub(crate) fn render_into_view(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
        resolve: &wgpu::TextureView,
    ) -> Result<wgpu::SubmissionIndex, GpuError> {
        self.prepare_frame(scene, style)?;
        self.record_frame(camera, style, resolve)
    }

    /// Everything a frame can reject that does not need the swapchain image:
    /// input validation, scene upload and OIT resources.
    pub(crate) fn prepare_frame(
        &mut self,
        scene: &SceneStore,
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
        self.sync_scene(scene, style)?;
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
        Ok(())
    }

    /// Encodes and submits the frame graph. Runs after [`Self::prepare_frame`].
    pub(crate) fn record_frame(
        &mut self,
        camera: &CameraCore,
        style: &FrameStyle,
        resolve: &wgpu::TextureView,
    ) -> Result<wgpu::SubmissionIndex, GpuError> {
        self.record_frame_with_hook(camera, style, resolve, || {})
    }

    fn record_frame_with_hook(
        &mut self,
        camera: &CameraCore,
        style: &FrameStyle,
        resolve: &wgpu::TextureView,
        before_submit: impl FnOnce(),
    ) -> Result<wgpu::SubmissionIndex, GpuError> {
        let built_in_oit = self.oit.is_none()
            && style.display_mode != DisplayMode::Wireframe
            && !self
                .scene
                .as_ref()
                .expect("scene uploaded")
                .batches
                .transparent
                .is_empty();
        let viewport = ViewportRect::try_new(self.width as f64, self.height as f64)
            .map_err(|e| GpuError(e.to_string()))?;
        let ortho_height = camera.ortho_height() as f32;
        let camera = camera.to_uniform(viewport);
        let backend = &self.backend;
        let gpu = self.scene.as_ref().expect("scene uploaded");
        // Edge quads grow by half the line width plus 1 px on screen; meshes do
        // not grow, so this margin covers every instanced draw. Edge depth is
        // shifted by bias and pull, hence no depth planes for edges, and a pull
        // outside [0, 1) moves points off their view ray, hence no culling.
        let edge_width_px = bc_viewport_types::ViewportParams::BASELINE.edge_width_logical_px
            * style.device_pixel_ratio;
        let mesh_cull = FrustumCuller::new(
            &camera.view_proj,
            [self.width as f32, self.height as f32],
            edge_margin_px(edge_width_px),
        );
        let edge_cull = if (0.0..1.0).contains(&self.edge_pull_k) {
            mesh_cull.clone().without_depth_planes()
        } else {
            FrustumCuller::disabled()
        };
        let depth_cull = mesh_cull.clone();
        let (mesh_cull, edge_cull) = if self.culling_enabled {
            (mesh_cull, edge_cull)
        } else {
            (FrustumCuller::disabled(), FrustumCuller::disabled())
        };
        self.cull.fill(gpu, &mesh_cull, &edge_cull);
        let back_cull_allowed = self.backface_culling_enabled && !gpu.has_mirrored_instance();
        let back_cull_opaque = back_cull_allowed
            && style.clip.active_count == 0
            && gpu.clear_of_depth_planes(BatchClass::OpaqueClosed, &depth_cull);
        let back_cull_section = back_cull_allowed
            && gpu.clear_of_depth_planes(BatchClass::SectionExcludedClosed, &depth_cull);
        let cull = &self.cull;
        let mesh = |class| cull.mesh(class);
        let edge = |class| cull.edge(class);
        let face_count = |batches: &[GpuDrawBatch]| {
            if style.display_mode == DisplayMode::Wireframe {
                0
            } else {
                batches.len()
            }
        };
        let edge_count = |batches: &[GpuDrawBatch]| {
            batches
                .iter()
                .filter(|b| gpu.bodies[b.body_def_id.0 as usize].edge_segment_count > 0)
                .count()
        };
        let opaque_draws =
            face_count(mesh(BatchClass::OpaqueClosed)) + face_count(mesh(BatchClass::OpaqueOpen));
        let section_draws = face_count(mesh(BatchClass::SectionExcludedClosed))
            + face_count(mesh(BatchClass::SectionExcludedOpen));
        let mut edge_draws = if style.display_mode == DisplayMode::Shaded {
            0
        } else {
            [
                BatchClass::OpaqueClosed,
                BatchClass::OpaqueOpen,
                BatchClass::SectionExcludedClosed,
                BatchClass::SectionExcludedOpen,
            ]
            .into_iter()
            .map(|class| edge_count(edge(class)))
            .sum()
        };
        let protect_edges = style.display_mode == DisplayMode::ShadedWithEdges
            && edge_draws > 0
            && !gpu.batches.transparent.is_empty()
            && (built_in_oit || self.oit.is_some());
        let edge_depth_draws = if protect_edges { edge_draws } else { 0 };
        if style.display_mode != DisplayMode::Shaded {
            edge_draws += edge_count(edge(BatchClass::Transparent));
        }
        let ghost_edges = if style.display_mode == DisplayMode::Shaded {
            0
        } else {
            edge_count(edge(BatchClass::Ghost))
        };
        let ghost_draws = face_count(mesh(BatchClass::Ghost)) + ghost_edges;
        self.backface_culling_applied = style.display_mode != DisplayMode::Wireframe
            && ((back_cull_opaque && !mesh(BatchClass::OpaqueClosed).is_empty())
                || (back_cull_section && !mesh(BatchClass::SectionExcludedClosed).is_empty()));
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
            mesh(BatchClass::Transparent).len() + 1 + farthest_depth_reduction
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
            instances_drawn: {
                // Edge ranges contain the mesh ranges, so they bound what is
                // submitted whenever edges are drawn.
                let drawn = |class| {
                    let batches = if style.display_mode == DisplayMode::Shaded {
                        mesh(class)
                    } else {
                        edge(class)
                    };
                    batches.iter().map(|b| b.instances.len()).sum::<usize>()
                };
                [
                    BatchClass::OpaqueClosed,
                    BatchClass::OpaqueOpen,
                    BatchClass::SectionExcludedClosed,
                    BatchClass::SectionExcludedOpen,
                    BatchClass::Ghost,
                ]
                .into_iter()
                .map(drawn)
                .sum::<usize>()
                    + if built_in_oit || style.display_mode != DisplayMode::Shaded {
                        drawn(BatchClass::Transparent)
                    } else {
                        0
                    }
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
                        view: self.msaa_view.as_ref().unwrap_or(resolve),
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
                let opaque = if style.clip.active_count == 0 {
                    &self.mesh_unclipped
                } else {
                    &self.pipelines.mesh
                };
                if style.display_mode != DisplayMode::Wireframe {
                    pass.set_pipeline(if back_cull_opaque {
                        &self.mesh_back_culled
                    } else {
                        opaque
                    });
                    draw_batches(&mut pass, gpu, mesh(BatchClass::OpaqueClosed));
                    pass.set_pipeline(opaque);
                    draw_batches(&mut pass, gpu, mesh(BatchClass::OpaqueOpen));
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    edge(BatchClass::OpaqueClosed),
                    &self.edges,
                    style.display_mode,
                    false,
                );
                draw_edges(
                    &mut pass,
                    gpu,
                    edge(BatchClass::OpaqueOpen),
                    &self.edges,
                    style.display_mode,
                    false,
                );
                pass.set_bind_group(0, &self.bindings.unclipped_group, &[]);
                if style.display_mode != DisplayMode::Wireframe {
                    pass.set_pipeline(if back_cull_section {
                        &self.mesh_back_culled
                    } else {
                        &self.mesh_unclipped
                    });
                    draw_batches(&mut pass, gpu, mesh(BatchClass::SectionExcludedClosed));
                    pass.set_pipeline(&self.mesh_unclipped);
                    draw_batches(&mut pass, gpu, mesh(BatchClass::SectionExcludedOpen));
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    edge(BatchClass::SectionExcludedClosed),
                    &self.edges,
                    style.display_mode,
                    false,
                );
                draw_edges(
                    &mut pass,
                    gpu,
                    edge(BatchClass::SectionExcludedOpen),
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
                    draw_batches(&mut pass, gpu, mesh(BatchClass::Ghost));
                }
                draw_edges(
                    &mut pass,
                    gpu,
                    edge(BatchClass::Ghost),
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
                        view: self.msaa_view.as_ref().unwrap_or(resolve),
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
                for batches in [edge(BatchClass::OpaqueClosed), edge(BatchClass::OpaqueOpen)] {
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
                    edge(BatchClass::SectionExcludedClosed),
                    edge(BatchClass::SectionExcludedOpen),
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
                        color: self.msaa_view.as_ref().unwrap_or(resolve),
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
                        transparent: mesh(BatchClass::Transparent),
                        bindings: &self.bindings,
                        color: self.msaa_view.as_ref().unwrap_or(resolve),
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
                        view: self.msaa_view.as_ref().unwrap_or(resolve),
                        depth_slice: None,
                        resolve_target: self.msaa_view.as_ref().map(|_| resolve),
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
                        edge(BatchClass::Transparent),
                        &self.edges.depth,
                        &self.edges.group,
                    );
                }
                overlay.render(&mut pass, &self.bindings);
            }
            let commands = encoder.finish();
            before_submit();
            backend.queue.submit([commands])
        })?;
        Ok(submission)
    }

    pub(crate) fn check_errors(&self) -> Result<(), GpuError> {
        if self.backend.validation.errors() != 0 {
            return Err(GpuError(format!(
                "GPU errors: {:?}",
                self.backend.validation.messages()
            )));
        }
        Ok(())
    }

    pub(crate) fn wait(&self, submission: wgpu::SubmissionIndex) -> Result<(), GpuError> {
        self.backend
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| GpuError(e.to_string()))?;
        Ok(())
    }
}

impl HeadlessRenderer {
    /// Frustum culling of the instance draws is on by default; off submits
    /// every batch whole, as before culling existed.
    pub fn set_culling_enabled(&mut self, on: bool) {
        self.core.culling_enabled = on;
    }

    /// Back-face culling of closed opaque batches is off by default. When on,
    /// it still applies only to frames that meet every condition (no mirrored
    /// instance, no clip plane on the batch, near and far planes clear of its
    /// boxes); any other frame is drawn two-sided as before.
    pub fn set_backface_culling_enabled(&mut self, on: bool) {
        self.core.backface_culling_enabled = on;
    }

    /// Whether the last frame drew any closed batch with back faces culled.
    pub fn last_backface_culling_applied(&self) -> bool {
        self.core.backface_culling_applied
    }
}

impl HeadlessRenderer {
    /// Preserves the blocking readback API on top of render_frame.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_rgba8(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<RgbaImage, GpuError> {
        pollster::block_on(self.render_rgba8_async(scene, camera, style))
    }

    /// The readback core: the only form wasm32 can run, since the browser maps
    /// the buffer from its event loop.
    pub async fn render_rgba8_async(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> Result<RgbaImage, GpuError> {
        self.render_frame(scene, camera, style)?;
        let core = &self.core;
        let backend = &core.backend;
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
                        rows_per_image: Some(core.height),
                    },
                },
                wgpu::Extent3d {
                    width: core.width,
                    height: core.height,
                    depth_or_array_layers: 1,
                },
            );
            backend.queue.submit([encoder.finish()])
        })?;
        crate::readback::map_read(&backend.device, &self.readback, submission).await?;
        let mapped = self
            .readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| GpuError(e.to_string()))?;
        let mut pixels = unpack_rows(&mapped, core.width, core.height, self.padded_bytes_per_row);
        if core.report.color_format == wgpu::TextureFormat::Bgra8UnormSrgb {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        drop(mapped);
        self.readback.unmap();
        core.check_errors()?;
        Ok(RgbaImage {
            width: core.width,
            height: core.height,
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
    let Some(indices) = &gpu.edge_indices else {
        return;
    };
    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
    pass.set_vertex_buffer(0, gpu.instances.slice(..));
    for batch in batches {
        let body = &gpu.bodies[batch.body_def_id.0 as usize];
        if body.edge_segment_count == 0 {
            continue;
        }
        pass.set_bind_group(1, &body.edge_group, &[]);
        pass.draw_indexed(0..body.edge_segment_count * 6, 0, batch.instances.clone());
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
#[path = "cull_tests.rs"]
mod cull_tests;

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

    /// 300-frame p50 timing probe for the headless path; test-only, run with
    /// `--nocapture` so the numbers appear in the gate log.
    #[test]
    fn headless_frame_timing_p50() {
        use bc_viewport_core::scene::RevisionView;
        use bc_viewport_fixtures::spindle_unit_a_rev_c;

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
        let style = FrameStyle::default();
        let mut samples = Vec::with_capacity(300);
        for i in 0..320 {
            let start = std::time::Instant::now();
            renderer.render_frame(&scene, &camera, &style).unwrap();
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            // Discard warm-up frames so the steady-state cost is measured.
            if i >= 20 {
                samples.push(elapsed);
            }
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "TIMING headless render_frame 1280x720 n={} p50={:.3}ms p90={:.3}ms min={:.3}ms max={:.3}ms",
            samples.len(),
            samples[samples.len() / 2],
            samples[samples.len() * 9 / 10],
            samples[0],
            samples[samples.len() - 1]
        );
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
