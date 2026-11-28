// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Pass 4c guides. Construct once for the renderer's target report, prepare
//! before installing with `set_overlay_pass`. To combine overlays, use
//! [`ChainedOverlay`]; the section-plane handle slot remains reserved.
//! For updates after installation, retain an `Arc<Mutex<GuideHudPass>>`, install
//! a clone as the overlay, then lock the retained handle to call `prepare`.
use crate::{FrameBindings, GpuBackendAdapter, GpuError, OverlayPass, RenderTargetReport};
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    guides::*,
    scene::SceneStore,
};
use bc_viewport_types::theme::{srgb3_to_linear, srgba_to_linear};
use bc_viewport_types::{ThemeKind, ThemePalette, UpAxis, ViewportParams};
use bytemuck::{Pod, Zeroable};
use std::ops::Range;

/// Fixed storage capacity; covers all face glyph segments and guide shapes
/// without GPU allocation or pipeline creation during prepare.
pub const HUD_VERTEX_CAPACITY: usize = 16384;
/// Stroke-font cap height in logical pixels, matching the prototype face label.
pub const FONT_HEIGHT: f64 = 7.0;
/// Built-in font stroke thickness (one 5x7 cell).
pub const FONT_STROKE: f64 = 1.0;
/// Reference UI pivot dark ring thickness in logical pixels.
pub const PIN_RING: f64 = 1.5;
/// Reference UI pivot tick length, logical pixels.
pub const PIN_TICK: f64 = 6.0;
/// Reference UI `.pivot::before` inset; leaves a 14px disc in the 30px glyph.
pub const PIN_INSET: f64 = 8.0;
/// Reference UI pivot glow blur extent in logical pixels.
pub const PIN_GLOW_BLUR: f64 = 12.0;
/// Reference UI pivot glow opacity (the blur kernel is approximated radially).
pub const PIN_GLOW_ALPHA: f32 = 0.7;
/// Reference UI pivot disc opacity.
pub const PIN_ALPHA: f32 = 0.92;
/// Reference UI pivot ring opacity; RGB uses the existing theme edge token.
pub const PIN_RING_ALPHA: f32 = 0.55;
/// Reference UI radial-gradient centre in disc fractions.
pub const PIN_HIGHLIGHT_CENTRE: [f32; 2] = [0.35, 0.30];
/// Reference UI radial-gradient orange stop.
pub const PIN_HIGHLIGHT_STOP: f32 = 0.70;
/// Reference UI scale bar centre tick height.
pub const SCALE_CENTRE_TICK: f64 = 4.0;
/// 5-cell glyph width plus one-cell inter-character gap.
pub const FONT_ADVANCE: f64 = 6.0;
/// Finite denominator for grid derivatives at a constant coordinate; numerical
/// regularisation in grid-cell units, not a change to the prototype spacing.
pub const GRID_DERIVATIVE_EPS: f32 = 1e-6;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HudProjectionBuffer {
    pub view_proj: [[f32; 4]; 4],
    /// Logical width/height, DPR, Y-up flag.
    pub viewport: [f32; 4],
    /// Spacing, fade, radius, floor coordinate.
    pub grid: [f32; 4],
    pub centre: [f32; 4],
    pub grid_color: [f32; 4],
}
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudVertex {
    position: [f32; 4],
    color: [f32; 4],
    /// Local circle coordinates; z selects disc shading, w unused.
    local: [f32; 4],
    highlight: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct GuideFlags {
    pub grid: bool,
    pub view_cube: bool,
    pub trident: bool,
    pub scale_bar: bool,
    pub pivot_pin: bool,
}
impl Default for GuideFlags {
    fn default() -> Self {
        Self {
            grid: true,
            view_cube: true,
            trident: true,
            scale_bar: true,
            pivot_pin: true,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct GuideStyle {
    pub flags: GuideFlags,
    pub insets: SafeInsets,
    pub orbiting: bool,
    pub dpr: f32,
}
impl Default for GuideStyle {
    fn default() -> Self {
        Self {
            flags: Default::default(),
            insets: Default::default(),
            orbiting: false,
            dpr: 1.0,
        }
    }
}

pub struct ChainedOverlay(pub Vec<Box<dyn OverlayPass>>);
impl OverlayPass for ChainedOverlay {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, bindings: &FrameBindings) {
        for overlay in &mut self.0 {
            overlay.render(pass, bindings);
        }
    }
}

pub struct GuideHudPass {
    uniform: wgpu::Buffer,
    vertices: wgpu::Buffer,
    group: wgpu::BindGroup,
    grid_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,
    grid_visible: bool,
    ranges: [Range<u32>; 4],
}
pub(crate) fn source(body: &str) -> String {
    format!(
        "const PIN_HIGHLIGHT_CENTRE: vec2<f32> = vec2({}, {});\nconst PIN_HIGHLIGHT_STOP: f32 = {};\nconst GRID_DERIVATIVE_EPS: f32 = {};\n{}\n{}\n{}",
        PIN_HIGHLIGHT_CENTRE[0],
        PIN_HIGHLIGHT_CENTRE[1],
        PIN_HIGHLIGHT_STOP,
        GRID_DERIVATIVE_EPS,
        crate::shaders::SHARED_WGSL,
        include_str!("../shaders/guides_common.wgsl"),
        body
    )
}
impl GuideHudPass {
    pub fn new(backend: &GpuBackendAdapter, target: RenderTargetReport) -> Result<Self, GpuError> {
        crate::validate_color_format(target.color_format).map_err(|e| GpuError(e.to_string()))?;
        backend.validation.scoped(&backend.device, || {
            let device = &backend.device;
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("guide projection"),
                size: size_of::<HudProjectionBuffer>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let vertices = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("guide vertices"),
                size: (HUD_VERTEX_CAPACITY * size_of::<HudVertex>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("guides"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("guides"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: vertices.as_entire_binding(),
                    },
                ],
            });
            // Group zero is the renderer's frozen contract. Guides use group one.
            let frame = FrameBindings::new(device);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("guides"),
                bind_group_layouts: &[Some(&frame.layout), Some(&layout)],
                immediate_size: 0,
            });
            let create = |body, grid| {
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("guides"),
                    source: wgpu::ShaderSource::Wgsl(source(body).into()),
                });
                backend.validation.compilation_info(&shader);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("guides"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: target.depth_format,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(if grid {
                            wgpu::CompareFunction::GreaterEqual
                        } else {
                            wgpu::CompareFunction::Always
                        }),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: target.sample_count,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target.color_format,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            Self {
                uniform,
                vertices,
                group,
                grid_pipeline: create(include_str!("../shaders/guides_grid.wgsl"), true),
                hud_pipeline: create(include_str!("../shaders/guides_hud.wgsl"), false),
                grid_visible: false,
                ranges: std::array::from_fn(|_| 0..0),
            }
        })
    }
    /// No GPU allocations: the only per-frame GPU operations are write_buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        camera: &CameraCore,
        viewport: ViewportRect,
        theme: ThemePalette,
        style: &GuideStyle,
    ) {
        let bounds = scene.world_aabb(scene.revision_view());
        let floor = bounds.min[if camera.up_axis() == UpAxis::ZUp {
            2
        } else {
            1
        }] as f64;
        let grid = GridState::from_camera(camera, &viewport, floor);
        self.grid_visible = style.flags.grid && grid.is_some();
        let mut data = HudProjectionBuffer {
            view_proj: camera.view_proj_f64(viewport).as_mat4().to_cols_array_2d(),
            viewport: [
                viewport.width() as f32,
                viewport.height() as f32,
                style.dpr,
                f32::from(camera.up_axis() == UpAxis::YUp),
            ],
            grid: [0.0; 4],
            centre: [0.0; 4],
            grid_color: srgba_to_linear(theme.grid_rgba),
        };
        if let Some(g) = grid {
            data.grid = [
                g.spacing_mm as f32,
                g.fade as f32,
                g.radius as f32,
                g.plane_z as f32,
            ];
            data.centre = [g.centre_xy[0] as f32, g.centre_xy[1] as f32, 0.0, 0.0];
        }
        backend
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&data));
        let layout = GuideLayout::new(viewport, style.insets);
        let mut mesh = Mesh {
            vertices: Vec::new(),
            viewport,
        };
        let mut start = 0;
        let ink = theme.edge_rgba;
        if let Some(pin) =
            PivotPinState::from_camera(camera, viewport, style.orbiting, style.flags.pivot_pin)
        {
            mesh.disc(
                pin.screen,
                PIVOT_SIZE * 0.5 - PIN_INSET + PIN_GLOW_BLUR,
                [
                    theme.pivot_pin_rgb[0],
                    theme.pivot_pin_rgb[1],
                    theme.pivot_pin_rgb[2],
                    PIN_GLOW_ALPHA,
                ],
                None,
            );
            for vertex in mesh.vertices.iter_mut().rev().take(6) {
                vertex.local[2] = 3.0;
            }
            mesh.disc(
                pin.screen,
                PIVOT_SIZE * 0.5 - PIN_INSET + PIN_RING,
                [ink[0], ink[1], ink[2], PIN_RING_ALPHA],
                None,
            );
            for vertex in mesh.vertices.iter_mut().rev().take(6) {
                vertex.local[2] = 4.0;
                vertex.local[3] = ((PIVOT_SIZE * 0.5 - PIN_INSET)
                    / (PIVOT_SIZE * 0.5 - PIN_INSET + PIN_RING))
                    as f32;
            }
            mesh.disc(
                pin.screen,
                PIVOT_SIZE * 0.5 - PIN_INSET,
                [
                    theme.pivot_pin_rgb[0],
                    theme.pivot_pin_rgb[1],
                    theme.pivot_pin_rgb[2],
                    PIN_ALPHA,
                ],
                Some(theme.pivot_pin_highlight_rgb),
            );
            for d in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
                let a = [
                    pin.screen[0] + d[0] * PIVOT_SIZE * 0.5,
                    pin.screen[1] + d[1] * PIVOT_SIZE * 0.5,
                ];
                mesh.line(
                    a,
                    [a[0] - d[0] * PIN_TICK, a[1] - d[1] * PIN_TICK],
                    PIN_RING,
                    [
                        theme.pivot_pin_rgb[0],
                        theme.pivot_pin_rgb[1],
                        theme.pivot_pin_rgb[2],
                        1.0,
                    ],
                );
            }
        }
        self.ranges[0] = start..mesh.len();
        start = mesh.len();
        if style.flags.trident {
            let tri = TridentFrame::from_camera(camera, layout);
            for axis in tri.axes {
                let rgb = match axis.axis {
                    Axis::X => theme.axis_x,
                    Axis::Y => theme.axis_y,
                    Axis::Z => theme.axis_z,
                };
                let color = [rgb[0], rgb[1], rgb[2], axis.opacity as f32];
                mesh.line(tri.centre, axis.line_end, AXIS_STROKE, color);
                mesh.disc(axis.dot, axis.radius, color, None);
                mesh.text(
                    match axis.axis {
                        Axis::X => "X",
                        Axis::Y => "Y",
                        Axis::Z => "Z",
                    },
                    axis.dot,
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [
                        theme.default_light_gray[0],
                        theme.default_light_gray[1],
                        theme.default_light_gray[2],
                        axis.opacity as f32,
                    ],
                );
            }
            mesh.disc(
                tri.centre,
                AXIS_CENTRE_RADIUS,
                [
                    theme.default_light_gray[0],
                    theme.default_light_gray[1],
                    theme.default_light_gray[2],
                    1.0,
                ],
                None,
            );
        }
        self.ranges[1] = start..mesh.len();
        start = mesh.len();
        if style.flags.view_cube {
            for face in
                ViewCubeFrame::with_theme(camera, layout, theme.kind == ThemeKind::Dark).faces
            {
                let c = face.shade.map(|v| (v / 255.0) as f32);
                mesh.quad(face.corners, [c[0], c[1], c[2], 1.0]);
                for i in 0..4 {
                    mesh.line(face.corners[i], face.corners[(i + 1) % 4], FONT_STROKE, ink);
                }
                mesh.text(
                    face.label,
                    face.centre,
                    [face.u_view.x, -face.u_view.y],
                    [-face.v_view.x, face.v_view.y],
                    [ink[0], ink[1], ink[2], 1.0],
                );
            }
        }
        self.ranges[2] = start..mesh.len();
        start = mesh.len();
        if style.flags.scale_bar {
            if let Some(bar) =
                ScaleBarHud::with_layout(camera, viewport, &ViewportParams::BASELINE, layout)
            {
                let r = bar.rect;
                let color = theme.wire_rgba;
                mesh.line(
                    [r.x, r.y + r.height],
                    [r.x + r.width, r.y + r.height],
                    SCALE_STROKE,
                    color,
                );
                for x in [r.x, r.x + r.width] {
                    mesh.line([x, r.y], [x, r.y + r.height], SCALE_STROKE, color);
                }
                mesh.line(
                    [r.x + r.width * 0.5, r.y + r.height],
                    [r.x + r.width * 0.5, r.y + r.height - SCALE_CENTRE_TICK],
                    SCALE_STROKE,
                    color,
                );
            }
        }
        self.ranges[3] = start..mesh.len();
        assert!(mesh.vertices.len() <= HUD_VERTEX_CAPACITY);
        if !mesh.vertices.is_empty() {
            backend
                .queue
                .write_buffer(&self.vertices, 0, bytemuck::cast_slice(&mesh.vertices));
        }
    }
    /// At most five calls: grid, pivot, trident, cube, scale.
    pub fn draw_call_count(&self) -> usize {
        usize::from(self.grid_visible) + self.ranges.iter().filter(|r| !r.is_empty()).count()
    }
}
impl OverlayPass for GuideHudPass {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, bindings: &FrameBindings) {
        if self.draw_call_count() == 0 {
            return;
        }
        pass.set_bind_group(0, &bindings.group, &[]);
        pass.set_bind_group(1, &self.group, &[]);
        if self.grid_visible {
            pass.set_pipeline(&self.grid_pipeline);
            pass.draw(0..6, 0..1);
        }
        pass.set_pipeline(&self.hud_pipeline);
        for range in &self.ranges {
            if !range.is_empty() {
                pass.draw(range.clone(), 0..1);
            }
        }
    }
}
impl OverlayPass for std::sync::Arc<std::sync::Mutex<GuideHudPass>> {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, bindings: &FrameBindings) {
        self.lock()
            .expect("guide HUD lock poisoned")
            .render(pass, bindings);
    }
}
struct Mesh {
    vertices: Vec<HudVertex>,
    viewport: ViewportRect,
}
impl Mesh {
    fn len(&self) -> u32 {
        self.vertices.len() as u32
    }
    fn vertex(&mut self, p: [f64; 2], color: [f32; 4], local: [f32; 4], highlight: [f32; 4]) {
        let rgb = srgb3_to_linear([color[0], color[1], color[2]]);
        self.vertices.push(HudVertex {
            position: [
                (p[0] / self.viewport.width() * 2.0 - 1.0) as f32,
                (1.0 - p[1] / self.viewport.height() * 2.0) as f32,
                0.0,
                1.0,
            ],
            color: [rgb[0], rgb[1], rgb[2], color[3]],
            local,
            highlight,
        });
    }
    fn quad(&mut self, p: [[f64; 2]; 4], color: [f32; 4]) {
        for i in [0, 1, 2, 0, 2, 3] {
            self.vertex(p[i], color, [0.0; 4], [0.0; 4]);
        }
    }
    fn line(&mut self, a: [f64; 2], b: [f64; 2], width: f64, color: [f32; 4]) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len == 0.0 {
            return;
        }
        let x = -dy / len * width * 0.5;
        let y = dx / len * width * 0.5;
        self.quad(
            [
                [a[0] + x, a[1] + y],
                [b[0] + x, b[1] + y],
                [b[0] - x, b[1] - y],
                [a[0] - x, a[1] - y],
            ],
            color,
        );
    }
    fn disc(&mut self, c: [f64; 2], r: f64, color: [f32; 4], highlight: Option<[f32; 3]>) {
        let rgb = srgb3_to_linear(highlight.unwrap_or([color[0], color[1], color[2]]));
        for i in [0, 1, 2, 0, 2, 3] {
            let [x, y] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]][i];
            self.vertex(
                [c[0] + x * r, c[1] + y * r],
                color,
                [
                    x as f32,
                    y as f32,
                    if highlight.is_some() { 2.0 } else { 1.0 },
                    0.0,
                ],
                [rgb[0], rgb[1], rgb[2], 1.0],
            );
        }
    }
    fn text(&mut self, text: &str, c: [f64; 2], u: [f64; 2], v: [f64; 2], color: [f32; 4]) {
        let width = text.len() as f64 * FONT_ADVANCE - FONT_STROKE;
        for (i, ch) in text.chars().enumerate() {
            if let Some((_, segments)) = STROKE_FONT.iter().find(|(letter, _)| *letter == ch) {
                let point = |p: [u8; 2]| {
                    let x = i as f64 * FONT_ADVANCE + p[0] as f64 - width * 0.5;
                    let y = p[1] as f64 - FONT_HEIGHT * 0.5;
                    [c[0] + u[0] * x + v[0] * y, c[1] + u[1] * x + v[1] * y]
                };
                for &[a, b] in *segments {
                    self.line(point(a), point(b), FONT_STROKE, color);
                }
            }
        }
    }
}
/// Built-in 5×7 capital stroke font. Coordinates are font cells, not colours
/// or configurable viewport parameters.
pub const STROKE_FONT: &[(char, &[[[u8; 2]; 2]])] = &[
    ('F', &[[[0, 7], [0, 0]], [[0, 0], [4, 0]], [[0, 3], [3, 3]]]),
    (
        'R',
        &[
            [[0, 7], [0, 0]],
            [[0, 0], [4, 0]],
            [[4, 0], [4, 3]],
            [[4, 3], [0, 3]],
            [[0, 3], [4, 7]],
        ],
    ),
    (
        'O',
        &[
            [[0, 0], [4, 0]],
            [[4, 0], [4, 7]],
            [[4, 7], [0, 7]],
            [[0, 7], [0, 0]],
        ],
    ),
    ('N', &[[[0, 7], [0, 0]], [[0, 0], [4, 7]], [[4, 7], [4, 0]]]),
    ('T', &[[[0, 0], [4, 0]], [[2, 0], [2, 7]]]),
    (
        'B',
        &[
            [[0, 0], [0, 7]],
            [[0, 0], [3, 0]],
            [[3, 0], [4, 2]],
            [[4, 2], [0, 3]],
            [[0, 3], [4, 4]],
            [[4, 4], [4, 6]],
            [[4, 6], [0, 7]],
        ],
    ),
    ('A', &[[[0, 7], [2, 0]], [[2, 0], [4, 7]], [[1, 4], [3, 4]]]),
    ('C', &[[[4, 0], [0, 0]], [[0, 0], [0, 7]], [[0, 7], [4, 7]]]),
    ('K', &[[[0, 0], [0, 7]], [[0, 4], [4, 0]], [[1, 3], [4, 7]]]),
    ('L', &[[[0, 0], [0, 7]], [[0, 7], [4, 7]]]),
    (
        'E',
        &[
            [[4, 0], [0, 0]],
            [[0, 0], [0, 7]],
            [[0, 7], [4, 7]],
            [[0, 3], [3, 3]],
        ],
    ),
    ('I', &[[[0, 0], [4, 0]], [[2, 0], [2, 7]], [[0, 7], [4, 7]]]),
    (
        'G',
        &[
            [[4, 0], [0, 0]],
            [[0, 0], [0, 7]],
            [[0, 7], [4, 7]],
            [[4, 7], [4, 4]],
            [[4, 4], [2, 4]],
        ],
    ),
    ('H', &[[[0, 0], [0, 7]], [[4, 0], [4, 7]], [[0, 3], [4, 3]]]),
    (
        'M',
        &[
            [[0, 7], [0, 0]],
            [[0, 0], [2, 3]],
            [[2, 3], [4, 0]],
            [[4, 0], [4, 7]],
        ],
    ),
    (
        'P',
        &[
            [[0, 7], [0, 0]],
            [[0, 0], [4, 0]],
            [[4, 0], [4, 3]],
            [[4, 3], [0, 3]],
        ],
    ),
    ('X', &[[[0, 0], [4, 7]], [[4, 0], [0, 7]]]),
    ('Y', &[[[0, 0], [2, 3]], [[4, 0], [2, 3]], [[2, 3], [2, 7]]]),
    ('Z', &[[[0, 0], [4, 0]], [[4, 0], [0, 7]], [[0, 7], [4, 7]]]),
];

#[cfg(test)]
#[path = "guides_tests.rs"]
mod tests;
