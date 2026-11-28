// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Reference UI grid target minimum separation in logical pixels.
pub const GRID_MIN_PX: f64 = 9.0;
/// Reference UI grid fade transition width.
pub const GRID_FADE_PX: f64 = 60.0;
/// Reference UI grid label decade promotion threshold.
pub const GRID_PROMOTE_FADE: f64 = 0.12;
/// Reference UI grid radial extent multiplier.
pub const GRID_RADIUS_FACTOR: f64 = 1.6;
/// Reference UI minimum grid radius in millimetres.
pub const GRID_RADIUS_MIN: f64 = 700.0;
/// Floor degeneracy threshold: absolute forward/normal dot below this is hidden.
pub const GRID_PARALLEL_DOT: f64 = 1e-3;
/// Reference UI minor grid alpha multiplier.
pub const GRID_MINOR_ALPHA: f64 = 0.45;
/// Reference UI major grid alpha multiplier.
pub const GRID_MAJOR_ALPHA: f64 = 0.9;
/// Reference UI radial fade start fraction.
pub const GRID_FADE_START: f64 = 0.45;
/// Reference UI pivot glyph extent in logical pixels.
pub const PIVOT_SIZE: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}
impl Axis {
    pub fn direction(self) -> DVec3 {
        match self {
            Self::X => DVec3::X,
            Self::Y => DVec3::Y,
            Self::Z => DVec3::Z,
        }
    }
    pub fn apply(self, camera: &mut CameraCore) -> Result<(), CameraError> {
        ViewCubeHit {
            direction: self.direction(),
            up_hint: match (camera.up_axis(), self) {
                (UpAxis::ZUp, Self::Z) => DVec3::Y,
                (UpAxis::ZUp, _) => DVec3::Z,
                (UpAxis::YUp, Self::Y) => -DVec3::Z,
                (UpAxis::YUp, _) => DVec3::Y,
            },
            kind: ViewCubeHitKind::Face,
        }
        .apply(camera)
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TridentAxis {
    pub axis: Axis,
    pub line_end: [f64; 2],
    pub dot: [f64; 2],
    pub depth: f64,
    pub opacity: f64,
    pub radius: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TridentFrame {
    pub centre: [f64; 2],
    pub axes: [TridentAxis; 3],
}
impl TridentFrame {
    pub fn from_camera(camera: &CameraCore, layout: GuideLayout) -> Self {
        let centre = layout.trident.centre();
        let mut axes = [Axis::X, Axis::Y, Axis::Z].map(|axis| {
            let p = to_view(camera, axis.direction());
            let x = p.x * AXIS_LENGTH;
            let y = -p.y * AXIS_LENGTH;
            TridentAxis {
                axis,
                line_end: [centre[0] + x, centre[1] + y],
                dot: [
                    centre[0] + x * AXIS_DOT_DISTANCE,
                    centre[1] + y * AXIS_DOT_DISTANCE,
                ],
                depth: p.z,
                opacity: if p.z < AXIS_AWAY_Z {
                    AXIS_AWAY_ALPHA
                } else {
                    1.0
                },
                radius: AXIS_DOT_RADIUS,
            }
        });
        axes.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        Self { centre, axes }
    }
    pub fn hit_test(&self, x: f64, y: f64) -> Option<Axis> {
        self.axes
            .iter()
            .rev()
            .find(|a| (x - a.dot[0]).hypot(y - a.dot[1]) <= a.radius)
            .map(|a| a.axis)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridState {
    /// Shader spacing: the unpromoted prototype decade. Together with `fade`
    /// this preserves the continuous minor/major line transition.
    pub spacing_mm: f64,
    pub fade: f64,
    pub radius: f64,
    /// Coordinates in the floor plane: XY for Z-up, XZ for Y-up.
    pub centre_xy: [f64; 2],
    /// Signed floor coordinate: Z for Z-up, Y for Y-up.
    pub plane_z: f64,
    pub up_axis: UpAxis,
    /// UI-shell status spacing only: the next decade when fade is below .12.
    /// This value must never replace `spacing_mm` in the grid shader.
    pub spacing_label_mm: f64,
}
impl GridState {
    /// Perspective uses world units/pixel at the centre distance, which equals
    /// ortho_height/height under CameraCore's matched-projection convention.
    pub fn from_camera(camera: &CameraCore, viewport: &ViewportRect, floor_z: f64) -> Option<Self> {
        if !floor_z.is_finite()
            || camera
                .basis()
                .forward()
                .dot(map_up(DVec3::Z, camera.up_axis()))
                .abs()
                < GRID_PARALLEL_DOT
        {
            return None;
        }
        let upp = camera.ortho_height() / viewport.height();
        let spacing = 10_f64.powf((upp * GRID_MIN_PX).log10().ceil());
        let fade = ((spacing / upp - GRID_MIN_PX) / GRID_FADE_PX).clamp(0.0, 1.0);
        if !spacing.is_finite() || spacing <= 0.0 {
            return None;
        }
        let c = camera.center();
        Some(Self {
            spacing_mm: spacing,
            fade,
            radius: (camera.ortho_height() * GRID_RADIUS_FACTOR).max(GRID_RADIUS_MIN),
            centre_xy: [
                c.x,
                if camera.up_axis() == UpAxis::ZUp {
                    c.y
                } else {
                    c.z
                },
            ],
            plane_z: floor_z,
            up_axis: camera.up_axis(),
            spacing_label_mm: if fade < GRID_PROMOTE_FADE {
                spacing * 10.0
            } else {
                spacing
            },
        })
    }
    pub fn world_point(&self, xy: [f64; 2]) -> DVec3 {
        match self.up_axis {
            UpAxis::ZUp => DVec3::new(xy[0], xy[1], self.plane_z),
            UpAxis::YUp => DVec3::new(xy[0], self.plane_z, xy[1]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PivotPin {
    pub screen: [f64; 2],
    pub locked: bool,
    /// Glyph has the prototype radial highlight, independently of lock state.
    pub highlight: bool,
}
pub struct PivotPinState;
impl PivotPinState {
    pub fn from_camera(
        camera: &CameraCore,
        viewport: ViewportRect,
        orbiting: bool,
        show: bool,
    ) -> Option<PivotPin> {
        let locked = camera.pivot().is_locked();
        let point = camera.pivot().point();
        if !show || !(orbiting || locked) || !crate::picking::within_depth_interval(camera, point) {
            return None;
        }
        let p = camera.project_world_to_screen(point, viewport)?;
        Some(PivotPin {
            screen: [p.x, p.y],
            locked,
            highlight: true,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleBarHud {
    pub spec: ScaleBarSpec,
    pub rect: HudRect,
}
impl ScaleBarHud {
    pub fn from_camera(
        camera: &CameraCore,
        viewport: ViewportRect,
        params: &ViewportParams,
    ) -> Option<Self> {
        Self::with_layout(
            camera,
            viewport,
            params,
            GuideLayout::new(viewport, SafeInsets::default()),
        )
    }
    pub fn with_layout(
        camera: &CameraCore,
        viewport: ViewportRect,
        params: &ViewportParams,
        layout: GuideLayout,
    ) -> Option<Self> {
        let spec = camera.scale_bar_mm(viewport, params)?;
        Some(Self {
            spec,
            rect: HudRect {
                x: layout.scale_origin[0],
                y: layout.scale_origin[1] - SCALE_TICK,
                width: spec.width_logical_px,
                height: SCALE_TICK,
            },
        })
    }
}
