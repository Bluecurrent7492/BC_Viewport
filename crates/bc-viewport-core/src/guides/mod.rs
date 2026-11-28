// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Pure logical-pixel guides. No rendering or input ownership.
//!
//! Uses the reference UI's ViewCube-specific shading formula (an
//! intentional exception, not a ThemePalette token).
//! All guide pixel reference constants remain guides-internal policy, not
//! ViewportParams. GRID_PARALLEL_DOT = 1e-3 is the default threshold.

use crate::camera::{CameraBasis, CameraCore, CameraError, ScaleBarSpec, ViewportRect};
use bc_viewport_types::{UpAxis, ViewportParams};
use glam::DVec3;

mod other;
pub use other::*;

#[cfg(test)]
mod tests;

/// Reference UI `.cube` width.
pub const CUBE_WIDTH: f64 = 132.0;
/// Reference UI `.cube` height.
pub const CUBE_HEIGHT: f64 = 150.0;
/// Reference UI `.cube .box` width and height.
pub const CUBE_BOX_SIZE: f64 = 94.0;
/// Reference UI `.cube` top offset.
pub const CUBE_TOP: f64 = 62.0;
/// Reference UI `.cube` right offset.
pub const CUBE_RIGHT: f64 = 4.0;
/// Reference UI `.cube .box` left offset.
pub const CUBE_BOX_LEFT: f64 = 19.0;
/// Reference UI `.cube .box` top offset.
pub const CUBE_BOX_TOP: f64 = 20.0;
/// Reference UI face half extent (`hud` h).
pub const CUBE_HALF: f64 = 27.0;
/// Reference UI face visibility threshold.
pub const CUBE_CULL: f64 = 0.02;
/// Reference UI grid-template cell boundaries, in face coordinates.
pub const CELL_BOUNDS: [f64; 4] = [-1.0, -0.56, 0.56, 1.0];
/// Reference UI face diffuse ambient.
pub const CUBE_AMBIENT: f64 = 0.70;
/// Reference UI face diffuse strength.
pub const CUBE_DIFFUSE: f64 = 0.30;
/// Reference UI view-space light direction (normalised at use).
pub const CUBE_LIGHT: [f64; 3] = [-0.4, 0.6, 0.7];
/// Reference UI dark/light face intensity.
pub const CUBE_INTENSITY: [f64; 2] = [232.0, 246.0];
/// Reference UI face green/blue intensity offsets.
pub const CUBE_SHADE_OFFSETS: [f64; 3] = [0.0, 2.0, 5.0];
/// Reference UI `.triad` extent.
pub const TRIDENT_SIZE: f64 = 76.0;
/// Reference UI `.triad` bottom offset.
pub const TRIDENT_BOTTOM: f64 = 16.0;
/// Reference UI `.triad` left offset.
pub const TRIDENT_LEFT: f64 = 2.0;
/// Reference UI trident line length.
pub const AXIS_LENGTH: f64 = 25.0;
/// Reference UI trident dot distance multiplier.
pub const AXIS_DOT_DISTANCE: f64 = 1.3;
/// Reference UI trident dot radius.
pub const AXIS_DOT_RADIUS: f64 = 7.5;
/// Reference UI away-axis depth threshold.
pub const AXIS_AWAY_Z: f64 = -0.3;
/// Reference UI away-axis opacity.
pub const AXIS_AWAY_ALPHA: f64 = 0.55;
/// Reference UI trident centre radius.
pub const AXIS_CENTRE_RADIUS: f64 = 2.6;
/// Reference UI axis stroke width.
pub const AXIS_STROKE: f64 = 2.4;
/// Reference UI `.scale` left offset.
pub const SCALE_LEFT: f64 = 100.0;
/// Reference UI `.scale` bottom offset.
pub const SCALE_BOTTOM: f64 = 22.0;
/// Reference UI scale tick height.
pub const SCALE_TICK: f64 = 7.0;
/// Reference UI scale stroke width.
pub const SCALE_STROKE: f64 = 1.5;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SafeInsets {
    pub left: f64,
    pub right: f64,
    pub top: f64,
    pub bottom: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}
impl HudRect {
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x <= self.x + self.width && y >= self.y && y <= self.y + self.height
    }
    pub fn centre(&self) -> [f64; 2] {
        [self.x + self.width * 0.5, self.y + self.height * 0.5]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuideLayout {
    pub view_cube: HudRect,
    pub cube_box: HudRect,
    pub trident: HudRect,
    pub scale_origin: [f64; 2],
}
impl GuideLayout {
    pub fn new(viewport: ViewportRect, insets: SafeInsets) -> Self {
        let view_cube = HudRect {
            x: viewport.width() - insets.right - CUBE_RIGHT - CUBE_WIDTH,
            y: insets.top + CUBE_TOP,
            width: CUBE_WIDTH,
            height: CUBE_HEIGHT,
        };
        Self {
            cube_box: HudRect {
                x: view_cube.x + CUBE_BOX_LEFT,
                y: view_cube.y + CUBE_BOX_TOP,
                width: CUBE_BOX_SIZE,
                height: CUBE_BOX_SIZE,
            },
            view_cube,
            trident: HudRect {
                x: insets.left + TRIDENT_LEFT,
                y: viewport.height() - insets.bottom - TRIDENT_BOTTOM - TRIDENT_SIZE,
                width: TRIDENT_SIZE,
                height: TRIDENT_SIZE,
            },
            scale_origin: [
                insets.left + SCALE_LEFT,
                viewport.height() - insets.bottom - SCALE_BOTTOM,
            ],
        }
    }
}

fn map_up(v: DVec3, axis: UpAxis) -> DVec3 {
    match axis {
        UpAxis::ZUp => v,
        UpAxis::YUp => DVec3::new(v.x, v.z, -v.y),
    }
}
fn to_view(camera: &CameraCore, v: DVec3) -> DVec3 {
    let b = camera.basis();
    DVec3::new(b.right().dot(v), b.up().dot(v), b.back().dot(v))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewCubeHitKind {
    Face,
    Edge,
    Corner,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCubeHit {
    pub direction: DVec3,
    /// Face-local reference UI hint: adjacent cells sharing an edge direction can
    /// produce different rolls. A shared direction does not imply unique up.
    pub up_hint: DVec3,
    pub kind: ViewCubeHitKind,
}
impl ViewCubeHit {
    /// Changes only orientation: centre, pivot, projection and zoom are untouched.
    pub fn apply(&self, camera: &mut CameraCore) -> Result<(), CameraError> {
        let back = self
            .direction
            .try_normalize()
            .ok_or(CameraError::ZeroVector("guide direction"))?;
        let mut hint = self.up_hint;
        if back.dot(hint.normalize()).abs() > ViewportParams::BASELINE.align_to_face_singular_dot {
            let dot = back.dot(map_up(DVec3::Z, camera.up_axis()));
            hint = map_up(DVec3::Y * dot.signum(), camera.up_axis());
        }
        camera.set_basis(CameraBasis::from_back_up(back, hint)?);
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCubeCell {
    pub corners: [[f64; 2]; 4],
    pub hit: ViewCubeHit,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCubeFace {
    pub label: &'static str,
    pub normal_view: DVec3,
    pub u_view: DVec3,
    pub v_view: DVec3,
    pub centre: [f64; 2],
    pub corners: [[f64; 2]; 4],
    /// Display-sRGB byte intensities, including the prototype rounding.
    pub shade: [f64; 3],
    pub cells: Vec<ViewCubeCell>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCubeFrame {
    pub bounds: HudRect,
    pub faces: Vec<ViewCubeFace>,
}

impl ViewCubeFrame {
    pub fn from_camera(camera: &CameraCore, layout: GuideLayout) -> Self {
        Self::with_theme(camera, layout, true)
    }
    pub fn with_theme(camera: &CameraCore, layout: GuideLayout, dark: bool) -> Self {
        let definitions = [
            ("FRONT", -DVec3::Y, DVec3::X, DVec3::Z),
            ("BACK", DVec3::Y, -DVec3::X, DVec3::Z),
            ("RIGHT", DVec3::X, DVec3::Y, DVec3::Z),
            ("LEFT", -DVec3::X, -DVec3::Y, DVec3::Z),
            ("TOP", DVec3::Z, DVec3::X, DVec3::Y),
            ("BOTTOM", -DVec3::Z, DVec3::X, -DVec3::Y),
        ];
        let origin = layout.cube_box.centre();
        let mut faces = Vec::new();
        for (label, n, u, v) in definitions {
            let normal = map_up(n, camera.up_axis());
            let wu = map_up(u, camera.up_axis());
            let wv = map_up(v, camera.up_axis());
            let nv = to_view(camera, normal);
            if nv.z <= CUBE_CULL {
                continue;
            }
            let uv = to_view(camera, wu);
            let vv = to_view(camera, wv);
            let project = |a: f64, b: f64| {
                let p = (nv + uv * a + vv * b) * CUBE_HALF;
                [origin[0] + p.x, origin[1] - p.y]
            };
            let polygon = |a, b, c, d| [project(a, b), project(c, b), project(c, d), project(a, d)];
            let l = ((CUBE_AMBIENT
                + CUBE_DIFFUSE * nv.dot(DVec3::from_array(CUBE_LIGHT).normalize()).max(0.0))
                * CUBE_INTENSITY[usize::from(!dark)])
            .round();
            let mut cells = Vec::new();
            for j in 0..3 {
                for i in 0..3 {
                    let count = usize::from(i != 1) + usize::from(j != 1);
                    cells.push(ViewCubeCell {
                        corners: polygon(
                            CELL_BOUNDS[i],
                            CELL_BOUNDS[j],
                            CELL_BOUNDS[i + 1],
                            CELL_BOUNDS[j + 1],
                        ),
                        hit: ViewCubeHit {
                            direction: normal + wu * (i as f64 - 1.0) + wv * (j as f64 - 1.0),
                            up_hint: map_up(
                                if n.z.abs() > 0.5 { v } else { DVec3::Z },
                                camera.up_axis(),
                            ),
                            kind: match count {
                                0 => ViewCubeHitKind::Face,
                                1 => ViewCubeHitKind::Edge,
                                _ => ViewCubeHitKind::Corner,
                            },
                        },
                    });
                }
            }
            faces.push(ViewCubeFace {
                label,
                normal_view: nv,
                u_view: uv,
                v_view: vv,
                centre: project(0.0, 0.0),
                corners: polygon(-1.0, -1.0, 1.0, 1.0),
                shade: CUBE_SHADE_OFFSETS.map(|o| l + o),
                cells,
            });
        }
        faces.sort_by(|a, b| a.normal_view.z.total_cmp(&b.normal_view.z));
        Self {
            bounds: layout.view_cube,
            faces,
        }
    }
    pub fn contains(&self, x: f64, y: f64) -> bool {
        self.bounds.contains(x, y)
    }
    pub fn hit_test(&self, x: f64, y: f64) -> Option<ViewCubeHit> {
        if !self.contains(x, y) {
            return None;
        }
        self.faces
            .iter()
            .rev()
            .flat_map(|f| &f.cells)
            .find(|c| in_polygon([x, y], &c.corners))
            .map(|c| c.hit)
    }
}
fn in_polygon(p: [f64; 2], corners: &[[f64; 2]; 4]) -> bool {
    let mut positive = false;
    let mut negative = false;
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        positive |= cross > 0.0;
        negative |= cross < 0.0;
    }
    !(positive && negative)
}
