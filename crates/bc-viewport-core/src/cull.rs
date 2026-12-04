// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Conservative view-frustum classification of world boxes.
//!
//! One implementation serves every draw path. Planes come from the same
//! `view_proj` that is uploaded to the GPU, so the test sees the clip volume
//! the rasteriser sees. A box is `Outside` only when all eight corners lie
//! behind the same plane; anything uncertain is reported as not outside.

use bc_viewport_types::{Aabb3, ViewportParams};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneClass {
    Outside,
    Inside,
    Straddle,
}

/// Plane order of [`FrustumClass`]. `Near` is Reversed-Z `z = w`, `Far` is `z = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrustumPlane {
    Left,
    Right,
    Bottom,
    Top,
    Near,
    Far,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrustumClass {
    pub planes: [PlaneClass; 6],
}

impl FrustumClass {
    const UNKNOWN: Self = Self {
        planes: [PlaneClass::Straddle; 6],
    };

    pub fn plane(&self, plane: FrustumPlane) -> PlaneClass {
        self.planes[plane as usize]
    }

    pub fn is_outside(&self) -> bool {
        self.planes.contains(&PlaneClass::Outside)
    }

    pub fn is_inside(&self) -> bool {
        self.planes.iter().all(|p| *p == PlaneClass::Inside)
    }
}

/// Screen-space half extent, in pixels, that an instanced edge adds around its
/// centre line (`edge_instanced.wgsl` / `compare_edge.wgsl`: `width_px * 0.5 + 1`).
/// Mesh draws add nothing, so this is the maximum over all instanced shaders.
pub fn edge_margin_px(edge_width_px: f32) -> f32 {
    edge_width_px * 0.5 + 1.0
}

/// [`edge_margin_px`] for the baseline edge width at a device pixel ratio.
pub fn baseline_edge_margin_px(device_pixel_ratio: f32) -> f32 {
    edge_margin_px(ViewportParams::BASELINE.edge_width_logical_px * device_pixel_ratio)
}

/// Union of boxes; `Aabb3::EMPTY` for no boxes.
pub fn union_boxes(boxes: &[Aabb3]) -> Aabb3 {
    boxes.iter().fold(Aabb3::EMPTY, |acc, b| acc.union(b))
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrustumCuller {
    planes: Option<[[f32; 4]; 6]>,
    depth_planes: bool,
}

impl FrustumCuller {
    /// `view_proj` is column-major, as uploaded. `margin_px` widens the four
    /// side planes by that many pixels of a `viewport_px` sized view; the
    /// depth planes get no margin.
    pub fn new(view_proj: &[[f32; 4]; 4], viewport_px: [f32; 2], margin_px: f32) -> Self {
        let valid = view_proj.iter().flatten().all(|v| v.is_finite())
            && viewport_px.iter().all(|v| v.is_finite() && *v > 0.0)
            && margin_px.is_finite()
            && margin_px >= 0.0;
        if !valid {
            return Self::disabled();
        }
        let row = |i: usize| [0, 1, 2, 3].map(|c| view_proj[c][i]);
        let (x, y, z, w) = (row(0), row(1), row(2), row(3));
        let kx = margin_px * 2.0 / viewport_px[0];
        let ky = margin_px * 2.0 / viewport_px[1];
        let combine =
            |scale: f32, sign: f32, a: [f32; 4]| [0, 1, 2, 3].map(|i| w[i] * scale + a[i] * sign);
        let planes = [
            combine(1.0 + kx, 1.0, x),
            combine(1.0 + kx, -1.0, x),
            combine(1.0 + ky, 1.0, y),
            combine(1.0 + ky, -1.0, y),
            combine(1.0, -1.0, z),
            z,
        ];
        Self {
            planes: Some(planes),
            depth_planes: true,
        }
    }

    /// Classifies every box as `Straddle`: nothing is ever culled.
    pub fn disabled() -> Self {
        Self {
            planes: None,
            depth_planes: false,
        }
    }

    /// Reports `Near` and `Far` as `Inside` for draws whose depth is moved in
    /// the vertex shader (edge bias, pull), where only side planes are safe.
    pub fn without_depth_planes(mut self) -> Self {
        self.depth_planes = false;
        self
    }

    pub fn is_enabled(&self) -> bool {
        self.planes.is_some()
    }

    pub fn classify(&self, aabb: &Aabb3) -> FrustumClass {
        let Some(planes) = &self.planes else {
            return FrustumClass::UNKNOWN;
        };
        if !aabb.is_valid() {
            return FrustumClass::UNKNOWN;
        }
        let corners: [[f32; 3]; 8] = std::array::from_fn(|c| {
            [
                if c & 1 != 0 { aabb.max[0] } else { aabb.min[0] },
                if c & 2 != 0 { aabb.max[1] } else { aabb.min[1] },
                if c & 4 != 0 { aabb.max[2] } else { aabb.min[2] },
            ]
        });
        let mut out = [PlaneClass::Inside; 6];
        for (k, plane) in planes.iter().enumerate() {
            if k >= FrustumPlane::Near as usize && !self.depth_planes {
                continue;
            }
            let (mut all_out, mut all_in) = (true, true);
            for p in &corners {
                let terms = [plane[0] * p[0], plane[1] * p[1], plane[2] * p[2], plane[3]];
                let d: f32 = terms.iter().sum();
                let rounding = 16.0 * f32::EPSILON * terms.iter().map(|t| t.abs()).sum::<f32>();
                all_out &= d + rounding < 0.0;
                all_in &= d >= 0.0;
            }
            out[k] = if all_out {
                PlaneClass::Outside
            } else if all_in {
                PlaneClass::Inside
            } else {
                PlaneClass::Straddle
            };
        }
        FrustumClass { planes: out }
    }

    /// Shortest contiguous index range covering every box that is not outside.
    pub fn visible_span(&self, boxes: &[Aabb3]) -> Option<Range<usize>> {
        let visible = |b: &Aabb3| !self.classify(b).is_outside();
        let first = boxes.iter().position(visible)?;
        let last = boxes.iter().rposition(visible)?;
        Some(first..last + 1)
    }

    /// One batch of `range` instances (indices into `instance_boxes`) whose
    /// merged box is `batch_box`: `None` skips the draw, otherwise the
    /// returned range is the instance range to submit.
    pub fn cull_batch(
        &self,
        batch_box: &Aabb3,
        instance_boxes: &[Aabb3],
        range: Range<u32>,
    ) -> Option<Range<u32>> {
        let class = self.classify(batch_box);
        if class.is_outside() {
            return None;
        }
        if class.is_inside() {
            return Some(range);
        }
        let boxes = &instance_boxes[range.start as usize..range.end as usize];
        let span = self.visible_span(boxes)?;
        Some(range.start + span.start as u32..range.start + span.end as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [f32; 2] = [200.0, 100.0];

    /// Orthographic Reversed-Z looking down -Z: x,y in [-10,10]x[-5,5], depth 1..11.
    fn ortho() -> [[f32; 4]; 4] {
        let (near, far) = (1.0f32, 11.0f32);
        let range = far - near;
        [
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 1.0 / range, 0.0],
            [0.0, 0.0, far / range, 1.0],
        ]
    }

    fn cube(c: [f32; 3], h: f32) -> Aabb3 {
        Aabb3 {
            min: c.map(|v| v - h),
            max: c.map(|v| v + h),
        }
    }

    fn class(b: &Aabb3, margin: f32) -> FrustumClass {
        FrustumCuller::new(&ortho(), SIZE, margin).classify(b)
    }

    #[test]
    fn box_inside_every_plane_is_inside() {
        let c = class(&cube([0.0, 0.0, -5.0], 1.0), 0.0);
        assert!(c.is_inside() && !c.is_outside());
    }

    #[test]
    fn each_side_plane_reports_outside_and_straddle() {
        let cases = [
            ([-20.0, 0.0, -5.0], [-10.0, 0.0, -5.0], FrustumPlane::Left),
            ([20.0, 0.0, -5.0], [10.0, 0.0, -5.0], FrustumPlane::Right),
            ([0.0, -20.0, -5.0], [0.0, -5.0, -5.0], FrustumPlane::Bottom),
            ([0.0, 20.0, -5.0], [0.0, 5.0, -5.0], FrustumPlane::Top),
            ([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], FrustumPlane::Near),
            ([0.0, 0.0, -30.0], [0.0, 0.0, -11.0], FrustumPlane::Far),
        ];
        for (away, on_edge, plane) in cases {
            let out = class(&cube(away, 1.0), 0.0);
            assert_eq!(out.plane(plane), PlaneClass::Outside, "{plane:?}");
            assert!(out.is_outside());
            let straddle = class(&cube(on_edge, 1.0), 0.0);
            assert_eq!(straddle.plane(plane), PlaneClass::Straddle, "{plane:?}");
            assert!(!straddle.is_outside());
        }
    }

    #[test]
    fn outside_needs_all_eight_corners_behind_one_plane() {
        // Diagonal box: every corner is outside left or outside top, but no
        // single plane has all corners behind it.
        let b = Aabb3 {
            min: [-14.0, 3.0, -6.0],
            max: [-9.0, 8.0, -4.0],
        };
        let c = class(&b, 0.0);
        assert_eq!(c.plane(FrustumPlane::Left), PlaneClass::Straddle);
        assert_eq!(c.plane(FrustumPlane::Top), PlaneClass::Straddle);
        assert!(!c.is_outside());
    }

    #[test]
    fn margin_keeps_a_box_that_an_edge_could_reach() {
        let b = cube([-11.0, 0.0, -5.0], 0.5);
        assert!(class(&b, 0.0).is_outside());
        // 200 px over 20 units: 10 px/unit, so the box face at x=-10.5 is
        // 5 px outside the view; 4 px keeps it culled, 6 px keeps it drawn.
        assert!(class(&b, 4.0).is_outside());
        assert!(!class(&b, 6.0).is_outside());
    }

    #[test]
    fn margin_scales_with_each_axis_pixel_size() {
        // Vertical: 100 px over 10 units = 10 px/unit; box face at y=5.5 is 5 px out.
        let b = cube([0.0, 6.0, -5.0], 0.5);
        assert!(class(&b, 4.0).is_outside());
        assert!(!class(&b, 6.0).is_outside());
    }

    #[test]
    fn depth_planes_get_no_margin_and_can_be_dropped() {
        let behind = cube([0.0, 0.0, 5.0], 1.0);
        assert!(class(&behind, 100.0).is_outside());
        let c = FrustumCuller::new(&ortho(), SIZE, 0.0)
            .without_depth_planes()
            .classify(&behind);
        assert_eq!(c.plane(FrustumPlane::Near), PlaneClass::Inside);
        assert!(!c.is_outside());
    }

    #[test]
    fn disabled_or_invalid_input_never_culls() {
        let far_away = cube([1000.0, 0.0, 0.0], 1.0);
        assert!(!FrustumCuller::disabled().classify(&far_away).is_outside());
        let mut m = ortho();
        m[0][0] = f32::NAN;
        let c = FrustumCuller::new(&m, SIZE, 0.0);
        assert!(!c.is_enabled());
        assert!(!c.classify(&far_away).is_outside());
        assert!(!class(&Aabb3::EMPTY, 0.0).is_outside());
    }

    #[test]
    fn perspective_box_behind_the_eye_is_outside() {
        // Reversed-Z perspective, near 1 far 11, looking down -Z, 90 degree fov, square.
        let (near, far) = (1.0f32, 11.0f32);
        let r = far - near;
        let m = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, near / r, -1.0],
            [0.0, 0.0, near * far / r, 0.0],
        ];
        let culler = FrustumCuller::new(&m, [100.0, 100.0], 0.0);
        assert!(culler.classify(&cube([0.0, 0.0, 5.0], 1.0)).is_outside());
        assert!(culler.classify(&cube([0.0, 0.0, -5.0], 1.0)).is_inside());
        let behind_and_beside = culler.classify(&cube([0.0, 30.0, -5.0], 1.0));
        assert_eq!(
            behind_and_beside.plane(FrustumPlane::Top),
            PlaneClass::Outside
        );
    }

    #[test]
    fn span_is_the_shortest_cover_of_visible_boxes() {
        let culler = FrustumCuller::new(&ortho(), SIZE, 0.0);
        let hidden = cube([50.0, 0.0, -5.0], 1.0);
        let shown = cube([0.0, 0.0, -5.0], 1.0);
        let boxes = [hidden, shown, hidden, hidden, shown, hidden];
        assert_eq!(culler.visible_span(&boxes), Some(1..5));
        assert_eq!(culler.visible_span(&[hidden, hidden]), None);
        assert_eq!(culler.visible_span(&[]), None);
    }

    #[test]
    fn cull_batch_skips_keeps_or_narrows_the_range() {
        let culler = FrustumCuller::new(&ortho(), SIZE, 0.0);
        let hidden = cube([50.0, 0.0, -5.0], 1.0);
        let shown = cube([0.0, 0.0, -5.0], 1.0);
        let boxes = [hidden, shown, shown, hidden];
        assert_eq!(culler.cull_batch(&hidden, &boxes, 0..4), None);
        assert_eq!(culler.cull_batch(&shown, &boxes, 0..4), Some(0..4));
        let merged = union_boxes(&boxes);
        assert_eq!(culler.cull_batch(&merged, &boxes, 0..4), Some(1..3));
        assert_eq!(culler.cull_batch(&merged, &boxes, 1..3), Some(1..3));
    }

    #[test]
    fn union_of_nothing_is_empty() {
        assert_eq!(union_boxes(&[]), Aabb3::EMPTY);
    }
}
