// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Picking contract types. Pure data; the queries live in
//! `bc-viewport-core::picking` (CPU BVH) and `bc-viewport-gpu::picking`
//! (32-bit ID pass).

use crate::ids::{InstanceId, LocalEdgeId, LocalFaceId, LocalVertexId, StepEntityId};
use crate::params::ViewportParams;

/// Input device class; selects the baseline screen radius.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PickInputKind {
    #[default]
    Mouse = 0,
    TouchOrStylus = 1,
}

impl PickInputKind {
    /// Radius in logical px: Mouse 6, Touch/Stylus 12; vertex picks add 2.
    pub fn radius_px(self, vertex: bool) -> f32 {
        let p = ViewportParams::BASELINE;
        let base = match self {
            Self::Mouse => p.pick_radius_mouse_px,
            Self::TouchOrStylus => p.pick_radius_touch_px,
        };
        if vertex {
            base + p.pick_radius_vertex_extra_px
        } else {
            base
        }
    }
}

/// One picking result. Face fields are `Some` for surface hits; edge and
/// vertex fields are `Some` only for edge / vertex snaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    pub instance_id: InstanceId,
    pub local_face_id: Option<LocalFaceId>,
    pub step_face_id: Option<StepEntityId>,
    pub local_edge_id: Option<LocalEdgeId>,
    pub local_vertex_id: Option<LocalVertexId>,
    /// World-space hit (surface point, or the snapped edge/vertex point).
    pub world_point: [f64; 3],
    /// Unit world normal of the hit triangle (zero for pure vertex snaps).
    pub world_normal: [f64; 3],
    /// Distance along the unit pick ray from its origin.
    pub ray_t: f64,
}

/// Hover result on a surface: 3D point, normal and STEP face for the readout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoverSurfaceQuery {
    pub instance_id: InstanceId,
    pub local_face_id: LocalFaceId,
    pub step_face_id: StepEntityId,
    pub world_point: [f64; 3],
    pub world_normal: [f64; 3],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radii_match_baseline() {
        assert_eq!(PickInputKind::default(), PickInputKind::Mouse);
        assert_eq!(PickInputKind::Mouse.radius_px(false), 6.0);
        assert_eq!(PickInputKind::Mouse.radius_px(true), 8.0);
        assert_eq!(PickInputKind::TouchOrStylus.radius_px(false), 12.0);
        assert_eq!(PickInputKind::TouchOrStylus.radius_px(true), 14.0);
    }

    #[test]
    fn hit_types_are_plain_copy_data() {
        fn assert_copy<T: Copy + PartialEq>() {}
        assert_copy::<PickHit>();
        assert_copy::<HoverSurfaceQuery>();
    }
}
