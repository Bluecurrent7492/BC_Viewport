// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Immutable, validated body mesh definitions.

use super::error::{MeshDefect, SceneError};
use bc_viewport_types::{Aabb3, BodyDefId, LocalFaceId, StepEntityId};
use std::collections::HashSet;

/// One B-Rep edge as a run of segments in the body's segment buffer (CSR).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeGroup {
    pub step_edge_entity_id: StepEntityId,
    pub seg_start: u32,
    pub seg_count: u32,
}

/// One B-Rep vertex anchor. Its `LocalVertexId` is its index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexAnchor {
    pub step_vertex_entity_id: StepEntityId,
    pub position: [f32; 3],
}

/// Unvalidated mesh input. Local face/edge/vertex ids are the vector indices.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyMeshDesc {
    pub body_def_id: BodyDefId,
    pub step_entity_id: StepEntityId,
    pub is_closed_solid: bool,
    /// Original STEP color (sRGB, `[0,1]`); `None` = no STEP color.
    pub step_rgb: Option<[f32; 3]>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// One local face index per triangle.
    pub tri_local_face_ids: Vec<u32>,
    /// `local_face_idx -> step_face_entity_id` (must be a bijection).
    pub face_step_ids: Vec<StepEntityId>,
    pub edge_groups: Vec<EdgeGroup>,
    pub edge_segments: Vec<[[f32; 3]; 2]>,
    pub vertex_anchors: Vec<VertexAnchor>,
}

/// Validated immutable body mesh. Only obtainable through [`BodyMeshData::try_new`].
#[derive(Clone, Debug, PartialEq)]
pub struct BodyMeshData {
    desc: BodyMeshDesc,
    aabb: Aabb3,
    draw_aabb: Aabb3,
}

fn finite3(p: &[f32; 3]) -> bool {
    p.iter().all(|c| c.is_finite())
}

fn fits_u32(len: usize, what: &'static str) -> Result<(), MeshDefect> {
    u32::try_from(len)
        .map(|_| ())
        .map_err(|_| MeshDefect::TooLarge { what })
}

impl BodyMeshData {
    pub fn try_new(desc: BodyMeshDesc) -> Result<Self, SceneError> {
        let body = desc.body_def_id;
        Self::check(&desc)
            .map(|aabb| {
                let draw_aabb = desc.edge_segments.iter().flatten().fold(aabb, |mut b, p| {
                    b.extend(*p);
                    b
                });
                Self {
                    desc,
                    aabb,
                    draw_aabb,
                }
            })
            .map_err(|defect| SceneError::Mesh { body, defect })
    }

    fn check(d: &BodyMeshDesc) -> Result<Aabb3, MeshDefect> {
        if !d.step_entity_id.is_valid() {
            return Err(MeshDefect::InvalidStepId {
                what: "body",
                index: 0,
            });
        }
        if let Some(rgb) = d.step_rgb {
            if !rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)) {
                return Err(MeshDefect::ColorOutOfRange);
            }
        }
        if d.positions.is_empty() || d.indices.is_empty() || d.face_step_ids.is_empty() {
            return Err(MeshDefect::Empty);
        }
        for (len, what) in [
            (d.positions.len(), "positions"),
            (d.indices.len(), "indices"),
            (d.face_step_ids.len(), "faces"),
            (d.edge_groups.len(), "edge_groups"),
            (d.edge_segments.len(), "edge_segments"),
            (d.vertex_anchors.len(), "vertex_anchors"),
        ] {
            fits_u32(len, what)?;
        }

        // Vertices and normals.
        if d.normals.len() != d.positions.len() {
            return Err(MeshDefect::LengthMismatch {
                what: "normals",
                expected: d.positions.len() as u64,
                found: d.normals.len() as u64,
            });
        }
        for (i, p) in d.positions.iter().enumerate() {
            if !finite3(p) {
                return Err(MeshDefect::NonFinite {
                    what: "position",
                    index: i as u64,
                });
            }
        }
        for (i, n) in d.normals.iter().enumerate() {
            if !finite3(n) {
                return Err(MeshDefect::NonFinite {
                    what: "normal",
                    index: i as u64,
                });
            }
            if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] == 0.0 {
                return Err(MeshDefect::ZeroNormal { vertex: i as u64 });
            }
        }

        // Triangles.
        if d.indices.len() % 3 != 0 {
            return Err(MeshDefect::LengthMismatch {
                what: "indices (multiple of 3)",
                expected: (d.indices.len() / 3 * 3) as u64,
                found: d.indices.len() as u64,
            });
        }
        let vcount = d.positions.len() as u64;
        for (i, &ix) in d.indices.iter().enumerate() {
            if u64::from(ix) >= vcount {
                return Err(MeshDefect::IndexOutOfRange {
                    what: "index",
                    index: i as u64,
                    bound: vcount,
                });
            }
        }
        let tri_count = d.indices.len() / 3;
        if d.tri_local_face_ids.len() != tri_count {
            return Err(MeshDefect::LengthMismatch {
                what: "tri_local_face_ids",
                expected: tri_count as u64,
                found: d.tri_local_face_ids.len() as u64,
            });
        }

        // Face-id bijection: every local face index has >= 1 triangle and a
        // unique, valid STEP face id.
        let fcount = d.face_step_ids.len();
        let mut used = vec![false; fcount];
        for (t, &f) in d.tri_local_face_ids.iter().enumerate() {
            match used.get_mut(f as usize) {
                Some(u) => *u = true,
                None => {
                    return Err(MeshDefect::IndexOutOfRange {
                        what: "tri_local_face_id",
                        index: t as u64,
                        bound: fcount as u64,
                    });
                }
            }
        }
        if let Some(face) = used.iter().position(|u| !u) {
            return Err(MeshDefect::OrphanFace { face: face as u64 });
        }
        unique_step_ids("face", d.face_step_ids.iter().copied())?;

        // Edge CSR: contiguous, non-empty runs covering all segments exactly.
        let mut next: u64 = 0;
        for (g, eg) in d.edge_groups.iter().enumerate() {
            if eg.seg_count == 0 {
                return Err(MeshDefect::EmptyEdgeGroup { group: g as u64 });
            }
            if u64::from(eg.seg_start) != next {
                return Err(MeshDefect::EdgeCsr { group: g as u64 });
            }
            next += u64::from(eg.seg_count);
            if next > d.edge_segments.len() as u64 {
                return Err(MeshDefect::EdgeCsr { group: g as u64 });
            }
        }
        if next != d.edge_segments.len() as u64 {
            return Err(MeshDefect::LengthMismatch {
                what: "edge_segments covered by edge_groups",
                expected: next,
                found: d.edge_segments.len() as u64,
            });
        }
        unique_step_ids("edge", d.edge_groups.iter().map(|g| g.step_edge_entity_id))?;
        for (i, s) in d.edge_segments.iter().enumerate() {
            if !finite3(&s[0]) || !finite3(&s[1]) {
                return Err(MeshDefect::NonFinite {
                    what: "edge_segment",
                    index: i as u64,
                });
            }
        }

        // Vertex anchors.
        for (i, v) in d.vertex_anchors.iter().enumerate() {
            if !finite3(&v.position) {
                return Err(MeshDefect::NonFinite {
                    what: "vertex_anchor",
                    index: i as u64,
                });
            }
        }
        unique_step_ids(
            "vertex",
            d.vertex_anchors.iter().map(|v| v.step_vertex_entity_id),
        )?;

        let aabb = Aabb3::from_points(d.positions.iter().copied());
        debug_assert!(aabb.is_valid());
        Ok(aabb)
    }

    pub fn desc(&self) -> &BodyMeshDesc {
        &self.desc
    }
    pub fn body_def_id(&self) -> BodyDefId {
        self.desc.body_def_id
    }
    pub fn step_entity_id(&self) -> StepEntityId {
        self.desc.step_entity_id
    }
    pub fn is_closed_solid(&self) -> bool {
        self.desc.is_closed_solid
    }
    pub fn step_rgb(&self) -> Option<[f32; 3]> {
        self.desc.step_rgb
    }
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.desc.positions
    }
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.desc.normals
    }
    pub fn indices(&self) -> &[u32] {
        &self.desc.indices
    }
    pub fn tri_local_face_ids(&self) -> &[u32] {
        &self.desc.tri_local_face_ids
    }
    pub fn face_step_ids(&self) -> &[StepEntityId] {
        &self.desc.face_step_ids
    }
    pub fn edge_groups(&self) -> &[EdgeGroup] {
        &self.desc.edge_groups
    }
    pub fn edge_segments(&self) -> &[[[f32; 3]; 2]] {
        &self.desc.edge_segments
    }
    pub fn vertex_anchors(&self) -> &[VertexAnchor] {
        &self.desc.vertex_anchors
    }
    pub fn aabb(&self) -> Aabb3 {
        self.aabb
    }
    /// Bounds of everything the instanced draws emit: vertex positions and
    /// edge-segment endpoints (edges are not required to lie inside `aabb`).
    pub fn draw_aabb(&self) -> Aabb3 {
        self.draw_aabb
    }
    pub fn face_count(&self) -> usize {
        self.desc.face_step_ids.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.desc.indices.len() / 3
    }
    pub fn step_face_id(&self, face: LocalFaceId) -> Option<StepEntityId> {
        self.desc.face_step_ids.get(face.0 as usize).copied()
    }
    /// Inverse of the face bijection.
    pub fn local_face_of(&self, step_face: StepEntityId) -> Option<LocalFaceId> {
        self.desc
            .face_step_ids
            .iter()
            .position(|s| *s == step_face)
            .map(|i| LocalFaceId(i as u32))
    }
}

fn unique_step_ids(
    what: &'static str,
    ids: impl Iterator<Item = StepEntityId>,
) -> Result<(), MeshDefect> {
    let mut seen = HashSet::new();
    for (i, id) in ids.enumerate() {
        if !id.is_valid() {
            return Err(MeshDefect::InvalidStepId {
                what,
                index: i as u64,
            });
        }
        if !seen.insert(id) {
            return Err(MeshDefect::DuplicateStepId { what, id: id.0 });
        }
    }
    Ok(())
}

/// Pool-level invariants: dense `body_def_id == index`, and STEP entity ids of
/// bodies/faces/edges/vertices unique across the whole pool.
pub fn validate_body_pool(bodies: &[BodyMeshData]) -> Result<(), SceneError> {
    if u32::try_from(bodies.len()).is_err() {
        return Err(SceneError::BodyPool {
            body: bodies.len() as u64,
            reason: "too many bodies",
        });
    }
    let mut seen = HashSet::new();
    for (i, b) in bodies.iter().enumerate() {
        if b.body_def_id().0 as usize != i {
            return Err(SceneError::BodyPool {
                body: i as u64,
                reason: "body_def_id must equal pool index",
            });
        }
        let d = b.desc();
        let all = core::iter::once(("body", d.step_entity_id))
            .chain(d.face_step_ids.iter().map(|s| ("face", *s)))
            .chain(
                d.edge_groups
                    .iter()
                    .map(|g| ("edge", g.step_edge_entity_id)),
            )
            .chain(
                d.vertex_anchors
                    .iter()
                    .map(|v| ("vertex", v.step_vertex_entity_id)),
            );
        for (what, id) in all {
            if !seen.insert(id) {
                return Err(SceneError::DuplicateStepId { what, id: id.0 });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::test_support::quad_desc;

    fn defect(desc: BodyMeshDesc) -> MeshDefect {
        match BodyMeshData::try_new(desc) {
            Err(SceneError::Mesh { defect, .. }) => defect,
            other => panic!("expected mesh defect, got {other:?}"),
        }
    }

    #[test]
    fn valid_mesh_is_accepted_and_bijective() {
        let m = BodyMeshData::try_new(quad_desc(0, 100)).unwrap();
        assert_eq!(m.face_count(), 2);
        assert_eq!(m.triangle_count(), 2);
        assert_eq!(m.aabb().min, [0.0, 0.0, 0.0]);
        assert_eq!(m.aabb().max, [1.0, 1.0, 0.0]);
        for f in 0..m.face_count() as u32 {
            let s = m.step_face_id(LocalFaceId(f)).unwrap();
            assert_eq!(m.local_face_of(s), Some(LocalFaceId(f)));
        }
    }

    #[test]
    fn normal_count_mismatch_is_rejected() {
        let mut d = quad_desc(0, 100);
        d.normals.pop();
        assert!(matches!(
            defect(d),
            MeshDefect::LengthMismatch {
                what: "normals",
                ..
            }
        ));
    }

    #[test]
    fn index_not_multiple_of_three_is_rejected() {
        let mut d = quad_desc(0, 100);
        d.indices.push(0);
        assert!(matches!(defect(d), MeshDefect::LengthMismatch { .. }));
    }

    #[test]
    fn index_out_of_range_is_rejected() {
        let mut d = quad_desc(0, 100);
        d.indices[4] = 4;
        assert!(matches!(
            defect(d),
            MeshDefect::IndexOutOfRange {
                what: "index",
                bound: 4,
                ..
            }
        ));
    }

    #[test]
    fn tri_face_length_and_range_are_checked() {
        let mut d = quad_desc(0, 100);
        d.tri_local_face_ids.pop();
        assert!(matches!(
            defect(d),
            MeshDefect::LengthMismatch {
                what: "tri_local_face_ids",
                ..
            }
        ));
        let mut d = quad_desc(0, 100);
        d.tri_local_face_ids[1] = 2;
        assert!(matches!(
            defect(d),
            MeshDefect::IndexOutOfRange {
                what: "tri_local_face_id",
                ..
            }
        ));
    }

    #[test]
    fn face_bijection_violations_are_rejected() {
        let mut d = quad_desc(0, 100);
        d.face_step_ids[1] = d.face_step_ids[0];
        assert!(matches!(
            defect(d),
            MeshDefect::DuplicateStepId { what: "face", .. }
        ));
        let mut d = quad_desc(0, 100);
        d.tri_local_face_ids[1] = 0;
        assert!(matches!(defect(d), MeshDefect::OrphanFace { face: 1 }));
        let mut d = quad_desc(0, 100);
        d.face_step_ids[0] = StepEntityId(0);
        assert!(matches!(
            defect(d),
            MeshDefect::InvalidStepId { what: "face", .. }
        ));
    }

    #[test]
    fn draw_aabb_covers_edge_endpoints_outside_the_vertex_box() {
        let mut d = quad_desc(0, 100);
        d.edge_segments[0][1] = [3.0, -2.0, 1.5];
        let m = BodyMeshData::try_new(d).unwrap();
        assert_eq!(m.aabb().max, [1.0, 1.0, 0.0]);
        assert_eq!(m.draw_aabb().min, [0.0, -2.0, 0.0]);
        assert_eq!(m.draw_aabb().max, [3.0, 1.0, 1.5]);
    }

    #[test]
    fn edge_csr_violations_are_rejected() {
        let mut d = quad_desc(0, 100);
        d.edge_groups[1].seg_start = 0;
        assert!(matches!(defect(d), MeshDefect::EdgeCsr { group: 1 }));
        let mut d = quad_desc(0, 100);
        d.edge_groups[1].seg_count = 9;
        assert!(matches!(defect(d), MeshDefect::EdgeCsr { group: 1 }));
        let mut d = quad_desc(0, 100);
        d.edge_segments.push([[0.0; 3]; 2]);
        assert!(matches!(defect(d), MeshDefect::LengthMismatch { .. }));
        let mut d = quad_desc(0, 100);
        d.edge_groups[0].seg_count = 0;
        assert!(matches!(defect(d), MeshDefect::EmptyEdgeGroup { group: 0 }));
    }

    #[test]
    fn non_finite_zero_normal_and_color_are_rejected() {
        let mut d = quad_desc(0, 100);
        d.positions[2][1] = f32::NAN;
        assert!(matches!(
            defect(d),
            MeshDefect::NonFinite {
                what: "position",
                index: 2
            }
        ));
        let mut d = quad_desc(0, 100);
        d.normals[0] = [0.0; 3];
        assert!(matches!(defect(d), MeshDefect::ZeroNormal { vertex: 0 }));
        let mut d = quad_desc(0, 100);
        d.step_rgb = Some([1.5, 0.0, 0.0]);
        assert_eq!(defect(d), MeshDefect::ColorOutOfRange);
    }

    #[test]
    fn pool_requires_dense_ids_and_unique_step_ids() {
        let a = BodyMeshData::try_new(quad_desc(0, 100)).unwrap();
        let b = BodyMeshData::try_new(quad_desc(1, 200)).unwrap();
        assert!(validate_body_pool(&[a.clone(), b.clone()]).is_ok());
        assert!(matches!(
            validate_body_pool(core::slice::from_ref(&b)),
            Err(SceneError::BodyPool { .. })
        ));
        let dup = BodyMeshData::try_new(quad_desc(1, 100)).unwrap();
        assert!(matches!(
            validate_body_pool(&[a, dup]),
            Err(SceneError::DuplicateStepId { .. })
        ));
    }
}
