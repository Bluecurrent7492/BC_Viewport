// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Port of the reference UI prototype mesh builder (`MB`, `tri`, `quad`, `edge`,
//! `addLathe`, `addBox`, `addSphere`, `addArcSheet`, `fin`).
//!
//! All arithmetic runs in f64 (the prototype's JS numbers) and is quantised to
//! f32 only in [`MeshBuilder::finish`], so the emitted geometry, the raw
//! prototype face ids and the edge/vertex topology match the prototype
//! expression-for-expression.
//!
//! The builder produces a non-indexed triangle soup plus CSR edge groups.
//! Prototype face ids are per-mesh counters that skip profile edges the lathe
//! drops (on-axis or zero-length); [`MeshBuilder::finish`] compacts the ids
//! actually used into dense local face ids in ascending raw order.

use bc_viewport_core::scene::{BodyMeshData, BodyMeshDesc, EdgeGroup, VertexAnchor};
use bc_viewport_types::{BodyDefId, StepEntityId};

/// Prototype vector (JS number triple).
pub type V3 = [f64; 3];

const TAU: f64 = core::f64::consts::TAU;
const PI: f64 = core::f64::consts::PI;

/// Prototype `addBox` face table: normal followed by the 4 corner signs.
const BOX_FACES: [[[f64; 3]; 5]; 6] = [
    [
        [1.0, 0.0, 0.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
    ],
    [
        [-1.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, 1.0, -1.0],
    ],
    [
        [0.0, 1.0, 0.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ],
    [
        [0.0, -1.0, 0.0],
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, -1.0, 1.0],
    ],
    [
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    [
        [0.0, 0.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ],
];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V3) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}

/// One edge group under construction; `seg_start` is implicit in `segments`.
#[derive(Clone, Copy, Debug)]
struct EdgeGroupBuf {
    start: usize,
    count: usize,
    /// Prototype `loop` argument was false: the polyline has two endpoints.
    open: bool,
}

/// Prototype mesh accumulator (`MB()`).
#[derive(Clone, Debug)]
pub struct MeshBuilder {
    positions: Vec<V3>,
    normals: Vec<V3>,
    /// Prototype face id per emitted triangle.
    tri_faces: Vec<u32>,
    segments: Vec<[V3; 2]>,
    groups: Vec<EdgeGroupBuf>,
    /// Prototype `nf`: the next free raw face id.
    next_face: u32,
    closed: bool,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            tri_faces: Vec::new(),
            segments: Vec::new(),
            groups: Vec::new(),
            next_face: 0,
            closed: true,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.tri_faces.len()
    }

    pub fn is_closed_solid(&self) -> bool {
        self.closed
    }

    /// Prototype `tri`: drop degenerate triangles, then orient them with the
    /// average vertex normal.
    // `a,b,c,na,nb,nc,face` is the prototype's argument list; bundling it would
    // hide the op-for-op correspondence this port is validated against.
    #[allow(clippy::too_many_arguments)]
    pub fn tri(&mut self, a: V3, b: V3, c: V3, na: V3, nb: V3, nc: V3, face: u32) {
        let g = cross(sub(b, a), sub(c, a));
        if len(g) < 1e-7 {
            return;
        }
        let (mut b, mut c) = (b, c);
        let (mut nb, mut nc) = (nb, nc);
        if dot(g, add(add(na, nb), nc)) < 0.0 {
            core::mem::swap(&mut b, &mut c);
            core::mem::swap(&mut nb, &mut nc);
        }
        self.positions.extend([a, b, c]);
        self.normals.extend([na, nb, nc]);
        self.tri_faces.push(face);
    }

    /// Prototype `quad`: two `tri` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn quad(&mut self, a: V3, b: V3, c: V3, d: V3, na: V3, nb: V3, nc: V3, nd: V3, face: u32) {
        self.tri(a, b, c, na, nb, nc, face);
        self.tri(a, c, d, na, nc, nd, face);
    }

    /// Prototype `edge`: one edge group over consecutive segments.
    pub fn edge(&mut self, pts: &[V3], looped: bool) {
        let start = self.segments.len();
        let n = pts.len();
        let count = if looped { n } else { n - 1 };
        for i in 0..count {
            self.segments.push([pts[i], pts[(i + 1) % n]]);
        }
        self.groups.push(EdgeGroupBuf {
            start,
            count: self.segments.len() - start,
            open: !looped,
        });
    }

    /// Prototype `addLathe`: revolve a `[x, radius]` profile around the X axis.
    pub fn add_lathe(&mut self, profile: &[[f64; 2]], seg: u32, flat: bool) -> &mut Self {
        let n = profile.len();
        let mut area = 0.0;
        for i in 0..n {
            let a = profile[i];
            let b = profile[(i + 1) % n];
            area += a[0] * b[1] - b[0] * a[1];
        }
        let sg = if area > 0.0 { 1.0 } else { -1.0 };
        let fb = self.next_face;
        let segf = f64::from(seg);
        let pt = |p: [f64; 2], t: f64| -> V3 { [p[0], p[1] * t.cos(), p[1] * t.sin()] };
        for i in 0..n {
            let a = profile[i];
            let b = profile[(i + 1) % n];
            let (dx, dr) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dr);
            if l < 1e-9 || (a[1] == 0.0 && b[1] == 0.0) {
                continue;
            }
            let nx = sg * dr / l;
            let nr = -sg * dx / l;
            let nm = |t: f64| -> V3 { [nx, nr * t.cos(), nr * t.sin()] };
            for j in 0..seg {
                let t0 = f64::from(j) / segf * TAU;
                let t1 = (f64::from(j) + 1.0) / segf * TAU;
                let n0 = if flat { nm((t0 + t1) / 2.0) } else { nm(t0) };
                let n1 = if flat { n0 } else { nm(t1) };
                self.quad(
                    pt(a, t0),
                    pt(b, t0),
                    pt(b, t1),
                    pt(a, t1),
                    n0,
                    n0,
                    n1,
                    n1,
                    fb + i as u32,
                );
                if flat && nr.abs() > 0.01 {
                    self.edge(&[pt(a, t0), pt(b, t0)], false);
                }
            }
        }
        for &p in profile.iter() {
            if p[1] <= 0.0 {
                continue;
            }
            let circle: Vec<V3> = (0..seg).map(|j| pt(p, f64::from(j) / segf * TAU)).collect();
            self.edge(&circle, true);
        }
        self.next_face += n as u32;
        self
    }

    /// Prototype `addBox`: 6 faces, 12 edges.
    pub fn add_box(&mut self, center: V3, size: V3) -> &mut Self {
        let h = mul(size, 0.5);
        let fb = self.next_face;
        let v = |i: f64, j: f64, k: f64| -> V3 {
            [
                center[0] + i * h[0],
                center[1] + j * h[1],
                center[2] + k * h[2],
            ]
        };
        for (f, face) in BOX_FACES.iter().enumerate() {
            let q = |k: usize| v(face[k][0], face[k][1], face[k][2]);
            let n = face[0];
            self.quad(q(1), q(2), q(3), q(4), n, n, n, n, fb + f as u32);
        }
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                self.edge(&[v(-1.0, a, b), v(1.0, a, b)], false);
                self.edge(&[v(a, -1.0, b), v(a, 1.0, b)], false);
                self.edge(&[v(a, b, -1.0), v(a, b, 1.0)], false);
            }
        }
        self.next_face += 6;
        self
    }

    /// Prototype `addSphere`: one face id, one equator edge loop.
    pub fn add_sphere(&mut self, r: f64, seg: u32) -> &mut Self {
        let fb = self.next_face;
        let segf = f64::from(seg);
        let hs = seg / 2;
        let hsf = f64::from(hs);
        let p =
            |a: f64, b: f64| -> V3 { [r * a.sin(), r * a.cos() * b.cos(), r * a.cos() * b.sin()] };
        for i in 0..hs {
            for j in 0..seg {
                let a0 = -PI / 2.0 + f64::from(i) / hsf * PI;
                let a1 = -PI / 2.0 + (f64::from(i) + 1.0) / hsf * PI;
                let b0 = f64::from(j) / segf * PI * 2.0;
                let b1 = (f64::from(j) + 1.0) / segf * PI * 2.0;
                let c = [p(a0, b0), p(a1, b0), p(a1, b1), p(a0, b1)];
                let n = c.map(|q| mul(q, 1.0 / r));
                self.quad(c[0], c[1], c[2], c[3], n[0], n[1], n[2], n[3], fb);
            }
        }
        let circle: Vec<V3> = (0..seg)
            .map(|j| p(0.0, f64::from(j) / segf * PI * 2.0))
            .collect();
        self.edge(&circle, true);
        self.next_face += 1;
        self
    }

    /// Prototype `addArcSheet`: an open cylindrical patch (`closed = false`).
    pub fn add_arc_sheet(
        &mut self,
        x0: f64,
        x1: f64,
        r: f64,
        a0: f64,
        a1: f64,
        seg: u32,
    ) -> &mut Self {
        let fb = self.next_face;
        let segf = f64::from(seg);
        let pt = |x: f64, t: f64| -> V3 { [x, r * t.cos(), r * t.sin()] };
        let at = |j: u32| a0 + (a1 - a0) * f64::from(j) / segf;
        let a: Vec<V3> = (0..=seg).map(|j| pt(x0, at(j))).collect();
        let b: Vec<V3> = (0..=seg).map(|j| pt(x1, at(j))).collect();
        for j in 0..seg as usize {
            let (t0, t1) = (at(j as u32), at(j as u32 + 1));
            let n0 = [0.0, t0.cos(), t0.sin()];
            let n1 = [0.0, t1.cos(), t1.sin()];
            self.quad(a[j], b[j], b[j + 1], a[j + 1], n0, n0, n1, n1, fb);
        }
        let last = seg as usize;
        self.edge(&a, false);
        self.edge(&b, false);
        self.edge(&[a[0], b[0]], false);
        self.edge(&[a[last], b[last]], false);
        self.closed = false;
        self.next_face += 1;
        self
    }

    /// Prototype `fin`, plus the STEP entity id layout: face `i` is
    /// `step_base + 1000 + i`, edge `i` is `+2000 + i`, vertex `i` is `+3000 + i`.
    pub fn finish(
        &self,
        body_def_id: BodyDefId,
        step_base: u64,
        step_rgb: Option<[f32; 3]>,
    ) -> BodyMeshData {
        let mut raw_faces = self.tri_faces.clone();
        raw_faces.sort_unstable();
        raw_faces.dedup();
        let anchors = self.anchor_points();
        assert!(
            raw_faces.len() < 1000 && self.groups.len() < 1000 && anchors.len() < 1000,
            "the STEP id layout reserves 1000 ids per body/kind"
        );
        let positions: Vec<[f32; 3]> = self.positions.iter().map(|p| p.map(|v| v as f32)).collect();
        let normals: Vec<[f32; 3]> = self.normals.iter().map(|n| n.map(|v| v as f32)).collect();
        let tri_local_face_ids = self
            .tri_faces
            .iter()
            .map(|raw| {
                u32::try_from(raw_faces.binary_search(raw).expect("raw face id is in use"))
                    .expect("dense face id fits u32")
            })
            .collect();
        let face_step_ids = (0..raw_faces.len())
            .map(|i| StepEntityId(step_base + 1000 + i as u64))
            .collect();
        let edge_groups = self
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| EdgeGroup {
                step_edge_entity_id: StepEntityId(step_base + 2000 + i as u64),
                seg_start: u32::try_from(g.start).expect("segment index fits u32"),
                seg_count: u32::try_from(g.count).expect("segment count fits u32"),
            })
            .collect();
        let edge_segments = self
            .segments
            .iter()
            .map(|s| [s[0].map(|v| v as f32), s[1].map(|v| v as f32)])
            .collect();
        let vertex_anchors = anchors
            .into_iter()
            .enumerate()
            .map(|(i, position)| VertexAnchor {
                step_vertex_entity_id: StepEntityId(step_base + 3000 + i as u64),
                position,
            })
            .collect();
        BodyMeshData::try_new(BodyMeshDesc {
            body_def_id,
            step_entity_id: StepEntityId(step_base),
            is_closed_solid: self.closed,
            step_rgb,
            indices: (0..u32::try_from(positions.len()).expect("vertex count fits u32")).collect(),
            positions,
            normals,
            tri_local_face_ids,
            face_step_ids,
            edge_groups,
            edge_segments,
            vertex_anchors,
        })
        .expect("fixture mesh must pass the core body-mesh gate")
    }

    /// First point of each edge group, plus the last point of an open polyline;
    /// `-0.0` canonicalised to `0.0`, first-occurrence dedupe by exact bits.
    fn anchor_points(&self) -> Vec<[f32; 3]> {
        let mut out: Vec<[f32; 3]> = Vec::new();
        for g in &self.groups {
            push_anchor(&mut out, self.segments[g.start][0]);
            if g.open {
                push_anchor(&mut out, self.segments[g.start + g.count - 1][1]);
            }
        }
        out
    }
}

fn push_anchor(out: &mut Vec<[f32; 3]>, p: V3) {
    let quiet = |v: f64| {
        let x = v as f32;
        if x == 0.0 { 0.0 } else { x }
    };
    let q = [quiet(p[0]), quiet(p[1]), quiet(p[2])];
    let known = out.iter().any(|o| {
        o.iter()
            .zip(q.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    if !known {
        out.push(q);
    }
}

/// Signed volume of the triangle soup (`sum dot(a, cross(b, c)) / 6`), f64.
pub fn signed_volume(positions: &[[f32; 3]], indices: &[u32]) -> f64 {
    let mut sum = 0.0;
    for t in indices.chunks_exact(3) {
        let a = positions[t[0] as usize].map(f64::from);
        let b = positions[t[1] as usize].map(f64::from);
        let c = positions[t[2] as usize].map(f64::from);
        sum += dot(a, cross(b, c));
    }
    sum / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_is_a_closed_solid_with_six_faces() {
        let mut m = MeshBuilder::new();
        m.add_box([0.0, 0.0, 0.0], [2.0, 4.0, 6.0]);
        let body = m.finish(BodyDefId(0), 10_000, None);
        assert_eq!(body.triangle_count(), 12);
        assert_eq!(body.face_count(), 6);
        assert_eq!(body.edge_groups().len(), 12);
        assert_eq!(body.vertex_anchors().len(), 8);
        assert!(body.is_closed_solid());
        assert_eq!(body.aabb().min, [-1.0, -2.0, -3.0]);
        assert_eq!(body.aabb().max, [1.0, 2.0, 3.0]);
        // Face step ids are dense and compacted from raw ids 0..=5.
        for f in 0..6u32 {
            assert_eq!(
                body.step_face_id(bc_viewport_types::LocalFaceId(f)),
                Some(StepEntityId(11_000 + u64::from(f)))
            );
        }
        assert_eq!(signed_volume(body.positions(), body.indices()), 48.0);
    }

    #[test]
    fn arc_sheet_is_an_open_patch_with_four_edges() {
        let mut m = MeshBuilder::new();
        m.add_arc_sheet(-25.0, 25.0, 30.0, -3.0 * PI / 4.0, -PI / 4.0, 16);
        assert!(!m.is_closed_solid());
        let body = m.finish(BodyDefId(0), 10_000, None);
        assert_eq!(body.face_count(), 1);
        assert_eq!(body.edge_groups().len(), 4);
        assert_eq!(body.vertex_anchors().len(), 4);
        assert!(!body.is_closed_solid());
        assert_eq!(body.triangle_count(), 32);
    }

    #[test]
    fn lathe_compacts_unused_face_ids() {
        // The last profile edge is on-axis (r == 0 on both ends) and is dropped,
        // so raw ids are 0..=2 while `nf` counts 4 profile edges.
        let mut m = MeshBuilder::new();
        m.add_lathe(
            &[[-20.0, 0.0], [-20.0, 15.0], [20.0, 15.0], [20.0, 0.0]],
            32,
            false,
        );
        let body = m.finish(BodyDefId(0), 10_000, None);
        assert_eq!(body.face_count(), 3);
        assert_eq!(body.edge_groups().len(), 2);
        assert_eq!(body.vertex_anchors().len(), 2);
    }

    #[test]
    fn composite_lathe_keeps_both_parts_on_one_builder() {
        let mut m = MeshBuilder::new();
        m.add_lathe(
            &[[-20.0, 0.0], [-20.0, 5.0], [0.0, 5.0], [0.0, 0.0]],
            20,
            false,
        )
        .add_lathe(&[[0.0, 0.0], [0.0, 9.0], [7.0, 9.0], [7.0, 0.0]], 6, true);
        let body = m.finish(BodyDefId(0), 10_000, None);
        assert_eq!(body.face_count(), 6);
        assert_eq!(body.triangle_count(), 104);
        assert!(signed_volume(body.positions(), body.indices()) > 0.0);
    }

    #[test]
    fn cylinder_volume_matches_the_analytic_prism() {
        let (n, r, h) = (32u32, 15.0f64, 40.0f64);
        let mut m = MeshBuilder::new();
        m.add_lathe(
            &[[-20.0, 0.0], [-20.0, 15.0], [20.0, 15.0], [20.0, 0.0]],
            n,
            false,
        );
        let body = m.finish(BodyDefId(0), 10_000, None);
        let analytic = f64::from(n) / 2.0 * r * r * (TAU / f64::from(n)).sin() * h;
        let measured = signed_volume(body.positions(), body.indices());
        assert!(
            (measured - analytic).abs() <= analytic * 1e-5,
            "measured {measured} vs analytic {analytic}"
        );
    }

    #[test]
    fn every_triangle_normal_agrees_with_its_vertex_normals() {
        for (name, build) in [
            ("lathe flat", 0),
            ("sphere", 1),
            ("sheet", 2),
            ("box", 3),
            ("composite", 4),
        ] {
            let mut m = MeshBuilder::new();
            match build {
                0 => {
                    m.add_lathe(
                        &[[-12.0, 45.0], [12.0, 45.0], [12.0, 52.0], [-12.0, 52.0]],
                        56,
                        true,
                    );
                }
                1 => {
                    m.add_sphere(6.3, 20);
                }
                2 => {
                    m.add_arc_sheet(124.0, 192.0, 72.0, -PI / 6.0, PI * 7.0 / 6.0, 40);
                }
                3 => {
                    m.add_box([0.0, 0.0, 0.0], [40.0, 6.0, 5.0]);
                }
                _ => {
                    m.add_lathe(
                        &[[-8.0, 0.0], [-8.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                        24,
                        false,
                    )
                    .add_lathe(
                        &[[0.0, 0.0], [0.0, 15.0], [11.0, 15.0], [11.0, 0.0]],
                        6,
                        true,
                    );
                }
            }
            let body = m.finish(BodyDefId(0), 10_000, None);
            let p = body.positions();
            let n = body.normals();
            for t in body.indices().chunks_exact(3) {
                let a = p[t[0] as usize].map(f64::from);
                let b = p[t[1] as usize].map(f64::from);
                let c = p[t[2] as usize].map(f64::from);
                let g = cross(sub(b, a), sub(c, a));
                let gl = len(g);
                assert!(gl > 0.0, "{name}: degenerate triangle survived");
                for k in t {
                    let vn = n[*k as usize].map(f64::from);
                    let cos = dot(g, vn) / (gl * len(vn));
                    assert!(cos > 0.97, "{name}: normal disagrees (cos {cos})");
                }
            }
        }
    }

    #[test]
    fn anchors_are_deduplicated_in_first_occurrence_order() {
        let mut m = MeshBuilder::new();
        m.add_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        let body = m.finish(BodyDefId(0), 10_000, None);
        let anchors = body.vertex_anchors();
        assert_eq!(anchors.len(), 8);
        assert_eq!(anchors[0].position, [-1.0, -1.0, -1.0]);
        assert_eq!(anchors[0].step_vertex_entity_id, StepEntityId(13_000));
        for (i, a) in anchors.iter().enumerate() {
            assert_eq!(a.step_vertex_entity_id, StepEntityId(13_000 + i as u64));
            // No negative zero survives canonicalisation.
            assert!(
                a.position
                    .iter()
                    .all(|v| v.to_bits() != (-0.0f32).to_bits())
            );
        }
    }
}
