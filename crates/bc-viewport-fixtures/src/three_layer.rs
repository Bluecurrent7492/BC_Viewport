// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `Three_Layer_Pick`: three stacked bodies resolved front-to-back by a single
//! −Z ray, plus the picking anchors a hit test must return.
//!
//! | order | body | translation z | ray hit |
//! |---|---|---|---|
//! | 1 (front) | closed box `add_box([0,0,0],[40,40,20])` | +60 | +Z face |
//! | 2 | closed cylinder `add_lathe([[-20,0],[-20,15],[20,15],[20,0]], 32)` | 0 | shell |
//! | 3 (back) | open shell `add_arc_sheet(-25, 25, 30, -3π/4, -π/4, 16)` | −30 | sheet |
//!
//! The ray origin is offset off any triangle seam and off the shared axis, so
//! exactly one triangle per body is hit and the anchors are unambiguous.

use crate::mesh_builder::MeshBuilder;
use bc_viewport_core::scene::{
    BodyMeshData, EbomMeta, ImportAudit, InstanceRecord, SceneDesc, TreeNode,
};
use bc_viewport_types::{
    BodyDefId, DiffTag, InstanceId, LocalEdgeId, LocalFaceId, LocalVertexId, NodeId, NodeKind,
    PublishCompleteness, RevisionTag, StepEntityId,
};
use glam::{Mat4, Vec3};

/// Ray origin (`PickRay.origin`); the offset avoids triangle seams.
pub const PICK_RAY_ORIGIN: [f32; 3] = [1.3, 0.7, 200.0];
/// Ray direction: straight down −Z (`PickRay.dir`).
pub const PICK_RAY_DIRECTION: [f32; 3] = [0.0, 0.0, -1.0];

const BODY_STEP_BASE: u64 = 60_000;
const NODE_STEP_BASE: u64 = 930_000;

/// One picking anchor: a local primitive index resolved to a STEP entity id.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickAnchor {
    pub instance_id: InstanceId,
    pub local: u32,
    pub step_entity_id: StepEntityId,
}

/// Local STEP id of a face on the three-layer bodies.
pub fn face_step(instance: u32, local: u32) -> StepEntityId {
    StepEntityId(BODY_STEP_BASE + u64::from(instance) * 10_000 + 1000 + u64::from(local))
}
/// Local STEP id of an edge group on the three-layer bodies.
pub fn edge_step(instance: u32, local: u32) -> StepEntityId {
    StepEntityId(BODY_STEP_BASE + u64::from(instance) * 10_000 + 2000 + u64::from(local))
}
/// Local STEP id of a vertex anchor on the three-layer bodies.
pub fn vertex_step(instance: u32, local: u32) -> StepEntityId {
    StepEntityId(BODY_STEP_BASE + u64::from(instance) * 10_000 + 3000 + u64::from(local))
}

/// The picking anchors, front-to-back.
///
/// Every anchor names the `InstanceId` it belongs to and the STEP entity id of
/// the primitive that a hit test must report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickAnchors {
    /// Front box (instance 1): the ray enters through the +Z (top) face, which
    /// `addBox` emits as raw face 4 (`[[0,0,1], ...]`). The top edge at
    /// `y = +20` is edge group 9 and its `(20, 20, 10)` end is anchor 7.
    pub box_front: LayerAnchor,
    /// Middle cylinder (instance 2): the ray enters through the curved shell
    /// (raw face 1); edge group 1 is the `x = +20` circle, whose first point
    /// `(20, 15, 0)` is anchor 1.
    pub cylinder: LayerAnchor,
    /// Back sheet (instance 3): the single face, the `x = -25` boundary edge
    /// (group 0) and its first corner `(-25, -21.21, -21.21)` (anchor 0).
    pub sheet: LayerAnchor,
}

impl PickAnchors {
    /// The three layers in front-to-back ray order.
    pub fn front_to_back(&self) -> [LayerAnchor; 3] {
        [self.box_front, self.cylinder, self.sheet]
    }
}

/// Anchors of one layer, with the local index and the STEP id of each
/// primitive kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerAnchor {
    pub instance_id: InstanceId,
    pub face: LocalFaceId,
    pub face_step: StepEntityId,
    pub edge: LocalEdgeId,
    pub edge_step: StepEntityId,
    pub vertex: LocalVertexId,
    pub vertex_step: StepEntityId,
    /// Body-local position of the vertex anchor.
    pub vertex_local: [f32; 3],
    /// World position of the vertex anchor (body-local under the occurrence).
    pub vertex_world: [f32; 3],
}

impl LayerAnchor {
    fn new(
        instance: u32,
        face: u32,
        edge: u32,
        vertex: u32,
        vertex_local: [f32; 3],
        z: f32,
    ) -> Self {
        assert!(instance >= 1, "instance ids are 1-based");
        Self {
            instance_id: InstanceId(instance),
            face: LocalFaceId(face),
            face_step: face_step(instance, face),
            edge: LocalEdgeId(edge),
            edge_step: edge_step(instance, edge),
            vertex: LocalVertexId(vertex),
            vertex_step: vertex_step(instance, vertex),
            vertex_local,
            vertex_world: [vertex_local[0], vertex_local[1], vertex_local[2] + z],
        }
    }
}

/// The scene plus the picking metadata the hit test is verified against.
pub struct PickingScene {
    pub scene: SceneDesc,
    pub anchors: PickAnchors,
    pub mesh_names: Vec<&'static str>,
}

impl PickingScene {
    /// World position of an anchor's vertex, recomputed from the scene.
    pub fn vertex_world(&self, anchor: &LayerAnchor) -> [f32; 3] {
        let i = anchor
            .instance_id
            .index()
            .expect("instance anchors are 1-based");
        let world = self.scene.ebom.instances[i].world;
        world
            .transform_point3(Vec3::from_array(anchor.vertex_local))
            .to_array()
    }
}

/// Builds the three-layer picking scene.
pub fn three_layer_picking_scene() -> PickingScene {
    let mut box_builder = MeshBuilder::new();
    box_builder.add_box([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]);
    let mut cylinder_builder = MeshBuilder::new();
    cylinder_builder.add_lathe(
        &[[-20.0, 0.0], [-20.0, 15.0], [20.0, 15.0], [20.0, 0.0]],
        32,
        false,
    );
    let mut sheet_builder = MeshBuilder::new();
    let pi = core::f64::consts::PI;
    sheet_builder.add_arc_sheet(-25.0, 25.0, 30.0, -3.0 * pi / 4.0, -pi / 4.0, 16);

    let bodies = vec![
        box_builder.finish(
            BodyDefId(0),
            BODY_STEP_BASE + 10_000,
            Some([0.30, 0.44, 0.62]),
        ),
        cylinder_builder.finish(
            BodyDefId(1),
            BODY_STEP_BASE + 20_000,
            Some([0.70, 0.72, 0.76]),
        ),
        sheet_builder.finish(
            BodyDefId(2),
            BODY_STEP_BASE + 30_000,
            Some([0.94, 0.76, 0.18]),
        ),
    ];
    let mesh_names = vec!["Pick_Box", "Pick_Cylinder", "Pick_Sheet"];

    let nodes = vec![
        TreeNode {
            node_id: NodeId(1),
            parent: NodeId::NONE,
            step_entity_id: StepEntityId(NODE_STEP_BASE),
            kind: NodeKind::Asm,
            name: "Three_Layer_Pick".to_owned(),
        },
        TreeNode {
            node_id: NodeId(2),
            parent: NodeId(1),
            step_entity_id: StepEntityId(NODE_STEP_BASE + 1),
            kind: NodeKind::SolidPart,
            name: "Pick_Box".to_owned(),
        },
        TreeNode {
            node_id: NodeId(3),
            parent: NodeId(1),
            step_entity_id: StepEntityId(NODE_STEP_BASE + 2),
            kind: NodeKind::SolidPart,
            name: "Pick_Cylinder".to_owned(),
        },
        TreeNode {
            node_id: NodeId(4),
            parent: NodeId(1),
            step_entity_id: StepEntityId(NODE_STEP_BASE + 3),
            kind: NodeKind::OpenSheet,
            name: "Pick_Sheet".to_owned(),
        },
    ];

    // Front-to-back: instance ids 1, 2, 3.
    let instances = vec![
        instance(1, 2, 0, 60.0),
        instance(2, 3, 1, 0.0),
        instance(3, 4, 2, -30.0),
    ];

    let box_front = LayerAnchor::new(1, 4, 9, 7, [20.0, 20.0, 10.0], 60.0);
    let cylinder = LayerAnchor::new(2, 1, 1, 1, [20.0, 15.0, 0.0], 0.0);
    let sheet = LayerAnchor::new(3, 0, 0, 0, [-25.0, -21.213_203, -21.213_203], -30.0);

    let total_faces: u32 = bodies.iter().map(|b| b.face_count() as u32).sum();
    let scene = SceneDesc {
        bodies,
        ebom: EbomMeta {
            publish_completeness: PublishCompleteness::Complete,
            unit_scale_to_mm: 1.0,
            nodes,
            instances,
        },
        audit: ImportAudit::complete(3, total_faces),
    };
    PickingScene {
        scene,
        anchors: PickAnchors {
            box_front,
            cylinder,
            sheet,
        },
        mesh_names,
    }
}

fn instance(id: u32, node: u32, body: u32, z: f32) -> InstanceRecord {
    InstanceRecord {
        instance_id: InstanceId(id),
        node_id: NodeId(node),
        body_def_id: BodyDefId(body),
        world: Mat4::from_translation(Vec3::new(0.0, 0.0, z)),
        is_mirrored: false,
        rev_tag: RevisionTag::Both,
        diff_tag: DiffTag::Unchanged,
        explode_axis: [0.0, 0.0, 0.0],
    }
}

/// Ray–triangle intersection over every body occurrence, sorted by distance.
/// Möller–Trumbore, independent of the mesh builder.
pub fn ray_hits(scene: &SceneDesc, origin: [f32; 3], direction: [f32; 3]) -> Vec<RayHit> {
    let o = Vec3::from_array(origin).as_dvec3();
    let d = Vec3::from_array(direction).as_dvec3();
    let mut hits = Vec::new();
    for record in &scene.ebom.instances {
        let body: &BodyMeshData = &scene.bodies[record.body_def_id.0 as usize];
        let m = record.world.as_dmat4();
        let p = body.positions();
        for (tri, ix) in body.indices().chunks_exact(3).enumerate() {
            let a = m.transform_point3(Vec3::from_array(p[ix[0] as usize]).as_dvec3());
            let b = m.transform_point3(Vec3::from_array(p[ix[1] as usize]).as_dvec3());
            let c = m.transform_point3(Vec3::from_array(p[ix[2] as usize]).as_dvec3());
            let (e1, e2) = (b - a, c - a);
            let pv = d.cross(e2);
            let det = e1.dot(pv);
            if det.abs() < 1e-12 {
                continue;
            }
            let inv = 1.0 / det;
            let tv = o - a;
            let u = tv.dot(pv) * inv;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qv = tv.cross(e1);
            let v = d.dot(qv) * inv;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = e2.dot(qv) * inv;
            if t <= 0.0 {
                continue;
            }
            hits.push(RayHit {
                t,
                instance_id: record.instance_id,
                local_face_id: LocalFaceId(body.tri_local_face_ids()[tri]),
            });
        }
    }
    hits.sort_by(|a, b| a.t.partial_cmp(&b.t).expect("finite ray parameters"));
    hits
}

/// One ray–triangle hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Ray parameter along the (unit) direction.
    pub t: f64,
    pub instance_id: InstanceId,
    pub local_face_id: LocalFaceId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_core::scene::{RevisionView, SceneStore};

    #[test]
    fn scene_loads_and_bodies_match_their_node_kinds() {
        let p = three_layer_picking_scene();
        assert!(p.scene.validate().is_ok());
        let mut store = SceneStore::new();
        store.load(p.scene.clone()).unwrap();
        assert_eq!(store.bodies().len(), 3);
        assert_eq!(store.instances().len(), 3);
        assert_eq!(store.instances_in_view(RevisionView::Overlay).len(), 3);
        assert!(store.bodies()[0].is_closed_solid());
        assert!(store.bodies()[1].is_closed_solid());
        assert!(!store.bodies()[2].is_closed_solid());
        assert_eq!(store.node(NodeId(4)).unwrap().kind, NodeKind::OpenSheet);
    }

    #[test]
    fn box_cylinder_and_sheet_geometry() {
        let p = three_layer_picking_scene();
        let b = &p.scene.bodies;
        assert_eq!(b[0].triangle_count(), 12);
        assert_eq!(b[0].face_count(), 6);
        assert_eq!(b[0].edge_groups().len(), 12);
        assert_eq!(b[0].vertex_anchors().len(), 8);
        assert_eq!(b[0].aabb().min, [-20.0, -20.0, -10.0]);
        assert_eq!(b[0].aabb().max, [20.0, 20.0, 10.0]);
        // Cylinder: 2 cap rings + shell; the side face of the profile is raw
        // face 1, its two circles are edge groups 0 and 1.
        assert_eq!(b[1].face_count(), 3);
        assert_eq!(b[1].edge_groups().len(), 2);
        assert_eq!(b[1].vertex_anchors().len(), 2);
        assert_eq!(b[1].edge_groups()[1].seg_count, 32);
        let seg = b[1].edge_segments()[b[1].edge_groups()[1].seg_start as usize];
        assert!((seg[0][0] - 20.0).abs() < 1e-6);
        assert!((seg[0][1] - 15.0).abs() < 1e-6);
        assert!(seg[0][2].abs() < 1e-6);
        // Sheet: one face, four edge groups.
        assert_eq!(b[2].face_count(), 1);
        assert_eq!(b[2].edge_groups().len(), 4);
        assert_eq!(b[2].vertex_anchors().len(), 4);
        assert!((b[2].aabb().max[2] + 21.213_203).abs() < 1e-4);
    }

    #[test]
    fn ray_hits_the_three_layers_front_to_back() {
        let p = three_layer_picking_scene();
        let hits = ray_hits(&p.scene, PICK_RAY_ORIGIN, PICK_RAY_DIRECTION);
        assert_eq!(
            hits.len(),
            5,
            "two faces each on box and cylinder, one on the sheet"
        );
        let order: Vec<InstanceId> = hits.iter().map(|h| h.instance_id).collect();
        assert_eq!(
            order,
            vec![
                InstanceId(1),
                InstanceId(1),
                InstanceId(2),
                InstanceId(2),
                InstanceId(3)
            ]
        );
        assert!((hits[0].t - 130.0).abs() < 1e-3, "box top at z=70");
        assert!(
            (hits[2].t - 185.068_94).abs() < 1e-2,
            "cylinder shell at x=1.3"
        );
        assert!((hits[4].t - 259.965_6).abs() < 1e-2, "sheet at z=-30");
        // The first hit of each layer is the documented anchor face.
        let firsts = [hits[0], hits[2], hits[4]];
        for (hit, anchor) in firsts.into_iter().zip(p.anchors.front_to_back()) {
            assert_eq!(hit.instance_id, anchor.instance_id);
            assert_eq!(hit.local_face_id, anchor.face);
            let body = &p.scene.bodies[p.scene.ebom.instances[anchor.instance_id.index().unwrap()]
                .body_def_id
                .0 as usize];
            assert_eq!(body.step_face_id(anchor.face), Some(anchor.face_step));
        }
    }

    #[test]
    fn edge_and_vertex_anchors_match_geometry() {
        let p = three_layer_picking_scene();
        let mut store = SceneStore::new();
        store.load(p.scene.clone()).unwrap();
        for layer in p.anchors.front_to_back() {
            let record = store.instance(layer.instance_id).unwrap();
            let body = store.body(record.body_def_id).unwrap();
            assert_eq!(body.step_face_id(layer.face), Some(layer.face_step));
            assert_eq!(
                body.local_face_of(layer.face_step),
                Some(layer.face),
                "face bijection must round-trip"
            );
            assert_eq!(
                body.edge_groups()[layer.edge.0 as usize].step_edge_entity_id,
                layer.edge_step
            );
            let anchor = body.vertex_anchors()[layer.vertex.0 as usize];
            assert_eq!(anchor.step_vertex_entity_id, layer.vertex_step);
            assert_eq!(anchor.position, layer.vertex_local);
            // The world position is the body-local anchor under the occurrence.
            let world = p.vertex_world(&layer);
            let expect = record
                .world
                .transform_point3(Vec3::from_array(layer.vertex_local))
                .to_array();
            assert_eq!(world, expect);
            assert_eq!(
                layer.vertex_world, world,
                "the anchor carries its world position"
            );
        }
        // Box: edge group 9 is the top +y edge, both ends on the top face.
        let box_body = &p.scene.bodies[0];
        let g = box_body.edge_groups()[p.anchors.box_front.edge.0 as usize];
        let segs =
            &box_body.edge_segments()[g.seg_start as usize..(g.seg_start + g.seg_count) as usize];
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0][0], [-20.0, 20.0, 10.0]);
        assert_eq!(segs[0][1], p.anchors.box_front.vertex_local);
        // Both endpoints are anchors: corner `(-20,20,10)` is anchor 5, the
        // documented corner `(20,20,10)` is anchor 7.
        assert_eq!(segs[0][0], box_body.vertex_anchors()[5].position);
        assert_eq!(segs[0][1], box_body.vertex_anchors()[7].position);
        // Cylinder: edge group 1 segments all sit on x = +20, r = 15.
        let cyl = &p.scene.bodies[1];
        let g = cyl.edge_groups()[p.anchors.cylinder.edge.0 as usize];
        for s in &cyl.edge_segments()[g.seg_start as usize..(g.seg_start + g.seg_count) as usize] {
            for q in s {
                assert!((q[0] - 20.0).abs() < 1e-6);
                assert!((q[1].hypot(q[2]) - 15.0).abs() < 1e-5);
            }
        }
        assert_eq!(
            cyl.vertex_anchors()[p.anchors.cylinder.vertex.0 as usize].position,
            [20.0, 15.0, 0.0]
        );
        // Sheet: the anchor is the first corner of edge group 0.
        let sheet = &p.scene.bodies[2];
        let g = sheet.edge_groups()[p.anchors.sheet.edge.0 as usize];
        let first = sheet.edge_segments()[g.seg_start as usize][0];
        assert_eq!(first, p.anchors.sheet.vertex_local);
    }

    #[test]
    fn anchors_are_ordered_front_to_back() {
        let p = three_layer_picking_scene();
        let ids: Vec<u32> = p
            .anchors
            .front_to_back()
            .iter()
            .map(|a| a.instance_id.0)
            .collect();
        assert_eq!(ids, vec![1, 2, 3]);
        // Each layer's z is the documented one.
        let z: Vec<f32> = (1..=3)
            .map(|i| p.scene.ebom.instances[i - 1].world.w_axis.z)
            .collect();
        assert_eq!(z, vec![60.0, 0.0, -30.0]);
    }

    #[test]
    fn world_vertex_positions_are_on_the_layers() {
        let p = three_layer_picking_scene();
        let box_world = p.vertex_world(&p.anchors.box_front);
        assert_eq!(box_world, [20.0, 20.0, 70.0]);
        let cyl = p.vertex_world(&p.anchors.cylinder);
        assert_eq!(cyl, [20.0, 15.0, 0.0]);
        let sheet = p.vertex_world(&p.anchors.sheet);
        assert!((sheet[2] + 30.0 - (-21.213_203)).abs() < 1e-3);
    }
}
