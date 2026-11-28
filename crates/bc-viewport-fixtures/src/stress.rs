// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `Stress_1200`: 1,200 occurrences of the 18 rev-C body definitions on a
//! 12 × 10 × 10 grid (x fastest, 400 mm pitch). One body per grid-independent
//! leaf, so the scene exercises many instances per body definition plus a wide
//! world AABB.

use crate::spindle::{Fixture, spindle_unit_a_rev_c};
use bc_viewport_core::scene::{EbomMeta, ImportAudit, InstanceRecord, SceneDesc, TreeNode};
use bc_viewport_types::{
    BodyDefId, DiffTag, InstanceId, NodeId, NodeKind, PublishCompleteness, RevisionTag,
    StepEntityId,
};
use glam::{Mat4, Vec3};

/// Number of occurrences in the stress assembly.
pub const STRESS_INSTANCES: usize = 1_200;
/// Grid dimensions; `x` varies fastest.
pub const STRESS_GRID: [usize; 3] = [12, 10, 10];
/// Grid pitch in millimetres.
pub const STRESS_PITCH: f32 = 400.0;

const NODE_STEP_BASE: u64 = 920_000;

/// Builds the stress fixture: the rev-C bodies and tree, plus the grid.
pub fn stress_assembly_1200() -> Fixture {
    let base = spindle_unit_a_rev_c();
    let bodies = base.scene.bodies;
    let body_count = bodies.len();
    assert_eq!(
        body_count, 18,
        "the stress fixture uses the 18 rev-C bodies"
    );

    let mut nodes = vec![TreeNode {
        node_id: NodeId(1),
        parent: NodeId::NONE,
        step_entity_id: StepEntityId(NODE_STEP_BASE),
        kind: NodeKind::Asm,
        name: "Stress_1200".to_owned(),
    }];
    for (i, body) in bodies.iter().enumerate() {
        nodes.push(TreeNode {
            node_id: NodeId(i as u32 + 2),
            parent: NodeId(1),
            step_entity_id: StepEntityId(NODE_STEP_BASE + i as u64 + 1),
            kind: if body.is_closed_solid() {
                NodeKind::SolidPart
            } else {
                NodeKind::OpenSheet
            },
            name: base.mesh_names[i].to_owned(),
        });
    }

    let mut instances = Vec::with_capacity(STRESS_INSTANCES);
    let mut part_keys = Vec::with_capacity(STRESS_INSTANCES);
    for i in 0..STRESS_INSTANCES {
        let gx = i % STRESS_GRID[0];
        let gy = (i / STRESS_GRID[0]) % STRESS_GRID[1];
        let gz = i / (STRESS_GRID[0] * STRESS_GRID[1]);
        let body = i % body_count;
        instances.push(InstanceRecord {
            instance_id: InstanceId::from_index(i).expect("instance count fits u32"),
            node_id: NodeId(body as u32 + 2),
            body_def_id: BodyDefId(body as u32),
            world: Mat4::from_translation(Vec3::new(
                gx as f32 * STRESS_PITCH,
                gy as f32 * STRESS_PITCH,
                gz as f32 * STRESS_PITCH,
            )),
            is_mirrored: false,
            rev_tag: RevisionTag::Both,
            diff_tag: DiffTag::Unchanged,
            explode_axis: [0.0, 0.0, 0.0],
        });
        part_keys.push(base.mesh_names[body]);
    }

    let total_faces: u32 = bodies.iter().map(|b| b.face_count() as u32).sum();
    let scene = SceneDesc {
        bodies,
        ebom: EbomMeta {
            publish_completeness: PublishCompleteness::Complete,
            unit_scale_to_mm: 1.0,
            nodes,
            instances,
        },
        audit: ImportAudit::complete(body_count as u32, total_faces),
    };
    Fixture {
        scene,
        mesh_names: base.mesh_names,
        part_keys,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_core::scene::{RevisionView, SceneStore};
    use bc_viewport_types::Aabb3;

    #[test]
    fn stress_has_1200_instances_over_18_bodies() {
        let f = stress_assembly_1200();
        assert_eq!(f.scene.ebom.instances.len(), 1_200);
        assert_eq!(f.scene.bodies.len(), 18);
        assert_eq!(f.part_keys.len(), 1_200);
        assert_eq!(f.scene.ebom.nodes.len(), 19);
        assert_eq!(f.scene.ebom.nodes[0].name, "Stress_1200");
        assert_eq!(f.scene.ebom.nodes[0].kind, NodeKind::Asm);
        assert!(f.scene.validate().is_ok());
        let mut store = SceneStore::new();
        store.load(f.scene).unwrap();
        assert_eq!(store.instances_in_view(RevisionView::Overlay).len(), 1_200);
        assert_eq!(store.bodies_in_view(RevisionView::Overlay).len(), 18);
    }

    #[test]
    fn grid_is_x_fastest_and_world_aabb_is_finite() {
        let f = stress_assembly_1200();
        let at = |i: usize| -> (u32, [f32; 3]) {
            let r = &f.scene.ebom.instances[i];
            (r.body_def_id.0, r.world.w_axis.truncate().to_array())
        };
        assert_eq!(at(0), (0, [0.0, 0.0, 0.0]));
        assert_eq!(at(1).1, [400.0, 0.0, 0.0]);
        assert_eq!(at(12).1, [0.0, 400.0, 0.0]);
        assert_eq!(at(120).1, [0.0, 0.0, 400.0]);
        assert_eq!(at(11).1, [4_400.0, 0.0, 0.0]);
        assert_eq!(at(1_199).1, [4_400.0, 3_600.0, 3_600.0]);
        let mut store = SceneStore::new();
        store.load(f.scene).unwrap();
        let b = store.world_aabb(RevisionView::Overlay);
        assert!(b.is_valid());
        assert_ne!(b, Aabb3::EMPTY);
        // Grid spans 11 * 400 mm in x and 9 * 400 mm in y/z.
        assert!(b.max[0] - b.min[0] >= 4_400.0);
        assert!(b.max[1] - b.min[1] >= 3_600.0);
        assert!(b.max[2] - b.min[2] >= 3_600.0);
        assert!(b.min.iter().chain(b.max.iter()).all(|v| v.is_finite()));
    }

    #[test]
    fn every_leaf_kind_matches_its_body() {
        let f = stress_assembly_1200();
        let mut store = SceneStore::new();
        store.load(f.scene.clone()).unwrap();
        for r in &f.scene.ebom.instances {
            let node = store.node(r.node_id).unwrap();
            let closed = store.body(r.body_def_id).unwrap().is_closed_solid();
            assert_eq!(node.kind == NodeKind::SolidPart, closed, "{}", node.name);
        }
        let open = f
            .scene
            .bodies
            .iter()
            .filter(|b| !b.is_closed_solid())
            .count();
        assert_eq!(open, 1);
    }

    #[test]
    fn stress_is_reproducible() {
        let a = stress_assembly_1200().scene;
        let b = stress_assembly_1200().scene;
        assert_eq!(a, b);
    }
}
