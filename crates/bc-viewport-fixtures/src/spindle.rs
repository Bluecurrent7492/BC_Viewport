// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `SpindleUnit_A`: the prototype's dual-revision assembly (rev B ↔ rev C).
//!
//! Both fixtures are generated from the same prototype tables: the dual
//! revision keeps all 59 parts and 21 meshes, rev C keeps the 56 `Both`/`New`
//! parts and the 18 meshes they use. `BodyDefId`s are dense pool indices
//! (`== MESH` order for the dual revision), while body/face/edge/vertex STEP
//! ids always keep the prototype block `(k + 1) * 10_000` of their mesh, so a
//! densified rev-C pool keeps every STEP id it shares with rev B.

use crate::prototype::{self, MESH, MESH_COUNT, NodeSpec, PartSpec, TREE};
use bc_viewport_core::scene::{
    BodyMeshData, EbomMeta, ImportAudit, InstanceRecord, SceneDesc, TreeNode,
};
use bc_viewport_types::{
    BodyDefId, InstanceId, NodeId, NodeKind, PublishCompleteness, RevisionTag,
};
use glam::Mat4;

/// STEP id of the first assembly-tree node.
const NODE_STEP_BASE: u64 = 900_000;

/// A generated fixture: the validated scene plus its naming tables.
pub struct Fixture {
    pub scene: SceneDesc,
    /// Prototype mesh name of each body definition (pool order).
    pub mesh_names: Vec<&'static str>,
    /// Prototype part id of each occurrence (`InstanceId - 1`).
    pub part_keys: Vec<&'static str>,
}

/// Dual revision: rev B (`Both` + `Old`) and rev C (`Both` + `New`) in one
/// scene, 59 occurrences over 21 body definitions.
pub fn spindle_unit_a_dual_revisions() -> Fixture {
    assemble(RevisionFilter::Dual)
}

/// Rev C only: 56 occurrences over 18 body definitions, no `Vent_Plug_M30`.
pub fn spindle_unit_a_rev_c() -> Fixture {
    assemble(RevisionFilter::RevC)
}

/// Which parts a fixture keeps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RevisionFilter {
    Dual,
    RevC,
}

impl RevisionFilter {
    fn keep(self, part: &PartSpec) -> bool {
        match self {
            Self::Dual => true,
            Self::RevC => part.rev != RevisionTag::Old,
        }
    }
}

/// Prototype `MESH` indices used by rev C, ascending (= dense rev-C body ids).
pub fn rev_c_mesh_indices() -> Vec<usize> {
    let parts = prototype::parts();
    (0..MESH_COUNT)
        .filter(|k| {
            parts
                .iter()
                .any(|p| p.mesh == *k && RevisionFilter::RevC.keep(p))
        })
        .collect()
}

fn assemble(filter: RevisionFilter) -> Fixture {
    let parts = prototype::parts();

    // Body pool: one body per kept mesh, dense in prototype `MESH` order.
    let mesh_indices: Vec<usize> = (0..MESH_COUNT)
        .filter(|k| parts.iter().any(|p| p.mesh == *k && filter.keep(p)))
        .collect();
    let mut pool_slot = [usize::MAX; MESH_COUNT];
    for (slot, k) in mesh_indices.iter().enumerate() {
        pool_slot[*k] = slot;
    }
    let bodies: Vec<BodyMeshData> = mesh_indices
        .iter()
        .enumerate()
        .map(|(slot, k)| prototype::body_at(slot as u32, *k))
        .collect();

    // Tree: the dual prototype `TREE`, preorder, with unkept nodes skipped.
    let (nodes, part_nodes) = build_tree(&parts, filter);

    // Occurrences: prototype `P(...)` order, dense 1-based ids.
    let mut instances = Vec::new();
    let mut part_keys = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if !filter.keep(part) {
            continue;
        }
        let instance_id = InstanceId::from_index(instances.len()).expect("instance count fits u32");
        let world = Mat4::from_cols_array(&part.base.to_cols_array().map(|v| v as f32));
        instances.push(InstanceRecord {
            instance_id,
            node_id: part_nodes[i],
            body_def_id: BodyDefId(pool_slot[part.mesh] as u32),
            world,
            is_mirrored: world.determinant() < 0.0,
            rev_tag: part.rev,
            diff_tag: part.diff,
            explode_axis: part.explode,
        });
        part_keys.push(part.key);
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
        audit: ImportAudit::complete(mesh_indices.len() as u32, total_faces),
    };
    Fixture {
        scene,
        mesh_names: mesh_indices.iter().map(|k| MESH[*k].name).collect(),
        part_keys,
    }
}

/// Walks the prototype `TREE` in preorder. Returns the dense tree and, per
/// prototype part index, the `NodeId` of the listing leaf.
fn build_tree(parts: &[PartSpec], filter: RevisionFilter) -> (Vec<TreeNode>, Vec<NodeId>) {
    let mut walker = TreeWalker {
        nodes: Vec::new(),
        part_nodes: vec![NodeId::NONE; parts.len()],
        parts,
        filter,
        dual_cursor: 0,
    };
    walker.emit(&TREE, NodeId::NONE, true);
    (walker.nodes, walker.part_nodes)
}

struct TreeWalker<'a> {
    nodes: Vec<TreeNode>,
    part_nodes: Vec<NodeId>,
    parts: &'a [PartSpec],
    filter: RevisionFilter,
    /// Preorder position in the *dual* tree (fixes node STEP ids).
    dual_cursor: u64,
}

impl TreeWalker<'_> {
    /// Emits `spec` and its subtree in preorder. `dual_cursor` advances for
    /// every dual-tree node, kept or not, so rev C keeps the dual STEP ids.
    fn emit(&mut self, spec: &'static NodeSpec, parent: NodeId, kept: bool) {
        let step = NODE_STEP_BASE + self.dual_cursor;
        self.dual_cursor += 1;
        let mut child_parent = parent;
        if kept {
            let node_id = NodeId::from_index(self.nodes.len()).expect("node count fits u32");
            let (name, kind) = match spec {
                NodeSpec::Asm(name, _) => (*name, NodeKind::Asm),
                NodeSpec::Leaf(name, _) => (*name, prototype::leaf_kind(name)),
            };
            self.nodes.push(TreeNode {
                node_id,
                parent,
                step_entity_id: bc_viewport_types::StepEntityId(step),
                kind,
                name: name.to_owned(),
            });
            if let NodeSpec::Leaf(_, keys) = spec {
                let mut seen = 0usize;
                for key in keys.iter() {
                    let index = self
                        .parts
                        .iter()
                        .position(|p| p.key == *key)
                        .expect("tree references a known prototype part");
                    if self.filter.keep(&self.parts[index]) {
                        self.part_nodes[index] = node_id;
                        seen += 1;
                    }
                }
                debug_assert!(seen > 0);
            }
            child_parent = node_id;
        }
        if let NodeSpec::Asm(_, children) = spec {
            for child in children.iter() {
                self.emit(child, child_parent, kept && self.keeps(child));
            }
        }
    }

    /// Whether the subtree under `spec` keeps at least one part.
    fn keeps(&self, spec: &'static NodeSpec) -> bool {
        match spec {
            NodeSpec::Asm(_, children) => children.iter().any(|c| self.keeps(c)),
            NodeSpec::Leaf(_, keys) => keys.iter().any(|key| {
                self.parts
                    .iter()
                    .find(|p| p.key == *key)
                    .is_some_and(|p| self.filter.keep(p))
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_core::scene::{RevisionView, SceneStore};
    use bc_viewport_types::StepEntityId;

    fn node_id_of(scene: &SceneDesc, name: &str) -> NodeId {
        scene
            .ebom
            .nodes
            .iter()
            .find(|n| n.name == name)
            .unwrap_or_else(|| panic!("no node named {name}"))
            .node_id
    }

    #[test]
    fn dual_revision_has_59_occurrences_and_21_bodies() {
        let f = spindle_unit_a_dual_revisions();
        assert_eq!(f.scene.bodies.len(), 21);
        assert_eq!(f.scene.ebom.instances.len(), 59);
        assert_eq!(f.part_keys.len(), 59);
        assert_eq!(f.mesh_names.len(), 21);
        assert_eq!(f.mesh_names[0], "Housing");
        assert_eq!(f.mesh_names[20], "Belt_Guard");
        assert_eq!(f.part_keys[0], "housing");
        assert_eq!(f.part_keys[58], "plug");
        for (k, body) in f.scene.bodies.iter().enumerate() {
            assert_eq!(body.body_def_id(), BodyDefId(k as u32));
            assert_eq!(body.step_entity_id(), StepEntityId((k as u64 + 1) * 10_000));
        }
        assert!(f.scene.validate().is_ok());
    }

    #[test]
    fn dual_revision_views_split_into_rev_b_and_rev_c() {
        let mut store = SceneStore::new();
        store.load(spindle_unit_a_dual_revisions().scene).unwrap();
        let old = store.instances_in_view(RevisionView::Old);
        let new = store.instances_in_view(RevisionView::New);
        assert_eq!(old.len(), 52);
        assert_eq!(new.len(), 56);
        let f = spindle_unit_a_dual_revisions();
        let old_keys: Vec<&str> = old
            .iter()
            .map(|i| f.part_keys[i.index().unwrap()])
            .collect();
        for key in ["coverF_old", "plate_old", "plug"] {
            assert!(old_keys.contains(&key), "{key} must be visible in rev B");
        }
        let new_keys: Vec<&str> = new
            .iter()
            .map(|i| f.part_keys[i.index().unwrap()])
            .collect();
        for key in ["coverF", "plate", "guard", "bf1"] {
            assert!(new_keys.contains(&key), "{key} must be visible in rev C");
        }
        for key in ["coverF_old", "plate_old", "plug"] {
            assert!(!new_keys.contains(&key), "{key} must be hidden in rev C");
        }
        assert_eq!(store.bodies_in_view(RevisionView::New).len(), 18);
        // Rev B also uses 18 bodies: it swaps `coverF`→`coverFold` and
        // `plate`→`plateOld` and adds `plug`, but drops the rev-C `guard`.
        assert_eq!(store.bodies_in_view(RevisionView::Old).len(), 18);
    }

    #[test]
    fn dual_tree_is_the_prototype_tree_in_preorder() {
        let f = spindle_unit_a_dual_revisions();
        let nodes = &f.scene.ebom.nodes;
        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names[0], "SpindleUnit_A");
        assert_eq!(names[1], "Housing_Assy");
        assert_eq!(names[2], "Housing");
        assert_eq!(&names[5..8], ["Oil_Seal", "Vent_Plug_M30", "Shaft_Assy"]);
        assert_eq!(names[nodes.len() - 1], "Belt_Guard");
        for (i, n) in nodes.iter().enumerate() {
            assert_eq!(n.node_id, NodeId(i as u32 + 1));
            assert_eq!(n.step_entity_id, StepEntityId(900_000 + i as u64));
            let has_children = nodes.iter().any(|c| c.parent == n.node_id);
            assert_eq!(n.kind == NodeKind::Asm, has_children, "{}", n.name);
        }
        assert_eq!(nodes[0].parent, NodeId::NONE);
        // The two revision-paired leaves carry both revisions' occurrences.
        let front_cover = node_id_of(&f.scene, "Front_Cover");
        let on_front_cover: Vec<&str> = f
            .scene
            .ebom
            .instances
            .iter()
            .filter(|r| r.node_id == front_cover)
            .map(|r| f.part_keys[r.instance_id.index().unwrap()])
            .collect();
        assert_eq!(on_front_cover, vec!["coverF", "coverF_old"]);
        let base_plate = node_id_of(&f.scene, "Base_Plate");
        let on_base_plate: Vec<&str> = f
            .scene
            .ebom
            .instances
            .iter()
            .filter(|r| r.node_id == base_plate)
            .map(|r| f.part_keys[r.instance_id.index().unwrap()])
            .collect();
        assert_eq!(on_base_plate, vec!["plate", "plate_old"]);
        // Belt_Guard is the single open sheet.
        let guard = node_id_of(&f.scene, "Belt_Guard");
        assert_eq!(
            f.scene.ebom.nodes[guard.index().unwrap()].kind,
            NodeKind::OpenSheet
        );
    }

    #[test]
    fn rev_c_has_56_occurrences_over_18_bodies() {
        let f = spindle_unit_a_rev_c();
        assert_eq!(f.scene.ebom.instances.len(), 56);
        assert_eq!(f.scene.bodies.len(), 18);
        assert_eq!(f.mesh_names.len(), 18);
        assert_eq!(f.part_keys.len(), 56);
        assert!(!f.part_keys.contains(&"plug"));
        assert!(!f.part_keys.contains(&"coverF_old"));
        assert!(!f.part_keys.contains(&"plate_old"));
        assert!(f.scene.ebom.nodes.iter().all(|n| n.name != "Vent_Plug_M30"));
        assert!(f.scene.validate().is_ok());

        // Rev-C body ids are dense while STEP body ids keep the prototype block.
        let expected: Vec<StepEntityId> = rev_c_mesh_indices()
            .iter()
            .map(|k| StepEntityId((*k as u64 + 1) * 10_000))
            .collect();
        let actual: Vec<StepEntityId> = f.scene.bodies.iter().map(|b| b.step_entity_id()).collect();
        assert_eq!(actual, expected);
        for (slot, body) in f.scene.bodies.iter().enumerate() {
            assert_eq!(body.body_def_id(), BodyDefId(slot as u32));
        }
        assert_eq!(f.mesh_names[0], "Housing");
        assert_eq!(f.mesh_names[17], "Belt_Guard");
        assert!(
            f.scene
                .bodies
                .iter()
                .all(|b| b.step_entity_id() != StepEntityId(30_000)),
            "coverFold is unused by rev C"
        );
    }

    #[test]
    fn rev_c_tree_keeps_the_dual_node_step_ids() {
        let dual = spindle_unit_a_dual_revisions();
        let rev_c = spindle_unit_a_rev_c();
        // Key tree nodes by (name, nth occurrence of that name): `Outer_Ring`
        // and `Inner_Ring` appear once per bearing.
        fn keyed(nodes: &[TreeNode]) -> Vec<(String, StepEntityId)> {
            let mut seen: Vec<(String, usize)> = Vec::new();
            nodes
                .iter()
                .map(|n| {
                    let count = match seen.iter_mut().find(|(name, _)| *name == n.name) {
                        Some((_, c)) => {
                            *c += 1;
                            *c
                        }
                        None => {
                            seen.push((n.name.clone(), 1));
                            1
                        }
                    };
                    (format!("{}#{count}", n.name), n.step_entity_id)
                })
                .collect()
        }
        let dual_ids = keyed(&dual.scene.ebom.nodes);
        for (i, (key, step)) in keyed(&rev_c.scene.ebom.nodes).into_iter().enumerate() {
            let node = &rev_c.scene.ebom.nodes[i];
            assert_eq!(node.node_id, NodeId(i as u32 + 1));
            let want = dual_ids
                .iter()
                .find(|(k, _)| *k == key)
                .unwrap_or_else(|| panic!("{key} has no dual counterpart"))
                .1;
            assert_eq!(step, want, "{key}");
        }
        let housing = node_id_of(&rev_c.scene, "Housing_Assy");
        assert_eq!(
            rev_c.scene.ebom.nodes[housing.index().unwrap()].kind,
            NodeKind::Asm
        );
        // Belt_Guard stays the open sheet, its neighbour is the remaining leaf.
        let guard = node_id_of(&rev_c.scene, "Belt_Guard");
        assert_eq!(
            rev_c.scene.ebom.nodes[guard.index().unwrap()].kind,
            NodeKind::OpenSheet
        );
        let guard_body = rev_c
            .scene
            .ebom
            .instances
            .iter()
            .find(|r| r.node_id == guard)
            .map(|r| r.body_def_id)
            .unwrap();
        assert!(!rev_c.scene.bodies[guard_body.0 as usize].is_closed_solid());
    }

    #[test]
    fn both_fixtures_pass_the_load_gate() {
        for scene in [
            spindle_unit_a_dual_revisions().scene,
            spindle_unit_a_rev_c().scene,
        ] {
            let mut store = SceneStore::new();
            store.load(scene.clone()).unwrap();
            assert_eq!(store.bodies().len(), scene.bodies.len());
            // Face bijection holds for every body.
            for body in store.bodies() {
                for f in 0..body.face_count() as u32 {
                    let step = body
                        .step_face_id(bc_viewport_types::LocalFaceId(f))
                        .unwrap();
                    assert_eq!(
                        body.local_face_of(step),
                        Some(bc_viewport_types::LocalFaceId(f))
                    );
                }
            }
        }
    }

    #[test]
    fn spindle_is_reproducible() {
        let a = spindle_unit_a_dual_revisions().scene;
        let b = spindle_unit_a_dual_revisions().scene;
        assert_eq!(a, b);
        let c = spindle_unit_a_rev_c().scene;
        assert_eq!(c, spindle_unit_a_rev_c().scene);
    }

    #[test]
    fn instances_are_rigid_and_not_mirrored() {
        let f = spindle_unit_a_dual_revisions();
        for r in &f.scene.ebom.instances {
            assert!(!r.is_mirrored);
            assert!((r.world.determinant() - 1.0).abs() < 1e-6);
        }
    }
}
