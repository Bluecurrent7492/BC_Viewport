// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Assembly tree nodes and occurrence (instance) records.

use super::error::SceneError;
use super::mesh::BodyMeshData;
use bc_viewport_types::{
    BodyDefId, DiffTag, InstanceId, NodeId, NodeKind, RevisionTag, StepEntityId,
};
use glam::Mat4;
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq)]
pub struct TreeNode {
    pub node_id: NodeId,
    /// `NodeId::NONE` for the root.
    pub parent: NodeId,
    pub step_entity_id: StepEntityId,
    pub kind: NodeKind,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InstanceRecord {
    pub instance_id: InstanceId,
    pub node_id: NodeId,
    pub body_def_id: BodyDefId,
    /// Column-major world transform (RH, millimetres).
    pub world: Mat4,
    pub is_mirrored: bool,
    pub rev_tag: RevisionTag,
    pub diff_tag: DiffTag,
    pub explode_axis: [f32; 3],
}

/// Tree invariants: dense 1-based ids in order, a single `Asm` root, every
/// other node's parent is an earlier `Asm` node (acyclic by construction),
/// valid and unique STEP ids.
pub fn validate_tree(nodes: &[TreeNode]) -> Result<(), SceneError> {
    let err = |i: usize, reason| SceneError::Tree {
        node: i as u64 + 1,
        reason,
    };
    if nodes.is_empty() {
        return Err(SceneError::Tree {
            node: 0,
            reason: "tree is empty",
        });
    }
    if u32::try_from(nodes.len()).is_err() {
        return Err(err(nodes.len(), "too many nodes"));
    }
    let mut seen = HashSet::new();
    for (i, n) in nodes.iter().enumerate() {
        if n.node_id.index() != Some(i) {
            return Err(err(i, "node_id must be dense and 1-based"));
        }
        if !n.step_entity_id.is_valid() {
            return Err(err(i, "invalid STEP entity id"));
        }
        if !seen.insert(n.step_entity_id) {
            return Err(err(i, "duplicate STEP entity id"));
        }
        if i == 0 {
            if n.parent != NodeId::NONE || n.kind != NodeKind::Asm {
                return Err(err(i, "root must be an Asm node without parent"));
            }
            continue;
        }
        match n.parent.index() {
            Some(p) if p < i => {
                if nodes[p].kind != NodeKind::Asm {
                    return Err(err(i, "parent must be an Asm node"));
                }
            }
            _ => return Err(err(i, "parent must be an earlier node")),
        }
    }
    Ok(())
}

/// Occurrence invariants that do not need the mesh pool, plus mesh-pool cross
/// checks when `bodies` is supplied.
pub fn validate_instances(
    instances: &[InstanceRecord],
    nodes: &[TreeNode],
    bodies: Option<&[BodyMeshData]>,
) -> Result<(), SceneError> {
    if u32::try_from(instances.len()).is_err() {
        return Err(SceneError::Instance {
            instance: instances.len() as u64,
            reason: "too many instances",
        });
    }
    for (i, r) in instances.iter().enumerate() {
        let err = |reason| SceneError::Instance {
            instance: i as u64 + 1,
            reason,
        };
        if r.instance_id.index() != Some(i) {
            return Err(err("instance_id must be dense and 1-based"));
        }
        let node = r
            .node_id
            .index()
            .and_then(|n| nodes.get(n))
            .ok_or_else(|| err("unknown node"))?;
        if !matches!(node.kind, NodeKind::SolidPart | NodeKind::OpenSheet) {
            return Err(err("occurrence node must be SolidPart or OpenSheet"));
        }
        let m = r.world.to_cols_array();
        if !m.iter().all(|v| v.is_finite()) {
            return Err(err("world matrix is not finite"));
        }
        if [m[3], m[7], m[11], m[15]] != [0.0, 0.0, 0.0, 1.0] {
            return Err(err("world matrix is not affine"));
        }
        let det = r.world.determinant();
        if !det.is_finite() || det == 0.0 {
            return Err(err("world matrix is singular"));
        }
        if r.is_mirrored != (det < 0.0) {
            return Err(err("is_mirrored disagrees with determinant sign"));
        }
        if !r.explode_axis.iter().all(|v| v.is_finite()) {
            return Err(err("explode_axis is not finite"));
        }
        if let Some(bodies) = bodies {
            let body = bodies
                .get(r.body_def_id.0 as usize)
                .ok_or_else(|| err("unknown body_def_id"))?;
            // Open shells may only be OpenSheet occurrences and vice versa.
            if body.is_closed_solid() != (node.kind == NodeKind::SolidPart) {
                return Err(err("node kind disagrees with body is_closed_solid"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::test_support::{small_bodies, small_instances, small_tree};

    #[test]
    fn small_tree_and_instances_are_valid() {
        let b = small_bodies();
        validate_tree(&small_tree()).unwrap();
        validate_instances(&small_instances(), &small_tree(), Some(&b)).unwrap();
    }

    #[test]
    fn tree_defects_are_rejected() {
        let mut t = small_tree();
        t[2].parent = NodeId(3);
        assert!(matches!(
            validate_tree(&t),
            Err(SceneError::Tree { node: 3, .. })
        ));
        let mut t = small_tree();
        t[2].parent = NodeId(2); // parent is a leaf
        assert!(validate_tree(&t).is_err());
        let mut t = small_tree();
        t[1].node_id = NodeId(5);
        assert!(validate_tree(&t).is_err());
        let mut t = small_tree();
        t[2].step_entity_id = t[1].step_entity_id;
        assert!(validate_tree(&t).is_err());
        let mut t = small_tree();
        t[0].kind = NodeKind::SolidPart;
        assert!(validate_tree(&t).is_err());
        assert!(validate_tree(&[]).is_err());
    }

    #[test]
    fn instance_defects_are_rejected() {
        let t = small_tree();
        let b = small_bodies();
        let check = |f: &dyn Fn(&mut Vec<InstanceRecord>)| {
            let mut v = small_instances();
            f(&mut v);
            validate_instances(&v, &t, Some(&b))
        };
        assert!(check(&|v| v[1].instance_id = InstanceId(7)).is_err());
        assert!(
            check(&|v| v[0].node_id = NodeId(1)).is_err(),
            "Asm node occurrence"
        );
        assert!(check(&|v| v[0].node_id = NodeId(99)).is_err());
        assert!(check(&|v| v[0].body_def_id = BodyDefId(9)).is_err());
        assert!(check(&|v| v[0].is_mirrored = true).is_err());
        assert!(check(&|v| v[0].world = Mat4::ZERO).is_err());
        assert!(check(&|v| v[0].world.w_axis.w = 2.0).is_err());
        assert!(check(&|v| v[0].world.x_axis.x = f32::INFINITY).is_err());
        assert!(check(&|v| v[0].explode_axis[0] = f32::NAN).is_err());
        // Open-shell body on a SolidPart node violates this rule.
        assert!(check(&|v| v[0].body_def_id = BodyDefId(1)).is_err());
    }
}
