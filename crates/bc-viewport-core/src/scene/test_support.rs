// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Small hand-written scene used by `scene` and `codec` unit tests.

use super::*;
use bc_viewport_types::{
    BodyDefId, DiffTag, FailureScope, FilteredCategory, InstanceId, NodeId, NodeKind,
    PublishCompleteness, RevisionTag, StepEntityId,
};
use glam::{Mat4, Vec3};

/// Unit square in z=0: 4 vertices, 2 triangles, 2 faces, 2 edge groups, 2 anchors.
/// STEP ids: body `base`, faces `base+1..=2`, edges `base+3..=4`, vertices `base+5..=6`.
pub(crate) fn quad_desc(body: u32, base: u64) -> BodyMeshDesc {
    let p = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    BodyMeshDesc {
        body_def_id: BodyDefId(body),
        step_entity_id: StepEntityId(base),
        is_closed_solid: true,
        step_rgb: Some([0.30, 0.44, 0.62]),
        positions: p.to_vec(),
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        tri_local_face_ids: vec![0, 1],
        face_step_ids: vec![StepEntityId(base + 1), StepEntityId(base + 2)],
        edge_groups: vec![
            EdgeGroup {
                step_edge_entity_id: StepEntityId(base + 3),
                seg_start: 0,
                seg_count: 2,
            },
            EdgeGroup {
                step_edge_entity_id: StepEntityId(base + 4),
                seg_start: 2,
                seg_count: 2,
            },
        ],
        edge_segments: vec![[p[0], p[1]], [p[1], p[2]], [p[2], p[3]], [p[3], p[0]]],
        vertex_anchors: vec![
            VertexAnchor {
                step_vertex_entity_id: StepEntityId(base + 5),
                position: p[0],
            },
            VertexAnchor {
                step_vertex_entity_id: StepEntityId(base + 6),
                position: p[2],
            },
        ],
    }
}

/// Body 0 = closed solid, body 1 = open shell without STEP color.
pub(crate) fn small_bodies() -> Vec<BodyMeshData> {
    let mut open = quad_desc(1, 200);
    open.is_closed_solid = false;
    open.step_rgb = None;
    vec![
        BodyMeshData::try_new(quad_desc(0, 100)).unwrap(),
        BodyMeshData::try_new(open).unwrap(),
    ]
}

pub(crate) fn small_tree() -> Vec<TreeNode> {
    let n = |id, parent, step, kind, name: &str| TreeNode {
        node_id: NodeId(id),
        parent: NodeId(parent),
        step_entity_id: StepEntityId(step),
        kind,
        name: name.to_owned(),
    };
    vec![
        n(1, 0, 9001, NodeKind::Asm, "Root_Assy"),
        n(2, 1, 9002, NodeKind::SolidPart, "Part_A"),
        n(3, 1, 9003, NodeKind::OpenSheet, "Sheet_B 개방"),
    ]
}

/// 1: Both, 2: Old mirrored, 3: New open shell, 4: New.
pub(crate) fn small_instances() -> Vec<InstanceRecord> {
    let r = |id, node, body, world, mirrored, rev, diff| InstanceRecord {
        instance_id: InstanceId(id),
        node_id: NodeId(node),
        body_def_id: BodyDefId(body),
        world,
        is_mirrored: mirrored,
        rev_tag: rev,
        diff_tag: diff,
        explode_axis: [0.0, 0.0, 10.0],
    };
    let mirror = Mat4::from_translation(Vec3::new(-5.0, 0.0, 0.0))
        * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    vec![
        r(
            1,
            2,
            0,
            Mat4::IDENTITY,
            false,
            RevisionTag::Both,
            DiffTag::Unchanged,
        ),
        r(2, 2, 0, mirror, true, RevisionTag::Old, DiffTag::Removed),
        r(
            3,
            3,
            1,
            Mat4::from_rotation_z(0.5),
            false,
            RevisionTag::New,
            DiffTag::Added,
        ),
        r(
            4,
            2,
            0,
            Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
            false,
            RevisionTag::New,
            DiffTag::Modified,
        ),
    ]
}

pub(crate) fn small_scene() -> SceneDesc {
    SceneDesc {
        bodies: small_bodies(),
        ebom: EbomMeta {
            publish_completeness: PublishCompleteness::Complete,
            unit_scale_to_mm: 1.0,
            nodes: small_tree(),
            instances: small_instances(),
        },
        audit: ImportAudit::complete(2, 4),
    }
}

pub(crate) fn small_store(view: RevisionView) -> SceneStore {
    let mut s = SceneStore::new();
    s.load(small_scene()).unwrap();
    s.set_revision_view(view).unwrap();
    s
}

/// PARTIAL audit with one filtered sheet and one body + one face failure.
pub(crate) fn partial_audit() -> ImportAudit {
    let mut a = ImportAudit::complete(2, 4);
    a.summary.publish_completeness = PublishCompleteness::Partial;
    a.summary.total_definitions = 3;
    a.summary.failed_bodies = 1;
    a.summary.failed_faces = 1;
    a.summary.filtered_sheets_quilts = 1;
    a.summary.effective_include_mask = 0b0001;
    a.summary.effective_empty_node_policy = 1;
    a.summary.effective_isolation_mode = 1;
    a.filtered_items = vec![FilteredItem {
        step_entity_id: StepEntityId(5001),
        category: FilteredCategory::SheetQuilt,
        parent_rep_id: StepEntityId(5000),
    }];
    a.failures = vec![
        FailedEntity {
            scope: FailureScope::Body,
            step_entity_id: StepEntityId(6001),
            definition_idx: 2,
            stage: 3,
            reason_id: 9,
            reason_name: "BREP_BUILD_FAILED".to_owned(),
        },
        FailedEntity {
            scope: FailureScope::Face,
            step_entity_id: StepEntityId(6002),
            definition_idx: 0,
            stage: 4,
            reason_id: 12,
            reason_name: "면_테셀레이션_실패".to_owned(),
        },
    ];
    a
}
