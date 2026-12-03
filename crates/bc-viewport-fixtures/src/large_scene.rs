// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Deterministic synthetic measurement scenes, in millimetres.

use bc_viewport_core::scene::{
    BodyMeshData, BodyMeshDesc, EbomMeta, EdgeGroup, ImportAudit, InstanceRecord, SceneDesc,
    TreeNode,
};
use bc_viewport_types::{
    BodyDefId, DiffTag, InstanceId, NodeId, NodeKind, PublishCompleteness, RevisionTag,
    StepEntityId,
};
use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    S,
    L1,
    L2,
}

#[derive(Clone, Debug)]
pub struct Parameters {
    pub definitions: u32,
    pub triangles: u32,
    pub segments: u32,
    pub instances_per_definition: u32,
    /// Fraction of definitions closed, rounded to nearest definition.
    pub closed_ratio: f64,
    /// Repeating cycle in dense instance-ID order; repeat pairs to weight them.
    pub tags: Vec<(RevisionTag, DiffTag)>,
}

impl Preset {
    /// L1/L2 counts are prompt-specified synthetic loads, not industrial observations.
    /// Both use 1,000 definitions and 500,000 segments; L1 has 700,000
    /// triangles and L2 has 2,000,000. S delegates to the existing stress fixture.
    pub fn scene(self) -> SceneDesc {
        if self == Self::S {
            return crate::stress_assembly_1200().scene;
        }
        generate(&Parameters {
            definitions: 1000,
            triangles: if self == Self::L1 { 700 } else { 2000 },
            segments: 500,
            instances_per_definition: 1,
            closed_ratio: 0.5,
            tags: vec![(RevisionTag::Both, DiffTag::Unchanged)],
        })
        .expect("valid large-scene preset")
    }
}

/// Closed bodies are bipyramids (even triangle count >= 6); open bodies are
/// uncapped cones (>= 3 triangles). The edge samples subdivide one generator
/// line on the surface, so increasing tessellation does not change wire length.
pub fn generate(p: &Parameters) -> Result<SceneDesc, String> {
    if p.definitions == 0
        || p.definitions > u32::MAX - 2
        || p.instances_per_definition == 0
        || p.definitions
            .checked_mul(p.instances_per_definition)
            .is_none()
        || p.tags.is_empty()
        || !(0.0..=1.0).contains(&p.closed_ratio)
        || p.triangles < 3
        || p.triangles > u32::MAX / 3
    {
        return Err("invalid dimensions, closed ratio, or empty tag cycle".into());
    }
    let closed_count = (f64::from(p.definitions) * p.closed_ratio).round() as u32;
    if closed_count > 0 && (p.triangles < 6 || p.triangles % 2 != 0) {
        return Err("closed bipyramids require an even triangle count >= 6".into());
    }
    let mut nodes = vec![TreeNode {
        node_id: NodeId(1),
        parent: NodeId::NONE,
        step_entity_id: StepEntityId(1),
        kind: NodeKind::Asm,
        name: "Synthetic".into(),
    }];
    let mut instances = Vec::new();
    let mut bodies = Vec::new();
    let width = f64::from(p.definitions * p.instances_per_definition)
        .sqrt()
        .ceil() as u32;
    for d in 0..p.definitions {
        let closed = d < closed_count;
        let sides = if closed { p.triangles / 2 } else { p.triangles };
        let height = 0.75 + d as f32 / p.definitions as f32;
        let top = Vec3::Z * height;
        let mut positions = vec![top.to_array(), (-top).to_array()];
        let mut normals = vec![Vec3::Z.to_array(), Vec3::NEG_Z.to_array()];
        let mut indices = Vec::new();
        for j in 0..sides {
            let (y, x) = (std::f64::consts::TAU * f64::from(j) / f64::from(sides)).sin_cos();
            let ring = [x as f32, y as f32, 0.0];
            positions.push(ring);
            normals.push(ring);
            let (a, b) = (2 + j, 2 + (j + 1) % sides);
            indices.extend([0, a, b]);
            if closed {
                indices.extend([1, b, a]);
            }
        }
        let step = |n| StepEntityId(2 + u64::from(d) * 5 + n);
        let point = |i| top.lerp(Vec3::X, i as f32 / p.segments as f32).to_array();
        let body_def_id = BodyDefId(d);
        bodies.push(
            BodyMeshData::try_new(BodyMeshDesc {
                body_def_id,
                step_entity_id: step(0),
                is_closed_solid: closed,
                step_rgb: None,
                positions,
                normals,
                indices,
                tri_local_face_ids: vec![0; p.triangles as usize],
                face_step_ids: vec![step(1)],
                edge_groups: if p.segments == 0 {
                    vec![]
                } else {
                    vec![EdgeGroup {
                        step_edge_entity_id: step(2),
                        seg_start: 0,
                        seg_count: p.segments,
                    }]
                },
                edge_segments: (0..p.segments).map(|i| [point(i), point(i + 1)]).collect(),
                vertex_anchors: vec![],
            })
            .map_err(|e| format!("{e:?}"))?,
        );
        let node_id = NodeId(d + 2);
        nodes.push(TreeNode {
            node_id,
            parent: NodeId(1),
            step_entity_id: step(3),
            kind: if closed {
                NodeKind::SolidPart
            } else {
                NodeKind::OpenSheet
            },
            name: format!("Body {d}"),
        });
        for _ in 0..p.instances_per_definition {
            let i = instances.len();
            let (rev_tag, diff_tag) = p.tags[i % p.tags.len()];
            instances.push(InstanceRecord {
                instance_id: InstanceId::from_index(i).unwrap(),
                node_id,
                body_def_id,
                world: Mat4::from_translation(Vec3::new(
                    (i as u32 % width) as f32 * 3.0,
                    (i as u32 / width) as f32 * 3.0,
                    0.0,
                )),
                is_mirrored: false,
                rev_tag,
                diff_tag,
                explode_axis: [0.0; 3],
            });
        }
    }
    Ok(SceneDesc {
        bodies,
        ebom: EbomMeta {
            publish_completeness: PublishCompleteness::Complete,
            unit_scale_to_mm: 1.0,
            nodes,
            instances,
        },
        audit: ImportAudit::complete(p.definitions, p.definitions),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_scenes_repeat_with_the_requested_mix() {
        let p = Parameters {
            definitions: 2,
            triangles: 8,
            segments: 3,
            instances_per_definition: 2,
            closed_ratio: 0.5,
            tags: vec![
                (RevisionTag::Both, DiffTag::Unchanged),
                (RevisionTag::Old, DiffTag::Removed),
            ],
        };
        let s = generate(&p).unwrap();
        assert_eq!(s, generate(&p).unwrap());
        assert_eq!(s.bodies.iter().filter(|b| b.is_closed_solid()).count(), 1);
        assert_eq!(
            s.ebom
                .instances
                .iter()
                .map(|i| (i.rev_tag, i.diff_tag))
                .collect::<Vec<_>>(),
            p.tags.repeat(2)
        );
    }
    #[test]
    fn presets_reach_geometry_totals() {
        assert_eq!(Preset::S.scene(), crate::stress_assembly_1200().scene);
        for (preset, tris) in [(Preset::L1, 700_000), (Preset::L2, 2_000_000)] {
            let s = preset.scene();
            assert!(s.bodies.len() >= 1000);
            assert_eq!(
                s.bodies.iter().map(|b| b.triangle_count()).sum::<usize>(),
                tris
            );
            assert_eq!(
                s.bodies
                    .iter()
                    .map(|b| b.edge_segments().len())
                    .sum::<usize>(),
                500_000
            );
        }
    }
}
