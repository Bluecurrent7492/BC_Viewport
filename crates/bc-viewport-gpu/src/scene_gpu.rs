// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Per-body vertex/index buffers and one packed instance buffer.
//!
//! Each original vertex is shared only within one local face. The remapped
//! indices preserve triangle order. Batches pack contiguous instance ranges,
//! one draw per body in each core partition. Hidden instances occupy a tail
//! with no draw batch. Ghost and transparent ranges have separate batches.
//! A generation change replaces every buffer; a style revision replaces only
//! instances and partitions, preserving all immutable mesh/edge handles.
//! Exploded worlds are cached by SceneStore in instance-ID order. Their
//! PickRevision invalidates this upload once; unchanged frames allocate nothing.

use crate::shaders::{MeshInstance, MeshVertex};
use crate::{GpuBackendAdapter, GpuError, ValidationLog};
use bc_viewport_core::cull::{FrustumCuller, FrustumPlane, PlaneClass, union_boxes};
use bc_viewport_core::scene::{BatchPartition, InstanceBatch, SceneStore};
use bc_viewport_types::theme::srgb3_to_linear;
use bc_viewport_types::{
    Aabb3, BodyDefId, InstanceId, PickRevision, SceneGeneration, ThemePalette,
};
use std::collections::BTreeMap;
use std::ops::Range;
use wgpu::util::DeviceExt;

#[derive(Debug)]
pub struct BodyBuffers {
    pub body_def_id: BodyDefId,
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    pub index_count: u32,
    /// Padded endpoint pairs, read in the vertex shader (Vulkan 1.1 / Metal).
    pub edges: wgpu::Buffer,
    pub edge_segment_count: u32,
    pub edge_group: wgpu::BindGroup,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDrawBatch {
    pub body_def_id: BodyDefId,
    pub instances: Range<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuBatchPartition {
    pub opaque_closed: Vec<GpuDrawBatch>,
    pub opaque_open: Vec<GpuDrawBatch>,
    pub section_excluded_closed: Vec<GpuDrawBatch>,
    pub section_excluded_open: Vec<GpuDrawBatch>,
    pub ghost: Vec<GpuDrawBatch>,
    pub transparent: Vec<GpuDrawBatch>,
}

/// Draw-box cache built when the instance buffer is uploaded and read by the
/// frustum test every frame. `instances` follows packed-buffer order;
/// `batches[class]` holds the merged box of each batch of that class.
struct CullBoxes {
    instances: Vec<Aabb3>,
    batches: [Vec<Aabb3>; 6],
    scene: Aabb3,
    mirrored: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchClass {
    OpaqueClosed,
    OpaqueOpen,
    SectionExcludedClosed,
    SectionExcludedOpen,
    Ghost,
    Transparent,
}

impl BatchClass {
    pub const ALL: [Self; 6] = [
        Self::OpaqueClosed,
        Self::OpaqueOpen,
        Self::SectionExcludedClosed,
        Self::SectionExcludedOpen,
        Self::Ghost,
        Self::Transparent,
    ];
}

impl CullBoxes {
    fn new(
        scene: &SceneStore,
        instances: Vec<Aabb3>,
        batches: &GpuBatchPartition,
        mirrored: bool,
    ) -> Self {
        let merged = |class: BatchClass| {
            batches
                .class(class)
                .iter()
                .map(|b| {
                    union_boxes(&instances[b.instances.start as usize..b.instances.end as usize])
                })
                .collect()
        };
        Self {
            batches: BatchClass::ALL.map(merged),
            scene: scene.exploded_draw_scene_aabb(),
            mirrored,
            instances,
        }
    }
}

impl GpuBatchPartition {
    pub(crate) fn class(&self, class: BatchClass) -> &[GpuDrawBatch] {
        match class {
            BatchClass::OpaqueClosed => &self.opaque_closed,
            BatchClass::OpaqueOpen => &self.opaque_open,
            BatchClass::SectionExcludedClosed => &self.section_excluded_closed,
            BatchClass::SectionExcludedOpen => &self.section_excluded_open,
            BatchClass::Ghost => &self.ghost,
            BatchClass::Transparent => &self.transparent,
        }
    }
}

pub struct GpuSceneBuffers {
    device: wgpu::Device,
    validation: ValidationLog,
    store_uid: u64,
    generation: SceneGeneration,
    style_revision: PickRevision,
    alpha_overrides: Vec<(InstanceId, f32)>,
    pub bodies: Vec<BodyBuffers>,
    edge_indexed: bool,
    pub(crate) edge_indices: Option<wgpu::Buffer>,
    pub instances: wgpu::Buffer,
    pub batches: GpuBatchPartition,
    pub instance_count: usize,
    pub(crate) packed_instance_ids: Vec<InstanceId>,
    cull: CullBoxes,
}

fn upload(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}

fn edge_indices(
    device: &wgpu::Device,
    scene: &SceneStore,
) -> Result<Option<wgpu::Buffer>, GpuError> {
    let max = scene
        .bodies()
        .iter()
        .map(|b| b.edge_segments().len())
        .max()
        .unwrap_or(0);
    if max == 0 {
        return Ok(None);
    }
    let count = u32::try_from(max)
        .ok()
        .and_then(|n| n.checked_mul(6))
        .ok_or_else(|| GpuError("edge index count exceeds u32".into()))?;
    let data: Vec<_> = (0..count / 6)
        .flat_map(|i| [0, 1, 2, 2, 1, 3].map(|corner| i * 4 + corner))
        .collect();
    Ok(Some(upload(
        device,
        "edge quad indices",
        bytemuck::cast_slice(&data),
        wgpu::BufferUsages::INDEX,
    )))
}

fn upload_bodies(device: &wgpu::Device, scene: &SceneStore) -> Vec<BodyBuffers> {
    scene
        .bodies()
        .iter()
        .map(|body| {
            let mut vertices = Vec::new();
            let mut indices = Vec::with_capacity(body.indices().len());
            let mut seen = std::collections::HashMap::new();
            for (triangle, &face) in body
                .indices()
                .chunks_exact(3)
                .zip(body.tri_local_face_ids())
            {
                for &index in triangle {
                    let append = || {
                        let next = vertices.len() as u32;
                        vertices.push(MeshVertex {
                            position: body.positions()[index as usize],
                            normal: body.normals()[index as usize],
                            local_face_id: face,
                        });
                        next
                    };
                    indices.push(*seen.entry((index, face)).or_insert_with(append));
                }
            }
            let endpoints: Vec<[f32; 4]> = body
                .edge_segments()
                .iter()
                .flat_map(|pair| pair.iter().map(|p| [p[0], p[1], p[2], 1.0]))
                .collect();
            // Empty meshes still need a valid storage binding; never drawn.
            let empty = [[0.0f32; 4]; 2];
            let edges = upload(
                device,
                "body edge endpoints",
                if endpoints.is_empty() {
                    bytemuck::cast_slice(&empty)
                } else {
                    bytemuck::cast_slice(&endpoints)
                },
                wgpu::BufferUsages::STORAGE,
            );
            let edge_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("body edges"),
                layout: &crate::shaders::edge_body_layout(device),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: edges.as_entire_binding(),
                }],
            });
            BodyBuffers {
                body_def_id: body.body_def_id(),
                vertices: upload(
                    device,
                    "body vertices",
                    bytemuck::cast_slice(&vertices),
                    wgpu::BufferUsages::VERTEX,
                ),
                indices: upload(
                    device,
                    "body indices",
                    bytemuck::cast_slice(&indices),
                    wgpu::BufferUsages::INDEX,
                ),
                index_count: indices.len() as u32,
                edges,
                edge_segment_count: body.edge_segments().len() as u32,
                edge_group,
            }
        })
        .collect()
}

fn pack_instances(
    scene: &SceneStore,
    alpha: &[(InstanceId, f32)],
) -> (Vec<MeshInstance>, GpuBatchPartition, CullBoxes) {
    let mut core = scene.visibility().partition_batches();
    let alpha: BTreeMap<_, _> = alpha.iter().copied().collect();
    let mut transparent: BTreeMap<BodyDefId, Vec<InstanceId>> = BTreeMap::new();
    for batches in [
        &mut core.opaque_closed,
        &mut core.opaque_open,
        &mut core.section_excluded_closed,
        &mut core.section_excluded_open,
    ] {
        for batch in batches.iter_mut() {
            batch.instances.retain(|id| {
                if alpha.contains_key(id) {
                    transparent.entry(batch.body_def_id).or_default().push(*id);
                    false
                } else {
                    true
                }
            });
        }
        batches.retain(|b| !b.instances.is_empty());
    }
    let transparent: Vec<_> = transparent
        .into_iter()
        .map(|(body_def_id, instances)| InstanceBatch {
            body_def_id,
            instances,
        })
        .collect();
    let mut packed = Vec::with_capacity(scene.instances().len());
    let mut included = vec![false; scene.instances().len()];
    let instance = |id| {
        let record = scene.instance(id).expect("validated core batch");
        let body = scene.body(record.body_def_id).expect("validated body");
        let world = scene.exploded_worlds()[id.index().expect("validated ID")];
        let normal = glam::Mat3::from_mat4(world).inverse().transpose();
        MeshInstance {
            model: world.to_cols_array_2d(),
            normal: [
                normal.x_axis.extend(0.0).to_array(),
                normal.y_axis.extend(0.0).to_array(),
                normal.z_axis.extend(0.0).to_array(),
            ],
            step_rgb: srgb3_to_linear(
                body.step_rgb()
                    .unwrap_or(ThemePalette::DARK.default_light_gray),
            ),
            flags: scene.visibility().flag(id).expect("validated flags").bits(),
            mirrored: u32::from(world.determinant() < 0.0),
            alpha: if scene
                .visibility()
                .flag(id)
                .expect("validated flags")
                .contains(bc_viewport_types::RenderFlags::GHOST)
            {
                1.0
            } else {
                alpha.get(&id).copied().unwrap_or(1.0)
            },
            instance_id: record.instance_id.0,
            _pad: [0; 1],
        }
    };
    let mut pack = |batches: &[InstanceBatch]| -> Vec<GpuDrawBatch> {
        batches
            .iter()
            .map(|batch| {
                let start = packed.len() as u32;
                for &id in &batch.instances {
                    included[id.index().expect("validated ID")] = true;
                    packed.push(instance(id));
                }
                GpuDrawBatch {
                    body_def_id: batch.body_def_id,
                    instances: start..packed.len() as u32,
                }
            })
            .collect()
    };
    let BatchPartition {
        opaque_closed,
        opaque_open,
        section_excluded_closed,
        section_excluded_open,
        ghost,
    } = core;
    let batches = GpuBatchPartition {
        opaque_closed: pack(&opaque_closed),
        opaque_open: pack(&opaque_open),
        section_excluded_closed: pack(&section_excluded_closed),
        section_excluded_open: pack(&section_excluded_open),
        ghost: pack(&ghost),
        transparent: pack(&transparent),
    };
    for (record, shown) in scene.instances().iter().zip(included) {
        if !shown {
            packed.push(instance(record.instance_id));
        }
    }
    let boxes = packed
        .iter()
        .map(|p| {
            scene
                .exploded_draw_aabb(InstanceId(p.instance_id))
                .expect("packed instance exists")
        })
        .collect();
    let mirrored = packed.iter().any(|p| p.mirrored != 0);
    let cull = CullBoxes::new(scene, boxes, &batches, mirrored);
    (packed, batches, cull)
}

impl GpuSceneBuffers {
    pub fn edge_index_bytes(&self) -> u64 {
        self.edge_indices.as_ref().map_or(0, wgpu::Buffer::size)
    }

    pub fn new(backend: &GpuBackendAdapter, scene: &SceneStore) -> Result<Self, GpuError> {
        Self::for_renderer(backend, scene, false)
    }

    pub(crate) fn for_renderer(
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        edge_indexed: bool,
    ) -> Result<Self, GpuError> {
        let edge_indices = if edge_indexed {
            backend
                .validation
                .scoped(&backend.device, || edge_indices(&backend.device, scene))??
        } else {
            None
        };
        backend.validation.scoped(&backend.device, || {
            let bodies = upload_bodies(&backend.device, scene);
            let (packed, batches, cull) = pack_instances(scene, &[]);
            let instances = upload(
                &backend.device,
                "instances",
                bytemuck::cast_slice(&packed),
                wgpu::BufferUsages::VERTEX,
            );
            Self {
                device: backend.device.clone(),
                validation: backend.validation.clone(),
                store_uid: scene.uid(),
                generation: scene.generation(),
                style_revision: scene.pick_revision(),
                alpha_overrides: Vec::new(),
                bodies,
                edge_indexed,
                edge_indices,
                instances,
                batches,
                instance_count: packed.len(),
                packed_instance_ids: packed.iter().map(|p| InstanceId(p.instance_id)).collect(),
                cull,
            }
        })
    }

    /// Replaces `out` with the draws of `class` that can reach the view, in
    /// draw order. A scene box wholly inside the view skips every test.
    /// Instance ranges only shrink; the instance buffer is never touched.
    pub fn cull_batches(
        &self,
        class: BatchClass,
        culler: &FrustumCuller,
        out: &mut Vec<GpuDrawBatch>,
    ) {
        out.clear();
        let list = self.batches.class(class);
        if self.scene_inside(culler) {
            out.extend_from_slice(list);
            return;
        }
        let boxes = &self.cull.batches[class as usize];
        for (batch, batch_box) in list.iter().zip(boxes) {
            if let Some(instances) =
                culler.cull_batch(batch_box, &self.cull.instances, batch.instances.clone())
            {
                out.push(GpuDrawBatch {
                    body_def_id: batch.body_def_id,
                    instances,
                });
            }
        }
    }

    /// True when any instance has a mirroring transform; its triangles wind
    /// the other way, so back-face culling cannot be used.
    pub fn has_mirrored_instance(&self) -> bool {
        self.cull.mirrored
    }

    /// True when no box of `class` straddles the near or far plane of
    /// `culler`; a cut closed body shows its inside, which back-face culling
    /// would remove. An unknown view reports false.
    pub fn clear_of_depth_planes(&self, class: BatchClass, culler: &FrustumCuller) -> bool {
        let clear = |b: &Aabb3| {
            let class = culler.classify(b);
            [FrustumPlane::Near, FrustumPlane::Far]
                .iter()
                .all(|&p| class.plane(p) != PlaneClass::Straddle)
        };
        let list = self.batches.class(class);
        let boxes = &self.cull.batches[class as usize];
        list.iter().zip(boxes).all(|(batch, batch_box)| {
            clear(batch_box)
                || self.cull.instances[batch.instances.start as usize..batch.instances.end as usize]
                    .iter()
                    .all(clear)
        })
    }

    /// True when the whole scene lies inside `culler`'s view.
    #[cfg(test)]
    pub(crate) fn batch_cull_boxes_for_test(&self) -> Vec<Aabb3> {
        self.cull.batches.iter().flatten().copied().collect()
    }

    pub fn scene_inside(&self, culler: &FrustumCuller) -> bool {
        culler.classify(&self.cull.scene).is_inside()
    }

    pub fn generation(&self) -> SceneGeneration {
        self.generation
    }

    pub fn store_uid(&self) -> u64 {
        self.store_uid
    }

    pub fn style_revision(&self) -> PickRevision {
        self.style_revision
    }

    /// Synchronize without alpha overrides; true if any buffers were replaced.
    pub fn sync(&mut self, scene: &SceneStore) -> Result<bool, GpuError> {
        self.sync_with_alpha(scene, &[])
    }

    /// Generation changes replace all buffers; style changes replace instances
    /// only. A no-op performs no allocation or upload. Override order is immaterial.
    pub fn sync_with_alpha(
        &mut self,
        scene: &SceneStore,
        alpha: &[(InstanceId, f32)],
    ) -> Result<bool, GpuError> {
        for (index, &(id, value)) in alpha.iter().enumerate() {
            if !value.is_finite() || !(0.0..1.0).contains(&value) || scene.instance(id).is_none() {
                return Err(GpuError(
                    "Alpha override requires a valid instance and finite alpha in [0,1)".into(),
                ));
            }
            if alpha[..index].iter().any(|&(previous, _)| previous == id) {
                return Err(GpuError("Duplicate instance alpha override".into()));
            }
        }
        let unchanged_alpha = alpha.len() == self.alpha_overrides.len()
            && alpha
                .iter()
                .all(|entry| self.alpha_overrides.contains(entry));
        if self.store_uid == scene.uid()
            && self.generation == scene.generation()
            && self.style_revision == scene.pick_revision()
            && unchanged_alpha
        {
            return Ok(false);
        }
        let changed = self.store_uid != scene.uid() || self.generation != scene.generation();
        let indices = (changed && self.edge_indexed)
            .then(|| {
                self.validation
                    .scoped(&self.device, || edge_indices(&self.device, scene))
            })
            .transpose()?
            .transpose()?;
        let (bodies, instances, batches, ids, cull) =
            self.validation.scoped(&self.device, || {
                let bodies = changed.then(|| upload_bodies(&self.device, scene));
                let (packed, batches, cull) = pack_instances(scene, alpha);
                let instances = upload(
                    &self.device,
                    "instances",
                    bytemuck::cast_slice(&packed),
                    wgpu::BufferUsages::VERTEX,
                );
                let ids: Vec<_> = packed.iter().map(|p| InstanceId(p.instance_id)).collect();
                (bodies, instances, batches, ids, cull)
            })?;
        if let Some(bodies) = bodies {
            self.bodies = bodies;
        }
        if let Some(indices) = indices {
            self.edge_indices = indices;
        }
        self.instances = instances;
        self.batches = batches;
        self.cull = cull;
        self.instance_count = ids.len();
        self.packed_instance_ids = ids;
        self.store_uid = scene.uid();
        self.generation = scene.generation();
        self.style_revision = scene.pick_revision();
        self.alpha_overrides = alpha.to_vec();
        Ok(true)
    }

    /// Compatibility entrypoint for `sync`, with no alpha overrides.
    /// Generation changes replace geometry too; style-only changes retain it.
    pub fn sync_styles(&mut self, scene: &SceneStore) -> Result<bool, GpuError> {
        self.sync(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_fixtures::spindle_unit_a_rev_c;

    #[test]
    fn upload_keeps_one_vertex_per_source_index_and_face() {
        use bc_viewport_core::scene::BodyMeshData;
        use bc_viewport_fixtures::large_scene::{Parameters, generate};
        use bc_viewport_types::{DiffTag, RevisionTag, StepEntityId};
        let mut desc = generate(&Parameters {
            definitions: 1,
            triangles: 6,
            segments: 1,
            instances_per_definition: 1,
            closed_ratio: 1.0,
            tags: vec![(RevisionTag::Both, DiffTag::Unchanged)],
        })
        .unwrap();
        let mut body = desc.bodies[0].desc().clone();
        body.tri_local_face_ids[3..].fill(1);
        body.face_step_ids.push(StepEntityId(1000));
        desc.bodies[0] = BodyMeshData::try_new(body).unwrap();
        desc.audit.summary.published_faces += 1;
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(desc).unwrap();
        let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
        let body = &scene.bodies()[0];
        let pairs: std::collections::HashSet<_> = body
            .indices()
            .chunks_exact(3)
            .zip(body.tri_local_face_ids())
            .flat_map(|(triangle, &face)| triangle.iter().map(move |&index| (index, face)))
            .collect();
        let sources: std::collections::HashSet<_> = body.indices().iter().collect();
        assert!(pairs.len() > sources.len());
        assert_eq!(
            gpu.bodies[0].vertices.size(),
            (pairs.len() * std::mem::size_of::<MeshVertex>()) as u64
        );
    }

    #[test]
    fn public_upload_dedups_vertices_without_edge_indices_across_reload() {
        use bc_viewport_fixtures::large_scene::Preset;
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(Preset::S.scene()).unwrap();
        let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
        for preset in [Preset::S, Preset::L1, Preset::L2] {
            if preset != Preset::S {
                scene.load(preset.scene()).unwrap();
                gpu.sync(&scene).unwrap();
            }
            assert_eq!(gpu.edge_index_bytes(), 0);
            assert_eq!(gpu.bodies.len(), scene.bodies().len());
            for (buffers, body) in gpu.bodies.iter().zip(scene.bodies()) {
                let unique: std::collections::HashSet<_> = body
                    .indices()
                    .chunks_exact(3)
                    .zip(body.tri_local_face_ids())
                    .flat_map(|(triangle, &face)| triangle.iter().map(move |&index| (index, face)))
                    .collect();
                assert_eq!(
                    buffers.vertices.size(),
                    (unique.len() * std::mem::size_of::<MeshVertex>()) as u64,
                    "{preset:?}"
                );
                assert_eq!(
                    buffers.indices.size(),
                    std::mem::size_of_val(body.indices()) as u64,
                    "{preset:?}"
                );
            }
        }
    }

    #[test]
    fn two_level_sync_and_transparent_routing() {
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
        let geometry: Vec<_> = gpu
            .bodies
            .iter()
            .map(|b| (b.vertices.clone(), b.indices.clone(), b.edges.clone()))
            .collect();
        let initial = gpu.instances.clone();
        let id = scene.instances()[0].instance_id;
        scene
            .edit_visibility(|v| v.set_selection(&[id]))
            .unwrap()
            .unwrap();
        assert!(gpu.sync(&scene).unwrap());
        assert_ne!(initial, gpu.instances);
        for (body, (vertices, indices, edges)) in gpu.bodies.iter().zip(&geometry) {
            assert_eq!(&body.vertices, vertices);
            assert_eq!(&body.indices, indices);
            assert_eq!(&body.edges, edges);
        }
        let selected = gpu.instances.clone();
        assert!(!gpu.sync(&scene).unwrap());
        assert_eq!(selected, gpu.instances);
        assert!(gpu.sync_with_alpha(&scene, &[(id, 0.4)]).unwrap());
        assert_ne!(selected, gpu.instances);
        assert_eq!(
            gpu.batches
                .transparent
                .iter()
                .map(|b| b.instances.len())
                .sum::<usize>(),
            1
        );
        assert_eq!(
            gpu.batches
                .opaque_closed
                .iter()
                .chain(&gpu.batches.opaque_open)
                .map(|b| b.instances.len())
                .sum::<usize>(),
            55
        );
        let transparent = gpu.instances.clone();
        assert!(!gpu.sync_with_alpha(&scene, &[(id, 0.4)]).unwrap());
        assert_eq!(transparent, gpu.instances);
        for value in [f32::NAN, -0.1, 1.0, f32::INFINITY] {
            assert!(gpu.sync_with_alpha(&scene, &[(id, value)]).is_err());
        }
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        assert!(gpu.sync(&scene).unwrap());
        assert_ne!(transparent, gpu.instances);
        for (body, (vertices, indices, edges)) in gpu.bodies.iter().zip(&geometry) {
            assert_ne!(&body.vertices, vertices);
            assert_ne!(&body.indices, indices);
            assert_ne!(&body.edges, edges);
        }
        assert_eq!(backend.validation.errors(), 0);
        assert_eq!(backend.validation.warnings(), 0);
        println!(
            "Gate 3.1: style retains all geometry; generation replaces all; no-op retains instances; alpha 1 transparent + 55 opaque; validation 0/0"
        );
    }

    #[test]
    fn load_reload_rebuilds_every_buffer_and_partitions_match() {
        let backend = GpuBackendAdapter::new().unwrap();
        let mut scene = SceneStore::new();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
        let core = scene.visibility().partition_batches();
        for (gpu_batches, core_batches) in [
            (&gpu.batches.opaque_closed, &core.opaque_closed),
            (&gpu.batches.opaque_open, &core.opaque_open),
            (
                &gpu.batches.section_excluded_closed,
                &core.section_excluded_closed,
            ),
            (
                &gpu.batches.section_excluded_open,
                &core.section_excluded_open,
            ),
            (&gpu.batches.ghost, &core.ghost),
        ] {
            assert_eq!(gpu_batches.len(), core_batches.len());
            for (g, c) in gpu_batches.iter().zip(core_batches) {
                assert_eq!(g.body_def_id, c.body_def_id);
                assert_eq!(g.instances.len(), c.instances.len());
            }
        }
        assert_eq!(gpu.bodies.len(), 18);
        assert_eq!(gpu.batches.opaque_closed.len(), 17);
        assert_eq!(gpu.batches.opaque_open.len(), 1);
        assert_eq!(gpu.instance_count, 56);
        assert_eq!(
            gpu.batches
                .opaque_closed
                .iter()
                .chain(&gpu.batches.opaque_open)
                .map(|b| b.instances.len())
                .sum::<usize>(),
            56
        );
        let old_buffers: Vec<_> = gpu
            .bodies
            .iter()
            .map(|b| (b.vertices.clone(), b.indices.clone()))
            .collect();
        let old_instances = gpu.instances.clone();
        assert!(!gpu.sync(&scene).unwrap());
        assert_eq!(gpu.instances, old_instances);
        let previous_generation = gpu.generation();
        scene.load(spindle_unit_a_rev_c().scene).unwrap();
        assert_ne!(scene.generation(), previous_generation);
        assert!(gpu.sync(&scene).unwrap());
        assert_eq!(gpu.generation(), scene.generation());
        assert_ne!(gpu.instances, old_instances);
        for (body, (old_v, old_i)) in gpu.bodies.iter().zip(old_buffers) {
            assert_ne!(body.vertices, old_v);
            assert_ne!(body.indices, old_i);
        }
        assert!(!gpu.sync(&scene).unwrap());
        assert_eq!(backend.validation.errors(), 0);
        assert_eq!(backend.validation.warnings(), 0);
        println!(
            "18 meshes, 17 closed + 1 open batches, 56 instances; full reload + no-op PASS; errors=0 warnings=0"
        );
    }
}
