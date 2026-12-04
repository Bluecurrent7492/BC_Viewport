// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Cached per-instance explode table.
//!
//! Built once per scene load and once per accepted `ExplodeSpec` change, so a
//! pick query or a GPU upload only reads slices. The table always holds an
//! entry per occurrence in pool order (`index == InstanceId - 1`); with
//! `amount == 0` every entry is the original world matrix bit-for-bit.

use super::store::SceneDesc;
use crate::explode::ExplodeInterpolator;
use bc_viewport_types::{Aabb3, ExplodeSpec, InstanceId};
use glam::{Mat4, Vec3};

/// World AABB of a body AABB under one affine transform (8 corners).
pub(crate) fn transformed_aabb(bounds: Aabb3, world: Mat4) -> Aabb3 {
    let mut out = Aabb3::EMPTY;
    for c in 0..8 {
        let p = Vec3::new(
            if c & 1 != 0 {
                bounds.max[0]
            } else {
                bounds.min[0]
            },
            if c & 2 != 0 {
                bounds.max[1]
            } else {
                bounds.min[1]
            },
            if c & 4 != 0 {
                bounds.max[2]
            } else {
                bounds.min[2]
            },
        );
        out.extend(world.transform_point3(p).to_array());
    }
    out
}

#[derive(Clone, Debug)]
pub(crate) struct ExplodeTable {
    spec: ExplodeSpec,
    assembly_center: Vec3,
    worlds: Vec<Mat4>,
    aabbs: Vec<Aabb3>,
    scene_aabb: Aabb3,
    draw_aabbs: Vec<Aabb3>,
    draw_scene_aabb: Aabb3,
}

impl ExplodeTable {
    /// Empty table (no scene loaded): default spec, no entries.
    pub fn empty() -> Self {
        Self::empty_with(ExplodeSpec::default())
    }

    /// Empty table that still remembers a non-default spec, so
    /// `SceneStore::explode()` reports what was set before a scene exists.
    pub fn empty_with(spec: ExplodeSpec) -> Self {
        Self {
            spec,
            assembly_center: Vec3::ZERO,
            worlds: Vec::new(),
            aabbs: Vec::new(),
            scene_aabb: Aabb3::EMPTY,
            draw_aabbs: Vec::new(),
            draw_scene_aabb: Aabb3::EMPTY,
        }
    }

    /// One pass over the occurrences: the assembly centre comes from the union
    /// of the *unexploded* world AABBs, so it stays fixed while `amount` moves
    /// the parts (an explode cannot drift its own pivot).
    pub fn build(desc: &SceneDesc, spec: ExplodeSpec) -> Self {
        let original: Vec<(Aabb3, Vec3)> = desc
            .ebom
            .instances
            .iter()
            .map(|r| {
                let world = transformed_aabb(desc.bodies[r.body_def_id.0 as usize].aabb(), r.world);
                (world, Vec3::from_array(world.center()))
            })
            .collect();
        let mut scene_aabb = Aabb3::EMPTY;
        for (bounds, _) in &original {
            scene_aabb = scene_aabb.union(bounds);
        }
        let assembly_center = if scene_aabb.is_valid() {
            Vec3::from_array(scene_aabb.center())
        } else {
            Vec3::ZERO
        };
        let interpolator = ExplodeInterpolator::new(spec, assembly_center);
        let mut worlds = Vec::with_capacity(original.len());
        let mut aabbs = Vec::with_capacity(original.len());
        let mut draw_aabbs = Vec::with_capacity(original.len());
        let mut exploded_scene = Aabb3::EMPTY;
        let mut draw_scene = Aabb3::EMPTY;
        for (record, (_, center)) in desc.ebom.instances.iter().zip(&original) {
            let world = interpolator.world(record.world, *center, record.explode_axis);
            let body = &desc.bodies[record.body_def_id.0 as usize];
            let exploded = transformed_aabb(body.aabb(), world);
            let drawn = transformed_aabb(body.draw_aabb(), world);
            exploded_scene = exploded_scene.union(&exploded);
            draw_scene = draw_scene.union(&drawn);
            worlds.push(world);
            aabbs.push(exploded);
            draw_aabbs.push(drawn);
        }
        Self {
            spec,
            assembly_center,
            worlds,
            aabbs,
            scene_aabb: exploded_scene,
            draw_aabbs,
            draw_scene_aabb: draw_scene,
        }
    }

    pub fn spec(&self) -> ExplodeSpec {
        self.spec
    }

    /// Centre of the union of all unexploded occurrence world AABBs; zero when
    /// the scene is empty or has no valid bounds.
    pub fn assembly_center(&self) -> Vec3 {
        self.assembly_center
    }

    /// Indexed by `InstanceId::index()` (pool order).
    pub fn worlds(&self) -> &[Mat4] {
        &self.worlds
    }

    pub fn world(&self, index: usize) -> Option<Mat4> {
        self.worlds.get(index).copied()
    }

    pub fn aabb(&self, index: usize) -> Option<Aabb3> {
        self.aabbs.get(index).copied()
    }

    /// Union of the exploded instance AABBs (`Aabb3::EMPTY` without a scene).
    pub fn scene_aabb(&self) -> Aabb3 {
        self.scene_aabb
    }

    pub fn draw_aabb(&self, index: usize) -> Option<Aabb3> {
        self.draw_aabbs.get(index).copied()
    }

    pub fn draw_scene_aabb(&self) -> Aabb3 {
        self.draw_scene_aabb
    }

    /// `InstanceId`-keyed convenience wrappers.
    pub fn world_of(&self, id: InstanceId) -> Option<Mat4> {
        id.index().and_then(|i| self.world(i))
    }

    pub fn aabb_of(&self, id: InstanceId) -> Option<Aabb3> {
        id.index().and_then(|i| self.aabb(i))
    }
}
