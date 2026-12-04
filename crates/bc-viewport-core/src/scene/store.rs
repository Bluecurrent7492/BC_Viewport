// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `SceneStore`: the single load gate and the scene's lifecycle owner.

use super::audit::ImportAudit;
use super::error::SceneError;
use super::explode_table::ExplodeTable;
use super::mesh::{BodyMeshData, validate_body_pool};
use super::tree::{InstanceRecord, TreeNode, validate_instances, validate_tree};
use super::visibility::VisibilityStyleTable;
use bc_viewport_types::{
    Aabb3, BodyDefId, ExplodeSpec, InstanceId, LocalFaceId, NodeId, PickRevision,
    PublishCompleteness, RevisionTag, SceneGeneration, StepEntityId,
};
use glam::{Mat4, Vec3};

/// Which side of a dual-revision pair is shown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RevisionView {
    /// `Both` + `Old` occurrences (e.g. rev B).
    Old,
    /// `Both` + `New` occurrences (e.g. rev C). Default inspection view.
    #[default]
    New,
    /// Every occurrence.
    Overlay,
}

impl RevisionView {
    pub fn includes(self, tag: RevisionTag) -> bool {
        match self {
            Self::Old => tag != RevisionTag::New,
            Self::New => tag != RevisionTag::Old,
            Self::Overlay => true,
        }
    }
}

/// `SL_EBOM_META` content: assembly tree and occurrences.
#[derive(Clone, Debug, PartialEq)]
pub struct EbomMeta {
    pub publish_completeness: PublishCompleteness,
    pub unit_scale_to_mm: f64,
    pub nodes: Vec<TreeNode>,
    pub instances: Vec<InstanceRecord>,
}

impl EbomMeta {
    /// Invariants checkable without the mesh pool.
    pub fn validate(&self) -> Result<(), SceneError> {
        if !(self.unit_scale_to_mm.is_finite() && self.unit_scale_to_mm > 0.0) {
            return Err(SceneError::Ebom {
                reason: "unit_scale_to_mm must be finite and > 0",
            });
        }
        validate_tree(&self.nodes)?;
        validate_instances(&self.instances, &self.nodes, None)
    }
}

/// Complete scene input: the three `SLART001` artifacts' content.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneDesc {
    pub bodies: Vec<BodyMeshData>,
    pub ebom: EbomMeta,
    pub audit: ImportAudit,
}

impl SceneDesc {
    /// Full cross-artifact validation (the only gate into `SceneStore`).
    pub fn validate(&self) -> Result<(), SceneError> {
        validate_body_pool(&self.bodies)?;
        self.ebom.validate()?;
        validate_instances(&self.ebom.instances, &self.ebom.nodes, Some(&self.bodies))?;
        self.audit.validate()?;
        let s = &self.audit.summary;
        if s.publish_completeness != self.ebom.publish_completeness {
            return Err(SceneError::Inconsistent {
                reason: "EBOM and audit publish_completeness differ",
            });
        }
        if u64::from(s.published_bodies) != self.bodies.len() as u64 {
            return Err(SceneError::Inconsistent {
                reason: "audit published_bodies != body pool size",
            });
        }
        let faces: u64 = self.bodies.iter().map(|b| b.face_count() as u64).sum();
        if u64::from(s.published_faces) != faces {
            return Err(SceneError::Inconsistent {
                reason: "audit published_faces != pool face count",
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct SceneStore {
    /// Process-unique identity of this store. `generation` / `pick_revision`
    /// both restart at 0 for every store, so caches keyed only by them could
    /// accept the image or BVH of a different store; they must also key on `uid`.
    uid: u64,
    generation: SceneGeneration,
    pick_revision: PickRevision,
    scene: Option<SceneDesc>,
    view: RevisionView,
    visibility: VisibilityStyleTable,
    explode: ExplodeTable,
}

impl Default for SceneStore {
    fn default() -> Self {
        Self::new()
    }
}

fn next_store_uid() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A clone is an independent store that can diverge, so it gets its own `uid`.
impl Clone for SceneStore {
    fn clone(&self) -> Self {
        Self {
            uid: next_store_uid(),
            generation: self.generation,
            pick_revision: self.pick_revision,
            scene: self.scene.clone(),
            view: self.view,
            visibility: self.visibility.clone(),
            explode: self.explode.clone(),
        }
    }
}

impl SceneStore {
    /// Process-unique identity (see the field documentation).
    pub fn uid(&self) -> u64 {
        self.uid
    }

    pub fn new() -> Self {
        Self {
            uid: next_store_uid(),
            generation: SceneGeneration(0),
            pick_revision: PickRevision(0),
            scene: None,
            view: RevisionView::default(),
            visibility: VisibilityStyleTable::build(&[], &[], Vec::new()),
            explode: ExplodeTable::empty(),
        }
    }

    /// Validates and installs a scene. On success `SceneGeneration` and
    /// `PickRevision` strictly increase and all inspection state is
    /// re-initialised. On failure the store is left untouched.
    pub fn load(&mut self, desc: SceneDesc) -> Result<SceneGeneration, SceneError> {
        desc.validate()?;
        let generation = self
            .generation
            .checked_next()
            .ok_or(SceneError::GenerationExhausted)?;
        let pick = self
            .pick_revision
            .checked_next()
            .ok_or(SceneError::GenerationExhausted)?;
        let view = RevisionView::default();
        self.visibility = Self::table_for(&desc, view);
        self.explode = ExplodeTable::build(&desc, ExplodeSpec::default());
        self.scene = Some(desc);
        self.view = view;
        self.generation = generation;
        self.pick_revision = pick;
        Ok(generation)
    }

    fn table_for(desc: &SceneDesc, view: RevisionView) -> VisibilityStyleTable {
        let in_view = desc
            .ebom
            .instances
            .iter()
            .map(|r| view.includes(r.rev_tag))
            .collect();
        VisibilityStyleTable::build(&desc.ebom.instances, &desc.bodies, in_view)
    }

    pub fn generation(&self) -> SceneGeneration {
        self.generation
    }
    pub fn pick_revision(&self) -> PickRevision {
        self.pick_revision
    }
    pub fn scene(&self) -> Option<&SceneDesc> {
        self.scene.as_ref()
    }
    pub fn bodies(&self) -> &[BodyMeshData] {
        self.scene.as_ref().map_or(&[], |s| &s.bodies)
    }
    pub fn nodes(&self) -> &[TreeNode] {
        self.scene.as_ref().map_or(&[], |s| &s.ebom.nodes)
    }
    pub fn instances(&self) -> &[InstanceRecord] {
        self.scene.as_ref().map_or(&[], |s| &s.ebom.instances)
    }
    pub fn import_audit(&self) -> Option<&ImportAudit> {
        self.scene.as_ref().map(|s| &s.audit)
    }
    pub fn body(&self, id: BodyDefId) -> Option<&BodyMeshData> {
        self.bodies().get(id.0 as usize)
    }
    pub fn instance(&self, id: InstanceId) -> Option<&InstanceRecord> {
        id.index().and_then(|i| self.instances().get(i))
    }
    pub fn node(&self, id: NodeId) -> Option<&TreeNode> {
        id.index().and_then(|i| self.nodes().get(i))
    }
    pub fn revision_view(&self) -> RevisionView {
        self.view
    }
    pub fn visibility(&self) -> &VisibilityStyleTable {
        &self.visibility
    }

    /// Current explode spec (`DISABLED` / amount 0 after every scene load).
    pub fn explode(&self) -> ExplodeSpec {
        self.explode.spec()
    }

    /// Sets the explode spec. This is the single validation choke point for
    /// explode state: `amount` is normalised through
    /// [`ExplodeSpec::new`] (non-finite rejected, finite clamped to `[0, 1]`),
    /// so a struct-literal spec cannot smuggle a NaN or an out-of-range value
    /// into the interpolator. Idempotent on the *normalised* spec: an equal
    /// spec neither rebuilds the table nor bumps `PickRevision`; a changed spec
    /// rebuilds the cached world/AABB table and bumps `PickRevision` once. On
    /// rejection the store is left completely untouched.
    pub fn set_explode(&mut self, spec: ExplodeSpec) -> Result<(), SceneError> {
        let spec = ExplodeSpec::new(spec.amount, spec.mode).map_err(SceneError::Explode)?;
        // Both sides are normalised (finite, clamped), so `==` is NaN-safe here
        // and treats `-0.0` and `0.0` as the same collapsed amount.
        if spec == self.explode.spec() {
            return Ok(());
        }
        let pick = self
            .pick_revision
            .checked_next()
            .ok_or(SceneError::GenerationExhausted)?;
        self.explode = match &self.scene {
            Some(scene) => ExplodeTable::build(scene, spec),
            None => ExplodeTable::empty_with(spec),
        };
        self.pick_revision = pick;
        Ok(())
    }

    /// Exploded world transform of one occurrence (cached; no kernel work).
    pub fn exploded_world(&self, id: InstanceId) -> Option<Mat4> {
        self.explode.world_of(id)
    }

    /// Exploded world AABB of one occurrence.
    pub fn exploded_world_aabb(&self, id: InstanceId) -> Option<Aabb3> {
        self.explode.aabb_of(id)
    }

    /// Union of every exploded occurrence AABB. Equals [`SceneStore::world_aabb`]
    /// of the revision view only up to the instance set: this one covers all
    /// occurrences regardless of view, and is `Aabb3::EMPTY` without a scene.
    pub fn exploded_scene_aabb(&self) -> Aabb3 {
        self.explode.scene_aabb()
    }

    /// Exploded world bounds of everything one occurrence draws: vertices and
    /// edge-segment endpoints (see `BodyMeshData::draw_aabb`).
    pub fn exploded_draw_aabb(&self, id: InstanceId) -> Option<Aabb3> {
        id.index().and_then(|i| self.explode.draw_aabb(i))
    }

    /// Union of every occurrence's [`SceneStore::exploded_draw_aabb`]
    /// (`Aabb3::EMPTY` without a scene).
    pub fn exploded_draw_scene_aabb(&self) -> Aabb3 {
        self.explode.draw_scene_aabb()
    }

    /// Centre of the union of all *unexploded* occurrence world AABBs (mm).
    pub fn assembly_center(&self) -> Vec3 {
        self.explode.assembly_center()
    }

    /// Exploded transforms in instance-buffer order: element `i` is
    /// `InstanceId(i + 1)`, i.e. `InstanceId::index()`. The length equals the
    /// occurrence count, so a GPU instance buffer can upload it as-is.
    pub fn exploded_worlds(&self) -> &[Mat4] {
        self.explode.worlds()
    }

    /// Switches revision view; inspection state is re-initialised.
    pub fn set_revision_view(&mut self, view: RevisionView) -> Result<(), SceneError> {
        let Some(scene) = &self.scene else {
            self.view = view;
            return Ok(());
        };
        let pick = self
            .pick_revision
            .checked_next()
            .ok_or(SceneError::GenerationExhausted)?;
        self.visibility = Self::table_for(scene, view);
        self.view = view;
        self.pick_revision = pick;
        Ok(())
    }

    /// Mutates visibility; `PickRevision` increases iff the HEAD-era visibility
    /// state changes (see `VisibilityStyleTable::same_pick_revision_state`).
    /// Membership-only edits commit without invalidating current picking;
    /// a later edit that changes flags invalidates it normally.
    pub fn edit_visibility<R>(
        &mut self,
        f: impl FnOnce(&mut VisibilityStyleTable) -> R,
    ) -> Result<R, SceneError> {
        let before = self.visibility.clone();
        let r = f(&mut self.visibility);
        if !self.visibility.same_pick_revision_state(&before) {
            match self.pick_revision.checked_next() {
                Some(p) => self.pick_revision = p,
                None => {
                    self.visibility = before;
                    return Err(SceneError::GenerationExhausted);
                }
            }
        }
        Ok(r)
    }

    /// `(instance, local face) -> STEP face entity id` reverse lookup.
    pub fn step_face_id_of(&self, instance: InstanceId, face: LocalFaceId) -> Option<StepEntityId> {
        let r = self.instance(instance)?;
        self.body(r.body_def_id)?.step_face_id(face)
    }

    /// Instances whose node is `node` or one of its descendants (id order).
    pub fn subtree_instances(&self, node: NodeId) -> Vec<InstanceId> {
        let nodes = self.nodes();
        let Some(root) = node.index().filter(|i| *i < nodes.len()) else {
            return Vec::new();
        };
        // Parents always precede children, so one forward pass suffices.
        let mut inside = vec![false; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            inside[i] = i == root || n.parent.index().is_some_and(|p| inside[p]);
        }
        self.instances()
            .iter()
            .filter(|r| r.node_id.index().is_some_and(|i| inside[i]))
            .map(|r| r.instance_id)
            .collect()
    }

    pub fn instances_in_view(&self, view: RevisionView) -> Vec<InstanceId> {
        self.instances()
            .iter()
            .filter(|r| view.includes(r.rev_tag))
            .map(|r| r.instance_id)
            .collect()
    }

    /// Distinct body definitions referenced by `view` (ascending).
    pub fn bodies_in_view(&self, view: RevisionView) -> Vec<BodyDefId> {
        let mut used = vec![false; self.bodies().len()];
        for r in self.instances().iter().filter(|r| view.includes(r.rev_tag)) {
            used[r.body_def_id.0 as usize] = true;
        }
        used.iter()
            .enumerate()
            .filter(|(_, u)| **u)
            .map(|(i, _)| BodyDefId(i as u32))
            .collect()
    }

    /// World AABB of all occurrences in `view` (8 transformed corners each).
    pub fn world_aabb(&self, view: RevisionView) -> Aabb3 {
        let mut out = Aabb3::EMPTY;
        for r in self.instances().iter().filter(|r| view.includes(r.rev_tag)) {
            let b = self.bodies()[r.body_def_id.0 as usize].aabb();
            let world = self.exploded_world(r.instance_id).unwrap_or(r.world);
            for c in 0..8 {
                let p = Vec3::new(
                    if c & 1 != 0 { b.max[0] } else { b.min[0] },
                    if c & 2 != 0 { b.max[1] } else { b.min[1] },
                    if c & 4 != 0 { b.max[2] } else { b.min[2] },
                );
                out.extend(world.transform_point3(p).to_array());
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn visibility_mut_for_test(&mut self) -> &mut VisibilityStyleTable {
        &mut self.visibility
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::test_support::{small_scene, small_store};
    use crate::scene::visibility::VisibilityError;
    use bc_viewport_types::RenderFlags;

    #[test]
    fn load_bumps_generation_and_pick_revision_monotonically() {
        let mut s = SceneStore::new();
        assert_eq!(s.generation(), SceneGeneration(0));
        assert_eq!(s.load(small_scene()).unwrap(), SceneGeneration(1));
        let p1 = s.pick_revision();
        assert_eq!(s.load(small_scene()).unwrap(), SceneGeneration(2));
        assert!(s.pick_revision() > p1);
    }

    #[test]
    fn reload_reinitialises_inspection_state() {
        let mut s = small_store(RevisionView::Overlay);
        s.edit_visibility(|t| {
            t.set_selection(&[InstanceId(1)]).unwrap();
            t.hide_selected();
        })
        .unwrap();
        assert_eq!(s.visibility().visible_count(), 3);
        s.load(small_scene()).unwrap();
        assert_eq!(s.revision_view(), RevisionView::New);
        assert_eq!(
            s.visibility().visible_count(),
            3,
            "rev New view: instances 1,3,4"
        );
        assert!(
            s.visibility()
                .flag(InstanceId(1))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        assert!(s.visibility().selected().is_empty());
    }

    #[test]
    fn failed_load_leaves_store_untouched() {
        let mut s = small_store(RevisionView::New);
        let (g, p) = (s.generation(), s.pick_revision());
        let mut bad = small_scene();
        bad.audit.summary.published_faces += 1;
        assert!(matches!(s.load(bad), Err(SceneError::Inconsistent { .. })));
        let mut bad = small_scene();
        bad.ebom.publish_completeness = PublishCompleteness::Partial;
        assert!(s.load(bad).is_err());
        let mut bad = small_scene();
        bad.ebom.instances[2].body_def_id = BodyDefId(0); // open-sheet node on closed body
        assert!(matches!(
            s.load(bad),
            Err(SceneError::Instance { instance: 3, .. })
        ));
        assert_eq!((s.generation(), s.pick_revision()), (g, p));
        assert_eq!(s.instances().len(), 4);
    }

    #[test]
    fn edit_visibility_bumps_pick_revision_only_on_change() {
        let mut s = small_store(RevisionView::New);
        let p = s.pick_revision();
        let noop = s.edit_visibility(|t| t.hide_selected()).unwrap();
        assert!(!noop);
        assert_eq!(s.pick_revision(), p);
        let r = s
            .edit_visibility(|t| t.set_selection(&[InstanceId(2)]))
            .unwrap();
        assert_eq!(r, Err(VisibilityError::NotInRevisionView(InstanceId(2))));
        assert_eq!(s.pick_revision(), p);
        s.edit_visibility(|t| t.set_selection(&[InstanceId(1)]))
            .unwrap()
            .unwrap();
        assert_eq!(s.pick_revision(), PickRevision(p.0 + 1));
    }

    #[test]
    fn revision_views_filter_instances() {
        let mut s = small_store(RevisionView::New);
        assert_eq!(
            s.instances_in_view(RevisionView::Old),
            vec![InstanceId(1), InstanceId(2)]
        );
        assert_eq!(
            s.instances_in_view(RevisionView::New),
            vec![InstanceId(1), InstanceId(3), InstanceId(4)]
        );
        assert_eq!(s.instances_in_view(RevisionView::Overlay).len(), 4);
        assert_eq!(s.bodies_in_view(RevisionView::Old), vec![BodyDefId(0)]);
        let p = s.pick_revision();
        s.set_revision_view(RevisionView::Old).unwrap();
        assert!(s.pick_revision() > p);
        assert_eq!(s.visibility().visible_count(), 2);
    }

    #[test]
    fn step_face_reverse_lookup_and_subtree() {
        let s = small_store(RevisionView::New);
        assert_eq!(
            s.step_face_id_of(InstanceId(3), LocalFaceId(1)),
            Some(StepEntityId(202))
        );
        assert_eq!(s.step_face_id_of(InstanceId(1), LocalFaceId(2)), None);
        assert_eq!(s.step_face_id_of(InstanceId(0), LocalFaceId(0)), None);
        assert_eq!(s.subtree_instances(NodeId(1)).len(), 4);
        assert_eq!(s.subtree_instances(NodeId(3)), vec![InstanceId(3)]);
        assert!(s.subtree_instances(NodeId(9)).is_empty());
    }

    #[test]
    fn world_aabb_is_finite_and_covers_transforms() {
        let s = small_store(RevisionView::New);
        let b = s.world_aabb(RevisionView::Overlay);
        assert!(b.is_valid());
        // Instance 2 is mirrored in x and translated by (-5, 0, 0).
        assert_eq!(b.min[0], -6.0);
        assert!(SceneStore::new().world_aabb(RevisionView::New) == Aabb3::EMPTY);
    }

    #[test]
    fn explode_defaults_to_collapsed_and_is_bit_identical() {
        let s = small_store(RevisionView::Overlay);
        assert_eq!(s.explode(), ExplodeSpec::default());
        assert_eq!(s.exploded_worlds().len(), s.instances().len());
        for (i, r) in s.instances().iter().enumerate() {
            assert_eq!(
                s.exploded_world(r.instance_id).unwrap().to_cols_array(),
                r.world.to_cols_array(),
                "index {i} must be untouched at amount 0"
            );
            assert_eq!(s.exploded_worlds()[i], r.world);
        }
        assert_eq!(s.exploded_scene_aabb(), s.world_aabb(RevisionView::Overlay));
        // An empty store has no entries and no bounds.
        let empty = SceneStore::new();
        assert!(empty.exploded_worlds().is_empty());
        assert_eq!(empty.exploded_scene_aabb(), Aabb3::EMPTY);
        assert_eq!(empty.exploded_world(InstanceId(1)), None);
        assert_eq!(empty.exploded_world_aabb(InstanceId(1)), None);
    }

    #[test]
    fn draw_boxes_cover_the_pick_boxes_and_follow_explode() {
        let mut s = small_store(RevisionView::Overlay);
        let covers = |outer: &Aabb3, inner: &Aabb3| {
            (0..3).all(|k| outer.min[k] <= inner.min[k] && outer.max[k] >= inner.max[k])
        };
        let check = |s: &SceneStore| {
            for r in s.instances() {
                let draw = s.exploded_draw_aabb(r.instance_id).unwrap();
                assert!(covers(
                    &draw,
                    &s.exploded_world_aabb(r.instance_id).unwrap()
                ));
            }
            assert!(covers(
                &s.exploded_draw_scene_aabb(),
                &s.exploded_scene_aabb()
            ));
        };
        check(&s);
        let before = s.exploded_draw_scene_aabb();
        let p = s.pick_revision();
        s.set_explode(ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Radial).unwrap())
            .unwrap();
        assert!(s.pick_revision() > p);
        check(&s);
        assert_ne!(s.exploded_draw_scene_aabb(), before);
        s.set_explode(ExplodeSpec::default()).unwrap();
        assert_eq!(s.exploded_draw_scene_aabb(), before);
        assert_eq!(SceneStore::new().exploded_draw_scene_aabb(), Aabb3::EMPTY);
        assert_eq!(SceneStore::new().exploded_draw_aabb(InstanceId(1)), None);
    }

    #[test]
    fn set_explode_is_idempotent_and_bumps_pick_revision_once() {
        let mut s = small_store(RevisionView::New);
        let p = s.pick_revision();
        s.set_explode(ExplodeSpec::default()).unwrap();
        assert_eq!(s.pick_revision(), p, "equal spec must not bump");
        let spec = ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Axial).unwrap();
        s.set_explode(spec).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(p.0 + 1));
        assert_eq!(s.explode(), spec);
        s.set_explode(spec).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(p.0 + 1), "idempotent");
        let other = ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Radial).unwrap();
        s.set_explode(other).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(p.0 + 2));
        assert_eq!(s.explode(), other);
    }

    /// Defect 1 (HIGH): the public `ExplodeSpec::amount` field lets a caller
    /// build a spec that never went through `ExplodeSpec::new`. `set_explode`
    /// is the single choke point and must reject non-finite amounts without
    /// touching state, and clamp finite out-of-range values.
    #[test]
    fn set_explode_rejects_non_finite_and_clamps_out_of_range() {
        let mut s = small_store(RevisionView::New);
        s.set_explode(ExplodeSpec::new(0.25, bc_viewport_types::ExplodeMode::Axial).unwrap())
            .unwrap();
        let (stored, pick) = (s.explode(), s.pick_revision());
        let before: Vec<[f32; 16]> = s
            .exploded_worlds()
            .iter()
            .map(|m| m.to_cols_array())
            .collect();

        // Struct literals bypass `new`, which is exactly the reported hole.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for mode in [
                bc_viewport_types::ExplodeMode::Axial,
                bc_viewport_types::ExplodeMode::Radial,
            ] {
                let spec = ExplodeSpec { amount: bad, mode };
                assert_eq!(
                    s.set_explode(spec),
                    Err(SceneError::Explode(
                        bc_viewport_types::ExplodeError::NonFiniteAmount
                    )),
                    "amount {bad} / {mode:?} must be rejected"
                );
                assert_eq!(s.explode(), stored, "rejection must not change spec");
                assert_eq!(s.pick_revision(), pick, "rejection must not bump");
                let after: Vec<[f32; 16]> = s
                    .exploded_worlds()
                    .iter()
                    .map(|m| m.to_cols_array())
                    .collect();
                assert_eq!(after, before, "rejection must not change transforms");
                assert!(after.iter().flatten().all(|v| v.is_finite()));
            }
        }

        // Finite out-of-range values are clamped through `ExplodeSpec::new`.
        for (given, expected) in [(1.5_f32, 1.0_f32), (-0.5, 0.0), (-0.0, 0.0)] {
            let mut fresh = small_store(RevisionView::New);
            fresh
                .set_explode(ExplodeSpec {
                    amount: given,
                    mode: bc_viewport_types::ExplodeMode::Axial,
                })
                .unwrap();
            assert_eq!(
                fresh.explode().amount,
                expected,
                "amount {given} must be stored clamped"
            );
            assert_eq!(
                fresh.explode().amount,
                ExplodeSpec::new(given, bc_viewport_types::ExplodeMode::Axial)
                    .unwrap()
                    .amount,
                "clamping must reuse the ExplodeSpec::new rule"
            );
            for r in fresh.instances() {
                let m = fresh.exploded_world(r.instance_id).unwrap();
                assert!(
                    m.to_cols_array().iter().all(|v| v.is_finite()),
                    "clamped amount {given} must keep transforms finite"
                );
            }
        }
        // 1.5 clamps to full separation: equal to an exact 1.0 request.
        let mut clamped = small_store(RevisionView::New);
        clamped
            .set_explode(ExplodeSpec {
                amount: 1.5,
                mode: bc_viewport_types::ExplodeMode::Axial,
            })
            .unwrap();
        let mut exact = small_store(RevisionView::New);
        exact
            .set_explode(ExplodeSpec::new(1.0, bc_viewport_types::ExplodeMode::Axial).unwrap())
            .unwrap();
        assert_eq!(clamped.exploded_worlds(), exact.exploded_worlds());
        // A clamped equal spec is idempotent (no extra revision bump).
        let p = clamped.pick_revision();
        clamped
            .set_explode(ExplodeSpec::new(1.0, bc_viewport_types::ExplodeMode::Axial).unwrap())
            .unwrap();
        assert_eq!(clamped.pick_revision(), p);
    }

    /// The interpolator must stay total for non-finite scene data too, even
    /// though `SceneStore::load` rejects it: no NaN may reach a matrix.
    #[test]
    fn interpolator_zeroes_non_finite_axes_and_centres() {
        for mode in [
            bc_viewport_types::ExplodeMode::Axial,
            bc_viewport_types::ExplodeMode::Radial,
        ] {
            let spec = ExplodeSpec::new(1.0, mode).unwrap();
            let i = crate::explode::ExplodeInterpolator::new(spec, Vec3::new(1.0, 2.0, 3.0));
            for axis in [
                [f32::NAN, 0.0, 0.0],
                [0.0, f32::INFINITY, 0.0],
                [f32::NEG_INFINITY; 3],
            ] {
                assert_eq!(i.offset(Vec3::ZERO, axis), Vec3::ZERO, "{mode:?} axis");
            }
            for center in [
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::new(0.0, f32::INFINITY, 0.0),
            ] {
                assert_eq!(
                    i.offset(center, [1.0, 0.0, 0.0]),
                    Vec3::ZERO,
                    "{mode:?} centre"
                );
            }
            let world = Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0));
            let moved = i.world(world, Vec3::ZERO, [f32::NAN; 3]);
            assert_eq!(moved, world, "{mode:?}: a bad axis must be a no-op");
            assert!(moved.to_cols_array().iter().all(|v| v.is_finite()));
        }
        // A NaN amount in a struct-literal spec also collapses to no movement.
        let bad = crate::explode::ExplodeInterpolator::new(
            ExplodeSpec {
                amount: f32::NAN,
                mode: bc_viewport_types::ExplodeMode::Axial,
            },
            Vec3::ZERO,
        );
        assert_eq!(bad.offset(Vec3::ONE, [1.0, 0.0, 0.0]), Vec3::ZERO);
        assert_eq!(
            bad.world(Mat4::IDENTITY, Vec3::ONE, [1.0, 0.0, 0.0]),
            Mat4::IDENTITY
        );
    }

    #[test]
    fn new_load_resets_explode_to_default() {
        let mut s = small_store(RevisionView::New);
        s.set_explode(ExplodeSpec::new(1.0, bc_viewport_types::ExplodeMode::Radial).unwrap())
            .unwrap();
        s.load(small_scene()).unwrap();
        assert_eq!(s.explode(), ExplodeSpec::default());
        for r in s.instances() {
            assert_eq!(s.exploded_world(r.instance_id), Some(r.world));
        }
    }

    #[test]
    fn axial_and_radial_move_the_small_scene_deterministically() {
        let mut s = small_store(RevisionView::Overlay);
        // Body AABBs are the unit square in z = 0, so the world AABB centre of
        // instance 1 is (0.5, 0.5, 0). `explode_axis` is (0, 0, 10).
        let axial = ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Axial).unwrap();
        s.set_explode(axial).unwrap();
        let moved = s.exploded_world(InstanceId(1)).unwrap();
        assert_eq!(moved.w_axis.truncate(), Vec3::new(0.0, 0.0, 5.0));
        assert!(moved.determinant() == s.instances()[0].world.determinant());

        // Radial: instance 1 sits at the assembly centre on x/y, so only the
        // z spread of the mirror/rotation occurrences can pull it out; every
        // offset must stay finite and the assembly centre must not drift.
        let center = s.assembly_center();
        s.set_explode(ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Radial).unwrap())
            .unwrap();
        assert!(s.assembly_center() == center, "centre is unexploded");
        for r in s.instances() {
            let w = s.exploded_world(r.instance_id).unwrap();
            assert!(w.to_cols_array().iter().all(|v| v.is_finite()));
            assert!(s.exploded_world_aabb(r.instance_id).unwrap().is_valid());
        }
        // Instance 2 is mirrored: the flag and the determinant sign survive.
        let mirrored = s.exploded_world(InstanceId(2)).unwrap();
        assert!(mirrored.determinant() < 0.0);
        assert!(
            s.visibility()
                .flag(InstanceId(2))
                .unwrap()
                .contains(RenderFlags::MIRRORED)
        );
        // Determinism: rebuilding the same spec reproduces the table.
        let first = s.exploded_worlds().to_vec();
        s.set_explode(ExplodeSpec::default()).unwrap();
        s.set_explode(ExplodeSpec::new(0.5, bc_viewport_types::ExplodeMode::Radial).unwrap())
            .unwrap();
        assert_eq!(s.exploded_worlds(), first.as_slice());
    }
}
