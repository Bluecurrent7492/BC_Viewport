// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Per-instance `RenderFlags` table and deterministic batch partition.
//!
//! The GPU-facing state is one orthogonal `RenderFlags` word per instance.
//! Extra state records user hides and isolation membership independently of
//! selection. Hidden wins over isolated: hiding the last isolated member leaves
//! isolation active, with no visible members and all non-members still ghosted
//! (or isolation-hidden in Hide mode). Showing a member restores its isolated
//! status; showing a non-member restores its ghost/isolation-hidden status.
//! Only `show_all`, reset, or a new isolation request clears/replaces membership.
//! The ID-based `hide`/`show`/`isolate_ids` APIs apply these rules explicitly.
//! Legacy selection-based operations retain their original flag semantics:
//! isolation skips user-hidden IDs for flags, preserving even a hidden hover.
//! HEAD's isolation-changing methods are `isolate_ghost` and `isolate_hide`
//! (via `isolate`): a successful request replaces membership with exactly the
//! current selection for ALL IDs, including user-hidden IDs. Empty selection
//! remains a no-op. HEAD's isolation-clearing methods, `show_all` and
//! `reset_inspection_state`, clear membership too. The additive `isolate_ids`
//! replaces membership even for an empty set; `hide`/`show` never replace it.

use super::mesh::BodyMeshData;
use super::tree::InstanceRecord;
use bc_viewport_types::{BodyDefId, InstanceId, RenderFlags, RevisionTag};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsolateMode {
    /// Non-members stay drawn as `GHOST`.
    Ghost,
    /// Non-members lose `VISIBLE`.
    Hide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisibilityError {
    UnknownInstance(InstanceId),
    NotInRevisionView(InstanceId),
    NotVisible(InstanceId),
}

impl core::fmt::Display for VisibilityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VisibilityError {}

/// Instances of one body definition drawn together (one instanced draw).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceBatch {
    pub body_def_id: BodyDefId,
    pub instances: Vec<InstanceId>,
}

/// Physically separated batches. Every visible instance is in
/// exactly one list; closed solids and open shells never share a list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchPartition {
    pub opaque_closed: Vec<InstanceBatch>,
    pub opaque_open: Vec<InstanceBatch>,
    pub section_excluded_closed: Vec<InstanceBatch>,
    pub section_excluded_open: Vec<InstanceBatch>,
    pub ghost: Vec<InstanceBatch>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibilityStyleTable {
    flags: Vec<RenderFlags>,
    body: Vec<BodyDefId>,
    in_view: Vec<bool>,
    user_hidden: Vec<bool>,
    isolation: Option<IsolateMode>,
    isolation_members: Vec<bool>,
}

const INSPECTION_BITS: RenderFlags = RenderFlags::VISIBLE
    .union(RenderFlags::GHOST)
    .union(RenderFlags::SECTION_EXCLUDE)
    .union(RenderFlags::SELECTED_PART)
    .union(RenderFlags::HOVERED_PART);

impl VisibilityStyleTable {
    /// `instances`/`bodies` must already be validated by `SceneStore::load`.
    pub(crate) fn build(
        instances: &[InstanceRecord],
        bodies: &[BodyMeshData],
        in_view: Vec<bool>,
    ) -> Self {
        let flags = instances
            .iter()
            .zip(&in_view)
            .map(|(r, &shown)| {
                let mut f = RenderFlags::EMPTY;
                f.set(RenderFlags::VISIBLE, shown);
                f.set(
                    RenderFlags::CLOSED_SOLID,
                    bodies[r.body_def_id.0 as usize].is_closed_solid(),
                );
                f.set(RenderFlags::MIRRORED, r.is_mirrored);
                f.set(RenderFlags::REV_OLD, r.rev_tag == RevisionTag::Old);
                f.set(RenderFlags::REV_NEW, r.rev_tag == RevisionTag::New);
                f.set_diff_tag(r.diff_tag);
                f
            })
            .collect();
        Self {
            flags,
            body: instances.iter().map(|r| r.body_def_id).collect(),
            user_hidden: vec![false; instances.len()],
            isolation_members: vec![false; instances.len()],
            in_view,
            isolation: None,
        }
    }

    pub fn len(&self) -> usize {
        self.flags.len()
    }

    pub fn is_empty(&self) -> bool {
        self.flags.is_empty()
    }

    /// GPU instance-buffer order (index = `InstanceId - 1`).
    pub fn flags(&self) -> &[RenderFlags] {
        &self.flags
    }

    pub fn flag(&self, id: InstanceId) -> Option<RenderFlags> {
        id.index().and_then(|i| self.flags.get(i)).copied()
    }

    pub fn isolation(&self) -> Option<IsolateMode> {
        self.isolation
    }

    /// Preserves HEAD's conservative pick-revision comparison: flags, body
    /// routing, revision-view mask, user-hidden mask and isolation mode.
    /// Persistent membership is deliberately excluded: it changes how a later
    /// edit reconciles flags, not the current render/pick state. Full `Eq`
    /// remains available for snapshots and complete-state comparisons.
    pub(crate) fn same_pick_revision_state(&self, other: &Self) -> bool {
        self.flags == other.flags
            && self.body == other.body
            && self.in_view == other.in_view
            && self.user_hidden == other.user_hidden
            && self.isolation == other.isolation
    }

    pub fn is_in_view(&self, id: InstanceId) -> bool {
        id.index()
            .and_then(|i| self.in_view.get(i))
            .copied()
            .unwrap_or(false)
    }

    pub fn selected(&self) -> Vec<InstanceId> {
        self.ids_where(|f| f.contains(RenderFlags::SELECTED_PART))
    }

    pub fn visible_count(&self) -> usize {
        self.flags
            .iter()
            .filter(|f| f.contains(RenderFlags::VISIBLE))
            .count()
    }

    fn ids_where(&self, pred: impl Fn(RenderFlags) -> bool) -> Vec<InstanceId> {
        self.flags
            .iter()
            .enumerate()
            .filter(|(_, f)| pred(**f))
            .map(|(i, _)| InstanceId(i as u32 + 1))
            .collect()
    }

    fn index_of(&self, id: InstanceId) -> Result<usize, VisibilityError> {
        let i = id
            .index()
            .filter(|i| *i < self.flags.len())
            .ok_or(VisibilityError::UnknownInstance(id))?;
        if !self.in_view[i] {
            return Err(VisibilityError::NotInRevisionView(id));
        }
        Ok(i)
    }

    /// Replaces the selection. Hidden instances cannot be selected. All-or-nothing.
    pub fn set_selection(&mut self, ids: &[InstanceId]) -> Result<(), VisibilityError> {
        let mut idx = Vec::with_capacity(ids.len());
        for &id in ids {
            let i = self.index_of(id)?;
            if !self.flags[i].contains(RenderFlags::VISIBLE) {
                return Err(VisibilityError::NotVisible(id));
            }
            idx.push(i);
        }
        for f in &mut self.flags {
            f.remove(RenderFlags::SELECTED_PART);
        }
        for i in idx {
            self.flags[i].insert(RenderFlags::SELECTED_PART);
        }
        Ok(())
    }

    pub fn clear_selection(&mut self) {
        for f in &mut self.flags {
            f.remove(RenderFlags::SELECTED_PART);
        }
    }

    pub fn set_hovered(&mut self, id: Option<InstanceId>) -> Result<(), VisibilityError> {
        let target = id.map(|id| self.index_of(id)).transpose()?;
        for (i, f) in self.flags.iter_mut().enumerate() {
            f.set(RenderFlags::HOVERED_PART, Some(i) == target);
        }
        Ok(())
    }

    fn indices(&self, ids: &[InstanceId]) -> Result<Vec<usize>, VisibilityError> {
        ids.iter().map(|&id| self.index_of(id)).collect()
    }

    fn apply_visibility(&mut self, i: usize) {
        let member = self.isolation_members[i];
        let ghost = self.isolation == Some(IsolateMode::Ghost) && !member;
        let visible = self.in_view[i]
            && !self.user_hidden[i]
            && (self.isolation.is_none() || member || ghost);
        let f = &mut self.flags[i];
        f.set(RenderFlags::VISIBLE, visible);
        f.set(RenderFlags::GHOST, visible && ghost);
        if !visible {
            f.remove(RenderFlags::SELECTED_PART | RenderFlags::HOVERED_PART);
        }
    }

    /// User-hides IDs without changing isolation membership. All-or-nothing;
    /// empty IDs and already hidden IDs are no-ops.
    pub fn hide(&mut self, ids: &[InstanceId]) -> Result<(), VisibilityError> {
        for i in self.indices(ids)? {
            self.user_hidden[i] = true;
            self.apply_visibility(i);
        }
        Ok(())
    }

    /// Clears user hides for IDs, preserving isolation. An isolated member
    /// becomes opaque; a non-member remains ghosted/hidden according to mode.
    /// All-or-nothing; empty IDs and already shown IDs are no-ops.
    pub fn show(&mut self, ids: &[InstanceId]) -> Result<(), VisibilityError> {
        for i in self.indices(ids)? {
            self.user_hidden[i] = false;
            self.apply_visibility(i);
        }
        Ok(())
    }

    /// Hides the selection and clears it. Returns `false` when nothing is selected.
    pub fn hide_selected(&mut self) -> bool {
        let mut any = false;
        for (f, hidden) in self.flags.iter_mut().zip(&mut self.user_hidden) {
            if f.contains(RenderFlags::SELECTED_PART) {
                any = true;
                *hidden = true;
                f.remove(
                    RenderFlags::VISIBLE
                        | RenderFlags::GHOST
                        | RenderFlags::SELECTED_PART
                        | RenderFlags::HOVERED_PART,
                );
            }
        }
        any
    }

    pub fn isolate_ghost(&mut self) -> bool {
        self.isolate(IsolateMode::Ghost)
    }

    pub fn isolate_hide(&mut self) -> bool {
        self.isolate(IsolateMode::Hide)
    }

    /// Isolates the current selection. Returns `false` when nothing is selected.
    fn isolate(&mut self, mode: IsolateMode) -> bool {
        if !self
            .flags
            .iter()
            .any(|f| f.contains(RenderFlags::SELECTED_PART))
        {
            return false;
        }
        for i in 0..self.flags.len() {
            // Membership is bookkeeping; the HEAD skip rule applies to flags.
            self.isolation_members[i] = self.flags[i].contains(RenderFlags::SELECTED_PART);
            if !self.in_view[i] || self.user_hidden[i] {
                continue;
            }
            let f = &mut self.flags[i];
            let member = f.contains(RenderFlags::SELECTED_PART);
            f.set(RenderFlags::VISIBLE, member || mode == IsolateMode::Ghost);
            f.set(RenderFlags::GHOST, !member && mode == IsolateMode::Ghost);
            if !f.contains(RenderFlags::VISIBLE) {
                f.remove(RenderFlags::HOVERED_PART);
            }
        }
        self.isolation = Some(mode);
        true
    }

    /// Replaces isolation membership independently of selection and user hides.
    /// Newly invisible IDs lose selection and hover.
    /// IDs may be user-hidden; membership survives until they are shown again.
    /// Empty IDs explicitly activate isolation with no members. All-or-nothing.
    pub fn isolate_ids(
        &mut self,
        ids: &[InstanceId],
        mode: IsolateMode,
    ) -> Result<(), VisibilityError> {
        let indices = self.indices(ids)?;
        self.isolation_members.fill(false);
        for i in indices {
            self.isolation_members[i] = true;
        }
        self.isolation = Some(mode);
        for i in 0..self.flags.len() {
            self.apply_visibility(i);
        }
        Ok(())
    }

    /// Clears user hides and isolation; selection and section exclusion stay.
    pub fn show_all(&mut self) {
        for i in 0..self.flags.len() {
            if self.in_view[i] {
                self.user_hidden[i] = false;
                self.flags[i].insert(RenderFlags::VISIBLE);
                self.flags[i].remove(RenderFlags::GHOST);
            }
        }
        self.isolation = None;
        self.isolation_members.fill(false);
    }

    /// Marks instances as excluded from section clipping (extension hook data).
    pub fn set_section_exclude(
        &mut self,
        ids: &[InstanceId],
        exclude: bool,
    ) -> Result<(), VisibilityError> {
        let idx = ids
            .iter()
            .map(|&id| self.index_of(id))
            .collect::<Result<Vec<_>, _>>()?;
        for i in idx {
            self.flags[i].set(RenderFlags::SECTION_EXCLUDE, exclude);
        }
        Ok(())
    }

    /// Back to the freshly loaded state: everything in view visible, no
    /// isolation, selection, hover or section exclusion. Data bits are kept.
    pub fn reset_inspection_state(&mut self) {
        for i in 0..self.flags.len() {
            self.user_hidden[i] = false;
            self.flags[i].remove(INSPECTION_BITS);
            self.flags[i].set(RenderFlags::VISIBLE, self.in_view[i]);
        }
        self.isolation = None;
        self.isolation_members.fill(false);
    }

    /// Deterministic partition (body id ascending, instance id ascending).
    pub fn partition_batches(&self) -> BatchPartition {
        type Groups = BTreeMap<BodyDefId, Vec<InstanceId>>;
        let mut lists: [Groups; 5] = Default::default();
        for (i, f) in self.flags.iter().enumerate() {
            if !f.contains(RenderFlags::VISIBLE) {
                continue;
            }
            let closed = f.contains(RenderFlags::CLOSED_SOLID);
            let slot = if f.contains(RenderFlags::GHOST) {
                4
            } else if f.contains(RenderFlags::SECTION_EXCLUDE) {
                if closed { 2 } else { 3 }
            } else if closed {
                0
            } else {
                1
            };
            lists[slot]
                .entry(self.body[i])
                .or_default()
                .push(InstanceId(i as u32 + 1));
        }
        let [a, b, c, d, e] = lists.map(|g| {
            g.into_iter()
                .map(|(body_def_id, instances)| InstanceBatch {
                    body_def_id,
                    instances,
                })
                .collect::<Vec<_>>()
        });
        BatchPartition {
            opaque_closed: a,
            opaque_open: b,
            section_excluded_closed: c,
            section_excluded_open: d,
            ghost: e,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::store::RevisionView;
    use crate::scene::test_support::small_store;

    fn ids(v: &[u32]) -> Vec<InstanceId> {
        v.iter().map(|i| InstanceId(*i)).collect()
    }

    #[test]
    fn base_flags_encode_data_bits() {
        let s = small_store(RevisionView::Overlay);
        let t = s.visibility();
        let f2 = t.flag(InstanceId(2)).unwrap();
        assert!(f2.contains(
            RenderFlags::VISIBLE
                | RenderFlags::CLOSED_SOLID
                | RenderFlags::MIRRORED
                | RenderFlags::REV_OLD
        ));
        assert_eq!(f2.diff_tag(), bc_viewport_types::DiffTag::Removed);
        let f3 = t.flag(InstanceId(3)).unwrap();
        assert!(f3.contains(RenderFlags::REV_NEW));
        assert!(!f3.contains(RenderFlags::CLOSED_SOLID), "open shell");
        assert_eq!(t.flag(InstanceId(0)), None);
        assert_eq!(t.flag(InstanceId(5)), None);
    }

    #[test]
    fn hide_isolate_show_all_cycle() {
        let mut s = small_store(RevisionView::Overlay);
        let t = s.visibility_mut_for_test();
        assert!(!t.hide_selected(), "no selection -> no-op");
        t.set_selection(&ids(&[1])).unwrap();
        assert!(t.hide_selected());
        assert!(
            !t.flag(InstanceId(1))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        assert!(t.selected().is_empty());
        assert_eq!(
            t.set_selection(&ids(&[1])),
            Err(VisibilityError::NotVisible(InstanceId(1)))
        );

        t.set_selection(&ids(&[3])).unwrap();
        assert!(t.isolate_ghost());
        assert_eq!(t.isolation(), Some(IsolateMode::Ghost));
        let f = |t: &VisibilityStyleTable, i| t.flag(InstanceId(i)).unwrap();
        assert!(f(t, 3).contains(RenderFlags::VISIBLE) && !f(t, 3).contains(RenderFlags::GHOST));
        assert!(f(t, 2).contains(RenderFlags::VISIBLE | RenderFlags::GHOST));
        assert!(
            !f(t, 1).contains(RenderFlags::VISIBLE),
            "user hide survives isolation"
        );

        assert!(t.isolate_hide());
        assert!(!f(t, 2).contains(RenderFlags::VISIBLE) && !f(t, 2).contains(RenderFlags::GHOST));
        // Re-isolating as ghost brings isolation-hidden (not user-hidden) back.
        assert!(t.isolate_ghost());
        assert!(f(t, 2).contains(RenderFlags::GHOST));
        assert!(!f(t, 1).contains(RenderFlags::VISIBLE));

        t.show_all();
        assert_eq!(t.isolation(), None);
        assert_eq!(t.visible_count(), 4);
        assert!(t.flags().iter().all(|f| !f.contains(RenderFlags::GHOST)));
        assert_eq!(t.selected(), ids(&[3]), "show_all keeps selection");
    }

    #[test]
    fn legacy_isolation_preserves_hover_on_a_user_hidden_instance() {
        for ghost in [true, false] {
            let mut s = small_store(RevisionView::Overlay);
            let t = s.visibility_mut_for_test();
            // HEAD isolate skips user-hidden B; HEAD show_all changes only
            // VISIBLE/GHOST. Thus B returns with its original data bits + hover.
            let expected = t.flag(InstanceId(2)).unwrap() | RenderFlags::HOVERED_PART;
            t.set_selection(&ids(&[2])).unwrap();
            assert!(t.hide_selected());
            t.set_hovered(Some(InstanceId(2))).unwrap();
            t.set_selection(&ids(&[1])).unwrap();
            assert!(if ghost {
                t.isolate_ghost()
            } else {
                t.isolate_hide()
            });
            let mut hidden_expected = expected;
            hidden_expected.remove(RenderFlags::VISIBLE);
            assert_eq!(t.flag(InstanceId(2)), Some(hidden_expected));
            t.show_all();
            assert_eq!(t.flag(InstanceId(2)), Some(expected));
            assert_eq!(t.selected(), ids(&[1]));
        }
    }

    #[derive(Debug)]
    enum LegacyOp {
        Select(Vec<InstanceId>),
        ClearSelection,
        Hover(Option<InstanceId>),
        HideSelected,
        IsolateGhost,
        IsolateHide,
        ShowAll,
        SectionExclude(Vec<InstanceId>, bool),
        Reset,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum LegacyOutcome {
        Unit,
        Changed(bool),
        Validated(Result<(), VisibilityError>),
    }

    impl LegacyOp {
        fn apply(&self, table: &mut VisibilityStyleTable) -> LegacyOutcome {
            match self {
                Self::Select(ids) => LegacyOutcome::Validated(table.set_selection(ids)),
                Self::ClearSelection => {
                    table.clear_selection();
                    LegacyOutcome::Unit
                }
                Self::Hover(id) => LegacyOutcome::Validated(table.set_hovered(*id)),
                Self::HideSelected => LegacyOutcome::Changed(table.hide_selected()),
                Self::IsolateGhost => LegacyOutcome::Changed(table.isolate_ghost()),
                Self::IsolateHide => LegacyOutcome::Changed(table.isolate_hide()),
                Self::ShowAll => {
                    table.show_all();
                    LegacyOutcome::Unit
                }
                Self::SectionExclude(ids, exclude) => {
                    LegacyOutcome::Validated(table.set_section_exclude(ids, *exclude))
                }
                Self::Reset => {
                    table.reset_inspection_state();
                    LegacyOutcome::Unit
                }
            }
        }
    }

    // Independent reference transcribed from git show HEAD:.../visibility.rs.
    // It has only HEAD's state and operations: no persistent-membership API or
    // calls into VisibilityStyleTable mutation/validation helpers.
    #[derive(Clone, PartialEq, Eq)]
    struct HeadVisibility {
        flags: Vec<RenderFlags>,
        body: Vec<BodyDefId>,
        in_view: Vec<bool>,
        user_hidden: Vec<bool>,
        isolation: Option<IsolateMode>,
    }

    impl HeadVisibility {
        fn build(
            instances: &[InstanceRecord],
            bodies: &[BodyMeshData],
            in_view: Vec<bool>,
        ) -> Self {
            let flags = instances
                .iter()
                .zip(&in_view)
                .map(|(r, &shown)| {
                    let mut f = RenderFlags::EMPTY;
                    f.set(RenderFlags::VISIBLE, shown);
                    f.set(
                        RenderFlags::CLOSED_SOLID,
                        bodies[r.body_def_id.0 as usize].is_closed_solid(),
                    );
                    f.set(RenderFlags::MIRRORED, r.is_mirrored);
                    f.set(RenderFlags::REV_OLD, r.rev_tag == RevisionTag::Old);
                    f.set(RenderFlags::REV_NEW, r.rev_tag == RevisionTag::New);
                    f.set_diff_tag(r.diff_tag);
                    f
                })
                .collect();
            Self {
                flags,
                body: instances.iter().map(|r| r.body_def_id).collect(),
                user_hidden: vec![false; instances.len()],
                in_view,
                isolation: None,
            }
        }

        fn index_of(&self, id: InstanceId) -> Result<usize, VisibilityError> {
            let i =
                id.0.checked_sub(1)
                    .map(|i| i as usize)
                    .filter(|&i| i < self.flags.len())
                    .ok_or(VisibilityError::UnknownInstance(id))?;
            if !self.in_view[i] {
                return Err(VisibilityError::NotInRevisionView(id));
            }
            Ok(i)
        }

        fn apply(&mut self, op: &LegacyOp) -> LegacyOutcome {
            match op {
                LegacyOp::Select(ids) => {
                    let mut indices = Vec::new();
                    for &id in ids {
                        let i = match self.index_of(id) {
                            Ok(i) => i,
                            Err(e) => return LegacyOutcome::Validated(Err(e)),
                        };
                        if !self.flags[i].contains(RenderFlags::VISIBLE) {
                            return LegacyOutcome::Validated(Err(VisibilityError::NotVisible(id)));
                        }
                        indices.push(i);
                    }
                    for f in &mut self.flags {
                        f.remove(RenderFlags::SELECTED_PART);
                    }
                    for i in indices {
                        self.flags[i].insert(RenderFlags::SELECTED_PART);
                    }
                    LegacyOutcome::Validated(Ok(()))
                }
                LegacyOp::ClearSelection => {
                    for f in &mut self.flags {
                        f.remove(RenderFlags::SELECTED_PART);
                    }
                    LegacyOutcome::Unit
                }
                LegacyOp::Hover(id) => {
                    let target = match id.map(|id| self.index_of(id)).transpose() {
                        Ok(i) => i,
                        Err(e) => return LegacyOutcome::Validated(Err(e)),
                    };
                    for (i, f) in self.flags.iter_mut().enumerate() {
                        f.set(RenderFlags::HOVERED_PART, Some(i) == target);
                    }
                    LegacyOutcome::Validated(Ok(()))
                }
                LegacyOp::HideSelected => {
                    let mut any = false;
                    for (f, hidden) in self.flags.iter_mut().zip(&mut self.user_hidden) {
                        if f.contains(RenderFlags::SELECTED_PART) {
                            any = true;
                            *hidden = true;
                            f.remove(
                                RenderFlags::VISIBLE
                                    | RenderFlags::GHOST
                                    | RenderFlags::SELECTED_PART
                                    | RenderFlags::HOVERED_PART,
                            );
                        }
                    }
                    LegacyOutcome::Changed(any)
                }
                LegacyOp::IsolateGhost | LegacyOp::IsolateHide => {
                    if !self
                        .flags
                        .iter()
                        .any(|f| f.contains(RenderFlags::SELECTED_PART))
                    {
                        return LegacyOutcome::Changed(false);
                    }
                    let mode = if matches!(op, LegacyOp::IsolateGhost) {
                        IsolateMode::Ghost
                    } else {
                        IsolateMode::Hide
                    };
                    for i in 0..self.flags.len() {
                        if !self.in_view[i] || self.user_hidden[i] {
                            continue;
                        }
                        let f = &mut self.flags[i];
                        let member = f.contains(RenderFlags::SELECTED_PART);
                        f.set(RenderFlags::VISIBLE, member || mode == IsolateMode::Ghost);
                        f.set(RenderFlags::GHOST, !member && mode == IsolateMode::Ghost);
                        if !f.contains(RenderFlags::VISIBLE) {
                            f.remove(RenderFlags::HOVERED_PART);
                        }
                    }
                    self.isolation = Some(mode);
                    LegacyOutcome::Changed(true)
                }
                LegacyOp::ShowAll => {
                    for i in 0..self.flags.len() {
                        if self.in_view[i] {
                            self.user_hidden[i] = false;
                            self.flags[i].insert(RenderFlags::VISIBLE);
                            self.flags[i].remove(RenderFlags::GHOST);
                        }
                    }
                    self.isolation = None;
                    LegacyOutcome::Unit
                }
                LegacyOp::SectionExclude(ids, exclude) => {
                    let indices = match ids
                        .iter()
                        .map(|&id| self.index_of(id))
                        .collect::<Result<Vec<_>, _>>()
                    {
                        Ok(indices) => indices,
                        Err(e) => return LegacyOutcome::Validated(Err(e)),
                    };
                    for i in indices {
                        self.flags[i].set(RenderFlags::SECTION_EXCLUDE, *exclude);
                    }
                    LegacyOutcome::Validated(Ok(()))
                }
                LegacyOp::Reset => {
                    // Explicit HEAD inspection mask, independent of the live
                    // implementation's reset constant.
                    let inspection = RenderFlags::VISIBLE
                        | RenderFlags::GHOST
                        | RenderFlags::SECTION_EXCLUDE
                        | RenderFlags::SELECTED_PART
                        | RenderFlags::HOVERED_PART;
                    for i in 0..self.flags.len() {
                        self.user_hidden[i] = false;
                        self.flags[i].remove(inspection);
                        self.flags[i].set(RenderFlags::VISIBLE, self.in_view[i]);
                    }
                    self.isolation = None;
                    LegacyOutcome::Unit
                }
            }
        }
    }

    #[test]
    fn legacy_operations_match_head_over_4096_deterministic_steps() {
        use crate::scene::test_support::{small_bodies, small_instances};
        const COUNT: usize = 16;
        let base = small_instances();
        let instances: Vec<_> = (0..COUNT)
            .map(|i| {
                let mut r = base[i % base.len()].clone();
                r.instance_id = InstanceId(i as u32 + 1);
                r
            })
            .collect();
        let bodies = small_bodies();
        // Thirteen in-view instances plus three revision-excluded instances.
        let in_view: Vec<_> = (0..COUNT).map(|i| i % 5 != 4).collect();
        let mut table = VisibilityStyleTable::build(&instances, &bodies, in_view.clone());
        let mut reference = HeadVisibility::build(&instances, &bodies, in_view);
        let mut rng = 0x57_1e_9a_c3_42_06_18_dbu64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let mut counts = [0usize; 9];
        let candidates = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16];
        let mut member = InstanceId(1);
        let mut hidden = InstanceId(2);
        for step in 0..4096 {
            let kind = next() as usize % counts.len();
            let phase = step % 64;
            // Seeded legacy-only scenarios keep hidden-hover/re-isolation
            // interactions represented even amid random reset/invalid requests.
            if phase == 0 {
                let index = next() as usize % candidates.len();
                hidden = InstanceId(candidates[index]);
                member = InstanceId(candidates[(index + 1) % candidates.len()]);
            }
            if phase > 6 {
                counts[kind] += 1;
            }
            let op = match phase {
                0 => LegacyOp::ShowAll,
                1 => LegacyOp::Select(vec![hidden]),
                2 => LegacyOp::HideSelected,
                3 => LegacyOp::Hover(Some(hidden)),
                4 => LegacyOp::Select(vec![member]),
                5 => {
                    if next() % 2 == 0 {
                        LegacyOp::IsolateGhost
                    } else {
                        LegacyOp::IsolateHide
                    }
                }
                6 => LegacyOp::ShowAll,
                _ => match kind {
                    0 | 7 => {
                        let count = next() % 4;
                        let ids = (0..count)
                            .map(|_| InstanceId(next() % (COUNT as u32 + 3)))
                            .collect();
                        if kind == 0 {
                            LegacyOp::Select(ids)
                        } else {
                            LegacyOp::SectionExclude(ids, next() % 2 == 0)
                        }
                    }
                    1 => LegacyOp::ClearSelection,
                    2 => LegacyOp::Hover(if next() % 5 == 0 {
                        None
                    } else {
                        Some(InstanceId(next() % (COUNT as u32 + 3)))
                    }),
                    3 => LegacyOp::HideSelected,
                    4 => LegacyOp::IsolateGhost,
                    5 => LegacyOp::IsolateHide,
                    6 => LegacyOp::ShowAll,
                    8 => LegacyOp::Reset,
                    _ => unreachable!(),
                },
            };
            assert_eq!(
                op.apply(&mut table),
                reference.apply(&op),
                "result at step {step}: {op:?}"
            );
            assert_eq!(table.flags, reference.flags, "flags at step {step}: {op:?}");
            assert_eq!(table.body, reference.body, "body table at step {step}");
            assert_eq!(
                table.in_view, reference.in_view,
                "revision view at step {step}"
            );
            assert_eq!(
                table.user_hidden, reference.user_hidden,
                "user hides at step {step}: {op:?}"
            );
            assert_eq!(
                table.isolation, reference.isolation,
                "isolation at step {step}: {op:?}"
            );
        }
        assert!(counts.iter().all(|&count| count > 0));
    }

    #[test]
    fn hide_and_show_preserve_membership_even_without_visible_members() {
        for mode in [IsolateMode::Ghost, IsolateMode::Hide] {
            let mut s = small_store(RevisionView::Overlay);
            let t = s.visibility_mut_for_test();
            t.isolate_ids(&ids(&[1]), mode).unwrap();
            t.set_selection(&ids(&[1])).unwrap();
            assert!(t.hide_selected());
            assert_eq!(t.isolation(), Some(mode));
            assert!(
                !t.flag(InstanceId(1))
                    .unwrap()
                    .contains(RenderFlags::VISIBLE)
            );
            for id in [2, 3, 4] {
                let f = t.flag(InstanceId(id)).unwrap();
                assert_eq!(f.contains(RenderFlags::VISIBLE), mode == IsolateMode::Ghost);
                assert_eq!(f.contains(RenderFlags::GHOST), mode == IsolateMode::Ghost);
            }
            t.show(&ids(&[1])).unwrap();
            let f = t.flag(InstanceId(1)).unwrap();
            assert!(f.contains(RenderFlags::VISIBLE) && !f.contains(RenderFlags::GHOST));
            t.hide(&ids(&[2])).unwrap();
            assert!(
                !t.flag(InstanceId(2))
                    .unwrap()
                    .contains(RenderFlags::VISIBLE)
            );
            t.show(&ids(&[2])).unwrap();
            let f = t.flag(InstanceId(2)).unwrap();
            assert_eq!(f.contains(RenderFlags::VISIBLE), mode == IsolateMode::Ghost);
            assert_eq!(f.contains(RenderFlags::GHOST), mode == IsolateMode::Ghost);
            t.show_all();
            assert_eq!(t.isolation(), None);
            assert!(
                t.flags()
                    .iter()
                    .all(|f| f.contains(RenderFlags::VISIBLE) && !f.contains(RenderFlags::GHOST))
            );
            assert_partition_invariants(t);
        }
    }

    #[test]
    fn legacy_reisolation_replaces_hidden_members_before_show() {
        for mode in [IsolateMode::Ghost, IsolateMode::Hide] {
            let mut s = small_store(RevisionView::Overlay);
            let t = s.visibility_mut_for_test();
            t.isolate_ids(&ids(&[1]), IsolateMode::Ghost).unwrap();
            t.hide(&ids(&[1])).unwrap();
            t.set_selection(&ids(&[2])).unwrap();
            assert!(match mode {
                IsolateMode::Ghost => t.isolate_ghost(),
                IsolateMode::Hide => t.isolate_hide(),
            });
            t.show(&ids(&[1])).unwrap();
            let a = t.flag(InstanceId(1)).unwrap();
            assert_eq!(a.contains(RenderFlags::GHOST), mode == IsolateMode::Ghost);
            assert_eq!(a.contains(RenderFlags::VISIBLE), mode == IsolateMode::Ghost);
            assert!(
                !a.contains(RenderFlags::VISIBLE) || a.contains(RenderFlags::GHOST),
                "A is not a member of the latest legacy isolation and must not be pickable"
            );
            let b = t.flag(InstanceId(2)).unwrap();
            assert!(b.contains(RenderFlags::VISIBLE) && !b.contains(RenderFlags::GHOST));
            t.show_all();
            assert!(t.isolation_members.iter().all(|member| !member));
        }
    }

    #[test]
    fn legacy_membership_only_isolation_keeps_pick_revision() {
        let mut s = small_store(RevisionView::Overlay);
        for op in [
            LegacyOp::Select(ids(&[1, 2])),
            LegacyOp::IsolateGhost,
            LegacyOp::Select(ids(&[1])),
            LegacyOp::HideSelected,
            LegacyOp::Select(ids(&[2])),
        ] {
            s.edit_visibility(|t| op.apply(t)).unwrap();
        }
        let revision = s.pick_revision();
        let flags = s.visibility().flags().to_vec();
        let mode = s.visibility().isolation();
        assert!(s.visibility().isolation_members[0]);
        assert!(s.edit_visibility(|t| t.isolate_ghost()).unwrap());
        assert_eq!(s.visibility().flags(), flags);
        assert_eq!(s.visibility().isolation(), mode);
        assert!(
            !s.visibility().isolation_members[0],
            "membership must still be committed"
        );
        assert_eq!(
            s.pick_revision(),
            revision,
            "HEAD does not bump for this legacy re-isolation"
        );
    }

    #[test]
    fn legacy_pick_revision_matches_head_over_8192_steps() {
        use crate::scene::test_support::small_scene;
        let mut scene = small_scene();
        let base = scene.ebom.instances.clone();
        const COUNT: usize = 16;
        scene.ebom.instances = (0..COUNT)
            .map(|i| {
                let mut r = base[i % base.len()].clone();
                r.instance_id = InstanceId(i as u32 + 1);
                r
            })
            .collect();
        let mut s = crate::scene::SceneStore::new();
        s.load(scene).unwrap();
        s.set_revision_view(RevisionView::Overlay).unwrap();
        let mut reference = HeadVisibility::build(s.instances(), s.bodies(), vec![true; COUNT]);
        let mut expected_revision = s.pick_revision().0;
        let mut rng = 0x19_4e_72_ac_58_f0_23_bdu64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let mut counts = [0usize; 9];
        let mut a = InstanceId(1);
        let mut b = InstanceId(2);
        for step in 0..8192 {
            let kind = next() as usize % counts.len();
            let phase = step % 64;
            if phase == 0 {
                a = InstanceId(next() % COUNT as u32 + 1);
                b = InstanceId(a.0 % COUNT as u32 + 1);
            }
            if phase > 7 {
                counts[kind] += 1;
            }
            let op = match phase {
                0 | 7 => LegacyOp::ShowAll,
                1 => LegacyOp::Select(vec![a, b]),
                2 | 6 => LegacyOp::IsolateGhost,
                3 => LegacyOp::Select(vec![a]),
                4 => LegacyOp::HideSelected,
                5 => LegacyOp::Select(vec![b]),
                _ => match kind {
                    0 | 7 => {
                        let count = next() % 4;
                        let ids = (0..count)
                            .map(|_| InstanceId(next() % (COUNT as u32 + 3)))
                            .collect();
                        if kind == 0 {
                            LegacyOp::Select(ids)
                        } else {
                            LegacyOp::SectionExclude(ids, next() % 2 == 0)
                        }
                    }
                    1 => LegacyOp::ClearSelection,
                    2 => LegacyOp::Hover(if next() % 5 == 0 {
                        None
                    } else {
                        Some(InstanceId(next() % (COUNT as u32 + 3)))
                    }),
                    3 => LegacyOp::HideSelected,
                    4 => LegacyOp::IsolateGhost,
                    5 => LegacyOp::IsolateHide,
                    6 => LegacyOp::ShowAll,
                    8 => LegacyOp::Reset,
                    _ => unreachable!(),
                },
            };
            // HEAD store.rs compares the entire HEAD visibility table; its
            // five fields are represented by HeadVisibility's derived Eq.
            let before = reference.clone();
            let expected = reference.apply(&op);
            expected_revision += u64::from(reference != before);
            assert_eq!(
                s.edit_visibility(|t| op.apply(t)).unwrap(),
                expected,
                "return at step {step}: {op:?}"
            );
            assert_eq!(
                s.visibility().flags(),
                reference.flags,
                "flags at step {step}: {op:?}"
            );
            assert_eq!(
                s.pick_revision().0,
                expected_revision,
                "HEAD PickRevision at step {step}: {op:?}"
            );
        }
        assert!(counts.iter().all(|&count| count > 0));
    }

    #[test]
    fn mixed_membership_only_edit_defers_revision_until_show_changes_flags() {
        let mut s = small_store(RevisionView::Overlay);
        s.edit_visibility(|t| t.isolate_ids(&ids(&[1, 2]), IsolateMode::Ghost))
            .unwrap()
            .unwrap();
        s.edit_visibility(|t| t.hide(&ids(&[1]))).unwrap().unwrap();
        let revision = s.pick_revision();
        let flags = s.visibility().flags().to_vec();
        s.edit_visibility(|t| t.isolate_ids(&ids(&[2]), IsolateMode::Ghost))
            .unwrap()
            .unwrap();
        assert_eq!(s.visibility().flags(), flags);
        assert_eq!(s.visibility().isolation(), Some(IsolateMode::Ghost));
        assert!(!s.visibility().isolation_members[0]);
        assert_eq!(
            s.pick_revision(),
            revision,
            "membership alone must not invalidate picking"
        );
        s.edit_visibility(|t| t.show(&ids(&[1]))).unwrap().unwrap();
        assert_eq!(s.pick_revision().0, revision.0 + 1);
        assert!(
            s.visibility()
                .flag(InstanceId(1))
                .unwrap()
                .contains(RenderFlags::VISIBLE | RenderFlags::GHOST)
        );
        let shown = s.pick_revision();
        s.edit_visibility(|t| t.show(&ids(&[1]))).unwrap().unwrap();
        assert_eq!(s.pick_revision(), shown, "already shown: no flag changes");
    }

    #[derive(Debug)]
    enum MixedOp {
        Legacy(LegacyOp),
        Isolate(Vec<InstanceId>, IsolateMode),
        Hide(Vec<InstanceId>),
        Show(Vec<InstanceId>),
    }

    impl MixedOp {
        fn apply(&self, table: &mut VisibilityStyleTable) -> LegacyOutcome {
            match self {
                Self::Legacy(op) => op.apply(table),
                Self::Isolate(ids, mode) => LegacyOutcome::Validated(table.isolate_ids(ids, *mode)),
                Self::Hide(ids) => LegacyOutcome::Validated(table.hide(ids)),
                Self::Show(ids) => LegacyOutcome::Validated(table.show(ids)),
            }
        }
    }

    // Second model: HEAD owns legacy flag/return semantics; a set, rather than
    // the implementation's bit vector, tracks the latest committed membership.
    // Visibility is derived from the documented hidden/mode/membership rules,
    // never by calling the production visibility helpers.
    struct MixedVisibility {
        head: HeadVisibility,
        members: std::collections::BTreeSet<InstanceId>,
    }

    impl MixedVisibility {
        fn eligibility(&self, i: usize) -> (bool, bool, bool) {
            if !self.head.in_view[i] || self.head.user_hidden[i] {
                return (false, false, false);
            }
            let member = self.members.contains(&InstanceId(i as u32 + 1));
            match self.head.isolation {
                None => (true, false, true),
                Some(_) if member => (true, false, true),
                Some(IsolateMode::Ghost) => (true, true, false),
                Some(IsolateMode::Hide) => (false, false, false),
            }
        }

        fn refresh(&mut self, i: usize) {
            let (visible, ghost, _) = self.eligibility(i);
            self.head.flags[i].set(RenderFlags::VISIBLE, visible);
            self.head.flags[i].set(RenderFlags::GHOST, ghost);
            if !visible {
                self.head.flags[i].remove(RenderFlags::SELECTED_PART | RenderFlags::HOVERED_PART);
            }
        }

        fn apply(&mut self, op: &MixedOp) -> LegacyOutcome {
            let ids = match op {
                MixedOp::Legacy(op) => {
                    match op {
                        LegacyOp::IsolateGhost | LegacyOp::IsolateHide => {
                            let selection: std::collections::BTreeSet<_> = self
                                .head
                                .flags
                                .iter()
                                .enumerate()
                                .filter(|(_, f)| f.contains(RenderFlags::SELECTED_PART))
                                .map(|(i, _)| InstanceId(i as u32 + 1))
                                .collect();
                            if !selection.is_empty() {
                                self.members = selection;
                            }
                        }
                        LegacyOp::ShowAll | LegacyOp::Reset => self.members.clear(),
                        _ => {}
                    }
                    return self.head.apply(op);
                }
                MixedOp::Isolate(ids, _) | MixedOp::Hide(ids) | MixedOp::Show(ids) => ids,
            };
            let indices = match ids
                .iter()
                .map(|&id| self.head.index_of(id))
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(indices) => indices,
                Err(e) => return LegacyOutcome::Validated(Err(e)),
            };
            match op {
                MixedOp::Isolate(ids, mode) => {
                    self.members = ids.iter().copied().collect();
                    self.head.isolation = Some(*mode);
                    for i in 0..self.head.flags.len() {
                        self.refresh(i);
                    }
                }
                MixedOp::Hide(_) | MixedOp::Show(_) => {
                    for i in indices {
                        self.head.user_hidden[i] = matches!(op, MixedOp::Hide(_));
                        self.refresh(i);
                    }
                }
                MixedOp::Legacy(_) => unreachable!(),
            }
            LegacyOutcome::Validated(Ok(()))
        }
    }

    #[test]
    fn mixed_visibility_matches_rules_over_8192_deterministic_steps() {
        use crate::scene::test_support::{small_bodies, small_instances};
        const COUNT: usize = 16;
        let base = small_instances();
        let instances: Vec<_> = (0..COUNT)
            .map(|i| {
                let mut r = base[i % base.len()].clone();
                r.instance_id = InstanceId(i as u32 + 1);
                r
            })
            .collect();
        let bodies = small_bodies();
        let in_view: Vec<_> = (0..COUNT).map(|i| i % 5 != 4).collect();
        let mut table = VisibilityStyleTable::build(&instances, &bodies, in_view.clone());
        let mut reference = MixedVisibility {
            head: HeadVisibility::build(&instances, &bodies, in_view),
            members: Default::default(),
        };
        let mut rng = 0x84_31_cd_57_08_ae_29_fbu64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let mut counts = [0usize; 12];
        let candidates = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16];
        let mut a = InstanceId(1);
        let mut b = InstanceId(2);
        for step in 0..8192 {
            let kind = next() as usize % counts.len();
            let phase = step % 64;
            if phase == 0 {
                let index = next() as usize % candidates.len();
                a = InstanceId(candidates[index]);
                b = InstanceId(candidates[(index + 1) % candidates.len()]);
            }
            if phase > 6 {
                counts[kind] += 1;
            }
            let op = match phase {
                0 | 6 => MixedOp::Legacy(LegacyOp::ShowAll),
                1 => MixedOp::Isolate(vec![a], IsolateMode::Ghost),
                2 => MixedOp::Hide(vec![a]),
                3 => MixedOp::Legacy(LegacyOp::Select(vec![b])),
                4 => MixedOp::Legacy(LegacyOp::IsolateGhost),
                5 => MixedOp::Show(vec![a]),
                _ => match kind {
                    0 | 7 | 9..=11 => {
                        let count = next() % 4;
                        let ids = (0..count)
                            .map(|_| InstanceId(next() % (COUNT as u32 + 3)))
                            .collect();
                        match kind {
                            0 => MixedOp::Legacy(LegacyOp::Select(ids)),
                            7 => MixedOp::Legacy(LegacyOp::SectionExclude(ids, next() % 2 == 0)),
                            9 => MixedOp::Isolate(
                                ids,
                                if next() % 2 == 0 {
                                    IsolateMode::Ghost
                                } else {
                                    IsolateMode::Hide
                                },
                            ),
                            10 => MixedOp::Hide(ids),
                            11 => MixedOp::Show(ids),
                            _ => unreachable!(),
                        }
                    }
                    1 => MixedOp::Legacy(LegacyOp::ClearSelection),
                    2 => MixedOp::Legacy(LegacyOp::Hover(if next() % 5 == 0 {
                        None
                    } else {
                        Some(InstanceId(next() % (COUNT as u32 + 3)))
                    })),
                    3 => MixedOp::Legacy(LegacyOp::HideSelected),
                    4 => MixedOp::Legacy(LegacyOp::IsolateGhost),
                    5 => MixedOp::Legacy(LegacyOp::IsolateHide),
                    6 => MixedOp::Legacy(LegacyOp::ShowAll),
                    8 => MixedOp::Legacy(LegacyOp::Reset),
                    _ => unreachable!(),
                },
            };
            assert_eq!(
                op.apply(&mut table),
                reference.apply(&op),
                "result at step {step}: {op:?}"
            );
            for i in 0..COUNT {
                let flags = table.flag(InstanceId(i as u32 + 1)).unwrap();
                let visible = flags.contains(RenderFlags::VISIBLE);
                let ghost = flags.contains(RenderFlags::GHOST);
                // Picking eligibility is visible && !ghost (picking::bvh::eligible).
                assert_eq!(
                    (visible, ghost, visible && !ghost),
                    reference.eligibility(i),
                    "visible/ghost/pickable at step {step}, instance {}: {op:?}",
                    i + 1
                );
            }
            assert_eq!(
                table.flags, reference.head.flags,
                "all flags at step {step}: {op:?}"
            );
            assert_eq!(
                table.user_hidden, reference.head.user_hidden,
                "user hides at step {step}: {op:?}"
            );
            assert_eq!(
                table.isolation, reference.head.isolation,
                "mode at step {step}: {op:?}"
            );
            assert_eq!(
                table
                    .isolation_members
                    .iter()
                    .enumerate()
                    .filter(|(_, member)| **member)
                    .map(|(i, _)| InstanceId(i as u32 + 1))
                    .collect::<std::collections::BTreeSet<_>>(),
                reference.members,
                "membership at step {step}: {op:?}"
            );
        }
        assert!(counts.iter().all(|&count| count > 0));
    }

    #[test]
    fn explicit_visibility_edits_are_atomic_and_revision_changes_are_idempotent() {
        let mut s = small_store(RevisionView::New);
        let mut revision = s.pick_revision().0;
        for (hide, changes) in [(true, true), (true, false), (false, true), (false, false)] {
            s.edit_visibility(|v| {
                if hide {
                    v.hide(&ids(&[1, 4]))
                } else {
                    v.show(&ids(&[1, 4]))
                }
            })
            .unwrap()
            .unwrap();
            assert_eq!(s.pick_revision().0, revision + u64::from(changes));
            revision = s.pick_revision().0;
        }
        for mode in [IsolateMode::Ghost, IsolateMode::Hide] {
            s.edit_visibility(|v| v.isolate_ids(&ids(&[1]), mode))
                .unwrap()
                .unwrap();
            let revision = s.pick_revision();
            s.edit_visibility(|v| v.isolate_ids(&ids(&[1]), mode))
                .unwrap()
                .unwrap();
            assert_eq!(s.pick_revision(), revision);
        }
        let original = s.visibility().clone();
        let revision = s.pick_revision();
        for bad in [ids(&[1, 0]), ids(&[1, 9]), ids(&[1, 2])] {
            for result in [
                s.edit_visibility(|v| v.hide(&bad)).unwrap(),
                s.edit_visibility(|v| v.show(&bad)).unwrap(),
                s.edit_visibility(|v| v.isolate_ids(&bad, IsolateMode::Ghost))
                    .unwrap(),
            ] {
                assert!(result.is_err());
            }
            assert_eq!(*s.visibility(), original);
            assert_eq!(s.pick_revision(), revision);
        }
        s.edit_visibility(|v| v.hide(&ids(&[1]))).unwrap().unwrap();
        s.edit_visibility(|v| v.isolate_ids(&ids(&[1]), IsolateMode::Ghost))
            .unwrap()
            .unwrap();
        assert!(
            !s.visibility()
                .flag(InstanceId(1))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        s.edit_visibility(|v| v.show(&ids(&[1]))).unwrap().unwrap();
        assert!(
            !s.visibility()
                .flag(InstanceId(1))
                .unwrap()
                .contains(RenderFlags::GHOST)
        );
    }

    #[test]
    fn reset_inspection_state_restores_loaded_flags() {
        let mut s = small_store(RevisionView::New);
        let loaded = s.visibility().clone();
        let t = s.visibility_mut_for_test();
        t.set_selection(&ids(&[1, 4])).unwrap();
        t.set_hovered(Some(InstanceId(3))).unwrap();
        t.set_section_exclude(&ids(&[1]), true).unwrap();
        t.isolate_hide();
        t.reset_inspection_state();
        assert_eq!(*t, loaded);
    }

    #[test]
    fn revision_view_limits_visibility_and_operations() {
        let mut s = small_store(RevisionView::New);
        let t = s.visibility_mut_for_test();
        // Instance 2 is rev Old only.
        assert!(!t.is_in_view(InstanceId(2)));
        assert!(
            !t.flag(InstanceId(2))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        assert_eq!(
            t.set_selection(&ids(&[2])),
            Err(VisibilityError::NotInRevisionView(InstanceId(2)))
        );
        assert_eq!(
            t.set_selection(&ids(&[9])),
            Err(VisibilityError::UnknownInstance(InstanceId(9)))
        );
        t.show_all();
        assert!(
            !t.flag(InstanceId(2))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        assert_eq!(t.visible_count(), 3);
    }

    #[test]
    fn failed_selection_is_all_or_nothing() {
        let mut s = small_store(RevisionView::Overlay);
        let t = s.visibility_mut_for_test();
        t.set_selection(&ids(&[1])).unwrap();
        assert!(t.set_selection(&ids(&[3, 0])).is_err());
        assert_eq!(t.selected(), ids(&[1]));
    }

    #[test]
    fn partition_separates_closed_open_section_and_ghost() {
        let mut s = small_store(RevisionView::Overlay);
        let t = s.visibility_mut_for_test();
        let p = t.partition_batches();
        // Bodies: 0 closed (instances 1,2,4), 1 open (instance 3).
        assert_eq!(
            p.opaque_closed,
            vec![InstanceBatch {
                body_def_id: BodyDefId(0),
                instances: ids(&[1, 2, 4])
            }]
        );
        assert_eq!(
            p.opaque_open,
            vec![InstanceBatch {
                body_def_id: BodyDefId(1),
                instances: ids(&[3])
            }]
        );
        assert!(p.section_excluded_closed.is_empty() && p.ghost.is_empty());

        t.set_section_exclude(&ids(&[2, 3]), true).unwrap();
        t.set_selection(&ids(&[1, 2, 3])).unwrap();
        t.isolate_ghost();
        let p = t.partition_batches();
        assert_eq!(
            p.opaque_closed,
            vec![InstanceBatch {
                body_def_id: BodyDefId(0),
                instances: ids(&[1])
            }]
        );
        assert!(p.opaque_open.is_empty());
        assert_eq!(
            p.section_excluded_closed,
            vec![InstanceBatch {
                body_def_id: BodyDefId(0),
                instances: ids(&[2])
            }]
        );
        assert_eq!(
            p.section_excluded_open,
            vec![InstanceBatch {
                body_def_id: BodyDefId(1),
                instances: ids(&[3])
            }]
        );
        assert_eq!(
            p.ghost,
            vec![InstanceBatch {
                body_def_id: BodyDefId(0),
                instances: ids(&[4])
            }]
        );
        assert_partition_invariants(t);
    }

    /// Each visible instance appears exactly once; closed/open lists are pure.
    pub(crate) fn assert_partition_invariants(t: &VisibilityStyleTable) {
        let p = t.partition_batches();
        let mut seen = vec![0u32; t.len()];
        let lists: [(&Vec<InstanceBatch>, Option<bool>); 5] = [
            (&p.opaque_closed, Some(true)),
            (&p.opaque_open, Some(false)),
            (&p.section_excluded_closed, Some(true)),
            (&p.section_excluded_open, Some(false)),
            (&p.ghost, None),
        ];
        for (list, closed) in lists {
            for b in list {
                for id in &b.instances {
                    let f = t.flag(*id).unwrap();
                    if let Some(c) = closed {
                        assert_eq!(f.contains(RenderFlags::CLOSED_SOLID), c);
                    }
                    seen[id.index().unwrap()] += 1;
                }
            }
        }
        for (i, f) in t.flags().iter().enumerate() {
            assert_eq!(seen[i], u32::from(f.contains(RenderFlags::VISIBLE)));
        }
    }
}
