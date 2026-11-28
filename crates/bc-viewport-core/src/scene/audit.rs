// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `ImportAudit` immutable read structure (import-audit fields).

use super::error::SceneError;
use bc_viewport_types::slart::{
    SL_EMPTY_NODE_POLICY_MAX, SL_IMPORT_MASK_KNOWN, SL_ISOLATION_MODE_MAX,
};
use bc_viewport_types::{FailureScope, FilteredCategory, PublishCompleteness, StepEntityId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportAuditSummary {
    pub publish_completeness: PublishCompleteness,
    pub total_definitions: u32,
    pub published_bodies: u32,
    pub failed_bodies: u32,
    pub published_faces: u32,
    pub failed_faces: u32,
    pub filtered_sheets_quilts: u32,
    pub filtered_wireframe_sketches: u32,
    pub filtered_hidden_layers: u32,
    pub skipped_empty_nodes: u32,
    pub unsupported_root_items: u32,
    pub effective_include_mask: u32,
    pub effective_empty_node_policy: u32,
    pub effective_isolation_mode: u32,
    pub is_noncanonical_limits: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilteredItem {
    pub step_entity_id: StepEntityId,
    pub category: FilteredCategory,
    /// `StepEntityId(0)` when the item has no parent representation.
    pub parent_rep_id: StepEntityId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedEntity {
    pub scope: FailureScope,
    pub step_entity_id: StepEntityId,
    pub definition_idx: u32,
    pub stage: u32,
    pub reason_id: u32,
    pub reason_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportAudit {
    pub summary: ImportAuditSummary,
    pub filtered_items: Vec<FilteredItem>,
    pub failures: Vec<FailedEntity>,
}

impl ImportAudit {
    /// A fully published import with nothing filtered.
    pub fn complete(published_bodies: u32, published_faces: u32) -> Self {
        Self {
            summary: ImportAuditSummary {
                publish_completeness: PublishCompleteness::Complete,
                total_definitions: published_bodies,
                published_bodies,
                failed_bodies: 0,
                published_faces,
                failed_faces: 0,
                filtered_sheets_quilts: 0,
                filtered_wireframe_sketches: 0,
                filtered_hidden_layers: 0,
                skipped_empty_nodes: 0,
                unsupported_root_items: 0,
                effective_include_mask: 0,
                effective_empty_node_policy: 0,
                effective_isolation_mode: 0,
                is_noncanonical_limits: false,
            },
            filtered_items: Vec::new(),
            failures: Vec::new(),
        }
    }

    /// Fail-closed self-consistency: summary counts must equal table rows.
    pub fn validate(&self) -> Result<(), SceneError> {
        let s = &self.summary;
        let err = |reason| Err(SceneError::Audit { reason });
        if s.effective_include_mask & !SL_IMPORT_MASK_KNOWN != 0 {
            return err("unknown include_mask bits");
        }
        if s.effective_empty_node_policy > SL_EMPTY_NODE_POLICY_MAX {
            return err("unknown empty_node_policy");
        }
        if s.effective_isolation_mode > SL_ISOLATION_MODE_MAX {
            return err("unknown isolation_mode");
        }
        let count_scope = |sc| self.failures.iter().filter(|f| f.scope == sc).count() as u64;
        if count_scope(FailureScope::Body) != u64::from(s.failed_bodies) {
            return err("failed_bodies disagrees with FAILED_ENTITIES rows");
        }
        if count_scope(FailureScope::Face) != u64::from(s.failed_faces) {
            return err("failed_faces disagrees with FAILED_ENTITIES rows");
        }
        let count_cat = |c| {
            self.filtered_items
                .iter()
                .filter(|f| f.category == c)
                .count() as u64
        };
        for (cat, n) in [
            (FilteredCategory::SheetQuilt, s.filtered_sheets_quilts),
            (
                FilteredCategory::WireframeSketch,
                s.filtered_wireframe_sketches,
            ),
            (FilteredCategory::HiddenLayer, s.filtered_hidden_layers),
            (FilteredCategory::EmptyNode, s.skipped_empty_nodes),
            (FilteredCategory::UnsupportedItem, s.unsupported_root_items),
        ] {
            if count_cat(cat) != u64::from(n) {
                return err("filtered counts disagree with FILTERED_ITEMS rows");
            }
        }
        let failed = u64::from(s.failed_bodies) + u64::from(s.failed_faces);
        match s.publish_completeness {
            PublishCompleteness::Complete if failed != 0 => return err("COMPLETE with failures"),
            PublishCompleteness::Partial if failed == 0 => return err("PARTIAL without failures"),
            PublishCompleteness::EmptyAfterFilter if s.published_bodies != 0 => {
                return err("EMPTY_AFTER_FILTER with published bodies");
            }
            _ => {}
        }
        if self
            .filtered_items
            .iter()
            .any(|f| !f.step_entity_id.is_valid())
            || self.failures.iter().any(|f| !f.step_entity_id.is_valid())
        {
            return err("invalid STEP entity id");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::test_support::partial_audit;

    #[test]
    fn complete_and_partial_audits_validate() {
        ImportAudit::complete(2, 4).validate().unwrap();
        partial_audit().validate().unwrap();
    }

    #[test]
    fn inconsistent_audits_are_rejected() {
        let mut a = partial_audit();
        a.summary.failed_faces += 1;
        assert!(a.validate().is_err());
        let mut a = partial_audit();
        a.summary.filtered_sheets_quilts = 0;
        assert!(a.validate().is_err());
        let mut a = partial_audit();
        a.summary.publish_completeness = PublishCompleteness::Complete;
        assert!(a.validate().is_err());
        let mut a = ImportAudit::complete(1, 1);
        a.summary.publish_completeness = PublishCompleteness::Partial;
        assert!(a.validate().is_err());
        let mut a = ImportAudit::complete(1, 1);
        a.summary.effective_include_mask = 0x10;
        assert!(a.validate().is_err());
        let mut a = partial_audit();
        a.failures[0].step_entity_id = StepEntityId(0);
        assert!(a.validate().is_err());
    }
}
