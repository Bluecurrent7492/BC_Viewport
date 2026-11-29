// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::scene::{
    EbomMeta, FailedEntity, FilteredItem, ImportAudit, ImportAuditSummary, InstanceRecord, TreeNode,
};
use bc_viewport_types::slart::{audit_section as a, ebom_section as e};
use bc_viewport_types::{
    BodyDefId, DiffTag, FailureScope, FilteredCategory, InstanceId, NodeId, NodeKind,
    PublishCompleteness, RevisionTag, StepEntityId,
};
use glam::Mat4;

const EBOM: &[(u32, usize)] = &[
    (e::META_HEADER, 24),
    (e::TREE_NODES, 32),
    (e::OCCURRENCES, 168),
    (e::STRING_TABLE, 1),
];
const EBOM_OPTIONAL: &[(u32, usize)] = &[(e::MATERIAL_HINTS, 32)];
const AUDIT: &[(u32, usize)] = &[
    (a::SUMMARY, 64),
    (a::FILTERED_ITEMS, 24),
    (a::FAILED_ENTITIES, 32),
    (a::STRING_TABLE, 1),
];

pub fn encode_ebom_meta(meta: &EbomMeta) -> Result<Vec<u8>> {
    meta.validate()?;
    let nodes = count(meta.nodes.len())?;
    let instances = count(meta.instances.len())?;
    let mut h = RecordWriter::default();
    h.u32(meta.publish_completeness.as_u32());
    h.u32(0);
    h.f64(meta.unit_scale_to_mm);
    h.u32(nodes);
    h.u32(instances);
    let mut n = RecordWriter::default();
    let mut strings = Vec::new();
    for node in &meta.nodes {
        let (offset, len) = append_string(&mut strings, &node.name)?;
        n.u32(node.node_id.0);
        n.u32(node.parent.0);
        n.u64(node.step_entity_id.0);
        n.u32(node.kind.as_u32());
        n.u32(offset);
        n.u32(len);
        n.u32(0);
    }
    let mut i = RecordWriter::default();
    for instance in &meta.instances {
        i.u32(instance.instance_id.0);
        i.u32(instance.node_id.0);
        i.u32(instance.body_def_id.0);
        i.u32(u32::from(instance.is_mirrored));
        for v in instance.world.to_cols_array() {
            i.f64(f64::from(v));
        }
        i.u32(instance.rev_tag.as_u32());
        i.u32(instance.diff_tag.as_u32());
        i.vec3(instance.explode_axis);
        i.u32(0);
    }
    SlartContainerWriter::encode(
        ArtifactKind::EbomMeta,
        vec![
            Section::new(e::META_HEADER, 1, 24, h.bytes)?,
            Section::new(e::TREE_NODES, nodes, 32, n.bytes)?,
            Section::new(e::OCCURRENCES, instances, 168, i.bytes)?,
            Section::new(e::STRING_TABLE, count(strings.len())?, 1, strings)?,
        ],
    )
}

pub fn decode_ebom_meta(bytes: &[u8]) -> Result<EbomMeta> {
    let c = SlartContainerReader::new(bytes, ArtifactKind::EbomMeta, EBOM, EBOM_OPTIONAL)?;
    if c.count(e::META_HEADER)? != 1 {
        return Err(CodecError::LengthMismatch);
    }
    let mut h = RecordReader::new(c.section(e::META_HEADER)?);
    let publish_completeness =
        PublishCompleteness::from_u32(h.u32()?).ok_or(CodecError::InvalidEnum)?;
    h.pad()?;
    let unit_scale_to_mm = h.f64()?;
    if h.u32()? != c.count(e::TREE_NODES)? || h.u32()? != c.count(e::OCCURRENCES)? {
        return Err(CodecError::LengthMismatch);
    }
    let strings = c.section(e::STRING_TABLE)?;
    std::str::from_utf8(strings).map_err(|_| CodecError::InvalidUtf8)?;
    let mut nodes = Vec::new();
    for row in c.section(e::TREE_NODES)?.chunks_exact(32) {
        let mut r = RecordReader::new(row);
        let node_id = NodeId(r.u32()?);
        let parent = NodeId(r.u32()?);
        let step_entity_id = StepEntityId(r.u64()?);
        let kind = NodeKind::from_u32(r.u32()?).ok_or(CodecError::InvalidEnum)?;
        let name = string_at(strings, r.u32()?, r.u32()?)?;
        r.pad()?;
        if parent.0 > c.count(e::TREE_NODES)? {
            return Err(CodecError::IndexOutOfRange);
        }
        nodes.push(TreeNode {
            node_id,
            parent,
            step_entity_id,
            kind,
            name,
        });
    }
    let mut instances = Vec::new();
    for row in c.section(e::OCCURRENCES)?.chunks_exact(168) {
        let mut r = RecordReader::new(row);
        let instance_id = InstanceId(r.u32()?);
        let node_id = NodeId(r.u32()?);
        let body_def_id = BodyDefId(r.u32()?);
        let is_mirrored = r.bool()?;
        // The wire carries f64; the renderer's matrix is f32, so a value that does not fit is rejected.
        let mut matrix = [0.0f32; 16];
        for v in &mut matrix {
            let wide = r.f64()?;
            let narrow = wide as f32;
            if !narrow.is_finite() {
                return Err(CodecError::NonFinite);
            }
            *v = narrow;
        }
        let rev_tag = RevisionTag::from_u32(r.u32()?).ok_or(CodecError::InvalidEnum)?;
        let diff_tag = DiffTag::from_u32(r.u32()?).ok_or(CodecError::InvalidEnum)?;
        let explode_axis = r.vec3()?;
        r.pad()?;
        if node_id.0 == 0 || node_id.0 > c.count(e::TREE_NODES)? {
            return Err(CodecError::IndexOutOfRange);
        }
        instances.push(InstanceRecord {
            instance_id,
            node_id,
            body_def_id,
            is_mirrored,
            world: Mat4::from_cols_array(&matrix),
            rev_tag,
            diff_tag,
            explode_axis,
        });
    }
    if c.has(e::MATERIAL_HINTS) {
        check_material_hints(
            c.section(e::MATERIAL_HINTS)?,
            strings,
            c.count(e::TREE_NODES)?,
        )?;
    }
    let meta = EbomMeta {
        publish_completeness,
        unit_scale_to_mm,
        nodes,
        instances,
    };
    meta.validate()?;
    Ok(meta)
}

/// Optional `MATERIAL_HINTS` rows are checked for structure and ranges, then dropped.
fn check_material_hints(rows: &[u8], strings: &[u8], node_count: u32) -> Result<()> {
    for row in rows.chunks_exact(32) {
        let mut r = RecordReader::new(row);
        let node_id = r.u32()?;
        let has_density = r.bool()?;
        let density_bits = r.f64()?.to_bits();
        string_at(strings, r.u32()?, r.u32()?)?;
        r.u64()?;
        if node_id == 0 || node_id > node_count {
            return Err(CodecError::IndexOutOfRange);
        }
        if !has_density && density_bits != 0 {
            return Err(CodecError::NonZeroPadding);
        }
    }
    Ok(())
}

pub fn encode_import_audit(audit: &ImportAudit) -> Result<Vec<u8>> {
    audit.validate()?;
    let s = &audit.summary;
    let mut h = RecordWriter::default();
    for n in [
        s.publish_completeness.as_u32(),
        s.total_definitions,
        s.published_bodies,
        s.failed_bodies,
        s.published_faces,
        s.failed_faces,
        s.filtered_sheets_quilts,
        s.filtered_wireframe_sketches,
        s.filtered_hidden_layers,
        s.skipped_empty_nodes,
        s.unsupported_root_items,
        s.effective_include_mask,
        s.effective_empty_node_policy,
        s.effective_isolation_mode,
        u32::from(s.is_noncanonical_limits),
        0,
    ] {
        h.u32(n);
    }
    let filtered_count = count(audit.filtered_items.len())?;
    let failed_count = count(audit.failures.len())?;
    let mut f = RecordWriter::default();
    for item in &audit.filtered_items {
        f.u64(item.step_entity_id.0);
        f.u32(item.category.as_u32());
        f.u32(0);
        f.u64(item.parent_rep_id.0);
    }
    let mut failed = RecordWriter::default();
    let mut strings = Vec::new();
    for item in &audit.failures {
        let (offset, len) = append_string(&mut strings, &item.reason_name)?;
        failed.u64(item.step_entity_id.0);
        failed.u32(item.definition_idx);
        failed.u32(item.stage);
        failed.u32(item.reason_id);
        failed.u32(item.scope.as_u32());
        failed.u32(offset);
        failed.u32(len);
    }
    SlartContainerWriter::encode(
        ArtifactKind::ImportAudit,
        vec![
            Section::new(a::SUMMARY, 1, 64, h.bytes)?,
            Section::new(a::FILTERED_ITEMS, filtered_count, 24, f.bytes)?,
            Section::new(a::FAILED_ENTITIES, failed_count, 32, failed.bytes)?,
            Section::new(a::STRING_TABLE, count(strings.len())?, 1, strings)?,
        ],
    )
}

pub fn decode_import_audit(bytes: &[u8]) -> Result<ImportAudit> {
    let c = SlartContainerReader::new(bytes, ArtifactKind::ImportAudit, AUDIT, &[])?;
    if c.count(a::SUMMARY)? != 1 {
        return Err(CodecError::LengthMismatch);
    }
    let mut r = RecordReader::new(c.section(a::SUMMARY)?);
    let summary = ImportAuditSummary {
        publish_completeness: PublishCompleteness::from_u32(r.u32()?)
            .ok_or(CodecError::InvalidEnum)?,
        total_definitions: r.u32()?,
        published_bodies: r.u32()?,
        failed_bodies: r.u32()?,
        published_faces: r.u32()?,
        failed_faces: r.u32()?,
        filtered_sheets_quilts: r.u32()?,
        filtered_wireframe_sketches: r.u32()?,
        filtered_hidden_layers: r.u32()?,
        skipped_empty_nodes: r.u32()?,
        unsupported_root_items: r.u32()?,
        effective_include_mask: r.u32()?,
        effective_empty_node_policy: r.u32()?,
        effective_isolation_mode: r.u32()?,
        is_noncanonical_limits: r.bool()?,
    };
    r.pad()?;
    let mut filtered_items = Vec::new();
    for row in c.section(a::FILTERED_ITEMS)?.chunks_exact(24) {
        let mut r = RecordReader::new(row);
        let step_entity_id = StepEntityId(r.u64()?);
        let category = FilteredCategory::from_u32(r.u32()?).ok_or(CodecError::InvalidEnum)?;
        r.pad()?;
        let parent_rep_id = StepEntityId(r.u64()?);
        filtered_items.push(FilteredItem {
            step_entity_id,
            category,
            parent_rep_id,
        });
    }
    let strings = c.section(a::STRING_TABLE)?;
    std::str::from_utf8(strings).map_err(|_| CodecError::InvalidUtf8)?;
    let mut failures = Vec::new();
    for row in c.section(a::FAILED_ENTITIES)?.chunks_exact(32) {
        let mut r = RecordReader::new(row);
        let step_entity_id = StepEntityId(r.u64()?);
        let definition_idx = r.u32()?;
        let stage = r.u32()?;
        let reason_id = r.u32()?;
        let scope = FailureScope::from_u32(r.u32()?).ok_or(CodecError::InvalidEnum)?;
        let reason_name = string_at(strings, r.u32()?, r.u32()?)?;
        failures.push(FailedEntity {
            step_entity_id,
            definition_idx,
            stage,
            reason_id,
            scope,
            reason_name,
        });
    }
    let audit = ImportAudit {
        summary,
        filtered_items,
        failures,
    };
    audit.validate()?;
    Ok(audit)
}
