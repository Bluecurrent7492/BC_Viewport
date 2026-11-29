// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::scene::{BodyMeshData, BodyMeshDesc, EdgeGroup, VertexAnchor, validate_body_pool};
use bc_viewport_types::slart::mesh_section as m;
use bc_viewport_types::{BodyDefId, StepEntityId};

const MESH: &[(u32, usize)] = &[
    (m::BODY_DEFS, 112),
    (m::MESH_POSITIONS, 12),
    (m::MESH_NORMALS, 12),
    (m::MESH_INDICES, 4),
    (m::TRI_LOCAL_FACE_IDS, 4),
    (m::FACE_ID_BIJECTION, 16),
    (m::EDGE_GROUPS, 24),
    (m::EDGE_SEGMENTS, 24),
    (m::VERTEX_ANCHORS, 24),
];

pub fn encode_mesh_edges(bodies: &[BodyMeshData]) -> Result<Vec<u8>> {
    count(bodies.len())?;
    validate_body_pool(bodies)?;
    let mut sections: [RecordWriter; 9] = std::array::from_fn(|_| RecordWriter::default());
    let mut totals = [0u32; 6];
    for body in bodies {
        // Immutable meshes can only be constructed by the scene gate.
        let lengths = [
            body.positions().len(),
            body.indices().len(),
            body.face_step_ids().len(),
            body.edge_groups().len(),
            body.edge_segments().len(),
            body.vertex_anchors().len(),
        ];
        let mut ranges = [(0, 0); 6];
        for (i, len) in lengths.into_iter().enumerate() {
            let n = count(len)?;
            ranges[i] = (totals[i], n);
            totals[i] = totals[i]
                .checked_add(n)
                .ok_or(CodecError::ArithmeticOverflow)?;
        }
        let w = &mut sections[0];
        w.u32(body.body_def_id().0);
        w.u32(u32::from(body.is_closed_solid()));
        w.u32(u32::from(body.step_rgb().is_some()));
        w.u32(0);
        w.u64(body.step_entity_id().0);
        w.vec3(body.step_rgb().unwrap_or([0.0; 3]));
        w.u32(0);
        w.vec3(body.aabb().min);
        w.vec3(body.aabb().max);
        for (start, len) in ranges {
            w.u32(start);
            w.u32(len);
        }
        for p in body.positions() {
            sections[1].vec3(*p);
        }
        for n in body.normals() {
            sections[2].vec3(*n);
        }
        for ix in body.indices() {
            sections[3].u32(*ix);
        }
        for face in body.tri_local_face_ids() {
            sections[4].u32(*face);
        }
        for (i, face) in body.face_step_ids().iter().enumerate() {
            sections[5].u32(count(i)?);
            sections[5].u32(0);
            sections[5].u64(face.0);
        }
        for (i, edge) in body.edge_groups().iter().enumerate() {
            sections[6].u32(count(i)?);
            sections[6].u32(edge.seg_start);
            sections[6].u32(edge.seg_count);
            sections[6].u32(0);
            sections[6].u64(edge.step_edge_entity_id.0);
        }
        for segment in body.edge_segments() {
            sections[7].vec3(segment[0]);
            sections[7].vec3(segment[1]);
        }
        for (i, anchor) in body.vertex_anchors().iter().enumerate() {
            sections[8].u32(count(i)?);
            sections[8].vec3(anchor.position);
            sections[8].u64(anchor.step_vertex_entity_id.0);
        }
    }
    let counts = [
        count(bodies.len())?,
        totals[0],
        totals[0],
        totals[1],
        totals[1] / 3,
        totals[2],
        totals[3],
        totals[4],
        totals[5],
    ];
    let mut output = Vec::new();
    for ((w, &(id, record_size)), n) in sections.into_iter().zip(MESH).zip(counts) {
        output.push(Section::new(id, n, record_size, w.bytes)?);
    }
    SlartContainerWriter::encode(ArtifactKind::MeshEdges, output)
}

fn body_slice<'a>(
    c: &SlartContainerReader<'a>,
    id: u32,
    range: (u32, u32),
    width: usize,
) -> Result<&'a [u8]> {
    let start = mul(size(range.0)?, width)?;
    let end = add(start, mul(size(range.1)?, width)?)?;
    c.section(id)?
        .get(start..end)
        .ok_or(CodecError::CsrViolation)
}

pub fn decode_mesh_edges(bytes: &[u8]) -> Result<Vec<BodyMeshData>> {
    let c = SlartContainerReader::new(bytes, ArtifactKind::MeshEdges, MESH, &[])?;
    if c.count(m::MESH_NORMALS)? != c.count(m::MESH_POSITIONS)?
        || c.count(m::MESH_INDICES)? % 3 != 0
        || c.count(m::TRI_LOCAL_FACE_IDS)? != c.count(m::MESH_INDICES)? / 3
    {
        return Err(CodecError::LengthMismatch);
    }
    let ids = [
        m::MESH_POSITIONS,
        m::MESH_INDICES,
        m::FACE_ID_BIJECTION,
        m::EDGE_GROUPS,
        m::EDGE_SEGMENTS,
        m::VERTEX_ANCHORS,
    ];
    let mut next = [0u32; 6];
    let mut bodies = Vec::new();
    for row in c.section(m::BODY_DEFS)?.chunks_exact(112) {
        let mut r = RecordReader::new(row);
        let body_def_id = BodyDefId(r.u32()?);
        let is_closed_solid = r.bool()?;
        let has_color = r.bool()?;
        r.pad()?;
        let step_entity_id = StepEntityId(r.u64()?);
        let rgb = r.vec3()?;
        if !has_color && rgb.iter().any(|v| v.to_bits() != 0) {
            return Err(CodecError::NonZeroPadding);
        }
        r.pad()?;
        let aabb_min = r.vec3()?;
        let aabb_max = r.vec3()?;
        let mut ranges = [(0u32, 0u32); 6];
        for i in 0..6 {
            let start = r.u32()?;
            let len = r.u32()?;
            let end = start
                .checked_add(len)
                .ok_or(CodecError::ArithmeticOverflow)?;
            if start != next[i] || end > c.count(ids[i])? {
                return Err(CodecError::CsrViolation);
            }
            next[i] = end;
            ranges[i] = (start, len);
        }
        if ranges[1].0 % 3 != 0 || ranges[1].1 % 3 != 0 {
            return Err(CodecError::CsrViolation);
        }
        let mut positions = Vec::new();
        for row in body_slice(&c, m::MESH_POSITIONS, ranges[0], 12)?.chunks_exact(12) {
            positions.push(RecordReader::new(row).vec3()?);
        }
        let mut normals = Vec::new();
        for row in body_slice(&c, m::MESH_NORMALS, ranges[0], 12)?.chunks_exact(12) {
            normals.push(RecordReader::new(row).vec3()?);
        }
        let mut indices = Vec::new();
        for row in body_slice(&c, m::MESH_INDICES, ranges[1], 4)?.chunks_exact(4) {
            let ix = RecordReader::new(row).u32()?;
            if ix >= ranges[0].1 {
                return Err(CodecError::IndexOutOfRange);
            }
            indices.push(ix);
        }
        let tri_range = (ranges[1].0 / 3, ranges[1].1 / 3);
        let mut tri_local_face_ids = Vec::new();
        for row in body_slice(&c, m::TRI_LOCAL_FACE_IDS, tri_range, 4)?.chunks_exact(4) {
            let face = RecordReader::new(row).u32()?;
            if face >= ranges[2].1 {
                return Err(CodecError::IndexOutOfRange);
            }
            tri_local_face_ids.push(face);
        }
        let mut face_step_ids = Vec::new();
        for (i, row) in body_slice(&c, m::FACE_ID_BIJECTION, ranges[2], 16)?
            .chunks_exact(16)
            .enumerate()
        {
            let mut r = RecordReader::new(row);
            if r.u32()? != count(i)? {
                return Err(CodecError::IndexOutOfRange);
            }
            r.pad()?;
            face_step_ids.push(StepEntityId(r.u64()?));
        }
        let mut edge_groups = Vec::new();
        let mut seg_next = 0u32;
        for (i, row) in body_slice(&c, m::EDGE_GROUPS, ranges[3], 24)?
            .chunks_exact(24)
            .enumerate()
        {
            let mut r = RecordReader::new(row);
            if r.u32()? != count(i)? {
                return Err(CodecError::IndexOutOfRange);
            }
            let seg_start = r.u32()?;
            let seg_count = r.u32()?;
            r.pad()?;
            let step_edge_entity_id = StepEntityId(r.u64()?);
            let end = seg_start
                .checked_add(seg_count)
                .ok_or(CodecError::ArithmeticOverflow)?;
            if seg_start != seg_next || seg_count == 0 || end > ranges[4].1 {
                return Err(CodecError::CsrViolation);
            }
            seg_next = end;
            edge_groups.push(EdgeGroup {
                seg_start,
                seg_count,
                step_edge_entity_id,
            });
        }
        if seg_next != ranges[4].1 {
            return Err(CodecError::CsrViolation);
        }
        let mut edge_segments = Vec::new();
        for row in body_slice(&c, m::EDGE_SEGMENTS, ranges[4], 24)?.chunks_exact(24) {
            let mut r = RecordReader::new(row);
            edge_segments.push([r.vec3()?, r.vec3()?]);
        }
        let mut vertex_anchors = Vec::new();
        for (i, row) in body_slice(&c, m::VERTEX_ANCHORS, ranges[5], 24)?
            .chunks_exact(24)
            .enumerate()
        {
            let mut r = RecordReader::new(row);
            if r.u32()? != count(i)? {
                return Err(CodecError::IndexOutOfRange);
            }
            let position = r.vec3()?;
            vertex_anchors.push(VertexAnchor {
                position,
                step_vertex_entity_id: StepEntityId(r.u64()?),
            });
        }
        let body = BodyMeshData::try_new(BodyMeshDesc {
            body_def_id,
            step_entity_id,
            is_closed_solid,
            step_rgb: has_color.then_some(rgb),
            positions,
            normals,
            indices,
            tri_local_face_ids,
            face_step_ids,
            edge_groups,
            edge_segments,
            vertex_anchors,
        })?;
        if body.aabb().min.map(f32::to_bits) != aabb_min.map(f32::to_bits)
            || body.aabb().max.map(f32::to_bits) != aabb_max.map(f32::to_bits)
        {
            return Err(CodecError::LengthMismatch);
        }
        bodies.push(body);
    }
    for (end, id) in next.into_iter().zip(ids) {
        if end != c.count(id)? {
            return Err(CodecError::CsrViolation);
        }
    }
    validate_body_pool(&bodies)?;
    Ok(bodies)
}
