// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::scene::test_support::{partial_audit, quad_desc, small_scene};
use crate::scene::{BodyMeshData, SceneDesc};
use bc_viewport_types::{LocalFaceId, NodeId};

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn entry(id: u32) -> usize {
    32 + usize::try_from(id - 1).unwrap() * 24
}
fn offset(bytes: &[u8], id: u32) -> usize {
    usize::try_from(u64_at(bytes, entry(id) + 8)).unwrap()
}
fn mesh_bytes() -> Vec<u8> {
    encode_mesh_edges(&small_scene().bodies).unwrap()
}
fn ebom_bytes() -> Vec<u8> {
    encode_ebom_meta(&small_scene().ebom).unwrap()
}
fn audit_bytes() -> Vec<u8> {
    encode_import_audit(&partial_audit()).unwrap()
}
fn mesh_change(id: u32, at: usize, value: u32) -> CodecError {
    let mut b = mesh_bytes();
    let at = offset(&b, id) + at;
    put32(&mut b, at, value);
    decode_mesh_edges(&b).unwrap_err()
}
fn ebom_change(id: u32, at: usize, value: u32) -> CodecError {
    let mut b = ebom_bytes();
    let at = offset(&b, id) + at;
    put32(&mut b, at, value);
    decode_ebom_meta(&b).unwrap_err()
}
fn audit_change(id: u32, at: usize, value: u32) -> CodecError {
    let mut b = audit_bytes();
    let at = offset(&b, id) + at;
    put32(&mut b, at, value);
    decode_import_audit(&b).unwrap_err()
}

#[test]
fn small_scene_roundtrips_byte_identically_through_all_gates() {
    let original = small_scene();
    let mesh = encode_mesh_edges(&original.bodies).unwrap();
    let ebom = encode_ebom_meta(&original.ebom).unwrap();
    let audit = encode_import_audit(&original.audit).unwrap();
    let decoded = SceneDesc {
        bodies: decode_mesh_edges(&mesh).unwrap(),
        ebom: decode_ebom_meta(&ebom).unwrap(),
        audit: decode_import_audit(&audit).unwrap(),
    };
    decoded.validate().unwrap();
    assert_eq!(decoded, original);
    assert_eq!(encode_mesh_edges(&decoded.bodies).unwrap(), mesh);
    assert_eq!(encode_ebom_meta(&decoded.ebom).unwrap(), ebom);
    assert_eq!(encode_import_audit(&decoded.audit).unwrap(), audit);
    for body in decoded.bodies {
        for f in 0..u32::try_from(body.face_count()).unwrap() {
            let step = body.step_face_id(LocalFaceId(f)).unwrap();
            assert_eq!(body.local_face_of(step), Some(LocalFaceId(f)));
        }
        assert_eq!(body.aabb().min.map(f32::to_bits), [0, 0, 0]);
        assert_eq!(
            body.aabb().max.map(f32::to_bits),
            [1.0f32.to_bits(), 1.0f32.to_bits(), 0]
        );
    }
}

#[test]
fn partial_audit_roundtrips_both_failure_scopes_and_utf8() {
    let audit = partial_audit();
    let bytes = encode_import_audit(&audit).unwrap();
    let decoded = decode_import_audit(&bytes).unwrap();
    assert_eq!(decoded, audit);
    assert_eq!(encode_import_audit(&decoded).unwrap(), bytes);
}

#[test]
fn wire_offsets_and_local_records_match_the_specification() {
    let bytes = mesh_bytes();
    assert_eq!(&bytes[..8], b"SLART001");
    assert_eq!(&bytes[8..16], &[0, 0, 1, 0, 3, 0, 0, 0]);
    assert_eq!(u32_at(&bytes, 16), 9);
    assert_eq!(u64_at(&bytes, 24), 1176);
    let expected = [
        (2, 248, 224),
        (8, 472, 96),
        (8, 568, 96),
        (12, 664, 48),
        (4, 712, 16),
        (4, 728, 64),
        (4, 792, 96),
        (8, 888, 192),
        (4, 1080, 96),
    ];
    for (i, (count, start, len)) in expected.into_iter().enumerate() {
        let e = 32 + i * 24;
        assert_eq!(u32_at(&bytes, e), u32::try_from(i + 1).unwrap());
        assert_eq!(u32_at(&bytes, e + 4), count);
        assert_eq!(u64_at(&bytes, e + 8), start);
        assert_eq!(u64_at(&bytes, e + 16), len);
    }
    assert_eq!(u64_at(&bytes, 248 + 16), 100);
    assert_eq!(u32_at(&bytes, 248 + 64), 0);
    assert_eq!(u32_at(&bytes, 248 + 68), 4);
    assert_eq!(u32_at(&bytes, 248 + 112 + 64), 4);
    assert_eq!(u32_at(&bytes, 728 + 32), 0);
    assert_eq!(u64_at(&bytes, 728 + 40), 201);
    assert_eq!(u32_at(&bytes, 792 + 48), 0);
    assert_eq!(u32_at(&bytes, 792 + 52), 0);
    assert_eq!(u64_at(&bytes, 792 + 64), 203);
    assert_eq!(u32_at(&bytes, 1080 + 48), 0);
    assert_eq!(u64_at(&bytes, 1080 + 64), 205);

    let b = ebom_bytes();
    assert_eq!(u64_at(&b, 24), 952);
    assert_eq!(offset(&b, 1), 128);
    assert_eq!(offset(&b, 2), 152);
    assert_eq!(offset(&b, 3), 248);
    assert_eq!(offset(&b, 4), 920);
    assert_eq!(&b[920..949], "Root_AssyPart_ASheet_B 개방".as_bytes());
    assert_eq!(u32_at(&b, 248 + 168 + 12), 1);
    assert_eq!(u32_at(&b, 248 + 168 + 144), 1);
    assert_eq!(u32_at(&b, 248 + 168 + 148), 3);

    let b = audit_bytes();
    assert_eq!(offset(&b, 1), 128);
    assert_eq!(offset(&b, 2), 192);
    assert_eq!(offset(&b, 3), 216);
    assert_eq!(offset(&b, 4), 280);
    assert_eq!(u32_at(&b, 128), 1);
    assert_eq!(u32_at(&b, 128 + 12), 1);
    assert_eq!(u32_at(&b, 128 + 20), 1);
    assert_eq!(u64_at(&b, 216), 6001);
    assert_eq!(u32_at(&b, 216 + 20), 0);
    assert_eq!(u32_at(&b, 216 + 32 + 20), 1);
}

#[test]
fn header_failures_have_distinct_classes_for_every_decoder() {
    type Decode = fn(&[u8]) -> Result<()>;
    let cases: [(Vec<u8>, Decode); 3] = [
        (mesh_bytes(), |b| decode_mesh_edges(b).map(|_| ())),
        (ebom_bytes(), |b| decode_ebom_meta(b).map(|_| ())),
        (audit_bytes(), |b| decode_import_audit(b).map(|_| ())),
    ];
    for (bytes, decode) in cases {
        let mut b = bytes.clone();
        b[0] ^= 1;
        assert_eq!(decode(&b), Err(CodecError::BadMagic));
        let mut b = bytes.clone();
        put32(&mut b, 8, 2);
        assert_eq!(decode(&b), Err(CodecError::UnsupportedVersion));
        let mut b = bytes.clone();
        put32(&mut b, 12, 99);
        assert_eq!(decode(&b), Err(CodecError::WrongKind));
        let mut b = bytes.clone();
        put32(&mut b, 20, 1);
        assert_eq!(decode(&b), Err(CodecError::NonZeroFlags));
        let mut b = bytes.clone();
        put64(&mut b, 24, 0);
        assert_eq!(decode(&b), Err(CodecError::TotalBytesMismatch));
        let mut b = bytes.clone();
        b.push(0);
        let len = u64::try_from(b.len()).unwrap();
        put64(&mut b, 24, len);
        assert_eq!(decode(&b), Err(CodecError::Misaligned));
    }
}

#[test]
fn every_truncated_prefix_is_rejected_without_panicking() {
    for bytes in [mesh_bytes(), ebom_bytes(), audit_bytes()] {
        for len in 0..bytes.len() {
            let prefix = &bytes[..len];
            let expected = if len < 32 {
                CodecError::Truncated
            } else {
                CodecError::TotalBytesMismatch
            };
            let result = match u32_at(&bytes, 12) {
                2 => decode_ebom_meta(prefix).map(|_| ()),
                3 => decode_mesh_edges(prefix).map(|_| ()),
                7 => decode_import_audit(prefix).map(|_| ()),
                _ => unreachable!(),
            };
            assert_eq!(result, Err(expected), "prefix {len}");
        }
    }
}

#[test]
fn directory_ids_counts_lengths_and_ranges_fail_closed() {
    let original = mesh_bytes();
    let mut b = original.clone();
    put32(&mut b, entry(2), 1);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::DuplicateSection));
    let mut b = original.clone();
    put32(&mut b, entry(2), 999);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::UnknownSection));
    let mut b = original.clone();
    put32(&mut b, 16, 8);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::MissingSection));
    let mut b = original.clone();
    put32(&mut b, 16, u32::MAX);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::Truncated));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 8, 473);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::Misaligned));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 8, 248);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::Overlap));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 8, u64::MAX);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::ArithmeticOverflow));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 8, 0);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::OutOfBounds));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 8, 1176);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::OutOfBounds));
    let mut b = original.clone();
    put64(&mut b, entry(2) + 16, 95);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::LengthMismatch));
    let mut b = original;
    put32(&mut b, entry(2) + 4, u32::MAX);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::LengthMismatch));
}

#[test]
fn inter_section_and_trailing_padding_must_be_zero() {
    let mut d = quad_desc(0, 100);
    d.positions.truncate(3);
    d.normals.truncate(3);
    d.indices.truncate(3);
    d.tri_local_face_ids.truncate(1);
    d.face_step_ids.truncate(1);
    d.edge_groups.clear();
    d.edge_segments.clear();
    d.vertex_anchors.clear();
    let body = BodyMeshData::try_new(d).unwrap();
    let mut b = encode_mesh_edges(&[body]).unwrap();
    let gap = offset(&b, 2) + 36;
    assert_eq!(offset(&b, 3), gap + 4);
    b[gap] = 1;
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::NonZeroPadding));
    let mut b = ebom_bytes();
    *b.last_mut().unwrap() = 1;
    assert_eq!(decode_ebom_meta(&b), Err(CodecError::NonZeroPadding));
    let mut b = audit_bytes();
    *b.last_mut().unwrap() = 1;
    assert_eq!(decode_import_audit(&b), Err(CodecError::NonZeroPadding));
}

#[test]
fn every_record_pad_is_checked() {
    for (id, at) in [(1, 12), (1, 36), (6, 4), (7, 12)] {
        assert_eq!(mesh_change(id, at, 1), CodecError::NonZeroPadding);
    }
    for (id, at) in [(1, 4), (2, 28), (3, 164)] {
        assert_eq!(ebom_change(id, at, 1), CodecError::NonZeroPadding);
    }
    for (id, at) in [(1, 60), (2, 12)] {
        assert_eq!(audit_change(id, at, 1), CodecError::NonZeroPadding);
    }
}

#[test]
fn local_mesh_indices_and_identity_columns_are_checked() {
    for (id, at) in [(4, 0), (5, 0), (6, 0), (7, 0), (9, 0)] {
        assert_eq!(mesh_change(id, at, u32::MAX), CodecError::IndexOutOfRange);
    }
}

#[test]
fn csr_ranges_cover_every_section_exactly_and_preserve_triangle_boundaries() {
    for at in [64, 72, 80, 88, 96, 104] {
        assert_eq!(mesh_change(1, at, 1), CodecError::CsrViolation);
        assert_eq!(mesh_change(1, 112 + at, 0), CodecError::CsrViolation);
    }
    assert_eq!(mesh_change(1, 68, 5), CodecError::CsrViolation);
    assert_eq!(mesh_change(1, 76, 5), CodecError::CsrViolation);
    assert_eq!(mesh_change(1, 112 + 108, 1), CodecError::CsrViolation);
    assert_eq!(mesh_change(1, 68, u32::MAX), CodecError::CsrViolation);
    assert_eq!(mesh_change(7, 4, 1), CodecError::CsrViolation);
    assert_eq!(mesh_change(7, 8, 0), CodecError::CsrViolation);
    assert_eq!(
        mesh_change(7, 24 + 8, u32::MAX),
        CodecError::ArithmeticOverflow
    );
}

#[test]
fn cross_section_counts_and_aabb_bits_are_checked() {
    assert_eq!(
        mesh_change(1, 52, 2.0f32.to_bits()),
        CodecError::LengthMismatch
    );
    // Numerically equal signed zero is not bit-equal.
    assert_eq!(
        mesh_change(1, 40, (-0.0f32).to_bits()),
        CodecError::LengthMismatch
    );
    assert_eq!(ebom_change(1, 16, 99), CodecError::LengthMismatch);
    assert_eq!(ebom_change(1, 20, 99), CodecError::LengthMismatch);
    let mut b = mesh_bytes();
    put32(&mut b, entry(3) + 4, 7);
    put64(&mut b, entry(3) + 16, 84);
    let removed = offset(&b, 3) + 84;
    b[removed..removed + 12].fill(0);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::LengthMismatch));
    let mut b = mesh_bytes();
    put32(&mut b, entry(5) + 4, 3);
    put64(&mut b, entry(5) + 16, 12);
    let removed = offset(&b, 5) + 12;
    b[removed..removed + 4].fill(0);
    assert_eq!(decode_mesh_edges(&b), Err(CodecError::LengthMismatch));
}

#[test]
fn strings_and_parent_node_ranges_are_checked() {
    assert_eq!(ebom_change(2, 20, u32::MAX), CodecError::IndexOutOfRange);
    assert_eq!(ebom_change(2, 24, u32::MAX), CodecError::IndexOutOfRange);
    assert_eq!(
        ebom_change(2, 32 + 4, u32::MAX),
        CodecError::IndexOutOfRange
    );
    assert_eq!(ebom_change(3, 4, u32::MAX), CodecError::IndexOutOfRange);
    assert_eq!(audit_change(3, 24, u32::MAX), CodecError::IndexOutOfRange);
    assert_eq!(audit_change(3, 28, u32::MAX), CodecError::IndexOutOfRange);
    let mut b = ebom_bytes();
    let s = offset(&b, 4);
    b[s] = 0xff;
    assert_eq!(decode_ebom_meta(&b), Err(CodecError::InvalidUtf8));
    let mut b = audit_bytes();
    let s = offset(&b, 4);
    b[s] = 0xff;
    assert_eq!(decode_import_audit(&b), Err(CodecError::InvalidUtf8));
    // The table is valid UTF-8, but this name starts inside a multibyte codepoint.
    let mut b = ebom_bytes();
    let node = offset(&b, 2) + 64;
    put32(&mut b, node + 20, 24);
    put32(&mut b, node + 24, 5);
    assert_eq!(decode_ebom_meta(&b), Err(CodecError::InvalidUtf8));
}

#[test]
fn unknown_enum_values_are_rejected_at_each_wire_column() {
    for (id, at) in [(1, 0), (2, 16), (3, 144), (3, 148)] {
        assert_eq!(ebom_change(id, at, u32::MAX), CodecError::InvalidEnum);
    }
    for (id, at) in [(1, 0), (2, 8), (3, 20)] {
        assert_eq!(audit_change(id, at, u32::MAX), CodecError::InvalidEnum);
    }
}

#[test]
fn bool_columns_accept_only_zero_and_one() {
    for at in [4, 8] {
        assert_eq!(mesh_change(1, at, 2), CodecError::InvalidBool);
    }
    assert_eq!(ebom_change(3, 12, 2), CodecError::InvalidBool);
    assert_eq!(audit_change(1, 56, 2), CodecError::InvalidBool);
}

#[test]
fn all_float_bearing_records_reject_nan_and_infinity() {
    for value in [
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
    ] {
        for (id, at) in [
            (1, 24),
            (1, 40),
            (1, 52),
            (2, 0),
            (3, 0),
            (8, 0),
            (8, 12),
            (9, 4),
        ] {
            assert_eq!(mesh_change(id, at, value), CodecError::NonFinite);
        }
        assert_eq!(ebom_change(3, 152, value), CodecError::NonFinite);
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [16, 16 + 15 * 8] {
            let mut b = ebom_bytes();
            let at = offset(&b, 3) + at;
            put64(&mut b, at, value.to_bits());
            assert_eq!(decode_ebom_meta(&b), Err(CodecError::NonFinite));
        }
    }
    let mut b = ebom_bytes();
    let at = offset(&b, 1) + 8;
    put64(&mut b, at, f64::NAN.to_bits());
    assert_eq!(decode_ebom_meta(&b), Err(CodecError::NonFinite));
}

#[test]
fn absent_color_has_exact_zero_storage() {
    assert_eq!(
        mesh_change(1, 112 + 24, (-0.0f32).to_bits()),
        CodecError::NonZeroPadding
    );
}

#[test]
fn validation_gates_reject_semantically_invalid_records_and_encoder_inputs() {
    let mut s = small_scene();
    s.ebom.nodes[1].parent = NodeId(2);
    assert!(matches!(
        encode_ebom_meta(&s.ebom),
        Err(CodecError::Scene(_))
    ));
    assert!(matches!(ebom_change(2, 32 + 4, 2), CodecError::Scene(_)));
    let mut a = partial_audit();
    a.summary.failed_faces = 0;
    assert!(matches!(encode_import_audit(&a), Err(CodecError::Scene(_))));
    assert!(matches!(audit_change(1, 20, 0), CodecError::Scene(_)));
    assert!(matches!(
        encode_mesh_edges(&s.bodies[1..]),
        Err(CodecError::Scene(_))
    ));
    let mut b = mesh_bytes();
    let at = offset(&b, 6) + 8;
    put64(&mut b, at, 0);
    assert!(matches!(decode_mesh_edges(&b), Err(CodecError::Scene(_))));
    let mut b = mesh_bytes();
    let at = offset(&b, 6) + 16 + 8;
    put64(&mut b, at, 101);
    assert!(matches!(decode_mesh_edges(&b), Err(CodecError::Scene(_))));
}

#[test]
fn empty_mesh_and_empty_audit_tables_roundtrip() {
    let b = encode_mesh_edges(&[]).unwrap();
    assert_eq!(decode_mesh_edges(&b).unwrap(), []);
    let a = crate::scene::ImportAudit::complete(0, 0);
    assert_eq!(
        decode_import_audit(&encode_import_audit(&a).unwrap()).unwrap(),
        a
    );
    let mut s = small_scene();
    s.ebom.instances.clear();
    for n in &mut s.ebom.nodes {
        n.name.clear();
    }
    assert_eq!(
        decode_ebom_meta(&encode_ebom_meta(&s.ebom).unwrap()).unwrap(),
        s.ebom
    );
}

#[test]
fn deterministic_byte_mutation_sweep_never_panics() {
    for original in [mesh_bytes(), ebom_bytes(), audit_bytes()] {
        for index in 0..original.len() {
            for mask in [1, 0x80, 0xff] {
                let mut bytes = original.clone();
                bytes[index] ^= mask;
                let result = std::panic::catch_unwind(|| {
                    // All three decoders see each mutation, including mutated kind fields.
                    let _ = decode_mesh_edges(&bytes);
                    let _ = decode_ebom_meta(&bytes);
                    let _ = decode_import_audit(&bytes);
                });
                assert!(result.is_ok(), "mutation at {index} xor {mask}");
            }
        }
    }
}

#[test]
fn checked_count_conversion_rejects_unrepresentable_lengths() {
    if let Some(too_many) = usize::try_from(u32::MAX).unwrap().checked_add(1) {
        assert_eq!(count(too_many), Err(CodecError::ArithmeticOverflow));
    }
    assert_eq!(add(usize::MAX, 1), Err(CodecError::ArithmeticOverflow));
    assert_eq!(mul(usize::MAX, 2), Err(CodecError::ArithmeticOverflow));
}

fn hint_row(node: u32, has_density: u32, density: f64, name: (u32, u32), source: u64) -> Vec<u8> {
    let mut w = RecordWriter::default();
    w.u32(node);
    w.u32(has_density);
    w.f64(density);
    w.u32(name.0);
    w.u32(name.1);
    w.u64(source);
    w.bytes
}

fn ebom_with_hints(rows: &[Vec<u8>]) -> Vec<u8> {
    let b = ebom_bytes();
    let mut sections = Vec::new();
    for (id, stride) in [(1, 24), (2, 32), (3, 168), (4, 1)] {
        let at = entry(id);
        let start = offset(&b, id);
        let len = usize::try_from(u64_at(&b, at + 16)).unwrap();
        sections.push(
            Section::new(
                id,
                u32_at(&b, at + 4),
                stride,
                b[start..start + len].to_vec(),
            )
            .unwrap(),
        );
    }
    let count = u32::try_from(rows.len()).unwrap();
    sections.push(Section::new(5, count, 32, rows.concat()).unwrap());
    SlartContainerWriter::encode(ArtifactKind::EbomMeta, sections).unwrap()
}

#[test]
fn optional_material_hints_pass_through_without_changing_the_scene() {
    let rows = [
        hint_row(1, 1, 7850.0, (0, 4), 11),
        hint_row(2, 0, 0.0, (0, 0), 12),
    ];
    let decoded = decode_ebom_meta(&ebom_with_hints(&rows)).unwrap();
    assert_eq!(decoded, small_scene().ebom);
    assert_eq!(
        decode_ebom_meta(&ebom_with_hints(&[])).unwrap(),
        small_scene().ebom
    );
}

#[test]
fn malformed_material_hints_are_rejected() {
    let bad = |row: Vec<u8>| decode_ebom_meta(&ebom_with_hints(&[row])).unwrap_err();
    assert_eq!(bad(hint_row(1, 2, 0.0, (0, 0), 1)), CodecError::InvalidBool);
    assert_eq!(
        bad(hint_row(1, 0, 1.0, (0, 0), 1)),
        CodecError::NonZeroPadding
    );
    assert_eq!(
        bad(hint_row(0, 0, 0.0, (0, 0), 1)),
        CodecError::IndexOutOfRange
    );
    assert_eq!(
        bad(hint_row(99, 0, 0.0, (0, 0), 1)),
        CodecError::IndexOutOfRange
    );
    assert_eq!(
        bad(hint_row(1, 0, 0.0, (0, 9999), 1)),
        CodecError::IndexOutOfRange
    );
    assert_eq!(
        bad(hint_row(1, 1, f64::NAN, (0, 0), 1)),
        CodecError::NonFinite
    );
    // Offset 24 lies inside a multibyte character of the node-name table.
    assert_eq!(
        bad(hint_row(1, 0, 0.0, (24, 1), 1)),
        CodecError::InvalidUtf8
    );
}

#[test]
fn world_matrix_that_does_not_fit_f32_is_rejected() {
    let mut b = ebom_bytes();
    let at = offset(&b, 3) + 16;
    put64(&mut b, at, 1.0e300f64.to_bits());
    assert_eq!(decode_ebom_meta(&b), Err(CodecError::NonFinite));
}
