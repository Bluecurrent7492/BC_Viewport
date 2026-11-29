// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `SLART001`-compatible shared constants and enumerations (Core v1.0 draft).
//!
//! Wire framing and record layouts live in `bc-viewport-core::codec::slart001`;
//! this module only fixes the shared vocabulary.

pub const SLART001_MAGIC: [u8; 8] = *b"SLART001";
/// major = 1, minor = 0.
pub const SLART001_SCHEMA_V1: u32 = 0x0001_0000;
pub const SLART001_HEADER_BYTES: usize = 32;
pub const SLART001_SECTION_ENTRY_BYTES: usize = 24;
pub const SLART001_ALIGN: usize = 8;

macro_rules! wire_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $var:ident = $val:literal),+ $(,)? }) => {
        $(#[$m])*
        #[repr(u32)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $name { $($(#[$vm])* $var = $val),+ }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$var),+];

            /// Fail-closed decode of the wire value.
            pub const fn from_u32(v: u32) -> Option<Self> {
                match v {
                    $($val => Some(Self::$var),)+
                    _ => None,
                }
            }

            pub const fn as_u32(self) -> u32 {
                self as u32
            }
        }
    };
}

wire_enum!(
    ArtifactKind {
        EbomMeta = 2,
        MeshEdges = 3,
        ImportAudit = 7,
    }
);

wire_enum!(
    /// `0=COMPLETE`, `1=PARTIAL`, `2=EMPTY_AFTER_FILTER`.
    PublishCompleteness {
        Complete = 0,
        Partial = 1,
        EmptyAfterFilter = 2,
    }
);

wire_enum!(
    NodeKind {
        Asm = 0,
        SolidPart = 1,
        OpenSheet = 2,
        EmptyRepresentation = 3,
    }
);

wire_enum!(
    /// Which revision(s) of a dual-revision pair an occurrence belongs to.
    RevisionTag {
        Both = 0,
        Old = 1,
        New = 2,
    }
);

wire_enum!(
    /// Matches `RenderFlags::DIFF_TAG` (0=Unchanged, 1=Modified, 2=Added, 3=Removed).
    DiffTag {
        Unchanged = 0,
        Modified = 1,
        Added = 2,
        Removed = 3,
    }
);

wire_enum!(
    /// `SL_IMPORT_AUDIT` `FILTERED_ITEMS.category` (categories).
    FilteredCategory {
        SheetQuilt = 0,
        WireframeSketch = 1,
        HiddenLayer = 2,
        EmptyNode = 3,
        UnsupportedItem = 4,
    }
);

wire_enum!(
    /// Whether a `SL_IMPORT_AUDIT` failure row is a body or a face failure.
    FailureScope {
        Body = 0,
        Face = 1,
    }
);

/// `SL_EBOM_META` section ids.
pub mod ebom_section {
    pub const META_HEADER: u32 = 1;
    pub const TREE_NODES: u32 = 2;
    pub const OCCURRENCES: u32 = 3;
    pub const STRING_TABLE: u32 = 4;
    /// Optional; validated and ignored by this core.
    pub const MATERIAL_HINTS: u32 = 5;
}

/// `SL_MESH_EDGES` section ids (fixed order).
pub mod mesh_section {
    pub const BODY_DEFS: u32 = 1;
    pub const MESH_POSITIONS: u32 = 2;
    pub const MESH_NORMALS: u32 = 3;
    pub const MESH_INDICES: u32 = 4;
    pub const TRI_LOCAL_FACE_IDS: u32 = 5;
    pub const FACE_ID_BIJECTION: u32 = 6;
    pub const EDGE_GROUPS: u32 = 7;
    pub const EDGE_SEGMENTS: u32 = 8;
    pub const VERTEX_ANCHORS: u32 = 9;
}

/// `SL_IMPORT_AUDIT` section ids. The combined `FAILED_BODIES & FAILED_FACES`
/// table is one section (rows carry `FailureScope`); `reason_name_offset/len`
/// reference a dedicated UTF-8 string table section.
pub mod audit_section {
    pub const SUMMARY: u32 = 1;
    pub const FILTERED_ITEMS: u32 = 2;
    pub const FAILED_ENTITIES: u32 = 3;
    pub const STRING_TABLE: u32 = 4;
}

/// `SL_IMPORT_MASK_KNOWN`.
pub const SL_IMPORT_MASK_KNOWN: u32 = 0x0000_000F;
/// Empty-node policy / isolation-mode maxima (`0..=2`).
pub const SL_EMPTY_NODE_POLICY_MAX: u32 = 2;
pub const SL_ISOLATION_MODE_MAX: u32 = 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_values_are_fixed() {
        assert_eq!(&SLART001_MAGIC, b"SLART001");
        assert_eq!(SLART001_SCHEMA_V1, 0x0001_0000);
        assert_eq!(ArtifactKind::EbomMeta.as_u32(), 2);
        assert_eq!(ArtifactKind::MeshEdges.as_u32(), 3);
        assert_eq!(ArtifactKind::ImportAudit.as_u32(), 7);
        assert_eq!(ArtifactKind::from_u32(1), None);
        assert_eq!(ebom_section::MATERIAL_HINTS, 5);
        assert_eq!(
            PublishCompleteness::from_u32(2),
            Some(PublishCompleteness::EmptyAfterFilter)
        );
        assert_eq!(PublishCompleteness::from_u32(3), None);
        assert_eq!(NodeKind::from_u32(4), None);
        assert_eq!(DiffTag::Removed.as_u32(), 3);
        assert_eq!(RevisionTag::from_u32(3), None);
    }

    #[test]
    fn every_variant_roundtrips() {
        for k in ArtifactKind::ALL {
            assert_eq!(ArtifactKind::from_u32(k.as_u32()), Some(*k));
        }
        for k in NodeKind::ALL {
            assert_eq!(NodeKind::from_u32(k.as_u32()), Some(*k));
        }
        for k in FilteredCategory::ALL {
            assert_eq!(FilteredCategory::from_u32(k.as_u32()), Some(*k));
        }
    }
}
