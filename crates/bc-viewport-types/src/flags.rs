// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Orthogonal per-instance render flag bitfield (std-only, no `bitflags`).

use crate::slart::DiffTag;
use bytemuck::{Pod, Zeroable};
use core::ops::{BitAnd, BitOr, BitOrAssign, Not};

/// Per-instance render flags uploaded verbatim to the GPU instance buffer.
///
/// Bit layout: 0 `VISIBLE`, 1 `GHOST`, 2 `SECTION_EXCLUDE`,
/// 3 `SELECTED_PART`, 4 `HOVERED_PART`, 5 `CLOSED_SOLID`, 6 `REV_OLD`,
/// 7 `REV_NEW`, 8..9 `DIFF_TAG`, 10 `MIRRORED`. Bits 11..31 are reserved zero.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct RenderFlags(u32);

impl RenderFlags {
    pub const EMPTY: Self = Self(0);
    pub const VISIBLE: Self = Self(1 << 0);
    pub const GHOST: Self = Self(1 << 1);
    pub const SECTION_EXCLUDE: Self = Self(1 << 2);
    pub const SELECTED_PART: Self = Self(1 << 3);
    pub const HOVERED_PART: Self = Self(1 << 4);
    pub const CLOSED_SOLID: Self = Self(1 << 5);
    pub const REV_OLD: Self = Self(1 << 6);
    pub const REV_NEW: Self = Self(1 << 7);
    pub const DIFF_TAG_SHIFT: u32 = 8;
    /// 2-bit field mask (bits 8..9).
    pub const DIFF_TAG: Self = Self(0b11 << Self::DIFF_TAG_SHIFT);
    pub const MIRRORED: Self = Self(1 << 10);
    pub const ALL_KNOWN: Self = Self(0x7FF);

    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Fail-closed constructor: rejects any reserved bit.
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::ALL_KNOWN.0 == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// `const` counterpart of `|`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    pub fn set(&mut self, other: Self, on: bool) {
        if on {
            self.insert(other)
        } else {
            self.remove(other)
        }
    }

    pub fn diff_tag(self) -> DiffTag {
        // The masked 2-bit value is always a valid DiffTag discriminant.
        match (self.0 & Self::DIFF_TAG.0) >> Self::DIFF_TAG_SHIFT {
            0 => DiffTag::Unchanged,
            1 => DiffTag::Modified,
            2 => DiffTag::Added,
            _ => DiffTag::Removed,
        }
    }

    pub fn set_diff_tag(&mut self, tag: DiffTag) {
        self.0 = (self.0 & !Self::DIFF_TAG.0) | ((tag as u32) << Self::DIFF_TAG_SHIFT);
    }
}

impl BitOr for RenderFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for RenderFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for RenderFlags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl Not for RenderFlags {
    type Output = Self;
    /// Complement restricted to known bits so reserved bits stay zero.
    fn not(self) -> Self {
        Self(!self.0 & Self::ALL_KNOWN.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_positions_match_architecture() {
        let expected: [(RenderFlags, u32); 10] = [
            (RenderFlags::VISIBLE, 0x001),
            (RenderFlags::GHOST, 0x002),
            (RenderFlags::SECTION_EXCLUDE, 0x004),
            (RenderFlags::SELECTED_PART, 0x008),
            (RenderFlags::HOVERED_PART, 0x010),
            (RenderFlags::CLOSED_SOLID, 0x020),
            (RenderFlags::REV_OLD, 0x040),
            (RenderFlags::REV_NEW, 0x080),
            (RenderFlags::DIFF_TAG, 0x300),
            (RenderFlags::MIRRORED, 0x400),
        ];
        let mut union = 0u32;
        for (flag, bits) in expected {
            assert_eq!(flag.bits(), bits);
            assert_eq!(union & bits, 0, "flags must be orthogonal");
            union |= bits;
        }
        assert_eq!(union, RenderFlags::ALL_KNOWN.bits());
        assert_eq!(core::mem::size_of::<RenderFlags>(), 4);
        assert_eq!(
            bytemuck::bytes_of(&RenderFlags::MIRRORED),
            &0x400u32.to_ne_bytes()
        );
    }

    #[test]
    fn diff_tag_field_roundtrips_without_touching_other_bits() {
        let mut f = RenderFlags::VISIBLE | RenderFlags::MIRRORED;
        for tag in [
            DiffTag::Modified,
            DiffTag::Added,
            DiffTag::Removed,
            DiffTag::Unchanged,
        ] {
            f.set_diff_tag(tag);
            assert_eq!(f.diff_tag(), tag);
            assert!(f.contains(RenderFlags::VISIBLE | RenderFlags::MIRRORED));
        }
        assert_eq!(f.bits(), 0x401);
    }

    #[test]
    fn reserved_bits_are_rejected() {
        assert_eq!(RenderFlags::from_bits(0x7FF), Some(RenderFlags::ALL_KNOWN));
        assert_eq!(RenderFlags::from_bits(0x800), None);
        assert_eq!((!RenderFlags::EMPTY).bits(), 0x7FF);
    }
}
