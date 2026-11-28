// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Strongly typed identifiers.

use bytemuck::{Pod, Zeroable};

macro_rules! id_type {
    ($(#[$m:meta])* $name:ident($inner:ty)) => {
        $(#[$m])*
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
        pub struct $name(pub $inner);

        impl $name {
            pub const fn get(self) -> $inner {
                self.0
            }
        }
    };
}

id_type!(
    /// Monotonic scene generation; bumped on every successful scene load/replace.
    SceneGeneration(u64)
);
id_type!(
    /// Monotonic picking revision; bumped whenever pickable state changes.
    PickRevision(u64)
);
id_type!(
    /// Dense 0-based index into the immutable body mesh pool.
    BodyDefId(u32)
);
id_type!(
    /// 1-based instance (occurrence) id. `0` is reserved for the background.
    InstanceId(u32)
);
id_type!(
    /// Dense 0-based face index local to one body definition.
    LocalFaceId(u32)
);
id_type!(
    /// Dense 0-based edge-group index local to one body definition.
    LocalEdgeId(u32)
);
id_type!(
    /// Dense 0-based vertex-anchor index local to one body definition.
    LocalVertexId(u32)
);
id_type!(
    /// 1-based assembly tree node id. `0` means "no node" (root parent).
    NodeId(u32)
);
id_type!(
    /// STEP entity instance number (`#id`). `0` is never a valid STEP entity.
    StepEntityId(u64)
);

impl SceneGeneration {
    /// Next generation, or `None` on `u64` exhaustion (monotonicity is never violated).
    pub const fn checked_next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

impl PickRevision {
    /// Next revision, or `None` on `u64` exhaustion.
    pub const fn checked_next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

impl InstanceId {
    pub const BACKGROUND: Self = Self(0);

    pub const fn is_background(self) -> bool {
        self.0 == 0
    }

    /// Instance id for a 0-based array index, `None` if it does not fit in `u32`.
    pub fn from_index(index: usize) -> Option<Self> {
        u32::try_from(index).ok()?.checked_add(1).map(Self)
    }

    /// 0-based array index; `None` for the background id.
    pub fn index(self) -> Option<usize> {
        self.0.checked_sub(1).map(|v| v as usize)
    }
}

impl NodeId {
    pub const NONE: Self = Self(0);

    pub fn from_index(index: usize) -> Option<Self> {
        u32::try_from(index).ok()?.checked_add(1).map(Self)
    }

    pub fn index(self) -> Option<usize> {
        self.0.checked_sub(1).map(|v| v as usize)
    }
}

impl StepEntityId {
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn id_layouts_are_transparent() {
        assert_eq!(size_of::<SceneGeneration>(), 8);
        assert_eq!(size_of::<PickRevision>(), 8);
        assert_eq!(size_of::<StepEntityId>(), 8);
        assert_eq!(size_of::<BodyDefId>(), 4);
        assert_eq!(size_of::<InstanceId>(), 4);
        assert_eq!(size_of::<LocalFaceId>(), 4);
        assert_eq!(size_of::<LocalEdgeId>(), 4);
        assert_eq!(size_of::<LocalVertexId>(), 4);
        assert_eq!(size_of::<NodeId>(), 4);
        assert_eq!(align_of::<InstanceId>(), align_of::<u32>());
        assert_eq!(
            bytemuck::bytes_of(&InstanceId(0x0102_0304)),
            &0x0102_0304u32.to_ne_bytes()
        );
    }

    #[test]
    fn instance_id_is_one_based() {
        assert!(InstanceId::BACKGROUND.is_background());
        assert_eq!(InstanceId::BACKGROUND.index(), None);
        assert_eq!(InstanceId::from_index(0), Some(InstanceId(1)));
        assert_eq!(InstanceId(56).index(), Some(55));
        assert_eq!(InstanceId::from_index(u32::MAX as usize), None);
    }

    #[test]
    fn generation_is_monotonic_and_overflow_safe() {
        assert_eq!(SceneGeneration(4).checked_next(), Some(SceneGeneration(5)));
        assert_eq!(SceneGeneration(u64::MAX).checked_next(), None);
        assert_eq!(PickRevision(u64::MAX).checked_next(), None);
    }
}
