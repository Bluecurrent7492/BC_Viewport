// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Explode (assembly separation) contract types.
//!
//! [`ExplodeSpec`] is the UI-facing slider state; the interpolation itself
//! lives in `bc-viewport-core::explode` and the per-scene table in
//! `bc-viewport-core::scene`. Both types use a plain C layout (`f32` + `u32`
//! discriminant) so a host can pass them across the C ABI; bytemuck `Pod` is
//! not derived because a fieldless enum is not `Pod` in this workspace.

use core::fmt;

/// Which offset rule the explode applies to each part.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExplodeMode {
    /// Offset each occurrence along its own `explode_axis`.
    #[default]
    Axial = 0,
    /// Offset each occurrence radially away from the assembly centre.
    Radial = 1,
}

impl ExplodeMode {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Wire/FFI decode; `None` for a discriminant that no variant uses.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Axial),
            1 => Some(Self::Radial),
            _ => None,
        }
    }
}

/// Explode slider state: `amount` in `[0, 1]`, `mode` selects the offset rule.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplodeSpec {
    /// Collapse (`0`) to full separation (`1`).
    pub amount: f32,
    pub mode: ExplodeMode,
}

/// Why an [`ExplodeSpec`] could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExplodeError {
    /// `amount` was NaN or infinite. Rejected rather than silently collapsed
    /// to `0`, so a broken host value cannot masquerade as "no explode".
    NonFiniteAmount,
}

impl fmt::Display for ExplodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ExplodeError {}

impl ExplodeSpec {
    /// Every occurrence at its original world transform.
    pub const DISABLED: Self = Self {
        amount: 0.0,
        mode: ExplodeMode::Axial,
    };

    /// Validates `amount` and clamps it into the valid `[0, 1]` interval.
    pub fn new(amount: f32, mode: ExplodeMode) -> Result<Self, ExplodeError> {
        if !amount.is_finite() {
            return Err(ExplodeError::NonFiniteAmount);
        }
        Ok(Self {
            amount: amount.clamp(0.0, 1.0),
            mode,
        })
    }

    pub fn is_disabled(self) -> bool {
        self.amount <= 0.0
    }
}

impl Default for ExplodeSpec {
    fn default() -> Self {
        Self::DISABLED
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn default_is_collapsed_axial() {
        let d = ExplodeSpec::default();
        assert_eq!(d, ExplodeSpec::DISABLED);
        assert_eq!((d.amount, d.mode), (0.0, ExplodeMode::Axial));
        assert!(d.is_disabled());
    }

    #[test]
    fn constructor_clamps_and_rejects_non_finite() {
        assert_eq!(
            ExplodeSpec::new(0.5, ExplodeMode::Radial).unwrap(),
            ExplodeSpec {
                amount: 0.5,
                mode: ExplodeMode::Radial
            }
        );
        assert_eq!(
            ExplodeSpec::new(2.5, ExplodeMode::Axial).unwrap().amount,
            1.0
        );
        assert_eq!(
            ExplodeSpec::new(-3.0, ExplodeMode::Axial).unwrap().amount,
            0.0
        );
        assert_eq!(
            ExplodeSpec::new(f32::NAN, ExplodeMode::Axial),
            Err(ExplodeError::NonFiniteAmount)
        );
        assert_eq!(
            ExplodeSpec::new(f32::INFINITY, ExplodeMode::Radial),
            Err(ExplodeError::NonFiniteAmount)
        );
        assert_eq!(
            ExplodeSpec::new(f32::NEG_INFINITY, ExplodeMode::Radial),
            Err(ExplodeError::NonFiniteAmount)
        );
    }

    #[test]
    fn layout_is_a_c_pod_pair() {
        assert_eq!(size_of::<ExplodeSpec>(), 8);
        assert_eq!(ExplodeMode::Axial.as_u32(), 0);
        assert_eq!(ExplodeMode::Radial.as_u32(), 1);
        assert_eq!(ExplodeMode::from_u32(0), Some(ExplodeMode::Axial));
        assert_eq!(ExplodeMode::from_u32(1), Some(ExplodeMode::Radial));
        assert_eq!(ExplodeMode::from_u32(2), None);
    }
}
