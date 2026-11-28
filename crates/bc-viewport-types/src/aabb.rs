// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Axis-aligned bounding box.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Aabb3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb3 {
    /// Inverted box that any `extend` call replaces.
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    pub fn from_points<I: IntoIterator<Item = [f32; 3]>>(points: I) -> Self {
        let mut b = Self::EMPTY;
        for p in points {
            b.extend(p);
        }
        b
    }

    pub fn extend(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut b = *self;
        b.extend(other.min);
        b.extend(other.max);
        b
    }

    /// True when all components are finite and `min <= max` on every axis.
    pub fn is_valid(&self) -> bool {
        (0..3).all(|k| {
            self.min[k].is_finite() && self.max[k].is_finite() && self.min[k] <= self.max[k]
        })
    }

    pub fn center(&self) -> [f32; 3] {
        [0, 1, 2].map(|k| 0.5 * (self.min[k] + self.max[k]))
    }

    /// Half diagonal length (prototype `r`).
    pub fn radius(&self) -> f32 {
        let d = [0, 1, 2].map(|k| self.max[k] - self.min[k]);
        0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_invalid_until_extended() {
        let mut b = Aabb3::EMPTY;
        assert!(!b.is_valid());
        b.extend([1.0, -2.0, 3.0]);
        b.extend([-1.0, 2.0, 0.0]);
        assert!(b.is_valid());
        assert_eq!(b.min, [-1.0, -2.0, 0.0]);
        assert_eq!(b.max, [1.0, 2.0, 3.0]);
        assert_eq!(b.center(), [0.0, 0.0, 1.5]);
        assert_eq!(b.radius(), 0.5 * (4.0f32 + 16.0 + 9.0).sqrt());
    }

    #[test]
    fn non_finite_is_invalid() {
        let b = Aabb3 {
            min: [0.0, f32::NAN, 0.0],
            max: [1.0; 3],
        };
        assert!(!b.is_valid());
    }
}
