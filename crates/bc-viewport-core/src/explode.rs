// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Axial / radial explode interpolation.
//!
//! This is the pure-CPU equivalent of the reference UI explode model: a part's
//! drawn transform is `world' = translate(offset) * world`, where the offset
//! depends on the slider `amount` and the mode. `amount <= 0` returns the
//! original matrix untouched (bit-identical, no multiply) so a collapsed
//! explode cannot perturb any existing transform, pick or golden image.
//!
//! Offset rules (`a = amount`, `ex` = the occurrence's `explode_axis`,
//! `pc` = centre of the occurrence's unexploded world AABB, `ac` = centre of
//! the union of all occurrence world AABBs in the scene):
//! - `Axial`: `o = ex * a`. `ex` is used verbatim, not normalised, so a
//!   zero-length axis yields a zero offset instead of a NaN direction.
//! - `Radial`: `o = (pc - ac) * RADIAL_FACTOR * a`; parts whose centre is
//!   within `RADIAL_NEAR_CENTER_MM` of `ac` have no usable radial direction
//!   and fall back to `ex * a * RADIAL_NEAR_CENTER_AXIS_SCALE`.
//!
//! The three constants are the reference formula's values and are tunable;
//! they are not a settled baseline.
//!
//! Separation monotonicity: for two parts with offsets `o1, o2` the squared
//! distance is `|d|² + 2a·d·Δo + a²|Δo|²` (`d = pc1 - pc2`, `Δo = o1 - o2`),
//! whose derivative at `a >= 0` is non-negative whenever `d·Δo >= 0` — i.e.
//! whenever the two offsets push the pair apart rather than past each other.
//! Radial mode satisfies this for every pair outside the near-centre disc and
//! axial mode whenever the axes carry the parts away from each other (`d·Δo`
//! is only negative for parts whose authored axes point inwards).

use bc_viewport_types::ExplodeSpec;
use glam::{Mat4, Vec3};

/// Radial offset per unit of `amount`, in multiples of the part's distance
/// from the assembly centre (reference UI formula).
pub const RADIAL_FACTOR: f32 = 1.5;
/// Parts nearer than this to the assembly centre (mm) use the axial fallback
/// instead of a radial offset; their radial direction is ill-conditioned.
pub const RADIAL_NEAR_CENTER_MM: f32 = 6.0;
/// Fallback scale applied to `explode_axis * amount` for near-centre parts.
pub const RADIAL_NEAR_CENTER_AXIS_SCALE: f32 = 0.6;

/// Stateless offset rule: one `ExplodeSpec` plus the assembly centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplodeInterpolator {
    spec: ExplodeSpec,
    assembly_center: Vec3,
}

impl ExplodeInterpolator {
    /// `assembly_center` must be finite; it is the centre of the union of all
    /// unexploded occurrence world AABBs (see `SceneStore::exploded_scene_aabb`).
    pub fn new(spec: ExplodeSpec, assembly_center: Vec3) -> Self {
        Self {
            spec,
            assembly_center,
        }
    }

    pub fn spec(&self) -> ExplodeSpec {
        self.spec
    }

    pub fn assembly_center(&self) -> Vec3 {
        self.assembly_center
    }

    /// True when the spec collapses every part onto its original transform.
    pub fn is_disabled(&self) -> bool {
        self.spec.is_disabled()
    }

    /// Offset for one part. `part_center` is the centre of its unexploded
    /// world AABB; `explode_axis` is the authored axis and is used unnormalised.
    /// A non-finite axis or part centre cannot contribute a usable direction,
    /// so it yields a zero offset instead of poisoning the matrix with NaN —
    /// the scene gate rejects such data, but this stays total for hand-built
    /// [`ExplodeSpec`]/record input.
    pub fn offset(&self, part_center: Vec3, explode_axis: [f32; 3]) -> Vec3 {
        let amount = self.spec.amount;
        // `is_finite` also rejects a NaN amount, which `amount <= 0.0` alone
        // would let through into the multiplication.
        if !amount.is_finite() || amount <= 0.0 {
            return Vec3::ZERO;
        }
        let axis = Vec3::from_array(explode_axis);
        if !axis.is_finite() || !part_center.is_finite() {
            return Vec3::ZERO;
        }
        match self.spec.mode {
            bc_viewport_types::ExplodeMode::Axial => axis * amount,
            bc_viewport_types::ExplodeMode::Radial => {
                let radial = part_center - self.assembly_center;
                if !radial.is_finite() {
                    return Vec3::ZERO;
                }
                if radial.length() < RADIAL_NEAR_CENTER_MM {
                    axis * (amount * RADIAL_NEAR_CENTER_AXIS_SCALE)
                } else {
                    radial * (RADIAL_FACTOR * amount)
                }
            }
        }
    }

    /// `translate(offset) * world`, pre-multiplied so the offset is applied in
    /// world space. With `amount <= 0` the input matrix is returned unchanged.
    pub fn offset_world(&self, world: Mat4, offset: Vec3) -> Mat4 {
        if !self.spec.amount.is_finite()
            || self.spec.amount <= 0.0
            || offset == Vec3::ZERO
            || !offset.is_finite()
        {
            return world;
        }
        Mat4::from_translation(offset) * world
    }

    /// Convenience: offset and pre-multiply in one step.
    pub fn world(&self, world: Mat4, part_center: Vec3, explode_axis: [f32; 3]) -> Mat4 {
        let offset = self.offset(part_center, explode_axis);
        self.offset_world(world, offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_viewport_types::ExplodeMode;

    fn spec(amount: f32, mode: ExplodeMode) -> ExplodeSpec {
        ExplodeSpec::new(amount, mode).unwrap()
    }

    #[test]
    fn axial_offset_uses_the_authored_axis_verbatim() {
        let i = ExplodeInterpolator::new(spec(0.5, ExplodeMode::Axial), Vec3::ZERO);
        assert_eq!(
            i.offset(Vec3::new(3.0, 4.0, 0.0), [62.0, 0.0, 0.0]),
            Vec3::new(31.0, 0.0, 0.0)
        );
        let full =
            ExplodeInterpolator::new(spec(1.0, ExplodeMode::Axial), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(
            full.offset(Vec3::ZERO, [0.0, -8.0, 2.5]),
            Vec3::new(0.0, -8.0, 2.5)
        );
    }

    #[test]
    fn radial_offset_scales_the_offset_from_the_assembly_centre() {
        let i = ExplodeInterpolator::new(spec(0.5, ExplodeMode::Radial), Vec3::new(0.0, 0.0, 10.0));
        assert_eq!(
            i.offset(Vec3::new(20.0, 0.0, 10.0), [62.0, 0.0, 0.0]),
            Vec3::new(15.0, 0.0, 0.0),
            "20 mm * 1.5 * 0.5"
        );
        let i = ExplodeInterpolator::new(spec(1.0, ExplodeMode::Radial), Vec3::ZERO);
        assert_eq!(
            i.offset(Vec3::new(0.0, -40.0, 0.0), [1.0, 0.0, 0.0]),
            Vec3::new(0.0, -60.0, 0.0)
        );
    }

    #[test]
    fn radial_near_centre_falls_back_to_the_scaled_axis() {
        let i = ExplodeInterpolator::new(spec(1.0, ExplodeMode::Radial), Vec3::new(5.0, 0.0, 0.0));
        // 5.999 mm from the centre: still inside the near-centre disc.
        let near = i.offset(Vec3::new(5.0, 5.999, 0.0), [0.0, 20.0, 0.0]);
        assert_eq!(near, Vec3::new(0.0, 12.0, 0.0), "20 * 1 * 0.6");
        // Exactly 6 mm is outside (strict `<`): radial rule.
        let far = i.offset(Vec3::new(5.0, 6.0, 0.0), [0.0, 20.0, 0.0]);
        assert_eq!(far, Vec3::new(0.0, 9.0, 0.0), "6 * 1.5 * 1");
    }

    #[test]
    fn zero_axis_and_zero_amount_are_exact_no_ops() {
        let axial = ExplodeInterpolator::new(spec(1.0, ExplodeMode::Axial), Vec3::ZERO);
        assert_eq!(axial.offset(Vec3::new(9.0, 9.0, 9.0), [0.0; 3]), Vec3::ZERO);
        let radial =
            ExplodeInterpolator::new(spec(1.0, ExplodeMode::Radial), Vec3::new(4.0, 0.0, 0.0));
        assert_eq!(
            radial.offset(Vec3::new(4.0, 1.0, 0.0), [0.0; 3]),
            Vec3::ZERO
        );
        let world = Mat4::from_rotation_y(0.3) * Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let collapsed = ExplodeInterpolator::new(ExplodeSpec::default(), Vec3::ZERO);
        assert_eq!(
            collapsed.world(world, Vec3::new(7.0, 7.0, 7.0), [3.0, 0.0, 0.0]),
            world
        );
        assert_eq!(
            collapsed
                .world(world, Vec3::new(7.0, 7.0, 7.0), [3.0, 0.0, 0.0])
                .to_cols_array(),
            world.to_cols_array()
        );
    }

    #[test]
    fn world_offset_is_pre_multiplied_in_world_space() {
        let i = ExplodeInterpolator::new(spec(0.5, ExplodeMode::Axial), Vec3::ZERO);
        let world = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        let moved = i.world(world, Vec3::ZERO, [4.0, 0.0, 0.0]);
        assert_eq!(moved.w_axis.truncate(), Vec3::new(12.0, 0.0, 0.0));
        // A rotation-only part keeps its basis and moves as a whole.
        let rotated = i.world(Mat4::from_rotation_z(0.7), Vec3::ZERO, [0.0, 2.0, 0.0]);
        assert_eq!(rotated.x_axis, Mat4::from_rotation_z(0.7).x_axis);
        assert_eq!(rotated.w_axis.truncate(), Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn radial_pairwise_separation_never_decreases() {
        let center = Vec3::new(1.0, -2.0, 3.0);
        let parts = [
            Vec3::new(40.0, 0.0, 0.0),
            Vec3::new(-30.0, 25.0, 0.0),
            Vec3::new(0.0, 0.0, 60.0),
        ];
        let mut previous = None;
        for step in 0..=20 {
            let i = ExplodeInterpolator::new(spec(step as f32 / 20.0, ExplodeMode::Radial), center);
            let moved: Vec<Vec3> = parts.iter().map(|p| *p + i.offset(*p, [0.0; 3])).collect();
            let separation = moved[0].distance(moved[1]) + moved[1].distance(moved[2]);
            if let Some(p) = previous {
                assert!(separation >= p - 1e-5, "amount step {step}");
            }
            previous = Some(separation);
        }
    }
}
