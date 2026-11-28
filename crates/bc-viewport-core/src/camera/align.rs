// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Deterministic face-normal alignment with the singular-cone fallback.

use bc_viewport_types::{ProjectionMode, UpAxis, ViewportParams};
use glam::DVec3;

use super::state::finite_vec;
use super::{CameraBasis, CameraCore, CameraError};

impl CameraCore {
    pub fn align_to_face(
        &mut self,
        normal: DVec3,
        face_center: DVec3,
        auto_ortho: bool,
    ) -> Result<(), CameraError> {
        let normal = finite_vec(normal, "face normal")?;
        let center = finite_vec(face_center, "face center")?;
        let scale = normal.abs().max_element();
        if scale == 0.0 {
            return Err(CameraError::ZeroVector("face normal"));
        }
        // Scale first to avoid overflow/underflow for finite nonzero normals.
        let back = (normal / scale).normalize();
        let world_up = self.world_up();
        let dot = back.dot(world_up);
        let up_hint = if dot.abs() > ViewportParams::BASELINE.align_to_face_singular_dot {
            match self.up_axis {
                UpAxis::ZUp => DVec3::Y * dot.signum(),
                UpAxis::YUp => -DVec3::Z * dot.signum(),
            }
        } else {
            world_up
        };
        let basis = CameraBasis::from_back_up(back, up_hint)?;
        self.set_auto_pivot(center)?;
        self.basis = basis;
        self.center = center;
        if auto_ortho && self.projection == ProjectionMode::Perspective {
            self.set_projection(ProjectionMode::Ortho);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::PivotState;

    #[test]
    fn random_axis_and_boundary_normals_align_with_orthonormal_rh_frame() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut normals = vec![
            DVec3::X,
            -DVec3::X,
            DVec3::Y,
            -DVec3::Y,
            DVec3::Z,
            -DVec3::Z,
        ];
        for _ in 0..5000 {
            normals.push(DVec3::new(rnd(), rnd(), rnd()));
        }
        for dot in [0.9995_f64, 0.9985, -0.9995, -0.9985] {
            let side = (1.0 - dot * dot).sqrt();
            normals.push(DVec3::new(side, 0.0, dot));
            normals.push(DVec3::new(side, dot, 0.0));
        }
        let mut worst = 0.0_f64;
        for axis in [UpAxis::ZUp, UpAxis::YUp] {
            let mut c = CameraCore::default();
            c.set_up_axis(axis);
            for normal in &normals {
                c.align_to_face(*normal, DVec3::new(11.0, -22.0, 33.0), false)
                    .unwrap();
                let b = c.basis();
                let n = normal.normalize();
                let angle = b.back().cross(n).length().atan2(b.back().dot(n));
                worst = worst.max(angle);
                for v in [b.right(), b.up(), b.back()] {
                    assert!(v.is_finite() && (v.length() - 1.0).abs() < 1e-12);
                }
                assert!(b.right().dot(b.up()).abs() < 1e-12);
                assert!((b.right().cross(b.up()) - b.back()).length() < 1e-12);
                let dot = n.dot(c.world_up());
                let hint = if dot.abs() > ViewportParams::BASELINE.align_to_face_singular_dot {
                    if axis == UpAxis::ZUp {
                        DVec3::Y * dot.signum()
                    } else {
                        -DVec3::Z * dot.signum()
                    }
                } else {
                    c.world_up()
                };
                let expected_up = (hint - n * hint.dot(n)).normalize();
                assert!((b.up() - expected_up).length() < 1e-12);
            }
            for normal in [
                DVec3::splat(f64::MAX),
                DVec3::X * f64::MIN_POSITIVE,
                DVec3::Y * f64::from_bits(1),
            ] {
                c.align_to_face(normal, DVec3::ZERO, false).unwrap();
                assert!(c.basis.back().is_finite());
            }
        }
        println!("align worst angle radians = {worst:.17e}");
        assert!(worst <= ViewportParams::BASELINE.align_to_face_max_residual_rad);
    }

    #[test]
    fn alignment_preserves_scale_and_obeys_auto_ortho_and_pivot_lock() {
        for mode in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            for auto_ortho in [false, true] {
                for locked in [false, true] {
                    let mut c = CameraCore::default();
                    c.set_projection(mode);
                    c.set_ortho_height(1234.5).unwrap();
                    let old_pivot = DVec3::new(5.0, 6.0, 7.0);
                    if locked {
                        c.lock_pivot(old_pivot).unwrap();
                    } else {
                        c.set_auto_pivot(old_pivot).unwrap();
                    }
                    let center = DVec3::new(-100.0, 200.0, 300.0);
                    c.align_to_face(DVec3::new(0.4, -0.5, 0.6), center, auto_ortho)
                        .unwrap();
                    assert_eq!(c.center(), center);
                    assert_eq!(c.ortho_height(), 1234.5);
                    assert_eq!(
                        c.projection(),
                        if auto_ortho {
                            ProjectionMode::Ortho
                        } else {
                            mode
                        }
                    );
                    assert_eq!(
                        c.pivot(),
                        if locked {
                            PivotState::Locked(old_pivot)
                        } else {
                            PivotState::AutoSurface(center)
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_normals_and_centers_are_atomic_rejections() {
        let mut c = CameraCore::default();
        c.set_projection(ProjectionMode::Perspective);
        c.lock_pivot(DVec3::X).unwrap();
        let before = c.clone();
        for normal in [
            DVec3::ZERO,
            DVec3::splat(f64::NAN),
            DVec3::new(1.0, f64::INFINITY, 0.0),
        ] {
            assert!(c.align_to_face(normal, DVec3::Y, true).is_err());
            assert_eq!(c, before);
        }
        for center in [DVec3::splat(f64::NAN), DVec3::splat(f64::INFINITY)] {
            assert!(c.align_to_face(DVec3::Y, center, true).is_err());
            assert_eq!(c, before);
        }
    }
}
