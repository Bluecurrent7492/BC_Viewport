// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! CPU-only finite Reversed-Z projection and logical-pixel rays.

use bc_viewport_types::{Aabb3, CameraUniform, ProjectionMode, ViewportParams};
use glam::{DMat4, DVec3, DVec4};

use super::{CameraCore, CameraError, ViewportRect};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: DVec3,
    pub dir: DVec3,
}

impl CameraCore {
    pub(crate) fn bounds_sphere(aabb: &Aabb3) -> Result<(DVec3, f64), CameraError> {
        if !aabb.is_valid() {
            return Err(CameraError::InvalidBounds);
        }
        let center = DVec3::from_array(aabb.min.map(f64::from)) * 0.5
            + DVec3::from_array(aabb.max.map(f64::from)) * 0.5;
        let radius = f64::from(aabb.radius());
        if !radius.is_finite() {
            return Err(CameraError::InvalidBounds);
        }
        Ok((center, radius))
    }

    pub fn set_scene_bounds(&mut self, aabb: &Aabb3) -> Result<(), CameraError> {
        self.install_scene_sphere(Self::bounds_sphere(aabb)?);
        Ok(())
    }

    pub fn set_projection(&mut self, mode: ProjectionMode) {
        self.projection = mode;
    }

    pub fn persp_distance(&self) -> f64 {
        self.ortho_height / (2.0 * self.half_fov_tan())
    }

    pub fn ortho_height_from_distance(&self, distance: f64) -> f64 {
        2.0 * distance * self.half_fov_tan()
    }

    fn half_fov_tan(&self) -> f64 {
        (self.fov_y_deg.to_radians() * 0.5).tan()
    }

    fn sphere(&self) -> (DVec3, f64) {
        let (center, radius) = self
            .scene_sphere
            .unwrap_or((self.center, self.ortho_height));
        // Keep auto-clip resolvable after the uniform's f32 conversion, even for point bounds.
        (center, radius.max(self.ortho_height))
    }

    /// Relative separator is a numerical policy, not a tunable parameter.
    fn separated_far(near: f64, far: f64) -> f64 {
        far.max(near + near * 1e-9)
    }

    pub fn clip_range(&self) -> (f64, f64) {
        let p = ViewportParams::BASELINE;
        let (sphere_center, radius) = self.sphere();
        match self.projection {
            ProjectionMode::Perspective => {
                let distance = self.persp_distance();
                let ds = (self.eye() - sphere_center).dot(self.basis.back());
                let near = (distance * p.persp_near_distance_factor)
                    .max(ds - p.persp_near_radius_factor * radius);
                (
                    near,
                    Self::separated_far(near, ds + p.persp_far_radius_factor * radius),
                )
            }
            ProjectionMode::Ortho => {
                let near = p.ortho_clip_radius_factor * radius;
                (
                    near,
                    Self::separated_far(near, 3.0 * p.ortho_clip_radius_factor * radius),
                )
            }
        }
    }

    pub fn eye(&self) -> DVec3 {
        let distance = match self.projection {
            ProjectionMode::Perspective => self.persp_distance(),
            ProjectionMode::Ortho => {
                let (sphere_center, radius) = self.sphere();
                let stand_off = 2.0 * ViewportParams::BASELINE.ortho_clip_radius_factor * radius;
                (sphere_center - self.center).dot(self.basis.back()) + stand_off
            }
        };
        self.center + self.basis.back() * distance
    }

    pub fn view_matrix_f64(&self) -> DMat4 {
        let r = self.basis.right();
        let u = self.basis.up();
        let b = self.basis.back();
        let eye = self.eye();
        DMat4::from_cols(
            DVec4::new(r.x, u.x, b.x, 0.0),
            DVec4::new(r.y, u.y, b.y, 0.0),
            DVec4::new(r.z, u.z, b.z, 0.0),
            DVec4::new(-r.dot(eye), -u.dot(eye), -b.dot(eye), 1.0),
        )
    }

    pub fn proj_matrix_f64(&self, viewport: ViewportRect) -> DMat4 {
        let (near, far) = self.clip_range();
        let range = far - near;
        match self.projection {
            ProjectionMode::Perspective => {
                let f = self.half_fov_tan().recip();
                DMat4::from_cols(
                    DVec4::new(f / viewport.aspect(), 0.0, 0.0, 0.0),
                    DVec4::new(0.0, f, 0.0, 0.0),
                    DVec4::new(0.0, 0.0, near / range, -1.0),
                    DVec4::new(0.0, 0.0, near * far / range, 0.0),
                )
            }
            ProjectionMode::Ortho => {
                let hh = self.ortho_height * 0.5;
                DMat4::from_cols(
                    DVec4::new((hh * viewport.aspect()).recip(), 0.0, 0.0, 0.0),
                    DVec4::new(0.0, hh.recip(), 0.0, 0.0),
                    DVec4::new(0.0, 0.0, range.recip(), 0.0),
                    DVec4::new(0.0, 0.0, far / range, 1.0),
                )
            }
        }
    }

    pub fn view_proj_f64(&self, viewport: ViewportRect) -> DMat4 {
        self.proj_matrix_f64(viewport) * self.view_matrix_f64()
    }

    pub fn to_uniform(&self, viewport: ViewportRect) -> CameraUniform {
        CameraUniform {
            view_proj: self.view_proj_f64(viewport).as_mat4().to_cols_array_2d(),
            view: self.view_matrix_f64().as_mat4().to_cols_array_2d(),
            proj: self.proj_matrix_f64(viewport).as_mat4().to_cols_array_2d(),
            eye_world: self.eye().extend(1.0).as_vec4().to_array(),
            right_world: self.basis.right().extend(0.0).as_vec4().to_array(),
            up_world: self.basis.up().extend(0.0).as_vec4().to_array(),
            back_world: self.basis.back().extend(0.0).as_vec4().to_array(),
            viewport_params: [
                viewport.width() as f32,
                viewport.height() as f32,
                self.ortho_height as f32,
                if self.projection == ProjectionMode::Perspective {
                    1.0
                } else {
                    0.0
                },
            ],
        }
    }

    pub fn project_world_to_screen(&self, point: DVec3, viewport: ViewportRect) -> Option<DVec3> {
        let clip = self.view_proj_f64(viewport) * point.extend(1.0);
        if clip.w <= 0.0 || !clip.is_finite() {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(DVec3::new(
            (ndc.x + 1.0) * 0.5 * viewport.width(),
            (1.0 - ndc.y) * 0.5 * viewport.height(),
            ndc.z,
        ))
    }

    pub(crate) fn center_plane_offset(&self, x: f64, y: f64, viewport: ViewportRect) -> DVec3 {
        let upp = self.ortho_height / viewport.height();
        self.basis.right() * ((x - viewport.width() * 0.5) * upp)
            - self.basis.up() * ((y - viewport.height() * 0.5) * upp)
    }

    pub fn screen_ray(&self, x: f64, y: f64, viewport: ViewportRect) -> Ray {
        let offset = self.center_plane_offset(x, y, viewport);
        match self.projection {
            ProjectionMode::Perspective => Ray {
                origin: self.eye(),
                dir: (offset - self.basis.back() * self.persp_distance()).normalize(),
            },
            ProjectionMode::Ortho => Ray {
                origin: self.eye() + offset,
                dir: -self.basis.back(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: [ProjectionMode; 2] = [ProjectionMode::Ortho, ProjectionMode::Perspective];

    #[test]
    fn roundtrips_preserve_projected_center_plane_height() {
        let viewport = ViewportRect::try_new(1333.0, 777.0).unwrap();
        let mut worst = 0.0_f64;
        for height in [4.0, 520.0, 6000.0] {
            for fov in [15.0, ViewportParams::BASELINE.default_fov_y_deg, 95.0] {
                let mut c = CameraCore::default();
                c.set_center(DVec3::new(123.0, -456.0, 78.0)).unwrap();
                c.set_fov_y_deg(fov).unwrap();
                c.set_ortho_height(height).unwrap();
                let lo = c.center - c.basis.up() * height * 0.5;
                let hi = c.center + c.basis.up() * height * 0.5;
                let projected_height = |camera: &CameraCore| {
                    (camera.project_world_to_screen(hi, viewport).unwrap().y
                        - camera.project_world_to_screen(lo, viewport).unwrap().y)
                        .abs()
                };
                let initial = projected_height(&c);
                for _ in 0..100 {
                    c.set_projection(ProjectionMode::Perspective);
                    worst = worst.max((projected_height(&c) / initial - 1.0).abs());
                    let mapped = c.ortho_height_from_distance(c.persp_distance());
                    assert!(
                        (mapped / height - 1.0).abs()
                            <= ViewportParams::BASELINE.ortho_persp_roundtrip_rel_tol
                    );
                    c.set_projection(ProjectionMode::Ortho);
                    worst = worst.max((projected_height(&c) / initial - 1.0).abs());
                }
            }
        }
        println!("round-trip worst relative error = {worst:.17e}");
        assert!(worst <= ViewportParams::BASELINE.ortho_persp_roundtrip_rel_tol);
    }

    #[test]
    fn reversed_z_maps_endpoints_and_decreases() {
        let viewport = ViewportRect::try_new(1280.0, 720.0).unwrap();
        for mode in MODES {
            let mut c = CameraCore::default();
            c.set_projection(mode);
            c.set_scene_bounds(&Aabb3 {
                min: [-20.0, -40.0, -60.0],
                max: [80.0, 100.0, 120.0],
            })
            .unwrap();
            let (near, far) = c.clip_range();
            assert!(near > 0.0 && far > near);
            let depth = |d: f64| {
                let clip = c.proj_matrix_f64(viewport) * DVec4::new(0.0, 0.0, -d, 1.0);
                clip.z / clip.w
            };
            assert!((depth(near) - 1.0).abs() < 1e-12);
            assert!(depth(far).abs() < 1e-12);
            let mut previous = f64::INFINITY;
            for i in 0..=100 {
                let z = depth(near + (far - near) * f64::from(i) / 100.0);
                assert!(z < previous);
                previous = z;
            }
            c.set_scene_bounds(&Aabb3 {
                min: [0.0; 3],
                max: [0.0; 3],
            })
            .unwrap();
            let (near, far) = c.clip_range();
            assert!(near > 0.0 && near < far && c.eye().is_finite());
        }
    }

    #[test]
    fn rays_and_screen_projection_are_consistent() {
        let viewport = ViewportRect::try_new(1234.0, 897.0).unwrap();
        for mode in MODES {
            let mut c = CameraCore::default();
            c.set_projection(mode);
            c.set_center(DVec3::new(400.0, -123.0, 17.0)).unwrap();
            for (x, y) in [(0.0, 0.0), (617.0, 448.5), (1123.4, 789.6)] {
                let ray = c.screen_ray(x, y, viewport);
                assert!((ray.dir.length() - 1.0).abs() < 1e-12);
                if mode == ProjectionMode::Perspective {
                    assert_eq!(ray.origin, c.eye());
                } else {
                    assert_eq!(ray.dir, -c.basis.back());
                    assert!((ray.origin - c.eye()).dot(c.basis.back()).abs() < 1e-12);
                }
                for t in [10.0, 100.0, 1000.0] {
                    let p = c
                        .project_world_to_screen(ray.origin + ray.dir * t, viewport)
                        .unwrap();
                    assert!((p.truncate() - glam::DVec2::new(x, y)).length() < 1e-8);
                }
                let point =
                    c.center + c.center_plane_offset(x, y, viewport) + c.basis.back() * 10.0;
                let p = c.project_world_to_screen(point, viewport).unwrap();
                let ray = c.screen_ray(p.x, p.y, viewport);
                assert!((point - ray.origin).cross(ray.dir).length() < 1e-9);
            }
            if mode == ProjectionMode::Perspective {
                assert!(
                    c.project_world_to_screen(c.eye() + c.basis.back(), viewport)
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn uniform_is_only_a_float_cast() {
        let viewport = ViewportRect::try_new(1234.0, 897.0).unwrap();
        for mode in MODES {
            let mut c = CameraCore::default();
            c.set_projection(mode);
            let u = c.to_uniform(viewport);
            let cast = |m: DMat4| m.to_cols_array_2d().map(|col| col.map(|x| x as f32));
            assert_eq!(u.view, cast(c.view_matrix_f64()));
            assert_eq!(u.proj, cast(c.proj_matrix_f64(viewport)));
            assert_eq!(u.view_proj, cast(c.view_proj_f64(viewport)));
            assert_eq!(
                u.eye_world,
                c.eye().extend(1.0).to_array().map(|x| x as f32)
            );
            for (actual, expected) in [
                (u.right_world, c.basis.right()),
                (u.up_world, c.basis.up()),
                (u.back_world, c.basis.back()),
            ] {
                assert_eq!(actual, expected.extend(0.0).to_array().map(|x| x as f32));
            }
            assert_eq!(
                u.viewport_params,
                [
                    1234.0,
                    897.0,
                    520.0,
                    if mode == ProjectionMode::Perspective {
                        1.0
                    } else {
                        0.0
                    }
                ]
            );
        }
    }

    #[test]
    fn point_and_tiny_bounds_keep_uniform_depth_stable() {
        let viewport = ViewportRect::try_new(1280.0, 720.0).unwrap();
        for sign in [-1.0_f32, 1.0] {
            let coordinate = sign * 4600.0;
            for (name, bounds) in [
                (
                    "point",
                    Aabb3 {
                        min: [coordinate; 3],
                        max: [coordinate; 3],
                    },
                ),
                (
                    "tiny",
                    Aabb3 {
                        min: [-1e-6, coordinate, coordinate],
                        max: [1e-6, coordinate, coordinate],
                    },
                ),
            ] {
                let point = DVec3::from_array(bounds.center().map(f64::from));
                for mode in MODES {
                    let mut c = CameraCore::default();
                    c.set_projection(mode);
                    if mode == ProjectionMode::Perspective {
                        c.set_center(point).unwrap();
                    }
                    c.set_scene_bounds(&bounds).unwrap();
                    let clip = c.view_proj_f64(viewport) * point.extend(1.0);
                    let depth64 = clip.z / clip.w;
                    let uniform = c.to_uniform(viewport);
                    let world32 = point.as_vec3().extend(1.0);
                    let clip32 = glam::Mat4::from_cols_array_2d(&uniform.view_proj) * world32;
                    let split32 = glam::Mat4::from_cols_array_2d(&uniform.proj)
                        * (glam::Mat4::from_cols_array_2d(&uniform.view) * world32);
                    let depth32 = f64::from(clip32.z / clip32.w);
                    let split_depth32 = f64::from(split32.z / split32.w);
                    println!(
                        "{name} {coordinate} {mode:?}: clip={:?}, f64={depth64:.17e}, f32={depth32:.17e}, split_f32={split_depth32:.17e}",
                        c.clip_range()
                    );
                    assert!((0.0..=1.0).contains(&depth64));
                    for depth in [depth32, split_depth32] {
                        assert!((0.0..=1.0).contains(&depth));
                        assert!((depth - depth64).abs() < 1e-5);
                    }
                    if mode == ProjectionMode::Ortho {
                        assert!((depth64 - 0.5).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn scene_bounds_fail_atomically_and_shift_auto_clip() {
        let mut c = CameraCore::default();
        let before = c.clone();
        for aabb in [
            Aabb3::EMPTY,
            Aabb3 {
                min: [f32::NAN; 3],
                max: [0.0; 3],
            },
        ] {
            assert!(c.set_scene_bounds(&aabb).is_err());
            assert_eq!(c, before);
        }
        let bounds = Aabb3 {
            min: [80.0, 90.0, 100.0],
            max: [120.0, 130.0, 140.0],
        };
        c.set_scene_bounds(&bounds).unwrap();
        let sphere_center = DVec3::new(100.0, 110.0, 120.0);
        let r = f64::from(bounds.radius()).max(c.ortho_height());
        let p = ViewportParams::BASELINE;
        assert!(
            ((c.eye() - sphere_center).dot(c.basis.back()) - 2.0 * p.ortho_clip_radius_factor * r)
                .abs()
                < 1e-12
        );
        c.set_projection(ProjectionMode::Perspective);
        let ds = (c.eye() - sphere_center).dot(c.basis.back());
        let (near, far) = c.clip_range();
        assert_eq!(
            near,
            (c.persp_distance() * p.persp_near_distance_factor)
                .max(ds - p.persp_near_radius_factor * r)
        );
        assert_eq!(
            far,
            (near + near * 1e-9).max(ds + p.persp_far_radius_factor * r)
        );
    }
}
