// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Frame-preserving CPU navigation; lengths are millimetres.

use bc_viewport_types::{Aabb3, OrbitStyle, ProjectionMode, StandardView, UpAxis, ViewportParams};
use glam::{DQuat, DVec3};

use super::state::{finite_vec, positive};
use super::{CameraBasis, CameraCore, CameraError, PivotState, ViewportRect, home_back};

impl CameraCore {
    pub(crate) fn world_up(&self) -> DVec3 {
        match self.up_axis {
            UpAxis::ZUp => DVec3::Z,
            UpAxis::YUp => DVec3::Y,
        }
    }

    pub fn orbit(&mut self, dx: f64, dy: f64, _viewport: ViewportRect) -> Result<(), CameraError> {
        finite_vec(DVec3::new(dx, dy, 0.0), "orbit delta")?;
        let k = 0.0075; // Reference UI drag sensitivity, radians / logical pixel.
        let rotation = match self.orbit_style {
            OrbitStyle::Turntable => {
                let yaw = DQuat::from_axis_angle(self.world_up(), -dx * k);
                let pitch = DQuat::from_axis_angle(yaw * self.basis.right(), -dy * k);
                pitch * yaw
            }
            OrbitStyle::Trackball => {
                let length = dx.hypot(dy);
                if length == 0.0 {
                    return Ok(());
                }
                let axis = -self.basis.right() * (dy / length) - self.basis.up() * (dx / length);
                DQuat::from_axis_angle(axis, k * length)
            }
        };
        let old = self.basis;
        let basis = CameraBasis::reorthonormalize(
            rotation * old.right(),
            rotation * old.up(),
            rotation * old.back(),
        )?;
        let point = self.pivot.point();
        let offset = self.center - point;
        // Rebuild from the repaired frame so the pivot's view coordinates stay fixed.
        let center = point
            + basis.right() * offset.dot(old.right())
            + basis.up() * offset.dot(old.up())
            + basis.back() * offset.dot(old.back());
        self.center = finite_vec(center, "orbit center")?;
        self.basis = basis;
        Ok(())
    }

    pub fn pan(&mut self, dx: f64, dy: f64, viewport: ViewportRect) -> Result<(), CameraError> {
        finite_vec(DVec3::new(dx, dy, 0.0), "pan delta")?;
        let upp = self.ortho_height / viewport.height();
        self.set_center(
            self.center - self.basis.right() * (dx * upp) + self.basis.up() * (dy * upp),
        )
    }

    pub fn zoom_at(
        &mut self,
        x: f64,
        y: f64,
        factor: f64,
        viewport: ViewportRect,
    ) -> Result<(), CameraError> {
        positive(factor, "zoom factor")?;
        finite_vec(DVec3::new(x, y, 0.0), "zoom cursor")?;
        let world = self.center + self.center_plane_offset(x, y, viewport);
        // Anchor using the actual clamped scale, not the requested factor.
        let limits = self.zoom_limits();
        let height = (self.ortho_height * factor).clamp(limits.min_height, limits.max_height);
        let center = finite_vec(
            world + (self.center - world) * (height / self.ortho_height),
            "zoom center",
        )?;
        self.center = center;
        self.ortho_height = height;
        Ok(())
    }

    pub fn set_auto_pivot(&mut self, point: DVec3) -> Result<bool, CameraError> {
        let point = finite_vec(point, "pivot")?;
        if self.pivot.is_locked() {
            return Ok(false);
        }
        self.pivot = PivotState::AutoSurface(point);
        Ok(true)
    }

    pub fn lock_pivot(&mut self, point: DVec3) -> Result<(), CameraError> {
        self.pivot = PivotState::Locked(finite_vec(point, "pivot")?);
        Ok(())
    }

    pub fn unlock_pivot(&mut self) {
        self.pivot = PivotState::AutoSurface(self.pivot.point());
    }

    pub fn reset_pivot(&mut self, scene_center: DVec3) -> Result<(), CameraError> {
        self.pivot = PivotState::AutoSurface(finite_vec(scene_center, "pivot")?);
        Ok(())
    }

    /// Fit All is never clipped by navigation limits. A successful fit widens
    /// the current interval only as far as its fitted height, and associates
    /// that exception with the fitted scene sphere. Invalid fits are atomic.
    pub fn fit_aabb(
        &mut self,
        aabb: &Aabb3,
        viewport: ViewportRect,
        padding_factor: f64,
    ) -> Result<bool, CameraError> {
        if !padding_factor.is_finite() || padding_factor < 1.0 {
            return Err(CameraError::InvalidPadding);
        }
        if !aabb.is_valid() {
            return Ok(false);
        }
        let (center, radius) = Self::bounds_sphere(aabb)?;
        // A point box has no extent to fit; retain the current positive scale.
        let height = if radius == 0.0 {
            self.ortho_height
        } else {
            match self.projection {
                ProjectionMode::Ortho => {
                    2.0 * radius * padding_factor * (1.0 / viewport.aspect()).max(1.0)
                }
                ProjectionMode::Perspective => {
                    let half_y = self.fov_y_deg.to_radians() * 0.5;
                    let alpha = half_y.min((viewport.aspect() * half_y.tan()).atan());
                    let padded_radius = radius * padding_factor;
                    let near_factor = ViewportParams::BASELINE.persp_near_distance_factor;
                    let distance =
                        (padded_radius / alpha.sin()).max(padded_radius / (1.0 - near_factor));
                    // Leave rounding room through the height/distance maps and depth subtraction.
                    self.ortho_height_from_distance(distance * (1.0 + 8.0 * f64::EPSILON))
                }
            }
        };
        positive(height, "fit height")?;
        self.install_scene_sphere((center, radius));
        let mut limits = self.zoom_limits();
        limits.min_height = limits.min_height.min(height);
        limits.max_height = limits.max_height.max(height);
        self.center = center;
        self.ortho_height = height;
        self.fit_zoom_limits = Some(((center, radius), limits));
        Ok(true)
    }

    pub fn set_standard_view(&mut self, view: StandardView, auto_ortho: bool) {
        let (back, up) = match view {
            StandardView::Front => (-DVec3::Y, DVec3::Z),
            StandardView::Back => (DVec3::Y, DVec3::Z),
            StandardView::Left => (-DVec3::X, DVec3::Z),
            StandardView::Right => (DVec3::X, DVec3::Z),
            StandardView::Top => (DVec3::Z, DVec3::Y),
            StandardView::Bottom => (-DVec3::Z, -DVec3::Y),
            StandardView::Iso => (home_back(), DVec3::Z),
            StandardView::IsoFrontRight => (DVec3::new(1.0, -1.0, 1.0).normalize(), DVec3::Z),
        };
        let map = |v: DVec3| match self.up_axis {
            UpAxis::ZUp => v,
            UpAxis::YUp => DVec3::new(v.x, v.z, -v.y),
        };
        self.basis =
            CameraBasis::from_back_up(map(back), map(up)).expect("standard view is regular");
        if auto_ortho && self.projection == ProjectionMode::Perspective {
            self.set_projection(ProjectionMode::Ortho);
        }
    }

    pub fn roll_90(&mut self, clockwise: bool) {
        let r = self.basis.right();
        let u = self.basis.up();
        let (right, up) = if clockwise { (u, -r) } else { (-u, r) };
        self.basis = CameraBasis::reorthonormalize(right, up, self.basis.back())
            .expect("quarter turn is regular");
    }

    pub fn home(
        &mut self,
        scene_aabb: &Aabb3,
        viewport: ViewportRect,
    ) -> Result<bool, CameraError> {
        let mut next = self.clone();
        next.set_standard_view(StandardView::Iso, false);
        let fitted = next.fit_aabb(scene_aabb, viewport, 1.1)?;
        *self = next;
        Ok(fitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;

    const MODES: [ProjectionMode; 2] = [ProjectionMode::Ortho, ProjectionMode::Perspective];
    const AXES: [UpAxis; 2] = [UpAxis::ZUp, UpAxis::YUp];

    #[test]
    fn spindle_rev_c_and_overlay_bounds_have_scene_relative_limits() {
        // Source: prototype m_plate, m_end_bolt and its occurrence transform,
        // m_housing. These extrema also bound the dual-revision overlay.
        let bounds = Aabb3 {
            min: [-130.0, -110.0, -116.0],
            max: [196.0, 110.0, 95.0],
        };
        let mut c = CameraCore::default();
        c.set_scene_bounds(&bounds).unwrap();
        let limits = c.zoom_limits();
        // Independent f64 half-diagonal of (326, 220, 211) is
        // 223.157455622706 mm; allow the existing f32 Aabb3 radius rounding.
        assert!((limits.min_height - 2.23157455622706).abs() < 1e-6);
        assert!((limits.max_height - 3347.36183434059).abs() < 1e-3);
        println!("Spindle rev C/overlay limits: {limits:?}");
    }

    #[test]
    fn dynamic_limits_scale_with_five_metre_and_five_mm_scene_diameters() {
        for (half_length, min, max) in [(2500.0, 25.0, 37500.0), (2.5, 0.025, 37.5)] {
            let mut c = CameraCore::default();
            c.set_scene_bounds(&Aabb3 {
                min: [-half_length, 0.0, 0.0],
                max: [half_length, 0.0, 0.0],
            })
            .unwrap();
            assert_eq!(
                c.zoom_limits(),
                super::super::ZoomLimits {
                    min_height: min,
                    max_height: max
                }
            );
            let limits = c.zoom_limits();
            c.set_projection(ProjectionMode::Perspective);
            assert_eq!(c.zoom_limits(), limits);
            c.set_standard_view(StandardView::Top, true);
            assert_eq!(c.zoom_limits(), limits);
            println!(
                "scene diameter={} mm: min={min}, max={max} mm",
                2.0 * half_length
            );
        }
    }

    #[test]
    fn absent_and_degenerate_bounds_use_fallback_and_invalid_bounds_are_atomic() {
        let mut c = CameraCore::default();
        let expected = super::super::ZoomLimits {
            min_height: 4.0,
            max_height: 6000.0,
        };
        assert_eq!(c.zoom_limits(), expected);
        c.set_scene_bounds(&Aabb3 {
            min: [10.0; 3],
            max: [10.0; 3],
        })
        .unwrap();
        assert_eq!(c.zoom_limits(), expected);
        let before = c.clone();
        assert!(c.set_scene_bounds(&Aabb3::EMPTY).is_err());
        assert_eq!(c, before);
        // f32 radius calculation can underflow for a subnormal scene.
        c.set_scene_bounds(&Aabb3 {
            min: [0.0; 3],
            max: [f32::MIN_POSITIVE; 3],
        })
        .unwrap();
        assert_eq!(c.zoom_limits(), expected);
    }

    #[test]
    fn dynamic_clamps_preserve_cursor_anchor_and_repeated_zoom_stays_in_limits() {
        let viewport = ViewportRect::try_new(1379.0, 923.0).unwrap();
        let mut worst = 0.0_f64;
        for mode in MODES {
            for half_length in [2500.0, 2.5] {
                let mut c = CameraCore::default();
                c.set_scene_bounds(&Aabb3 {
                    min: [-half_length, 0.0, 0.0],
                    max: [half_length, 0.0, 0.0],
                })
                .unwrap();
                c.set_projection(mode);
                let limits = c.zoom_limits();
                for i in 0..100 {
                    let x = if i % 3 == 0 { 0.0 } else { 712.3 };
                    let y = if i % 3 == 0 { 923.0 } else { 415.7 };
                    let world = c.center + c.center_plane_offset(x, y, viewport);
                    let factor = if i % 2 == 0 { 1e-20 } else { 1e20 };
                    c.zoom_at(x, y, factor, viewport).unwrap();
                    assert_eq!(
                        c.ortho_height(),
                        if i % 2 == 0 {
                            limits.min_height
                        } else {
                            limits.max_height
                        }
                    );
                    let screen = c
                        .project_world_to_screen(world, viewport)
                        .unwrap()
                        .truncate();
                    worst = worst.max(screen.distance(DVec2::new(x, y)));
                    assert!((limits.min_height..=limits.max_height).contains(&c.ortho_height()));
                }
            }
        }
        println!("dynamic clamped zoom worst pixel error = {worst:.17e}");
        assert!(worst <= 1e-5);
    }

    #[test]
    fn fit_widens_only_needed_end_and_new_scene_bounds_replace_exception() {
        let viewport = ViewportRect::try_new(800.0, 800.0).unwrap();
        for padding in [1.0, 100.0] {
            let mut c = CameraCore::default();
            let a = Aabb3 {
                min: [-100.0, 0.0, 0.0],
                max: [100.0, 0.0, 0.0],
            };
            let b = Aabb3 {
                min: [-2.5, 0.0, 0.0],
                max: [2.5, 0.0, 0.0],
            };
            c.fit_aabb(&a, viewport, padding).unwrap();
            assert_eq!(c.zoom_limits().min_height, 1.0);
            assert_eq!(
                c.zoom_limits().max_height,
                if padding == 1.0 { 1500.0 } else { 20000.0 }
            );
            // Identical consecutive bounds retain a current-scene exception.
            let fitted_limits = c.zoom_limits();
            c.set_scene_bounds(&a).unwrap();
            assert_eq!(c.zoom_limits(), fitted_limits);
            // Changing away and back must not resurrect the old exception.
            c.set_scene_bounds(&b).unwrap();
            assert_eq!(c.zoom_limits().min_height, 0.025);
            assert_eq!(c.zoom_limits().max_height, 37.5);
            c.set_scene_bounds(&a).unwrap();
            assert_eq!(c.zoom_limits().min_height, 1.0);
            assert_eq!(c.zoom_limits().max_height, 1500.0);
        }
    }

    #[test]
    fn point_fit_widens_only_the_new_fallback_minimum() {
        let mut c = CameraCore::default();
        let viewport = ViewportRect::try_new(800.0, 800.0).unwrap();
        c.set_scene_bounds(&Aabb3 {
            min: [-10000.0, 0.0, 0.0],
            max: [10000.0, 0.0, 0.0],
        })
        .unwrap();
        c.set_ortho_height(1.0).unwrap();
        c.fit_aabb(
            &Aabb3 {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            viewport,
            100.0,
        )
        .unwrap();
        assert_eq!(
            c.zoom_limits(),
            super::super::ZoomLimits {
                min_height: 1.0,
                max_height: 6000.0
            }
        );
    }

    #[test]
    fn audit_fit_and_home_use_new_scene_limits_and_keep_clamped_cursor_anchor() {
        let viewport = ViewportRect::try_new(800.0, 800.0).unwrap();
        let big = Aabb3 {
            min: [-10000.0, 0.0, 0.0],
            max: [10000.0, 0.0, 0.0],
        };
        let small = Aabb3 {
            min: [-2.5, 0.0, 0.0],
            max: [2.5, 0.0, 0.0],
        };
        for mode in MODES {
            let mut c = CameraCore::default();
            c.set_projection(mode);
            for (bounds, min, max) in [
                (big, 100.0, 150000.0),
                (small, 0.025, 37.5),
                (big, 100.0, 150000.0),
            ] {
                c.fit_aabb(&bounds, viewport, 1.0).unwrap();
                assert_eq!(
                    c.zoom_limits(),
                    super::super::ZoomLimits {
                        min_height: min,
                        max_height: max
                    }
                );
                for (factor, height) in [(1e-20, min), (1e20, max)] {
                    let world = c.center + c.center_plane_offset(137.0, 621.0, viewport);
                    c.zoom_at(137.0, 621.0, factor, viewport).unwrap();
                    assert_eq!(c.ortho_height(), height);
                    assert!(
                        c.project_world_to_screen(world, viewport)
                            .unwrap()
                            .truncate()
                            .distance(DVec2::new(137.0, 621.0))
                            <= 1e-5
                    );
                }
            }
            c.home(&small, viewport).unwrap();
            assert_eq!(c.zoom_limits().min_height, 0.025);
            assert_eq!(c.zoom_limits().max_height, 37.5);
            c.home(&big, viewport).unwrap();
            assert_eq!(c.zoom_limits().min_height, 100.0);
            assert_eq!(c.zoom_limits().max_height, 150000.0);
        }
    }

    fn assert_frame(b: CameraBasis) {
        for v in [b.right(), b.up(), b.back()] {
            assert!(v.is_finite() && (v.length() - 1.0).abs() < 1e-12);
        }
        assert!(b.right().dot(b.up()).abs() < 1e-12);
        assert!((b.right().cross(b.up()) - b.back()).length() < 1e-12);
    }

    #[test]
    fn orbit_keeps_fixed_pivot_pixel_for_both_styles_and_axes() {
        let viewport = ViewportRect::try_new(1579.0, 863.0).unwrap();
        let mut worst = 0.0_f64;
        for mode in MODES {
            for axis in AXES {
                for style in [OrbitStyle::Turntable, OrbitStyle::Trackball] {
                    let mut c = CameraCore::default();
                    c.set_up_axis(axis);
                    c.set_standard_view(StandardView::Iso, false);
                    c.set_projection(mode);
                    c.set_orbit_style(style);
                    c.set_center(DVec3::new(50.0, -30.0, 70.0)).unwrap();
                    c.set_scene_bounds(&Aabb3 {
                        min: [-500.0; 3],
                        max: [500.0; 3],
                    })
                    .unwrap();
                    let pivot = c.center + c.basis.right() * 75.0 - c.basis.up() * 38.0
                        + c.basis.back() * 29.0;
                    c.lock_pivot(pivot).unwrap();
                    let initial = c
                        .project_world_to_screen(pivot, viewport)
                        .unwrap()
                        .truncate();
                    for i in 0..1000 {
                        let t = f64::from(i);
                        let dx = (t * 0.73).sin() * 30.0;
                        let dy = (t * 0.41).cos() * 24.0;
                        c.orbit(dx, dy, viewport).unwrap();
                        let pixel = c
                            .project_world_to_screen(pivot, viewport)
                            .unwrap()
                            .truncate();
                        worst = worst.max(pixel.distance(initial));
                        assert_frame(c.basis());
                        assert_eq!(c.pivot(), PivotState::Locked(pivot));
                    }
                }
            }
        }
        println!("pivot worst pixel error = {worst:.17e}");
        assert!(worst < 1e-5);
    }

    #[test]
    fn orbit_directions_and_turntable_axes_match_drag_contract() {
        let viewport = ViewportRect::try_new(800.0, 600.0).unwrap();
        for axis in AXES {
            let mut c = CameraCore::default();
            c.set_up_axis(axis);
            c.set_standard_view(StandardView::Front, false);
            let back = c.basis.back();
            let world_up = c.world_up();
            c.orbit(10.0, 0.0, viewport).unwrap();
            assert!(
                (c.basis.back()
                    - (back * 0.075_f64.cos() - world_up.cross(back) * 0.075_f64.sin()))
                .length()
                    < 1e-12
            );
            assert!((c.basis.up() - world_up).length() < 1e-12);
            c.set_standard_view(StandardView::Front, false);
            let right = c.basis.right();
            c.orbit(0.0, 10.0, viewport).unwrap();
            assert!(
                (c.basis.back() - (back * 0.075_f64.cos() - right.cross(back) * 0.075_f64.sin()))
                    .length()
                    < 1e-12
            );
            assert!((c.basis.right() - right).length() < 1e-12);
        }
        let mut c = CameraCore::default();
        c.set_standard_view(StandardView::Front, false);
        c.set_orbit_style(OrbitStyle::Trackball);
        let b = c.basis;
        c.orbit(3.0, 4.0, viewport).unwrap();
        let axis = -(b.right() * 4.0 + b.up() * 3.0) / 5.0;
        let expected = b.back() * 0.0375_f64.cos() + axis.cross(b.back()) * 0.0375_f64.sin();
        assert!((c.basis.back() - expected).length() < 1e-12);
    }

    #[test]
    fn cursor_zoom_keeps_center_plane_point_at_cursor_including_clamps() {
        let viewport = ViewportRect::try_new(1379.0, 923.0).unwrap();
        let mut worst = 0.0_f64;
        for mode in MODES {
            for (x, y) in [(0.0, 0.0), (712.3, 415.7), (1379.0, 923.0)] {
                let mut c = CameraCore::default();
                c.set_projection(mode);
                for factor in [0.5, 2.0, 0.001, 100000.0, 0.75, 1.3] {
                    let ray = c.screen_ray(x, y, viewport);
                    let t =
                        (c.center - ray.origin).dot(c.basis.back()) / ray.dir.dot(c.basis.back());
                    let world = ray.origin + ray.dir * t;
                    c.zoom_at(x, y, factor, viewport).unwrap();
                    let pixel = c
                        .project_world_to_screen(world, viewport)
                        .unwrap()
                        .truncate();
                    worst = worst.max(pixel.distance(DVec2::new(x, y)));
                    let limits = c.zoom_limits();
                    assert!((limits.min_height..=limits.max_height).contains(&c.ortho_height()));
                }
            }
        }
        println!("zoom worst pixel error = {worst:.17e}");
        assert!(worst < 1e-5);
    }

    #[test]
    fn fit_contains_all_corners_in_both_modes_and_several_aspects() {
        let bounds = [
            Aabb3 {
                min: [-100.0, -50.0, -20.0],
                max: [120.0, 70.0, 30.0],
            },
            Aabb3 {
                min: [15.0, -300.0, 200.0],
                max: [16.0, 200.0, 201.0],
            },
            Aabb3 {
                min: [1.0; 3],
                max: [1.0; 3],
            },
        ];
        for mode in MODES {
            for aspect in [0.25, 0.75, 1.0, 1.8, 4.0] {
                let viewport = ViewportRect::try_new(800.0 * aspect, 800.0).unwrap();
                for axis in AXES {
                    for aabb in bounds {
                        for padding in [1.0, 1.1, 2.0] {
                            let mut c = CameraCore::default();
                            c.set_projection(mode);
                            c.set_up_axis(axis);
                            c.set_standard_view(StandardView::Iso, false);
                            assert!(c.fit_aabb(&aabb, viewport, padding).unwrap());
                            for mask in 0..8 {
                                let p = DVec3::from_array([0, 1, 2].map(|k| {
                                    f64::from(if mask & (1 << k) == 0 {
                                        aabb.min[k]
                                    } else {
                                        aabb.max[k]
                                    })
                                }));
                                let clip = c.view_proj_f64(viewport) * p.extend(1.0);
                                let ndc = clip.truncate() / clip.w;
                                assert!(
                                    ndc.is_finite()
                                        && ndc.x.abs() <= 1.0 + 1e-12
                                        && ndc.y.abs() <= 1.0 + 1e-12
                                        && ndc.z >= -1e-12
                                        && ndc.z <= 1.0 + 1e-12,
                                    "{mode:?} {aspect}: {ndc:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn perspective_fit_keeps_near_corners_inside_at_extreme_fovs() {
        let line = Aabb3 {
            min: [0.0, 0.0, -1.0],
            max: [0.0, 0.0, 1.0],
        };
        let volume = Aabb3 {
            min: [-1.0, -2.0, -3.0],
            max: [1.0, 2.0, 3.0],
        };
        let mut min_depth = f64::INFINITY;
        let mut max_depth = f64::NEG_INFINITY;
        let mut max_xy = 0.0_f64;
        for aspect in [0.25, 1.0, 4.0] {
            let viewport = ViewportRect::try_new(800.0 * aspect, 800.0).unwrap();
            for fov in [1.0, 15.0, 35.0, 90.0, 150.0, 170.0, 179.0, 179.9] {
                for aabb in [line, volume] {
                    let mut c = CameraCore::default();
                    c.set_projection(ProjectionMode::Perspective);
                    c.set_standard_view(StandardView::Top, false);
                    c.set_fov_y_deg(fov).unwrap();
                    c.fit_aabb(&aabb, viewport, 1.0).unwrap();
                    for mask in 0..8 {
                        let point = DVec3::from_array([0, 1, 2].map(|k| {
                            f64::from(if mask & (1 << k) == 0 {
                                aabb.min[k]
                            } else {
                                aabb.max[k]
                            })
                        }));
                        let clip = c.view_proj_f64(viewport) * point.extend(1.0);
                        let ndc = clip.truncate() / clip.w;
                        if fov == 179.9 && aspect == 1.0 && aabb == line && mask == 4 {
                            println!(
                                "179.9-degree line fit: distance={:.17e}, near={:.17e}, nearest z_ndc={:.17e}",
                                c.persp_distance(),
                                c.clip_range().0,
                                ndc.z
                            );
                        }
                        min_depth = min_depth.min(ndc.z);
                        max_depth = max_depth.max(ndc.z);
                        max_xy = max_xy.max(ndc.x.abs()).max(ndc.y.abs());
                        assert!(clip.w > 0.0 && ndc.is_finite());
                        assert!(
                            ndc.x.abs() <= 1.0
                                && ndc.y.abs() <= 1.0
                                && (0.0..=1.0).contains(&ndc.z),
                            "fov={fov}, aspect={aspect}, ndc={ndc:?}"
                        );
                    }
                }
            }
        }
        println!("fit sweep: z_ndc=[{min_depth:.17e}, {max_depth:.17e}], max |xy|={max_xy:.17e}");
    }

    #[test]
    fn invalid_fit_and_navigation_inputs_leave_state_unchanged() {
        let viewport = ViewportRect::try_new(800.0, 600.0).unwrap();
        let mut c = CameraCore::default();
        let before = c.clone();
        for aabb in [
            Aabb3::EMPTY,
            Aabb3 {
                min: [1.0; 3],
                max: [-1.0; 3],
            },
            Aabb3 {
                min: [f32::NAN; 3],
                max: [0.0; 3],
            },
        ] {
            assert!(!c.fit_aabb(&aabb, viewport, 1.1).unwrap());
            assert_eq!(c, before);
        }
        let aabb = Aabb3 {
            min: [-1.0; 3],
            max: [1.0; 3],
        };
        for padding in [0.9, f64::NAN, f64::INFINITY] {
            assert!(c.fit_aabb(&aabb, viewport, padding).is_err());
            assert_eq!(c, before);
        }
        for factor in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(c.zoom_at(200.0, 100.0, factor, viewport).is_err());
            assert_eq!(c, before);
        }
        assert!(c.orbit(f64::NAN, 0.0, viewport).is_err());
        assert!(c.pan(0.0, f64::INFINITY, viewport).is_err());
        assert!(c.zoom_at(f64::NAN, 0.0, 1.0, viewport).is_err());
        assert_eq!(c, before);
    }

    #[test]
    fn pivot_lifecycle_preserves_lock_and_rejects_nonfinite_points() {
        let mut c = CameraCore::default();
        let p = DVec3::new(1.0, 2.0, 3.0);
        let q = DVec3::new(4.0, 5.0, 6.0);
        assert!(c.set_auto_pivot(p).unwrap());
        assert_eq!(c.pivot(), PivotState::AutoSurface(p));
        c.lock_pivot(p).unwrap();
        assert!(!c.set_auto_pivot(q).unwrap());
        assert_eq!(c.pivot(), PivotState::Locked(p));
        let before = c.clone();
        let bad = DVec3::splat(f64::NAN);
        assert!(c.set_auto_pivot(bad).is_err());
        assert!(c.lock_pivot(bad).is_err());
        assert!(c.reset_pivot(bad).is_err());
        assert_eq!(c, before);
        c.unlock_pivot();
        assert_eq!(c.pivot(), PivotState::AutoSurface(p));
        assert!(c.set_auto_pivot(q).unwrap());
        c.lock_pivot(p).unwrap();
        c.reset_pivot(q).unwrap();
        assert_eq!(c.pivot(), PivotState::AutoSurface(q));
    }

    #[test]
    fn standard_views_match_table_and_preserve_center_and_scale() {
        let table = [
            (StandardView::Front, -DVec3::Y, DVec3::Z),
            (StandardView::Back, DVec3::Y, DVec3::Z),
            (StandardView::Left, -DVec3::X, DVec3::Z),
            (StandardView::Right, DVec3::X, DVec3::Z),
            (StandardView::Top, DVec3::Z, DVec3::Y),
            (StandardView::Bottom, -DVec3::Z, -DVec3::Y),
            (StandardView::Iso, home_back(), DVec3::Z),
            (
                StandardView::IsoFrontRight,
                DVec3::new(1.0, -1.0, 1.0).normalize(),
                DVec3::Z,
            ),
        ];
        for axis in AXES {
            let mut c = CameraCore::default();
            c.set_up_axis(axis);
            let center = DVec3::new(1.0, 2.0, 3.0);
            c.set_center(center).unwrap();
            for (view, back, hint) in table {
                let map = |v: DVec3| {
                    if axis == UpAxis::ZUp {
                        v
                    } else {
                        DVec3::new(v.x, v.z, -v.y)
                    }
                };
                c.set_projection(ProjectionMode::Perspective);
                c.set_standard_view(view, false);
                assert_eq!(c.projection(), ProjectionMode::Perspective);
                assert_frame(c.basis());
                assert!((c.basis.back() - map(back)).length() < 1e-12);
                let up = (map(hint) - map(back) * map(back).dot(map(hint))).normalize();
                assert!((c.basis.up() - up).length() < 1e-12);
                c.set_standard_view(view, true);
                assert_eq!(c.projection(), ProjectionMode::Ortho);
                assert_eq!(c.center(), center);
                assert_eq!(c.ortho_height(), 520.0);
            }
        }
    }

    #[test]
    fn quarter_roll_has_requested_direction_and_four_turn_identity() {
        for clockwise in [false, true] {
            let mut c = CameraCore::default();
            let before = c.clone();
            c.roll_90(clockwise);
            let sign = if clockwise { 1.0 } else { -1.0 };
            assert!((c.basis.right() - before.basis.up() * sign).length() < 1e-12);
            assert!((c.basis.up() + before.basis.right() * sign).length() < 1e-12);
            for _ in 0..3 {
                c.roll_90(clockwise);
            }
            assert!((c.basis.right() - before.basis.right()).length() < 1e-12);
            assert!((c.basis.up() - before.basis.up()).length() < 1e-12);
            assert!((c.basis.back() - before.basis.back()).length() < 1e-12);
            assert_eq!(c.center, before.center);
        }
    }

    #[test]
    fn pan_moves_center_plane_point_by_exact_pixel_delta() {
        let viewport = ViewportRect::try_new(1200.0, 800.0).unwrap();
        for mode in MODES {
            let mut c = CameraCore::default();
            c.set_projection(mode);
            let point = c.center + c.basis.right() * 75.0 + c.basis.up() * 23.0;
            let before = c
                .project_world_to_screen(point, viewport)
                .unwrap()
                .truncate();
            c.pan(37.25, -19.75, viewport).unwrap();
            let after = c
                .project_world_to_screen(point, viewport)
                .unwrap()
                .truncate();
            assert!((after - before - DVec2::new(37.25, -19.75)).length() < 1e-10);
        }
    }

    #[test]
    fn home_uses_current_axis_and_keeps_pivot_lock_state() {
        let viewport = ViewportRect::try_new(800.0, 600.0).unwrap();
        let bounds = Aabb3 {
            min: [-100.0; 3],
            max: [100.0; 3],
        };
        for axis in AXES {
            for locked in [false, true] {
                let mut c = CameraCore::default();
                c.set_up_axis(axis);
                if locked {
                    c.lock_pivot(DVec3::X).unwrap();
                }
                let pivot = c.pivot();
                c.set_standard_view(StandardView::Bottom, false);
                assert!(c.home(&bounds, viewport).unwrap());
                let b = home_back();
                let expected = if axis == UpAxis::ZUp {
                    b
                } else {
                    DVec3::new(b.x, b.z, -b.y)
                };
                assert!((c.basis.back() - expected).length() < 1e-12);
                assert_eq!(c.pivot(), pivot);
                assert_eq!(c.center(), DVec3::ZERO);
                assert!((c.ortho_height() - 2.0 * f64::from(bounds.radius()) * 1.1).abs() < 1e-12);
            }
        }
    }
}
