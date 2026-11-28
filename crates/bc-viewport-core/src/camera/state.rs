// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Camera state. All state is `f64`; conversion to `f32`
//! happens only when building GPU uniforms.

use bc_viewport_types::{OrbitStyle, ProjectionMode, UpAxis, ViewportParams};
use core::fmt;
use glam::DVec3;

/// Default minimum height / scene bounding radius.
/// At radius 400 mm this reproduces the reference UI's 4 mm minimum.
pub const ZOOM_MIN_RADIUS_FACTOR: f64 = 0.01;
/// Default maximum height / scene bounding radius.
/// At radius 400 mm this reproduces the reference UI's 6000 mm maximum.
pub const ZOOM_MAX_RADIUS_FACTOR: f64 = 15.0;
/// Reference UI minimum, mm, used without bounds or for a point/underflowed sphere.
pub const FALLBACK_ZOOM_MIN: f64 = 4.0;
/// Reference UI maximum, mm, used without bounds or for a point/overflowed sphere.
pub const FALLBACK_ZOOM_MAX: f64 = 6000.0;

/// Scene-relative zoom height interval in mm. Fit All may widen either end
/// just enough to include its result; projection changes do not alter it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoomLimits {
    pub min_height: f64,
    pub max_height: f64,
}

impl ZoomLimits {
    fn from_radius(radius: f64) -> Self {
        let min_height = radius * ZOOM_MIN_RADIUS_FACTOR;
        let max_height = radius * ZOOM_MAX_RADIUS_FACTOR;
        if min_height > 0.0 && min_height.is_finite() && max_height.is_finite() {
            Self {
                min_height,
                max_height,
            }
        } else {
            Self {
                min_height: FALLBACK_ZOOM_MIN,
                max_height: FALLBACK_ZOOM_MAX,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraError {
    NonFinite(&'static str),
    NonPositive(&'static str),
    /// Zero-length vector where a direction is required.
    ZeroVector(&'static str),
    /// `back` and the up hint are (nearly) parallel: `|dot|` exceeds the singular dot.
    DegenerateBasis,
    /// Field of view outside `(0°, 180°)`.
    InvalidFov,
    InvalidBounds,
    InvalidPadding,
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CameraError {}

pub(crate) fn finite_vec(v: DVec3, what: &'static str) -> Result<DVec3, CameraError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CameraError::NonFinite(what))
    }
}

pub(crate) fn positive(v: f64, what: &'static str) -> Result<f64, CameraError> {
    if !v.is_finite() {
        Err(CameraError::NonFinite(what))
    } else if v <= 0.0 {
        Err(CameraError::NonPositive(what))
    } else {
        Ok(v)
    }
}

/// Logical-pixel viewport; both extents finite and `> 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportRect {
    width: f64,
    height: f64,
}

impl ViewportRect {
    pub fn try_new(width: f64, height: f64) -> Result<Self, CameraError> {
        Ok(Self {
            width: positive(width, "viewport width")?,
            height: positive(height, "viewport height")?,
        })
    }
    pub fn width(&self) -> f64 {
        self.width
    }
    pub fn height(&self) -> f64 {
        self.height
    }
    pub fn aspect(&self) -> f64 {
        self.width / self.height
    }
}

/// Orthonormal right-handed basis with `right × up = back`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraBasis {
    right: DVec3,
    up: DVec3,
    back: DVec3,
}

impl CameraBasis {
    /// Builds the basis from a view-back direction and an up hint by
    /// Gram–Schmidt. Fails closed on non-finite/zero input or when the hint is
    /// within the singular cone (`|dot| > 0.999`) of `back`.
    pub fn from_back_up(back: DVec3, up_hint: DVec3) -> Result<Self, CameraError> {
        let back = finite_vec(back, "back")?
            .try_normalize()
            .ok_or(CameraError::ZeroVector("back"))?;
        let hint = finite_vec(up_hint, "up hint")?
            .try_normalize()
            .ok_or(CameraError::ZeroVector("up hint"))?;
        if back.dot(hint).abs() > ViewportParams::BASELINE.align_to_face_singular_dot {
            return Err(CameraError::DegenerateBasis);
        }
        let right = hint.cross(back).normalize();
        let up = back.cross(right);
        Ok(Self { right, up, back })
    }

    /// Re-orthonormalises a nearly orthonormal frame (after incremental
    /// rotations), keeping `back` and re-deriving `up`, then `right`.
    pub fn reorthonormalize(right: DVec3, up: DVec3, back: DVec3) -> Result<Self, CameraError> {
        let back = finite_vec(back, "back")?
            .try_normalize()
            .ok_or(CameraError::ZeroVector("back"))?;
        let r = finite_vec(right, "right")?;
        let r = (r - back * r.dot(back))
            .try_normalize()
            .ok_or(CameraError::DegenerateBasis)?;
        let up_from = back.cross(r);
        // `up` only disambiguates handedness; a frame that would flip is rejected.
        if up_from.dot(finite_vec(up, "up")?) <= 0.0 {
            return Err(CameraError::DegenerateBasis);
        }
        Ok(Self {
            right: r,
            up: up_from,
            back,
        })
    }

    pub fn right(&self) -> DVec3 {
        self.right
    }
    pub fn up(&self) -> DVec3 {
        self.up
    }
    pub fn back(&self) -> DVec3 {
        self.back
    }
    /// View direction (`-back`).
    pub fn forward(&self) -> DVec3 {
        -self.back
    }
}

/// Orbit/zoom pivot. `AutoSurface` follows hover hits; `Locked` is the
/// orange "locked" pin and never moves until unlocked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PivotState {
    AutoSurface(DVec3),
    Locked(DVec3),
}

impl PivotState {
    pub fn point(&self) -> DVec3 {
        match *self {
            Self::AutoSurface(p) | Self::Locked(p) => p,
        }
    }
    pub fn is_locked(&self) -> bool {
        matches!(self, Self::Locked(_))
    }
}

/// Reference UI home view-back direction `HOME_N = norm(0.74, -1.0, 0.58)` (Z-up).
pub fn home_back() -> DVec3 {
    DVec3::new(0.74, -1.0, 0.58).normalize()
}

/// Camera state. Fields are private so every mutation goes through a
/// validating setter (orthonormal basis, `ortho_height > 0`, finite values).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraCore {
    pub(crate) center: DVec3,
    pub(crate) basis: CameraBasis,
    pub(crate) ortho_height: f64,
    pub(crate) fov_y_deg: f64,
    pub(crate) projection: ProjectionMode,
    pub(crate) up_axis: UpAxis,
    pub(crate) orbit_style: OrbitStyle,
    pub(crate) pivot: PivotState,
    pub(crate) auto_ortho_on_align: bool,
    pub(crate) scene_sphere: Option<(DVec3, f64)>,
    // Every sphere writer goes through install_scene_sphere so a previous
    // scene's Fit All exception cannot survive a scene change.
    pub(crate) fit_zoom_limits: Option<((DVec3, f64), ZoomLimits)>,
}

impl Default for CameraCore {
    /// Reference UI `mkCam()`: home direction, Z-up, orthographic, height 520 mm.
    fn default() -> Self {
        let basis =
            CameraBasis::from_back_up(home_back(), DVec3::Z).expect("home basis is regular");
        Self {
            center: DVec3::ZERO,
            basis,
            ortho_height: 520.0,
            fov_y_deg: ViewportParams::BASELINE.default_fov_y_deg,
            projection: ProjectionMode::Ortho,
            up_axis: UpAxis::ZUp,
            orbit_style: OrbitStyle::Turntable,
            pivot: PivotState::AutoSurface(DVec3::ZERO),
            auto_ortho_on_align: true,
            scene_sphere: None,
            fit_zoom_limits: None,
        }
    }
}

impl CameraCore {
    pub(crate) fn install_scene_sphere(&mut self, sphere: (DVec3, f64)) {
        if self.scene_sphere != Some(sphere) {
            self.fit_zoom_limits = None;
        }
        self.scene_sphere = Some(sphere);
    }

    /// Current dynamic interval. `set_scene_bounds` supplies its radius;
    /// absent/degenerate bounds use the prototype fallback. A fit exception
    /// survives re-setting identical bounds but not changing the scene sphere.
    pub fn zoom_limits(&self) -> ZoomLimits {
        if let Some((_, limits)) = self.fit_zoom_limits {
            return limits;
        }
        ZoomLimits::from_radius(self.scene_sphere.map_or(0.0, |(_, r)| r))
    }

    pub fn center(&self) -> DVec3 {
        self.center
    }
    pub fn basis(&self) -> CameraBasis {
        self.basis
    }
    pub fn ortho_height(&self) -> f64 {
        self.ortho_height
    }
    pub fn fov_y_deg(&self) -> f64 {
        self.fov_y_deg
    }
    pub fn projection(&self) -> ProjectionMode {
        self.projection
    }
    pub fn up_axis(&self) -> UpAxis {
        self.up_axis
    }
    pub fn orbit_style(&self) -> OrbitStyle {
        self.orbit_style
    }
    pub fn pivot(&self) -> PivotState {
        self.pivot
    }
    pub fn auto_ortho_on_align(&self) -> bool {
        self.auto_ortho_on_align
    }

    pub fn set_center(&mut self, c: DVec3) -> Result<(), CameraError> {
        self.center = finite_vec(c, "center")?;
        Ok(())
    }
    pub fn set_basis(&mut self, b: CameraBasis) {
        self.basis = b;
    }
    pub fn set_ortho_height(&mut self, h: f64) -> Result<(), CameraError> {
        self.ortho_height = positive(h, "ortho_height")?;
        Ok(())
    }
    pub fn set_fov_y_deg(&mut self, fov: f64) -> Result<(), CameraError> {
        if !fov.is_finite() || fov <= 0.0 || fov >= 180.0 {
            return Err(CameraError::InvalidFov);
        }
        self.fov_y_deg = fov;
        Ok(())
    }
    pub fn set_up_axis(&mut self, a: UpAxis) {
        self.up_axis = a;
    }
    pub fn set_orbit_style(&mut self, s: OrbitStyle) {
        self.orbit_style = s;
    }
    pub fn set_auto_ortho_on_align(&mut self, on: bool) {
        self.auto_ortho_on_align = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f64 rounding bound for unit-vector identities (≈ 4.5e3 ulp at 1.0).
    const ORTHO_EPS: f64 = 1e-12;

    fn assert_orthonormal_rh(b: &CameraBasis) {
        for v in [b.right(), b.up(), b.back()] {
            assert!((v.length() - 1.0).abs() <= ORTHO_EPS);
        }
        assert!(b.right().dot(b.up()).abs() <= ORTHO_EPS);
        assert!(b.up().dot(b.back()).abs() <= ORTHO_EPS);
        assert!(b.back().dot(b.right()).abs() <= ORTHO_EPS);
        assert!(
            (b.right().cross(b.up()) - b.back()).length() <= ORTHO_EPS,
            "right × up = back"
        );
    }

    #[test]
    fn default_camera_matches_reference_ui_mkcam() {
        let c = CameraCore::default();
        assert_orthonormal_rh(&c.basis());
        assert!((c.basis().back() - home_back()).length() <= ORTHO_EPS);
        assert_eq!(c.projection(), ProjectionMode::Ortho);
        assert_eq!(c.fov_y_deg(), 35.0);
        assert_eq!(c.ortho_height(), 520.0);
        assert!(c.auto_ortho_on_align());
        assert!(!c.pivot().is_locked());
        // Z-up: screen up has a positive world Z component.
        assert!(c.basis().up().z > 0.0);
    }

    #[test]
    fn basis_is_orthonormal_right_handed_for_many_inputs() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut built = 0;
        for _ in 0..2000 {
            let back = DVec3::new(rnd(), rnd(), rnd()) * 1e3;
            if let Ok(b) = CameraBasis::from_back_up(back, DVec3::Z) {
                assert_orthonormal_rh(&b);
                assert!((b.back() - back.normalize()).length() <= ORTHO_EPS);
                built += 1;
            }
        }
        assert!(built > 1900);
    }

    #[test]
    fn degenerate_and_non_finite_inputs_are_rejected() {
        assert_eq!(
            CameraBasis::from_back_up(DVec3::ZERO, DVec3::Z),
            Err(CameraError::ZeroVector("back"))
        );
        assert_eq!(
            CameraBasis::from_back_up(DVec3::Z, DVec3::Z),
            Err(CameraError::DegenerateBasis)
        );
        assert_eq!(
            CameraBasis::from_back_up(DVec3::new(0.0, 0.03, 1.0), DVec3::Z),
            Err(CameraError::DegenerateBasis)
        );
        assert!(matches!(
            CameraBasis::from_back_up(DVec3::new(f64::NAN, 0.0, 1.0), DVec3::Y),
            Err(CameraError::NonFinite(_))
        ));
        assert_eq!(
            CameraBasis::from_back_up(DVec3::X, DVec3::ZERO),
            Err(CameraError::ZeroVector("up hint"))
        );

        let mut c = CameraCore::default();
        let before = c.clone();
        assert!(c.set_ortho_height(0.0).is_err());
        assert!(c.set_ortho_height(-1.0).is_err());
        assert!(c.set_ortho_height(f64::INFINITY).is_err());
        assert!(c.set_center(DVec3::new(0.0, f64::NAN, 0.0)).is_err());
        assert!(c.set_fov_y_deg(0.0).is_err());
        assert!(c.set_fov_y_deg(180.0).is_err());
        assert!(c.set_fov_y_deg(f64::NAN).is_err());
        assert_eq!(c, before, "failed setters leave state untouched");
    }

    #[test]
    fn viewport_rect_fails_closed() {
        assert!(ViewportRect::try_new(1280.0, 720.0).is_ok());
        for (w, h) in [
            (0.0, 720.0),
            (1280.0, -1.0),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
        ] {
            assert!(ViewportRect::try_new(w, h).is_err(), "{w}x{h}");
        }
        assert_eq!(
            ViewportRect::try_new(1280.0, 720.0).unwrap().aspect(),
            1280.0 / 720.0
        );
    }

    #[test]
    fn reorthonormalize_repairs_drift_and_rejects_flips() {
        let b = CameraBasis::from_back_up(home_back(), DVec3::Z).unwrap();
        let drift = DVec3::new(1e-7, -2e-7, 3e-7);
        let r = CameraBasis::reorthonormalize(b.right() + drift, b.up() - drift, b.back() + drift)
            .unwrap();
        assert_orthonormal_rh(&r);
        assert!(CameraBasis::reorthonormalize(b.right(), -b.up(), b.back()).is_err());
        assert!(CameraBasis::reorthonormalize(b.back(), b.up(), b.back()).is_err());
    }
}
