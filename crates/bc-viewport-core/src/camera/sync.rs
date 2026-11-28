// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Linked cameras for dual viewports.
//!
//! reference UI `camOf(i)`: with `sync` on both views share one camera; with `sync`
//! off view 1 keeps its own. Reproduction is by copying the whole
//! [`CameraCore`] (view, projection mode, FOV, orthographic height, pivot,
//! scene bounds, axis and style), so a linked pair always compares equal.

use super::{CameraCore, CameraError};

/// `N ≥ 1` cameras with an optional sync link.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraSyncGroup {
    cameras: Vec<CameraCore>,
    synced: bool,
}

impl CameraSyncGroup {
    /// `count` copies of `camera`, linked by default.
    pub fn new(camera: CameraCore, count: usize) -> Result<Self, CameraError> {
        if count == 0 {
            return Err(CameraError::NonPositive("camera count"));
        }
        Ok(Self {
            cameras: vec![camera; count],
            synced: true,
        })
    }

    pub fn count(&self) -> usize {
        self.cameras.len()
    }

    pub fn is_synced(&self) -> bool {
        self.synced
    }

    pub fn camera(&self, i: usize) -> Option<&CameraCore> {
        self.cameras.get(i)
    }

    /// Applies `f` to camera `i`; when synced the resulting state is copied to
    /// every camera. `None` for an out-of-range index, without applying `f`.
    pub fn edit<R>(&mut self, i: usize, f: impl FnOnce(&mut CameraCore) -> R) -> Option<R> {
        let source = self.cameras.get_mut(i)?;
        let out = f(source);
        if self.synced {
            let state = self.cameras[i].clone();
            for camera in &mut self.cameras {
                camera.clone_from(&state);
            }
        }
        Some(out)
    }

    /// Turns the link on (copying camera `source` to all, `None` when `source`
    /// is out of range) or off (keeping the current states so they may
    /// diverge). Turning the link off copies nothing, so no index is used.
    pub fn set_synced(&mut self, on: bool, source: usize) -> Option<()> {
        if on {
            let state = self.cameras.get(source)?.clone();
            for camera in &mut self.cameras {
                camera.clone_from(&state);
            }
        }
        self.synced = on;
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{PivotState, ViewportRect};
    use bc_viewport_types::{Aabb3, ProjectionMode};
    use glam::DVec3;

    const VIEWPORT: (f64, f64) = (1280.0, 720.0);

    fn viewport() -> ViewportRect {
        ViewportRect::try_new(VIEWPORT.0, VIEWPORT.1).unwrap()
    }

    fn bounds() -> Aabb3 {
        Aabb3 {
            min: [-100.0, -60.0, -40.0],
            max: [120.0, 90.0, 30.0],
        }
    }

    fn source_camera() -> CameraCore {
        let mut c = CameraCore::default();
        c.set_center(DVec3::new(17.0, -23.0, 41.0)).unwrap();
        c.set_ortho_height(777.0).unwrap();
        c.set_fov_y_deg(52.0).unwrap();
        c.lock_pivot(DVec3::new(3.0, 4.0, 5.0)).unwrap();
        c.set_scene_bounds(&bounds()).unwrap();
        c
    }

    fn all_equal(group: &CameraSyncGroup) -> bool {
        let first = group.camera(0).unwrap();
        (1..group.count()).all(|i| group.camera(i).unwrap() == first)
    }

    /// Every step below mutates a different part of the state, so the copy has
    /// to be the whole `CameraCore` and not, say, only the view matrix inputs.
    fn assert_full_state_matches(group: &CameraSyncGroup, expected: &CameraCore) {
        for i in 0..group.count() {
            let camera = group.camera(i).unwrap();
            assert_eq!(camera, expected, "camera {i}");
            assert_eq!(camera.center(), expected.center());
            assert_eq!(camera.basis(), expected.basis());
            assert_eq!(camera.projection(), expected.projection());
            assert_eq!(camera.fov_y_deg(), expected.fov_y_deg());
            assert_eq!(camera.ortho_height(), expected.ortho_height());
            assert_eq!(camera.pivot(), expected.pivot());
            assert_eq!(camera.up_axis(), expected.up_axis());
            assert_eq!(camera.orbit_style(), expected.orbit_style());
        }
    }

    #[test]
    fn constructor_rejects_zero_and_defaults_to_synced() {
        assert!(CameraSyncGroup::new(CameraCore::default(), 0).is_err());
        let group: crate::camera::CameraSyncGroup =
            CameraSyncGroup::new(source_camera(), 3).unwrap();
        assert_eq!(group.count(), 3);
        assert!(group.is_synced());
        assert!(all_equal(&group));
        assert_eq!(group.camera(3), None);
        assert_eq!(group.camera(usize::MAX), None);
        assert!(
            CameraSyncGroup::new(CameraCore::default(), 1)
                .unwrap()
                .count()
                == 1
        );
    }

    #[test]
    fn synced_edits_propagate_orbit_pan_zoom_projection_and_fit() {
        let vp = viewport();
        let mut group = CameraSyncGroup::new(source_camera(), 2).unwrap();

        group
            .edit(0, |c| c.orbit(23.0, -17.0, vp))
            .unwrap()
            .unwrap();
        assert!(all_equal(&group));
        assert_ne!(group.camera(1).unwrap().basis(), source_camera().basis());

        group.edit(1, |c| c.pan(31.5, -12.25, vp)).unwrap().unwrap();
        assert!(all_equal(&group));

        group
            .edit(0, |c| c.zoom_at(400.0, 300.0, 0.5, vp))
            .unwrap()
            .unwrap();
        assert!(all_equal(&group));

        group.edit(0, |c| c.set_projection(ProjectionMode::Perspective));
        assert!(all_equal(&group));
        assert_eq!(
            group.camera(1).unwrap().projection(),
            ProjectionMode::Perspective
        );

        group
            .edit(1, |c| c.fit_aabb(&bounds(), vp, 1.1))
            .unwrap()
            .unwrap();
        assert!(all_equal(&group));

        group
            .edit(0, |c| c.set_ortho_height(1234.0))
            .unwrap()
            .unwrap();
        assert!(all_equal(&group));

        group.edit(1, |c| c.unlock_pivot());
        assert!(all_equal(&group));
        assert!(!group.camera(0).unwrap().pivot().is_locked());

        // The edit's return value is the closure's, and the source camera is the one edited.
        let fov = group
            .edit(0, |c| {
                c.set_fov_y_deg(28.0).unwrap();
                c.fov_y_deg()
            })
            .unwrap();
        assert_eq!(fov, 28.0);
        assert_full_state_matches(&group, &group.camera(0).unwrap().clone());
    }

    #[test]
    fn unsynced_edits_touch_only_the_target() {
        let vp = viewport();
        let mut group = CameraSyncGroup::new(source_camera(), 2).unwrap();
        assert_eq!(group.set_synced(false, 0), Some(()));
        assert!(!group.is_synced());
        let untouched = group.camera(0).unwrap().clone();

        group.edit(1, |c| c.orbit(15.0, 9.0, vp)).unwrap().unwrap();
        group.edit(1, |c| c.set_projection(ProjectionMode::Perspective));
        group
            .edit(1, |c| c.fit_aabb(&bounds(), vp, 1.4))
            .unwrap()
            .unwrap();
        group
            .edit(1, |c| c.lock_pivot(DVec3::new(9.0, 8.0, 7.0)))
            .unwrap()
            .unwrap();

        assert_eq!(
            group.camera(0).unwrap(),
            &untouched,
            "camera 0 must keep its state"
        );
        assert_ne!(group.camera(1).unwrap(), &untouched);
        assert_eq!(
            group.camera(1).unwrap().projection(),
            ProjectionMode::Perspective
        );
        assert_eq!(
            group.camera(1).unwrap().pivot(),
            PivotState::Locked(DVec3::new(9.0, 8.0, 7.0))
        );
        // Camera 0 can then be edited independently as well.
        group.edit(0, |c| c.pan(1.0, 2.0, vp)).unwrap().unwrap();
        assert_ne!(group.camera(0).unwrap(), group.camera(1).unwrap());
    }

    #[test]
    fn re_enabling_sync_copies_the_named_source() {
        let mut group = CameraSyncGroup::new(source_camera(), 3).unwrap();
        group.set_synced(false, 0).unwrap();
        for (i, height) in [(0, 100.0), (1, 200.0), (2, 300.0)] {
            group
                .edit(i, |c| c.set_ortho_height(height))
                .unwrap()
                .unwrap();
        }

        group.set_synced(true, 2).unwrap();
        assert!(group.is_synced());
        let expected = {
            let mut c = source_camera();
            c.set_ortho_height(300.0).unwrap();
            c
        };
        assert_full_state_matches(&group, &expected);

        // Diverging again and re-syncing from another source re-copies that one.
        group.set_synced(false, 0).unwrap();
        group.edit(0, |c| c.roll_90(true));
        let source_of_truth = group.camera(0).unwrap().clone();
        group.set_synced(true, 0).unwrap();
        assert_full_state_matches(&group, &source_of_truth);
        assert_eq!(group.camera(2).unwrap(), group.camera(0).unwrap());
    }

    #[test]
    fn out_of_range_indices_never_panic_and_change_nothing() {
        let mut group = CameraSyncGroup::new(source_camera(), 2).unwrap();
        let before = group.clone();

        let mut called = false;
        assert_eq!(group.edit(2, |_| called = true), None);
        assert_eq!(group.edit(usize::MAX, |_| called = true), None);
        assert!(
            !called,
            "the closure must not run for an out-of-range index"
        );
        assert_eq!(group, before);

        assert_eq!(group.set_synced(true, 5), None);
        assert_eq!(group, before);
        group.set_synced(false, 0).unwrap();
        let unsynced = group.clone();
        assert_eq!(group.set_synced(true, 99), None);
        assert_eq!(
            group, unsynced,
            "a rejected re-link leaves sync state untouched"
        );
        assert_eq!(group.camera(usize::MAX), None);
    }
}
