// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Integration: `CameraCore` on the real SpindleUnit_A rev C world AABB.
//! Fit All → Auto-Clip → 8-corner Reversed-Z `[0,1]` → Align to Face → scale bar.

use bc_viewport_core::camera::{CameraCore, ViewportRect};
use bc_viewport_core::scene::{RevisionView, SceneStore};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{Aabb3, InstanceId, LocalFaceId, ProjectionMode, ViewportParams};
use glam::DVec3;

fn rev_c_store() -> SceneStore {
    let mut s = SceneStore::new();
    s.load(spindle_unit_a_rev_c().scene).expect("rev C loads");
    s
}

fn corners(b: &Aabb3) -> [DVec3; 8] {
    core::array::from_fn(|c| {
        DVec3::new(
            f64::from(if c & 1 != 0 { b.max[0] } else { b.min[0] }),
            f64::from(if c & 2 != 0 { b.max[1] } else { b.min[1] }),
            f64::from(if c & 4 != 0 { b.max[2] } else { b.min[2] }),
        )
    })
}

/// Every corner projects inside the viewport with `z_ndc ∈ [0, 1]`.
fn assert_corners_visible(cam: &CameraCore, b: &Aabb3, vp: ViewportRect) {
    let (near, far) = cam.clip_range();
    assert!(near > 0.0 && far > near, "0 < near < far ({near}, {far})");
    for p in corners(b) {
        let s = cam
            .project_world_to_screen(p, vp)
            .expect("corner in front of the camera");
        assert!((0.0..=vp.width()).contains(&s.x), "x {} for {p}", s.x);
        assert!((0.0..=vp.height()).contains(&s.y), "y {} for {p}", s.y);
        assert!((0.0..=1.0).contains(&s.z), "z_ndc {} for {p}", s.z);
    }
}

#[test]
fn fit_all_auto_clip_align_and_scale_bar_on_spindle_unit_a() {
    let store = rev_c_store();
    let aabb = store.world_aabb(RevisionView::New);
    assert!(aabb.is_valid());
    let vp = ViewportRect::try_new(1280.0, 720.0).unwrap();
    let params = ViewportParams::BASELINE;

    // Fit All (home) in orthographic, then perspective.
    let mut cam = CameraCore::default();
    assert!(cam.home(&aabb, vp).unwrap());
    assert_eq!(cam.projection(), ProjectionMode::Ortho);
    assert_corners_visible(&cam, &aabb, vp);
    let bar = cam
        .scale_bar_mm(vp, &params)
        .expect("ortho shows a scale bar");
    assert!(
        bar.width_logical_px > 0.0
            && bar.width_logical_px <= f64::from(params.scale_bar_max_logical_px)
    );
    let mantissa = bar.length_mm / 10f64.powf(bar.length_mm.log10().floor());
    assert!(
        [1.0, 2.0, 5.0].iter().any(|m| (mantissa - m).abs() < 1e-9),
        "1-2-5 series: {}",
        bar.length_mm
    );

    cam.set_projection(ProjectionMode::Perspective);
    assert!(cam.fit_aabb(&aabb, vp, 1.1).unwrap());
    assert_corners_visible(&cam, &aabb, vp);
    assert!(
        cam.scale_bar_mm(vp, &params).is_none(),
        "perspective hides the scale bar"
    );
    let u = cam.to_uniform(vp);
    assert!(
        core::mem::size_of_val(&u) == 272 && u.view_proj.iter().flatten().all(|v| v.is_finite())
    );
    assert_eq!(
        u.viewport_params,
        [1280.0, 720.0, cam.ortho_height() as f32, 1.0]
    );

    // Align to a real Housing face (instance 1, triangle 0), from perspective.
    let inst = store.instance(InstanceId(1)).unwrap();
    let body = store.body(inst.body_def_id).unwrap();
    let world = inst.world.as_dmat4();
    let tri: [DVec3; 3] = core::array::from_fn(|k| {
        world.transform_point3(DVec3::from(
            body.positions()[body.indices()[k] as usize].map(f64::from),
        ))
    });
    let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
    let face_center = (tri[0] + tri[1] + tri[2]) / 3.0;
    let face = LocalFaceId(body.tri_local_face_ids()[0]);
    assert!(
        store.step_face_id_of(InstanceId(1), face).is_some(),
        "face maps to a STEP face id"
    );

    let height_before = cam.ortho_height();
    cam.align_to_face(normal, face_center, true).unwrap();
    assert_eq!(
        cam.projection(),
        ProjectionMode::Ortho,
        "Auto-Ortho on align"
    );
    assert_eq!(
        cam.ortho_height(),
        height_before,
        "lossless return keeps the image size"
    );
    let angle = cam.basis().back().angle_between(normal.normalize());
    assert!(
        angle <= params.align_to_face_max_residual_rad,
        "Align-to-Face residual {angle}"
    );
    assert!((cam.center() - face_center).length() <= 1e-9 * face_center.length().max(1.0));
    // Auto-clip still encloses the whole assembly after re-aiming.
    for p in corners(&aabb) {
        let z = cam.project_world_to_screen(p, vp).unwrap().z;
        assert!((0.0..=1.0).contains(&z), "z_ndc {z} after align");
    }
    assert!(cam.scale_bar_mm(vp, &params).is_some());
}

#[test]
fn rev_b_and_rev_c_bounds_both_fit() {
    let mut s = SceneStore::new();
    s.load(bc_viewport_fixtures::spindle_unit_a_dual_revisions().scene)
        .unwrap();
    let vp = ViewportRect::try_new(1024.0, 1366.0).unwrap(); // portrait tablet
    for view in [RevisionView::Old, RevisionView::New, RevisionView::Overlay] {
        let aabb = s.world_aabb(view);
        for mode in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            let mut cam = CameraCore::default();
            cam.set_projection(mode);
            assert!(cam.fit_aabb(&aabb, vp, 1.1).unwrap());
            assert_corners_visible(&cam, &aabb, vp);
        }
    }
}
