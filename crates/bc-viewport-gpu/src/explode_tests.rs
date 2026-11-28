// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Exploded rendering, capture, upload-cache and CPU/GPU integration gates.
use crate::*;
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    picking::SceneBvh,
    scene::{RevisionView, SceneStore},
};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{ExplodeMode, ExplodeSpec, PickInputKind, ProjectionMode, SelectionFilter};

fn scene() -> SceneStore {
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    scene
}

#[test]
fn exploded_gpu_cpu_capture_agreement() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = scene();
    let viewport = ViewportRect::try_new(1280.0, 720.0).unwrap();
    let mut upload = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    let mut capture = OffscreenCaptureService::new(&backend);
    let mut total = 0;
    for mode in [ExplodeMode::Axial, ExplodeMode::Radial] {
        let spec = ExplodeSpec::new(0.78, mode).unwrap();
        scene.set_explode(spec).unwrap();
        let old_instances = upload.instances.clone();
        let old_vertices = upload.bodies[0].vertices.clone();
        assert!(upload.sync(&scene).unwrap());
        assert_ne!(upload.instances, old_instances);
        assert_eq!(upload.bodies[0].vertices, old_vertices);
        let new_instances = upload.instances.clone();
        scene.set_explode(spec).unwrap();
        assert!(!upload.sync(&scene).unwrap());
        assert_eq!(upload.instances, new_instances);
        let bvh = SceneBvh::build(&scene);
        for projection in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            let mut camera = CameraCore::default();
            camera.set_projection(projection);
            fit_exploded_scene(&mut camera, &scene, viewport, 1.1).unwrap();
            let style = FrameStyle::default();
            service
                .sync(&backend, &scene, &upload, &camera, &style.clip)
                .unwrap();
            let result = capture.capture(&scene, &camera, &style, 1280, 720).unwrap();
            let mut background_renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
            let background = background_renderer
                .render_rgba8(&SceneStore::new(), &camera, &style)
                .unwrap();
            let mut foreground = 0;
            let mut compared = 0;
            let mut max_point_error = 0.0_f64;
            for row in 0..48 {
                for col in 0..48 {
                    let x = ((col as f64 + 0.371) * 1280.0 / 48.0).floor() + 0.5;
                    let y = ((row as f64 + 0.619) * 720.0 / 48.0).floor() + 0.5;
                    let expected = bvh.pick_surface(&scene, x, y, viewport, &camera, &style.clip);
                    let actual = service.pick(
                        &scene,
                        x,
                        y,
                        SelectionFilter::Face,
                        PickInputKind::Mouse,
                        &camera,
                        &style.clip,
                    );
                    assert_eq!(
                        actual.map(|h| (h.instance_id, h.local_face_id)),
                        expected.map(|h| (h.instance_id, h.local_face_id)),
                        "{mode:?} {projection:?} {x},{y}"
                    );
                    let pair = result.report_ids.pixels[y as usize * 1280 + x as usize];
                    assert_eq!(
                        pair,
                        expected.map_or([0, 0], |h| [h.instance_id.0, h.local_face_id.unwrap().0])
                    );
                    if let (Some(a), Some(e)) = (actual, expected) {
                        let pixel = (y as usize * 1280 + x as usize) * 4;
                        assert_ne!(
                            &result.color.pixels[pixel..pixel + 4],
                            &background.pixels[pixel..pixel + 4],
                            "CPU model hit missing from captured color"
                        );
                        foreground += 1;
                        let error = glam::DVec3::from_array(a.world_point)
                            .distance(glam::DVec3::from_array(e.world_point));
                        max_point_error = max_point_error.max(error);
                        assert!(
                            error
                                <= 1e-9 * glam::DVec3::from_array(e.world_point).length().max(1.0)
                        );
                        assert_eq!(a.step_face_id, e.step_face_id);
                    }
                    compared += 1;
                }
            }
            assert!(foreground > 0);
            total += compared;
            println!(
                "explode={mode:?} amount=0.78 projection={projection:?} CPU/GPU/capture IDs={compared}/2304 foreground={foreground}/2304 max-point-error={max_point_error}mm"
            );
        }
    }
    assert_eq!(total, 9216);
    println!(
        "exploded agreement total={total}/9216; changed spec rebuilds instances only=2/2; unchanged spec uploads=0/2"
    );
}

#[test]
fn zero_explode_matches_current_goldens() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = scene();
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(1280.0, 720.0).unwrap(),
        )
        .unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    for mode in [ExplodeMode::Axial, ExplodeMode::Radial] {
        scene
            .set_explode(ExplodeSpec::new(0.78, mode).unwrap())
            .unwrap();
        renderer
            .render_frame(&scene, &camera, &FrameStyle::default())
            .unwrap();
        scene
            .set_explode(ExplodeSpec::new(0.0, mode).unwrap())
            .unwrap();
        for (theme, step, expected) in crate::golden_baseline::W2_HASHES {
            let image = renderer
                .render_rgba8(
                    &scene,
                    &camera,
                    &FrameStyle {
                        theme,
                        use_step_color: step,
                        display_mode: bc_viewport_types::DisplayMode::Shaded,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(
                crate::golden_baseline::rgba_fnv64(&image.pixels),
                expected,
                "zero {mode:?} {theme:?} STEP={step}"
            );
        }
    }
    println!("zero explode current golden exact=8/8 frames, 7372800/7372800 pixels");
}
