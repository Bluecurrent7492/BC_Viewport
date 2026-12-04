// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::scene::RevisionView;
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{ExplodeMode, ExplodeSpec, InstanceId, ProjectionMode, StandardView};

const W: u32 = 480;
const H: u32 = 270;

fn viewport() -> ViewportRect {
    ViewportRect::try_new(W as f64, H as f64).unwrap()
}

fn loaded() -> SceneStore {
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    scene
}

fn camera_for(scene: &SceneStore, projection: ProjectionMode) -> CameraCore {
    let mut camera = CameraCore::default();
    camera.set_projection(projection);
    camera
        .home(&scene.world_aabb(RevisionView::New), viewport())
        .unwrap();
    camera
}

fn camera_variants(scene: &SceneStore) -> Vec<(String, CameraCore)> {
    let (w, h) = (W as f64, H as f64);
    let mut out = Vec::new();
    for projection in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
        let base = camera_for(scene, projection);
        out.push((format!("{projection:?} home"), base.clone()));
        for step in -24..=24 {
            let mut camera = base.clone();
            camera.zoom_at(w / 2.0, h / 2.0, 0.35, viewport()).unwrap();
            camera
                .pan(step as f64 * 0.04 * w, step as f64 * 0.025 * h, viewport())
                .unwrap();
            out.push((format!("{projection:?} sweep {step}"), camera));
        }
        for (name, dx, dy) in [
            ("left", -0.45 * w, 0.0),
            ("right", 0.45 * w, 0.0),
            ("top", 0.0, -0.45 * h),
            ("bottom", 0.0, 0.45 * h),
            ("far", 3.0 * w, 2.0 * h),
        ] {
            for zoom in [1.0, 0.5, 0.2] {
                let mut camera = base.clone();
                camera.zoom_at(w / 2.0, h / 2.0, zoom, viewport()).unwrap();
                camera.pan(dx, dy, viewport()).unwrap();
                out.push((format!("{projection:?} {name} zoom {zoom}"), camera));
            }
        }
        for zoom in [0.05, 0.01] {
            let mut camera = base.clone();
            camera.zoom_at(w / 2.0, h / 2.0, zoom, viewport()).unwrap();
            out.push((format!("{projection:?} deep zoom {zoom}"), camera.clone()));
            camera.pan(0.3 * w, 0.1 * h, viewport()).unwrap();
            out.push((format!("{projection:?} deep zoom {zoom} panned"), camera));
        }
        for view in [StandardView::Front, StandardView::Top, StandardView::Iso] {
            let mut camera = base.clone();
            camera.set_standard_view(view, false);
            camera.zoom_at(w / 2.0, h / 2.0, 0.3, viewport()).unwrap();
            camera.pan(0.2 * w, 0.0, viewport()).unwrap();
            out.push((format!("{projection:?} {view:?} zoomed"), camera));
        }
    }
    out
}

fn instance_ids(scene: &SceneStore) -> Vec<InstanceId> {
    scene.instances_in_view(RevisionView::New)
}

fn styles(scene: &SceneStore) -> Vec<(String, FrameStyle)> {
    let centre = scene.world_aabb(RevisionView::New).center();
    let mut out = Vec::new();
    for mode in [
        DisplayMode::ShadedWithEdges,
        DisplayMode::Shaded,
        DisplayMode::Wireframe,
    ] {
        let plain = FrameStyle {
            display_mode: mode,
            ..Default::default()
        };
        let mut section = plain.clone();
        section.clip.planes[0] = [1.0, 0.0, 0.0, -centre[0]];
        section.clip.active_count = 1;
        let xray = FrameStyle {
            instance_alpha: instance_ids(scene)
                .into_iter()
                .step_by(3)
                .map(|id| (id, 0.35))
                .collect(),
            ..plain.clone()
        };
        out.push((format!("{mode:?} plain"), plain));
        out.push((format!("{mode:?} section"), section));
        out.push((format!("{mode:?} xray"), xray));
    }
    out
}

fn total(stats: &FrameStats) -> usize {
    stats.total_draws
}

struct Tally {
    frames: usize,
    culled_frames: usize,
}

fn compare(
    renderer: &mut HeadlessRenderer,
    scene: &SceneStore,
    cameras: &[(String, CameraCore)],
    styles: &[(String, FrameStyle)],
    label: &str,
    tally: &mut Tally,
) {
    for (camera_name, camera) in cameras {
        for (style_name, style) in styles {
            renderer.set_culling_enabled(false);
            let reference = renderer.render_rgba8(scene, camera, style).unwrap();
            let reference_stats = renderer.last_stats();
            renderer.set_culling_enabled(true);
            let culled = renderer.render_rgba8(scene, camera, style).unwrap();
            let stats = renderer.last_stats();
            let first_diff = reference
                .pixels
                .iter()
                .zip(&culled.pixels)
                .position(|(a, b)| a != b);
            assert_eq!(
                first_diff, None,
                "{label} / {camera_name} / {style_name}: RGBA differs"
            );
            assert!(
                total(&stats) <= total(&reference_stats)
                    && stats.instances_drawn <= reference_stats.instances_drawn,
                "{label} / {camera_name} / {style_name}: culling increased the submission"
            );
            tally.frames += 1;
            if stats.instances_drawn < reference_stats.instances_drawn {
                tally.culled_frames += 1;
            }
        }
    }
}

#[test]
fn culled_frames_match_unculled_rgba_and_never_submit_more() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, W, H).unwrap();
    let mut scene = loaded();
    let mut tally = Tally {
        frames: 0,
        culled_frames: 0,
    };

    let cameras = camera_variants(&scene);
    let styles_plain = styles(&scene);
    compare(
        &mut renderer,
        &scene,
        &cameras,
        &styles_plain,
        "assembled",
        &mut tally,
    );

    let selected: Vec<_> = instance_ids(&scene).into_iter().take(20).collect();
    scene
        .edit_visibility(|v| {
            v.set_selection(&selected).unwrap();
            assert!(v.isolate_ghost());
        })
        .unwrap();
    compare(
        &mut renderer,
        &scene,
        &cameras,
        &styles_plain,
        "ghost",
        &mut tally,
    );

    scene.edit_visibility(|v| v.show_all()).unwrap();
    for mode in [ExplodeMode::Axial, ExplodeMode::Radial] {
        scene
            .set_explode(ExplodeSpec::new(0.78, mode).unwrap())
            .unwrap();
        let cameras = camera_variants(&scene);
        compare(
            &mut renderer,
            &scene,
            &cameras,
            &styles_plain,
            &format!("explode {mode:?}"),
            &mut tally,
        );
    }

    assert!(tally.frames > 500, "{} frames compared", tally.frames);
    assert!(
        tally.culled_frames > 0,
        "no compared frame culled anything, the test would prove nothing"
    );
    println!(
        "cull equivalence: {} frames identical, {} with fewer submitted instances",
        tally.frames, tally.culled_frames
    );
}

#[test]
fn edge_bias_and_pull_do_not_change_culled_pixels() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, W, H).unwrap();
    let scene = loaded();
    let cameras = camera_variants(&scene);
    let styles = vec![(
        "edges".to_string(),
        FrameStyle {
            display_mode: DisplayMode::ShadedWithEdges,
            ..Default::default()
        },
    )];
    let mut tally = Tally {
        frames: 0,
        culled_frames: 0,
    };
    for (bias, pull) in [
        (0.0, 0.3),
        (0.0, 0.9),
        (0.0005, 0.5),
        (0.0, 1.5),
        (0.0, -0.2),
    ] {
        renderer.core.edge_bias = bias;
        renderer.core.edge_pull_k = pull;
        compare(
            &mut renderer,
            &scene,
            &cameras,
            &styles,
            &format!("bias {bias} pull {pull}"),
            &mut tally,
        );
    }
    assert!(tally.culled_frames > 0);
}

#[test]
fn camera_only_frames_do_not_upload_and_explode_rebuilds_cull_boxes() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = loaded();
    let mut buffers = GpuSceneBuffers::new(&backend, &scene).unwrap();
    assert!(!buffers.sync(&scene).unwrap(), "no change, no upload");

    let mut renderer = HeadlessRenderer::new(&backend, W, H).unwrap();
    let style = FrameStyle::default();
    let mut camera = camera_for(&scene, ProjectionMode::Perspective);
    renderer.render_frame(&scene, &camera, &style).unwrap();
    let uploaded = renderer.scene_buffers().unwrap().instances.clone();
    for step in 0..4 {
        camera.pan(60.0 * step as f64, 20.0, viewport()).unwrap();
        renderer.render_frame(&scene, &camera, &style).unwrap();
    }
    assert!(
        !renderer.core.scene.as_mut().unwrap().sync(&scene).unwrap(),
        "camera-only frames must not trigger an upload"
    );
    assert_eq!(renderer.scene_buffers().unwrap().instances, uploaded);

    let before = buffers.batch_cull_boxes_for_test();
    scene
        .set_explode(ExplodeSpec::new(0.78, ExplodeMode::Radial).unwrap())
        .unwrap();
    assert!(buffers.sync(&scene).unwrap());
    let after = buffers.batch_cull_boxes_for_test();
    assert_ne!(before, after, "explode must rebuild batch boxes");
    scene
        .set_explode(ExplodeSpec::new(0.0, ExplodeMode::Radial).unwrap())
        .unwrap();
    assert!(buffers.sync(&scene).unwrap());
    assert_eq!(buffers.batch_cull_boxes_for_test(), before);
}

#[test]
fn home_camera_hits_the_scene_box_fast_path() {
    let backend = GpuBackendAdapter::new().unwrap();
    let scene = loaded();
    let buffers = GpuSceneBuffers::new(&backend, &scene).unwrap();
    for projection in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
        let camera = camera_for(&scene, projection);
        let uniform = camera.to_uniform(viewport());
        let culler = bc_viewport_core::cull::FrustumCuller::new(
            &uniform.view_proj,
            [W as f32, H as f32],
            bc_viewport_core::cull::edge_margin_px(
                bc_viewport_types::ViewportParams::BASELINE.edge_width_logical_px,
            ),
        );
        assert!(
            buffers.scene_inside(&culler),
            "{projection:?} home view should pass the scene box test"
        );
    }
}
