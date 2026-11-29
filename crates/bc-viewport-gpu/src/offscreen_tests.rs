// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{FrameBindings, OitConfig, OitRenderer, OitTier};
use bc_viewport_core::{camera::ViewportRect, scene::RevisionView};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{DisplayMode, OitMode};

fn fixture(w: u32, h: u32) -> (SceneStore, CameraCore) {
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(w as f64, h as f64).unwrap(),
        )
        .unwrap();
    (scene, camera)
}

#[test]
fn capture_color_ids_png_and_state() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (scene, camera) = fixture(320, 180);
    let revision = scene.pick_revision();
    let style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let mut interactive = HeadlessRenderer::new(&backend, 320, 180).unwrap();
    let before = interactive.render_rgba8(&scene, &camera, &style).unwrap();
    let stats = interactive.last_stats();
    let mut picker = GpuPicker::new(&backend, 320, 180).unwrap();
    picker
        .ensure_current(
            &backend,
            interactive.scene_buffers().unwrap(),
            &scene,
            &camera,
            &style.clip,
        )
        .unwrap();
    let count = picker.render_count();
    let mut service = OffscreenCaptureService::new(&backend);
    let capture = service.capture(&scene, &camera, &style, 320, 180).unwrap();
    assert_eq!(capture.color, before);
    let mut empty = SceneStore::new();
    empty.load(spindle_unit_a_rev_c().scene).unwrap();
    let all: Vec<_> = empty.instances().iter().map(|i| i.instance_id).collect();
    empty
        .edit_visibility(|v| {
            v.set_selection(&all).unwrap();
            v.hide_selected();
            v.clear_selection();
        })
        .unwrap();
    let background = service
        .capture(&empty, &camera, &style, 320, 180)
        .unwrap()
        .color;
    let mut id_pixels = 0;
    let mut color_pixels = 0;
    let mut missed = 0;
    let mut interior_missed = 0;
    for (i, pair) in capture.report_ids.pixels.iter().enumerate() {
        let changed = capture.color.pixels[i * 4..i * 4 + 4] != background.pixels[i * 4..i * 4 + 4];
        color_pixels += usize::from(changed);
        if pair[0] != 0 {
            id_pixels += 1;
            assert!(changed, "ID foreground absent from color at {i}");
        } else if changed {
            missed += 1;
            // Pixel-centre IDs omit MSAA silhouette coverage. An interior is
            // defined independently as a full 3x3 color-foreground neighbourhood.
            let x = i % 320;
            let y = i / 320;
            if x > 0 && x < 319 && y > 0 && y < 179 {
                let interior = (y - 1..=y + 1).all(|yy| {
                    (x - 1..=x + 1).all(|xx| {
                        let j = (yy * 320 + xx) * 4;
                        capture.color.pixels[j..j + 4] != background.pixels[j..j + 4]
                    })
                });
                interior_missed += usize::from(interior);
            }
        }
    }
    assert!(id_pixels > 0);
    assert_eq!(interior_missed, 0, "non-AA model interiors need IDs");
    for entry in &capture.report_ids.step_faces {
        assert_eq!(
            scene
                .step_face_id_of(
                    InstanceId(entry.instance_id),
                    LocalFaceId(entry.local_face_id)
                )
                .unwrap()
                .0,
            entry.step_face_id
        );
    }
    let png = encode_png(&capture.color.pixels, 320, 180);
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .unwrap();
    let mut decoded = vec![0; decoder.output_buffer_size().unwrap()];
    let info = decoder.next_frame(&mut decoded).unwrap();
    assert_eq!(&decoded[..info.buffer_size()], capture.color.pixels);
    assert_eq!(scene.pick_revision(), revision);
    assert_eq!(picker.render_count(), count);
    assert_eq!(interactive.last_stats(), stats);
    println!(
        "capture consistency: IDs-with-color={id_pixels}/{id_pixels}; color-without-ID={missed}/{color_pixels}; 3x3-interior-without-ID={interior_missed}/{color_pixels}; pixels=57600; metadata={}; PNG exact={}/{} bytes",
        capture.report_ids.step_faces.len(),
        decoded.len(),
        capture.color.pixels.len()
    );
}

#[test]
fn capture_resolution_validation() {
    let backend = GpuBackendAdapter::new().unwrap();
    let service = OffscreenCaptureService::new(&backend);
    for (w, h) in [(0, 1), (1, 0), (u32::MAX, 1), (1, u32::MAX)] {
        assert!(matches!(
            service.validate_resolution(w, h),
            Err(CaptureError::InvalidResolution { .. })
        ));
    }
    service.validate_resolution(1, 1).unwrap();
    for f in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        assert_eq!(
            crate::validate_color_format(f),
            Err(crate::UnsupportedColorFormat(f))
        );
        assert!(matches!(
            HeadlessRenderer::new_with_color_format(&backend, 1, 1, f),
            Err(crate::ColorTargetError::UnsupportedFormat(crate::UnsupportedColorFormat(actual))) if actual == f
        ));
    }
}

/// Regression: the headless constructor must validate the extent before the
/// readback pitch. Previously the pitch was computed first, so a huge width
/// panicked on overflow in a debug build instead of returning the extent error.
#[test]
fn headless_constructor_reports_extent_before_a_readback_overflow() {
    let backend = GpuBackendAdapter::new().unwrap();
    let max = backend.device.limits().max_texture_dimension_2d;
    for (w, h) in [
        (1u32 << 30, 8),
        (8, 1u32 << 30),
        (u32::MAX, u32::MAX),
        (max + 1, 1),
        (1, max + 1),
        (0, 8),
        (8, 0),
    ] {
        let error = HeadlessRenderer::new(&backend, w, h)
            .err()
            .unwrap_or_else(|| panic!("{w}x{h} must be rejected"));
        assert!(
            error
                .0
                .contains("extent must be nonzero and within device limits"),
            "{w}x{h}: {}",
            error.0
        );
        // Color-format rejection still precedes the extent check.
        assert!(matches!(
            HeadlessRenderer::new_with_color_format(
                &backend,
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm
            ),
            Err(crate::ColorTargetError::UnsupportedFormat(_))
        ));
    }
}

#[test]
fn bgra_srgb_render_equivalence() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (scene, camera) = fixture(320, 180);
    let mut rgba = HeadlessRenderer::new(&backend, 320, 180).unwrap();
    let mut bgra = HeadlessRenderer::new_with_color_format(
        &backend,
        320,
        180,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    )
    .unwrap();
    // Exercise shaded/edges, ghost pipelines, both OIT composites and guides.
    let mut total = 0;
    let mut differing = 0;
    for mode in [OitMode::Auto, OitMode::ExactTierA, OitMode::WboitTierB] {
        let style = FrameStyle {
            oit_mode: mode,
            instance_alpha: if mode == OitMode::Auto {
                vec![]
            } else {
                vec![(InstanceId(1), 0.5)]
            },
            ..Default::default()
        };
        let a = rgba.render_rgba8(&scene, &camera, &style).unwrap();
        let b = bgra.render_rgba8(&scene, &camera, &style).unwrap();
        differing += a
            .pixels
            .iter()
            .zip(&b.pixels)
            .filter(|(a, b)| a != b)
            .count();
        total += a.pixels.len();
        assert_eq!(a, b);
    }
    let mut guides = crate::guides::GuideHudPass::new(&backend, bgra.target_report()).unwrap();
    guides.prepare(
        &backend,
        &scene,
        &camera,
        ViewportRect::try_new(320.0, 180.0).unwrap(),
        bc_viewport_types::ThemePalette::for_kind(Default::default()),
        &Default::default(),
    );
    bgra.set_overlay_pass(Box::new(guides));
    bgra.render_rgba8(&scene, &camera, &FrameStyle::default())
        .unwrap();
    println!("BGRA swizzle differing channels={differing}/{total}");
}

#[test]
fn oit_budget_clamp_and_degrade() {
    let backend = GpuBackendAdapter::new().unwrap();
    let bindings = FrameBindings::new(&backend.device);
    let mut config = OitConfig {
        width: 16,
        height: 16,
        sample_count: 1,
        color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        depth_format: wgpu::TextureFormat::Depth32Float,
        pool_budget_bytes: None,
    };
    assert_eq!(crate::oit::pool_capacity_for(&config, 1000, 2000), 83);
    config.pool_budget_bytes = Some(25);
    assert_eq!(crate::oit::pool_capacity_for(&config, 1000, 2000), 2);
    assert_eq!(crate::oit::pool_capacity_for(&config, 12, 2000), 1);
    let bounded = OitRenderer::new(&backend, &bindings, &config, OitMode::Auto).unwrap();
    assert_eq!(bounded.pool_capacity(), 2);
    for budget in [0, 11] {
        config.pool_budget_bytes = Some(budget);
        let degraded = OitRenderer::new(&backend, &bindings, &config, OitMode::Auto).unwrap();
        assert_eq!(degraded.tier(), OitTier::WboitB);
        assert!(OitRenderer::new(&backend, &bindings, &config, OitMode::ExactTierA).is_err());
    }
}

#[test]
fn repeated_capture_reuses_targets() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (scene, camera) = fixture(160, 90);
    let mut service = OffscreenCaptureService::new(&backend);
    let first = service
        .capture(&scene, &camera, &FrameStyle::default(), 160, 90)
        .unwrap();
    let live_resources = || {
        let report = backend.instance.generate_report().unwrap();
        [
            report.hub.buffers.num_kept_from_user,
            report.hub.textures.num_kept_from_user,
            report.hub.texture_views.num_kept_from_user,
            report.hub.render_pipelines.num_kept_from_user,
            report.hub.bind_groups.num_kept_from_user,
        ]
    };
    let before = live_resources();
    let targets = service.targets.as_ref().unwrap();
    let renderer = targets.0.scene_buffers().unwrap().instances.clone();
    let mut equal = 0;
    for _ in 0..12 {
        let next = service
            .capture(&scene, &camera, &FrameStyle::default(), 160, 90)
            .unwrap();
        assert_eq!(first, next);
        assert_eq!(
            service
                .targets
                .as_ref()
                .unwrap()
                .0
                .scene_buffers()
                .unwrap()
                .instances,
            renderer
        );
        assert_eq!(live_resources(), before);
        equal += 1;
    }
    assert_eq!(service.targets.as_ref().unwrap().1.render_count(), 1);
    drop(renderer);
    for width in [161, 160, 161, 160] {
        service
            .capture(&scene, &camera, &FrameStyle::default(), width, 90)
            .unwrap();
        assert_eq!(live_resources(), before, "resize leaked live GPU handles");
    }
    println!(
        "repeated captures exact={equal}/12; unchanged instance buffer=12/12; ID render publications=1/13 before resize; retained target pairs=1; live buffers/textures/views/pipelines/groups={before:?} unchanged 16/16 captures"
    );
}

#[test]
fn capture_visibility_display_and_clipping() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (mut scene, camera) = fixture(320, 180);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
    let mut service = OffscreenCaptureService::new(&backend);
    let hidden = service
        .capture(&scene, &camera, &FrameStyle::default(), 320, 180)
        .unwrap();
    assert!(hidden.report_ids.pixels.iter().any(|p| p[0] == 1));
    assert!(
        hidden
            .report_ids
            .pixels
            .iter()
            .all(|p| p[0] == 0 || p[0] == 1)
    );
    scene
        .edit_visibility(|v| {
            v.show_all();
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_ghost();
        })
        .unwrap();
    let ghost = service
        .capture(&scene, &camera, &FrameStyle::default(), 320, 180)
        .unwrap();
    assert_eq!(hidden.report_ids, ghost.report_ids);
    assert_ne!(hidden.color, ghost.color);
    let mut interactive = HeadlessRenderer::new(&backend, 320, 180).unwrap();
    for mode in [
        DisplayMode::Shaded,
        DisplayMode::ShadedWithEdges,
        DisplayMode::Wireframe,
    ] {
        let style = FrameStyle {
            display_mode: mode,
            ..Default::default()
        };
        let captured = service.capture(&scene, &camera, &style, 320, 180).unwrap();
        assert_eq!(
            captured.color,
            interactive.render_rgba8(&scene, &camera, &style).unwrap()
        );
        assert_eq!(
            captured.report_ids, ghost.report_ids,
            "report IDs are geometric, not wire coverage"
        );
    }
    let style = FrameStyle {
        clip: bc_viewport_types::ClipPlaneUniform {
            planes: [[1.0, 0.0, 0.0, 1e6]; 3],
            active_count: 3,
            _pad: [0; 3],
        },
        ..Default::default()
    };
    let clipped = service.capture(&scene, &camera, &style, 320, 180).unwrap();
    assert!(clipped.report_ids.pixels.iter().all(|p| p[0] == 0));
    assert_eq!(
        clipped.color,
        interactive.render_rgba8(&scene, &camera, &style).unwrap()
    );
}
