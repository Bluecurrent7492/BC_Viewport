// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Reference UI exploded/Ghost frame and observable rendering gates.
//!
//! Axial is intentional: the reference selects the axial control and separates
//! covers and fasteners along the spindle, rather than expanding every centre
//! radially. Camera orientation is the existing reference Home orthographic
//! basis, fit to all exploded bounds. No native shell/panels are reproduced.
//! Uses the exact isolation set of the Ghost golden and the real renderer, guides and capture path.
use crate::{GoldenReport, diff_stats, w3, write_png};
use bc_viewport_core::{camera::ViewportRect, scene::SceneStore};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_gpu::{
    FrameStyle, GpuBackendAdapter, HeadlessRenderer, OffscreenCaptureService, RgbaImage,
    fit_exploded_scene,
    guides::{GuideFlags, GuideHudPass, GuideStyle},
};
use bc_viewport_types::{DisplayMode, ExplodeMode, ExplodeSpec, ThemePalette};
use std::path::Path;

fn bounds(image: &RgbaImage, background: &RgbaImage) -> [u32; 4] {
    let mut b = [image.width, image.height, 0, 0];
    for (i, (a, z)) in image
        .pixels
        .chunks_exact(4)
        .zip(background.pixels.chunks_exact(4))
        .enumerate()
    {
        if a != z {
            let x = i as u32 % image.width;
            let y = i as u32 / image.width;
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
        }
    }
    b
}

/// Independent projected mesh bounds using the authored axial rule, not the
/// uploaded GPU matrix or SceneStore's exploded AABB table.
fn projected_bounds(
    scene: &SceneStore,
    camera: &bc_viewport_core::camera::CameraCore,
    amount: f32,
) -> [f64; 4] {
    let vp = ViewportRect::try_new(w3::WIDTH as f64, w3::HEIGHT as f64).unwrap();
    let matrix = camera.view_proj_f64(vp);
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for instance in scene.instances() {
        let offset =
            glam::DVec3::from_array(instance.explode_axis.map(f64::from)) * f64::from(amount);
        for &position in scene.body(instance.body_def_id).unwrap().positions() {
            let point = instance
                .world
                .as_dmat4()
                .transform_point3(glam::DVec3::from_array(position.map(f64::from)))
                + offset;
            let clip = matrix * point.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            let x = (ndc.x + 1.0) * 0.5 * vp.width();
            let y = (1.0 - ndc.y) * 0.5 * vp.height();
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
        }
    }
    bounds
}

pub fn run_w7_golden(out_dir: &Path) -> Result<GoldenReport, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut scene = w3::load(spindle_unit_a_rev_c());
    scene
        .set_explode(ExplodeSpec::new(0.78, ExplodeMode::Axial).unwrap())
        .map_err(|e| e.to_string())?;
    let vp = ViewportRect::try_new(w3::WIDTH as f64, w3::HEIGHT as f64).unwrap();
    let mut camera = w3::home_camera(&scene);
    fit_exploded_scene(&mut camera, &scene, vp, 1.1).map_err(|e| e.to_string())?;
    let mut report = GoldenReport {
        adapter: backend.report.to_string(),
        ..Default::default()
    };
    let mut renderer =
        HeadlessRenderer::new(&backend, w3::WIDTH, w3::HEIGHT).map_err(|e| e.to_string())?;
    let surface = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let background = renderer
        .render_rgba8(&SceneStore::new(), &camera, &surface)
        .map_err(|e| e.to_string())?;
    let mut capture = OffscreenCaptureService::new(&backend);
    let full = capture
        .capture(&scene, &camera, &surface, w3::WIDTH, w3::HEIGHT)
        .map_err(|e| e.to_string())?;
    let exploded_bounds = bounds(&full.color, &background);
    let expected = projected_bounds(&scene, &camera, 0.78);
    let collapsed_expected = projected_bounds(&scene, &camera, 0.0);
    // A pixel footprint may straddle one pixel beyond a projected extremum.
    // Each raster bound must therefore be within one pixel of mesh bounds.
    let bounded = exploded_bounds
        .iter()
        .zip(expected)
        .all(|(&a, b)| (a as f64 - b).abs() <= 1.0);
    scene
        .set_explode(ExplodeSpec::default())
        .map_err(|e| e.to_string())?;
    let collapsed = renderer
        .render_rgba8(&scene, &camera, &surface)
        .map_err(|e| e.to_string())?;
    let collapsed_bounds = bounds(&collapsed, &background);
    let raster_ratio = (exploded_bounds[2] - exploded_bounds[0]) as f64
        / (collapsed_bounds[2] - collapsed_bounds[0]) as f64;
    let expected_ratio =
        (expected[2] - expected[0]) / (collapsed_expected[2] - collapsed_expected[0]);
    report.push("Axial projected expansion",bounded && raster_ratio>1.0 && expected_ratio>1.0,
        format!("pixel bounds {collapsed_bounds:?} -> {exploded_bounds:?}, width factor={raster_ratio:.6}; independent projected mesh factor={expected_ratio:.6}, extrema within 1px={bounded}"));
    scene
        .set_explode(ExplodeSpec::new(0.78, ExplodeMode::Axial).unwrap())
        .map_err(|e| e.to_string())?;
    let keep = w3::instances_of(&scene, &w3::ISOLATE_NODES);
    scene
        .edit_visibility(|v| {
            v.set_selection(&keep).unwrap();
            v.isolate_hide();
        })
        .map_err(|e| e.to_string())?;
    let hidden = capture
        .capture(&scene, &camera, &surface, w3::WIDTH, w3::HEIGHT)
        .map_err(|e| e.to_string())?;
    scene
        .edit_visibility(|v| {
            v.show_all();
            v.set_selection(&keep).unwrap();
            v.isolate_ghost();
        })
        .map_err(|e| e.to_string())?;
    let ghost = capture
        .capture(&scene, &camera, &surface, w3::WIDTH, w3::HEIGHT)
        .map_err(|e| e.to_string())?;
    let mut opaque = 0;
    let mut opaque_equal = 0;
    let mut transparent = 0;
    let mut transparent_correct = 0;
    for y in 1..w3::HEIGHT as usize - 1 {
        for x in 1..w3::WIDTH as usize - 1 {
            let i = y * w3::WIDTH as usize + x;
            let pair = full.report_ids.pixels[i];
            if pair[0] == 0 {
                continue;
            }
            let interior = (y - 1..=y + 1).all(|yy| {
                (x - 1..=x + 1)
                    .all(|xx| full.report_ids.pixels[yy * w3::WIDTH as usize + xx] == pair)
            });
            if !interior {
                continue;
            }
            let p = i * 4;
            let pixel = &ghost.color.pixels[p..p + 4];
            if keep.iter().any(|id| id.0 == pair[0]) && hidden.report_ids.pixels[i] == pair {
                opaque += 1;
                opaque_equal += usize::from(pixel == &hidden.color.pixels[p..p + 4]);
            } else if !keep.iter().any(|id| id.0 == pair[0]) && hidden.report_ids.pixels[i][0] == 0
            {
                transparent += 1;
                transparent_correct += usize::from(
                    pixel != &background.pixels[p..p + 4] && pixel != &full.color.pixels[p..p + 4],
                );
            }
        }
    }
    report.push(
        "Opaque isolated surface interiors",
        opaque > 0 && opaque_equal == opaque,
        format!("exact selected-only pixels={opaque_equal}/{opaque}"),
    );
    report.push(
        "Ghost surface translucency",
        transparent > 0 && transparent_correct == transparent,
        format!("different from both background and opaque={transparent_correct}/{transparent}"),
    );
    let partitions = scene.visibility().partition_batches();
    let solids: usize = partitions
        .opaque_closed
        .iter()
        .chain(&partitions.opaque_open)
        .map(|b| b.instances.len())
        .sum();
    let ghosts: usize = partitions.ghost.iter().map(|b| b.instances.len()).sum();
    report.push(
        "isolation set retained",
        solids == 27 && ghosts == 29,
        format!("opaque={solids}/56 ghost={ghosts}/56"),
    );
    let install_guides = |renderer: &mut HeadlessRenderer| -> Result<(), String> {
        let mut guides =
            GuideHudPass::new(&backend, renderer.target_report()).map_err(|e| e.to_string())?;
        guides.prepare(
            &backend,
            &scene,
            &camera,
            vp,
            ThemePalette::DARK,
            &GuideStyle {
                flags: GuideFlags {
                    pivot_pin: false,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        renderer.set_overlay_pass(Box::new(guides));
        Ok(())
    };
    install_guides(&mut renderer)?;
    let image = renderer
        .render_rgba8(&scene, &camera, &FrameStyle::default())
        .map_err(|e| e.to_string())?;
    let mut fresh =
        HeadlessRenderer::new(&backend, w3::WIDTH, w3::HEIGHT).map_err(|e| e.to_string())?;
    install_guides(&mut fresh)?;
    let again = fresh
        .render_rgba8(&scene, &camera, &FrameStyle::default())
        .map_err(|e| e.to_string())?;
    let d = diff_stats(&image, &again);
    report.push(
        "exact fresh-renderer determinism",
        image == again,
        format!(
            "differing pixels={}/{} max-channel={}/255",
            d.diff_pixels, d.total_pixels, d.max_channel_diff
        ),
    );
    report.push(
        "GPU validation",
        backend.validation.errors() == 0 && backend.validation.warnings() == 0,
        format!(
            "errors={} warnings={}",
            backend.validation.errors(),
            backend.validation.warnings()
        ),
    );
    let path = out_dir.join("w7_explode_ghost.png");
    write_png(&path, &image)?;
    report.outputs.push(path);
    Ok(report)
}
