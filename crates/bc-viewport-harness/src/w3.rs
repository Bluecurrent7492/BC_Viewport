// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Display-mode and Ghost goldens, the performance gate and the
//! ten-fold scene-generation swap. Output PNGs go to the given directory
//! (default `target/golden`, git-ignored).

use crate::{Check, GoldenReport, diff_stats, write_png};
use bc_viewport_core::camera::{CameraCore, ViewportRect};
use bc_viewport_core::scene::{RevisionView, SceneStore};
use bc_viewport_fixtures::{spindle_unit_a_rev_c, stress_assembly_1200};
use bc_viewport_gpu::{FrameStyle, GpuBackendAdapter, HeadlessRenderer, RgbaImage};
use bc_viewport_types::{DisplayMode, InstanceId, ThemeKind};
use std::path::Path;
use std::time::{Duration, Instant};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
/// Performance gate: 60 warm-up frames, then 300 measured frames.
pub const PERF_WARMUP: usize = 60;
pub const PERF_FRAMES: usize = 300;
/// Gate: p50 ≤ 16.67 ms (≥ 60 fps).
pub const PERF_P50_LIMIT_MS: f64 = 16.67;

pub fn load(fixture: bc_viewport_fixtures::Fixture) -> SceneStore {
    let mut scene = SceneStore::new();
    scene.load(fixture.scene).expect("fixture loads");
    scene
}

pub fn home_camera(scene: &SceneStore) -> CameraCore {
    let viewport = ViewportRect::try_new(f64::from(WIDTH), f64::from(HEIGHT)).expect("viewport");
    let mut camera = CameraCore::default();
    camera
        .home(&scene.world_aabb(RevisionView::New), viewport)
        .expect("home view");
    camera
}

fn style(mode: DisplayMode) -> FrameStyle {
    FrameStyle {
        theme: ThemeKind::Dark,
        display_mode: mode,
        ..Default::default()
    }
}

/// Instances of the named tree nodes (and their subtrees).
pub fn instances_of(scene: &SceneStore, names: &[&str]) -> Vec<InstanceId> {
    let mut ids = Vec::new();
    for node in scene.nodes() {
        if names.contains(&node.name.as_str()) {
            ids.extend(scene.subtree_instances(node.node_id));
        }
    }
    ids.sort_by_key(|id| id.0);
    ids.dedup();
    ids
}

/// The reference UI `shot_04` isolation set: Shaft_Assy + Bearing_Front + Front_Cover +
/// Oil_Seal + the eight front bolts (27 solids; the remaining 29 become Ghost).
pub const ISOLATE_NODES: [&str; 5] = [
    "Shaft_Assy",
    "Bearing_Front",
    "Front_Cover",
    "Oil_Seal",
    "Bolt_M8x25 (Front)",
];

fn mean_luma(img: &RgbaImage, select: impl Fn(usize) -> bool) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for (i, px) in img.pixels.chunks_exact(4).enumerate() {
        if select(i) {
            sum +=
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

fn covered(a: &RgbaImage, b: &RgbaImage) -> Vec<bool> {
    a.pixels
        .chunks_exact(4)
        .zip(b.pixels.chunks_exact(4))
        .map(|(x, y)| x.iter().zip(y).any(|(p, q)| p.abs_diff(*q) > 1))
        .collect()
}

fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|m| **m).count()
}

pub fn run_w3_golden(out_dir: &Path) -> Result<GoldenReport, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut report = GoldenReport {
        adapter: backend.report.to_string(),
        ..Default::default()
    };
    let mut renderer = HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;
    let mut fresh = HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;

    let mut scene = load(spindle_unit_a_rev_c());
    let camera = home_camera(&scene);
    let empty = SceneStore::new();
    let background = renderer
        .render_rgba8(&empty, &camera, &style(DisplayMode::Shaded))
        .map_err(|e| e.to_string())?;

    // 1. Three display modes.
    let mut mode_images = Vec::new();
    for (mode, file) in [
        (DisplayMode::ShadedWithEdges, "w3_shaded_edges.png"),
        (DisplayMode::Shaded, "w3_shaded.png"),
        (DisplayMode::Wireframe, "w3_wireframe.png"),
    ] {
        let img = renderer
            .render_rgba8(&scene, &camera, &style(mode))
            .map_err(|e| e.to_string())?;
        let stats = renderer.last_stats();
        let again = fresh
            .render_rgba8(&scene, &camera, &style(mode))
            .map_err(|e| e.to_string())?;
        let d = diff_stats(&img, &again);
        report.push(
            format!("{file}: determinism (fresh renderer)"),
            d.within_p9(),
            format!(
                "max_channel_diff={}/255, diff_pixels={}",
                d.max_channel_diff, d.diff_pixels
            ),
        );
        let (faces_expected, edges_expected) = match mode {
            DisplayMode::ShadedWithEdges => (true, true),
            DisplayMode::Shaded => (true, false),
            DisplayMode::Wireframe => (false, true),
        };
        report.push(
            format!("{file}: draw structure"),
            (stats.opaque_draws > 0) == faces_expected && (stats.edge_draws > 0) == edges_expected,
            format!(
                "opaque_draws={}, edge_draws={}, total_draws={}",
                stats.opaque_draws, stats.edge_draws, stats.total_draws
            ),
        );
        let path = out_dir.join(file);
        write_png(&path, &img)?;
        report.outputs.push(path);
        mode_images.push((mode, img));
    }
    let [(_, with_edges), (_, shaded), (_, wire)] = &mode_images[..] else {
        unreachable!()
    };
    let model = covered(&background, shaded);
    let wire_mask = covered(&background, wire);
    let model_px = count(&model);
    report.push(
        "Shaded model coverage",
        model_px > 20_000,
        format!("{model_px} px"),
    );
    // Edges only add dark pixels on top of the shaded image.
    let edge_changed = covered(shaded, with_edges);
    let edge_px = count(&edge_changed);
    let luma_before = mean_luma(shaded, |i| edge_changed[i]);
    let luma_after = mean_luma(with_edges, |i| edge_changed[i]);
    report.push(
        "ShadedWithEdges = Shaded + dark edge pixels",
        edge_px > 500 && edge_px < model_px / 4 && luma_after < luma_before,
        format!(
            "edge pixels={edge_px} ({:.1}% of model), mean luma {luma_before:.1} → {luma_after:.1}",
            100.0 * edge_px as f64 / model_px as f64
        ),
    );
    // A filled render would leave ~0 % of the shaded model area at background
    // colour; a pure line render leaves most of it empty.
    let wire_px = count(&wire_mask);
    let empty_inside = model
        .iter()
        .zip(&wire_mask)
        .filter(|(m, w)| **m && !**w)
        .count();
    report.push(
        "Wireframe has no face fill",
        wire_px > 500 && empty_inside * 4 >= model_px,
        format!(
            "wire pixels={wire_px}; background-coloured pixels inside the shaded model area={empty_inside} ({:.1}%, require ≥ 25%)",
            100.0 * empty_inside as f64 / model_px as f64
        ),
    );

    // 2. Ghost isolation (shot_04): 27 solids + 29 ghosts.
    let keep = instances_of(&scene, &ISOLATE_NODES);
    scene
        .edit_visibility(|v| {
            v.set_selection(&keep).map_err(|e| format!("{e:?}"))?;
            if v.isolate_ghost() {
                Ok(())
            } else {
                Err("isolate_ghost changed nothing".to_owned())
            }
        })
        .map_err(|e| format!("{e:?}"))??;
    let part = scene.visibility().partition_batches();
    let solid: usize = part
        .opaque_closed
        .iter()
        .chain(&part.opaque_open)
        .map(|b| b.instances.len())
        .sum();
    let ghost: usize = part.ghost.iter().map(|b| b.instances.len()).sum();
    report.push(
        "Ghost isolation split (reference frame: isolated 27, shown 27)",
        keep.len() == 27 && solid == 27 && ghost == 29,
        format!("selected={}, solids={solid}, ghosts={ghost}", keep.len()),
    );
    let isolated = renderer
        .render_rgba8(&scene, &camera, &style(DisplayMode::ShadedWithEdges))
        .map_err(|e| e.to_string())?;
    let stats = renderer.last_stats();
    report.push(
        "Ghost pass draws",
        stats.ghost_draws > 0 && stats.opaque_draws > 0,
        format!(
            "ghost_draws={}, opaque_draws={}, edge_draws={}",
            stats.ghost_draws, stats.opaque_draws, stats.edge_draws
        ),
    );
    let again = fresh
        .render_rgba8(&scene, &camera, &style(DisplayMode::ShadedWithEdges))
        .map_err(|e| e.to_string())?;
    let d = diff_stats(&isolated, &again);
    report.push(
        "w3_ghost_isolate.png: determinism (fresh renderer)",
        d.within_p9(),
        format!(
            "max_channel_diff={}/255, diff_pixels={}",
            d.max_channel_diff, d.diff_pixels
        ),
    );
    let path = out_dir.join("w3_ghost_isolate.png");
    write_png(&path, &isolated)?;
    report.outputs.push(path);

    run_oit_goldens(&mut renderer, &mut fresh, out_dir, &mut report)?;

    let (errors, warnings) = (backend.validation.errors(), backend.validation.warnings());
    report.push(
        "wgpu validation",
        errors == 0 && warnings == 0,
        format!("errors={errors}, warnings={warnings}"),
    );
    Ok(report)
}

/// Translucent housing and covers (alpha 0.30 / 0.45 / 0.45) over the opaque
/// shaft, bearings and base, once per OIT tier.
const OIT_ALPHAS: [(&str, f32); 3] = [
    ("Housing", 0.30),
    ("Front_Cover", 0.45),
    ("Rear_Cover", 0.45),
];

fn run_oit_goldens(
    renderer: &mut HeadlessRenderer,
    fresh: &mut HeadlessRenderer,
    out_dir: &Path,
    report: &mut GoldenReport,
) -> Result<(), String> {
    use bc_viewport_gpu::OitTier;
    use bc_viewport_types::OitMode;
    let mut scene = load(spindle_unit_a_rev_c());
    let camera = home_camera(&scene);
    let mut overrides = Vec::new();
    for (name, alpha) in OIT_ALPHAS {
        let ids = instances_of(&scene, &[name]);
        if ids.is_empty() {
            return Err(format!("OIT golden: tree node {name} has no instances"));
        }
        overrides.extend(ids.into_iter().map(|id| (id, alpha)));
    }
    let hidden: Vec<InstanceId> = overrides.iter().map(|(id, _)| *id).collect();
    let base = style(DisplayMode::ShadedWithEdges);
    let opaque = renderer
        .render_rgba8(&scene, &camera, &base)
        .map_err(|e| e.to_string())?;
    // A second colour policy makes the silhouette colour-independent: a pixel whose
    // instance colour happens to equal what lies behind it still differs there.
    let step_style = FrameStyle {
        use_step_color: true,
        ..base.clone()
    };
    let opaque_step = renderer
        .render_rgba8(&scene, &camera, &step_style)
        .map_err(|e| e.to_string())?;
    scene
        .edit_visibility(|v| {
            v.set_selection(&hidden).map_err(|e| format!("{e:?}"))?;
            if v.hide_selected() {
                Ok(())
            } else {
                Err("hide_selected changed nothing".to_owned())
            }
        })
        .map_err(|e| format!("{e:?}"))??;
    let without = renderer
        .render_rgba8(&scene, &camera, &base)
        .map_err(|e| e.to_string())?;
    let without_step = renderer
        .render_rgba8(&scene, &camera, &step_style)
        .map_err(|e| e.to_string())?;
    scene
        .edit_visibility(|v| v.show_all())
        .map_err(|e| format!("{e:?}"))?;
    // Silhouette of the instances that become translucent (any sample coverage).
    let silhouette: Vec<bool> = covered_any(&opaque, &without)
        .into_iter()
        .zip(covered_any(&opaque_step, &without_step))
        .map(|(a, b)| a || b)
        .collect();
    // The 1.5 px edge quads and partial-coverage pixels straddle the mask border.
    let guarded = dilate(&silhouette, WIDTH as usize, HEIGHT as usize);
    let inside = count(&silhouette);
    report.push(
        "OIT scene: translucent silhouette",
        inside > 20_000,
        format!("{inside} px, {} instances", overrides.len()),
    );

    let mut tier_images = Vec::new();
    for (mode, expected_tier, tier_name, file) in [
        (
            OitMode::ExactTierA,
            OitTier::ExactA,
            "Tier-A exact 8-layer",
            "w3_oit_tier_a.png",
        ),
        (
            OitMode::WboitTierB,
            OitTier::WboitB,
            "Tier-B WBOIT",
            "w3_oit_tier_b.png",
        ),
    ] {
        let frame_style = FrameStyle {
            oit_mode: mode,
            instance_alpha: overrides.clone(),
            ..base.clone()
        };
        let img = renderer
            .render_rgba8(&scene, &camera, &frame_style)
            .map_err(|e| e.to_string())?;
        let stats = renderer.last_stats();
        let again = fresh
            .render_rgba8(&scene, &camera, &frame_style)
            .map_err(|e| e.to_string())?;
        let d = diff_stats(&img, &again);
        report.push(
            format!("{file}: determinism (fresh renderer)"),
            d.within_p9(),
            format!(
                "max_channel_diff={}/255, diff_pixels={}",
                d.max_channel_diff, d.diff_pixels
            ),
        );
        let routed: usize = stats
            .transparent_batches
            .iter()
            .map(|b| b.instances.len())
            .sum();
        report.push(
            format!("{file}: {tier_name} selected and draws routed"),
            stats.oit_tier == Some(expected_tier)
                && routed == overrides.len()
                && stats.oit_draws > 0,
            format!(
                "tier={:?}, oit_passes={}, oit_draws={}, transparent instances={routed}/{}",
                stats.oit_tier,
                stats.oit_passes,
                stats.oit_draws,
                overrides.len()
            ),
        );
        // Outside the translucent silhouettes nothing may change.
        let (mut worst, mut worst_at, mut off) = (0u8, 0usize, 0usize);
        for (i, inside) in guarded.iter().enumerate() {
            if !inside {
                let d = (0..4)
                    .map(|c| img.pixels[i * 4 + c].abs_diff(without.pixels[i * 4 + c]))
                    .max()
                    .unwrap_or(0);
                off += usize::from(d > 1);
                if d > worst {
                    (worst, worst_at) = (d, i);
                }
            }
        }
        let (wx, wy) = (worst_at % WIDTH as usize, worst_at / WIDTH as usize);
        report.push(
            format!("{file}: pixels outside the silhouette unchanged"),
            worst <= 1,
            format!(
                "max_channel_diff={worst}/255 at ({wx},{wy}) img={:?} without={:?} opaque={:?}; {off} px differ by >1",
                &img.pixels[worst_at * 4..worst_at * 4 + 4],
                &without.pixels[worst_at * 4..worst_at * 4 + 4],
                &opaque.pixels[worst_at * 4..worst_at * 4 + 4]
            ),
        );
        let luma_opaque = mean_luma(&opaque, |i| silhouette[i]);
        let luma_oit = mean_luma(&img, |i| silhouette[i]);
        report.push(
            format!("{file}: translucency visible"),
            (luma_opaque - luma_oit).abs() > 1.0,
            format!(
                "mean luma over silhouette: opaque {luma_opaque:.1} → translucent {luma_oit:.1}"
            ),
        );
        let path = out_dir.join(file);
        write_png(&path, &img)?;
        report.outputs.push(path);
        tier_images.push(img);
    }
    let (mut max_diff, mut sum, mut n) = (0u8, 0u64, 0u64);
    for (i, inside) in silhouette.iter().enumerate() {
        if *inside {
            for c in 0..3 {
                let d = tier_images[0].pixels[i * 4 + c].abs_diff(tier_images[1].pixels[i * 4 + c]);
                max_diff = max_diff.max(d);
                sum += u64::from(d);
                n += 1;
            }
        }
    }
    report.checks.push(Check {
        name: "OIT Tier-A vs Tier-B over the silhouette (report only)".into(),
        passed: true,
        detail: format!(
            "mean |Δ|={:.2}/255, max |Δ|={max_diff}/255 (WBOIT is an approximation; the edge band dominates the max)",
            sum as f64 / n.max(1) as f64
        ),
    });
    Ok(())
}

/// 8-neighbour dilation by one pixel.
fn dilate(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] {
                for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                        out[ny * width + nx] = true;
                    }
                }
            }
        }
    }
    out
}

/// Pixels where the two images differ at all.
fn covered_any(a: &RgbaImage, b: &RgbaImage) -> Vec<bool> {
    a.pixels
        .chunks_exact(4)
        .zip(b.pixels.chunks_exact(4))
        .map(|(x, y)| x != y)
        .collect()
}

#[path = "frame_cost.rs"]
pub mod frame_cost;

/// Percentile on a sorted slice (nearest-rank).
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

#[derive(Clone, Debug)]
pub struct PerfResult {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub frames: usize,
}

/// Wall-clock frame time: CPU encode → submit → wait for GPU completion, no
/// readback. It includes CPU encode and submission, so it bounds GPU time from above.
pub fn measure_frames(
    renderer: &mut HeadlessRenderer,
    scene: &SceneStore,
    camera: &CameraCore,
    style: &FrameStyle,
    warmup: usize,
    frames: usize,
) -> Result<PerfResult, String> {
    for _ in 0..warmup {
        renderer
            .render_frame(scene, camera, style)
            .map_err(|e| e.to_string())?;
    }
    let mut ms = Vec::with_capacity(frames);
    for _ in 0..frames {
        let start = Instant::now();
        renderer
            .render_frame(scene, camera, style)
            .map_err(|e| e.to_string())?;
        ms.push(Duration::as_secs_f64(&start.elapsed()) * 1000.0);
    }
    let mean_ms = ms.iter().sum::<f64>() / ms.len() as f64;
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(PerfResult {
        p50_ms: percentile(&sorted, 50.0),
        p95_ms: percentile(&sorted, 95.0),
        p99_ms: percentile(&sorted, 99.0),
        mean_ms,
        min_ms: sorted[0],
        max_ms: sorted[sorted.len() - 1],
        frames,
    })
}

/// Performance gate on `stress_assembly_1200` (1280×720, Shaded with Edges).
pub fn run_p10(warmup: usize, frames: usize) -> Result<GoldenReport, String> {
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut report = GoldenReport {
        adapter: backend.report.to_string(),
        ..Default::default()
    };
    let scene = load(stress_assembly_1200());
    let camera = home_camera(&scene);
    let mut renderer = HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;
    let frame_style = style(DisplayMode::ShadedWithEdges);
    let result = measure_frames(&mut renderer, &scene, &camera, &frame_style, warmup, frames)?;
    let stats = renderer.last_stats();
    let unique_meshes = scene.bodies().len();
    report.push(
        "frame time p50 ≤ 16.67 ms (≥ 60 fps)",
        result.p50_ms <= PERF_P50_LIMIT_MS,
        format!(
            "p50={:.3} ms ({:.0} fps), p95={:.3}, p99={:.3}, mean={:.3}, min={:.3}, max={:.3} over {} frames after {warmup} warm-up; profile={}",
            result.p50_ms, 1000.0 / result.p50_ms, result.p95_ms, result.p99_ms, result.mean_ms, result.min_ms, result.max_ms, result.frames,
            if cfg!(debug_assertions) { "debug" } else { "release" }
        ),
    );
    report.push(
        "draw calls are O(unique meshes)",
        stats.opaque_draws <= unique_meshes && stats.edge_draws <= unique_meshes && stats.instances_drawn == 1200,
        format!(
            "instances={}, unique meshes={unique_meshes}, background={}, opaque={}, edges={}, total={}",
            stats.instances_drawn, stats.background_draws, stats.opaque_draws, stats.edge_draws, stats.total_draws
        ),
    );
    let (errors, warnings) = (backend.validation.errors(), backend.validation.warnings());
    report.push(
        "wgpu validation",
        errors == 0 && warnings == 0,
        format!("errors={errors}, warnings={warnings}"),
    );
    Ok(report)
}

/// Resident-process size in KiB through `ps` (macOS/Linux); a coarse leak probe.
fn rss_kib() -> Option<u64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

/// Ten alternating scene generations on one store/renderer.
pub fn run_scene_swaps() -> Result<GoldenReport, String> {
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut report = GoldenReport {
        adapter: backend.report.to_string(),
        ..Default::default()
    };
    let mut renderer = HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;
    let mut scene = SceneStore::new();
    let frame_style = style(DisplayMode::ShadedWithEdges);
    let mut generations = Vec::new();
    let mut allocated: Vec<Option<u64>> = Vec::new();
    let mut rss = Vec::new();
    let mut drawn_ok = true;
    for swap in 0..10 {
        let (fixture, expected) = if swap % 2 == 0 {
            (spindle_unit_a_rev_c(), 56)
        } else {
            (stress_assembly_1200(), 1200)
        };
        scene.load(fixture.scene).map_err(|e| format!("{e:?}"))?;
        generations.push(scene.generation());
        let camera = home_camera(&scene);
        renderer
            .render_frame(&scene, &camera, &frame_style)
            .map_err(|e| e.to_string())?;
        drawn_ok &= renderer.last_stats().instances_drawn == expected;
        allocated.push(
            backend
                .device
                .generate_allocator_report()
                .map(|r| r.total_allocated_bytes),
        );
        rss.push(rss_kib());
    }
    let strictly_increasing = generations.windows(2).all(|w| w[0] != w[1]);
    report.push(
        "each load produces a new SceneGeneration",
        strictly_increasing,
        format!("{generations:?}"),
    );
    report.push(
        "each swap renders the new scene",
        drawn_ok,
        "instances_drawn alternates 56 / 1200".to_owned(),
    );
    // Leak check: the same scene must occupy the same GPU memory every time.
    let spindle: Vec<_> = allocated.iter().step_by(2).collect();
    let stress: Vec<_> = allocated.iter().skip(1).step_by(2).collect();
    let flat =
        |v: &[&Option<u64>]| v.iter().all(|x| x.is_some()) && v.windows(2).all(|w| w[0] == w[1]);
    if allocated.iter().all(Option::is_some) {
        report.push(
            "GPU allocator bytes stable per scene (no leak across 10 swaps)",
            flat(&spindle) && flat(&stress),
            format!("spindle={spindle:?}, stress={stress:?}"),
        );
    } else {
        report.checks.push(Check {
            name: "GPU allocator report".into(),
            passed: true,
            detail:
                "backend returns no allocator report; falling back to the process RSS probe below"
                    .into(),
        });
    }
    // RSS probe: growth between the 2nd and 5th stress loads (same scene) must stay
    // small. A missing sample is a failure: without it nothing was measured.
    match (rss.get(3), rss.get(9)) {
        (Some(Some(a)), Some(Some(b))) => {
            let growth = b.saturating_sub(*a);
            report.push(
                "process RSS growth between stress loads #2 and #5 (coarse)",
                growth < 64 * 1024,
                format!("{a} KiB → {b} KiB (+{growth} KiB), limit 65536 KiB"),
            );
        }
        _ => report.push(
            "process RSS growth between stress loads #2 and #5 (coarse)",
            false,
            "RSS could not be sampled (`ps` unavailable); no leak evidence was collected"
                .to_owned(),
        ),
    }
    // The allocator-report fallback above only states which probe is used; it is
    // not evidence by itself.
    let (errors, warnings) = (backend.validation.errors(), backend.validation.warnings());
    report.push(
        "wgpu validation",
        errors == 0 && warnings == 0,
        format!("errors={errors}, warnings={warnings}"),
    );
    Ok(report)
}
