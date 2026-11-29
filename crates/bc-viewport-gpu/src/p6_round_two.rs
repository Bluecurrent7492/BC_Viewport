// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;

struct Configuration {
    scene: usize,
    projection: ProjectionMode,
    height: f64,
    view: &'static str,
    camera: CameraCore,
    visible: PixelSet,
    hidden: PixelSet,
    floor_missing: usize,
    floor_leak: usize,
    base: RgbaImage,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    family: &'static str,
    edge_a: f32,
    edge_b: f32,
    constant: i32,
    slope: f32,
}

#[derive(Default)]
struct Summary {
    failures: [[usize; 2]; 2],
    excess: usize,
    leaks: usize,
    samples: [[usize; 2]; 2],
}

fn metrics(
    image: &RgbaImage,
    base: &RgbaImage,
    visible: &PixelSet,
    hidden: &PixelSet,
) -> (usize, usize) {
    let colored = |&(x, y): &(u32, u32)| {
        let offset = ((y * image.width + x) * 4) as usize;
        image.pixels[offset..offset + 3]
            .iter()
            .zip(&base.pixels[offset..offset + 3])
            .any(|(&a, &b)| a.abs_diff(b) > 1)
    };
    (
        visible.iter().filter(|p| !colored(p)).count(),
        hidden.iter().filter(|p| colored(p)).count(),
    )
}

fn ratio(n: usize, d: usize) -> String {
    if d == 0 {
        "NA".into()
    } else {
        format!("{:.9}", n as f64 / d as f64)
    }
}

fn record(
    c: Candidate,
    config: &Configuration,
    missing: usize,
    leak: usize,
    summary: &mut Summary,
) {
    let excess = missing.saturating_sub(config.floor_missing);
    let pi = usize::from(config.projection == ProjectionMode::Perspective);
    summary.failures[config.scene][pi] += usize::from(excess > 0 || leak > 0);
    summary.samples[config.scene][pi] += config.visible.len();
    summary.excess += excess;
    summary.leaks += leak;
    println!(
        "EDGE_BIAS_ROW,{},{:?},{},{},{},{:.9},{:.9},{},{},{},{},{},{},{},{},{},{},{}",
        if config.scene == 0 {
            "box100mm"
        } else {
            "Spindle_C"
        },
        config.projection,
        config.height,
        config.view,
        c.family,
        c.edge_a,
        c.edge_b,
        c.constant,
        c.slope,
        config.visible.len(),
        config.hidden.len(),
        config.floor_missing,
        ratio(config.floor_missing, config.visible.len()),
        config.floor_leak,
        missing,
        ratio(missing, config.visible.len()),
        ratio(excess, config.visible.len()),
        leak
    );
}

fn describe(c: Candidate, summary: &Summary) {
    println!(
        "EDGE_BIAS_SUMMARY,{},{:.9},{:.9},{},{},{},{},{},{},{},{}",
        c.family,
        c.edge_a,
        c.edge_b,
        c.constant,
        c.slope,
        summary.failures[0][0],
        summary.failures[0][1],
        summary.failures[1][0],
        summary.failures[1][1],
        summary.excess,
        summary.leaks
    );
}

#[test]
fn p6_round_two_floors_three_families() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut spindle = SceneStore::new();
    spindle.load(spindle_unit_a_rev_c().scene).unwrap();
    let scenes = [box_scene(), spindle];
    let size = 256;
    let mut renderers = [
        HeadlessRenderer::new(&backend, size, size).unwrap(),
        single_sample_renderer(&backend, size),
    ];
    let original_meshes = [
        renderers[0].core.pipelines.mesh.clone(),
        renderers[1].core.pipelines.mesh.clone(),
    ];
    let original_edges = [
        renderers[0].core.edges.depth.clone(),
        renderers[1].core.edges.depth.clone(),
    ];
    let shaded = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let values = [
        0.0, 1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3,
    ];
    let mut configs = Vec::new();
    println!(
        "EDGE_BIAS_METHOD: box analytic/4x; Spindle copied unbiased opaque Depth32FloatStencil8/1x; tolerance half preceding float ULP (round-to-nearest quantization bound), comparison in f64; centerline colour difference>1/255; exclude visible-edge2px footprint from hidden set. All28 configurations per scene retained; zero-visible rows NA."
    );
    println!(
        "EDGE_BIAS_METHOD: floor=Always edge dropout; floor_leak=Always hidden-edge colour count (reported, never subtracted). Excess=max(missing-floor_missing,0)/visible_samples. Leak remains raw hidden-sample count."
    );
    println!(
        "EDGE_BIAS_METHOD: familyB perspective endpoint +=k*(eye-endpoint); ortho endpoint +=k*ortho_height*back; original endpoints retained for section clipping."
    );
    println!(
        "EDGE_BIAS_METHOD: familyC wgpu30 DepthBiasState constant in float-format basic resolution units, slope_scale times max depth slope per pixel; additive bias => NEGATIVE face terms for Reversed-Z; clamp0 disables clamp. i32 constant cannot represent reference UI1.2; bracket with1/2. Shaded default remains unbiased."
    );
    println!(
        "EDGE_BIAS_HEADER,scene,projection,height,view,family,edge_a,edge_b,face_constant,face_slope,visible_samples,hidden_samples,floor_missing,dropout_floor,floor_leak,missing,dropout,dropout_excess,leak"
    );
    for (si, scene) in scenes.iter().enumerate() {
        for projection in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            for height in [20.0, 3000.0] {
                for (view, back) in [
                    ("+X", DVec3::X),
                    ("-X", DVec3::NEG_X),
                    ("+Y", DVec3::Y),
                    ("-Y", DVec3::NEG_Y),
                    ("+Z", DVec3::Z),
                    ("-Z", DVec3::NEG_Z),
                    ("Home", home_back()),
                ] {
                    let mut camera = CameraCore::default();
                    camera
                        .set_scene_bounds(&scene.world_aabb(RevisionView::New))
                        .unwrap();
                    camera.set_basis(
                        CameraBasis::from_back_up(
                            back,
                            if back.z.abs() > 0.99 {
                                DVec3::Y
                            } else {
                                DVec3::Z
                            },
                        )
                        .unwrap(),
                    );
                    camera.set_ortho_height(height).unwrap();
                    camera.set_fov_y_deg(35.0).unwrap();
                    camera.set_projection(projection);
                    if height == 20.0 && si == 0 {
                        camera
                            .set_center(DVec3::new(
                                if back.x < 0.0 { -50.0 } else { 50.0 },
                                if back.y < 0.0 { -50.0 } else { 50.0 },
                                if back.z < 0.0 { -50.0 } else { 50.0 },
                            ))
                            .unwrap();
                    }
                    let renderer = &mut renderers[si];
                    let base = renderer.render_rgba8(scene, &camera, &shaded).unwrap();
                    let (visible, hidden) = if si == 0 {
                        centreline_pixels(scene, &camera, size)
                    } else {
                        spindle_centreline_pixels(
                            scene,
                            &camera,
                            size,
                            &read_opaque_depth(renderer),
                        )
                    };
                    renderer.core.edges.depth = renderer.core.edges.wire.clone();
                    let always = renderer
                        .render_rgba8(scene, &camera, &FrameStyle::default())
                        .unwrap();
                    renderer.core.edges.depth = original_edges[si].clone();
                    let (floor_missing, floor_leak) = metrics(&always, &base, &visible, &hidden);
                    configs.push(Configuration {
                        scene: si,
                        projection,
                        height,
                        view,
                        camera,
                        visible,
                        hidden,
                        floor_missing,
                        floor_leak,
                        base,
                    });
                }
            }
        }
    }
    let mut summaries = Vec::new();
    for family in ["A", "B"] {
        // Include the reference UI's ortho6e-5 in A as well as its perspective1e-5.
        let mut sweep = values.to_vec();
        if family == "A" {
            sweep.insert(7, 6e-5);
        }
        for value in sweep {
            let c = Candidate {
                family,
                edge_a: if family == "A" { value } else { 0.0 },
                edge_b: if family == "B" { value } else { 0.0 },
                constant: 0,
                slope: 0.0,
            };
            let mut summary = Summary::default();
            for config in &configs {
                let renderer = &mut renderers[config.scene];
                renderer.core.edge_bias = c.edge_a;
                renderer.core.edge_pull_k = c.edge_b;
                let image = renderer
                    .render_rgba8(
                        &scenes[config.scene],
                        &config.camera,
                        &FrameStyle::default(),
                    )
                    .unwrap();
                let (missing, leak) =
                    metrics(&image, &config.base, &config.visible, &config.hidden);
                record(c, config, missing, leak, &mut summary);
            }
            describe(c, &summary);
            summaries.push((c, summary));
        }
    }
    // Best B for the C combination is diagnostic unless globally passing:
    // minimise leak count first, then excess missing count, then k.
    let best_b = summaries
        .iter()
        .filter(|(c, _)| c.family == "B")
        .min_by(|(a, sa), (b, sb)| {
            (sa.leaks, sa.excess)
                .cmp(&(sb.leaks, sb.excess))
                .then_with(|| a.edge_b.total_cmp(&b.edge_b))
        })
        .unwrap()
        .0
        .edge_b;
    println!(
        "EDGE_BIAS_BEST_B,{best_b:.9},ranking=raw_leak_then_excess_then_smallest_k; not a default approval"
    );
    let edge_values = if best_b == 0.0 {
        vec![0.0]
    } else {
        vec![0.0, best_b]
    };
    for constant in [0, 1, 2, 4] {
        for slope in [0.0, 1.0, 1.5, 3.0] {
            let bias = wgpu::DepthBiasState {
                constant: -constant,
                slope_scale: -slope,
                clamp: 0.0,
            };
            for renderer in &mut renderers {
                renderer.core.pipelines.mesh = ShadedPipelines::new_with_bias(
                    &backend,
                    &renderer.core.bindings,
                    renderer.core.report.depth_format,
                    renderer.core.report.sample_count,
                    bias,
                )
                .unwrap()
                .mesh;
            }
            for &edge_b in &edge_values {
                let c = Candidate {
                    family: "C",
                    edge_a: 0.0,
                    edge_b,
                    constant: -constant,
                    slope: -slope,
                };
                let mut summary = Summary::default();
                for config in &configs {
                    let renderer = &mut renderers[config.scene];
                    renderer.core.edge_bias = 0.0;
                    renderer.core.edge_pull_k = edge_b;
                    // Compare against faces rendered with the SAME face offset;
                    // otherwise changed surface coverage is falsely counted as edges.
                    let base = renderer
                        .render_rgba8(&scenes[config.scene], &config.camera, &shaded)
                        .unwrap();
                    let image = renderer
                        .render_rgba8(
                            &scenes[config.scene],
                            &config.camera,
                            &FrameStyle::default(),
                        )
                        .unwrap();
                    let (missing, leak) = metrics(&image, &base, &config.visible, &config.hidden);
                    record(c, config, missing, leak, &mut summary);
                }
                describe(c, &summary);
                summaries.push((c, summary));
            }
        }
    }
    for (si, renderer) in renderers.iter_mut().enumerate() {
        renderer.core.pipelines.mesh = original_meshes[si].clone();
    }
    for scene in 0..2 {
        for pi in 0..2 {
            for family in ["A", "B", "C"] {
                let passing: Vec<_> = summaries
                    .iter()
                    .filter(|(c, s)| {
                        c.family == family && s.failures[scene][pi] == 0 && s.samples[scene][pi] > 0
                    })
                    .map(|(c, _)| c)
                    .collect();
                println!("EDGE_BIAS_WINDOW,scene{scene},projection{pi},{family},{passing:?}");
            }
        }
    }
    let passing: Vec<_> = summaries
        .iter()
        .filter(|(_, s)| s.failures == [[0; 2]; 2] && s.samples.iter().flatten().all(|&n| n > 0))
        .map(|(c, _)| c)
        .collect();
    println!("EDGE_BIAS_GLOBAL,{passing:?}");
    println!(
        "EDGE_BIAS_RESULT: {} candidates pass all56 configurations; default changes require this evidence, not ranking alone",
        passing.len()
    );
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}
