// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::scene::RevisionView;
use bc_viewport_fixtures::spindle_unit_a_rev_c;

fn count(batches: &[GpuDrawBatch]) -> usize {
    batches.iter().map(|b| b.instances.len()).sum()
}

fn line_core_alphas(
    backend: &GpuBackendAdapter,
    scene: &SceneStore,
    camera: &CameraCore,
) -> Vec<f32> {
    use crate::shaders::{MeshInstance, edge_source};
    let device = &backend.device;
    let bindings = FrameBindings::new(device);
    let edges = EdgePipelines::new(
        backend,
        &bindings,
        wgpu::TextureFormat::Depth32FloatStencil8,
        1,
    )
    .unwrap();
    let body_layout = edges.depth.get_bind_group_layout(1);
    let settings_layout = edges.depth.get_bind_group_layout(2);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("line-core float alpha probe"),
        bind_group_layouts: &[
            Some(&bindings.layout),
            Some(&body_layout),
            Some(&settings_layout),
        ],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production edge shader alpha probe"),
        source: wgpu::ShaderSource::Wgsl(edge_source().into()),
    });
    // Read the production fragment's unblended float result; RGB8 blend
    // reconstruction cannot distinguish exact alpha from quantization error.
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("exact line-core alpha"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(MeshInstance::layout())],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("unquantized line alpha"),
        size: wgpu::Extent3d {
            width: 200,
            height: 200,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("float line alpha readback"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let frame = FrameStyle::default();
    bindings.update(
        &backend.queue,
        &camera.to_uniform(ViewportRect::try_new(200.0, 200.0).unwrap()),
        frame.theme,
        false,
        &frame.clip,
        [200, 200],
    );
    bindings.update_style(&backend.queue, &frame);
    backend.queue.write_buffer(
        &edges.settings,
        0,
        bytemuck::bytes_of(&EdgeSettings {
            width_px: bc_viewport_types::ViewportParams::BASELINE.edge_width_logical_px,
            bias: 0.0,
            pull_k: 0.0,
            ortho_height: 200.0,
        }),
    );
    let mut gpu = GpuSceneBuffers::new(backend, scene).unwrap();
    let mut results = Vec::new();
    for alpha in [0.10, 0.30, 0.45, 1.0] {
        let overrides = if alpha == 1.0 {
            Vec::new()
        } else {
            vec![(InstanceId(1), alpha)]
        };
        gpu.sync_with_alpha(scene, &overrides).unwrap();
        let submission = backend
            .validation
            .scoped(device, || {
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bindings.group, &[]);
                    pass.set_bind_group(1, &gpu.bodies[0].edge_group, &[]);
                    pass.set_bind_group(2, &edges.group, &[]);
                    pass.set_vertex_buffer(0, gpu.instances.slice(..));
                    pass.draw(0..6, 0..1);
                }
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &target,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 150,
                            y: 100,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(256),
                            rows_per_image: Some(1),
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                backend.queue.submit([encoder.finish()])
            })
            .unwrap();
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                send.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap();
        receive.recv().unwrap().unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        results.push(f32::from_ne_bytes(mapped[12..16].try_into().unwrap()));
        drop(mapped);
        readback.unmap();
    }
    results
}

#[test]
fn headless_oit_opaque_edge_core_blocks_translucent_cover() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(1280.0, 720.0).unwrap(),
        )
        .unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    let style = FrameStyle::default();
    let opaque = renderer.render_rgba8(&scene, &camera, &style).unwrap();
    assert_eq!(renderer.last_stats().edge_depth_passes, 0);
    assert_eq!(renderer.last_stats().edge_depth_draws, 0);
    let overrides: Vec<_> = [
        ("Housing", 0.30),
        ("Front_Cover", 0.45),
        ("Rear_Cover", 0.45),
    ]
    .into_iter()
    .map(|(name, alpha)| {
        let node = scene.nodes().iter().find(|n| n.name == name).unwrap();
        (scene.subtree_instances(node.node_id)[0], alpha)
    })
    .collect();
    let ids: Vec<_> = overrides.iter().map(|&(id, _)| id).collect();
    hide_instances(&mut scene, &ids);
    let without = renderer.render_rgba8(&scene, &camera, &style).unwrap();
    restore_instances(&mut scene);
    let pixel = (339 * 1280 + 686) * 4;
    assert_eq!(&opaque.pixels[pixel..pixel + 4], &[20, 23, 28, 255]);
    assert_eq!(
        &without.pixels[pixel..pixel + 4],
        &opaque.pixels[pixel..pixel + 4]
    );
    let mut marked = coverage_scene(&scene, &ids);
    let mut marker_renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    let marker_style = FrameStyle {
        use_step_color: true,
        ..style.clone()
    };
    let marker_shown = marker_renderer
        .render_rgba8(&marked, &camera, &marker_style)
        .unwrap();
    hide_instances(&mut marked, &ids);
    let marker_hidden = marker_renderer
        .render_rgba8(&marked, &camera, &marker_style)
        .unwrap();
    let coverage: Vec<_> = marker_shown
        .pixels
        .chunks_exact(4)
        .zip(marker_hidden.pixels.chunks_exact(4))
        .map(|(a, b)| a != b)
        .collect();
    let guarded: Vec<_> = (0..coverage.len())
        .map(|i| {
            let (x, y) = (i % 1280, i / 1280);
            (y.saturating_sub(1)..=(y + 1).min(719)).any(|ny| {
                (x.saturating_sub(1)..=(x + 1).min(1279)).any(|nx| coverage[ny * 1280 + nx])
            })
        })
        .collect();
    let diagnostic = (420 * 1280 + 676) * 4;
    println!(
        "OIT_MASK_DIAGNOSTIC(676,420) actualopaque={:?} removed={:?} marked-shown={:?} marked-hidden={:?} marker-covered={}",
        &opaque.pixels[diagnostic..diagnostic + 4],
        &without.pixels[diagnostic..diagnostic + 4],
        &marker_shown.pixels[diagnostic..diagnostic + 4],
        &marker_hidden.pixels[diagnostic..diagnostic + 4],
        coverage[diagnostic / 4]
    );
    for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
        let image = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    instance_alpha: overrides.clone(),
                    oit_mode: mode,
                    ..style.clone()
                },
            )
            .unwrap();
        assert_eq!(
            &image.pixels[pixel..pixel + 4],
            &without.pixels[pixel..pixel + 4],
            "{mode:?}: translucent cover washed opaque bolt edge"
        );
        let stats = renderer.last_stats();
        assert_eq!(stats.edge_depth_passes, 1);
        assert_eq!(stats.edge_depth_draws, 15);
        assert_eq!(
            stats.edge_draws, 18,
            "15 opaque+3 translucent outline draws"
        );
        let (mut outside_max, mut outside_changed) = (0, 0);
        for (i, (a, b)) in image
            .pixels
            .chunks_exact(4)
            .zip(without.pixels.chunks_exact(4))
            .enumerate()
        {
            if !guarded[i] {
                let error = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                outside_max = outside_max.max(error);
                outside_changed += usize::from(error > 1);
            }
        }
        println!(
            "OIT_MARKED_SILHOUETTE {mode:?}: outside1px guard max={outside_max}/255 changed>1={outside_changed}"
        );
        assert!(
            outside_max <= 1,
            "{mode:?}: changed pixels outside real translucent silhouettes"
        );
        println!(
            "OIT_EDGE_CORE {mode:?} pixel(686,339)={:?}; depth passes={} draws={} colour edge draws={}",
            &image.pixels[pixel..pixel + 4],
            stats.edge_depth_passes,
            stats.edge_depth_draws,
            stats.edge_draws
        );
    }
    renderer.render_frame(&scene, &camera, &style).unwrap();
    assert_eq!(renderer.last_stats().edge_depth_passes, 0);
    assert_eq!(renderer.last_stats().edge_depth_draws, 0);
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

#[test]
fn headless_transparent_outlines_follow_faces_with_alpha_floor() {
    use bc_viewport_core::{
        camera::CameraBasis,
        scene::{BodyMeshData, ImportAudit},
    };
    use bc_viewport_fixtures::mesh_builder::MeshBuilder;
    use bc_viewport_types::{BodyDefId, ThemePalette};
    use glam::{DVec3, Mat4};
    let backend = GpuBackendAdapter::new().unwrap();
    let mut desc = spindle_unit_a_rev_c().scene;
    let mut builder = MeshBuilder::new();
    builder.add_box([0.0; 3], [100.0; 3]);
    let mut data = builder.finish(BodyDefId(0), 100_000, None).desc().clone();
    data.is_closed_solid = false;
    data.indices.truncate(6);
    data.tri_local_face_ids = vec![0; 2];
    data.face_step_ids.truncate(1);
    data.edge_segments = vec![[[50.0, 50.0, -50.0], [50.0, 50.0, 50.0]]];
    data.edge_groups.truncate(1);
    data.edge_groups[0].seg_start = 0;
    data.edge_groups[0].seg_count = 1;
    desc.bodies = vec![BodyMeshData::try_new(data).unwrap()];
    desc.ebom.instances.truncate(1);
    let record = &mut desc.ebom.instances[0];
    record.body_def_id = BodyDefId(0);
    record.world = Mat4::IDENTITY;
    record.is_mirrored = false;
    desc.ebom.nodes[record.node_id.0 as usize - 1].kind = bc_viewport_types::NodeKind::OpenSheet;
    desc.audit = ImportAudit::complete(1, 1);
    let mut scene = SceneStore::new();
    scene.load(desc).unwrap();
    let mut camera = CameraCore::default();
    camera.set_basis(CameraBasis::from_back_up(DVec3::X, DVec3::Z).unwrap());
    camera.set_ortho_height(200.0).unwrap();
    let alphas = line_core_alphas(&backend, &scene, &camera);
    println!("OIT_LINE_CORE_FLOAT input[0.10,0.30,0.45,opaque1.0] alpha={alphas:?}");
    for (&actual, expected) in alphas.iter().zip([0.25f32, 0.30, 0.45, 0.92]) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "unblended line-core alpha"
        );
    }
    let mut renderer = HeadlessRenderer::new(&backend, 200, 200).unwrap();
    let shaded = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let background = renderer
        .render_rgba8(&SceneStore::new(), &camera, &shaded)
        .unwrap();
    let pixel = (100 * 200 + 150) * 4;
    let decode = |v| {
        f64::from(bc_viewport_types::theme::srgb_to_linear(
            f32::from(v) / 255.0,
        ))
    };
    for (alpha, expected_factor) in [(0.1, 0.25), (0.30, 0.30), (0.45, 0.45), (0.6, 0.6)] {
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
            let style = FrameStyle {
                instance_alpha: vec![(InstanceId(1), alpha)],
                oit_mode: mode,
                ..shaded.clone()
            };
            let faces = renderer.render_rgba8(&scene, &camera, &style).unwrap();
            assert_eq!(renderer.last_stats().edge_draws, 0);
            assert_eq!(renderer.last_stats().edge_depth_passes, 0);
            for display_mode in [DisplayMode::ShadedWithEdges, DisplayMode::Wireframe] {
                let image = renderer
                    .render_rgba8(
                        &scene,
                        &camera,
                        &FrameStyle {
                            display_mode,
                            ..style.clone()
                        },
                    )
                    .unwrap();
                let source = if display_mode == DisplayMode::Wireframe {
                    ThemePalette::DARK.wire_rgba
                } else {
                    ThemePalette::DARK.edge_rgba
                };
                for channel in 0..3 {
                    let a = expected_factor;
                    let linear = decode(background.pixels[pixel + channel]) * (1.0 - a)
                        + f64::from(bc_viewport_types::theme::srgb_to_linear(source[channel])) * a;
                    let display = if linear <= 0.0031308 {
                        linear * 12.92
                    } else {
                        1.055 * linear.powf(1.0 / 2.4) - 0.055
                    };
                    let expected = (display * 255.0).round() as u8;
                    assert!(
                        image.pixels[pixel + channel].abs_diff(expected) <= 1,
                        "{mode:?}/{display_mode:?} alpha{alpha}: actual{} expected{expected}",
                        image.pixels[pixel + channel]
                    );
                }
                assert_ne!(
                    &image.pixels[pixel..pixel + 4],
                    &faces.pixels[pixel..pixel + 4]
                );
                assert_eq!(renderer.last_stats().edge_draws, 1);
                assert_eq!(renderer.last_stats().edge_depth_passes, 0);
                println!(
                    "OIT_OUTLINE {mode:?} {display_mode:?} alpha{alpha}->factor{expected_factor} pixel={:?}",
                    &image.pixels[pixel..pixel + 4]
                );
            }
        }
    }
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

fn hide_instances(scene: &mut SceneStore, ids: &[InstanceId]) {
    scene
        .edit_visibility(|v| {
            v.show_all();
            v.set_selection(ids).unwrap();
            v.hide_selected();
        })
        .unwrap();
}

fn restore_instances(scene: &mut SceneStore) {
    scene
        .edit_visibility(|v| {
            v.show_all();
            v.clear_selection();
        })
        .unwrap();
}

struct Silhouette {
    union: Vec<bool>,
    interior: Vec<bool>,
    band: Vec<bool>,
}

impl Silhouette {
    fn class(&self, pixel: usize) -> &'static str {
        if self.interior[pixel] {
            "interior"
        } else if self.band[pixel] {
            "edge-band"
        } else {
            "opaque-only/background"
        }
    }
}

fn coverage_scene(source: &SceneStore, ids: &[InstanceId]) -> SceneStore {
    use bc_viewport_core::scene::{BodyMeshData, ImportAudit};
    use bc_viewport_types::{BodyDefId, StepEntityId, ThemePalette};
    let mut desc = source.scene().unwrap().clone();
    let mut next = desc
        .bodies
        .iter()
        .flat_map(|body| {
            let d = body.desc();
            std::iter::once(d.step_entity_id)
                .chain(d.face_step_ids.iter().copied())
                .chain(d.edge_groups.iter().map(|e| e.step_edge_entity_id))
                .chain(d.vertex_anchors.iter().map(|v| v.step_vertex_entity_id))
        })
        .map(|id| id.0)
        .max()
        .unwrap()
        + 1;
    let mut entity = || {
        let id = StepEntityId(next);
        next += 1;
        id
    };
    for body in &mut desc.bodies {
        let mut data = body.desc().clone();
        data.step_rgb = Some(ThemePalette::DARK.default_light_gray);
        *body = BodyMeshData::try_new(data).unwrap();
    }
    for &id in ids {
        let index = id.index().unwrap();
        let mut data = desc.bodies[desc.ebom.instances[index].body_def_id.0 as usize]
            .desc()
            .clone();
        data.body_def_id = BodyDefId(desc.bodies.len() as u32);
        data.step_entity_id = entity();
        for face in &mut data.face_step_ids {
            *face = entity();
        }
        for edge in &mut data.edge_groups {
            edge.step_edge_entity_id = entity();
        }
        for vertex in &mut data.vertex_anchors {
            vertex.step_vertex_entity_id = entity();
        }
        // A test-only marker avoids equal-grey photometric cancellation without
        // changing geometry, normals, transforms or opaque occluders.
        data.step_rgb = Some([1.0, 0.0, 1.0]);
        desc.ebom.instances[index].body_def_id = data.body_def_id;
        desc.bodies.push(BodyMeshData::try_new(data).unwrap());
    }
    desc.audit = ImportAudit::complete(
        desc.bodies.len() as u32,
        desc.bodies.iter().map(|b| b.face_count() as u32).sum(),
    );
    let mut scene = SceneStore::new();
    scene.load(desc).unwrap();
    scene
}

fn silhouette(
    backend: &GpuBackendAdapter,
    source: &SceneStore,
    camera: &CameraCore,
    ids: &[InstanceId],
    style: &FrameStyle,
) -> Silhouette {
    let mut scene = coverage_scene(source, ids);
    let style = FrameStyle {
        use_step_color: true,
        ..style.clone()
    };
    let mut union = vec![false; 320 * 320];
    // Alpha1 is the normal opaque path (no override). Keep real opaque
    // occluders, including holes they cut inside transparent silhouettes.
    // Union both tiers' raster sample patterns, not the error image.
    for samples in [1, 4] {
        let mut renderer = if samples == 1 {
            super::edge_measurement::single_sample_renderer(backend, 320)
        } else {
            HeadlessRenderer::new(backend, 320, 320).unwrap()
        };
        restore_instances(&mut scene);
        let shown = renderer.render_rgba8(&scene, camera, &style).unwrap();
        hide_instances(&mut scene, ids);
        let hidden = renderer.render_rgba8(&scene, camera, &style).unwrap();
        for (mask, (a, b)) in union.iter_mut().zip(
            shown
                .pixels
                .chunks_exact(4)
                .zip(hidden.pixels.chunks_exact(4)),
        ) {
            *mask |= a != b;
        }
    }
    let mut interior = vec![false; union.len()];
    let mut band = vec![false; union.len()];
    // Fixed Chebyshev radius2, chosen from the requested minimum, never tuned
    // to the error image. Band covers both sides of the silhouette boundary.
    for y in 0..320i32 {
        for x in 0..320i32 {
            let mut all = true;
            let mut any = false;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (px, py) = (x + dx, y + dy);
                    let value = (0..320).contains(&px)
                        && (0..320).contains(&py)
                        && union[(py * 320 + px) as usize];
                    all &= value;
                    any |= value;
                }
            }
            let i = (y * 320 + x) as usize;
            interior[i] = all;
            band[i] = any && !all;
        }
    }
    assert!(interior.iter().any(|&v| v));
    Silhouette {
        union,
        interior,
        band,
    }
}

struct ErrorStats {
    max: u8,
    mean: f64,
    peak: usize,
    count: usize,
}

fn errors(a: &RgbaImage, b: &RgbaImage, mask: &[bool]) -> ErrorStats {
    let mut result = ErrorStats {
        max: 0,
        mean: 0.0,
        peak: 0,
        count: 0,
    };
    let mut sum = 0u64;
    for (i, (a, b)) in a
        .pixels
        .chunks_exact(4)
        .zip(b.pixels.chunks_exact(4))
        .enumerate()
    {
        if !mask[i] {
            continue;
        }
        result.count += 1;
        for channel in 0..3 {
            let error = a[channel].abs_diff(b[channel]);
            sum += u64::from(error);
            if error >= result.max {
                result.max = error;
                result.peak = i;
            }
        }
    }
    assert!(result.count > 0);
    result.mean = sum as f64 / (3 * result.count) as f64;
    result
}

fn mean_luminance(image: &RgbaImage, mask: &[bool]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (pixel, &included) in image.pixels.chunks_exact(4).zip(mask) {
        if included {
            let linear = |c| {
                f64::from(bc_viewport_types::theme::srgb_to_linear(
                    f32::from(c) / 255.0,
                ))
            };
            sum +=
                0.2126 * linear(pixel[0]) + 0.7152 * linear(pixel[1]) + 0.0722 * linear(pixel[2]);
            count += 1;
        }
    }
    assert!(count > 0);
    sum / count as f64
}

fn cpu_reference_pixel(
    backend: &GpuBackendAdapter,
    scene: &SceneStore,
    camera: &CameraCore,
    overrides: &[(InstanceId, f32)],
    pixel: usize,
    images: &[RgbaImage],
) {
    use bc_viewport_core::scene::BodyMeshData;
    use glam::Vec3;
    struct Hit {
        id: InstanceId,
        triangle: [u32; 3],
        face: usize,
        distance: f64,
    }
    let (x, y) = (pixel % 320, pixel / 320);
    let ray = camera.screen_ray(
        x as f64 + 0.5,
        y as f64 + 0.5,
        ViewportRect::try_new(320.0, 320.0).unwrap(),
    );
    let mut hits = Vec::new();
    // Independent double-precision ray/triangle traversal, not an OIT result.
    for record in scene.instances() {
        let body = scene.body(record.body_def_id).unwrap();
        for (triangle_index, triangle) in body.indices().chunks_exact(3).enumerate() {
            let point = |i: u32| {
                record
                    .world
                    .transform_point3(Vec3::from(body.positions()[i as usize]))
                    .as_dvec3()
            };
            let (a, b, c) = (point(triangle[0]), point(triangle[1]), point(triangle[2]));
            let (ab, ac) = (b - a, c - a);
            let p = ray.dir.cross(ac);
            let det = ab.dot(p);
            if det == 0.0 {
                continue;
            }
            let offset = ray.origin - a;
            let u = offset.dot(p) / det;
            let q = offset.cross(ab);
            let v = ray.dir.dot(q) / det;
            let distance = ac.dot(q) / det;
            if !(0.0..=1.0).contains(&u) || v < 0.0 || u + v > 1.0 || distance < 0.0 {
                continue;
            }
            let projected = camera
                .project_world_to_screen(
                    ray.origin + ray.dir * distance,
                    ViewportRect::try_new(320.0, 320.0).unwrap(),
                )
                .unwrap();
            if !(0.0..=1.0).contains(&projected.z) {
                continue;
            }
            hits.push(Hit {
                id: record.instance_id,
                triangle: triangle.try_into().unwrap(),
                face: body.tri_local_face_ids()[triangle_index] as usize,
                distance,
            });
        }
    }
    hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    let is_transparent = |id| overrides.iter().any(|&(instance, _)| instance == id);
    let opaque_distance = hits
        .iter()
        .find(|h| !is_transparent(h.id))
        .map_or(f64::INFINITY, |h| h.distance);
    let mut source_scene = SceneStore::new();
    source_scene.load(scene.scene().unwrap().clone()).unwrap();
    hide_instances(
        &mut source_scene,
        &overrides.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
    );
    let mut renderer = super::edge_measurement::single_sample_renderer(backend, 320);
    let style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let baseline = renderer
        .render_rgba8(&source_scene, camera, &style)
        .unwrap();
    let background = renderer
        .render_rgba8(&SceneStore::new(), camera, &style)
        .unwrap();
    // Never reuse a generation number after swapping to the empty scene.
    source_scene.load(scene.scene().unwrap().clone()).unwrap();
    let mut layers = Vec::new();
    for hit in hits
        .iter()
        .filter(|h| is_transparent(h.id) && h.distance <= opaque_distance)
    {
        let record = scene.instance(hit.id).unwrap();
        let body = scene.body(record.body_def_id).unwrap();
        let mut desc = scene.scene().unwrap().clone();
        let mut triangle = body.desc().clone();
        triangle.indices = hit.triangle.to_vec();
        triangle.tri_local_face_ids = vec![0];
        triangle.face_step_ids = vec![body.face_step_ids()[hit.face]];
        desc.bodies[record.body_def_id.0 as usize] = BodyMeshData::try_new(triangle).unwrap();
        desc.audit.summary.published_faces =
            desc.bodies.iter().map(|b| b.face_count() as u32).sum();
        source_scene.load(desc).unwrap();
        source_scene
            .edit_visibility(|v| {
                v.set_selection(&[hit.id]).unwrap();
                v.isolate_hide();
            })
            .unwrap();
        let image = renderer
            .render_rgba8(&source_scene, camera, &style)
            .unwrap();
        let rgb = &image.pixels[pixel * 4..pixel * 4 + 3];
        // A shared triangle boundary follows GPU top-left coverage, rather
        // than counting both CPU ray hits as two transparent fragments.
        if rgb == &background.pixels[pixel * 4..pixel * 4 + 3] {
            continue;
        }
        let alpha = overrides.iter().find(|&&(id, _)| id == hit.id).unwrap().1;
        println!(
            "OIT_CPU_LAYER pixel({x},{y}) instance={:?} face={} distance={:.9} opaque_rgb={rgb:?} alpha={alpha}",
            hit.id, hit.face, hit.distance
        );
        layers.push(([rgb[0], rgb[1], rgb[2]], alpha));
    }
    let decode = |v| {
        f64::from(bc_viewport_types::theme::srgb_to_linear(
            f32::from(v) / 255.0,
        ))
    };
    let mut composite: [f64; 3] = std::array::from_fn(|c| decode(baseline.pixels[pixel * 4 + c]));
    for &(rgb, alpha) in layers.iter().rev() {
        for c in 0..3 {
            composite[c] =
                decode(rgb[c]) * f64::from(alpha) + composite[c] * (1.0 - f64::from(alpha));
        }
    }
    let expected: [u8; 3] = composite.map(|v| {
        let display = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (display * 255.0).round() as u8
    });
    let a = &images[0].pixels[pixel * 4..pixel * 4 + 3];
    let b = &images[1].pixels[pixel * 4..pixel * 4 + 3];
    let error = |rgb: &[u8]| {
        rgb.iter()
            .zip(expected)
            .map(|(&v, e)| f64::from(v.abs_diff(e)))
            .sum::<f64>()
            / 3.0
    };
    let (ea, eb) = (error(a), error(b));
    println!(
        "OIT_CPU_REFERENCE pixel({x},{y}) pixel-centre ordered-linear-over actual opaque-layer RGB8/alpha; layers={} base={:?} reference={expected:?} A={a:?} B={b:?} A_MAE={ea:.6} B_MAE={eb:.6} closer={}; 4x sample-coverage differences are not modelled by this1x reference",
        layers.len(),
        &baseline.pixels[pixel * 4..pixel * 4 + 3],
        if ea < eb {
            "TierA"
        } else if eb < ea {
            "TierB"
        } else {
            "equal"
        }
    );
}

#[test]
fn headless_oit_fully_occluded_instance_is_unchanged() {
    use bc_viewport_core::{camera::CameraBasis, scene::ImportAudit};
    use bc_viewport_fixtures::mesh_builder::MeshBuilder;
    use bc_viewport_types::BodyDefId;
    use glam::{DVec3, Mat4, Vec3};

    let backend = GpuBackendAdapter::new().unwrap();
    let mut desc = spindle_unit_a_rev_c().scene;
    let mut builder = MeshBuilder::new();
    builder.add_box([0.0; 3], [100.0; 3]);
    desc.bodies = vec![builder.finish(BodyDefId(0), 100_000, None)];
    desc.ebom.instances.truncate(2);
    for (record, z) in desc.ebom.instances.iter_mut().zip([75.0, -75.0]) {
        record.body_def_id = BodyDefId(0);
        record.world = Mat4::from_translation(Vec3::new(0.0, 0.0, z));
        record.is_mirrored = false;
    }
    desc.audit = ImportAudit::complete(1, 6);
    let mut scene = SceneStore::new();
    scene.load(desc).unwrap();
    let mut camera = CameraCore::default();
    camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
    camera.set_ortho_height(200.0).unwrap();
    camera
        .set_scene_bounds(&scene.world_aabb(RevisionView::New))
        .unwrap();
    // Identical XY footprints, disjoint Z ranges: the front box analytically
    // covers the entire rear box (including the same MSAA sample positions).
    let style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    for samples in [1, 4] {
        let mut renderer = if samples == 1 {
            super::edge_measurement::single_sample_renderer(&backend, 320)
        } else {
            HeadlessRenderer::new(&backend, 320, 320).unwrap()
        };
        hide_instances(&mut scene, &[InstanceId(2)]);
        let baseline = renderer.render_rgba8(&scene, &camera, &style).unwrap();
        restore_instances(&mut scene);
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
            let image = renderer
                .render_rgba8(
                    &scene,
                    &camera,
                    &FrameStyle {
                        oit_mode: mode,
                        instance_alpha: vec![(InstanceId(2), 0.5)],
                        ..style.clone()
                    },
                )
                .unwrap();
            assert_eq!(
                image, baseline,
                "{samples}x {mode:?}: fully occluded transparent box changed pixels"
            );
            assert_eq!(count(&renderer.last_stats().transparent_batches), 1);
            println!("OIT_OCCLUDED {samples}x {mode:?}: all320x320 RGBA pixels byte-identical");
        }
    }
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

#[test]
fn headless_oit_tiers_routing_lazy_resources_and_resize() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    // Four coaxial, overlapping Spindle components (front bearing rings).
    let overrides: Vec<_> = ["Front_Cover", "Shaft", "Outer_Ring", "Inner_Ring"]
        .into_iter()
        .zip([0.3, 0.4, 0.5, 0.6])
        .map(|(name, alpha)| {
            let node = scene.nodes().iter().find(|n| n.name == name).unwrap();
            let id = scene.subtree_instances(node.node_id)[0];
            println!(
                "Headless OIT override {name} node={:?} instance={id:?} alpha={alpha}",
                node.node_id
            );
            (id, alpha)
        })
        .collect();
    let mut camera = CameraCore::default();
    camera
        .fit_aabb(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(320.0, 320.0).unwrap(),
            1.0,
        )
        .unwrap();
    let opaque_style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let ids: Vec<_> = overrides.iter().map(|&(id, _)| id).collect();
    println!(
        "Headless viewport=320x320 camera projection={:?} center={:?} eye={:?} height={} fov={} right={:?} up={:?} back={:?} clip={:?}",
        camera.projection(),
        camera.center(),
        camera.eye(),
        camera.ortho_height(),
        camera.fov_y_deg(),
        camera.basis().right(),
        camera.basis().up(),
        camera.basis().back(),
        camera.clip_range()
    );
    let mask = silhouette(&backend, &scene, &camera, &ids, &opaque_style);
    println!(
        "Headless old peak(182,174) class={} inside_union={} mask=marked-opaque-shown-vs-hidden-with-real-occluders1x-union4x eroded2px",
        mask.class(174 * 320 + 182),
        mask.union[174 * 320 + 182]
    );
    let mut tier_errors = Vec::new();
    for samples in [1, 4] {
        let mut renderer = if samples == 1 {
            super::edge_measurement::single_sample_renderer(&backend, 320)
        } else {
            HeadlessRenderer::new(&backend, 320, 320).unwrap()
        };
        let opaque = renderer
            .render_rgba8(&scene, &camera, &opaque_style)
            .unwrap();
        assert!(renderer.core.oit_renderer.is_none());
        assert!(
            !renderer
                .core
                .depth_view
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        );
        assert_eq!(renderer.last_stats().oit_tier, None);
        assert_eq!(
            renderer.last_stats().oit_passes + renderer.last_stats().oit_draws,
            0
        );
        let mut images = Vec::new();
        hide_instances(&mut scene, &ids);
        let without_transparency = renderer
            .render_rgba8(&scene, &camera, &opaque_style)
            .unwrap();
        restore_instances(&mut scene);
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB, OitMode::Auto] {
            let image = renderer
                .render_rgba8(
                    &scene,
                    &camera,
                    &FrameStyle {
                        instance_alpha: overrides.clone(),
                        oit_mode: mode,
                        ..opaque_style.clone()
                    },
                )
                .unwrap();
            let stats = renderer.last_stats();
            let tier = if mode == OitMode::WboitTierB {
                OitTier::WboitB
            } else {
                OitTier::ExactA
            };
            assert_eq!(stats.oit_tier, Some(tier));
            let resolve = usize::from(samples == 4 && tier == OitTier::ExactA);
            assert_eq!(stats.oit_passes, 2 + resolve);
            assert_eq!(stats.oit_draws, 5 + resolve);
            assert_eq!(stats.instances_drawn, 56);
            let gpu = renderer.core.scene.as_ref().unwrap();
            assert_eq!(count(&gpu.batches.transparent), 4);
            assert_eq!(gpu.batches.transparent.len(), 4);
            assert_eq!(
                count(&gpu.batches.opaque_closed) + count(&gpu.batches.opaque_open),
                52
            );
            assert_eq!(stats.transparent_batches, gpu.batches.transparent);
            assert_ne!(image, opaque, "transparency must change visible pixels");
            for (i, (a, b)) in image
                .pixels
                .chunks_exact(4)
                .zip(without_transparency.pixels.chunks_exact(4))
                .enumerate()
            {
                if !mask.union[i] {
                    assert_eq!(
                        a,
                        b,
                        "{samples}x {mode:?} changed outside silhouette at({},{})",
                        i % 320,
                        i / 320
                    );
                }
            }
            let luminance_delta = (mean_luminance(&image, &mask.interior)
                - mean_luminance(&without_transparency, &mask.interior))
            .abs();
            assert!(luminance_delta > 0.0);
            println!(
                "Headless {samples}x {mode:?} outside byte-identical; interior mean-luminance delta={luminance_delta:.9}"
            );
            assert!(
                image
                    .pixels
                    .chunks_exact(4)
                    .all(|p| p[..3].iter().all(|&v| v > 0) && p[3] == 255),
                "black/nonfinite-to-zero or alpha artefact"
            );
            assert!(
                renderer
                    .core
                    .depth_view
                    .texture()
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            );
            println!(
                "Headless {samples}x {mode:?}: 52 opaque +4 transparent; passes={} draws={} tier={tier:?}",
                stats.oit_passes, stats.oit_draws
            );
            images.push(image);
        }
        let interior = errors(&images[0], &images[1], &mask.interior);
        let all = errors(&images[0], &images[1], &vec![true; mask.union.len()]);
        let mut pairs = Vec::new();
        for (a, b, name) in [(0, 1, "A/B"), (0, 2, "A/Auto"), (1, 2, "B/Auto")] {
            let inside = errors(&images[a], &images[b], &mask.interior);
            let edge = errors(&images[a], &images[b], &mask.band);
            pairs.push(format!(
                "{name}:interior={}/{:.6},edge={}/{:.6}",
                inside.max, inside.mean, edge.max, edge.mean
            ));
        }
        println!(
            "OIT_SPATIAL {samples}x viewport320x320 {} interior_n={} edge_n={} peak=({},{}) class={} old_peak_class={} means=RGB_MAE_in_8bit_units",
            pairs.join(" "),
            interior.count,
            mask.band.iter().filter(|&&v| v).count(),
            all.peak % 320,
            all.peak / 320,
            mask.class(all.peak),
            mask.class(174 * 320 + 182)
        );
        println!(
            "OIT interior peak {samples}x=({},{}) max={} mean={:.6}",
            interior.peak % 320,
            interior.peak / 320,
            interior.max,
            interior.mean
        );
        if interior.max > 40 {
            cpu_reference_pixel(
                &backend,
                &scene,
                &camera,
                &overrides,
                interior.peak,
                &images,
            );
        }
        tier_errors.push((samples, interior.max));
        assert_eq!(
            images[0], images[2],
            "Auto must select the same deterministic TierA"
        );
        let counters = renderer
            .core
            .oit_renderer
            .as_ref()
            .unwrap()
            .tier_a_counters()
            .unwrap()
            .clone();
        let opaque_again = renderer
            .render_rgba8(&scene, &camera, &opaque_style)
            .unwrap();
        assert_eq!(opaque, opaque_again);
        assert_eq!(renderer.last_stats().oit_tier, None);
        assert_eq!(
            renderer.last_stats().oit_passes + renderer.last_stats().oit_draws,
            0
        );
        assert_eq!(
            renderer
                .core
                .oit_renderer
                .as_ref()
                .unwrap()
                .tier_a_counters()
                .unwrap(),
            &counters,
            "opaque frame must not recreate OIT"
        );
        // Wireframe has no faces, including transparent surfaces, and needs no OIT.
        renderer
            .render_frame(
                &scene,
                &camera,
                &FrameStyle {
                    instance_alpha: overrides.clone(),
                    display_mode: DisplayMode::Wireframe,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(renderer.last_stats().oit_tier, None);
        assert_eq!(renderer.last_stats().oit_draws, 0);
        // Two ring bodies retain opaque instances AND transparent instances:
        // 16 opaque body batches +4 transparent body batches, not18 draws.
        assert_eq!(renderer.last_stats().edge_draws, 20);
        assert_eq!(renderer.last_stats().instances_drawn, 56);
        assert_eq!(renderer.last_stats().opaque_draws, 0);
        if samples == 4 {
            renderer.resize(352, 256).unwrap();
            assert_eq!(
                renderer.core.oit_extent,
                [320, 320],
                "OIT resize must remain lazy"
            );
            renderer
                .render_frame(&scene, &camera, &opaque_style)
                .unwrap();
            assert_eq!(renderer.core.oit_extent, [320, 320]);
            assert_eq!(renderer.last_stats().oit_passes, 0);
            assert!(
                !renderer
                    .core
                    .depth_view
                    .texture()
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            );
            renderer
                .render_frame(
                    &scene,
                    &camera,
                    &FrameStyle {
                        instance_alpha: overrides.clone(),
                        ..opaque_style.clone()
                    },
                )
                .unwrap();
            assert_eq!(renderer.core.oit_extent, [352, 256]);
            assert_eq!(renderer.last_stats().oit_tier, Some(OitTier::ExactA));
            assert_ne!(
                renderer
                    .core
                    .oit_renderer
                    .as_ref()
                    .unwrap()
                    .tier_a_counters()
                    .unwrap(),
                &counters
            );
            println!("Headless lazy resize320x320->352x256: opaque0 OIT passes, next transparent3");
        }
    }
    assert_eq!(
        backend.validation.errors(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    assert_eq!(
        backend.validation.warnings(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    println!("Headless OIT integration: validation0errors/0warnings");
    // TierA collects at pixel centres, then tests original depth per sample
    // during MSAA compositing; TierB accumulates per sample. Their silhouette
    // bands need not agree.
    // Keep the requested interior bound enforced after independent lifecycle checks.
    assert!(
        tier_errors.iter().all(|&(_, error)| error <= 40),
        "TierB eroded-interior error bound40/255: {tier_errors:?}"
    );
}
