// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::{
    camera::CameraBasis,
    scene::{BodyMeshData, ImportAudit, RevisionView},
};
use bc_viewport_fixtures::{mesh_builder::MeshBuilder, spindle_unit_a_rev_c};
use bc_viewport_types::{BodyDefId, ThemePalette, theme::srgb_to_linear};
use glam::{DVec3, Mat4, Vec3};
use std::{cell::RefCell, collections::BTreeSet, rc::Rc};

#[test]
fn spindle_isolate_ghost_split_and_modes() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let mut selected = BTreeSet::new();
    for name in ["Front_Cover", "Shaft_Assy", "Bearing_Front", "Bearing_Rear"] {
        let node = scene.nodes().iter().find(|node| node.name == name).unwrap();
        let ids = scene.subtree_instances(node.node_id);
        println!(
            "Ghost selected {name} node={:?} instances={}",
            node.node_id,
            ids.len()
        );
        selected.extend(ids);
    }
    let selected: Vec<_> = selected.into_iter().collect();
    scene
        .edit_visibility(|v| {
            v.set_selection(&selected).unwrap();
            assert!(v.isolate_ghost());
        })
        .unwrap();
    let partition = scene.visibility().partition_batches();
    let solids: usize = partition
        .opaque_closed
        .iter()
        .chain(&partition.opaque_open)
        .map(|b| b.instances.len())
        .sum();
    let ghosts: usize = partition.ghost.iter().map(|b| b.instances.len()).sum();
    assert_eq!(solids, selected.len());
    assert_eq!(solids + ghosts, 56);
    println!("Ghost actual split: {solids} solids + {ghosts} ghosts (expected 27/29)");
    let mut camera = CameraCore::default();
    camera
        .fit_aabb(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(640.0, 360.0).unwrap(),
            1.0,
        )
        .unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, 640, 360).unwrap();
    let ghost_id = partition.ghost[0].instances[0];
    for mode in [
        DisplayMode::ShadedWithEdges,
        DisplayMode::Shaded,
        DisplayMode::Wireframe,
    ] {
        renderer
            .render_frame(
                &scene,
                &camera,
                &FrameStyle {
                    display_mode: mode,
                    instance_alpha: vec![(ghost_id, 0.3)],
                    ..Default::default()
                },
            )
            .unwrap();
        let stats = renderer.last_stats();
        assert_eq!(stats.instances_drawn, 56);
        assert!(
            stats.transparent_batches.is_empty(),
            "ghost ignores alpha override"
        );
        match mode {
            DisplayMode::Shaded => {
                assert_eq!(stats.edge_draws, 0);
                assert_eq!(stats.ghost_draws, partition.ghost.len());
            }
            DisplayMode::Wireframe => {
                assert_eq!(stats.opaque_draws + stats.section_draws, 0);
                assert_eq!(stats.ghost_draws, partition.ghost.len());
            }
            DisplayMode::ShadedWithEdges => {
                assert_eq!(stats.ghost_draws, partition.ghost.len() * 2)
            }
        }
        println!("Ghost {mode:?}: {stats:?}");
    }
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

fn one_surface_scene() -> SceneStore {
    let mut desc = spindle_unit_a_rev_c().scene;
    let mut builder = MeshBuilder::new();
    builder.add_box([0.0; 3], [100.0; 3]);
    let mut mesh = builder.finish(BodyDefId(0), 100_000, None).desc().clone();
    mesh.is_closed_solid = false;
    mesh.indices.truncate(6);
    mesh.tri_local_face_ids = vec![0, 0];
    mesh.face_step_ids.truncate(1);
    // Exactly one wire avoids accumulating coincident front/back box edges.
    mesh.edge_segments = vec![[[50.0, 50.0, -50.0], [50.0, 50.0, 50.0]]];
    mesh.edge_groups.truncate(1);
    mesh.edge_groups[0].seg_start = 0;
    mesh.edge_groups[0].seg_count = 1;
    desc.bodies = vec![BodyMeshData::try_new(mesh).unwrap()];
    desc.ebom.instances.truncate(2);
    for record in &mut desc.ebom.instances {
        record.body_def_id = BodyDefId(0);
        record.world = Mat4::IDENTITY;
        record.is_mirrored = false;
        desc.ebom.nodes[record.node_id.0 as usize - 1].kind =
            bc_viewport_types::NodeKind::OpenSheet;
    }
    desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 1000.0, 0.0));
    desc.audit = ImportAudit::complete(1, 1);
    let mut scene = SceneStore::new();
    scene.load(desc).unwrap();
    scene
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn pixel(image: &RgbaImage, x: u32, y: u32) -> &[u8] {
    let offset = ((y * image.width + x) * 4) as usize;
    &image.pixels[offset..offset + 4]
}

#[test]
fn ghost_surface_and_wire_use_p8_alpha() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = one_surface_scene();
    let mut camera = CameraCore::default();
    camera.set_basis(CameraBasis::from_back_up(DVec3::X, DVec3::Z).unwrap());
    camera.set_ortho_height(200.0).unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, 200, 200).unwrap();
    let shaded = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let background = renderer
        .render_rgba8(&SceneStore::new(), &camera, &shaded)
        .unwrap();
    let opaque = renderer.render_rgba8(&scene, &camera, &shaded).unwrap();
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_ghost();
        })
        .unwrap();
    let ghost = renderer.render_rgba8(&scene, &camera, &shaded).unwrap();
    for channel in 0..3 {
        let bg = srgb_to_linear(f32::from(pixel(&background, 103, 107)[channel]) / 255.0);
        let face = srgb_to_linear(f32::from(pixel(&opaque, 103, 107)[channel]) / 255.0);
        let expected = (linear_to_srgb(face * 0.10 + bg * 0.90) * 255.0).round() as u8;
        assert!(
            pixel(&ghost, 103, 107)[channel].abs_diff(expected) <= 1,
            "surface channel{channel}: actual{} expected{expected}",
            pixel(&ghost, 103, 107)[channel]
        );
    }
    assert_eq!(renderer.last_stats().edge_draws, 0);
    let wire = renderer
        .render_rgba8(
            &scene,
            &camera,
            &FrameStyle {
                display_mode: DisplayMode::Wireframe,
                ..Default::default()
            },
        )
        .unwrap();
    let point = camera
        .project_world_to_screen(
            DVec3::new(50.0, 50.0, 0.0),
            ViewportRect::try_new(200.0, 200.0).unwrap(),
        )
        .unwrap();
    let (x, y) = (point.x as u32, point.y as u32);
    for channel in 0..3 {
        let bg = srgb_to_linear(f32::from(pixel(&background, x, y)[channel]) / 255.0);
        let source = srgb_to_linear(ThemePalette::DARK.ghost_wire_rgb[channel]);
        let expected = (linear_to_srgb(source * 0.20 + bg * 0.80) * 255.0).round() as u8;
        assert!(
            pixel(&wire, x, y)[channel].abs_diff(expected) <= 1,
            "wire channel{channel}: actual{} expected{expected}",
            pixel(&wire, x, y)[channel]
        );
    }
    // No edge is drawn at the plane interior in wireframe.
    assert_eq!(pixel(&wire, 103, 107), pixel(&background, 103, 107));
    println!(
        "ghost surface 0.10 / wire 0.20 pixel checks within1/255; no ghost edges in Shaded, no faces in Wireframe"
    );
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

struct RecordingCap {
    order: Rc<RefCell<Vec<&'static str>>>,
    closed: BTreeSet<BodyDefId>,
}
impl StencilCapHook for RecordingCap {
    fn render(&mut self, _: &mut wgpu::RenderPass<'_>, context: &StencilCapContext<'_>) {
        self.order.borrow_mut().push("cap");
        assert_eq!(
            context.opaque_closed.len() + context.section_excluded_closed.len(),
            17
        );
        for batch in context
            .opaque_closed
            .iter()
            .chain(context.section_excluded_closed)
        {
            assert!(
                self.closed.contains(&batch.body_def_id),
                "open shell entered cap hook"
            );
        }
    }
}
struct RecordingOit(Rc<RefCell<Vec<&'static str>>>);
impl OitPass for RecordingOit {
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, context: &OitPassContext<'_>) {
        self.0.borrow_mut().push("oit");
        assert_eq!(context.sample_count, 4);
        assert_eq!(context.scene.batches.transparent.len(), 1);
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test OIT integration preserved depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: context.color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(crate::oit::load_store_depth(context.depth)),
            ..Default::default()
        });
    }
}
struct RecordingOverlay(Rc<RefCell<Vec<&'static str>>>);
impl OverlayPass for RecordingOverlay {
    fn render(&mut self, _: &mut wgpu::RenderPass<'_>, _: &FrameBindings) {
        self.0.borrow_mut().push("overlay");
    }
}

#[test]
fn closed_only_hook_and_separate_oit_slot_render_frame_without_readback() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    scene
        .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], true))
        .unwrap()
        .unwrap();
    let closed = scene
        .bodies()
        .iter()
        .filter(|b| b.is_closed_solid())
        .map(|b| b.body_def_id())
        .collect();
    let order = Rc::new(RefCell::new(Vec::new()));
    let mut renderer = HeadlessRenderer::new(&backend, 320, 240).unwrap();
    renderer.set_stencil_cap_hook(Box::new(RecordingCap {
        order: order.clone(),
        closed,
    }));
    renderer.set_oit_pass(Some(Box::new(RecordingOit(order.clone()))));
    renderer.set_overlay_pass(Box::new(RecordingOverlay(order.clone())));
    // Use an open instance for transparency, leaving all 17 closed batches.
    let id = scene
        .instances()
        .iter()
        .find(|i| !scene.body(i.body_def_id).unwrap().is_closed_solid())
        .unwrap()
        .instance_id;
    let sentinel = vec![0x6du8; renderer.readback.size() as usize];
    backend.queue.write_buffer(&renderer.readback, 0, &sentinel);
    renderer
        .render_frame(
            &scene,
            &CameraCore::default(),
            &FrameStyle {
                instance_alpha: vec![(id, 0.5)],
                clip: ClipPlaneUniform {
                    planes: [[1.0, 0.0, 0.0, 0.0]; 3],
                    active_count: 1,
                    _pad: [0; 3],
                },
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(&*order.borrow(), &["cap", "oit", "overlay"]);
    assert_eq!(renderer.last_stats().transparent_batches.len(), 1);
    // The transparent open instance now contributes its post-OIT outline.
    assert_eq!(renderer.last_stats().instances_drawn, 56);
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    renderer
        .readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap();
        });
    backend
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    receive.recv().unwrap().unwrap();
    let mapped = renderer.readback.slice(..).get_mapped_range().unwrap();
    assert_eq!(
        &*mapped,
        sentinel.as_slice(),
        "render_frame touched readback"
    );
    drop(mapped);
    renderer.readback.unmap();
    println!(
        "Pass3 closed-only17 (Belt_Guard excluded); separate OIT/preserved depth -> overlay; render_frame leaves readback untouched"
    );
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
}

#[test]
fn vulkan_validation_clean_over_oit_paths() {
    let Some(log_path) = std::env::var_os("VK_KHRONOS_VALIDATION_LOG_FILENAME") else {
        // This regression specifically asserts the external layer's output;
        // ordinary suites still exercise all functional OIT paths separately.
        return;
    };
    // One Vulkan instance owns the whole log: multiple instance log writers
    // can truncate/interleave a shared layer file and hide an earlier hazard.
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let open = scene
        .instances()
        .iter()
        .find(|i| !scene.body(i.body_def_id).unwrap().is_closed_solid())
        .unwrap()
        .instance_id;
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(scene.revision_view()),
            ViewportRect::try_new(320.0, 320.0).unwrap(),
        )
        .unwrap();
    let opaque = FrameStyle::default();
    let transparent = |mode| FrameStyle {
        oit_mode: mode,
        instance_alpha: vec![(open, 0.5)],
        ..opaque.clone()
    };
    for samples in [1, 4] {
        let mut renderer = if samples == 1 {
            super::edge_measurement::single_sample_renderer(&backend, 320)
        } else {
            HeadlessRenderer::new(&backend, 320, 320).unwrap()
        };
        assert_eq!(renderer.target_report().sample_count, samples);
        for mode in [
            Some(OitMode::ExactTierA),
            Some(OitMode::WboitTierB),
            Some(OitMode::ExactTierA),
            Some(OitMode::WboitTierB),
            Some(OitMode::ExactTierA),
            None,
            Some(OitMode::ExactTierA),
            None,
        ] {
            let style = mode.map_or_else(|| opaque.clone(), &transparent);
            renderer.render_frame(&scene, &camera, &style).unwrap();
            assert_eq!(
                renderer.last_stats().oit_tier,
                mode.map(|m| match m {
                    OitMode::ExactTierA => OitTier::ExactA,
                    OitMode::WboitTierB => OitTier::WboitB,
                    _ => unreachable!(),
                })
            );
        }
        renderer.resize(352, 256).unwrap();
        for mode in [
            OitMode::ExactTierA,
            OitMode::WboitTierB,
            OitMode::ExactTierA,
        ] {
            renderer
                .render_frame(&scene, &camera, &transparent(mode))
                .unwrap();
            assert!(renderer.last_stats().oit_draws > 0);
        }
        renderer.render_frame(&scene, &camera, &opaque).unwrap();
        println!("Khronos OIT paths: initial {samples}x, A/B/A, B/A, opaque transitions, resize");
    }
    let order = Rc::new(RefCell::new(Vec::new()));
    let mut renderer = HeadlessRenderer::new(&backend, 320, 320).unwrap();
    renderer.set_oit_pass(Some(Box::new(RecordingOit(order.clone()))));
    renderer
        .render_frame(&scene, &camera, &transparent(OitMode::ExactTierA))
        .unwrap();
    assert_eq!(&*order.borrow(), &["oit"]);
    renderer.set_oit_pass(None);
    renderer.render_frame(&scene, &camera, &opaque).unwrap();
    renderer
        .render_frame(&scene, &camera, &transparent(OitMode::ExactTierA))
        .unwrap();
    renderer.render_frame(&scene, &camera, &opaque).unwrap();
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
    crate::cross_backend_tests::assert_no_vulkan_sync_hazard(std::path::Path::new(&log_path));
}
