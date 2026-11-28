// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Integration smoke through public GPU extension seams; the mocks carry no product logic.
use crate::*;
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    scene::{RevisionView, SceneStore},
};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{ClipPlaneUniform, DisplayMode, RevisionBlendUniform};
use std::{cell::RefCell, collections::BTreeSet, rc::Rc};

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

struct MockCap {
    order: Rc<RefCell<Vec<&'static str>>>,
    closed: BTreeSet<bc_viewport_types::BodyDefId>,
    open: bc_viewport_types::BodyDefId,
}
impl StencilCapHook for MockCap {
    fn render(&mut self, _: &mut wgpu::RenderPass<'_>, context: &StencilCapContext<'_>) {
        assert!(context.instance_buffer.size() > 0);
        let batches = context
            .opaque_closed
            .iter()
            .chain(context.section_excluded_closed);
        let mut count = 0;
        for batch in batches {
            assert!(self.closed.contains(&batch.body_def_id));
            assert_ne!(
                batch.body_def_id, self.open,
                "Belt_Guard must never reach cap draw ranges"
            );
            assert!(batch.instances.start < batch.instances.end);
            count += 1;
        }
        assert!(count > 0);
        self.order.borrow_mut().push("pass3-cap");
    }
}

/// A shader-input witness, not revision blending: writes the four reserved
/// values to RGBA as diagnostic channels, using the REAL shared bind group.
struct MockOverlay {
    order: Rc<RefCell<Vec<&'static str>>>,
    backend: GpuBackendAdapter,
    target: RenderTargetReport,
    pipeline: Option<wgpu::RenderPipeline>,
}
impl OverlayPass for MockOverlay {
    fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, bindings: &FrameBindings) {
        self.order.borrow_mut().push("pass4-overlay");
        let pipeline = self.pipeline.get_or_insert_with(|| {
            let source = format!(
                "{}\n{}",
                crate::shaders::SHARED_WGSL,
                r#"
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4(revision.old_alpha, revision.new_alpha,
                f32(revision.dim_unchanged), f32(revision.overlay_mode));
}"#
            );
            let device = &self.backend.device;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-only revision uniform witness"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mock overlay real group0"),
                bind_group_layouts: &[Some(&bindings.layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mock overlay"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.target.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.target.sample_count,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.target.color_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[test]
fn hooks_real_pass_order_closed_guard_and_revision_shader_input() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (scene, camera) = fixture(160, 90);
    let open = scene
        .nodes()
        .iter()
        .find(|n| n.name == "Belt_Guard")
        .unwrap();
    let open_instance = scene.subtree_instances(open.node_id)[0];
    let open_body = scene.instance(open_instance).unwrap().body_def_id;
    assert!(!scene.body(open_body).unwrap().is_closed_solid());
    let order = Rc::new(RefCell::new(Vec::new()));
    let mut renderer = HeadlessRenderer::new(&backend, 160, 90).unwrap();
    renderer.set_stencil_cap_hook(Box::new(MockCap {
        order: order.clone(),
        open: open_body,
        closed: scene
            .bodies()
            .iter()
            .filter(|b| b.is_closed_solid())
            .map(|b| b.body_def_id())
            .collect(),
    }));
    renderer.set_overlay_pass(Box::new(MockOverlay {
        order: order.clone(),
        backend: backend.clone(),
        target: renderer.target_report(),
        pipeline: None,
    }));
    for (blend, expected) in [
        (
            RevisionBlendUniform {
                old_alpha: 0.0,
                new_alpha: 1.0,
                dim_unchanged: 1,
                overlay_mode: 1,
            },
            [0, 255, 255, 255],
        ),
        (
            RevisionBlendUniform {
                old_alpha: 1.0,
                new_alpha: 0.0,
                dim_unchanged: 0,
                overlay_mode: 1,
            },
            [255, 0, 0, 255],
        ),
    ] {
        order.borrow_mut().clear();
        let image = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    revision_blend: blend,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(&*order.borrow(), &["pass3-cap", "pass4-overlay"]);
        assert!(image.pixels.chunks_exact(4).all(|pixel| pixel == expected));
    }
    assert_eq!(
        backend.validation.errors(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    println!(
        "real hooks: order=Pass3->Pass4 2/2; revision witness exact=28800/28800 pixels; open-shell cap ranges=0"
    );
}

#[test]
fn three_clip_planes_and_section_exclusion_render_and_report() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (mut scene, camera) = fixture(320, 180);
    let mut capture = OffscreenCaptureService::new(&backend);
    let style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let baseline = capture.capture(&scene, &camera, &style, 320, 180).unwrap();
    assert!(baseline.report_ids.pixels.iter().any(|p| p[0] != 0));
    for index in 0..3 {
        let mut clip = ClipPlaneUniform {
            planes: [[0.0, 0.0, 1.0, -1e6]; 3],
            active_count: 3,
            _pad: [0; 3],
        };
        clip.planes[index] = [1.0, 0.0, 0.0, 1e6];
        let clipped_style = FrameStyle {
            clip,
            ..style.clone()
        };
        let clipped = capture
            .capture(&scene, &camera, &clipped_style, 320, 180)
            .unwrap();
        assert!(clipped.report_ids.pixels.iter().all(|p| *p == [0, 0]));
        assert_ne!(clipped.color, baseline.color);
        let ids: Vec<_> = scene.instances().iter().map(|i| i.instance_id).collect();
        scene
            .edit_visibility(|v| v.set_section_exclude(&ids, true))
            .unwrap()
            .unwrap();
        let excluded = capture
            .capture(&scene, &camera, &clipped_style, 320, 180)
            .unwrap();
        assert_eq!(
            excluded, baseline,
            "section exclusions ignore plane {index}"
        );
        scene
            .edit_visibility(|v| v.set_section_exclude(&ids, false))
            .unwrap()
            .unwrap();
    }
    println!(
        "clip slots reject=3/3; SECTION_EXCLUDE restores exact color+IDs=3/3; pixels/frame=57600"
    );
}

#[test]
fn all_hooks_off_matches_existing_golden() {
    let backend = GpuBackendAdapter::new().unwrap();
    let (scene, camera) = fixture(1280, 720);
    let style = FrameStyle {
        display_mode: DisplayMode::Shaded,
        ..Default::default()
    };
    let mut plain = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    let baseline = plain.render_rgba8(&scene, &camera, &style).unwrap();
    let expected = crate::golden_baseline::W2_HASHES[0].2;
    assert_eq!(
        crate::golden_baseline::rgba_fnv64(&baseline.pixels),
        expected
    );
    struct NeutralCap(Rc<RefCell<Vec<&'static str>>>);
    impl StencilCapHook for NeutralCap {
        fn render(&mut self, _: &mut wgpu::RenderPass<'_>, _: &StencilCapContext<'_>) {
            self.0.borrow_mut().push("cap");
        }
    }
    struct NeutralOverlay(Rc<RefCell<Vec<&'static str>>>);
    impl OverlayPass for NeutralOverlay {
        fn render(&mut self, _: &mut wgpu::RenderPass<'_>, _: &FrameBindings) {
            self.0.borrow_mut().push("overlay");
        }
    }
    struct NeutralOit(Rc<RefCell<Vec<&'static str>>>);
    impl OitPass for NeutralOit {
        fn record(&mut self, _: &mut wgpu::CommandEncoder, _: &OitPassContext<'_>) {
            self.0.borrow_mut().push("oit");
        }
    }
    let order = Rc::new(RefCell::new(Vec::new()));
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    renderer.set_stencil_cap_hook(Box::new(NeutralCap(order.clone())));
    renderer.set_overlay_pass(Box::new(NeutralOverlay(order.clone())));
    renderer.set_oit_pass(Some(Box::new(NeutralOit(order.clone()))));
    let image = renderer.render_rgba8(&scene, &camera, &style).unwrap();
    // A custom OIT override replaces the built-in OIT even on an opaque frame
    // (Pass 4b), so all three seams run, in the documented order.
    assert_eq!(&*order.borrow(), &["cap", "oit", "overlay"]);
    let differing = baseline
        .pixels
        .chunks_exact(4)
        .zip(image.pixels.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differing, 0, "installed neutral hook changed pixels");
    assert_eq!(image, baseline);
    assert_eq!(crate::golden_baseline::rgba_fnv64(&image.pixels), expected);
    println!(
        "neutral installed hooks exact=921600/921600 pixels; independent baseline RGBA FNV={expected:016x}"
    );
}
