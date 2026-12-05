// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::scene::SceneStore;
use bc_viewport_types::{CameraUniform, ClipPlaneUniform, ThemeKind};
use bytemuck::Zeroable;
use wgpu::naga;

#[path = "oit_closed_tests.rs"]
mod closed;

#[test]
fn oit_tier_b_single_sample_resolve_needs_no_sample_shading() {
    let source = format!("{SHARED_WGSL}\n{FULLSCREEN}\n{}", tier_b_resolve_source(1));
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn oit_wgsl_vulkan_11_msl_and_hlsl() {
    {
        for source in [
            format!("{MESH}\n{STORAGE}\n{COLLECT}"),
            exact_resolve_source(1),
            exact_resolve_source(4),
            format!("{MESH}\n{ACCUM}"),
            format!("{FULLSCREEN}\n{}", tier_b_resolve_source(1)),
            format!("{FULLSCREEN}\n{}", tier_b_resolve_source(4)),
            format!("{FULLSCREEN}\n{DEPTH_RESOLVE}"),
        ] {
            let module = naga::front::wgsl::parse_str(&format!("{SHARED_WGSL}\n{source}"))
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::MULTISAMPLED_SHADING,
            )
            .validate(&module)
            .unwrap();
            let words = naga::back::spv::write_vec(
                &module,
                &info,
                &naga::back::spv::Options {
                    lang_version: (1, 3),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            assert_eq!(words[1], 0x0001_0300);
            let mut options = naga::back::msl::Options {
                lang_version: (2, 0),
                fake_missing_bindings: false,
                ..Default::default()
            };
            for entry in &module.entry_points {
                let mut resources = naga::back::msl::EntryPointResources::default();
                for (_, var) in module.global_variables.iter() {
                    if let Some(binding) = &var.binding {
                        let slot = (binding.group * 5 + binding.binding) as u8;
                        let is_image =
                            matches!(module.types[var.ty].inner, naga::TypeInner::Image { .. });
                        resources.resources.insert(
                            *binding,
                            naga::back::msl::BindTarget {
                                buffer: (!is_image).then_some(slot),
                                texture: is_image.then_some(slot),
                                ..Default::default()
                            },
                        );
                    }
                }
                // Runtime arrays require the Metal buffer-size resource.
                resources.sizes_buffer = Some(20);
                options
                    .per_entry_point_map
                    .insert(entry.name.clone(), resources);
            }
            let (text, translation) =
                naga::back::msl::write_string(&module, &info, &options, &Default::default())
                    .unwrap();
            assert!(!text.is_empty());
            for entry in translation.entry_point_names {
                entry.unwrap();
            }
            crate::shaders::assert_hlsl(&module, &info);
        }
    }
}

const W: u32 = 32;
const H: u32 = 24;
const BACK: [f32; 3] = [0.22, 0.29, 0.37];

fn decode(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn encode(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}
fn bytes(rgb: [f32; 3]) -> [u8; 4] {
    [
        (encode(rgb[0]) * 255.0).round() as u8,
        (encode(rgb[1]) * 255.0).round() as u8,
        (encode(rgb[2]) * 255.0).round() as u8,
        255,
    ]
}
fn shade(rgb: [f32; 3]) -> [f32; 3] {
    // Independent reference UI evaluation for front-facing +Z normal, identity view.
    let l1 = glam::Vec3::new(-0.5, 0.66, 0.58).normalize();
    let l2 = glam::Vec3::new(0.78, 0.05, 0.50).normalize();
    let d = 0.30 + 0.52 * l1.z + 0.20 * l2.z + 0.05;
    let spec = (l1 + glam::Vec3::Z).normalize().z.powf(46.0) * 0.20;
    rgb.map(|c| c * d + spec)
}
#[derive(Clone, Copy)]
struct Layer {
    rgb: [f32; 3],
    alpha: f32,
    z: f32,
}

fn layers(n: usize) -> Vec<Layer> {
    (0..n)
        .map(|i| Layer {
            rgb: [
                0.25 + (i % 3) as f32 * 0.2,
                0.32 + (i % 4) as f32 * 0.12,
                0.65 - (i % 5) as f32 * 0.09,
            ],
            alpha: [0.2, 0.35, 0.45, 0.55][i % 4],
            z: 0.15 + i as f32 * 0.065,
        })
        .collect()
}

fn reference(input: &[Layer], exact_a: bool) -> [u8; 4] {
    let mut layers: Vec<_> = input
        .iter()
        .map(|l| {
            let c = shade(l.rgb);
            let quant = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0;
            (
                l.z,
                if exact_a { c.map(quant) } else { c },
                if exact_a { quant(l.alpha) } else { l.alpha },
            )
        })
        .collect();
    layers.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut dst = BACK.map(decode);
    if exact_a && layers.len() > 8 {
        let mut sums = [0u64; 5];
        for (_, rgb, a) in &layers[8..] {
            let alpha = (a * 255.0).round() as u64;
            for c in 0..3 {
                sums[c] += (rgb[c] * 255.0).round() as u64 * alpha;
            }
            sums[3] += alpha;
            sums[4] += (-(1.0 - a).max(1.0 / 255.0).ln() * OPTICAL_DEPTH_SCALE).round() as u64;
        }
        if sums[3] > 0 {
            let a = 1.0 - (-(sums[4] as f32) / OPTICAL_DEPTH_SCALE).exp();
            for c in 0..3 {
                let rgb = sums[c] as f32 / (255.0 * sums[3] as f32);
                dst[c] = decode(rgb) * a + dst[c] * (1.0 - a);
            }
        }
        layers.truncate(8);
    }
    for (_, rgb, a) in layers.iter().rev() {
        for c in 0..3 {
            dst[c] = decode(rgb[c]) * a + dst[c] * (1.0 - a);
        }
    }
    bytes(dst)
}

fn instance(l: Layer) -> MeshInstance {
    let mut m = glam::Mat4::IDENTITY;
    m.w_axis.z = l.z;
    MeshInstance {
        model: m.to_cols_array_2d(),
        normal: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        step_rgb: l.rgb.map(decode),
        flags: 0,
        mirrored: 0,
        alpha: l.alpha,
        instance_id: 1,
        _pad: [0; 1],
    }
}
fn read(backend: &GpuBackendAdapter, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    backend
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    let out = mapped.to_vec();
    drop(mapped);
    buffer.unmap();
    out
}

struct Harness {
    gpu: GpuBackendAdapter,
    frame: FrameBindings,
    bodies: Vec<BodyBuffers>,
}
impl Harness {
    fn new() -> Self {
        let gpu = GpuBackendAdapter::new().expect("Gate 3.4 requires a hardware adapter");
        let frame = FrameBindings::new(&gpu.device);
        let mut camera = CameraUniform::zeroed();
        camera.view_proj = glam::Mat4::IDENTITY.to_cols_array_2d();
        camera.right_world = [1.0, 0.0, 0.0, 0.0];
        camera.up_world = [0.0, 1.0, 0.0, 0.0];
        camera.back_world = [0.0, 0.0, 1.0, 0.0];
        frame.update(
            &gpu.queue,
            &camera,
            ThemeKind::Dark,
            true,
            &ClipPlaneUniform::default(),
            [W, H],
        );
        // Reuse uploaded BodyBuffers so concurrent, renderer-owned edge fields
        // remain opaque to this test. Replace ONLY the frozen mesh buffers.
        let mut scene = SceneStore::new();
        scene
            .load(bc_viewport_fixtures::spindle_unit_a_rev_c().scene)
            .unwrap();
        let mut bodies = crate::GpuSceneBuffers::new(&gpu, &scene).unwrap().bodies;
        bodies.truncate(1);
        let vertices: Vec<_> = [
            [-0.75, -0.75, 0.0],
            [0.75, -0.75, 0.0],
            [0.75, 0.75, 0.0],
            [-0.75, 0.75, 0.0],
        ]
        .into_iter()
        .map(|position| MeshVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            local_face_id: 0,
        })
        .collect();
        bodies[0].vertices = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("OIT test quad"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        bodies[0].indices = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("OIT quad indices"),
                contents: bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3]),
                usage: wgpu::BufferUsages::INDEX,
            });
        bodies[0].index_count = 6;
        Self { gpu, frame, bodies }
    }
    fn config(&self, samples: u32) -> OitConfig {
        OitConfig {
            width: W,
            pool_budget_bytes: None,
            height: H,
            sample_count: samples,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            depth_format: if self.gpu.report.depth32_stencil8 {
                wgpu::TextureFormat::Depth32FloatStencil8
            } else {
                wgpu::TextureFormat::Depth24PlusStencil8
            },
        }
    }
    fn render(
        &self,
        oit: &mut OitRenderer,
        layers: &[Layer],
        occluder: Option<f32>,
    ) -> (Vec<u8>, [u32; 2]) {
        let config = oit.config;
        let device = &self.gpu.device;
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("OIT test readback texture"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = output.create_view(&Default::default());
        let msaa = (config.sample_count > 1)
            .then(|| texture(device, &config, config.color_format, config.sample_count));
        let depth = texture(device, &config, config.depth_format, config.sample_count);
        let values: Vec<_> = layers.iter().copied().map(instance).collect();
        let instances = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("OIT test instances"),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OIT pixels"),
            size: u64::from(H) * 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OIT stats"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            // Draw a real opaque backdrop (fullscreen shader), plus an optional
            // opaque quad using the unchanged shaded pipeline for depth.
            let source = format!(
                "{FULLSCREEN}\n@fragment fn fs_main() -> @location(0) vec4<f32> {{ return vec4(srgb_to_linear(vec3(0.22,0.29,0.37)),1.0); }}"
            );
            let backdrop = pipeline(
                &self.gpu,
                &self.frame,
                &config,
                None,
                &source,
                false,
                &[target(config.color_format, None)],
                DepthMode::Test,
            );
            let colors = [attachment(
                msaa.as_ref().unwrap_or(&out_view),
                msaa.as_ref().map(|_| &out_view),
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            )];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("OIT opaque backdrop"),
                color_attachments: &colors,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                ..Default::default()
            });
            pass.set_pipeline(&backdrop);
            pass.set_bind_group(0, &self.frame.group, &[]);
            pass.draw(0..3, 0..1);
        }
        if let Some(z) = occluder {
            let opaque = crate::shaders::ShadedPipelines::new(
                &self.gpu,
                &self.frame,
                config.depth_format,
                config.sample_count,
            )
            .unwrap();
            let inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("opaque occluder"),
                contents: bytemuck::bytes_of(&instance(Layer {
                    rgb: BACK,
                    alpha: 1.0,
                    z,
                })),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let colors = [attachment(
                msaa.as_ref().unwrap_or(&out_view),
                msaa.as_ref().map(|_| &out_view),
                wgpu::LoadOp::Load,
            )];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("OIT opaque occluder"),
                color_attachments: &colors,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&opaque.mesh);
            pass.set_bind_group(0, &self.frame.group, &[]);
            pass.set_vertex_buffer(0, self.bodies[0].vertices.slice(..));
            pass.set_vertex_buffer(1, inst.slice(..));
            pass.set_index_buffer(self.bodies[0].indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..6, 0, 0..1);
        }
        let batches = [GpuDrawBatch {
            body_def_id: self.bodies[0].body_def_id,
            instances: 0..layers.len() as u32,
        }];
        oit.record(
            &mut encoder,
            &OitFrame {
                bodies: &self.bodies,
                instances: &instances,
                transparent: &batches,
                bindings: &self.frame,
                color: msaa.as_ref().unwrap_or(&out_view),
                resolve: msaa.as_ref().map(|_| &out_view),
                depth: &depth,
            },
        );
        if let Some(counters) = oit.tier_a_counters() {
            encoder.copy_buffer_to_buffer(counters, 0, &stats, 0, 16);
        }
        encoder.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(H),
                },
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);
        let data = read(&self.gpu, &readback);
        let pixels = data
            .chunks_exact(256)
            .flat_map(|row| row[..W as usize * 4].iter().copied())
            .collect();
        let counters = if oit.tier() == OitTier::ExactA {
            let data = read(&self.gpu, &stats);
            [
                u32::from_le_bytes(data[..4].try_into().unwrap()),
                u32::from_le_bytes(data[4..8].try_into().unwrap()),
            ]
        } else {
            [0; 2]
        };
        assert_eq!(
            self.gpu.validation.errors(),
            0,
            "{:?}",
            self.gpu.validation.messages()
        );
        assert_eq!(
            self.gpu.validation.warnings(),
            0,
            "{:?}",
            self.gpu.validation.messages()
        );
        (pixels, counters)
    }
}
fn center(pixels: &[u8]) -> &[u8] {
    let offset = ((H / 2) * W + W / 2 + 2) as usize * 4;
    &pixels[offset..offset + 4]
}
fn error(actual: &[u8], expected: &[u8]) -> u8 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap()
}

#[test]
fn oit_stacks_references_repeat_and_background() {
    let h = Harness::new();
    for samples in [1, 4] {
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
            let mut oit = OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), mode).unwrap();
            for n in [4, 10] {
                let layers = layers(n);
                let started = std::time::Instant::now();
                let (pixels, stats) = h.render(&mut oit, &layers, None);
                let elapsed = started.elapsed();
                let (repeat, _) = h.render(&mut oit, &layers, None);
                assert_eq!(pixels, repeat, "frame flicker");
                let expected = reference(&layers, mode == OitMode::ExactTierA);
                let max_error = error(center(&pixels), &expected);
                println!(
                    "OIT {mode:?} {samples}x {n} layers max channel error={max_error}/255 nodes={} dropped={} render+allocation+readback={elapsed:?}",
                    stats[0], stats[1]
                );
                // WBOIT is approximate and order-independent, not sorted over:
                // this varied-colour/alpha fixture permits at most 40/255.
                assert!(max_error <= if mode == OitMode::ExactTierA { 1 } else { 40 });
                assert_eq!(stats[1], 0);
                let back = bytes(BACK.map(decode));
                for y in 0..H {
                    for x in 0..W {
                        let pixel =
                            &pixels[((y * W + x) * 4) as usize..((y * W + x) * 4 + 4) as usize];
                        assert_ne!(&pixel[..3], &[0, 0, 0]);
                        assert_ne!(&pixel[..3], &[255, 255, 255]);
                        if !(3..W - 3).contains(&x) || !(2..H - 2).contains(&y) {
                            assert_eq!(pixel, back);
                        }
                    }
                }
                // No draw-order dependence, including the overflow tail.
                let mut reversed = layers.clone();
                reversed.reverse();
                let (reordered, _) = h.render(&mut oit, &reversed, None);
                if mode == OitMode::ExactTierA {
                    assert_eq!(pixels, reordered);
                }
            }
        }
    }
}

#[test]
fn oit_auto_fallback_and_exact_rejection() {
    let h = Harness::new();
    assert!(tier_a_supported(&h.gpu));
    assert!(tier_b_supported(&h.gpu, 4));
    let flags = h.gpu.adapter.get_downlevel_capabilities().flags;
    let no_blend = flags & !wgpu::DownlevelFlags::INDEPENDENT_BLEND;
    let c = h.config(4);
    assert_eq!(
        OitRenderer::new(&h.gpu, &h.frame, &c, OitMode::Auto)
            .unwrap()
            .tier(),
        OitTier::ExactA
    );
    assert_eq!(
        OitRenderer::new_selected(&h.gpu, &h.frame, &c, OitMode::Auto, false, flags)
            .unwrap()
            .tier(),
        OitTier::WboitB
    );
    assert!(
        OitRenderer::new_selected(&h.gpu, &h.frame, &c, OitMode::ExactTierA, false, flags).is_err()
    );
    assert_eq!(
        OitRenderer::new_selected(&h.gpu, &h.frame, &c, OitMode::Auto, true, no_blend)
            .unwrap()
            .tier(),
        OitTier::ExactA
    );
    for mode in [OitMode::Auto, OitMode::WboitTierB] {
        let error = OitRenderer::new_selected(&h.gpu, &h.frame, &c, mode, false, no_blend)
            .err()
            .unwrap();
        assert!(error.0.contains("INDEPENDENT_BLEND"), "{error}");
    }
    assert!(
        OitRenderer::new_selected(&h.gpu, &h.frame, &c, OitMode::WboitTierB, true, no_blend)
            .is_err()
    );
    assert_eq!(h.gpu.validation.errors(), 0);
    assert_eq!(h.gpu.validation.warnings(), 0);
}

#[test]
fn oit_tier_b_capabilities_follow_requested_sample_count() {
    let h = Harness::new();
    let flags = h.gpu.adapter.get_downlevel_capabilities().flags;
    let no_sample_shading = flags & !wgpu::DownlevelFlags::MULTISAMPLED_SHADING;
    let no_blend = no_sample_shading & !wgpu::DownlevelFlags::INDEPENDENT_BLEND;
    assert!(tier_b_missing(&h.gpu, 1, no_sample_shading).is_none());
    let mut fallback = OitRenderer::new_selected(
        &h.gpu,
        &h.frame,
        &h.config(1),
        OitMode::Auto,
        false,
        no_sample_shading,
    )
    .unwrap();
    assert_eq!(fallback.tier(), OitTier::WboitB);
    let _ = h.render(&mut fallback, &layers(4), None);
    for mode in [OitMode::Auto, OitMode::WboitTierB] {
        let error = OitRenderer::new_selected(
            &h.gpu,
            &h.frame,
            &h.config(4),
            mode,
            false,
            no_sample_shading,
        )
        .err()
        .unwrap();
        assert!(error.0.contains("MULTISAMPLED_SHADING"), "{error}");
        let error =
            OitRenderer::new_selected(&h.gpu, &h.frame, &h.config(1), mode, false, no_blend)
                .err()
                .unwrap();
        assert!(error.0.contains("INDEPENDENT_BLEND"), "{error}");
    }
    assert_eq!(h.gpu.validation.errors(), 0);
    assert_eq!(h.gpu.validation.warnings(), 0);
    println!(
        "Tier-B capability override: 1x/no sample shading -> supported, Auto=B; 4x/no sample shading -> MULTISAMPLED_SHADING error; 1x/no independent blend -> INDEPENDENT_BLEND error"
    );
}

#[test]
fn oit_depth_rejection_and_front_visibility() {
    let h = Harness::new();
    for samples in [1, 4] {
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
            let mut oit = OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), mode).unwrap();
            let mut layer = Layer {
                rgb: [0.85, 0.2, 0.3],
                alpha: 0.5,
                z: 0.25,
            };
            let (behind, stats) = h.render(&mut oit, &[layer], Some(0.5));
            let opaque = bytes(shade(BACK).map(decode));
            assert!(error(center(&behind), &opaque) <= 1);
            assert_eq!(stats, [0, 0], "hidden fragments must not allocate nodes");
            println!("OIT {mode:?} {samples}x hidden geometry nodes={}", stats[0]);
            layer.z = 0.75;
            let (front, _) = h.render(&mut oit, &[layer], Some(0.5));
            assert!(error(center(&front), &opaque) > 5);
            // Zero is exactly representable in both supported depth formats.
            layer.z = 0.0;
            let (equal, _) = h.render(&mut oit, &[layer], Some(0.0));
            assert_eq!(
                center(&equal),
                center(&front),
                "depth equality must pass with epsilon zero"
            );
        }
    }
}

#[test]
fn oit_vanishing_ninth_layer_and_node_coverage() {
    let mut h = Harness::new();
    for samples in [1, 4] {
        let mut oit =
            OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), OitMode::ExactTierA).unwrap();
        let eight = layers(8);
        let (base, _) = h.render(&mut oit, &eight, None);
        let mut nine = eight;
        nine.push(Layer {
            rgb: [0.9, 0.15, 0.3],
            alpha: 0.0001,
            z: 0.05,
        });
        let (faint, _) = h.render(&mut oit, &nine, None);
        assert!(error(&base, &faint) <= 1);
        println!(
            "OIT ExactA {samples}x vanishing ninth layer full-frame delta={}/255",
            error(&base, &faint)
        );
        let (_, stats) = h.render(&mut oit, &layers(1), None);
        let quad_pixels = (W * 3 / 4) * (H * 3 / 4);
        assert_eq!(stats, [quad_pixels, 0], "one node per covered quad pixel");
        println!(
            "OIT ExactA {samples}x quad covered pixels={quad_pixels} allocated nodes={}",
            stats[0]
        );
    }
    // A full-screen quad triangulated along an outside edge: oversized
    // triangle alone covers the entire viewport, isolating sample-rate
    // duplication from split-coverage quad triangulation.
    let verts: Vec<_> = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]]
        .into_iter()
        .map(|position| MeshVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            local_face_id: 0,
        })
        .collect();
    h.bodies[0].vertices = h
        .gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coverage triangle"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
    h.bodies[0].index_count = 3;
    for samples in [1, 4] {
        let mut oit =
            OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), OitMode::ExactTierA).unwrap();
        let (_, stats) = h.render(&mut oit, &layers(1), None);
        assert_eq!(
            stats,
            [W * H, 0],
            "one node per covered pixel, not per sample"
        );
        println!(
            "OIT ExactA {samples}x covered pixels={} allocated nodes={}",
            W * H,
            stats[0]
        );
    }
}

#[test]
fn oit_pool_exhaustion_is_bounded_and_frame_clear_recovers() {
    let h = Harness::new();
    for samples in [1, 4] {
        let mut oit =
            OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), OitMode::ExactTierA).unwrap();
        let (before, _) = h.render(&mut oit, &layers(4), None);
        let mut stack = layers(32);
        for (i, layer) in stack.iter_mut().enumerate() {
            layer.z = 0.05 + i as f32 * 0.025;
        }
        let (exhausted, stats) = h.render(&mut oit, &stack, None);
        assert!(stats[1] > 0, "the fixture must exhaust the real pool");
        assert_eq!(stats[0] - stats[1], oit.pool_capacity());
        let backdrop = bytes(BACK.map(decode));
        for (i, pixel) in exhausted.chunks_exact(4).enumerate() {
            let x = i as u32 % W;
            let y = i as u32 / W;
            assert_ne!(&pixel[..3], &[0, 0, 0]);
            assert_ne!(&pixel[..3], &[255, 255, 255]);
            assert_eq!(pixel[3], 255);
            if !(3..W - 3).contains(&x) || !(2..H - 2).contains(&y) {
                assert_eq!(pixel, backdrop, "uncovered pixels remain unchanged");
            }
        }
        let (after, _) = h.render(&mut oit, &layers(4), None);
        assert_eq!(before, after, "overflow must not corrupt the next frame");
        println!(
            "OIT ExactA {samples}x pool capacity={} attempted={} dropped={}",
            oit.pool_capacity(),
            stats[0],
            stats[1]
        );
    }
}

#[test]
fn oit_equal_depth_ties_are_draw_order_independent() {
    let h = Harness::new();
    let mut stack = layers(10);
    for layer in &mut stack {
        layer.z = 0.5;
    }
    for samples in [1, 4] {
        let mut oit =
            OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), OitMode::ExactTierA).unwrap();
        let (first, _) = h.render(&mut oit, &stack, None);
        stack.reverse();
        let (reverse, _) = h.render(&mut oit, &stack, None);
        assert_eq!(first, reverse, "ties must not depend on list arrival order");
    }
}

#[test]
fn oit_pass_and_draw_counts_do_not_scale_with_triangles_or_instances() {
    let mut h = Harness::new();
    let stack = layers(4);
    let mut baseline = Vec::new();
    for samples in [1, 4] {
        for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
            let mut oit = OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), mode).unwrap();
            let (pixels, nodes) = h.render(&mut oit, &stack, None);
            baseline.push((samples, mode, pixels, nodes, oit.stats()));
        }
    }
    let mut vertices = Vec::new();
    for y in 0..=50 {
        for x in 0..=50 {
            vertices.push(MeshVertex {
                position: [
                    -0.75 + 1.5 * x as f32 / 50.0,
                    -0.75 + 1.5 * y as f32 / 50.0,
                    0.0,
                ],
                normal: [0.0, 0.0, 1.0],
                local_face_id: 0,
            });
        }
    }
    let mut indices = Vec::new();
    for y in 0..50 {
        for x in 0..50 {
            let a = y * 51 + x;
            indices.extend_from_slice(&[a, a + 1, a + 52, a, a + 52, a + 51]);
        }
    }
    h.bodies[0].vertices = h
        .gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("5000-triangle plane"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
    h.bodies[0].indices = h
        .gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessellated plane indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
    h.bodies[0].index_count = indices.len() as u32;
    for (samples, mode, expected, expected_nodes, expected_stats) in baseline {
        let mut oit = OitRenderer::new(&h.gpu, &h.frame, &h.config(samples), mode).unwrap();
        let (actual, nodes) = h.render(&mut oit, &stack, None);
        let stats = oit.stats();
        assert_eq!(actual, expected, "tessellation must not change the image");
        assert_eq!(nodes, expected_nodes);
        assert_eq!(
            stats, expected_stats,
            "pass/draw counts must not scale with tessellation"
        );
        assert_eq!(
            stats.geometry_draws, 1,
            "four instances share one batch draw"
        );
        let passes = if mode == OitMode::ExactTierA && samples == 4 {
            3
        } else {
            2
        };
        assert_eq!(stats.passes, passes);
        assert_eq!(stats.draws, passes);
        println!("OIT {mode:?} {samples}x triangles=2 vs 5000, instances=4: {stats:?}");
    }
}

#[test]
fn oit_depth24_fallback_and_resize_preserve_results() {
    let h = Harness::new();
    let mut config = h.config(4);
    config.depth_format = wgpu::TextureFormat::Depth24PlusStencil8;
    for mode in [OitMode::ExactTierA, OitMode::WboitTierB] {
        let mut oit = OitRenderer::new(&h.gpu, &h.frame, &config, mode).unwrap();
        let (four, _) = h.render(&mut oit, &layers(4), None);
        config.sample_count = 1;
        oit.resize(&h.frame, &config).unwrap();
        let (one, _) = h.render(&mut oit, &layers(4), None);
        assert_eq!(center(&four), center(&one));
        config.sample_count = 4;
    }
}
