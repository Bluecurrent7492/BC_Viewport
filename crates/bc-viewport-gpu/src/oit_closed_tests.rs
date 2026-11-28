// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    scene::RevisionView,
};
use bc_viewport_types::{DisplayMode, InstanceId};

const SIDE: u32 = 320;
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Node {
    rgba: u32,
    depth: f32,
    next: u32,
}
struct Capture {
    image: Vec<u8>,
    base: Vec<u8>,
    heads: Vec<u32>,
    nodes: Vec<Node>,
    dropped: u32,
    opaque_samples: Vec<[f32; 4]>,
    samples: u32,
}
fn sample_index(pixel: usize, sample: u32, samples: u32) -> usize {
    (pixel / 320) * 320 * samples as usize + sample as usize * 320 + pixel % 320
}
fn copy_samples(
    gpu: &GpuBackendAdapter,
    encoder: &mut wgpu::CommandEncoder,
    frame: &FrameBindings,
    config: &OitConfig,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) -> wgpu::Buffer {
    let depth = depth.texture().create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    });
    let mut entries = [
        texture_entry(0, config.sample_count == 4),
        texture_entry(1, config.sample_count == 4),
    ];
    entries[1].ty = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Depth,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: config.sample_count == 4,
    };
    let layout = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sample diagnostic"),
            entries: &entries,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&depth),
            },
        ],
    });
    let source = if config.sample_count == 4 {
        "@group(1) @binding(0) var c: texture_multisampled_2d<f32>; @group(1) @binding(1) var d: texture_depth_multisampled_2d;"
    } else {
        "@group(1) @binding(0) var c: texture_2d<f32>; @group(1) @binding(1) var d: texture_depth_2d;"
    };
    let load = if config.sample_count == 4 {
        "i32(p.x)/320"
    } else {
        "0"
    };
    let source = format!(
        "{FULLSCREEN}\n{source}\n@fragment fn fs_main(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32> {{let xy=vec2<i32>(i32(p.x)%320,i32(p.y));return vec4(textureLoad(d,xy,{load}),textureLoad(c,xy,{load}).rgb);}}"
    );
    let output_config = OitConfig {
        width: SIDE * config.sample_count,
        sample_count: 1,
        ..*config
    };
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("per-sample depth/rgb"),
        size: wgpu::Extent3d {
            width: output_config.width,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let pipe = pipeline(
        gpu,
        frame,
        &output_config,
        Some(&layout),
        &source,
        false,
        &[target(wgpu::TextureFormat::Rgba32Float, None)],
        DepthMode::None,
    );
    {
        let colors = [attachment(
            &view,
            None,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        )];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &colors,
            ..Default::default()
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &frame.group, &[]);
        pass.set_bind_group(1, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(output_config.width * SIDE) * 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(output_config.width * 16),
                rows_per_image: Some(SIDE),
            },
        },
        wgpu::Extent3d {
            width: output_config.width,
            height: SIDE,
            depth_or_array_layers: 1,
        },
    );
    buffer
}
fn copy_buffer(
    gpu: &GpuBackendAdapter,
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("OIT diagnostic storage readback"),
        size: source.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
    buffer
}
fn copy_image(
    gpu: &GpuBackendAdapter,
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("OIT diagnostic image readback"),
        size: u64::from(SIDE * SIDE * 4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        source.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIDE * 4),
                rows_per_image: Some(SIDE),
            },
        },
        wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
    );
    buffer
}
fn capture(
    gpu: &GpuBackendAdapter,
    scene: &SceneStore,
    camera: &CameraCore,
    overrides: &[(InstanceId, f32)],
    samples: u32,
    mode: OitMode,
) -> Capture {
    let frame = FrameBindings::new(&gpu.device);
    frame.update(
        &gpu.queue,
        &camera.to_uniform(ViewportRect::try_new(320.0, 320.0).unwrap()),
        ThemeKind::Dark,
        false,
        &ClipPlaneUniform::default(),
        [SIDE, SIDE],
    );
    let mut scene_gpu = crate::GpuSceneBuffers::new(gpu, scene).unwrap();
    scene_gpu.sync_with_alpha(scene, overrides).unwrap();
    let config = OitConfig {
        width: SIDE,
        height: SIDE,
        sample_count: samples,
        pool_budget_bytes: None,
        color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        depth_format: if gpu.report.depth32_stencil8 {
            wgpu::TextureFormat::Depth32FloatStencil8
        } else {
            wgpu::TextureFormat::Depth24PlusStencil8
        },
    };
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("closed OIT output"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let msaa = (samples == 4).then(|| texture(&gpu.device, &config, config.color_format, 4));
    let depth = texture(&gpu.device, &config, config.depth_format, samples);
    let pipelines =
        crate::shaders::ShadedPipelines::new(gpu, &frame, config.depth_format, samples).unwrap();
    let mut oit = OitRenderer::new(gpu, &frame, &config, mode).unwrap();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let opaque_frame = OitFrame {
        bodies: &scene_gpu.bodies,
        instances: &scene_gpu.instances,
        transparent: &[],
        bindings: &frame,
        color: msaa.as_ref().unwrap_or(&view),
        resolve: msaa.as_ref().map(|_| &view),
        depth: &depth,
    };
    {
        let colors = [attachment(
            opaque_frame.color,
            opaque_frame.resolve,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        )];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("copied integrated Shaded opaque setup"),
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
        pass.set_bind_group(0, &frame.group, &[]);
        pass.set_pipeline(&pipelines.background);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&pipelines.mesh);
        for batch in scene_gpu
            .batches
            .opaque_closed
            .iter()
            .chain(&scene_gpu.batches.opaque_open)
        {
            draw_batch(&mut pass, &opaque_frame, batch);
        }
        pass.set_bind_group(0, &frame.unclipped_group, &[]);
        for batch in scene_gpu
            .batches
            .section_excluded_closed
            .iter()
            .chain(&scene_gpu.batches.section_excluded_open)
        {
            draw_batch(&mut pass, &opaque_frame, batch);
        }
    }
    let base = copy_image(gpu, &mut encoder, &output);
    let sample_buffer = copy_samples(
        gpu,
        &mut encoder,
        &frame,
        &config,
        opaque_frame.color,
        &depth,
    );
    oit.record(
        &mut encoder,
        &OitFrame {
            transparent: &scene_gpu.batches.transparent,
            ..opaque_frame
        },
    );
    let image = copy_image(gpu, &mut encoder, &output);
    let buffers = if let Resources::A(a) = &oit.resources {
        Some((
            copy_buffer(gpu, &mut encoder, &a.heads),
            copy_buffer(gpu, &mut encoder, &a.nodes),
            copy_buffer(gpu, &mut encoder, &a.counters),
        ))
    } else {
        None
    };
    gpu.queue.submit([encoder.finish()]);
    let image = read(gpu, &image);
    let base = read(gpu, &base);
    let opaque_samples = bytemuck::cast_slice(&read(gpu, &sample_buffer)).to_vec();
    let (heads, nodes, dropped) = if let Some((heads, nodes, counters)) = buffers {
        let heads = read(gpu, &heads);
        let nodes = read(gpu, &nodes);
        let counters = read(gpu, &counters);
        (
            bytemuck::cast_slice(&heads).to_vec(),
            bytemuck::cast_slice(&nodes).to_vec(),
            u32::from_le_bytes(counters[4..8].try_into().unwrap()),
        )
    } else {
        (Vec::new(), Vec::new(), 0)
    };
    assert_eq!(
        gpu.validation.errors(),
        0,
        "{:?}",
        gpu.validation.messages()
    );
    assert_eq!(
        gpu.validation.warnings(),
        0,
        "{:?}",
        gpu.validation.messages()
    );
    Capture {
        image,
        base,
        heads,
        nodes,
        dropped,
        opaque_samples,
        samples,
    }
}
fn list(capture: &Capture, pixel: usize) -> Vec<Node> {
    let mut at = capture.heads[pixel];
    let mut out = Vec::new();
    while at != u32::MAX {
        assert!((at as usize) < capture.nodes.len());
        out.push(capture.nodes[at as usize]);
        at = out.last().unwrap().next;
        assert!(out.len() <= capture.nodes.len());
    }
    out
}
fn linear_decode(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
fn linear_bytes(result: [f64; 3]) -> [u8; 3] {
    result.map(|v| {
        let s = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    })
}
fn node_reference_linear(
    nodes: &[Node],
    base: [f64; 3],
) -> ([f64; 3], Vec<Node>, Vec<Node>, [f64; 4]) {
    let mut sorted = nodes.to_vec();
    sorted.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(b.rgba.cmp(&a.rgba)));
    let tail = if sorted.len() > 8 {
        sorted.split_off(8)
    } else {
        Vec::new()
    };
    let mut sums = [0u64; 5];
    let mut opaque = false;
    for n in &tail {
        let c = n.rgba.to_le_bytes();
        let a = u64::from(c[3]);
        for channel in 0..3 {
            sums[channel] += u64::from(c[channel]) * a;
        }
        sums[3] += a;
        opaque |= a == 255;
        sums[4] += (-(1.0 - f64::from(c[3]) / 255.0).max(1.0 / 255.0).ln()
            * f64::from(OPTICAL_DEPTH_SCALE))
        .round() as u64;
    }
    let mut result = base;
    let mut recovered = [0.0; 4];
    if sums[3] > 0 {
        recovered[3] = if opaque {
            1.0
        } else {
            1.0 - (-(sums[4] as f64) / f64::from(OPTICAL_DEPTH_SCALE)).exp()
        };
        for c in 0..3 {
            recovered[c] = sums[c] as f64 / (255.0 * sums[3] as f64);
            result[c] =
                linear_decode(recovered[c]) * recovered[3] + result[c] * (1.0 - recovered[3]);
        }
    }
    for n in sorted.iter().rev() {
        let c = n.rgba.to_le_bytes();
        let a = f64::from(c[3]) / 255.0;
        for channel in 0..3 {
            result[channel] =
                linear_decode(f64::from(c[channel]) / 255.0) * a + result[channel] * (1.0 - a);
        }
    }
    (result, sorted, tail, recovered)
}
fn node_reference(nodes: &[Node], base: &[u8]) -> ([u8; 3], Vec<Node>, Vec<Node>, [f64; 4]) {
    let (rgb, selected, tail, recovered) = node_reference_linear(
        nodes,
        std::array::from_fn(|c| linear_decode(f64::from(base[c]) / 255.0)),
    );
    (linear_bytes(rgb), selected, tail, recovered)
}
fn sampled_reference(a: &Capture, p: usize, nodes: &[Node]) -> [u8; 3] {
    let mut mean = [0.0; 3];
    for s in 0..a.samples {
        let opaque = a.opaque_samples[sample_index(p, s, a.samples)];
        let visible: Vec<_> = nodes
            .iter()
            .filter(|n| n.depth >= opaque[0])
            .copied()
            .collect();
        let (linear, _, _, _) = node_reference_linear(
            &visible,
            [
                f64::from(opaque[1]),
                f64::from(opaque[2]),
                f64::from(opaque[3]),
            ],
        );
        // The real colour attachment quantizes EACH sample before resolve.
        let quantized = linear_bytes(linear);
        for c in 0..3 {
            mean[c] += linear_decode(f64::from(quantized[c]) / 255.0) / f64::from(a.samples);
        }
    }
    linear_bytes(mean)
}
fn verify_closed_reference(a: &Capture, b: &Capture, label: &str, require_overflow: bool) {
    let mut nodes = Vec::new();
    let mut max_layers = 0;
    let mut low_layers = false;
    let mut expected = Vec::new();
    let mut mask = Vec::new();
    for p in 0..(SIDE * SIDE) as usize {
        let layers = list(a, p);
        max_layers = max_layers.max(layers.len());
        low_layers |= (1..=8).contains(&layers.len());
        expected.push(sampled_reference(a, p, &layers));
        mask.push(!layers.is_empty());
        nodes.push(layers);
    }
    assert!(low_layers);
    if require_overflow {
        assert!(
            max_layers >= 9,
            "closed-solid fixture must exercise the tail"
        );
    }
    assert_eq!(a.dropped, 0);
    for (band_name, interior) in [("interior", true), ("edge-band", false)] {
        let mut count = 0usize;
        let mut sums = [0u64; 2];
        let mut maxima = [0u8; 2];
        for p in 0..mask.len() {
            let (x, y) = ((p % 320) as i32, (p / 320) as i32);
            let mut all = true;
            let mut any = false;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (px, py) = (x + dx, y + dy);
                    let covered = (0..320).contains(&px)
                        && (0..320).contains(&py)
                        && mask[(py * 320 + px) as usize];
                    all &= covered;
                    any |= covered;
                }
            }
            if if interior { !all } else { !any || all } {
                continue;
            }
            count += 1;
            for (tier, image) in [&a.image, &b.image].into_iter().enumerate() {
                for c in 0..3 {
                    let diff = image[p * 4 + c].abs_diff(expected[p][c]);
                    sums[tier] += u64::from(diff);
                    maxima[tier] = maxima[tier].max(diff);
                }
            }
        }
        assert!(count > 0);
        println!(
            "NODE_REFERENCE {label} {}x {band_name} pixels={count} max_layers={max_layers} A max={} MAE={:.6} B max={} MAE={:.6}",
            a.samples,
            maxima[0],
            sums[0] as f64 / (count * 3) as f64,
            maxima[1],
            sums[1] as f64 / (count * 3) as f64
        );
        assert!(
            maxima[0] <= 1,
            "A vs independent node/depth/opaque-sample reference"
        );
    }
    let p = 168 * 320 + 177;
    println!(
        "SAMPLED_CPU {label} {}x pixel(177,168) reference={:?} A={:?} B={:?}",
        a.samples,
        expected[p],
        &a.image[p * 4..p * 4 + 3],
        &b.image[p * 4..p * 4 + 3]
    );
    if require_overflow {
        let p = nodes.iter().position(|n| n.len() >= 9).unwrap();
        let opaque = a.opaque_samples[sample_index(p, 0, a.samples)];
        let (_, selected, tail, recovered) = node_reference_linear(
            &nodes[p],
            [
                f64::from(opaque[1]),
                f64::from(opaque[2]),
                f64::from(opaque[3]),
            ],
        );
        println!(
            "OVERFLOW_PIXEL ({},{}) count={} selected={} tail={} recovery={recovered:?}",
            p % 320,
            p / 320,
            nodes[p].len(),
            selected.len(),
            tail.len()
        );
    }
}
#[test]
fn oit_closed_spindle_matches_sampled_node_reference() {
    let gpu = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene
        .load(bc_viewport_fixtures::spindle_unit_a_rev_c().scene)
        .unwrap();
    let overrides: Vec<_> = ["Front_Cover", "Shaft", "Outer_Ring", "Inner_Ring"]
        .into_iter()
        .zip([0.3, 0.4, 0.5, 0.6])
        .map(|(name, a)| {
            let n = scene.nodes().iter().find(|n| n.name == name).unwrap();
            let id = scene.subtree_instances(n.node_id)[0];
            println!("NODE_OWNER {name}={id:?} alpha={a}");
            (id, a)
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
    for samples in [1, 4] {
        let a = capture(
            &gpu,
            &scene,
            &camera,
            &overrides,
            samples,
            OitMode::ExactTierA,
        );
        let b = capture(
            &gpu,
            &scene,
            &camera,
            &overrides,
            samples,
            OitMode::WboitTierB,
        );
        let p = 168 * 320 + 177;
        let nodes = list(&a, p);
        let (expected, selected, tail, recovered) =
            node_reference(&nodes, &a.base[p * 4..p * 4 + 3]);
        println!(
            "CLOSED {samples}x pixel(177,168) base={:?} nodes={} dropped={} A={:?} B={:?} CPU={expected:?}",
            &a.base[p * 4..p * 4 + 3],
            nodes.len(),
            a.dropped,
            &a.image[p * 4..p * 4 + 3],
            &b.image[p * 4..p * 4 + 3]
        );
        for n in &nodes {
            println!(
                "LIST rgba={:?} depth={:.9} next={}",
                n.rgba.to_le_bytes(),
                n.depth,
                n.next
            );
        }
        println!("SELECTED={selected:?} TAIL={tail:?} RECOVERED={recovered:?}");
        for s in 0..a.samples {
            let opaque = a.opaque_samples[sample_index(p, s, a.samples)];
            let visible: Vec<_> = nodes
                .iter()
                .filter(|n| n.depth >= opaque[0])
                .copied()
                .collect();
            let (rgb, selected, tail, recovered) = node_reference_linear(
                &visible,
                [
                    f64::from(opaque[1]),
                    f64::from(opaque[2]),
                    f64::from(opaque[3]),
                ],
            );
            println!(
                "OPAQUE_SAMPLE {s} {opaque:?} SELECTED={selected:?} TAIL={tail:?} RECOVERED={recovered:?} COMPOSITE={:?}",
                linear_bytes(rgb)
            );
        }
        verify_closed_reference(&a, &b, "Spindle", true);
        // Confirm copied integration setup reproduces the real renderer at 4x.
        if samples == 4 {
            let mut renderer = crate::HeadlessRenderer::new(&gpu, SIDE, SIDE).unwrap();
            let integrated = renderer
                .render_rgba8(
                    &scene,
                    &camera,
                    &crate::FrameStyle {
                        display_mode: DisplayMode::Shaded,
                        instance_alpha: overrides.clone(),
                        oit_mode: OitMode::ExactTierA,
                        ..Default::default()
                    },
                )
                .unwrap();
            println!(
                "HEADLESS pixel(177,168)={:?}",
                &integrated.pixels[p * 4..p * 4 + 3]
            );
            assert_eq!(a.image, integrated.pixels);
        }
    }
}

#[test]
fn oit_tier_b_partial_opaque_pixel_preserves_rejected_samples() {
    let h = Harness::new();
    let config = OitConfig {
        width: SIDE,
        height: SIDE,
        ..h.config(4)
    };
    let output = h.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("partial occlusion resolved image"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&Default::default());
    let color = texture(&h.gpu.device, &config, config.color_format, 4);
    let depth = texture(&h.gpu.device, &config, config.depth_format, 4);
    // An analytic opaque occluder covers precisely three samples per pixel,
    // independent of the adapter's sample positions. Real depth tests reject
    // the transparent quad in those samples; the fourth retains black clear.
    let source = format!(
        "{FULLSCREEN}\n
        struct Occluder {{ @location(0) color:vec4<f32>, @builtin(frag_depth) depth:f32 }}
        @fragment fn fs_main(@builtin(sample_index) sample:u32)->Occluder {{
            if sample==3u {{discard;}}
            var o:Occluder; o.color=vec4(1.0); o.depth=0.75; return o;
        }}"
    );
    let opaque = pipeline(
        &h.gpu,
        &h.frame,
        &config,
        None,
        &source,
        false,
        &[target(config.color_format, None)],
        DepthMode::Write,
    );
    let mut oit = OitRenderer::new(&h.gpu, &h.frame, &config, OitMode::WboitTierB).unwrap();
    let instances = h
        .gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("black half-alpha quad"),
            contents: bytemuck::bytes_of(&instance(Layer {
                rgb: [0.0; 3],
                alpha: 0.5,
                z: 0.5,
            })),
            usage: wgpu::BufferUsages::VERTEX,
        });
    let mut encoder = h.gpu.device.create_command_encoder(&Default::default());
    {
        let colors = [attachment(
            &color,
            None,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        )];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("three-sample opaque occluder"),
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
        pass.set_pipeline(&opaque);
        pass.set_bind_group(0, &h.frame.group, &[]);
        pass.draw(0..3, 0..1);
    }
    let before = copy_samples(&h.gpu, &mut encoder, &h.frame, &config, &color, &depth);
    let batches = [GpuDrawBatch {
        body_def_id: h.bodies[0].body_def_id,
        instances: 0..1,
    }];
    oit.record(
        &mut encoder,
        &OitFrame {
            bodies: &h.bodies,
            instances: &instances,
            transparent: &batches,
            bindings: &h.frame,
            color: &color,
            resolve: Some(&output_view),
            depth: &depth,
        },
    );
    let after = copy_samples(&h.gpu, &mut encoder, &h.frame, &config, &color, &depth);
    let image = copy_image(&h.gpu, &mut encoder, &output);
    h.gpu.queue.submit([encoder.finish()]);
    let before = read(&h.gpu, &before);
    let before: &[[f32; 4]] = bytemuck::cast_slice(&before);
    let after = read(&h.gpu, &after);
    let after: &[[f32; 4]] = bytemuck::cast_slice(&after);
    let image = read(&h.gpu, &image);
    let p = 160 * 320 + 160;
    for sample in 0..3 {
        let i = sample_index(p, sample, 4);
        assert_eq!(before[i], [0.75, 1.0, 1.0, 1.0]);
        assert_eq!(
            after[i], before[i],
            "opaque-covered sample must be untouched"
        );
    }
    let i = sample_index(p, 3, 4);
    assert_eq!(before[i], [0.0; 4]);
    // reference UI specular on a black material is sub-code-value here. One layer
    // has no weighted-average ambiguity, so require 1/255, not the looser
    // multi-layer approximation bound used by the stack fixture.
    assert!(
        linear_bytes([
            f64::from(after[i][1]),
            f64::from(after[i][2]),
            f64::from(after[i][3])
        ])
        .iter()
        .all(|&c| c <= 1)
    );
    let expected = linear_bytes([3.0 / 4.0; 3]);
    let incorrect = linear_bytes([3.0 / 4.0 * (1.0 - 0.5 / 4.0); 3]);
    assert!(error(&image[p * 4..p * 4 + 3], &expected) <= 1);
    println!(
        "WBOIT_PARTIAL_OCCLUSION actual={:?} per-sample-reference={expected:?} old-average-first={incorrect:?} opaque samples unchanged=3/3",
        &image[p * 4..p * 4 + 3]
    );
    assert_eq!(
        h.gpu.validation.errors(),
        0,
        "{:?}",
        h.gpu.validation.messages()
    );
    assert_eq!(
        h.gpu.validation.warnings(),
        0,
        "{:?}",
        h.gpu.validation.messages()
    );
}
