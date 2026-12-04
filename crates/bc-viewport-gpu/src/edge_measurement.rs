// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Edge bias: analytic box truth and single-sample opaque GPU depth truth for Spindle.

use super::*;
use bc_viewport_core::camera::{CameraBasis, home_back};
use bc_viewport_core::scene::{ImportAudit, RevisionView};
use bc_viewport_fixtures::{mesh_builder::MeshBuilder, spindle_unit_a_rev_c};
use bc_viewport_types::{BodyDefId, ProjectionMode};
use glam::{DVec3, Mat4, Vec3};
use std::collections::BTreeSet;

type PixelSet = BTreeSet<(u32, u32)>;

pub(super) fn single_sample_renderer(backend: &GpuBackendAdapter, size: u32) -> HeadlessRenderer {
    let mut renderer = HeadlessRenderer::new(backend, size, size).unwrap();
    assert!(
        backend.report.depth32_stencil8,
        "edge-bias measurement requires copyable float depth"
    );
    renderer.core.report.sample_count = 1;
    renderer.core.msaa_view = None;
    renderer.core.depth_view = backend
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("edge-bias one-sample opaque depth truth"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: renderer.core.report.depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default());
    (
        renderer.core.pipelines,
        renderer.core.mesh_unclipped,
        renderer.core.mesh_back_culled,
    ) = ShadedPipelines::for_renderer(
        backend,
        &renderer.core.bindings,
        renderer.core.report.depth_format,
        1,
        renderer.core.report.color_format,
    )
    .unwrap();
    renderer.core.edges = EdgePipelines::edge_with_format(
        backend,
        &renderer.core.bindings,
        renderer.core.report.depth_format,
        1,
        renderer.core.report.color_format,
        "vs_indexed",
    )
    .unwrap();
    renderer
}

fn read_opaque_depth(renderer: &HeadlessRenderer) -> Vec<f32> {
    let backend = &renderer.core.backend;
    let size = renderer.core.width;
    let pitch = (size * 4).div_ceil(256) * 256;
    let buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("edge-bias depth readback"),
        size: u64::from(pitch * size),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let submission = backend
        .validation
        .scoped(&backend.device, || {
            let mut encoder = backend.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: renderer.core.depth_view.texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(size),
                    },
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
            backend.queue.submit([encoder.finish()])
        })
        .unwrap();
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap();
        });
    backend
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    receive.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    let result = mapped
        .chunks_exact(pitch as usize)
        .flat_map(|row| {
            row[..size as usize * 4]
                .chunks_exact(4)
                .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
        })
        .collect();
    drop(mapped);
    buffer.unmap();
    result
}

fn spindle_centreline_pixels(
    scene: &SceneStore,
    camera: &CameraCore,
    size: u32,
    depth: &[f32],
) -> (PixelSet, PixelSet) {
    // Use exactly the uploaded f32 camera/model transforms, not an f64 camera.
    let vp = Mat4::from_cols_array_2d(
        &camera
            .to_uniform(ViewportRect::try_new(f64::from(size), f64::from(size)).unwrap())
            .view_proj,
    );
    let mut visible = BTreeSet::new();
    let mut hidden = BTreeSet::new();
    for instance in scene.instances() {
        let body = scene.body(instance.body_def_id).unwrap();
        for &[a, b] in body.edge_segments() {
            // Match WGSL's operation order: VP * (model * endpoint), not
            // (VP * model) * endpoint. Reassociation can differ by a depth ULP
            // and would otherwise manufacture occlusion under this fixed rule.
            let mut a = vp * (instance.world * Vec3::from(a).extend(1.0));
            let mut b = vp * (instance.world * Vec3::from(b).extend(1.0));
            let mut rejected = false;
            // Clip in homogeneous coordinates before division, including far.
            for plane in 0..7 {
                let distance = |p: glam::Vec4| match plane {
                    0 => p.w - p.z,
                    1 => p.w - 1e-6,
                    2 => p.z,
                    3 => p.w + p.x,
                    4 => p.w - p.x,
                    5 => p.w + p.y,
                    _ => p.w - p.y,
                };
                let (da, db) = (distance(a), distance(b));
                if da < 0.0 && db < 0.0 {
                    rejected = true;
                    break;
                }
                if (da < 0.0) != (db < 0.0) {
                    let p = a.lerp(b, da / (da - db));
                    if da < 0.0 {
                        a = p;
                    } else {
                        b = p;
                    }
                }
            }
            if rejected {
                continue;
            }
            let a = a.truncate() / a.w;
            let b = b.truncate() / b.w;
            let screen =
                |p: Vec3| glam::Vec2::new((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5) * size as f32;
            let (pa, pb) = (screen(a), screen(b));
            let delta = pb - pa;
            if delta.length_squared() == 0.0 {
                continue;
            }
            let samples = (delta.length() * 4.0).ceil() as u32;
            let mut pixels = BTreeSet::new();
            for i in 0..=samples {
                let p = pa.lerp(pb, i as f32 / samples as f32);
                if p.x >= 0.0 && p.y >= 0.0 && p.x < size as f32 && p.y < size as f32 {
                    pixels.insert((p.x as u32, p.y as u32));
                }
            }
            for (x, y) in pixels {
                let center = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let t = ((center - pa).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
                let z = a.z + (b.z - a.z) * t;
                let opaque = depth[(y * size + x) as usize];
                // Round-to-nearest float depth has at most half a resolution
                // step of quantization error. Use half the preceding ULP in
                // f64, uniformly for every sample (never a tuned bias).
                let step = if opaque > 0.0 {
                    f64::from(opaque) - f64::from(f32::from_bits(opaque.to_bits() - 1))
                } else {
                    0.0
                };
                if f64::from(z)
                    >= f64::from(opaque) - crate::constants::EDGE_DEPTH_TOLERANCE_ULPS * step
                {
                    visible.insert((x, y));
                } else {
                    hidden.insert((x, y));
                }
            }
        }
    }
    hidden.retain(|&(x, y)| {
        !(-2..=2).any(|dy| {
            (-2..=2).any(|dx| {
                let (px, py) = (i64::from(x) + dx, i64::from(y) + dy);
                px >= 0 && py >= 0 && visible.contains(&(px as u32, py as u32))
            })
        })
    });
    (visible, hidden)
}

fn box_scene() -> SceneStore {
    let mut desc = spindle_unit_a_rev_c().scene;
    let mut builder = MeshBuilder::new();
    builder.add_box([0.0; 3], [100.0; 3]);
    desc.bodies = vec![builder.finish(BodyDefId(0), 100_000, None)];
    desc.ebom.instances.truncate(1);
    desc.ebom.instances[0].body_def_id = BodyDefId(0);
    desc.ebom.instances[0].world = Mat4::IDENTITY;
    desc.ebom.instances[0].is_mirrored = false;
    desc.audit = ImportAudit::complete(1, 6);
    let mut scene = SceneStore::new();
    scene.load(desc).unwrap();
    scene
}

// Samples each projected edge centreline at <= 0.16 px spacing at near zoom.
// Analytic edge visibility: at least one adjacent box face sees the eye.
fn centreline_pixels(scene: &SceneStore, camera: &CameraCore, size: u32) -> (PixelSet, PixelSet) {
    let viewport = ViewportRect::try_new(f64::from(size), f64::from(size)).unwrap();
    let vp = camera.view_proj_f64(viewport);
    let mut visible = BTreeSet::new();
    let mut hidden = BTreeSet::new();
    for &[a, b] in scene.bodies()[0].edge_segments() {
        let a = Vec3::from(a).as_dvec3();
        let b = Vec3::from(b).as_dvec3();
        let mid = (a + b) * 0.5;
        let seen = (0..3).any(|axis| {
            (a[axis] - b[axis]).abs() < 1e-10 && mid[axis] * (camera.eye()[axis] - mid[axis]) > 0.0
        });
        for sample in 1..8192 {
            let world = a.lerp(b, f64::from(sample) / 8192.0);
            let clip = vp * world.extend(1.0);
            if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            let x = (ndc.x + 1.0) * 0.5 * f64::from(size);
            let y = (1.0 - ndc.y) * 0.5 * f64::from(size);
            if x < 0.0 || y < 0.0 || x >= f64::from(size) || y >= f64::from(size) {
                continue;
            }
            if seen {
                visible.insert((x as u32, y as u32));
            } else {
                hidden.insert((x as u32, y as u32));
            }
        }
    }
    // Exclude silhouette/visible-edge coincidence, including its AA footprint.
    hidden.retain(|&(x, y)| {
        !(-2..=2).any(|dy| {
            (-2..=2).any(|dx| {
                let (px, py) = (i64::from(x) + dx, i64::from(y) + dy);
                px >= 0 && py >= 0 && visible.contains(&(px as u32, py as u32))
            })
        })
    });
    (visible, hidden)
}

#[path = "p6_round_two.rs"]
mod round_two;
