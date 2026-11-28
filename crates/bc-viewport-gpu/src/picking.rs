// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Single-sample, reversed-Z ID picking with an owned, constant-time CPU cache.
//!
//! `Rgba32Uint` stores `(instance_id, local_face_id, depth.to_bits(), 0)`.
//! The third channel extends the reserved zero channel to avoid a separate
//! depth readback. Resize explicitly with [`GpuPicker::resize`], or construct anew.
//! Callers must synchronize scene styles before calling `ensure_current`.
//! Picking uses ONE DRAW PER ELIGIBLE INSTANCE sorted by
//! `(body_def_id, instance_id)`, independent of opaque/transparent/section-excluded
//! routing. This increases sync-time submissions compared with packed draws. Exact
//! depth ties between distinct coincident surfaces are unspecified-but-stable;
//! the CPU's lowest-instance-ID tie rule may select a different surface.
//! Failed preflight preserves the previous snapshot; `render_count` counts
//! successful render+readback publications, not every GPU submission.

use crate::shaders::{FrameBindings, MeshInstance, MeshVertex, PICKING_ID_WGSL, SHARED_WGSL};
use crate::{GpuBackendAdapter, GpuError, GpuSceneBuffers};
use bc_viewport_core::camera::{CameraCore, ViewportRect};
use bc_viewport_core::scene::SceneStore;
use bc_viewport_types::{ClipPlaneUniform, InstanceId, LocalFaceId, PickRevision, SceneGeneration};

#[cfg(test)]
#[path = "picking_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuPickSample {
    pub instance_id: InstanceId,
    pub local_face_id: LocalFaceId,
    pub depth: f32,
}

#[derive(PartialEq, Eq)]
struct CacheKey {
    store_uid: u64,
    generation: SceneGeneration,
    revision: PickRevision,
    camera: Vec<u8>,
    clip: Vec<u8>,
    extent: [u32; 2],
}

pub(crate) fn normalized_clip(clip: &ClipPlaneUniform) -> ClipPlaneUniform {
    let mut clip = *clip;
    clip.active_count = clip.active_count.min(3);
    for plane in clip.planes.iter_mut().skip(clip.active_count as usize) {
        *plane = [0.0; 4];
    }
    clip
}

pub struct GpuPicker {
    width: u32,
    height: u32,
    bindings: FrameBindings,
    pipeline: wgpu::RenderPipeline,
    ids: wgpu::Texture,
    id_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    row_bytes: u32,
    pixels: Vec<[u32; 4]>,
    key: Option<CacheKey>,
    render_count: u64,
}

impl GpuPicker {
    pub fn new(backend: &GpuBackendAdapter, width: u32, height: u32) -> Result<Self, GpuError> {
        let limits = backend.device.limits();
        let row_bytes = u64::from(width) * 16;
        let row_bytes = row_bytes.div_ceil(256) * 256;
        if width == 0
            || height == 0
            || width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
            || row_bytes * u64::from(height) > limits.max_buffer_size
        {
            return Err(GpuError("Invalid picking extent or readback size".into()));
        }
        backend.validation.scoped(&backend.device, || {
            let device = &backend.device;
            let bindings = FrameBindings::new(device);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("picking ID + depth"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{SHARED_WGSL}\n{PICKING_ID_WGSL}").into(),
                ),
            });
            backend.validation.compilation_info(&shader);
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("picking"),
                bind_group_layouts: &[Some(&bindings.layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("picking ID + depth"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(MeshVertex::layout()), Some(MeshInstance::layout())],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            let texture = |format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("picking"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            let ids = texture(
                wgpu::TextureFormat::Rgba32Uint,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            let id_view = ids.create_view(&Default::default());
            let depth_view = texture(
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .create_view(&Default::default());
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("picking readback"),
                size: row_bytes * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            Self {
                width,
                height,
                bindings,
                pipeline,
                ids,
                id_view,
                depth_view,
                readback,
                row_bytes: row_bytes as u32,
                pixels: Vec::new(),
                key: None,
                render_count: 0,
            }
        })
    }

    /// A same-size resize is a no-op. Changed extents invalidate the CPU copy.
    pub fn resize(
        &mut self,
        backend: &GpuBackendAdapter,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        if [width, height] == [self.width, self.height] {
            return Ok(());
        }
        let mut replacement = Self::new(backend, width, height)?;
        replacement.render_count = self.render_count;
        *self = replacement;
        Ok(())
    }

    /// Number of successful render+readback publications.
    pub fn render_count(&self) -> u64 {
        self.render_count
    }

    pub fn query_pixel(&self, x: u32, y: u32) -> Option<GpuPickSample> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let pixel = self
            .pixels
            .get((u64::from(y) * u64::from(self.width) + u64::from(x)) as usize)?;
        (pixel[0] != 0).then(|| GpuPickSample {
            instance_id: InstanceId(pixel[0]),
            local_face_id: LocalFaceId(pixel[1]),
            depth: f32::from_bits(pixel[2]),
        })
    }

    pub fn ensure_current(
        &mut self,
        backend: &GpuBackendAdapter,
        gpu_scene: &GpuSceneBuffers,
        scene: &SceneStore,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Result<bool, GpuError> {
        if gpu_scene.store_uid() != scene.uid()
            || gpu_scene.generation() != scene.generation()
            || gpu_scene.style_revision() != scene.pick_revision()
        {
            return Err(GpuError(
                "Picking upload store/generation/style revision differs from scene; sync upload first".into(),
            ));
        }
        let viewport = ViewportRect::try_new(self.width as f64, self.height as f64)
            .map_err(|e| GpuError(e.to_string()))?;
        let camera = camera.to_uniform(viewport);
        let clip = normalized_clip(clip);
        let key = CacheKey {
            store_uid: scene.uid(),
            generation: scene.generation(),
            revision: scene.pick_revision(),
            camera: bytemuck::bytes_of(&camera).to_vec(),
            clip: bytemuck::bytes_of(&clip).to_vec(),
            extent: [self.width, self.height],
        };
        if self.key.as_ref() == Some(&key) {
            return Ok(false);
        }
        // Publish cache state only after a successful readback. An error must
        // leave the preceding entry and successful render count untouched.
        let submission = backend.validation.scoped(&backend.device, || {
            self.bindings.update(
                &backend.queue,
                &camera,
                Default::default(),
                false,
                &clip,
                [self.width, self.height],
            );
            let mut encoder =
                backend
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("picking"),
                    });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("picking"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.id_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(1, gpu_scene.instances.slice(..));
                let mut draws: Vec<_> = [
                    &gpu_scene.batches.opaque_closed,
                    &gpu_scene.batches.opaque_open,
                    &gpu_scene.batches.section_excluded_closed,
                    &gpu_scene.batches.section_excluded_open,
                    &gpu_scene.batches.transparent,
                ]
                .into_iter()
                .flatten()
                .flat_map(|batch| {
                    batch.instances.clone().map(move |index| {
                        (
                            batch.body_def_id,
                            gpu_scene.packed_instance_ids[index as usize],
                            index,
                        )
                    })
                })
                .collect();
                draws.sort_by_key(|&(body, id, _)| (body, id));
                for (body_id, id, index) in draws {
                    let body = &gpu_scene.bodies[body_id.0 as usize];
                    pass.set_vertex_buffer(0, body.vertices.slice(..));
                    pass.set_index_buffer(body.indices.slice(..), wgpu::IndexFormat::Uint32);
                    let excluded = scene
                        .visibility()
                        .flag(id)
                        .expect("uploaded instance")
                        .contains(bc_viewport_types::RenderFlags::SECTION_EXCLUDE);
                    let group = if excluded {
                        &self.bindings.unclipped_group
                    } else {
                        &self.bindings.group
                    };
                    pass.set_bind_group(0, group, &[]);
                    pass.draw_indexed(0..body.index_count, 0, index..index + 1);
                }
            }
            encoder.copy_texture_to_buffer(
                self.ids.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.row_bytes),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            backend.queue.submit([encoder.finish()])
        })?;
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        backend
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| GpuError(e.to_string()))?;
        receive
            .recv()
            .map_err(|e| GpuError(e.to_string()))?
            .map_err(|e| GpuError(e.to_string()))?;
        let mapped = self
            .readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| GpuError(e.to_string()))?;
        let mut pixels = Vec::with_capacity(self.width as usize * self.height as usize);
        for row in mapped.chunks_exact(self.row_bytes as usize) {
            for pixel in row[..self.width as usize * 16].chunks_exact(16) {
                pixels.push(std::array::from_fn(|i| {
                    u32::from_ne_bytes(pixel[i * 4..i * 4 + 4].try_into().unwrap())
                }));
            }
        }
        drop(mapped);
        self.readback.unmap();
        self.pixels = pixels;
        self.key = Some(key);
        self.render_count += 1;
        Ok(true)
    }
}
