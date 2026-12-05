// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Independent capture boundary (capture depends on the renderer and picking, never the reverse).
//!
//! Owns its renderer and ID cache, so captures cannot mutate interactive frame
//! counts, picking revisions, selection, camera or scene state. Same-size calls
//! reuse all targets; resizing replaces them. Color is tightly packed RGBA8
//! sRGB, top-left origin. IDs are row-major `[instance_id, local_face_id]`;
//! `[0, 0]` denotes background (valid instances are one-based).
//!
//! Reports reuse the real GPU picking pass: hidden and ghost instances are
//! excluded, section exclusions and three clip planes follow picking rules.
//! IDs identify geometric faces, not AA edges, guides, or translucent ghost
//! decoration; in Wireframe they still identify the underlying face interiors.
//! This is the existing picking semantic, not a second ID shader.
//! The supplied FrameStyle controls color/display/alpha/clipping identically
//! to interactive rendering; report eligibility remains the picking contract.
//! PNG encoding uses the normal `png` dependency, with an sRGB chunk.
//!
//! Reuses the existing renderer and the picking ID pass rather than another
//! shader or scene representation, keeping capture independent. Remaining
//! debts: blocking full-frame readback; geometric IDs omit AA/ghost decoration;
//! resource-count gates cover live handles, not driver-internal allocator bytes.

use crate::{FrameStyle, GpuBackendAdapter, GpuError, GpuPicker, HeadlessRenderer, RgbaImage};
use bc_viewport_core::{camera::CameraCore, scene::SceneStore};
use bc_viewport_types::{InstanceId, LocalFaceId};
use std::collections::BTreeSet;

/// Frame all exploded occurrences using the core camera's existing fit policy.
/// Returns false for empty bounds. Preserves the caller's camera basis.
pub fn fit_exploded_scene(
    camera: &mut CameraCore,
    scene: &SceneStore,
    viewport: bc_viewport_core::camera::ViewportRect,
    padding_factor: f64,
) -> Result<bool, GpuError> {
    camera
        .fit_aabb(&scene.exploded_scene_aabb(), viewport, padding_factor)
        .map_err(|e| GpuError(e.to_string()))
}

#[derive(Debug)]
pub enum CaptureError {
    InvalidResolution { width: u32, height: u32 },
    Gpu(GpuError),
}
impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidResolution { width, height } => {
                write!(f, "invalid capture resolution {width}x{height}")
            }
            Self::Gpu(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for CaptureError {}
impl From<GpuError> for CaptureError {
    fn from(value: GpuError) -> Self {
        Self::Gpu(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepFaceLookup {
    pub instance_id: u32,
    pub local_face_id: u32,
    pub step_face_id: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportIds {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[u32; 2]>,
    /// Sorted, distinct foreground pairs present in this map.
    pub step_faces: Vec<StepFaceLookup>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffscreenCapture {
    pub color: RgbaImage,
    pub report_ids: ReportIds,
}

/// Blocking, independent capture state. No borrowed interactive renderer.
pub struct OffscreenCaptureService {
    backend: GpuBackendAdapter,
    targets: Option<(HeadlessRenderer, GpuPicker)>,
    extent: [u32; 2],
}
impl OffscreenCaptureService {
    pub fn new(backend: &GpuBackendAdapter) -> Self {
        Self {
            backend: backend.clone(),
            targets: None,
            extent: [0; 2],
        }
    }

    /// Validate both color and 16-byte ID staging sizes before any allocation.
    pub fn validate_resolution(&self, width: u32, height: u32) -> Result<(), CaptureError> {
        let limits = self.backend.device.limits();
        let pitch = (u64::from(width) * 16).div_ceil(256) * 256;
        if width == 0
            || height == 0
            || width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
            || pitch * u64::from(height) > limits.max_buffer_size
        {
            return Err(CaptureError::InvalidResolution { width, height });
        }
        Ok(())
    }

    /// Capture color and face IDs from one immutable scene/camera/style snapshot.
    /// Visibility is supplied by SceneStore; no capture operation edits it.
    /// Blocking, so native only: wasm32 hosts compose `render_rgba8_async` and
    /// `ensure_current_async` themselves.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
        width: u32,
        height: u32,
    ) -> Result<OffscreenCapture, CaptureError> {
        self.validate_resolution(width, height)?;
        if self.extent != [width, height] {
            let renderer = HeadlessRenderer::new(&self.backend, width, height)?;
            let picker = GpuPicker::new(&self.backend, width, height)?;
            self.targets = Some((renderer, picker));
            self.extent = [width, height];
        }
        let (renderer, picker) = self.targets.as_mut().expect("validated capture targets");
        let color = renderer.render_rgba8(scene, camera, style)?;
        picker.ensure_current(
            &self.backend,
            renderer.scene_buffers().expect("rendered scene"),
            scene,
            camera,
            &style.clip,
        )?;
        let mut pixels = Vec::with_capacity(width as usize * height as usize);
        let mut pairs = BTreeSet::new();
        for y in 0..height {
            for x in 0..width {
                let pair = match picker.query_pixel(x, y) {
                    Some(hit) => [hit.instance_id.0, hit.local_face_id.0],
                    None => [0, 0],
                };
                if pair[0] != 0 {
                    pairs.insert(pair);
                }
                pixels.push(pair);
            }
        }
        let step_faces = pairs
            .into_iter()
            .map(|[instance_id, local_face_id]| StepFaceLookup {
                instance_id,
                local_face_id,
                step_face_id: scene
                    .step_face_id_of(InstanceId(instance_id), LocalFaceId(local_face_id))
                    .expect("validated face bijection")
                    .0,
            })
            .collect();
        Ok(OffscreenCapture {
            color,
            report_ids: ReportIds {
                width,
                height,
                pixels,
                step_faces,
            },
        })
    }
}

/// Encode a valid tightly packed RGBA8 image. Panics on an invalid byte length
/// or zero extent; external callers should use validated capture output.
pub fn encode_png(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    assert!(width != 0 && height != 0);
    assert_eq!(rgba.len() as u64, u64::from(width) * u64::from(height) * 4);
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header().expect("in-memory PNG header");
        writer.write_image_data(rgba).expect("in-memory PNG data");
    }
    bytes
}

#[cfg(test)]
#[path = "offscreen_tests.rs"]
mod tests;
