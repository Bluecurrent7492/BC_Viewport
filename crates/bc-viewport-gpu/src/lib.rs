// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! BC Viewport GPU renderer: `wgpu` Metal + Vulkan 1.1+ only,
//! single WGSL, `[0,1]` finite Reversed-Z. GLES is never compiled in.
//!
//! Colour convention: material and instance colours are uploaded linear.
//! reference UI lighting and background interpolation operate on sRGB display values.
//! Shaders decode the resulting display value to linear; the
//! `Rgba8UnormSrgb` target encodes exactly once in hardware (no double gamma).

pub mod backend;
pub mod constants;
#[cfg(not(target_arch = "wasm32"))]
pub mod offscreen;
mod readback;
#[cfg(not(target_arch = "wasm32"))]
pub use offscreen::{
    CaptureError, OffscreenCapture, OffscreenCaptureService, ReportIds, StepFaceLookup, encode_png,
    fit_exploded_scene,
};
/// Unsupported attachment format. Shader outputs require one hardware sRGB encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedColorFormat(pub wgpu::TextureFormat);
impl std::fmt::Display for UnsupportedColorFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unsupported color format {:?}; requires RGBA8 or BGRA8 sRGB",
            self.0
        )
    }
}
impl std::error::Error for UnsupportedColorFormat {}

/// Structured rejection for format-aware target construction.
#[derive(Clone, Debug)]
pub enum ColorTargetError {
    UnsupportedFormat(UnsupportedColorFormat),
    Gpu(GpuError),
}
impl std::fmt::Display for ColorTargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedFormat(e) => e.fmt(f),
            Self::Gpu(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for ColorTargetError {}
impl From<UnsupportedColorFormat> for ColorTargetError {
    fn from(value: UnsupportedColorFormat) -> Self {
        Self::UnsupportedFormat(value)
    }
}
impl From<GpuError> for ColorTargetError {
    fn from(value: GpuError) -> Self {
        Self::Gpu(value)
    }
}
impl From<ColorTargetError> for GpuError {
    fn from(value: ColorTargetError) -> Self {
        Self(value.to_string())
    }
}

/// Accept only formats preserving the renderer's single decode/encode convention.
pub fn validate_color_format(format: wgpu::TextureFormat) -> Result<(), UnsupportedColorFormat> {
    match format {
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb => Ok(()),
        _ => Err(UnsupportedColorFormat(format)),
    }
}
pub use backend::{AdapterReport, GpuBackendAdapter, GpuError, ValidationLog, ValidationMessage};
pub mod shaders;
pub use shaders::{BackgroundUniform, FrameBindings};
pub mod guides;
pub mod oit;
pub mod picking;
pub mod picking_service;
pub use oit::{OitConfig, OitFrame, OitRenderer, OitTier};
pub use picking::{GpuPickSample, GpuPicker};
pub use picking_service::{PickingService, PivotUpdate, SyncOutcome, scene_center_pivot};
pub mod scene_gpu;
pub use scene_gpu::{GpuBatchPartition, GpuDrawBatch, GpuSceneBuffers};
pub mod renderer;
pub use renderer::{
    FrameStats, FrameStyle, HeadlessRenderer, NoopOverlayPass, NoopStencilCapHook, OitPass,
    OitPassContext, OverlayPass, RenderTargetReport, RgbaImage, StencilCapContext, StencilCapHook,
    SurfaceRenderer,
};
pub mod surface;
pub use surface::{
    AcquireOutcome, AcquireRecovery, AcquiredFrame, AttemptOutcome, ConfigureVerdict,
    MAX_SURFACE_PIXELS, NativeSurfaceHandle, NativeSurfaceKind, RecoveryAction, ResizePlan,
    SurfaceAcquireError, SurfaceConfig, SurfaceTarget, choose_alpha_mode, choose_color_format,
    choose_config, configure_verdict, plan_resize, validate_extent,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod cross_backend_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod pro_hook_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod explode_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod golden_baseline;
