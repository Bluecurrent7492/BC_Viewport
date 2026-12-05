// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Native `wgpu::Surface` presentation target: raw-handle surface creation,
//! sRGB swapchain configuration, extent validation and single-shot recovery.
//!
//! Only official `raw-window-handle` 0.6.2 and `wgpu` 30.0.2 APIs are used:
//! `Instance::create_surface_unsafe(SurfaceTargetUnsafe::RawHandle { .. })`,
//! `Adapter::is_surface_supported`, `Surface::{get_capabilities, configure,
//! get_current_texture}`. The handle pointers are borrowed from the host and are
//! never freed here.
//!
//! An acquired frame borrows its target ([`AcquiredFrame`]), so resizing,
//! reconfiguring, acquiring again or dropping the target while an image is live
//! does not compile:
//!
//! ```compile_fail,E0499
//! # use bc_viewport_gpu::surface::SurfaceTarget;
//! # fn f(target: &mut SurfaceTarget) {
//! let frame = target.acquire_with_recovery().unwrap();
//! target.resize(640, 480).unwrap();
//! # let _ = frame;
//! # }
//! ```
//!
//! ```compile_fail,E0505
//! # use bc_viewport_gpu::surface::SurfaceTarget;
//! # fn f(mut target: SurfaceTarget) {
//! let frame = target.acquire_with_recovery().unwrap();
//! drop(target);
//! # let _ = frame;
//! # }
//! ```
//!
//! The decision logic (format/present-mode/alpha choice, extent validation and
//! the acquire-recovery state machine) is pure and unit-tested. Creating a real
//! surface cannot be exercised on a macOS CI host without hand-written
//! `objc` bindings, which this crate deliberately does not contain, so surface
//! creation and presentation are verified on physical devices by native host applications instead.

use crate::backend::GpuBackendAdapter;
use crate::{GpuError, ValidationLog, validate_color_format};
#[cfg(not(target_arch = "wasm32"))]
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, AppKitDisplayHandle, AppKitWindowHandle,
    RawDisplayHandle, RawWindowHandle, UiKitDisplayHandle, UiKitWindowHandle, WaylandDisplayHandle,
    WaylandWindowHandle, Win32WindowHandle, WindowsDisplayHandle, XlibDisplayHandle,
    XlibWindowHandle,
};
use std::ffi::{c_ulong, c_void};
use std::fmt;
use std::ptr::NonNull;

/// Upper bound on swapchain pixels, identical to the ABI extent budget.
pub const MAX_SURFACE_PIXELS: u64 = 16_777_216;

/// Host-owned native view handed to the surface path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeSurfaceHandle {
    AppKit {
        ns_view: NonNull<c_void>,
    },
    UiKit {
        ui_view: NonNull<c_void>,
    },
    AndroidNdk {
        a_native_window: NonNull<c_void>,
    },
    /// `hinstance` is optional: `None` lets the swapchain use the process module.
    Win32 {
        hwnd: NonNull<c_void>,
        hinstance: Option<NonNull<c_void>>,
    },
    Wayland {
        surface: NonNull<c_void>,
        display: NonNull<c_void>,
    },
    /// `window` is the X11 `Window` id, `display` the `Display*`.
    Xlib {
        window: c_ulong,
        display: NonNull<c_void>,
    },
}

#[cfg(target_os = "windows")]
fn process_module() -> Option<std::num::NonZeroIsize> {
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }
    // SAFETY: a null name asks for the calling process's own module handle.
    std::num::NonZeroIsize::new(unsafe { GetModuleHandleW(std::ptr::null()) })
}

#[cfg(not(any(target_os = "windows", target_arch = "wasm32")))]
fn process_module() -> Option<std::num::NonZeroIsize> {
    None
}

/// Handle family without the pointer, so OS mapping is testable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeSurfaceKind {
    AppKit,
    UiKit,
    AndroidNdk,
    Win32,
    Wayland,
    Xlib,
}

impl NativeSurfaceKind {
    pub fn from_index(index: u32) -> Option<Self> {
        match index {
            0 => Some(Self::AppKit),
            1 => Some(Self::UiKit),
            2 => Some(Self::AndroidNdk),
            3 => Some(Self::Win32),
            4 => Some(Self::Wayland),
            5 => Some(Self::Xlib),
            _ => None,
        }
    }

    pub fn index(self) -> u32 {
        match self {
            Self::AppKit => 0,
            Self::UiKit => 1,
            Self::AndroidNdk => 2,
            Self::Win32 => 3,
            Self::Wayland => 4,
            Self::Xlib => 5,
        }
    }

    /// `target_os` is `std::env::consts::OS`, passed explicitly so the mapping
    /// can be unit-tested for every platform on one host.
    pub fn is_supported_on(self, target_os: &str) -> bool {
        matches!(
            (self, target_os),
            (Self::AppKit, "macos")
                | (Self::UiKit, "ios")
                | (Self::AndroidNdk, "android")
                | (Self::Win32, "windows")
                | (Self::Wayland | Self::Xlib, "linux")
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::AppKit => "AppKit",
            Self::UiKit => "UIKit",
            Self::AndroidNdk => "AndroidNdk",
            Self::Win32 => "Win32",
            Self::Wayland => "Wayland",
            Self::Xlib => "Xlib",
        }
    }
}

impl NativeSurfaceHandle {
    pub fn kind(self) -> NativeSurfaceKind {
        match self {
            Self::AppKit { .. } => NativeSurfaceKind::AppKit,
            Self::UiKit { .. } => NativeSurfaceKind::UiKit,
            Self::AndroidNdk { .. } => NativeSurfaceKind::AndroidNdk,
            Self::Win32 { .. } => NativeSurfaceKind::Win32,
            Self::Wayland { .. } => NativeSurfaceKind::Wayland,
            Self::Xlib { .. } => NativeSurfaceKind::Xlib,
        }
    }

    pub fn is_supported_on(self, target_os: &str) -> bool {
        self.kind().is_supported_on(target_os)
    }
}

/// Chosen swapchain parameters; the surface path's public configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceConfig {
    pub format: wgpu::TextureFormat,
    pub present_mode: wgpu::PresentMode,
    pub alpha_mode: wgpu::CompositeAlphaMode,
    pub usage: wgpu::TextureUsages,
    pub width: u32,
    pub height: u32,
}

impl SurfaceConfig {
    pub fn to_wgpu(&self) -> wgpu::SurfaceConfiguration {
        wgpu::SurfaceConfiguration {
            usage: self.usage,
            format: self.storage_format(),
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: self.width,
            height: self.height,
            present_mode: self.present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: self.alpha_mode,
            view_formats: self.view_formats(),
        }
    }

    /// Browser canvases offer only non-sRGB storage formats, so the sRGB render
    /// format is reached through a view format on the swapchain texture.
    #[cfg(target_arch = "wasm32")]
    fn storage_format(&self) -> wgpu::TextureFormat {
        self.format.remove_srgb_suffix()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn storage_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    fn view_formats(&self) -> Vec<wgpu::TextureFormat> {
        if self.storage_format() == self.format {
            Vec::new()
        } else {
            vec![self.format]
        }
    }
}

/// The format the renderer draws in; on wasm32 the swapchain texture is stored
/// non-sRGB and viewed as sRGB.
fn render_format(texture: &wgpu::Texture) -> wgpu::TextureFormat {
    #[cfg(target_arch = "wasm32")]
    return texture.format().add_srgb_suffix();
    #[cfg(not(target_arch = "wasm32"))]
    texture.format()
}

fn render_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        format: Some(render_format(texture)),
        ..Default::default()
    })
}

/// Native BGRA8 sRGB is preferred (the native layer order on all supported
/// platforms); RGBA8 sRGB is the only alternative. Non-sRGB formats cannot
/// carry the renderer's single hardware encode and are rejected.
pub fn choose_color_format(
    formats: &[wgpu::TextureFormat],
) -> Result<wgpu::TextureFormat, GpuError> {
    // Browser canvases list Bgra8Unorm/Rgba8Unorm; their sRGB view is the render format.
    let offered = |candidate: &wgpu::TextureFormat| {
        formats.contains(candidate)
            || (cfg!(target_arch = "wasm32") && formats.contains(&candidate.remove_srgb_suffix()))
    };
    [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ]
    .into_iter()
    .find(|candidate| offered(candidate) && validate_color_format(*candidate).is_ok())
    .ok_or_else(|| {
        GpuError(format!(
            "surface offers no BGRA8/RGBA8 sRGB format: {formats:?}"
        ))
    })
}

/// Opaque compositing is preferred; otherwise the first offered mode.
pub fn choose_alpha_mode(
    alpha_modes: &[wgpu::CompositeAlphaMode],
) -> Result<wgpu::CompositeAlphaMode, GpuError> {
    if alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        return Ok(wgpu::CompositeAlphaMode::Opaque);
    }
    alpha_modes
        .first()
        .copied()
        .ok_or_else(|| GpuError("surface offers no composite alpha mode".into()))
}

/// Fail-closed surface configuration from capability lists. `PresentMode::Fifo`
/// is the only mode guaranteed on every platform and keeps power draw stable.
pub fn choose_config(
    formats: &[wgpu::TextureFormat],
    alpha_modes: &[wgpu::CompositeAlphaMode],
    width: u32,
    height: u32,
) -> Result<SurfaceConfig, GpuError> {
    Ok(SurfaceConfig {
        format: choose_color_format(formats)?,
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: choose_alpha_mode(alpha_modes)?,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        width,
        height,
    })
}

/// Per-axis `1..=max_dimension` and a 16,777,216 pixel budget, computed without
/// overflow (the product is evaluated in `u64`).
pub fn validate_extent(width: u32, height: u32, max_dimension: u32) -> Result<(), GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError("Surface extent must be nonzero".into()));
    }
    if width > max_dimension || height > max_dimension {
        return Err(GpuError(format!(
            "Surface extent {width}x{height} exceeds max_texture_dimension_2d {max_dimension}"
        )));
    }
    if u64::from(width) * u64::from(height) > MAX_SURFACE_PIXELS {
        return Err(GpuError(format!(
            "Surface extent {width}x{height} exceeds the {MAX_SURFACE_PIXELS} pixel budget"
        )));
    }
    Ok(())
}

/// Acquire status reduced to the decisions the recovery machine makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireOutcome {
    Acquired,
    Suboptimal,
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

/// Typed acquire failure; never a panic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceAcquireError {
    /// Lost again after the single recovery reconfigure.
    Lost,
    /// Outdated again after the single recovery reconfigure.
    Outdated,
    Timeout,
    /// The window is minimized or fully occluded.
    Occluded,
    /// A validation, out-of-memory or internal error inside
    /// `get_current_texture`: `wgpu` 30.0.2 reports acquire failures only as a
    /// `Validation` status, with no dedicated out-of-memory status.
    Validation,
    /// The swapchain is gone: a `configure` failed and could not be rolled
    /// back, or the device was lost. No configure can recover this target; the
    /// host must destroy the handle and create a new one.
    Unusable,
}

impl fmt::Display for SurfaceAcquireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lost => "surface lost after one recovery configure",
            Self::Outdated => "surface outdated after one recovery configure",
            Self::Timeout => "surface acquire timed out",
            Self::Occluded => "surface is occluded",
            Self::Validation => "surface acquire raised a validation, memory or internal error",
            Self::Unusable => {
                "surface swapchain is unusable after a failed configure; recreate the handle"
            }
        })
    }
}

impl std::error::Error for SurfaceAcquireError {}

impl From<SurfaceAcquireError> for GpuError {
    fn from(value: SurfaceAcquireError) -> Self {
        Self(value.to_string())
    }
}

/// What the caller must do next for one acquire attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    /// The frame is drawable. `Suboptimal` frames are drawn and reconfigured on
    /// the NEXT acquire, while the current image is still valid.
    Draw { suboptimal: bool },
    /// Reconfigure once with the current extent, then acquire again.
    Reconfigure,
    /// Give up and report the typed error.
    Fail(SurfaceAcquireError),
}

/// Single-shot recovery state machine over `AcquireOutcome`.
/// `Lost`/`Outdated` reconfigure exactly once; a repeat failure, `Timeout`,
/// `Occluded` and `Validation` fail typed. No branch panics.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcquireRecovery {
    recovered: bool,
}

impl AcquireRecovery {
    pub fn step(&mut self, outcome: AcquireOutcome) -> RecoveryAction {
        match outcome {
            AcquireOutcome::Acquired => RecoveryAction::Draw { suboptimal: false },
            AcquireOutcome::Suboptimal => RecoveryAction::Draw { suboptimal: true },
            AcquireOutcome::Lost if !self.recovered => {
                self.recovered = true;
                RecoveryAction::Reconfigure
            }
            AcquireOutcome::Outdated if !self.recovered => {
                self.recovered = true;
                RecoveryAction::Reconfigure
            }
            AcquireOutcome::Lost => RecoveryAction::Fail(SurfaceAcquireError::Lost),
            AcquireOutcome::Outdated => RecoveryAction::Fail(SurfaceAcquireError::Outdated),
            AcquireOutcome::Timeout => RecoveryAction::Fail(SurfaceAcquireError::Timeout),
            AcquireOutcome::Occluded => RecoveryAction::Fail(SurfaceAcquireError::Occluded),
            AcquireOutcome::Validation => RecoveryAction::Fail(SurfaceAcquireError::Validation),
        }
    }
}

pub(crate) fn acquire_outcome(texture: &wgpu::CurrentSurfaceTexture) -> AcquireOutcome {
    match texture {
        wgpu::CurrentSurfaceTexture::Success(_) => AcquireOutcome::Acquired,
        wgpu::CurrentSurfaceTexture::Suboptimal(_) => AcquireOutcome::Suboptimal,
        wgpu::CurrentSurfaceTexture::Timeout => AcquireOutcome::Timeout,
        wgpu::CurrentSurfaceTexture::Occluded => AcquireOutcome::Occluded,
        wgpu::CurrentSurfaceTexture::Outdated => AcquireOutcome::Outdated,
        wgpu::CurrentSurfaceTexture::Lost => AcquireOutcome::Lost,
        wgpu::CurrentSurfaceTexture::Validation => AcquireOutcome::Validation,
    }
}

/// Swapchain operations the acquire driver needs. Implemented by
/// [`SurfaceTarget`] for real presentation and by scripted fakes in tests, so
/// configure ordering and failure handling are asserted without a native view.
pub(crate) trait SwapchainOps {
    type Image: FrameImage;
    /// Reconfigure with the current extent. **One policy for both
    /// implementations:** any failed reconfigure that cannot be rolled back is
    /// terminal and returns [`SurfaceAcquireError::Unusable`]. A retry is only
    /// correct when the swapchain is provably still configured, which a failed
    /// `configure` never guarantees (`wgpu` drops the presentation first), so
    /// nothing here retries a failed configure.
    ///
    /// Implementations must **not** poll the device here: `reconfigure_and_poll`
    /// owns the single poll for the configure boundary.
    fn reconfigure(&mut self) -> Result<(), SurfaceAcquireError>;
    fn acquire(&mut self) -> (AcquireOutcome, Option<Self::Image>);
    /// Terminal state check, evaluated before and after every wgpu call so a
    /// lost or unusable swapchain never degrades into repeated `Validation`.
    fn terminal(&self) -> Option<SurfaceAcquireError> {
        None
    }
    /// One non-blocking maintenance poll of the device, returning the loss reason.
    /// The driver calls it once per frame and once per configure boundary, so the
    /// poll count is a property of the shared orchestration, not of an
    /// implementation.
    fn poll(&mut self) -> Option<String>;
    /// Records that no later configure can help, with the reason.
    fn mark_unusable(&mut self, reason: String);
    /// The reason this call ended the swapchain, if it did.
    fn take_terminal_reason(&mut self) -> Option<String>;
}

/// What one frame does with an acquired image. `prepare` must contain everything
/// that can fail without an image, so `draw` is the only step that can strand a
/// swapchain image. `draw` receives the target's acquire state, which the frame
/// wrapper borrows so an abandoned image is recorded by the wrapper's own `Drop`.
pub(crate) trait FrameSink<T: FrameImage> {
    fn prepare(&mut self) -> Result<(), GpuError>;
    /// Presents or drops the frame. A `?` here, or a panic, unwinds through the
    /// frame's `Drop`, which records the reconfigure request.
    fn draw(&mut self, frame: FrameGuard<'_, T>) -> Result<(), GpuError>;
}

/// One presented frame over the swapchain seam. The renderer and the scripted
/// tests both run through this function, so poll counts and the post-acquire
/// failure policy are executed rather than described.
pub(crate) fn drive_frame<S, F>(
    ops: &mut S,
    sink: &mut F,
    state: &mut AcquireState,
) -> Result<(), GpuError>
where
    S: SwapchainOps,
    F: FrameSink<S::Image>,
{
    // Everything that can fail without an image runs first: a rejected frame
    // must not strand a swapchain image, because `wgpu`'s Vulkan discard is a
    // no-op at swapchain level.
    sink.prepare()?;
    let image = acquire_frame(ops, state).map_err(GpuError::from)?;
    // An abandoned frame records its own reconfigure request in `Drop`, so this
    // needs no error branch: `?` unwinds through the frame exactly as a panic
    // inside `draw` does.
    sink.draw(FrameGuard::new(image, state))?;
    // Poll 2 of 2: a device destroyed between submit and present reports loss
    // only to the owned callback, which a maintenance poll delivers.
    if let Some(reason) = ops.poll() {
        ops.mark_unusable(reason.clone());
        return Err(GpuError(format!("device lost during present: {reason}")));
    }
    Ok(())
}

/// One frame through the terminal gate: refuse before anything is prepared or
/// acquired, and adopt the driver's terminal reason afterwards without ever
/// replacing one the target already has. Both the native path and the seam call
/// this, so the "a terminal reason is preserved" rule is executed, not copied.
pub(crate) fn guarded_frame<S, F>(
    terminal: &mut TerminalState,
    ops: &mut S,
    sink: &mut F,
    state: &mut AcquireState,
) -> Result<(), GpuError>
where
    S: SwapchainOps,
    F: FrameSink<S::Image>,
{
    terminal.check()?;
    let result = drive_frame(ops, sink, state);
    if let Some(reason) = ops.take_terminal_reason() {
        terminal.set(reason);
    }
    result
}

/// Terminal outcome of one configure attempt. This is the ONE place the
/// configure-failure policy is decided, shared by the native swapchain and the
/// scripted test seam so they cannot diverge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigureVerdict {
    /// The swapchain is configured; the caller may acquire.
    Ready,
    /// Terminal: no later configure can help. `wgpu` drops the presentation
    /// *before* the HAL reconfigure, so a failed configure that cannot be rolled
    /// back leaves a swapchain whose next acquire would hit the fatal
    /// unconfigured-surface path. Never retried.
    Unusable,
}

/// Pure decision: a lost device or any configure error is terminal; only a clean
/// configure is ready. Allocation errors are ordinary configure errors here and
/// are therefore terminal too — they are not treated as loss.
pub fn configure_verdict(configure_failed: bool, device_lost: bool) -> ConfigureVerdict {
    if configure_failed || device_lost {
        ConfigureVerdict::Unusable
    } else {
        ConfigureVerdict::Ready
    }
}

/// Outcome of one configure attempt, as the resize policy sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptOutcome {
    Ok,
    /// The configure failed without confirmed device loss. `wgpu` has dropped the
    /// presentation, so this is only recoverable by re-configuring the previous
    /// extent; it is not terminal on its own.
    Failed,
    /// Confirmed device loss: no configure can help.
    DeviceLost,
}

impl fmt::Display for AttemptOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ok => "configured",
            Self::Failed => "configure failed",
            Self::DeviceLost => "device lost",
        })
    }
}

/// What a resize must do after its attempts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizePlan {
    /// The new extent is configured.
    Commit,
    /// The new extent was refused and the previous one is configured again, so
    /// the swapchain stays usable at the old extent.
    Reject,
    /// The swapchain is gone: no configure can recover it.
    Terminal,
}

/// State published after one resize policy decision. Pure, so the seam can assert
/// the exact post-conditions the real target applies without a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ResizeOutcome {
    /// Extent to publish; `None` keeps the previous configuration.
    pub extent: Option<[u32; 2]>,
    /// Whether a pending `Suboptimal` reconfigure request survives.
    pub pending_reconfigure: bool,
}

/// Maps a [`ResizePlan`] to the state a target must publish. A successful
/// rollback restores the previous extent, which already satisfies a pending
/// `Suboptimal` request, so the flag clears exactly as it does after a commit.
pub fn resize_outcome(plan: ResizePlan, pending_reconfigure: bool) -> ResizeOutcome {
    match plan {
        ResizePlan::Commit => ResizeOutcome {
            extent: None,
            pending_reconfigure: false,
        },
        // `Reject` re-configured the previous extent, so the request is satisfied.
        ResizePlan::Reject => ResizeOutcome {
            extent: None,
            pending_reconfigure: false,
        },
        ResizePlan::Terminal => ResizeOutcome {
            extent: None,
            pending_reconfigure,
        },
    }
}

/// One resize policy for every caller: a first failure is **not** terminal — it
/// is rolled back to the previous extent — and the target becomes terminal only
/// on confirmed device loss or when the rollback itself fails.
pub fn plan_resize(first: AttemptOutcome, rollback: Option<AttemptOutcome>) -> ResizePlan {
    match (first, rollback) {
        (AttemptOutcome::Ok, _) => ResizePlan::Commit,
        (AttemptOutcome::DeviceLost, _) => ResizePlan::Terminal,
        (AttemptOutcome::Failed, Some(AttemptOutcome::Ok)) => ResizePlan::Reject,
        (AttemptOutcome::Failed, _) => ResizePlan::Terminal,
    }
}

/// Configure step the resize policy drives; the real target and the scripted
/// fake both go through [`drive_resize`], so attempt order is executed, not
/// merely documented.
pub(crate) trait ConfigureOps {
    fn configure(&mut self, extent: [u32; 2]) -> AttemptOutcome;
}

/// Runs [`plan_resize`]: the new extent, then (only after a non-loss failure) the
/// previous extent. A lost device skips the rollback entirely.
pub(crate) fn drive_resize<S: ConfigureOps + ?Sized>(
    ops: &mut S,
    previous: [u32; 2],
    next: [u32; 2],
) -> ResizePlan {
    let first = ops.configure(next);
    if first != AttemptOutcome::Failed {
        return plan_resize(first, None);
    }
    let rollback = ops.configure(previous);
    plan_resize(first, Some(rollback))
}

/// Configure driver used by `SurfaceTarget::resize`: records each attempt outcome
/// and the loss reason so the caller can decide afterwards.
struct TargetAttempts<'a> {
    backend: &'a GpuBackendAdapter,
    surface: &'a wgpu::Surface<'static>,
    config: SurfaceConfig,
    attempts: Vec<AttemptOutcome>,
    lost: Option<String>,
}

impl ConfigureOps for TargetAttempts<'_> {
    fn configure(&mut self, extent: [u32; 2]) -> AttemptOutcome {
        let result = configure_once(
            &self.backend.validation,
            &self.backend.device,
            self.surface,
            self.config,
            extent,
        );
        // Resize is not a frame boundary, so it owns the one loss poll for each
        // attempt: the owned loss callback only runs during a poll, and a
        // destroyed device otherwise fails a configure without any scoped error.
        let outcome = match self.backend.device_lost() {
            Some(reason) => {
                self.lost = Some(reason);
                AttemptOutcome::DeviceLost
            }
            None if result.is_err() => AttemptOutcome::Failed,
            None => AttemptOutcome::Ok,
        };
        self.attempts.push(outcome);
        outcome
    }
}

/// The target's terminal reason, and the ONE gate every public operation passes
/// through. The first reason is kept: a later failing call cannot replace it, so
/// the host always sees why the swapchain died.
#[derive(Clone, Debug, Default)]
pub struct TerminalState {
    reason: Option<String>,
}

impl TerminalState {
    /// Reads the reason and refuses, without touching wgpu, once terminal.
    pub fn check(&self) -> Result<(), GpuError> {
        match &self.reason {
            Some(reason) => Err(GpuError(format!("surface is unusable: {reason}"))),
            None => Ok(()),
        }
    }

    /// Acquisition variant of [`Self::check`], for the typed acquire error.
    pub fn acquire_error(&self) -> Option<SurfaceAcquireError> {
        self.reason.as_ref().map(|_| SurfaceAcquireError::Unusable)
    }

    /// Records a reason only if none is recorded yet.
    pub fn set(&mut self, reason: String) {
        self.reason.get_or_insert(reason);
    }

    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    pub fn is_terminal(&self) -> bool {
        self.reason.is_some()
    }
}

/// Cross-acquire state: a `Suboptimal` or abandoned frame asks for a reconfigure
/// on the next acquire, and that request clears only after the reconfigure
/// succeeds.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcquireState {
    pub pending_reconfigure: bool,
}

impl AcquireState {
    /// One policy for every abandoned image, native or scripted: `wgpu`'s Vulkan
    /// discard is a no-op at swapchain level, so the image may never be handed
    /// out again and the next acquire must reconfigure once.
    pub(crate) fn abandon(&mut self) {
        self.pending_reconfigure = true;
    }
}

/// One acquire. A pending `Suboptimal` reconfigure runs first, then the
/// single-shot `Lost`/`Outdated` recovery machine. A failed reconfigure is
/// terminal (`Unusable`) and keeps the pending flag set, so the policy is
/// identical for scripted and native swapchains.
pub(crate) fn drive_acquire<S: SwapchainOps + ?Sized>(
    ops: &mut S,
    state: &mut AcquireState,
) -> Result<S::Image, SurfaceAcquireError> {
    // Flag-only terminal read (no poll): an already-dead swapchain must not be
    // reconfigured again just to rediscover that.
    if let Some(error) = ops.terminal() {
        return Err(error);
    }
    if state.pending_reconfigure {
        // The flag is NOT cleared here: it survives a terminal failure so the
        // host can see that the extent was never applied.
        reconfigure_and_poll(ops)?;
        state.pending_reconfigure = false;
    }
    let mut recovery = AcquireRecovery::default();
    loop {
        let (outcome, frame) = ops.acquire();
        // Also flag-only: the swapchain's `acquire` already ran this boundary's
        // single maintenance poll, so this must not poll again.
        if let Some(error) = ops.terminal() {
            return Err(error);
        }
        match recovery.step(outcome) {
            RecoveryAction::Draw { suboptimal } => {
                state.pending_reconfigure = suboptimal;
                return match frame {
                    Some(frame) => Ok(frame),
                    // Defensive: a drawable status without a frame is a wgpu bug.
                    None => Err(SurfaceAcquireError::Validation),
                };
            }
            RecoveryAction::Reconfigure => reconfigure_and_poll(ops)?,
            RecoveryAction::Fail(error) => return Err(error),
        }
    }
}

/// One acquire: the single maintenance poll for this boundary, then the recovery
/// machine. Both `SurfaceTarget::acquire_with_recovery` and `drive_frame` call
/// this, so the pre-acquire poll exists in exactly one place.
fn acquire_frame<S: SwapchainOps + ?Sized>(
    ops: &mut S,
    state: &mut AcquireState,
) -> Result<S::Image, SurfaceAcquireError> {
    // Poll 1 of 2: one maintenance pass before acquiring. It also covers the
    // acquire boundary itself, which only reads the loss flag.
    if let Some(reason) = ops.poll() {
        ops.mark_unusable(reason);
        return Err(SurfaceAcquireError::Unusable);
    }
    drive_acquire(ops, state)
}

/// Configure, then poll exactly once for that boundary.
fn reconfigure_and_poll<S: SwapchainOps + ?Sized>(ops: &mut S) -> Result<(), SurfaceAcquireError> {
    ops.reconfigure()?;
    match ops.poll() {
        Some(reason) => {
            ops.mark_unusable(reason);
            Err(SurfaceAcquireError::Unusable)
        }
        None => Ok(()),
    }
}

/// How an acquired image is presented. The native image presents to its queue;
/// the seam's image has nothing to present, so both share one frame lifecycle.
pub(crate) trait FrameImage {
    fn present(self);
}

/// A real swapchain image and the queue that presents it.
pub(crate) struct NativeImage {
    texture: wgpu::SurfaceTexture,
    queue: wgpu::Queue,
}

impl FrameImage for NativeImage {
    fn present(self) {
        self.queue.present(self.texture);
    }
}

/// An acquired image borrowed from its target.
///
/// The borrow *is* the invariant: while this value exists, no `&mut
/// SurfaceTarget` exists, so the target cannot be resized, reconfigured, acquired
/// from again, or dropped. `wgpu` drops the presentation *before* reporting
/// `PreviousOutputExists`, and the Vulkan backend then panics destroying
/// semaphores still referenced by a live texture; those calls cannot be written
/// here.
///
/// Dropping without presenting abandons the image: `wgpu`'s Vulkan discard is a
/// no-op at swapchain level, so it may never be handed out again, and `Drop` asks
/// the next acquire to reconfigure once. That covers a direct drop from the
/// public acquire path and an unwind from a panic inside a draw.
///
/// **Known limitation:** `mem::forget` skips `Drop`, so a forgotten frame is
/// still lent out when the target later drops. The Vulkan teardown may then panic
/// on the leaked image. This is undefined for the swapchain — the same property
/// `wgpu::SurfaceTexture` itself has — and safe code cannot prevent it. The
/// borrow prevents accidents, not deliberate leaks.
pub(crate) struct FrameGuard<'a, T: FrameImage> {
    image: Option<T>,
    state: &'a mut AcquireState,
}

impl<'a, T: FrameImage> FrameGuard<'a, T> {
    fn new(image: T, state: &'a mut AcquireState) -> Self {
        Self {
            image: Some(image),
            state,
        }
    }

    fn image(&self) -> &T {
        self.image.as_ref().expect("frame live")
    }

    /// Presents the frame. Consuming `self`, so it cannot be presented twice and
    /// so abandoning the image is not recorded.
    pub(crate) fn present(mut self) {
        if let Some(image) = self.image.take() {
            image.present();
        }
    }
}

impl FrameGuard<'_, NativeImage> {
    /// A fresh view for this frame only. Creating it here is what lets the raw
    /// texture stay private.
    pub fn view(&self) -> wgpu::TextureView {
        render_view(&self.image().texture.texture)
    }

    pub fn size(&self) -> [u32; 2] {
        let texture = &self.image().texture.texture;
        [texture.width(), texture.height()]
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        render_format(&self.image().texture.texture)
    }
}

impl<T: FrameImage> Drop for FrameGuard<'_, T> {
    fn drop(&mut self) {
        if self.image.take().is_some() {
            self.state.abandon();
        }
    }
}

/// The public handle on an acquired swapchain image.
///
/// The raw `wgpu::SurfaceTexture` stays private: it is `Clone`, and `discard`
/// addresses the surface by id, so a clone kept across frames could discard a
/// *newer* image. Only a view created here, the image's size and format, and
/// `present` are reachable from outside.
///
/// **Known limitation:** `mem::forget`ting this value skips `Drop` and leaves the
/// image lent out, so the swapchain teardown may panic when the target is later
/// dropped. Forgetting an acquired frame is undefined for the swapchain — the
/// same as forgetting a raw `wgpu::SurfaceTexture` — and the borrow prevents
/// accidents, not deliberate leaks.
pub struct AcquiredFrame<'a> {
    guard: FrameGuard<'a, NativeImage>,
}

impl<'a> AcquiredFrame<'a> {
    fn new(image: NativeImage, state: &'a mut AcquireState) -> Self {
        Self {
            guard: FrameGuard::new(image, state),
        }
    }

    /// A fresh view for this frame only. Creating it here is what lets the raw
    /// texture stay private.
    pub fn view(&self) -> wgpu::TextureView {
        render_view(&self.guard.image().texture.texture)
    }

    pub fn size(&self) -> [u32; 2] {
        let texture = &self.guard.image().texture.texture;
        [texture.width(), texture.height()]
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        render_format(&self.guard.image().texture.texture)
    }

    /// Presents the frame. Consuming `self`, so it cannot be presented twice.
    pub fn present(self) {
        self.guard.present();
    }
}

/// An owned, configured native surface with its swapchain parameters.
/// The host keeps the underlying view alive until this value is dropped.
///
/// An [`AcquiredFrame`] borrows this value, so a live image always ends before the
/// swapchain does. The one way around that is `mem::forget` on a frame, which
/// skips its `Drop`: forgetting an acquired frame is undefined for the swapchain
/// and may panic during Vulkan teardown. The borrow prevents accidents, not
/// deliberate leaks.
pub struct SurfaceTarget {
    surface: wgpu::Surface<'static>,
    backend: GpuBackendAdapter,
    config: SurfaceConfig,
    max_texture_dimension_2d: u32,
    state: AcquireState,
    /// The one place a terminal reason lives. `wgpu` removes the previous
    /// presentation before the HAL reconfigure, so a configure that fails without
    /// a successful rollback leaves a surface whose next acquire would hit the
    /// fatal unconfigured-surface path: nothing can recover it. Every public
    /// operation gates on this first, and the first reason is never replaced.
    terminal: TerminalState,
}

impl SurfaceTarget {
    /// Creates the surface, picks a hardware adapter that can present to it and
    /// configures an sRGB swapchain. OS/handle-kind mismatch is rejected before
    /// the handle pointer is used.
    ///
    /// # Safety
    /// `handle` must point at a live view of the matching kind that outlives the
    /// returned target and is released on the platform's UI thread (Apple). This
    /// is sufficient: an acquired frame borrows the target and cannot outlive it,
    /// so nothing keeps using the view after the target drops. The caller must
    /// also create and drop the target on the main thread there.
    #[cfg(not(target_arch = "wasm32"))]
    pub unsafe fn from_native(
        handle: NativeSurfaceHandle,
        width: u32,
        height: u32,
    ) -> Result<(GpuBackendAdapter, Self), GpuError> {
        let kind = handle.kind();
        if !kind.is_supported_on(std::env::consts::OS) {
            return Err(GpuError(format!(
                "{} surface handles are not available on {}",
                kind.name(),
                std::env::consts::OS
            )));
        }
        let (raw_window_handle, raw_display_handle) = match handle {
            NativeSurfaceHandle::AppKit { ns_view } => (
                RawWindowHandle::AppKit(AppKitWindowHandle::new(ns_view)),
                RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
            ),
            NativeSurfaceHandle::UiKit { ui_view } => (
                RawWindowHandle::UiKit(UiKitWindowHandle::new(ui_view)),
                RawDisplayHandle::UiKit(UiKitDisplayHandle::new()),
            ),
            NativeSurfaceHandle::AndroidNdk { a_native_window } => (
                RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(a_native_window)),
                RawDisplayHandle::Android(AndroidDisplayHandle::new()),
            ),
            NativeSurfaceHandle::Win32 { hwnd, hinstance } => {
                // A non-null pointer is a nonzero address.
                let address = |p: NonNull<c_void>| {
                    std::num::NonZeroIsize::new(p.as_ptr() as isize)
                        .expect("non-null pointer is nonzero")
                };
                let mut window = Win32WindowHandle::new(address(hwnd));
                // Vulkan rejects a missing HINSTANCE, so NULL means the process module.
                window.hinstance = hinstance.map(address).or_else(process_module);
                (
                    RawWindowHandle::Win32(window),
                    RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
                )
            }
            NativeSurfaceHandle::Wayland { surface, display } => (
                RawWindowHandle::Wayland(WaylandWindowHandle::new(surface)),
                RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display)),
            ),
            NativeSurfaceHandle::Xlib { window, display } => (
                RawWindowHandle::Xlib(XlibWindowHandle::new(window)),
                RawDisplayHandle::Xlib(XlibDisplayHandle::new(Some(display), 0)),
            ),
        };
        let instance = GpuBackendAdapter::instance();
        // SAFETY: the caller guarantees the raw handles are valid and outlive the
        // surface, which is owned by 'static for exactly that reason.
        let surface: wgpu::Surface<'static> = unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_display_handle),
                raw_window_handle,
            })
        }
        .map_err(|e| GpuError(format!("native surface creation failed: {e}")))?;
        pollster::block_on(Self::from_surface(instance, surface, width, height))
    }

    /// Browser path: a swapchain on the host page's `<canvas>`. The canvas is
    /// reference-counted by the browser, so unlike `from_native` this is safe and
    /// never crosses the C ABI.
    #[cfg(target_arch = "wasm32")]
    pub async fn from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> Result<(GpuBackendAdapter, Self), GpuError> {
        let instance = GpuBackendAdapter::instance();
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| GpuError(format!("canvas surface creation failed: {e}")))?;
        Self::from_surface(instance, surface, width, height).await
    }

    async fn from_surface(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<(GpuBackendAdapter, Self), GpuError> {
        let backend = GpuBackendAdapter::new_for_surface_async(&instance, &surface).await?;
        let max_texture_dimension_2d = backend.adapter.limits().max_texture_dimension_2d;
        validate_extent(width, height, max_texture_dimension_2d)?;
        let capabilities = surface.get_capabilities(&backend.adapter);
        let config = choose_config(
            &capabilities.formats,
            &capabilities.alpha_modes,
            width,
            height,
        )?;
        let mut target = Self {
            surface,
            backend: backend.clone(),
            config,
            max_texture_dimension_2d,
            state: AcquireState::default(),
            terminal: TerminalState::default(),
        };
        target.configure(config)?;
        Ok((backend, target))
    }

    pub fn backend(&self) -> &GpuBackendAdapter {
        &self.backend
    }

    pub fn config(&self) -> SurfaceConfig {
        self.config
    }

    pub fn extent(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    /// A `Suboptimal` or abandoned image asks for a reconfigure at the start of
    /// the NEXT acquire, so no valid image is discarded.
    pub fn pending_reconfigure(&self) -> bool {
        self.state.pending_reconfigure
    }

    /// Why the swapchain can no longer be used: a configure and its rollback both
    /// failed, or the device was lost. Once set, every operation returns it.
    pub fn unusable(&self) -> Option<&str> {
        self.terminal.reason()
    }

    /// Refuses every later operation once terminal, before any preparation or
    /// wgpu call, with the reason that ended the swapchain.
    pub fn ensure_usable(&self) -> Result<(), GpuError> {
        self.terminal.check()
    }

    /// Reconfigures at a new extent.
    ///
    /// **What "all-or-nothing" covers:** the extent is validated, device loss is
    /// judged, and the previous configuration is restored if the new one fails,
    /// so the caller publishes new attachments, picker and extent only when this
    /// returns `Ok`. A first failed configure is *not* terminal: `wgpu` dropped
    /// the presentation, so the policy re-configures the previous extent and the
    /// target stays usable at that extent. Only confirmed device loss, or a
    /// rollback that actually ran and also failed, makes the target permanently
    /// unusable ([`Self::unusable`]).
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        self.terminal.check()?;
        validate_extent(width, height, self.max_texture_dimension_2d)?;
        // Loss is judged before the same-size fast path, so a loss observed by an
        // earlier frame is reported by an otherwise no-op resize too.
        if let Some(reason) = self.backend.is_lost() {
            let failure = format!("device lost: {reason}");
            self.terminal.set(failure.clone());
            return Err(GpuError(failure));
        }
        if [width, height] == self.extent() {
            return Ok(());
        }
        let previous = self.config;
        // First attempt, then (only for a non-loss failure) the rollback, driven
        // by the shared `drive_resize`/`plan_resize` policy the seam tests cover.
        let mut ops = TargetAttempts {
            backend: &self.backend,
            surface: &self.surface,
            config: self.config,
            attempts: Vec::with_capacity(2),
            lost: None,
        };
        let plan = drive_resize(&mut ops, [previous.width, previous.height], [width, height]);
        let TargetAttempts { attempts, lost, .. } = ops;
        let outcome = resize_outcome(plan, self.state.pending_reconfigure);
        if let Some(reason) = lost {
            self.terminal.set(format!("device lost: {reason}"));
        }
        match plan {
            ResizePlan::Commit => {
                self.config = SurfaceConfig {
                    width,
                    height,
                    ..previous
                };
                self.state.pending_reconfigure = outcome.pending_reconfigure;
                Ok(())
            }
            ResizePlan::Reject => {
                // A successful rollback leaves the old extent configured, so a
                // pending request is already satisfied (see `resize_outcome`);
                // keeping it would reconfigure for nothing.
                self.state.pending_reconfigure = outcome.pending_reconfigure;
                Err(GpuError(format!(
                    "surface resize to {width}x{height} failed ({}); the previous {}x{} \
                     configuration was restored",
                    attempts[0], previous.width, previous.height
                )))
            }
            ResizePlan::Terminal => {
                let reason = match attempts.get(1) {
                    Some(rollback) => format!(
                        "resize to {width}x{height} failed ({}) and the rollback also failed \
                         ({rollback})",
                        attempts[0]
                    ),
                    None => format!("resize to {width}x{height} failed ({})", attempts[0]),
                };
                self.terminal.set(reason.clone());
                Err(GpuError(format!(
                    "surface resize failed and the swapchain is unusable ({reason}); destroy this \
                     handle and create a new one"
                )))
            }
        }
    }

    fn attempt(&self, extent: [u32; 2]) -> AttemptOutcome {
        let result = configure_once(
            &self.backend.validation,
            &self.backend.device,
            &self.surface,
            self.config,
            extent,
        );
        // Same single poll per attempt the resize policy relies on.
        if self.backend.is_lost().is_some() {
            return AttemptOutcome::DeviceLost;
        }
        match result {
            Ok(()) => AttemptOutcome::Ok,
            Err(_) => AttemptOutcome::Failed,
        }
    }

    /// Configure with no previous extent to fall back to (initial configure and
    /// `Suboptimal` reconfigure), so any failure is terminal.
    fn configure(&mut self, config: SurfaceConfig) -> Result<(), GpuError> {
        self.terminal.check()?;
        match self.attempt([config.width, config.height]) {
            AttemptOutcome::Ok => Ok(()),
            AttemptOutcome::DeviceLost => {
                let failure = format!(
                    "surface configure failed: device lost: {}",
                    self.backend.device_lost().unwrap_or_default()
                );
                self.terminal.set(failure.clone());
                Err(GpuError(failure))
            }
            AttemptOutcome::Failed => {
                let failure = "surface configure failed".to_string();
                self.terminal.set(failure.clone());
                Err(GpuError(failure))
            }
        }
    }

    /// Acquire with at most one recovery reconfigure. `Suboptimal` frames are
    /// returned for drawing; the reconfigure happens on the next acquire and the
    /// pending request clears only after that configure succeeds. The returned
    /// frame borrows this target, so no resize, configure or second acquire can
    /// happen while the image is live.
    pub fn acquire_with_recovery(&mut self) -> Result<AcquiredFrame<'_>, SurfaceAcquireError> {
        let Self {
            surface,
            backend,
            config,
            state,
            terminal,
            ..
        } = self;
        if terminal.is_terminal() {
            return Err(SurfaceAcquireError::Unusable);
        }
        let mut ops = NativeSwapchain::new(
            surface,
            backend,
            *config,
            terminal.reason().map(str::to_owned),
        );
        let image = acquire_frame(&mut ops, state).inspect_err(|_| {
            if let Some(reason) = ops.take_terminal_reason() {
                terminal.set(reason);
            }
        })?;
        Ok(AcquiredFrame::new(image, state))
    }

    /// One presented frame, driven by the shared [`drive_frame`]. `sink` does
    /// everything that can fail before the image exists, then draws and presents.
    pub(crate) fn present_frame<F>(&mut self, sink: &mut F) -> Result<(), GpuError>
    where
        F: FrameSink<NativeImage>,
    {
        let Self {
            surface,
            backend,
            config,
            state,
            terminal,
            ..
        } = self;
        let mut ops = NativeSwapchain::new(
            surface,
            backend,
            *config,
            terminal.reason().map(str::to_owned),
        );
        guarded_frame(terminal, &mut ops, sink, state)
    }
}

/// The ONE place a configure verdict becomes either success or a recorded
/// terminal reason. Native and scripted swapchains both call it, so a failure can
/// never be reported without persisting why, and the first reason wins exactly as
/// it does on [`SurfaceTarget`].
pub(crate) fn record_configure_verdict(
    terminal: &mut Option<String>,
    verdict: ConfigureVerdict,
    reason: &str,
) -> Result<(), SurfaceAcquireError> {
    match verdict {
        ConfigureVerdict::Ready => Ok(()),
        ConfigureVerdict::Unusable => {
            terminal.get_or_insert_with(|| reason.to_string());
            Err(SurfaceAcquireError::Unusable)
        }
    }
}

/// One `Surface::configure` call, wrapped in the three error-class scopes and
/// nothing else. It is given the device and surface only — never the backend —
/// so this boundary *cannot* poll: loss is `reconfigure_and_poll`'s single poll,
/// which is what keeps the count at one per configure for native and scripted
/// swapchains alike.
fn configure_once(
    validation: &ValidationLog,
    device: &wgpu::Device,
    surface: &wgpu::Surface<'static>,
    current: SurfaceConfig,
    extent: [u32; 2],
) -> std::result::Result<(), String> {
    let config = SurfaceConfig {
        width: extent[0],
        height: extent[1],
        ..current
    };
    validation
        .scopes(device, 3, || surface.configure(device, &config.to_wgpu()))
        .map_err(|error| error.to_string())
}

/// Real swapchain operations for [`drive_acquire`]. Every wgpu call is wrapped
/// in the three error-class scopes plus a device-loss check, and acquire errors
/// are judged from a local mark so a stale log entry never fails a good frame.
struct NativeSwapchain<'a> {
    surface: &'a wgpu::Surface<'static>,
    queue: &'a wgpu::Queue,
    backend: &'a GpuBackendAdapter,
    config: SurfaceConfig,
    /// Seeded from the target; the driver reads it and never overwrites it.
    terminal: Option<String>,
    mark: usize,
}

impl<'a> NativeSwapchain<'a> {
    /// Every driver call is seeded from the target's terminal reason, so a
    /// temporary swapchain can never start out believing a dead one is fresh.
    fn new(
        surface: &'a wgpu::Surface<'static>,
        backend: &'a GpuBackendAdapter,
        config: SurfaceConfig,
        terminal: Option<String>,
    ) -> Self {
        Self {
            surface,
            queue: &backend.queue,
            backend,
            config,
            terminal,
            mark: backend.validation.mark(),
        }
    }

    fn configure(&mut self) -> Result<(), SurfaceAcquireError> {
        if self.terminal.is_some() {
            return Err(SurfaceAcquireError::Unusable);
        }
        let result = configure_once(
            &self.backend.validation,
            &self.backend.device,
            self.surface,
            self.config,
            [self.config.width, self.config.height],
        );
        // Loss for this boundary is the driver's poll (see `reconfigure_and_poll`),
        // so a configure that returned `Ok` on a destroyed device is caught there
        // and a failed one is recorded here, never both polling.
        let reason = match &result {
            Ok(()) => "configure failed".to_string(),
            Err(error) => format!("configure failed: {error}"),
        };
        record_configure_verdict(
            &mut self.terminal,
            configure_verdict(result.is_err(), false),
            &reason,
        )
    }
}

impl SwapchainOps for NativeSwapchain<'_> {
    type Image = NativeImage;

    fn mark_unusable(&mut self, reason: String) {
        self.terminal.get_or_insert(reason);
    }

    fn take_terminal_reason(&mut self) -> Option<String> {
        self.terminal.clone()
    }
    fn reconfigure(&mut self) -> Result<(), SurfaceAcquireError> {
        self.configure()
    }

    fn terminal(&self) -> Option<SurfaceAcquireError> {
        // Flag only: `acquire` and `configure` already ran the single poll for
        // this boundary, so this must not poll again.
        self.terminal
            .is_some()
            .then_some(SurfaceAcquireError::Unusable)
    }

    fn poll(&mut self) -> Option<String> {
        self.backend.is_lost()
    }

    fn acquire(&mut self) -> (AcquireOutcome, Option<Self::Image>) {
        let mark = self.mark;
        let acquired = self.backend.validation.scopes(&self.backend.device, 3, || {
            self.surface.get_current_texture()
        });
        let last_errors = self.backend.validation.errors_since(mark);
        // No poll here: the caller's pre-acquire poll already ran the one
        // maintenance pass for this boundary, and `terminal()` reads its flag.
        match acquired {
            Ok(
                status @ (wgpu::CurrentSurfaceTexture::Success(_)
                | wgpu::CurrentSurfaceTexture::Suboptimal(_)),
            ) => {
                let outcome = acquire_outcome(&status);
                // An uncaptured error during this acquire fails this frame even
                // when the status claims success.
                if last_errors > 0 {
                    return (AcquireOutcome::Validation, None);
                }
                let texture = match status {
                    wgpu::CurrentSurfaceTexture::Success(texture)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
                    _ => unreachable!("matched above"),
                };
                (
                    outcome,
                    Some(NativeImage {
                        texture,
                        queue: self.queue.clone(),
                    }),
                )
            }
            Ok(status) => (acquire_outcome(&status), None),
            Err(_) => (AcquireOutcome::Validation, None),
        }
    }
}

#[cfg(test)]
#[path = "surface_tests.rs"]
mod tests;
