// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed backend selection (Metal, DX12, Vulkan, browser WebGPU) and
//! diagnostic capture.

use std::fmt;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct GpuError(pub String);

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

#[derive(Clone, Debug)]
pub struct ValidationMessage {
    pub message_type: wgpu::CompilationMessageType,
    pub message: String,
}

/// A diagnostic allocation probe observed a scoped error. **Not** loss: `wgpu`
/// 30.0.2 treats out-of-memory as non-fatal and recoverable, and loss never
/// reaches an error scope, so this must never mark a live swapchain unusable.
#[derive(Clone, Debug)]
pub struct AllocationProbeError(pub String);

impl fmt::Display for AllocationProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "diagnostic allocation probe failed (not device loss): {}",
            self.0
        )
    }
}

impl std::error::Error for AllocationProbeError {}

/// Captures uncaptured device errors, scoped validation errors, shader
/// diagnostics and device-loss reports (which no error scope can observe).
#[derive(Clone, Debug, Default)]
pub struct ValidationLog(Arc<Mutex<LogState>>);

#[derive(Debug, Default)]
struct LogState {
    messages: Vec<ValidationMessage>,
    lost: Option<String>,
}

impl ValidationLog {
    fn record(&self, message_type: wgpu::CompilationMessageType, message: String) {
        self.0
            .lock()
            .expect("validation log poisoned")
            .messages
            .push(ValidationMessage {
                message_type,
                message,
            });
    }

    pub fn messages(&self) -> Vec<ValidationMessage> {
        self.0
            .lock()
            .expect("validation log poisoned")
            .messages
            .clone()
    }

    pub fn errors(&self) -> usize {
        self.messages()
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
            .count()
    }

    pub fn warnings(&self) -> usize {
        self.messages()
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Warning)
            .count()
    }

    /// Native: waits for the scope. wasm32 cannot block on a browser promise, so
    /// the error is recorded in this log once the promise settles and the call
    /// returns `None` immediately.
    #[cfg(not(target_arch = "wasm32"))]
    fn pop(&self, scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
        pollster::block_on(scope.pop())
    }

    #[cfg(target_arch = "wasm32")]
    fn pop(&self, scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
        let log = self.clone();
        let pending = scope.pop();
        wasm_bindgen_futures::spawn_local(async move {
            if let Some(error) = pending.await {
                log.record(wgpu::CompilationMessageType::Error, error.to_string());
            }
        });
        None
    }

    pub fn scoped<T>(
        &self,
        device: &wgpu::Device,
        operation: impl FnOnce() -> T,
    ) -> Result<T, GpuError> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = operation();
        if let Some(error) = self.pop(scope) {
            let message = error.to_string();
            self.record(wgpu::CompilationMessageType::Error, message.clone());
            return Err(GpuError(message));
        }
        Ok(result)
    }

    /// Total recorded messages, used to judge only the errors a single
    /// operation produced instead of the whole process history.
    pub fn mark(&self) -> usize {
        self.0
            .lock()
            .expect("validation log poisoned")
            .messages
            .len()
    }

    /// Messages recorded since `mark()`.
    pub fn since(&self, mark: usize) -> Vec<ValidationMessage> {
        let log = self.0.lock().expect("validation log poisoned");
        log.messages
            .get(mark..)
            .map(<[ValidationMessage]>::to_vec)
            .unwrap_or_default()
    }

    /// Errors recorded since `mark()`.
    pub fn errors_since(&self, mark: usize) -> usize {
        self.since(mark)
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
            .count()
    }

    /// Pops `depth` error scopes pushed in this order and returns the first
    /// captured error. `Validation` alone would miss `OutOfMemory` and
    /// `Internal`, which use their own filters, while a device-lost failure never
    /// reaches a scope at all (see [`ValidationLog::device_lost`] and
    /// [`GpuBackendAdapter::is_lost`]).
    pub fn scopes<T>(
        &self,
        device: &wgpu::Device,
        depth: usize,
        operation: impl FnOnce() -> T,
    ) -> Result<T, GpuError> {
        let scopes: Vec<_> = [
            wgpu::ErrorFilter::Validation,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Internal,
        ]
        .into_iter()
        .take(depth)
        .map(|filter| device.push_error_scope(filter))
        .collect();
        let result = operation();
        let mut failure = None;
        for scope in scopes.into_iter().rev() {
            if let Some(error) = self.pop(scope) {
                failure.get_or_insert(error);
            }
        }
        match failure {
            Some(error) => Err(GpuError(error.to_string())),
            None => Ok(result),
        }
    }

    /// All three scopes plus loss, for staged allocations that must publish
    /// nothing on failure. Loss comes from `is_lost` (one maintenance poll and
    /// the owned callback); it is judged before and after the operation, and an
    /// allocation error is returned as an error, never as loss.
    pub fn scopes_checked<T>(
        backend: &GpuBackendAdapter,
        operation: impl FnOnce() -> T,
    ) -> Result<T, GpuError> {
        if let Some(reason) = backend.is_lost() {
            return Err(GpuError(format!("device lost: {reason}")));
        }
        let result = backend.validation.scopes(&backend.device, 3, operation)?;
        match backend.is_lost() {
            Some(reason) => Err(GpuError(format!("device lost: {reason}"))),
            None => Ok(result),
        }
    }

    /// Why the device was lost, once it reported loss. Loss is delivered only
    /// to the device-lost callback, so it must be tracked separately from errors.
    pub fn device_lost(&self) -> Option<String> {
        self.0.lock().expect("validation log poisoned").lost.clone()
    }

    fn mark_lost(&self, message: String) {
        let mut log = self.0.lock().expect("validation log poisoned");
        log.lost.get_or_insert(message);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn compilation_info(&self, shader: &wgpu::ShaderModule) {
        for message in pollster::block_on(shader.get_compilation_info()).messages {
            self.record(message.message_type, message.message);
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn compilation_info(&self, shader: &wgpu::ShaderModule) {
        let log = self.clone();
        let pending = shader.get_compilation_info();
        wasm_bindgen_futures::spawn_local(async move {
            for message in pending.await.messages {
                log.record(message.message_type, message.message);
            }
        });
    }
}

#[derive(Clone, Debug)]
pub struct AdapterReport {
    pub name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub driver_info: String,
    pub depth32_stencil8: bool,
    pub max_texture_dimension_2d: u32,
    pub max_bind_groups: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub min_uniform_buffer_offset_alignment: u32,
}

impl fmt::Display for AdapterReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}; backend={:?}; device_type={:?}; driver={}; driver_info={}; depth32_stencil8={}; max_texture_dimension_2d={}; max_bind_groups={}; max_uniform_buffer_binding_size={}; max_storage_buffer_binding_size={}; min_uniform_buffer_offset_alignment={}",
            self.name,
            self.backend,
            self.device_type,
            self.driver,
            self.driver_info,
            self.depth32_stencil8,
            self.max_texture_dimension_2d,
            self.max_bind_groups,
            self.max_uniform_buffer_binding_size,
            self.max_storage_buffer_binding_size,
            self.min_uniform_buffer_offset_alignment
        )
    }
}

/// Adapter, device and queue selected by the hardware policy, plus the shared
/// validation log and device-loss flag.
///
/// # Device loss is best-effort, not guaranteed
///
/// This crate registers a device-lost callback at construction and records it in
/// [`ValidationLog`]; [`is_lost`](Self::is_lost) is the single source of truth and
/// it runs one non-blocking maintenance poll because `wgpu` delivers that
/// callback only from `maintain`.
///
/// The `device` field is **public**, so any holder of a `wgpu::Device` clone can
/// install its own callback and silence ours. When that happens a later
/// `Device::destroy()` is not observable through `is_lost`, and this crate does
/// not claim otherwise: there is no supported way to detect a replaced callback,
/// and no allocation-based probe in any frame path (an out-of-memory or other
/// allocation error in `wgpu` 30.0.2 is non-fatal, so it would be a false
/// positive). Callers that share the device must not replace the callback if
/// they want loss to be reported.
#[derive(Clone)]
pub struct GpuBackendAdapter {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub report: AdapterReport,
    pub validation: ValidationLog,
}

impl GpuBackendAdapter {
    /// Blocking constructor for native targets; wasm32 must use [`new_async`](Self::new_async).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self, GpuError> {
        let instance = Self::instance();
        let adapter = select_adapter(&instance, None).await?;
        Self::from_adapter(instance, adapter).await
    }

    /// Surface path: the same hardware-adapter policy, still requiring that the
    /// chosen adapter can present to `surface`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_for_surface(
        instance: &wgpu::Instance,
        surface: &wgpu::Surface<'_>,
    ) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_for_surface_async(instance, surface))
    }

    pub async fn new_for_surface_async(
        instance: &wgpu::Instance,
        surface: &wgpu::Surface<'_>,
    ) -> Result<Self, GpuError> {
        let adapter = select_adapter(instance, Some(surface)).await?;
        Self::from_adapter(instance.clone(), adapter).await
    }

    /// Instance without a display handle (the surface supplies its own raw
    /// handles), limited to the backends of the compile target.
    pub fn instance() -> wgpu::Instance {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = target_backends();
        wgpu::Instance::new(descriptor)
    }

    /// The recorded loss reason, without running maintenance. Prefer
    /// [`is_lost`](Self::is_lost) at a boundary.
    pub fn device_lost(&self) -> Option<String> {
        self.validation.device_lost()
    }

    /// The single source of truth for device loss: one non-blocking maintenance
    /// poll (so the library-owned device-lost callback, which `wgpu` delivers
    /// only from `maintain`, has run) followed by the recorded flag.
    ///
    /// Loss detection is **best-effort, not guaranteed**: the callback is
    /// registered by this crate and a later `Device::destroy()` is delivered to
    /// it from `maintain`, but the `pub device` field means any holder of a
    /// `wgpu::Device` clone can install its own callback and silence ours. Loss
    /// is therefore never inferred from anything else — an allocation error such
    /// as out-of-memory is non-fatal in `wgpu` 30.0.2 and is reported as a normal
    /// scoped error, never as loss.
    pub fn is_lost(&self) -> Option<String> {
        if let Err(e) = self.device.poll(wgpu::PollType::Poll) {
            // A failing poll is not proof of loss; only the callback is.
            self.validation.record(
                wgpu::CompilationMessageType::Warning,
                format!("device poll: {e}"),
            );
        }
        self.device_lost()
    }

    /// Diagnostic only, never called from a frame path: allocates and destroys a
    /// 4-byte buffer under the three scopes.
    ///
    /// The contract is narrow — `Ok` means **no scoped error was observed**, and
    /// `Err` means one was. It says **nothing** about device loss: `wgpu` 30.0.2
    /// treats out-of-memory as a non-fatal, recoverable error, and loss never
    /// reaches an error scope at all. Loss is [`is_lost`](Self::is_lost) only.
    pub fn probe_allocation(&self) -> Result<(), AllocationProbeError> {
        let result = self.validation.scopes(&self.device, 3, || {
            let probe = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("diagnostic allocation probe"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            probe.destroy();
        });
        match result {
            Ok(()) => Ok(()),
            Err(error) => Err(AllocationProbeError(error.0)),
        }
    }

    async fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
    ) -> Result<Self, GpuError> {
        let info = adapter.get_info();
        let supported = adapter.limits();
        let limits = wgpu::Limits::defaults().or_worse_values_from(&supported);
        let features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("BC Viewport"),
                required_features: features,
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError(e.to_string()))?;
        let validation = ValidationLog::default();
        let log = validation.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            log.record(wgpu::CompilationMessageType::Error, error.to_string());
        }));
        // Device loss never reaches an error scope or the uncaptured handler.
        let lost = validation.clone();
        device.set_device_lost_callback(move |reason, message| {
            lost.mark_lost(format!("{reason:?}: {message}"));
        });
        let report = AdapterReport {
            name: info.name,
            backend: info.backend,
            device_type: info.device_type,
            driver: info.driver,
            driver_info: info.driver_info,
            depth32_stencil8: features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8),
            max_texture_dimension_2d: supported.max_texture_dimension_2d,
            max_bind_groups: supported.max_bind_groups,
            max_uniform_buffer_binding_size: supported.max_uniform_buffer_binding_size,
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            min_uniform_buffer_offset_alignment: supported.min_uniform_buffer_offset_alignment,
        };
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            report,
            validation,
        })
    }
}

/// Backends compiled into the instance for this target. Apple release builds
/// are Metal-only; the crate's own tests may also select Vulkan (MoltenVK).
const fn target_backends() -> wgpu::Backends {
    if cfg!(target_arch = "wasm32") {
        wgpu::Backends::BROWSER_WEBGPU
    } else if cfg!(target_vendor = "apple") {
        if cfg!(test) {
            wgpu::Backends::METAL.union(wgpu::Backends::VULKAN)
        } else {
            wgpu::Backends::METAL
        }
    } else if cfg!(target_os = "windows") {
        wgpu::Backends::DX12.union(wgpu::Backends::VULKAN)
    } else {
        wgpu::Backends::VULKAN
    }
}

/// The one hardware-adapter policy, in priority order: Metal hardware on
/// Apple, DX12 then Vulkan 1.1+ hardware on Windows, Vulkan 1.1+ hardware
/// elsewhere; the test-only `BC_VIEWPORT_TEST_BACKEND=vulkan` selector keeps
/// working. When a surface is supplied it must additionally be presentable.
/// Software adapters (WARP, llvmpipe) are never selected on native targets.
#[cfg(not(target_arch = "wasm32"))]
async fn select_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, GpuError> {
    // Release builds: Metal on Apple. Only the crate's own test builds may
    // select Vulkan (MoltenVK) on Apple, via `BC_VIEWPORT_TEST_BACKEND=vulkan`;
    // the non-test code path is unchanged.
    #[cfg(test)]
    let test_vulkan =
        std::env::var("BC_VIEWPORT_TEST_BACKEND").is_ok_and(|value| value == "vulkan");
    #[cfg(not(test))]
    let test_vulkan = false;
    let order: &[wgpu::Backend] = if cfg!(target_vendor = "apple") && !test_vulkan {
        &[wgpu::Backend::Metal]
    } else if cfg!(target_os = "windows") {
        &[wgpu::Backend::Dx12, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan]
    };
    let adapters = instance.enumerate_adapters(target_backends()).await;
    for &preferred in order {
        let found = adapters.iter().find(|a| {
            let info = a.get_info();
            let hardware = info.backend == preferred
                && matches!(
                    info.device_type,
                    wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
                );
            #[cfg(any(not(target_vendor = "apple"), test))]
            let hardware = hardware
                && (preferred != wgpu::Backend::Vulkan || verify_vulkan_version(a).is_ok());
            hardware && surface.is_none_or(|s| a.is_surface_supported(s))
        });
        if let Some(adapter) = found {
            return Ok(adapter.clone());
        }
    }
    Err(GpuError(format!("No hardware {order:?} adapter")))
}

/// Browser WebGPU: the browser owns adapter choice, so ask for the
/// high-performance adapter that can present to `surface`.
#[cfg(target_arch = "wasm32")]
async fn select_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, GpuError> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(|e| GpuError(format!("No WebGPU adapter: {e}")))
}

#[cfg(all(not(target_arch = "wasm32"), any(not(target_vendor = "apple"), test)))]
fn verify_vulkan_version(adapter: &wgpu::Adapter) -> Result<(), GpuError> {
    let version = vulkan_api_version(adapter)
        .ok_or_else(|| GpuError("Vulkan HAL adapter unavailable".into()))?;
    check_vulkan_api_version(version)
}

/// Packed Vulkan API version, absent for non-Vulkan adapters.
#[cfg(all(not(target_arch = "wasm32"), any(not(target_vendor = "apple"), test)))]
fn vulkan_api_version(adapter: &wgpu::Adapter) -> Option<u32> {
    // SAFETY: The HAL object is only read and is not retained past this call.
    // No raw resource is destroyed or mutated.
    unsafe {
        adapter
            .as_hal::<wgpu::hal::api::Vulkan>()
            .map(|hal| hal.physical_device_capabilities().properties().api_version)
    }
}

#[cfg(all(not(target_arch = "wasm32"), any(not(target_vendor = "apple"), test)))]
fn check_vulkan_api_version(version: u32) -> Result<(), GpuError> {
    // Vulkan's packed version fields exclude the variant and patch from comparison.
    let major = (version >> 22) & 0x7f;
    let minor = (version >> 12) & 0x3ff;
    let patch = version & 0xfff;
    if (major, minor) < (1, 1) {
        return Err(GpuError(format!(
            "Vulkan API version {major}.{minor}.{patch} is below 1.1"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_adapter_report() {
        let backend = GpuBackendAdapter::new().expect("hardware GPU required");
        println!("{}", backend.report);
        if backend.report.backend == wgpu::Backend::Metal {
            assert_eq!(
                verify_vulkan_version(&backend.adapter)
                    .unwrap_err()
                    .to_string(),
                "Vulkan HAL adapter unavailable"
            );
        } else {
            // Runtime check on a real Vulkan adapter (MoltenVK under the test selector).
            verify_vulkan_version(&backend.adapter).expect("Vulkan >= 1.1");
            println!(
                "Vulkan API version: {:#x}",
                vulkan_api_version(&backend.adapter).expect("Vulkan HAL adapter available")
            );
        }
        assert_eq!(backend.validation.errors(), 0);
        assert_eq!(backend.validation.warnings(), 0);
    }

    #[test]
    fn vulkan_version_decode_and_compare() {
        let encode = |major: u32, minor: u32, patch: u32| (major << 22) | (minor << 12) | patch;
        assert_eq!(
            check_vulkan_api_version(encode(1, 0, 257))
                .unwrap_err()
                .to_string(),
            "Vulkan API version 1.0.257 is below 1.1"
        );
        assert!(check_vulkan_api_version(encode(1, 1, 0)).is_ok());
        assert!(check_vulkan_api_version(encode(1, 3, 296)).is_ok());
        assert!(check_vulkan_api_version((1 << 29) | encode(1, 0, 0)).is_err());
    }

    /// `Device::destroy()` only clears the device's validity flag; wgpu delivers
    /// the lost callback from `maintain` (a poll), and `DeviceError::Lost` goes to
    /// that callback instead of any error scope. So loss must be judged through
    /// `is_lost`, which maintains first; the raw flag alone is not a health check.
    #[test]
    fn destroyed_device_is_detected_by_is_lost_via_maintenance() {
        let backend = GpuBackendAdapter::new().expect("hardware GPU required");
        assert!(backend.is_lost().is_none(), "a fresh device is not lost");

        backend.device.destroy();

        let reason = backend
            .is_lost()
            .expect("destroyed device must be detected");
        assert!(!reason.is_empty());
    }

    /// The diagnostic probe reports only "a scoped error was observed" and says
    /// nothing about loss: an allocation failure is non-fatal in wgpu 30.0.2 and
    /// must never mark a healthy device lost.
    #[test]
    fn allocation_probe_error_is_not_loss() {
        let backend = GpuBackendAdapter::new().expect("hardware GPU required");
        // A healthy device accepts the probe, and an OOM-sized request fails as a
        // probe error without ever setting the loss flag.
        backend
            .probe_allocation()
            .expect("healthy device allocates");
        let huge = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oversized probe"),
            size: backend.device.limits().max_buffer_size.saturating_mul(4),
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        huge.destroy();
        assert!(
            backend.is_lost().is_none(),
            "an allocation error is non-fatal and must not become loss"
        );
        // The probe is a pure diagnostic: it never records loss itself.
        assert!(backend.probe_allocation().is_ok());
        assert!(backend.device_lost().is_none());
    }
}
