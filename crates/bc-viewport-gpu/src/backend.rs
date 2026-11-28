// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed native backend selection and diagnostic capture.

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

/// Captures uncaptured device errors, scoped validation errors, and shader diagnostics.
#[derive(Clone, Debug, Default)]
pub struct ValidationLog(Arc<Mutex<Vec<ValidationMessage>>>);

impl ValidationLog {
    fn record(&self, message_type: wgpu::CompilationMessageType, message: String) {
        self.0
            .lock()
            .expect("validation log poisoned")
            .push(ValidationMessage {
                message_type,
                message,
            });
    }

    pub fn messages(&self) -> Vec<ValidationMessage> {
        self.0.lock().expect("validation log poisoned").clone()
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

    pub fn scoped<T>(
        &self,
        device: &wgpu::Device,
        operation: impl FnOnce() -> T,
    ) -> Result<T, GpuError> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = operation();
        if let Some(error) = pollster::block_on(scope.pop()) {
            let message = error.to_string();
            self.record(wgpu::CompilationMessageType::Error, message.clone());
            return Err(GpuError(message));
        }
        Ok(result)
    }

    pub fn compilation_info(&self, shader: &wgpu::ShaderModule) {
        for message in pollster::block_on(shader.get_compilation_info()).messages {
            self.record(message.message_type, message.message);
        }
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
    pub fn new() -> Result<Self, GpuError> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        // Release builds: Metal on Apple, Vulkan elsewhere. Only the crate's own
        // test builds may select Vulkan (MoltenVK) on Apple, via
        // `BC_VIEWPORT_TEST_BACKEND=vulkan`; the non-test code path is unchanged.
        #[cfg(test)]
        let test_vulkan =
            std::env::var("BC_VIEWPORT_TEST_BACKEND").is_ok_and(|value| value == "vulkan");
        #[cfg(not(test))]
        let test_vulkan = false;
        let (mask, preferred) = if cfg!(target_vendor = "apple") && !test_vulkan {
            (wgpu::Backends::METAL, wgpu::Backend::Metal)
        } else {
            (wgpu::Backends::VULKAN, wgpu::Backend::Vulkan)
        };
        let adapter = pollster::block_on(instance.enumerate_adapters(mask))
            .into_iter()
            .find(|a| {
                let info = a.get_info();
                let hardware = info.backend == preferred
                    && matches!(
                        info.device_type,
                        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
                    );
                #[cfg(any(not(target_vendor = "apple"), test))]
                let hardware = hardware
                    && (preferred != wgpu::Backend::Vulkan || verify_vulkan_version(a).is_ok());
                hardware
            })
            .ok_or_else(|| GpuError(format!("No hardware {preferred:?} adapter")))?;
        let info = adapter.get_info();
        let supported = adapter.limits();
        let limits = wgpu::Limits::defaults().or_worse_values_from(&supported);
        let features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("BC Viewport"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| GpuError(e.to_string()))?;
        let validation = ValidationLog::default();
        let log = validation.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            log.record(wgpu::CompilationMessageType::Error, error.to_string());
        }));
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

#[cfg(any(not(target_vendor = "apple"), test))]
fn verify_vulkan_version(adapter: &wgpu::Adapter) -> Result<(), GpuError> {
    let version = vulkan_api_version(adapter)
        .ok_or_else(|| GpuError("Vulkan HAL adapter unavailable".into()))?;
    check_vulkan_api_version(version)
}

/// Packed Vulkan API version, absent for non-Vulkan adapters.
#[cfg(any(not(target_vendor = "apple"), test))]
fn vulkan_api_version(adapter: &wgpu::Adapter) -> Option<u32> {
    // SAFETY: The HAL object is only read and is not retained past this call.
    // No raw resource is destroyed or mutated.
    unsafe {
        adapter
            .as_hal::<wgpu::hal::api::Vulkan>()
            .map(|hal| hal.physical_device_capabilities().properties().api_version)
    }
}

#[cfg(any(not(target_vendor = "apple"), test))]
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
}
