# Cross-Platform Verification Status (`BC Viewport v0.2.2`)

This document separates verification completed locally on macOS Apple Silicon (Metal + MoltenVK + `naga` SPIR-V/HLSL translation + 7-target cross-compile checks) from physical-device and live-browser checks that require running on each target OS. Local passes do not substitute for live hardware or browser verification.

## 1. Verified Locally (macOS Apple Silicon)

| Check | Command / Method | Status |
|---|---|---|
| Metal test suite & golden parity | `cargo test --workspace --offline` (incl. `VP-OPT-2`/`VP-OPT-3` culling RGBA 0-diff goldens) | Pass |
| Vulkan (MoltenVK 1.4) test suite | `BC_VIEWPORT_TEST_BACKEND=vulkan` with Khronos Validation Layer (per-test isolated runs) | Pass (`SYNC-HAZARD`: 0) |
| Known upstream validation note | Only `VUID-StandaloneSpirv-None-10684` (naga SPIR-V codegen) observed | Upstream tracking |
| WGSL → HLSL (DX12) shader validation | `cargo test -p bc-viewport-gpu --offline` (`naga` `hlsl-out` across all WGSL shaders incl. OIT, depth, edges, section) | Pass |
| 7-target cross-compile checks | `cargo check --offline` on `aarch64-apple-darwin`, `x86_64-apple-darwin`, `aarch64-apple-ios`, `aarch64-linux-android`, `x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, `wasm32-unknown-unknown` (`bc-viewport-gpu`; plus `bc-viewport-core` on `wasm32`, `bc-viewport-ffi` on Android) | Pass (compile only) |
| Clippy strict checks | `cargo clippy --workspace --all-targets --offline -- -D warnings`, plus `wasm32-unknown-unknown` and `x86_64-pc-windows-msvc` `-p bc-viewport-gpu` | Pass |
| C99 header strict check | `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only crates/bc-viewport-ffi/include/bc_viewport.h` | Pass |
| `Bgra8UnormSrgb` vs `Rgba8UnormSrgb` | Same-frame readback comparison | 0 diff (Metal & Vulkan) |
| Surface decision logic | `cargo test -p bc-viewport-gpu --offline surface::` (format/alpha/Fifo choice, extent budget, `Lost`/`Outdated` one-shot recovery, typed failures, kind `0..5` → OS mapping, Win32 module handle fallback) | Pass (pure functions; no live surface) |
| Shared frame graph for swapchain targets | `surface::tests::shared_core_matches_bgra_and_rgba_resolve_targets` | Pass (`Bgra8UnormSrgb` vs `Rgba8UnormSrgb` resolve identical after channel swap) |
| Surface ABI contract | `cargo test -p bc-viewport-ffi --offline` (descriptor validation order, kind `0..5` → OS mapping, `present`/`render` WRONG_STATE, frozen v0.1.0 layouts and symbols) | Pass |
| Device-loss reporting | `backend::tests::destroyed_device_is_detected_by_is_lost_via_maintenance`, `recorded_device_loss_is_visible_at_every_later_boundary` (real `Device::destroy()`) | Pass (best-effort: the `pub device` field lets a holder replace the callback) |
| Frame-path cost | `headless_frame_timing_p50` (300 frames, 1280x720) | p50 1.44 ms; no maintenance or probe call in `render_frame` |
| Live `wgpu::Surface` creation/presentation | Verified on macOS by a native Metal host app; other platforms pending live hardware/browser execution | macOS Pass; others pending (see §2) |

## 2. Pending Target-Platform & Browser Verification

`v0.2.2` compiles for 7 targets and validates WGSL against SPIR-V and HLSL locally, but live swapchain/canvas creation and presentation require a real native view or browser on each target platform:

### 2.1 Android (Vulkan 1.1+)
- [ ] Build `aarch64-linux-android` static library and verify `bc_viewport_create_surface` (`kind = 2`, `ANativeWindow*`) inside a JNI/NDK host (`Vulkan`, `apiVersion >= 1.1`).
- [ ] Verify the `Bgra8UnormSrgb` swapchain surface visually against headless `Rgba8UnormSrgb` renders.
- [ ] Render the golden suite and record `max_channel_diff` / `diff_pixel_ratio` against macOS Metal reference frames.
- [ ] Verify `Lost`/`Outdated` recovery on device (background/foreground, surface destruction) and that one reconfigure is enough.
- [ ] Verify `PresentMode::Fifo` pacing and frame times on device.
- [ ] Verify OIT Tier A (`atomic` storage buffers) availability and Tier B fallback on devices lacking Tier A or under mobile `OitConfig::pool_budget_bytes` limits.
- [ ] Verify multi-touch navigation and stylus palm rejection on hardware.
- [ ] Run a 10-minute continuous present soak test and background/surface-recreation cycle with no RSS growth (`dumpsys meminfo`) and 0 Khronos `SYNC-HAZARD` diagnostics.

### 2.2 iPadOS (Metal)
- [x] Install `aarch64-apple-ios` target and verify `cargo check --target aarch64-apple-ios -p bc-viewport-gpu --offline`.
- [ ] Bind a `CAMetalLayer`-backed `UIView` (`kind = 1`, `Bgra8UnormSrgb`) from a Swift/C host, create and destroy on the main thread, and verify frame rendering on physical iPad hardware.
- [ ] Compare golden frames and measure frame times on hardware (record device model and OS version).
- [ ] Verify `Lost`/`Outdated` recovery across app backgrounding and rotation, and all-or-nothing `bc_viewport_resize`.
- [ ] Verify Apple Pencil hover/pressure mapping into `PointerEvent` and palm rejection.
- [ ] Verify 0 errors under Metal API Validation / GPU Frame Capture and Tier A → Tier B fallback under memory pressure.

### 2.3 Windows (DX12 / Vulkan) & Linux (Vulkan)
- [ ] Run native link and live window presentation for `Win32` (`kind = 3`, `HWND`/`HINSTANCE`) on Windows (DX12 hardware GPU and WARP software DX12 baseline; Vulkan where ICD is present).
- [ ] Run native link and live window presentation for `Wayland` (`kind = 4`) and `Xlib` (`kind = 5`) on Linux (Vulkan 1.1+).
- [ ] Compare golden frames, OIT Tier A/B selection, resize recovery, and frustum/back-face culling parity on physical Windows/Linux GPUs.

### 2.4 Web / WebGPU (`wasm32-unknown-unknown`)
- [ ] Run live browser WebGPU verification (`SurfaceTarget::from_canvas`, `new_for_surface_async`, `render_rgba8_async`, `ensure_current_async`) on Chrome/Safari/Firefox WebGPU builds.
- [ ] Implement async WebGPU error-scope handling so surface/renderer creation and resize failures roll back synchronously-equivalent state instead of logging asynchronously only.
- [ ] Guard `render_frame` / `finish_frame` `device.poll(Wait)` calls for non-blocking browser execution.

### 2.5 Common C99 FFI Checks
- [ ] Compile and link `bc_viewport.h` from C, C++, Swift, and Kotlin/JNI hosts; exercise all `BcStatus` error paths (`NULL`, invalid enums, malformed scene bytes, `bc_viewport_present`/`bc_viewport_render` state rules).
- [ ] Verify host view lifetime: destroying the handle before the view, and the view before the handle, is rejected/documented behaviour rather than undefined behaviour.
- [ ] Verify 100 repeated resize/rotation cycles with zero resource leaks.
- [ ] Verify offscreen `.color` and `.reportIDs` capture consistency on device GPUs.

## 3. Known Limitations

- **Forgotten frames:** `mem::forget` on an `AcquiredFrame` skips `Drop`, so its image stays lent out and Vulkan teardown may panic when the target is later dropped. Forgetting an acquired frame is undefined for a swapchain, exactly as forgetting a raw `wgpu::SurfaceTexture` is; the borrow prevents accidents, not deliberate leaks.
- **Frame views must not outlive the frame:** the `TextureView` returned by `AcquiredFrame::view()` is cloneable and can be kept. A host must release every view obtained from `view()` before it calls `present` or drops the frame; otherwise a reconfigure can occur while a view still references the swapchain texture and Vulkan teardown may panic. This was established by source review, not reproduced live. The C ABI never exposes frames or views. `SurfaceRenderer::render_and_present` and `SurfaceRenderer::present_with` follow this rule: the closure receives the view and returns its submission, and the core releases the view before calling `present`.
- **`wasm32` error scopes & `poll(Wait)`:** On `wasm32`, `wgpu` validation error scopes resolve asynchronously and log diagnostics rather than failing create/resize synchronously, and `render_frame`/`finish_frame` `poll(Wait)` calls are not yet guarded for live browser execution. Native targets are unaffected.
