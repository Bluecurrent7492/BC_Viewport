# Cross-Platform Verification Status (`BC Viewport v0.1`)

This document separates verification completed on macOS Apple Silicon (Metal + MoltenVK) from physical-device checks that remain pending until native window/surface binding is implemented. Local passes do not substitute for physical device verification.

## 1. Verified Locally (macOS Apple Silicon)

| Check | Command / Method | Status |
|---|---|---|
| Metal test suite | `cargo test --workspace --offline` | Pass |
| Vulkan (MoltenVK 1.4) test suite | `BC_VIEWPORT_TEST_BACKEND=vulkan` with Khronos Validation Layer (per-test isolated runs) | Pass (`SYNC-HAZARD`: 0) |
| Known upstream validation note | Only `VUID-StandaloneSpirv-None-10684` (naga SPIR-V codegen) observed | Upstream tracking |
| Android cross-compile | `cargo check --target aarch64-linux-android -p bc-viewport-gpu -p bc-viewport-ffi --offline` | Pass (compile only) |
| C99 header strict check | `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only crates/bc-viewport-ffi/include/bc_viewport.h` | Pass |
| `Bgra8UnormSrgb` vs `Rgba8UnormSrgb` | Same-frame readback comparison | 0 diff (Metal & Vulkan) |

## 2. Pending Physical-Device Verification

`bc_viewport_create_surface` returns `BC_STATUS_UNSUPPORTED` in `v0.1` (headless core only), and physical Android / iPadOS devices are not attached in the local test environment. The following checks will be executed when native surface binding is integrated:

### 2.1 Android (Vulkan 1.1+)
- [ ] Build `aarch64-linux-android` static library and verify `bc_viewport_create` inside a JNI/NDK host (`Vulkan`, `apiVersion >= 1.1`).
- [ ] Bind a `Bgra8UnormSrgb` swapchain surface via `raw-window-handle` and compare visually against headless `Rgba8UnormSrgb` renders.
- [ ] Render the golden suite and record `max_channel_diff` / `diff_pixel_ratio` against macOS Metal reference frames.
- [ ] Verify OIT Tier A (`atomic` storage buffers) availability and Tier B fallback on devices lacking Tier A or under mobile `OitConfig::pool_budget_bytes` limits.
- [ ] Verify multi-touch navigation and stylus palm rejection on hardware.
- [ ] Run a 10-minute continuous render soak test and background/surface-recreation cycle with no RSS growth (`dumpsys meminfo`) and 0 Khronos `SYNC-HAZARD` diagnostics.

### 2.2 iPadOS (Metal)
- [ ] Install `aarch64-apple-ios` target and verify `cargo check --target aarch64-apple-ios -p bc-viewport-gpu -p bc-viewport-ffi --offline`.
- [ ] Bind a `CAMetalLayer` (`Bgra8UnormSrgb`) from a Swift/C host and verify frame rendering.
- [ ] Compare golden frames and measure frame times on hardware (record device model and OS version).
- [ ] Verify Apple Pencil hover/pressure mapping into `PointerEvent` and palm rejection.
- [ ] Verify 0 errors under Metal API Validation / GPU Frame Capture and Tier A → Tier B fallback under memory pressure.

### 2.3 Common C99 FFI Checks
- [ ] Compile and link `bc_viewport.h` from C, C++, Swift, and Kotlin/JNI hosts; exercise all `BcStatus` error paths (`NULL`, invalid enums, malformed scene bytes).
- [ ] Verify 100 repeated resize/rotation cycles with zero resource leaks.
- [ ] Verify offscreen `.color` and `.reportIDs` capture consistency on device GPUs.
