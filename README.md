# BC Viewport

Cross-platform CAD viewport core in Rust on `wgpu` (Metal on Apple, DX12 + Vulkan on Windows, Vulkan on Linux/Android, WebGPU on `wasm32`; no GLES/WebGL).
Version `0.2.2` — **CAD viewport core with headless, native surface, and WebGPU canvas presentation**, licensed under Apache-2.0.

> **Status (`0.x`)**: `v0.2.2` provides the headless rendering, camera, picking, guides, input arbitration, explode, and offscreen-capture core with a C99 ABI facade (`bc-viewport-ffi`), native `wgpu::Surface` presentation across desktop and mobile (`AppKit`/`UIKit`/`Android NDK`/`Win32`/`Wayland`/`Xlib`), async WebGPU initialization and `HtmlCanvasElement` surface creation on `wasm32`, and conservative frustum culling with opt-in closed-body back-face culling. Surface creation and presentation against a real native view are verified by native host applications on physical Apple devices; Windows, Linux, Android, and `wasm32` are currently verified at cross-compile and shader-translation level (see [Cross-Platform Verification Status](docs/DEVICE_VERIFICATION.md)). Public Rust and C99 APIs may evolve before `1.0`.

## What is in v0.2
- CPU camera core (orthographic and perspective, finite Reversed-Z, fit/align/standard views, dynamic zoom limits).
- Scene store with `SLART001`-compatible sections, visibility/isolation/ghost, axial and radial explode.
- Single-WGSL 4-pass renderer: shaded, shaded-with-edges, wireframe, ghost isolation, two-tier OIT, 4x MSAA, vertex reindexing, unclipped opaque fragment variant, indexed edge quads, conservative instance frustum culling (RGBA 0-diff), and opt-in closed-body back-face culling (default off).
- One shared frame graph for offscreen and swapchain targets: the colour resolve view is the only difference between `HeadlessRenderer` and `SurfaceRenderer`.
- Cross-platform backend and async core (`bc-viewport-gpu`): Metal (Apple), DX12 + Vulkan (Windows), Vulkan (Linux/Android), and browser WebGPU (`wasm32`), with `new_async` / `new_for_surface_async` and async GPU readback (`render_rgba8_async`, `ensure_current_async`, `sync_async`) backing the native synchronous APIs.
- Generic `wgpu::Surface` presentation: `SurfaceTarget::from_native` (`AppKit`/`UIKit`/`Android NDK`/`Win32`/`Wayland`/`Xlib`, `Bgra8UnormSrgb` preferred, `PresentMode::Fifo`, one-shot `Lost`/`Outdated` recovery), `SurfaceTarget::from_canvas` (`wasm32` `HtmlCanvasElement`), `SurfaceConfig`, `SurfaceRenderer`, and `SurfaceRenderer::present_with`.
- 32-bit picking (part, face, edge, vertex), Select Other, hover, auto-pivot, working on surface handles through a scene sync that never acquires a swapchain image.
- 3D guides (ViewCube, triad, adaptive grid, scale bar, pivot pin) and an input arbiter with palm rejection.
- Offscreen `.color` (RGBA8 / PNG on native) and `.reportIDs` capture.
- C99 ABI (`bc-viewport-ffi`, `crates/bc-viewport-ffi/include/bc_viewport.h`), ABI `0x00010100`: headless rendering, `.color`/`.reportIDs` capture, and native surface presentation (`kind` `0..5`) via `bc_viewport_present`.
- Reserved extension seams (`StencilCapHook`, `OverlayPass`, `ClipPlaneUniform`, `RevisionBlendUniform`, `SECTION_EXCLUDE`) so external add-ons can attach without modifying the core.

## Documentation
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Cross-Platform Verification Status](docs/DEVICE_VERIFICATION.md)

## Crates
| Crate | Role |
|---|---|
| `bc-viewport-types` | Pure data, IDs, flags, theme tokens, GPU POD contracts |
| `bc-viewport-core` | Scene store, codec, camera, picking BVH, guides, input, explode |
| `bc-viewport-gpu` | `wgpu` renderer (Metal / DX12 / Vulkan / WebGPU), OIT, picking service, async/sync readback, native & canvas surface targets |
| `bc-viewport-ffi` | Native C99 ABI facade (`rlib` + `staticlib`) |
| `bc-viewport-fixtures` | Synthetic test fixtures |
| `bc-viewport-harness` | Headless golden-image runner (writes to `target/golden/`, git-ignored) |

## Build and test
```sh
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo fmt --all --check
cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only crates/bc-viewport-ffi/include/bc_viewport.h
cargo check --target aarch64-apple-darwin -p bc-viewport-gpu --offline
cargo check --target x86_64-apple-darwin -p bc-viewport-gpu --offline
cargo check --target aarch64-apple-ios -p bc-viewport-gpu --offline
cargo check --target aarch64-linux-android -p bc-viewport-gpu -p bc-viewport-ffi --offline
cargo check --target x86_64-pc-windows-msvc -p bc-viewport-gpu --offline
cargo check --target x86_64-unknown-linux-gnu -p bc-viewport-gpu --offline
cargo check --target wasm32-unknown-unknown -p bc-viewport-core -p bc-viewport-gpu --offline
```
Vulkan validation on macOS (MoltenVK) is available to the crate's own tests only, through
`BC_VIEWPORT_TEST_BACKEND=vulkan` (compiled under `cfg(test)`). All WGSL shaders are also validated against `naga`'s SPIR-V (Vulkan) and HLSL (DX12) writers in host tests; release builds on Apple stay Metal-only.

## Dependencies
All direct external crates are pinned with exact (`=`) versions:
- **Core (all targets)**: `glam`, `bytemuck`, `wgpu` (`metal` + `vulkan` + `wgsl` + `naga-ir` + `std`; Windows adds `dx12`; `wasm32` adds `webgpu`; no `gles`/`webgl`), `raw-window-handle`.
- **Native only (`not(wasm32)`)**: `pollster`, `png`.
- **WebGPU only (`wasm32`)**: `wasm-bindgen`, `wasm-bindgen-futures`, `web-sys` (`HtmlCanvasElement`).
- **Dev-only (shader validation)**: `naga` (`hlsl-out`).

## Screenshots
Headless renders produced by the test harness (1280x720, Spindle fixture).

| | |
|---|---|
| ![Shaded with edges](docs/screenshots/shaded-with-edges.png) | ![Wireframe](docs/screenshots/wireframe.png) |
| Shaded with edges | Wireframe |
| ![Ghost isolation](docs/screenshots/ghost-isolation.png) | ![OIT tier A](docs/screenshots/oit-tier-a.png) |
| Ghost isolation | Order-independent transparency (tier A) |
| ![Guides, dark](docs/screenshots/guides-dark.png) | ![Guides, light](docs/screenshots/guides-light.png) |
| 3D guides, dark theme | 3D guides, light theme |
| ![Explode with ghost isolation](docs/screenshots/explode-ghost.png) | |
| Axial explode (78%) with ghost isolation | |

## License
Apache-2.0, see `LICENSE` and `NOTICE`. Copyright 2026 Jinu Park d/b/a Bluecurrent.

This project is licensed under the **Apache License 2.0**. You are free to fork, modify, and distribute this code under the terms of the license.  
However, this repository is maintained for personal use and **does not accept external Pull Requests (PRs) or code contributions.** If you need custom changes, please feel free to fork the repository and maintain your own version.
