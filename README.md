# BC Viewport

Cross-platform CAD viewport core in Rust on `wgpu` (Metal on Apple, Vulkan elsewhere; no GLES).
Version `0.2.1` — **CAD viewport core with headless and native surface presentation**, licensed under Apache-2.0.

> **Status (`0.x`)**: `v0.2.1` provides the headless rendering, camera, picking, guides, input arbitration, explode, and offscreen-capture core with a C99 ABI facade, and adds a generic `wgpu::Surface` presentation path: `bc_viewport_create_surface` binds a host-owned `NSView`/`UIView`/`ANativeWindow` and `bc_viewport_present` draws one frame from the same 4-pass graph with `Fifo` presentation. Surface creation and presentation against a real native view are verified by native host applications on physical devices. `SurfaceRenderer::present_with` lets a Rust host draw its own content into the acquired frame view; the core releases the view before presenting. This repository's own tests cover the decision logic, the shared render core and the ABI contract, not a live swapchain. Public Rust and C99 APIs may evolve before `1.0`.

## What is in v0.2
- CPU camera core (orthographic and perspective, finite Reversed-Z, fit/align/standard views, dynamic zoom limits).
- Scene store with `SLART001`-compatible sections, visibility/isolation/ghost, axial and radial explode.
- Single-WGSL 4-pass renderer: shaded, shaded-with-edges, wireframe, ghost isolation, two-tier OIT, 4x MSAA.
- One shared frame graph for offscreen and swapchain targets: the colour resolve view is the only difference between `HeadlessRenderer` and `SurfaceRenderer`.
- Generic `wgpu::Surface` presentation: `SurfaceTarget::from_native` (AppKit/UIKit/Android NDK raw handles, `Bgra8UnormSrgb` preferred, `PresentMode::Fifo`, one-shot `Lost`/`Outdated` recovery), `SurfaceConfig`, `SurfaceRenderer`.
- 32-bit picking (part, face, edge, vertex), Select Other, hover, auto-pivot, working on surface handles through a scene sync that never acquires a swapchain image.
- 3D guides (ViewCube, triad, adaptive grid, scale bar, pivot pin) and an input arbiter with palm rejection.
- Offscreen `.color` (RGBA8 / PNG) and `.reportIDs` capture.
- C99 ABI (`bc-viewport-ffi`, `crates/bc-viewport-ffi/include/bc_viewport.h`), ABI `0x00010100`: headless rendering, `.color`/`.reportIDs` capture, and native surface presentation via `bc_viewport_present`.
- Reserved extension seams (`StencilCapHook`, `OverlayPass`, `ClipPlaneUniform`, `RevisionBlendUniform`, `SECTION_EXCLUDE`) so external add-ons can attach without modifying the core.

## Documentation
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Cross-Platform Verification Status](docs/DEVICE_VERIFICATION.md)
## Crates
| Crate | Role |
|---|---|
| `bc-viewport-types` | Pure data, IDs, flags, theme tokens, GPU POD contracts |
| `bc-viewport-core` | Scene store, codec, camera, picking BVH, guides, input, explode |
| `bc-viewport-gpu` | `wgpu` renderer, OIT, picking service, offscreen capture, native surface target |
| `bc-viewport-ffi` | C99 ABI facade (`rlib` + `staticlib`) |
| `bc-viewport-fixtures` | Synthetic test fixtures |
| `bc-viewport-harness` | Headless golden-image runner (writes to `target/golden/`, git-ignored) |

## Build and test
```sh
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo fmt --all --check
cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only crates/bc-viewport-ffi/include/bc_viewport.h
cargo check --target aarch64-linux-android -p bc-viewport-gpu -p bc-viewport-ffi --offline
```
Vulkan validation on macOS (MoltenVK) is available to the crate's own tests only, through
`BC_VIEWPORT_TEST_BACKEND=vulkan` (compiled under `cfg(test)`); release builds on Apple stay Metal-only.

## Dependencies
Exactly six pinned external crates: `glam`, `bytemuck`, `wgpu`, `raw-window-handle`, `pollster`, `png`.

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
