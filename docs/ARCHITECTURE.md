# BC Viewport Architecture (`v0.2.2`)

`BC Viewport` is a cross-platform CAD viewport core written in Rust on `wgpu` (Apple Metal, Windows DX12 + Vulkan, Linux/Android Vulkan 1.1+, and `wasm32` browser WebGPU; GLES/WebGL are intentionally excluded). Version `0.2.2` provides a deterministic rendering and interaction core with headless readback, native `wgpu::Surface` presentation across desktop and mobile, an async `wasm32` WebGPU core (`HtmlCanvasElement` surface), and a C99 ABI facade (`bc-viewport-ffi`).

---

## 1. Crate Layout

```text
BC_Viewport/
├── Cargo.toml
├── LICENSE / NOTICE
├── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEVICE_VERIFICATION.md
│   └── screenshots/
└── crates/
    ├── bc-viewport-types/     # Pure POD types, IDs, flags, themes, hook uniforms (no GPU)
    ├── bc-viewport-core/      # Scene store, SLART001 codec, camera, picking BVH, guides, input, explode
    ├── bc-viewport-gpu/       # wgpu renderer, edges, ghost, two-tier OIT, picking, guides, async/sync readback, native & canvas surfaces
    ├── bc-viewport-ffi/       # Native C99 ABI facade (rlib + staticlib, include/bc_viewport.h)
    ├── bc-viewport-fixtures/  # Synthetic CAD test scenes
    └── bc-viewport-harness/   # Headless golden-image runner (publish = false)
```

- **Strict separation of concerns**: `bc-viewport-types` and `bc-viewport-core` have zero GPU dependencies and compile on native targets and `wasm32`. `bc-viewport-gpu` owns `wgpu` pipelines, shaders, async initialization/readback, and target-gated surfaces. `bc-viewport-ffi` exposes a flat native C99 boundary for Swift, Kotlin/JNI, or C/C++ hosts (excluded from `wasm32`).
- **No immediate-mode UI**: The core renders the 3D viewport and manages camera, picking, guides, and input arbitration; host applications own native or web UI chrome.
- **Minimal, exact-pinned dependencies**: Direct dependencies are pinned with `=`: `glam`, `bytemuck`, `wgpu`, and `raw-window-handle` across all targets; `pollster` and `png` on native targets only (`not(wasm32)`); `wasm-bindgen`, `wasm-bindgen-futures`, and `web-sys` (`HtmlCanvasElement`) on `wasm32` only; `naga` (`hlsl-out`) in dev-dependencies only for host-side DX12 shader validation.

---

## 2. Core Data Contracts (`bc-viewport-types` & `bc-viewport-core`)

### Identifiers & Render Flags
- Typed handles: `SceneGeneration(u64)`, `PickRevision(u64)`, `BodyDefId(u32)`, `InstanceId(u32)` (`1`-based; `0` = background), `LocalFaceId(u32)`, `LocalEdgeId(u32)`, `LocalVertexId(u32)`, `NodeId(u32)`, `StepEntityId(u64)`.
- `RenderFlags(u32)` (`#[repr(transparent)]`, `Pod` / `Zeroable`):
  - Visibility & isolation: `VISIBLE`, `GHOST`, `SECTION_EXCLUDE`
  - Selection state: `SELECTED_PART`, `HOVERED_PART`
  - Geometry properties: `CLOSED_SOLID`, `MIRRORED`
  - Revision metadata bits: `REV_OLD`, `REV_NEW`, `DIFF_TAG` (`Unchanged` / `Modified` / `Added` / `Removed`)

### `SLART001` Binary Scene Container
`bc-viewport-core::codec::slart001` parses and validates little-endian, 8-byte-aligned SoA/CSR binary artifacts with fail-closed bounds, alignment, and padding checks:
- **Common 32-byte header**: magic `b"SLART001"`, `schema_version` (`0x0001_0000`), `artifact_kind`, `section_count`, `flags`, `total_bytes`, followed by a 24-byte-per-entry section directory.
- **`SL_MESH_EDGES` (`kind = 2`)**: 9 sections — `BODY_DEFS`, `MESH_POSITIONS`, `MESH_NORMALS`, `MESH_INDICES`, `TRI_LOCAL_FACE_IDS`, `FACE_ID_BIJECTION` (1:1 mapping to source face entity IDs), `EDGE_GROUPS`, `EDGE_SEGMENTS`, `VERTEX_ANCHORS`.
- **`SL_EBOM_META` (`kind = 1`)**: 4 sections — `META_HEADER`, `TREE_NODES` (assembly / solid / open sheet / empty representation), `OCCURRENCES` (4×4 column-major transform, mirror flag, revision/diff tags, explode axis), `STRING_TABLE` (UTF-8).
- **`SL_IMPORT_AUDIT` (`kind = 7`)**: 4 fixed-stride sections — `SUMMARY`, `FILTERED_ITEMS`, `FAILED_ENTITIES` (body/face scope), `STRING_TABLE`.

### Camera, Picking, Guides, Input & Explode
- **Camera (`CameraCore`)**: Double-precision (`f64`) state converted to `f32` only at uniform upload. Orthographic default with lossless perspective toggle, `[0, 1]` finite Reversed-Z depth, fit/align-to-face/standard views, linked multi-viewport sync (`CameraSyncGroup`), dynamic zoom limits, and an orthographic millimetre scale bar.
- **Picking**: CPU BVH (`SceneBvh`) paired with lazy GPU ID/depth readback supporting 4 entity kinds (`Part`, `Face`, `Edge`, `Vertex`), `Select Other` cycle-through queries, hover queries, and auto-pivot. Internal timing uses a `wasm32`-safe stopwatch wrapper so `bc-viewport-core` never panics on `std::time::Instant` in bare WebAssembly.
- **3D Guides**: Logical-pixel ViewCube, axis triad, adaptive floor grid, millimetre scale bar, and locked pivot pin.
- **Input Arbiter**: Multi-touch, mouse, and stylus arbitration with palm rejection and configurable gesture thresholds.
- **Explode**: Deterministic axial and radial assembly separation with explicit exploded-transform queries.

---

## 3. Rendering Pipeline & Backend Policy (`bc-viewport-gpu`)

`bc-viewport-gpu` uses a single WGSL shader suite on `Depth32FloatStencil8` (falling back when optional depth-stencil features are absent) with `[0, 1]` Reversed-Z (`GreaterEqual`, clear `0.0`) and 4× MSAA:

```mermaid
flowchart LR
    U["Shared BindGroup 0<br/>CameraUniform (Reversed-Z)<br/>MaterialThemeUniform<br/>ClipPlaneUniform (Hook)<br/>RevisionBlendUniform (Hook)"] --> P1
    U --> P2
    U --> P3
    U --> P4
    U --> PK

    subgraph MAIN["Main Color + Depth32FloatStencil8 (sRGB, Reversed-Z)"]
        direction LR
        P1["Pass 1: Opaque / Clipped<br/>Instanced Solids + B-Rep Edges<br/>(Shaded+Edges / Shaded / Wire)"]
        P2["Pass 2: Section-Excluded<br/>SECTION_EXCLUDE instances<br/>(clip_count = 0)"]
        P3["Pass 3: Stencil-Cap Hook<br/>Closed solids only<br/>(Core default: No-op)"]
        P4["Pass 4: Ghost / OIT / Overlay<br/>1) Ghost surface & wire<br/>2) Two-tier OIT (Exact / WBOIT)<br/>3) OverlayPass Hook (Guides, etc.)"]
        P1 --> P2 --> P3 --> P4
    end

    PK["Aux Offscreen Pass (Lazy PickRevision)<br/>Rgba32Uint ID + Depth32Float (Reversed-Z)"]
```

- **Target-gated GPU backends**:
  - Apple (`macos`, `ios`): `Backends::METAL` (`Backends::VULKAN` compiled only under `cfg(test)` for MoltenVK validation).
  - Windows (`windows`): `Backends::DX12 | Backends::VULKAN`.
  - Linux / Android (`linux`, `android`): `Backends::VULKAN`.
  - Web (`wasm32`): `Backends::BROWSER_WEBGPU` (`gles` / `webgl` are never enabled).
- **Async core with native synchronous wrappers**: `GpuBackendAdapter::new_async` / `new_for_surface_async` and `readback.rs` (`render_rgba8_async`, `ensure_current_async`, `sync_async`) avoid blocking calls on `wasm32`; native targets keep their existing synchronous APIs via `pollster::block_on`.
- **Frame-cost optimizations (`VP-OPT-2`, `VP-OPT-3`)**:
  - Upload-time vertex reindexing, unclipped opaque fragment shader variant when no clip planes are active, and indexed 4-vertex edge quads.
  - Conservative instance frustum culling (preserving screen-space edge expansion margin and RGBA 0-diff parity).
  - Opt-in back-face culling for closed opaque non-mirrored bodies when unclipped and away from the near/far planes (**default off**).
- **Closed vs. open geometry separation**: `SceneStore` and GPU batching keep `is_closed_solid = true` and `is_closed_solid = false` batches separated so stencil-based section caps and optional closed-body back-face culling apply exclusively to watertight solids.
- **DPI-independent B-Rep edges**: B-Rep edges are rendered as instanced screen-space quads with analytic antialiasing (`edge_instanced.wgsl`).
- **Two-tier OIT**: Uses exact per-pixel linked/fixed storage-buffer OIT (Tier A) where supported, falling back cleanly to weighted blended OIT (Tier B) under tighter memory/capability budgets.
- **Themes & colors**: Built-in Dark and Light CAD themes with neutral light-gray default material and optional source-color toggle (`use_step_color`).
- **Offscreen capture**: Supports `.color` (RGBA8 / PNG on native) and `.reportIDs` offscreen outputs.

---

## 4. Extension Seams & C99 ABI (`bc-viewport-ffi`)

- **Extension hooks**: The core reserves zero-overhead seams (`ClipPlaneUniform`, `RevisionBlendUniform`, `RenderFlags::SECTION_EXCLUDE`, `StencilCapHook`, `OverlayPass`) with no-op defaults so external add-ons can attach custom section-cap shaders, revision overlays, or custom passes without forking the core.
- **C99 header**: `crates/bc-viewport-ffi/include/bc_viewport.h` exposes opaque handles, status codes (`BcStatus`), scene loading, camera/navigation commands, picking, offscreen capture, and native surface presentation.
- **Surface scope in `v0.2.2`**: `bc_viewport_create_surface` maps `NativeSurfaceKind` `0..5` (`0` AppKit `NSView`, `1` UIKit `UIView`, `2` Android NDK `ANativeWindow`, `3` Win32 `HWND`/`HINSTANCE`, `4` Wayland, `5` Xlib) on the matching OS, and `bc_viewport_present` draws one frame into the swapchain and presents it. A handle is `Headless` (readback via `bc_viewport_render`) or `Surface` (presentation via `bc_viewport_present`); the two calls reject the other kind with `BC_STATUS_WRONG_STATE`. ABI `0x00010100` preserves every `0x00010000` struct layout and symbol. `bc-viewport-ffi` is native-only and is not compiled for `wasm32`. See `docs/DEVICE_VERIFICATION.md` for what is verified locally versus on target hardware.

---

## 5. Surface Presentation Path (`bc-viewport-gpu::surface`)

```mermaid
flowchart LR
    H["Host view<br/>AppKit / UIKit / Android NDK / Win32 / Wayland / Xlib<br/>(or wasm32 HtmlCanvasElement)"] -->|borrowed raw handle / canvas| T["SurfaceTarget::from_native<br/>or from_canvas (wasm32)"]
    T --> A["GpuBackendAdapter::new_for_surface(_async)<br/>(shared hardware policy + is_surface_supported)"]
    A --> C["SurfaceConfig<br/>BGRA8/RGBA8 sRGB · Fifo · Opaque · RENDER_ATTACHMENT"]
    C --> R["SurfaceRenderer<br/>(same RenderCore as HeadlessRenderer)"]
    R --> P["render_and_present<br/>drive_frame: prepare → acquire → render → present"]
```

- **One frame graph**: `RenderCore::render_into_view` encodes `Background → Pass1 → Pass2 → Pass3 (StencilCapHook) → Ghost → EdgeDepthProtect → OIT → Pass4c (OverlayPass + single MSAA resolve)` into a caller-supplied resolve view. `HeadlessRenderer` passes its readback colour texture; `SurfaceRenderer` passes the swapchain texture view.
- **Pure decision logic**: colour-format preference, alpha-mode choice, extent validation (per-axis limit plus a 16,777,216-pixel budget), kind→OS validation, and the acquire-recovery state machine are plain functions/enums, unit-tested without a live surface.
- **Recovery**: `Lost`/`Outdated` reconfigure exactly once with the current extent and re-acquire; `Timeout`, `Occluded`, a second failure and any validation/device error return a typed `SurfaceAcquireError`. A `Suboptimal` image is drawn and the swapchain is reconfigured on the next acquire.
- **One frame driver**: `present_frame`/`drive_frame` is the only orchestration of a presented frame. It checks the target's terminal state, runs everything that can fail without an image, then acquires, then draws and presents.
- **Caller-drawn frames**: `SurfaceRenderer::present_with(|view, size| -> Result<SubmissionIndex, _>)` acquires an image under the same recovery and terminal rules as `render_and_present`, lets the caller encode and submit its own work into the swapchain view, waits for that submission, releases the view and only then presents.
- **Borrowed frames**: `acquire_with_recovery(&'a mut self) -> AcquiredFrame<'a>` hands out an image that borrows the target, so resizing, reconfiguring, acquiring again or dropping the target while it is live does not compile (two `compile_fail` doctests). Dropping it without presenting records one reconfigure request.
- **Terminal state**: one `TerminalState` on the target holds the first reason the swapchain died. Every public operation gates on it before preparation or acquisition, and it is never overwritten.
- **Picking without presenting**: `SurfaceRenderer::sync_scene` uploads GPU scene buffers without acquiring a swapchain image, so picking, hover, select-other and capture on a surface handle never depend on acquisition success.
- **Known `wasm32` caveats**: On `wasm32`, WebGPU validation error scopes resolve asynchronously (logged rather than rolling back synchronous create/resize calls), and `render_frame`/`finish_frame` `poll(Wait)` calls are not yet guarded for browser runtime execution; browser live-canvas verification is tracked in `docs/DEVICE_VERIFICATION.md`.
