# BC Viewport Architecture (`v0.1`)

`BC Viewport` is a cross-platform CAD viewport core written in Rust on `wgpu` (Apple Metal and Vulkan 1.1+; GLES is intentionally excluded). Version `0.1` provides a deterministic, headless rendering and interaction core with a C99 ABI facade (`bc-viewport-ffi`).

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
    ├── bc-viewport-gpu/       # wgpu renderer, edges, ghost, two-tier OIT, picking, guides, offscreen capture
    ├── bc-viewport-ffi/       # C99 ABI facade (rlib + staticlib, include/bc_viewport.h)
    ├── bc-viewport-fixtures/  # Synthetic CAD test scenes
    └── bc-viewport-harness/   # Headless golden-image runner (publish = false)
```

- **Strict separation of concerns**: `bc-viewport-types` and `bc-viewport-core` have zero GPU dependencies and can be tested purely on CPU. `bc-viewport-gpu` owns `wgpu` pipelines and shaders. `bc-viewport-ffi` exposes a flat C99 boundary for Swift, Kotlin/JNI, or C/C++ hosts.
- **No immediate-mode UI**: The core renders the 3D viewport and manages camera, picking, guides, and input arbitration; host applications own native UI chrome.
- **Minimal dependencies**: Exactly six pinned direct external crates (`glam`, `bytemuck`, `wgpu`, `raw-window-handle`, `pollster`, `png`), all under permissive licenses.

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
- **Picking**: CPU BVH (`SceneBvh`) paired with lazy GPU ID/depth readback supporting 4 entity kinds (`Part`, `Face`, `Edge`, `Vertex`), `Select Other` cycle-through queries, hover queries, and auto-pivot.
- **3D Guides**: Logical-pixel ViewCube, axis triad, adaptive floor grid, millimetre scale bar, and locked pivot pin.
- **Input Arbiter**: Multi-touch, mouse, and stylus arbitration with palm rejection and configurable gesture thresholds.
- **Explode**: Deterministic axial and radial assembly separation with explicit exploded-transform queries.

---

## 3. Rendering Pipeline (`bc-viewport-gpu`)

`bc-viewport-gpu` uses a single WGSL shader suite on `Depth32FloatStencil8` with `[0, 1]` Reversed-Z (`GreaterEqual`, clear `0.0`) and 4× MSAA:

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

- **Closed vs. open geometry separation**: `SceneStore` and GPU batching keep `is_closed_solid = true` and `is_closed_solid = false` batches separated so stencil-based section caps apply exclusively to watertight solids.
- **DPI-independent B-Rep edges**: Because neither Metal nor Vulkan guarantees `line_width > 1.0`, B-Rep edges are rendered as instanced screen-space quads with analytic antialiasing (`edge_instanced.wgsl`).
- **Two-tier OIT**: Uses exact per-pixel linked/fixed storage-buffer OIT (Tier A) where supported, falling back cleanly to weighted blended OIT (Tier B) under tighter memory/capability budgets.
- **Themes & colors**: Built-in Dark and Light CAD themes with neutral light-gray default material and optional source-color toggle (`use_step_color`).
- **Offscreen capture**: Supports `.color` (RGBA8 / PNG) and `.reportIDs` offscreen outputs.

---

## 4. Extension Seams & C99 ABI (`bc-viewport-ffi`)

- **Extension hooks**: The core reserves zero-overhead seams (`ClipPlaneUniform`, `RevisionBlendUniform`, `RenderFlags::SECTION_EXCLUDE`, `StencilCapHook`, `OverlayPass`) with no-op defaults so external add-ons can attach custom section-cap shaders, revision overlays, or custom passes without forking the core.
- **C99 header**: `crates/bc-viewport-ffi/include/bc_viewport.h` exposes opaque handles, status codes (`BcStatus`), scene loading, camera/navigation commands, picking, and offscreen capture.
- **Headless scope in `v0.1`**: Native window/surface presentation is not yet wired; `bc_viewport_create_surface` currently returns `BC_STATUS_UNSUPPORTED`. Window surface binding (`raw-window-handle`) is planned for a subsequent `0.x` release.
