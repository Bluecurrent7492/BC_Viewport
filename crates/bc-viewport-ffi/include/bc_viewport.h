/* Copyright 2026 Jinu Park d/b/a Bluecurrent
 * SPDX-License-Identifier: Apache-2.0
 *
 * BC Viewport C99 ABI.
 */
#ifndef BC_VIEWPORT_H
#define BC_VIEWPORT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * All calls are blocking. A handle is NOT internally synchronized: the caller
 * serializes ALL access (including destroy), even across host threads. Independent
 * handles may be used concurrently. No pointers into the library are retained
 * across calls, and no callbacks are invoked. A surface handle is the one
 * exception to "nothing borrowed": it borrows the host's NSView/UIView/
 * ANativeWindow pointer until bc_viewport_destroy (see BcSurfaceDesc).
 * All non-NULL pointers must address suitably aligned, live readable/writable
 * storage of the stated size. Output buffers/results must not overlap each other
 * or inputs. Arbitrary invalid addresses cannot be validated by a C ABI.
 *
 * Descriptor size must be >= the current SIZE; unknown trailing bytes ignored.
 * All reserved fields must be zero. Output structs need no initialization.
 * Booleans are uint32_t (0/1); enum inputs are uint32_t and validated.
 * NaN/Inf rejected. Coordinates: logical pixels, top-left; world units: mm.
 *
 * Every boundary catches Rust unwinding panics. BC_STATUS_PANIC means state may
 * be partially updated: only destroy that handle, then create a new one. Other
 * handles remain usable; no facade mutex is held during GPU or domain calls.
 * Error-message recording is fenced too. If recording itself panics, PANIC is
 * returned and the previous thread-local message may remain unchanged.
 * This does not catch allocation aborts, host memory faults or driver aborts.
 *
 * Handles belong to this library. Destroy frees all scene/GPU state, but retains
 * a 24-byte token on 64-bit platforms for process lifetime (plus registry entry)
 * to reject double free/use-after-destroy without stale-address/ABA dereferences.
 * Never free a handle yourself. No ABI allocator/buffer ownership crosses C.
 * Supported ABI targets are 64-bit native (macOS/iPadOS/Android).
 */
#define BC_VIEWPORT_ABI_VERSION UINT32_C(0x00010100)
typedef struct BcViewportHandle BcViewportHandle;
typedef int32_t BcStatus;
#define BC_OK 0
#define BC_STATUS_INVALID_ARGUMENT 1
#define BC_STATUS_NULL_HANDLE 2
#define BC_STATUS_WRONG_STATE 3
#define BC_STATUS_UNSUPPORTED 4
#define BC_STATUS_OUT_OF_RANGE 5
#define BC_STATUS_INTERNAL 6
#define BC_STATUS_PANIC 7
#define BC_STATUS_GPU 8
#define BC_STATUS_SCENE_LOAD 9

#define BC_HEADLESS_DESC_SIZE 32
#define BC_SURFACE_DESC_SIZE 48
#define BC_ARRAY_RESULT_SIZE 24
#define BC_CAMERA_INFO_SIZE 48
#define BC_PICK_RESULT_SIZE 112
#define BC_POINTER_EVENT_SIZE 64
#define BC_SCROLL_EVENT_SIZE 64
#define BC_AUX_EVENT_SIZE 24
#define BC_INPUT_ACTION_SIZE 48
#define BC_HOOKS_SIZE 80
#define BC_ID_PAIR_SIZE 8
#define BC_STEP_FACE_SIZE 16
#define BC_STATUS_SIZE 4
#define BC_SURFACE_WINDOW_OFFSET 8
#define BC_PICK_WORLD_OFFSET 40
#define BC_POINTER_TIMESTAMP_OFFSET 48
#define BC_SCROLL_X_OFFSET 16
#define BC_ACTION_VALUES_OFFSET 16
#define BC_HOOK_PLANES_OFFSET 16
#define BC_HOOK_OLD_ALPHA_OFFSET 64

/* theme: 0 dark, 1 light. backend MUST be 0 (auto); Apple always Metal.
 * 1..16777216 pixels, further bounded by adapter texture/staging limits. */
typedef struct BcHeadlessDesc {
    uint32_t size, width, height, theme, backend, reserved[3];
} BcHeadlessDesc;
/* kind: 0 AppKit, 1 UIKit, 2 Android NDK, 3 Win32, 4 Wayland, 5 Xlib.
 * Each kind creates a presented surface on macOS/iPadOS/Android/Windows/Linux/
 * Linux respectively and returns BC_STATUS_UNSUPPORTED on any other OS.
 * display MUST be NULL for kind 0/1/2; the rule is checked before the window
 * pointer is used. Kind 3: window is the HWND, display an optional HINSTANCE
 * (NULL = process module). Kind 4: window is the wl_surface*, display the
 * wl_display* (required). Kind 5: window is the X11 Window id passed as a
 * pointer-sized integer, display the Display* (required).
 * window is a borrowed NSView* / UIView* / ANativeWindow* / HWND / wl_surface*
 * owned by the host: keep it alive until bc_viewport_destroy. The library never
 * frees it.
 * On Apple, both creation and destroy must run on the main thread.
 * A surface handle renders only through bc_viewport_present. */
typedef struct BcSurfaceDesc {
    uint32_t size, kind;
    void *window;
    void *display;
    uint32_t width, height, theme, backend, reserved[2];
} BcSurfaceDesc;
/* Caller-owned output. Counts are ELEMENTS (bytes for byte buffers).
 * Truncation returns BC_OK with required=full count, written=min(cap,required).
 * NULL buffer with capacity=0 is a size query; NULL with nonzero cap is invalid.
 * Capacities <=16777216 elements; byte outputs allow <=268435456 bytes.
 * Input output queues consume only written elements; captures retain nothing. */
typedef struct BcArrayResult {
    uint64_t required, written;
    uint32_t truncated, reserved;
} BcArrayResult;
typedef struct BcCameraInfo {
    double zoom_min, zoom_max, scale_length_mm, scale_width_px;
    uint32_t pivot_locked, projection, scale_present, reserved;
} BcCameraInfo;
/* kind 0 Part/1 Face/2 Edge/3 Vertex. found=0 means no hit.
 * local face/edge/vertex IDs may be zero and are valid only for that hit kind;
 * surface hits carry face ids also for Part. STEP id=0 means absent.
 * depth is finite Reversed-Z [0,1]; ray_t is world-ray distance.
 * rank is zero-based Select Other cycle index. generation changes on load. */
typedef struct BcPickResult {
    uint32_t kind, found, instance_id, local_face_id;
    uint32_t local_edge_id, local_vertex_id, rank, reserved;
    uint64_t step_face_id;
    double world[3], normal[3], depth, ray_t;
    uint64_t scene_generation;
} BcPickResult;
/* kind 0 Mouse/1 Touch/2 Stylus; phase 0 Down/1 Move/2 Up/3 Cancel/4 Hover.
 * buttons bits: primary=1, secondary=2, middle=4;
 * modifiers: shift=1, alt=2, ctrl-or-command=4; no other bits allowed.
 * pressure [0,1], contact radius >=0. Timestamps are monotonic nonnegative ms
 * across pointer/scroll/aux/tick for a handle (reset by scene replacement). */
typedef struct BcPointerEvent {
    uint32_t size, id, kind, phase;
    double x, y;
    uint32_t buttons, modifiers;
    float pressure, contact_radius_px;
    double timestamp_ms;
    uint32_t reserved[2];
} BcPointerEvent;
typedef struct BcScrollEvent {
    uint32_t size, ctrl, reserved[2];
    double x, y, delta_x, delta_y, timestamp_ms;
    uint32_t reserved_tail[2];
} BcScrollEvent;
/* kind 0 Squeeze/1 DoubleTap. Data intents only, no UI. */
typedef struct BcAuxEvent {
    uint32_t size, kind;
    double timestamp_ms;
    uint32_t reserved[2];
} BcAuxEvent;
/* InputArbiter actions; host executes them (not auto-applied).
 * kind: 0 Orbit(dx,dy), 1 Pan(dx,dy), 2 ZoomAt(x,y,factor), 3 Twist(radians),
 * 4 PivotRequest(x,y), 5 ShowPivot(flags bool), 6 Tap(x,y; flags additive,
 * detail filter 0..3 or UINT32_MAX=current), 7 DoubleTap(x,y),
 * 8 LongPress(x,y), 9 ContextAction(x,y; detail Right=0/Long=1/Squeeze=2),
 * 10 BoxUpdate(x0,y0,x1,y1), 11 BoxEnd(same; detail Window=0/Crossing=1),
 * 12 BoxCancel, 13 Hover(x,y), 14 PaletteRequest(x,y), 15 ToggleProjection,
 * 16 Rejected(detail pointer id, flags Palm=0/Unexpected=1).
 * device is pointer kind for Tap/LongPress/Hover. Unused fields zero. */
typedef struct BcInputAction {
    uint32_t kind, flags, device, detail;
    double values[4];
} BcInputAction;
/* Data-only extension seams, no built-in behavior. Up to three clip planes
 * (normal.xyz,w), finite and active normals nonzero. Alphas [0,1];
 * dim_unchanged/overlay_mode 0 or 1. Reserved zero; copied into FrameStyle.
 * Core uses neutral revision behavior; advanced revision semantics belong to
 * the extension. No callback, shader or stencil-cap implementation is installed. */
typedef struct BcHooks {
    uint32_t size, active_count, reserved[2];
    float planes[3][4];
    float old_alpha, new_alpha;
    uint32_t dim_unchanged, overlay_mode;
} BcHooks;
typedef struct BcIdPair {
    uint32_t instance_id, local_face_id;
} BcIdPair;
typedef struct BcStepFace {
    uint32_t instance_id, local_face_id;
    uint64_t step_face_id;
} BcStepFace;

/* Pure version query, no handle; returns zero only if unwinding was caught. */
uint32_t bc_viewport_abi_version(void);
/* Required out receives borrowed NUL-terminated thread-local text. Lifetime:
 * until next facade call on THIS thread (this getter does not invalidate it).
 * Never free/mutate. No handle or synchronization needed. BC_OK clears error. */
BcStatus bc_viewport_last_error_message(const char **out);
/* Required descriptor/out; out set NULL on failure. Own handle until destroy. */
BcStatus bc_viewport_create_headless(const BcHeadlessDesc *desc, BcViewportHandle **out);
/* Required descriptor/out; out=NULL on every failure. On success the handle owns
 * a surface that borrows the host view until destroy. */
BcStatus bc_viewport_create_surface(const BcSurfaceDesc *desc, BcViewportHandle **out);
/* NULL-safe, repeated destroy BC_OK. Stale handles otherwise WRONG_STATE.
 * Caller serializes even against other destroy calls. Never frees host memory.
 * On Apple, destroy a surface handle on the main thread (both surface creation
 * and destroy are main-thread operations there). */
BcStatus bc_viewport_destroy(BcViewportHandle *handle);
/* Replaces the render targets; same extent limits as create; scene preserved.
 * A surface handle also reconfigures its swapchain; extent, attachments and
 * picker move together or not at all. */
BcStatus bc_viewport_resize(BcViewportHandle *handle, uint32_t width, uint32_t height);
/* Borrowed for call: three complete SLART001 artifacts, max 256 MiB each.
 * Zero/truncated/garbage bytes fail SCENE_LOAD. Nonzero lengths require pointers.
 * Atomic replacement; resets explode/visibility/input/pivot/camera and fits.
 * Failed decode/load leaves previous scene intact. No STEP parser involved. */
BcStatus bc_viewport_load_scene(BcViewportHandle *handle,
    const uint8_t *mesh, size_t mesh_len, const uint8_t *ebom, size_t ebom_len,
    const uint8_t *audit, size_t audit_len);
/* mode 0 ortho/1 perspective; preserves projected scale. */
BcStatus bc_viewport_set_projection(BcViewportHandle *handle, uint32_t mode);
/* Fits current exploded scene with the default 1.1 margin; requires scene. */
BcStatus bc_viewport_fit(BcViewportHandle *handle);
/* view Front=0/Back=1/Left=2/Right=3/Top=4/Bottom=5/HomeIso=6/TrueIso=7. */
BcStatus bc_viewport_standard_view(BcViewportHandle *handle, uint32_t view);
/* Picks a face at logical pixel then aligns normal, auto-ortho; no hit WRONG_STATE. */
BcStatus bc_viewport_align_to_face(BcViewportHandle *handle, double x, double y);
/* mode AutoSet=0/LockSet=1/Unlock=2/ClearToCenter=3; x/y/z always finite.
 * AutoSet preserves an existing lock. Unlock/Clear ignore supplied point. */
BcStatus bc_viewport_set_pivot(BcViewportHandle *handle, uint32_t mode, double x, double y, double z);
/* Finite logical-pixel delta; caller owns handle, no host data retained. */
BcStatus bc_viewport_orbit(BcViewportHandle *handle, double dx, double dy);
/* Finite logical-pixel delta; caller owns handle, no host data retained. */
BcStatus bc_viewport_pan(BcViewportHandle *handle, double dx, double dy);
/* Positive finite factor, cursor must be in viewport; dynamic limits clamp. */
BcStatus bc_viewport_zoom(BcViewportHandle *handle, double x, double y, double factor);
/* Required caller-owned out: dynamic zoom bounds and ortho scale bar/pivot.
 * Perspective scale_present=0, lengths zero. No borrowed pointers returned. */
BcStatus bc_viewport_camera_info(BcViewportHandle *handle, BcCameraInfo *out);
/* mode ShadedEdges=0/Shaded=1/Wireframe=2; theme Dark=0/Light=1;
 * use_step_color bool; OIT Auto=0/Exact=1/WBOIT=2. Edge/ghost width and alpha
 * use the ViewportParams baseline (not arbitrary host overrides). */
BcStatus bc_viewport_set_display(BcViewportHandle *handle, uint32_t mode,
    uint32_t theme, uint32_t use_step_color, uint32_t oit);
/* op Hide=0/Show=1/IsolateWithGhost=2/ShowAll=3; IDs one-based, in current view.
 * NULL ids allowed only count=0; isolate needs nonempty IDs. Borrowed for call.
 * Hidden wins over isolated; hiding every isolated member keeps non-members
 * ghosted and non-pickable. Show restores membership, not blanket visibility.
 * Showing a non-member keeps it ghosted. ShowAll resets hides/isolation. */
BcStatus bc_viewport_visibility(BcViewportHandle *handle, uint32_t op, const uint32_t *ids, size_t count);
/* Finite amount clamped [0,1] by ExplodeSpec::new; mode Axial=0/Radial=1. */
BcStatus bc_viewport_set_explode(BcViewportHandle *handle, float amount, uint32_t mode);
/* Required borrowed input; copied; no foreign callbacks. */
BcStatus bc_viewport_set_hooks(BcViewportHandle *handle, const BcHooks *hooks);
/* Data-only SECTION_EXCLUDE bit setter. IDs borrowed; NULL only count=0. */
BcStatus bc_viewport_section_exclude(BcViewportHandle *handle,
    const uint32_t *ids, size_t count, uint32_t exclude);
/* Pixel pick; kind 0..3, input Mouse=0/TouchOrStylus=1; required caller out.
 * No hit is BC_OK/found=0. Pixel out of bounds OUT_OF_RANGE. Requires scene. */
BcStatus bc_viewport_pick(BcViewportHandle *handle, double x, double y,
    uint32_t kind, uint32_t input, BcPickResult *out);
/* Cycle modulo available depth-ordered hits (max 8); caller owns required out. */
BcStatus bc_viewport_select_other(BcViewportHandle *handle,
    double x, double y, uint32_t cycle, BcPickResult *out);
/* Face hover query with point/normal/STEP id; caller owns required out. */
BcStatus bc_viewport_hover(BcViewportHandle *handle, double x, double y, BcPickResult *out);
/* Render current headless extent and read tightly packed top-left sRGB RGBA8.
 * Caller buffer, required result. NULL/0 queries byte count; scene required.
 * Headless handles only: a surface handle returns BC_STATUS_WRONG_STATE. */
BcStatus bc_viewport_render(BcViewportHandle *handle, uint8_t *rgba, size_t capacity, BcArrayResult *result);
/* Requires ABI >= 0x00010100. Renders one frame at the current scene/camera/
 * style into the handle's surface and presents it; requires a scene.
 * Surface handles only: a headless handle returns BC_STATUS_WRONG_STATE.
 * Call once per frame after any scene, camera, style or resize change. */
BcStatus bc_viewport_present(BcViewportHandle *handle);
/* Independent OffscreenCaptureService snapshot; encoding RGBA8=0/PNG=1.
 * Explicit width/height; same extent limits; caller bytes/result as render.
 * PNG is lossless RGBA8 with sRGB chunk. Never mutates interactive viewport. */
BcStatus bc_viewport_capture_color(BcViewportHandle *handle, uint32_t width,
    uint32_t height, uint32_t encoding, uint8_t *bytes, size_t capacity, BcArrayResult *result);
/* Offscreen reportIDs: row-major instance/local face pairs, background [0,0].
 * Sorted distinct STEP mapping metadata. Hidden/ghost excluded; clipping and
 * SECTION_EXCLUDE honored. Required results; independent caller capacities,
 * NULL/0 queries allowed. Counts are pairs/metadata RECORDS, not scalar u32s. */
BcStatus bc_viewport_capture_ids(BcViewportHandle *handle, uint32_t width, uint32_t height,
    BcIdPair *pairs, size_t pair_capacity, BcArrayResult *pair_result,
    BcStepFace *metadata, size_t metadata_capacity, BcArrayResult *metadata_result);
/* Required event borrowed/copied for call; queues host actions, no auto-navigation. */
BcStatus bc_viewport_submit_pointer(BcViewportHandle *handle, const BcPointerEvent *event);
/* Required event borrowed/copied for call, queues actions; finite deltas. */
BcStatus bc_viewport_submit_scroll(BcViewportHandle *handle, const BcScrollEvent *event);
/* Required event borrowed/copied for call, data-only hardware intent. */
BcStatus bc_viewport_submit_aux(BcViewportHandle *handle, const BcAuxEvent *event);
/* Monotonic nonnegative ms; advances long-press/pivot timers and queues actions. */
BcStatus bc_viewport_tick(BcViewportHandle *handle, double timestamp_ms);
/* Required result and caller action array. NULL/0 queries without consuming.
 * Drains written actions only; truncated remainder stays queued in order. */
BcStatus bc_viewport_read_input(BcViewportHandle *handle,
    BcInputAction *actions, size_t capacity, BcArrayResult *result);

#ifdef __cplusplus
}
#endif

#endif /* BC_VIEWPORT_H */
