// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use crate::abi::*;
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    codec::slart001::{decode_ebom_meta, decode_import_audit, decode_mesh_edges},
    input::InputArbiter,
    scene::{IsolateMode, SceneDesc, SceneStore},
};
use bc_viewport_gpu::{
    FrameStyle, GpuBackendAdapter, GpuError, GpuSceneBuffers, HeadlessRenderer,
    NativeSurfaceHandle, NativeSurfaceKind, SurfaceRenderer, SurfaceTarget,
    offscreen::{OffscreenCaptureService, encode_png},
    picking_service::PickingService,
};
use bc_viewport_types::*;
use glam::DVec3;
use std::{
    cell::RefCell,
    collections::{HashSet, VecDeque},
    ffi::{CString, c_char},
    mem::{align_of, size_of},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::{self, NonNull},
    sync::{Mutex, OnceLock},
};

type Result<T = ()> = std::result::Result<T, (BcStatus, String)>;
const LIVE: u64 = 0x4243_5650_0001_0000;
const DEAD: u64 = 0x4243_5650_dead_0000;
const MAX_ELEMENTS: usize = 16 * 1024 * 1024;
const MAX_SECTION: usize = 256 * 1024 * 1024;

/// Stable tombstone; the payload is freed at destroy, this small token is
/// retained to reject stale pointers without dereferencing freed memory/ABA.
pub struct BcViewportHandle {
    magic: u64,
    generation: u64,
    state: Option<Box<State>>,
}
struct State {
    view: View,
    picker: PickingService,
    capture: OffscreenCaptureService,
    scene: SceneStore,
    camera: CameraCore,
    style: FrameStyle,
    input: InputArbiter,
    actions: VecDeque<BcInputAction>,
    width: u32,
    height: u32,
    timestamp: f64,
}
/// Headless handles read frames back; surface handles present them.
enum View {
    Headless(Box<HeadlessRenderer>),
    Surface(Box<SurfaceRenderer>),
}
thread_local! {
    static ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
    #[cfg(test)]
    static PANIC_RECORD_ERROR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn registry() -> &'static Mutex<HashSet<usize>> {
    static REGISTRY: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashSet::new()))
}
fn error(status: BcStatus, message: impl ToString) -> (BcStatus, String) {
    (status, message.to_string())
}
fn require(ok: bool, message: &str) -> Result {
    if ok {
        Ok(())
    } else {
        Err(error(BcStatus::InvalidArgument, message))
    }
}
fn record_error(message: String) {
    ERROR.with(|e| {
        let mut slot = e.borrow_mut();
        #[cfg(test)]
        if PANIC_RECORD_ERROR.replace(false) {
            panic!("induced error-recording panic");
        }
        *slot = CString::new(message.replace('\0', "?")).unwrap();
    });
}
fn boundary(f: impl FnOnce() -> Result) -> BcStatus {
    match catch_unwind(AssertUnwindSafe(|| {
        let (status, message) = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => (BcStatus::Ok, String::new()),
            Ok(Err(e)) => e,
            Err(payload) => {
                // Foreign panic payloads can panic in Drop; do not run their
                // destructors on the return path of a C boundary.
                std::mem::forget(payload);
                (
                    BcStatus::Panic,
                    "panic contained; destroy this handle; other handles remain usable".into(),
                )
            }
        };
        record_error(message);
        status
    })) {
        Ok(status) => status,
        Err(payload) => {
            std::mem::forget(payload);
            BcStatus::Panic
        }
    }
}
fn check<T>(p: *const T) -> Result {
    require(
        !p.is_null() && (p as usize) % align_of::<T>() == 0,
        "NULL or misaligned pointer",
    )
}
unsafe fn get<T: Copy>(p: *const T) -> Result<T> {
    check(p)?;
    // Descriptor prefixes must be readable before the rest of the struct.
    let declared = unsafe { p.cast::<u32>().read() } as usize;
    require(declared >= size_of::<T>(), "descriptor size too small")?;
    Ok(unsafe { p.read() })
}
unsafe fn put<T>(p: *mut T, value: T) -> Result {
    check(p)?;
    unsafe { p.write(value) };
    Ok(())
}
fn buffer<T>(p: *const T, n: usize, limit: usize) -> Result {
    if n > limit || n > isize::MAX as usize / size_of::<T>().max(1) {
        return Err(error(BcStatus::OutOfRange, "length exceeds ABI limit"));
    }
    if n == 0 {
        return Ok(());
    }
    check(p)?;
    Ok(())
}
unsafe fn slice<'a, T>(p: *const T, n: usize, limit: usize) -> Result<&'a [T]> {
    buffer(p, n, limit)?;
    if n == 0 {
        return Ok(&[]);
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}
unsafe fn output<T: Copy>(
    p: *mut T,
    cap: usize,
    values: &[T],
    result: *mut BcArrayResult,
) -> Result {
    check(result)?;
    buffer(p.cast_const(), cap, MAX_SECTION)?;
    let n = cap.min(values.len());
    if n != 0 {
        unsafe { ptr::copy_nonoverlapping(values.as_ptr(), p, n) };
    }
    unsafe {
        put(
            result,
            BcArrayResult {
                required: values.len() as u64,
                written: n as u64,
                truncated: u32::from(n < values.len()),
                reserved: 0,
            },
        )
    }
}
unsafe fn token<'a>(h: *mut BcViewportHandle) -> Result<&'a mut BcViewportHandle> {
    if h.is_null() {
        return Err(error(BcStatus::NullHandle, "NULL handle"));
    }
    let known = registry()
        .lock()
        .map_err(|_| error(BcStatus::Internal, "registry lock"))?
        .contains(&(h as usize));
    if !known {
        return Err(error(BcStatus::InvalidArgument, "unknown handle"));
    }
    Ok(unsafe { &mut *h })
}
unsafe fn state<'a>(h: *mut BcViewportHandle) -> Result<&'a mut State> {
    let t = unsafe { token(h)? };
    if t.magic != LIVE || t.generation == 0 {
        return Err(error(BcStatus::WrongState, "destroyed handle"));
    }
    t.state
        .as_deref_mut()
        .ok_or_else(|| error(BcStatus::WrongState, "missing handle payload"))
}
fn finite(v: &[f64]) -> Result {
    require(v.iter().all(|x| x.is_finite()), "non-finite float")
}
fn boolean(v: u32) -> Result<bool> {
    require(v <= 1, "boolean must be 0 or 1")?;
    Ok(v != 0)
}
fn theme(v: u32) -> Result<ThemeKind> {
    match v {
        0 => Ok(ThemeKind::Dark),
        1 => Ok(ThemeKind::Light),
        _ => Err(error(BcStatus::InvalidArgument, "theme enum")),
    }
}
fn filter(v: u32) -> Result<SelectionFilter> {
    match v {
        0 => Ok(SelectionFilter::Part),
        1 => Ok(SelectionFilter::Face),
        2 => Ok(SelectionFilter::Edge),
        3 => Ok(SelectionFilter::Vertex),
        _ => Err(error(BcStatus::InvalidArgument, "pick kind enum")),
    }
}
fn gpu<T>(v: std::result::Result<T, impl std::fmt::Display>) -> Result<T> {
    v.map_err(|e| error(BcStatus::Gpu, e))
}
fn camera<T>(v: std::result::Result<T, impl std::fmt::Display>) -> Result<T> {
    v.map_err(|e| error(BcStatus::InvalidArgument, e))
}
fn scene<T>(v: std::result::Result<T, impl std::fmt::Display>) -> Result<T> {
    v.map_err(|e| error(BcStatus::SceneLoad, e))
}
impl View {
    fn backend(&self) -> &GpuBackendAdapter {
        match self {
            Self::Headless(r) => r.backend(),
            Self::Surface(r) => r.backend(),
        }
    }
    fn scene_buffers(&self) -> Option<&GpuSceneBuffers> {
        match self {
            Self::Headless(r) => r.scene_buffers(),
            Self::Surface(r) => r.scene_buffers(),
        }
    }
    fn resize(&mut self, width: u32, height: u32) -> std::result::Result<(), GpuError> {
        match self {
            Self::Headless(r) => r.resize(width, height),
            Self::Surface(r) => r.resize(width, height),
        }
    }
    /// Uploads the scene for picking. The surface path never acquires a
    /// swapchain image here, so an acquire failure cannot alter selection.
    fn sync_scene(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> std::result::Result<(), GpuError> {
        match self {
            Self::Headless(r) => r.render_frame(scene, camera, style),
            Self::Surface(r) => r.sync_scene(scene, style),
        }
    }
    fn is_surface(&self) -> bool {
        matches!(self, Self::Surface(_))
    }

    /// One presented frame; only surface handles own a swapchain.
    fn present(
        &mut self,
        scene: &SceneStore,
        camera: &CameraCore,
        style: &FrameStyle,
    ) -> std::result::Result<(), GpuError> {
        match self {
            Self::Headless(_) => Err(GpuError("headless handle has no surface".into())),
            Self::Surface(r) => r.render_and_present(scene, camera, style),
        }
    }
}

impl State {
    fn vp(&self) -> ViewportRect {
        ViewportRect::try_new(self.width.into(), self.height.into()).unwrap()
    }
    fn loaded(&self) -> Result {
        require(self.scene.scene().is_some(), "no scene loaded")
            .map_err(|(_, e)| error(BcStatus::WrongState, e))
    }
    fn extent(&self, w: u32, h: u32) -> Result {
        if u64::from(w) * u64::from(h) > MAX_ELEMENTS as u64 {
            return Err(error(BcStatus::OutOfRange, "pixel budget exceeds 16777216"));
        }
        self.capture
            .validate_resolution(w, h)
            .map_err(|e| error(BcStatus::OutOfRange, e))
    }
    fn sync(&mut self) -> Result {
        self.loaded()?;
        gpu(self.view.sync_scene(&self.scene, &self.camera, &self.style))?;
        gpu(self.picker.sync(
            self.view.backend(),
            &self.scene,
            self.view
                .scene_buffers()
                .ok_or_else(|| error(BcStatus::Internal, "no GPU scene"))?,
            &self.camera,
            &self.style.clip,
        ))?;
        Ok(())
    }
    fn point(&self, x: f64, y: f64) -> Result {
        finite(&[x, y])?;
        if x < 0.0 || y < 0.0 || x >= self.width as f64 || y >= self.height as f64 {
            return Err(error(BcStatus::OutOfRange, "pixel outside viewport"));
        }
        Ok(())
    }
    fn time(&mut self, t: f64) -> Result {
        finite(&[t])?;
        require(
            t >= self.timestamp && t >= 0.0,
            "timestamps must be nonnegative and monotonic",
        )?;
        self.timestamp = t;
        Ok(())
    }
    fn queue(&mut self, actions: Vec<InputAction>) -> Result {
        if self.actions.len() + actions.len() > MAX_ELEMENTS {
            return Err(error(BcStatus::OutOfRange, "input queue full"));
        }
        self.actions.extend(actions.into_iter().map(action));
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bc_viewport_abi_version() -> u32 {
    catch_unwind(|| BC_VIEWPORT_ABI_VERSION).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_last_error_message(out: *mut *const c_char) -> BcStatus {
    // Do not use boundary: that would invalidate the returned TLS string.
    match catch_unwind(AssertUnwindSafe(|| {
        check(out)?;
        ERROR.with(|e| unsafe { out.write(e.borrow().as_ptr()) });
        Ok::<_, (BcStatus, String)>(())
    })) {
        Ok(Ok(())) => BcStatus::Ok,
        Ok(Err((s, _))) => s,
        Err(_) => BcStatus::Panic,
    }
}
/// A handle that exists but is not published to the host yet. It owns a plain
/// `Box`, so nothing reaches the registry until publication; dropping it on a
/// failure path frees all GPU state with no registry trace at all.
struct PendingHandle(Box<BcViewportHandle>);

impl PendingHandle {
    fn new(state: State) -> Self {
        Self(Box::new(BcViewportHandle {
            magic: LIVE,
            generation: 1,
            state: Some(Box::new(state)),
        }))
    }

    /// Address the handle will have once published; used by tests to assert that
    /// an unpublished handle never enters the registry.
    #[cfg(test)]
    fn address(&self) -> usize {
        ptr::from_ref(&*self.0) as usize
    }

    /// Registers the handle and returns its stable address. This is the only
    /// point where an unpublished handle becomes reachable from the registry.
    fn publish(self) -> Result<*mut BcViewportHandle> {
        let pointer = Box::into_raw(self.0);
        let mut registered = false;
        let result = (|| {
            // SAFETY: `pointer` came from `Box::into_raw` just above and is live.
            registry()
                .lock()
                .map_err(|_| error(BcStatus::Internal, "registry lock"))?
                .insert(pointer as usize);
            registered = true;
            Ok(())
        })();
        if result.is_err() {
            // SAFETY: still owned here; `Box::from_raw` reclaims it exactly once.
            drop(unsafe { Box::from_raw(pointer) });
        }
        result.map(|()| pointer)
    }
}

/// Create-path boundary. Containment order mirrors [`boundary`]:
/// `out` cleared → operation → inner panic payload consumed and forgotten →
/// message recorded → handle registered and published only on full success.
/// On success the recorded message is EMPTY, so `BC_OK` clears the last-error
/// slot exactly as on a non-panicking [`boundary`] path. A recording panic or a
/// panicking operation therefore leaves `out` NULL and no registry entry.
fn boundary_create(
    out: *mut *mut BcViewportHandle,
    f: impl FnOnce() -> Result<PendingHandle>,
) -> BcStatus {
    let body = || -> BcStatus {
        // `out` is NULL before anything is built.
        if let Err((status, message)) = unsafe { put(out, ptr::null_mut()) } {
            record_error(message);
            return status;
        }
        // The inner result is consumed here, so no panic payload or handle is
        // alive while the message is being recorded below.
        let (status, message, pending) = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(pending)) => (BcStatus::Ok, String::new(), Some(pending)),
            Ok(Err((status, message))) => (status, message, None),
            Err(payload) => {
                // Never run a foreign payload's destructor on the return path.
                std::mem::forget(payload);
                (
                    BcStatus::Panic,
                    "panic contained; destroy this handle; other handles remain usable".into(),
                    None,
                )
            }
        };
        // Fenced: a panic while recording drops `pending` (freeing GPU state
        // without a registry entry) and never publishes.
        record_error(message);
        let Some(pending) = pending else {
            return status;
        };
        // Register, then publish; a failed write unregisters and frees.
        let pointer = match PendingHandle::publish(pending) {
            Ok(pointer) => pointer,
            Err((status, message)) => {
                record_error(message);
                return status;
            }
        };
        if let Err((status, message)) = unsafe { put(out, pointer) } {
            // SAFETY: the pointer is registered and still unseen by the host.
            unsafe { bc_viewport_destroy(pointer) };
            record_error(message);
            return status;
        }
        BcStatus::Ok
    };
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(payload) => {
            std::mem::forget(payload);
            BcStatus::Panic
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_create_headless(
    desc: *const BcHeadlessDesc,
    out: *mut *mut BcViewportHandle,
) -> BcStatus {
    boundary_create(out, || {
        let d = unsafe { get(desc)? };
        require(
            d.size as usize >= size_of::<BcHeadlessDesc>() && d.reserved == [0; 3],
            "descriptor size/reserved",
        )?;
        let theme = theme(d.theme)?;
        require(d.backend == 0, "only auto backend (0) supported")?;
        if d.width == 0
            || d.height == 0
            || u64::from(d.width) * u64::from(d.height) > MAX_ELEMENTS as u64
        {
            return Err(error(BcStatus::OutOfRange, "invalid extent"));
        }
        let backend = gpu(GpuBackendAdapter::new())?;
        let capture = OffscreenCaptureService::new(&backend);
        capture
            .validate_resolution(d.width, d.height)
            .map_err(|e| error(BcStatus::OutOfRange, e))?;
        let renderer = gpu(HeadlessRenderer::new(&backend, d.width, d.height))?;
        let picker = gpu(PickingService::new(&backend, d.width, d.height))?;
        let state = State {
            view: View::Headless(Box::new(renderer)),
            picker,
            capture,
            scene: SceneStore::new(),
            camera: CameraCore::default(),
            style: FrameStyle {
                theme,
                ..Default::default()
            },
            input: InputArbiter::default(),
            actions: VecDeque::new(),
            width: d.width,
            height: d.height,
            timestamp: 0.0,
        };
        Ok(PendingHandle::new(state))
    })
}
/// Validated `BcSurfaceDesc`, ready for OS mapping. Kept separate so the
/// validation order and the kind/dispatch rule are testable without a view.
struct SurfaceRequest {
    handle: NativeSurfaceHandle,
    width: u32,
    height: u32,
    theme: ThemeKind,
}

/// Validation order: pointers, descriptor size/reserved, backend, theme, extent,
/// kind range, window presence, the `display` rule for kinds 0/1/2, then OS
/// mapping, then the `display` rule for kinds 4/5. Every failure leaves `out` NULL and never touches the window.
unsafe fn surface_request(desc: *const BcSurfaceDesc) -> Result<SurfaceRequest> {
    let d = unsafe { get(desc)? };
    require(
        d.size as usize >= size_of::<BcSurfaceDesc>() && d.reserved == [0; 2],
        "surface descriptor",
    )?;
    require(d.backend == 0, "only auto backend (0) supported")?;
    let theme = theme(d.theme)?;
    if d.width == 0
        || d.height == 0
        || u64::from(d.width) * u64::from(d.height) > MAX_ELEMENTS as u64
    {
        return Err(error(BcStatus::OutOfRange, "surface extent"));
    }
    require(d.kind <= 5, "surface kind enum")?;
    if d.window.is_null() {
        return Err(error(BcStatus::InvalidArgument, "window handle required"));
    }
    if d.kind <= 2 {
        require(d.display.is_null(), "display must be NULL for this kind")?;
    }
    // Any kind on a foreign OS is rejected here, before the pointer is used.
    let kind = NativeSurfaceKind::from_index(d.kind)
        .filter(|kind| kind.is_supported_on(std::env::consts::OS))
        .ok_or_else(|| {
            error(
                BcStatus::Unsupported,
                format!(
                    "surface kind {} is unavailable on {}",
                    d.kind,
                    std::env::consts::OS
                ),
            )
        })?;
    // SAFETY: a nonzero, suitably aligned address was validated and the OS
    // mapping proved this kind is native here; the host keeps it alive.
    let view = unsafe { NonNull::new_unchecked(d.window) };
    let handle = match kind {
        NativeSurfaceKind::AppKit => NativeSurfaceHandle::AppKit { ns_view: view },
        NativeSurfaceKind::UiKit => NativeSurfaceHandle::UiKit { ui_view: view },
        NativeSurfaceKind::AndroidNdk => NativeSurfaceHandle::AndroidNdk {
            a_native_window: view,
        },
        NativeSurfaceKind::Win32 => NativeSurfaceHandle::Win32 {
            hwnd: view,
            hinstance: NonNull::new(d.display),
        },
        NativeSurfaceKind::Wayland => NativeSurfaceHandle::Wayland {
            surface: view,
            display: NonNull::new(d.display).ok_or_else(|| {
                error(BcStatus::InvalidArgument, "display required for this kind")
            })?,
        },
        NativeSurfaceKind::Xlib => NativeSurfaceHandle::Xlib {
            window: d.window as usize as std::ffi::c_ulong,
            display: NonNull::new(d.display).ok_or_else(|| {
                error(BcStatus::InvalidArgument, "display required for this kind")
            })?,
        },
    };
    Ok(SurfaceRequest {
        handle,
        width: d.width,
        height: d.height,
        theme,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_create_surface(
    desc: *const BcSurfaceDesc,
    out: *mut *mut BcViewportHandle,
) -> BcStatus {
    boundary_create(out, || {
        let request = unsafe { surface_request(desc)? };
        // SAFETY: the descriptor's view belongs to the host and outlives the
        // handle; the host keeps it alive until destroy.
        let (backend, target) =
            unsafe { SurfaceTarget::from_native(request.handle, request.width, request.height) }
                .map_err(|e| error(BcStatus::Gpu, e))?;
        // Staged allocations: nothing is published unless the device is still
        // valid and no allocation raised a Validation/OutOfMemory/Internal error.
        let renderer = gpu(bc_viewport_gpu::ValidationLog::scopes_checked(
            &backend,
            || SurfaceRenderer::new(target),
        ))?;
        let renderer = gpu(renderer)?;
        let picker = gpu(bc_viewport_gpu::ValidationLog::scopes_checked(
            &backend,
            || PickingService::new(&backend, request.width, request.height),
        ))?;
        let picker = gpu(picker)?;
        let capture = OffscreenCaptureService::new(&backend);
        let state = State {
            view: View::Surface(Box::new(renderer)),
            picker,
            capture,
            scene: SceneStore::new(),
            camera: CameraCore::default(),
            style: FrameStyle {
                theme: request.theme,
                ..Default::default()
            },
            input: InputArbiter::default(),
            actions: VecDeque::new(),
            width: request.width,
            height: request.height,
            timestamp: 0.0,
        };
        Ok(PendingHandle::new(state))
    })
}
/// `bc_viewport_destroy` for a surface handle on Apple means releasing the
/// swapchain and the borrowed view reference; like surface creation that must
/// happen on the main thread, which the host guarantees by serializing calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_destroy(h: *mut BcViewportHandle) -> BcStatus {
    boundary(|| {
        if h.is_null() {
            return Ok(());
        }
        let t = unsafe { token(h)? };
        if t.magic == DEAD {
            return Ok(());
        }
        t.magic = DEAD;
        t.generation = 0;
        drop(t.state.take());
        Ok(())
    })
}
/// Two-stage resize: the replacement picker is built **first**, and the renderer
/// (plus the swapchain on a surface handle) is committed only if the picker
/// succeeded. The caller publishes the picker and the logical extent afterwards,
/// so a failure at either stage leaves extent, picker and dimensions consistent.
/// Split out so the ordering is testable without a real device.
fn staged_resize<P>(
    stage_picker: impl FnOnce() -> Result<P>,
    commit_renderer: impl FnOnce() -> Result,
) -> Result<P> {
    let picker = stage_picker()?;
    commit_renderer()?;
    Ok(picker)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_resize(
    h: *mut BcViewportHandle,
    width: u32,
    height: u32,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.extent(width, height)?;
        let backend = s.view.backend().clone();
        let picker = staged_resize(
            || {
                gpu(bc_viewport_gpu::ValidationLog::scopes_checked(
                    &backend,
                    || PickingService::new(&backend, width, height),
                ))
                .and_then(gpu)
            },
            || gpu(s.view.resize(width, height)),
        )?;
        // Publish only after both stages succeeded.
        s.picker = picker;
        s.width = width;
        s.height = height;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_load_scene(
    h: *mut BcViewportHandle,
    mesh: *const u8,
    mesh_len: usize,
    ebom: *const u8,
    ebom_len: usize,
    audit: *const u8,
    audit_len: usize,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        let m = unsafe { slice(mesh, mesh_len, MAX_SECTION)? };
        let e = unsafe { slice(ebom, ebom_len, MAX_SECTION)? };
        let a = unsafe { slice(audit, audit_len, MAX_SECTION)? };
        let desc = SceneDesc {
            bodies: scene(decode_mesh_edges(m))?,
            ebom: scene(decode_ebom_meta(e))?,
            audit: scene(decode_import_audit(a))?,
        };
        let mut replacement = s.scene.clone();
        scene(replacement.load(desc))?;
        let mut cam = CameraCore::default();
        camera(cam.home(&replacement.exploded_scene_aabb(), s.vp()))?;
        s.scene = replacement;
        s.camera = cam;
        s.input = InputArbiter::default();
        s.actions.clear();
        s.timestamp = 0.0;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_set_projection(
    h: *mut BcViewportHandle,
    mode: u32,
) -> BcStatus {
    boundary(|| {
        let mode = match mode {
            0 => ProjectionMode::Ortho,
            1 => ProjectionMode::Perspective,
            _ => return Err(error(BcStatus::InvalidArgument, "projection enum")),
        };
        unsafe { state(h)? }.camera.set_projection(mode);
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_fit(h: *mut BcViewportHandle) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.loaded()?;
        camera(
            s.camera
                .fit_aabb(&s.scene.exploded_scene_aabb(), s.vp(), 1.1),
        )?;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_standard_view(
    h: *mut BcViewportHandle,
    view: u32,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        let v = StandardView::ALL
            .get(view as usize)
            .ok_or_else(|| error(BcStatus::InvalidArgument, "standard view enum"))?;
        s.camera.set_standard_view(*v, true);
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_align_to_face(
    h: *mut BcViewportHandle,
    x: f64,
    y: f64,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.point(x, y)?;
        s.sync()?;
        let hit = s
            .picker
            .hover_surface_query(&s.scene, x, y, &s.camera, &s.style.clip)
            .ok_or_else(|| error(BcStatus::WrongState, "no face at pixel"))?;
        camera(s.camera.align_to_face(
            DVec3::from_array(hit.world_normal),
            DVec3::from_array(hit.world_point),
            true,
        ))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_set_pivot(
    h: *mut BcViewportHandle,
    mode: u32,
    x: f64,
    y: f64,
    z: f64,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        finite(&[x, y, z])?;
        let p = DVec3::new(x, y, z);
        match mode {
            0 => {
                camera(s.camera.set_auto_pivot(p))?;
            }
            1 => camera(s.camera.lock_pivot(p))?,
            2 => s.camera.unlock_pivot(),
            3 => camera(s.camera.reset_pivot(s.camera.center()))?,
            _ => return Err(error(BcStatus::InvalidArgument, "pivot mode enum")),
        };
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_orbit(h: *mut BcViewportHandle, dx: f64, dy: f64) -> BcStatus {
    boundary(|| {
        finite(&[dx, dy])?;
        let s = unsafe { state(h)? };
        camera(s.camera.orbit(dx, dy, s.vp()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_pan(h: *mut BcViewportHandle, dx: f64, dy: f64) -> BcStatus {
    boundary(|| {
        finite(&[dx, dy])?;
        let s = unsafe { state(h)? };
        camera(s.camera.pan(dx, dy, s.vp()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_zoom(
    h: *mut BcViewportHandle,
    x: f64,
    y: f64,
    factor: f64,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.point(x, y)?;
        finite(&[factor])?;
        camera(s.camera.zoom_at(x, y, factor, s.vp()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_camera_info(
    h: *mut BcViewportHandle,
    out: *mut BcCameraInfo,
) -> BcStatus {
    boundary(|| {
        check(out)?;
        let s = unsafe { state(h)? };
        let limits = s.camera.zoom_limits();
        let bar = s.camera.scale_bar_mm(s.vp(), &ViewportParams::BASELINE);
        unsafe {
            put(
                out,
                BcCameraInfo {
                    zoom_min: limits.min_height,
                    zoom_max: limits.max_height,
                    scale_length_mm: bar.map_or(0.0, |v| v.length_mm),
                    scale_width_px: bar.map_or(0.0, |v| v.width_logical_px),
                    pivot_locked: u32::from(s.camera.pivot().is_locked()),
                    projection: s.camera.projection() as u32,
                    scale_present: u32::from(bar.is_some()),
                    reserved: 0,
                },
            )
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_set_display(
    h: *mut BcViewportHandle,
    mode: u32,
    theme_kind: u32,
    use_step_color: u32,
    oit: u32,
) -> BcStatus {
    boundary(|| {
        let mode = match mode {
            0 => DisplayMode::ShadedWithEdges,
            1 => DisplayMode::Shaded,
            2 => DisplayMode::Wireframe,
            _ => return Err(error(BcStatus::InvalidArgument, "display enum")),
        };
        let theme = theme(theme_kind)?;
        let step = boolean(use_step_color)?;
        let oit = match oit {
            0 => OitMode::Auto,
            1 => OitMode::ExactTierA,
            2 => OitMode::WboitTierB,
            _ => return Err(error(BcStatus::InvalidArgument, "OIT enum")),
        };
        let s = unsafe { state(h)? };
        s.style.display_mode = mode;
        s.style.theme = theme;
        s.style.use_step_color = step;
        s.style.oit_mode = oit;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_visibility(
    h: *mut BcViewportHandle,
    op: u32,
    ids: *const u32,
    count: usize,
) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.loaded()?;
        require(op <= 3, "visibility operation enum")?;
        let ids = unsafe { slice(ids, count, MAX_ELEMENTS)? };
        for id in ids {
            require(
                s.scene.visibility().is_in_view(InstanceId(*id)),
                "unknown/out-of-view instance",
            )?;
        }
        require(op != 2 || !ids.is_empty(), "isolate requires ids")?;
        let ids: Vec<_> = ids.iter().copied().map(InstanceId).collect();
        scene(s.scene.edit_visibility(|v| match op {
            0 => v.hide(&ids),
            1 => v.show(&ids),
            2 => v.isolate_ids(&ids, IsolateMode::Ghost),
            3 => {
                v.show_all();
                Ok(())
            }
            _ => unreachable!(),
        }))?
        .map_err(|e| error(BcStatus::OutOfRange, e))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_set_explode(
    h: *mut BcViewportHandle,
    amount: f32,
    mode: u32,
) -> BcStatus {
    boundary(|| {
        let mode = ExplodeMode::from_u32(mode)
            .ok_or_else(|| error(BcStatus::InvalidArgument, "explode enum"))?;
        let spec = camera(ExplodeSpec::new(amount, mode))?;
        let s = unsafe { state(h)? };
        s.loaded()?;
        scene(s.scene.set_explode(spec))?;
        camera(s.camera.set_scene_bounds(&s.scene.exploded_scene_aabb()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_set_hooks(
    h: *mut BcViewportHandle,
    hooks: *const BcHooks,
) -> BcStatus {
    boundary(|| {
        let d = unsafe { get(hooks)? };
        require(
            d.size as usize >= size_of::<BcHooks>() && d.reserved == [0; 2] && d.active_count <= 3,
            "hook size/count/reserved",
        )?;
        require(
            d.planes.iter().flatten().all(|v| v.is_finite())
                && d.old_alpha.is_finite()
                && d.new_alpha.is_finite(),
            "non-finite hook",
        )?;
        require(
            (0.0..=1.0).contains(&d.old_alpha) && (0.0..=1.0).contains(&d.new_alpha),
            "hook alpha range",
        )?;
        boolean(d.dim_unchanged)?;
        boolean(d.overlay_mode)?;
        for p in d.planes.iter().take(d.active_count as usize) {
            require(
                p[..3].iter().any(|v| *v != 0.0),
                "active plane must have a nonzero normal",
            )?;
        }
        let s = unsafe { state(h)? };
        s.style.clip = ClipPlaneUniform {
            planes: d.planes,
            active_count: d.active_count,
            _pad: [0; 3],
        };
        s.style.revision_blend = RevisionBlendUniform {
            old_alpha: d.old_alpha,
            new_alpha: d.new_alpha,
            dim_unchanged: d.dim_unchanged,
            overlay_mode: d.overlay_mode,
        };
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_section_exclude(
    h: *mut BcViewportHandle,
    ids: *const u32,
    count: usize,
    exclude: u32,
) -> BcStatus {
    boundary(|| {
        let exclude = boolean(exclude)?;
        let ids = unsafe { slice(ids, count, MAX_ELEMENTS)? };
        let s = unsafe { state(h)? };
        s.loaded()?;
        let ids: Vec<_> = ids.iter().map(|v| InstanceId(*v)).collect();
        scene(
            s.scene
                .edit_visibility(|v| v.set_section_exclude(&ids, exclude)),
        )?
        .map_err(|e| error(BcStatus::OutOfRange, e))
    })
}

fn pick_result(s: &State, hit: Option<PickHit>, kind: u32, rank: u32) -> BcPickResult {
    let Some(h) = hit else {
        return BcPickResult {
            kind,
            scene_generation: s.scene.generation().0,
            ..Default::default()
        };
    };
    BcPickResult {
        kind,
        found: 1,
        instance_id: h.instance_id.0,
        local_face_id: h.local_face_id.map_or(0, |v| v.0),
        local_edge_id: h.local_edge_id.map_or(0, |v| v.0),
        local_vertex_id: h.local_vertex_id.map_or(0, |v| v.0),
        rank,
        reserved: 0,
        step_face_id: h.step_face_id.map_or(0, |v| v.0),
        world: h.world_point,
        normal: h.world_normal,
        depth: s
            .camera
            .project_world_to_screen(DVec3::from_array(h.world_point), s.vp())
            .map_or(0.0, |p| p.z),
        ray_t: h.ray_t,
        scene_generation: s.scene.generation().0,
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_pick(
    h: *mut BcViewportHandle,
    x: f64,
    y: f64,
    kind: u32,
    input: u32,
    out: *mut BcPickResult,
) -> BcStatus {
    boundary(|| {
        check(out)?;
        let f = filter(kind)?;
        let input = match input {
            0 => PickInputKind::Mouse,
            1 => PickInputKind::TouchOrStylus,
            _ => return Err(error(BcStatus::InvalidArgument, "pick input enum")),
        };
        let s = unsafe { state(h)? };
        s.point(x, y)?;
        s.sync()?;
        let hit = s
            .picker
            .pick(&s.scene, x, y, f, input, &s.camera, &s.style.clip);
        unsafe { put(out, pick_result(s, hit, kind, 0)) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_select_other(
    h: *mut BcViewportHandle,
    x: f64,
    y: f64,
    cycle: u32,
    out: *mut BcPickResult,
) -> BcStatus {
    boundary(|| {
        check(out)?;
        let s = unsafe { state(h)? };
        s.point(x, y)?;
        s.sync()?;
        let hits = s
            .picker
            .select_other_default(&s.scene, x, y, &s.camera, &s.style.clip);
        let rank = if hits.is_empty() {
            0
        } else {
            cycle as usize % hits.len()
        };
        unsafe { put(out, pick_result(s, hits.get(rank).copied(), 1, rank as u32)) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_hover(
    h: *mut BcViewportHandle,
    x: f64,
    y: f64,
    out: *mut BcPickResult,
) -> BcStatus {
    boundary(|| {
        check(out)?;
        let s = unsafe { state(h)? };
        s.point(x, y)?;
        s.sync()?;
        let hit = s.picker.pick(
            &s.scene,
            x,
            y,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &s.camera,
            &s.style.clip,
        );
        unsafe { put(out, pick_result(s, hit, 1, 0)) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_render(
    h: *mut BcViewportHandle,
    rgba: *mut u8,
    capacity: usize,
    result: *mut BcArrayResult,
) -> BcStatus {
    boundary(|| {
        check(result)?;
        buffer(rgba, capacity, MAX_SECTION)?;
        let s = unsafe { state(h)? };
        s.loaded()?;
        let View::Headless(renderer) = &mut s.view else {
            return Err(error(
                BcStatus::WrongState,
                "surface handles present instead of reading back",
            ));
        };
        let image = gpu(renderer.render_rgba8(&s.scene, &s.camera, &s.style))?;
        unsafe { output(rgba, capacity, &image.pixels, result) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_present(h: *mut BcViewportHandle) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.loaded()?;
        if !s.view.is_surface() {
            return Err(error(
                BcStatus::WrongState,
                "headless handle has no surface to present",
            ));
        }
        gpu(s.view.present(&s.scene, &s.camera, &s.style))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_capture_color(
    h: *mut BcViewportHandle,
    width: u32,
    height: u32,
    encoding: u32,
    bytes: *mut u8,
    capacity: usize,
    result: *mut BcArrayResult,
) -> BcStatus {
    boundary(|| {
        check(result)?;
        buffer(bytes, capacity, MAX_SECTION)?;
        require(encoding <= 1, "capture encoding enum")?;
        let s = unsafe { state(h)? };
        s.loaded()?;
        s.extent(width, height)?;
        let capture = gpu(s
            .capture
            .capture(&s.scene, &s.camera, &s.style, width, height))?;
        let bytes_out = if encoding == 0 {
            capture.color.pixels
        } else {
            encode_png(&capture.color.pixels, width, height)
        };
        unsafe { output(bytes, capacity, &bytes_out, result) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_capture_ids(
    h: *mut BcViewportHandle,
    width: u32,
    height: u32,
    pairs: *mut BcIdPair,
    pair_capacity: usize,
    pair_result: *mut BcArrayResult,
    metadata: *mut BcStepFace,
    metadata_capacity: usize,
    metadata_result: *mut BcArrayResult,
) -> BcStatus {
    boundary(|| {
        check(pair_result)?;
        check(metadata_result)?;
        buffer(pairs, pair_capacity, MAX_ELEMENTS)?;
        buffer(metadata, metadata_capacity, MAX_ELEMENTS)?;
        let s = unsafe { state(h)? };
        s.loaded()?;
        s.extent(width, height)?;
        let c = gpu(s
            .capture
            .capture(&s.scene, &s.camera, &s.style, width, height))?;
        let pairs_out: Vec<_> = c
            .report_ids
            .pixels
            .iter()
            .map(|p| BcIdPair {
                instance_id: p[0],
                local_face_id: p[1],
            })
            .collect();
        let meta: Vec<_> = c
            .report_ids
            .step_faces
            .iter()
            .map(|p| BcStepFace {
                instance_id: p.instance_id,
                local_face_id: p.local_face_id,
                step_face_id: p.step_face_id,
            })
            .collect();
        unsafe {
            output(pairs, pair_capacity, &pairs_out, pair_result)?;
            output(metadata, metadata_capacity, &meta, metadata_result)
        }
    })
}

fn action(a: InputAction) -> BcInputAction {
    let mut o = BcInputAction::default();
    match a {
        InputAction::Orbit { dx, dy } => {
            o.kind = 0;
            o.values = [dx, dy, 0.0, 0.0];
        }
        InputAction::Pan { dx, dy } => {
            o.kind = 1;
            o.values = [dx, dy, 0.0, 0.0];
        }
        InputAction::ZoomAt { x, y, factor } => {
            o.kind = 2;
            o.values = [x, y, factor, 0.0];
        }
        InputAction::Twist { radians } => {
            o.kind = 3;
            o.values[0] = radians;
        }
        InputAction::PivotRequest { x, y } => {
            o.kind = 4;
            o.values = [x, y, 0.0, 0.0];
        }
        InputAction::ShowPivot(v) => {
            o.kind = 5;
            o.flags = u32::from(v);
        }
        InputAction::Tap {
            x,
            y,
            filter_hint,
            additive,
            kind,
        } => {
            o.kind = 6;
            o.values = [x, y, 0.0, 0.0];
            o.detail = filter_hint.map_or(u32::MAX, |v| v as u32);
            o.flags = u32::from(additive);
            o.device = kind as u32;
        }
        InputAction::DoubleTap { x, y } => {
            o.kind = 7;
            o.values = [x, y, 0.0, 0.0];
        }
        InputAction::LongPress { x, y, kind } => {
            o.kind = 8;
            o.values = [x, y, 0.0, 0.0];
            o.device = kind as u32;
        }
        InputAction::ContextActionRequest { x, y, source } => {
            o.kind = 9;
            o.values = [x, y, 0.0, 0.0];
            o.detail = source as u32;
        }
        InputAction::BoxSelectUpdate {
            x0,
            y0,
            x1,
            y1,
            mode,
        } => {
            o.kind = 10;
            o.values = [x0, y0, x1, y1];
            o.detail = mode as u32;
        }
        InputAction::BoxSelectEnd {
            x0,
            y0,
            x1,
            y1,
            mode,
        } => {
            o.kind = 11;
            o.values = [x0, y0, x1, y1];
            o.detail = mode as u32;
        }
        InputAction::BoxSelectCancel => {
            o.kind = 12;
        }
        InputAction::Hover { x, y, kind } => {
            o.kind = 13;
            o.values = [x, y, 0.0, 0.0];
            o.device = kind as u32;
        }
        InputAction::PaletteRequest { x, y } => {
            o.kind = 14;
            o.values = [x, y, 0.0, 0.0];
        }
        InputAction::ToggleProjection => {
            o.kind = 15;
        }
        InputAction::Rejected { id, reason } => {
            o.kind = 16;
            o.detail = id.0;
            o.flags = reason as u32;
        }
    }
    o
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_submit_pointer(
    h: *mut BcViewportHandle,
    event: *const BcPointerEvent,
) -> BcStatus {
    boundary(|| {
        let e = unsafe { get(event)? };
        require(
            e.size as usize >= size_of::<BcPointerEvent>() && e.reserved == [0; 2],
            "pointer size/reserved",
        )?;
        finite(&[
            e.x,
            e.y,
            e.pressure as f64,
            e.contact_radius_px as f64,
            e.timestamp_ms,
        ])?;
        require(
            (0.0..=1.0).contains(&e.pressure) && e.contact_radius_px >= 0.0,
            "pressure/radius range",
        )?;
        let kind = match e.kind {
            0 => PointerKind::Mouse,
            1 => PointerKind::Touch,
            2 => PointerKind::Stylus,
            _ => return Err(error(BcStatus::InvalidArgument, "pointer kind enum")),
        };
        let phase = match e.phase {
            0 => PointerPhase::Down,
            1 => PointerPhase::Move,
            2 => PointerPhase::Up,
            3 => PointerPhase::Cancel,
            4 => PointerPhase::Hover,
            _ => return Err(error(BcStatus::InvalidArgument, "pointer phase enum")),
        };
        let buttons = Buttons::from_bits(e.buttons)
            .ok_or_else(|| error(BcStatus::InvalidArgument, "button bits"))?;
        let modifiers = Modifiers::from_bits(e.modifiers)
            .ok_or_else(|| error(BcStatus::InvalidArgument, "modifier bits"))?;
        let s = unsafe { state(h)? };
        s.time(e.timestamp_ms)?;
        let actions = s.input.handle(PointerEvent {
            id: PointerId(e.id),
            kind,
            phase,
            x: e.x,
            y: e.y,
            buttons,
            modifiers,
            pressure: e.pressure,
            contact_radius_px: e.contact_radius_px,
            timestamp_ms: e.timestamp_ms,
        });
        s.queue(actions)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_submit_scroll(
    h: *mut BcViewportHandle,
    event: *const BcScrollEvent,
) -> BcStatus {
    boundary(|| {
        let e = unsafe { get(event)? };
        require(
            e.size as usize >= size_of::<BcScrollEvent>()
                && e.reserved == [0; 2]
                && e.reserved_tail == [0; 2],
            "scroll size/reserved",
        )?;
        finite(&[e.x, e.y, e.delta_x, e.delta_y, e.timestamp_ms])?;
        let ctrl = boolean(e.ctrl)?;
        let s = unsafe { state(h)? };
        s.time(e.timestamp_ms)?;
        let actions = s.input.handle_scroll(ScrollEvent {
            x: e.x,
            y: e.y,
            delta_x: e.delta_x,
            delta_y: e.delta_y,
            ctrl,
            timestamp_ms: e.timestamp_ms,
        });
        s.queue(actions)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_submit_aux(
    h: *mut BcViewportHandle,
    event: *const BcAuxEvent,
) -> BcStatus {
    boundary(|| {
        let e = unsafe { get(event)? };
        require(
            e.size as usize >= size_of::<BcAuxEvent>() && e.reserved == [0; 2],
            "aux size/reserved",
        )?;
        let kind = match e.kind {
            0 => AuxKind::Squeeze,
            1 => AuxKind::DoubleTap,
            _ => return Err(error(BcStatus::InvalidArgument, "aux enum")),
        };
        let s = unsafe { state(h)? };
        s.time(e.timestamp_ms)?;
        let actions = s.input.handle_aux(AuxEvent {
            kind,
            timestamp_ms: e.timestamp_ms,
        });
        s.queue(actions)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_tick(h: *mut BcViewportHandle, timestamp_ms: f64) -> BcStatus {
    boundary(|| {
        let s = unsafe { state(h)? };
        s.time(timestamp_ms)?;
        let actions = s.input.tick(timestamp_ms);
        s.queue(actions)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bc_viewport_read_input(
    h: *mut BcViewportHandle,
    actions: *mut BcInputAction,
    capacity: usize,
    result: *mut BcArrayResult,
) -> BcStatus {
    boundary(|| {
        check(result)?;
        buffer(actions, capacity, MAX_ELEMENTS)?;
        let s = unsafe { state(h)? };
        let values: Vec<_> = s.actions.iter().copied().collect();
        unsafe { output(actions, capacity, &values, result)? };
        s.actions.drain(..capacity.min(values.len()));
        Ok(())
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
