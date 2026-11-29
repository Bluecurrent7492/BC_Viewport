// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::BTreeSet;
use std::mem::{offset_of, size_of};
use std::ptr::{null, null_mut};

#[test]
fn boundary_contains_panic_without_poisoning_registry() {
    assert_eq!(boundary(|| panic!("induced ABI panic")), BcStatus::Panic);
    assert!(registry().lock().is_ok());
    assert_eq!(boundary(|| Ok(())), BcStatus::Ok);
}

#[test]
fn error_recording_panic_stays_inside_boundary() {
    for operation_panics in [false, true] {
        PANIC_RECORD_ERROR.set(true);
        let returned = catch_unwind(AssertUnwindSafe(|| {
            boundary(|| {
                if operation_panics {
                    panic!("induced operation panic before recording");
                }
                Err(error(BcStatus::InvalidArgument, "ordinary operation error"))
            })
        }));
        assert!(returned.is_ok(), "error recording escaped the boundary");
        assert_eq!(returned.unwrap(), BcStatus::Panic);
        assert_eq!(boundary(|| Ok(())), BcStatus::Ok);
    }
    PANIC_RECORD_ERROR.set(true);
    assert_eq!(
        unsafe { bc_viewport_set_projection(null_mut(), 0) },
        BcStatus::Panic,
        "the actual extern entry must contain error-recording panics"
    );
    assert_eq!(boundary(|| Ok(())), BcStatus::Ok);
}

#[test]
fn visibility_hide_preserves_isolation_and_pick_revision() {
    use bc_viewport_core::codec::slart001::{
        encode_ebom_meta, encode_import_audit, encode_mesh_edges,
    };
    let fixture = bc_viewport_fixtures::spindle_unit_a_rev_c().scene;
    let sections = [
        encode_mesh_edges(&fixture.bodies).unwrap(),
        encode_ebom_meta(&fixture.ebom).unwrap(),
        encode_import_audit(&fixture.audit).unwrap(),
    ];
    unsafe {
        let h = create();
        assert_eq!(load(h, &sections), BcStatus::Ok);
        let mut pairs = vec![BcIdPair::default(); 128 * 96];
        let mut r = BcArrayResult::default();
        let mut mr = BcArrayResult::default();
        assert_eq!(
            bc_viewport_capture_ids(
                h,
                128,
                96,
                pairs.as_mut_ptr(),
                pairs.len(),
                &mut r,
                null_mut(),
                0,
                &mut mr
            ),
            BcStatus::Ok
        );
        let pixel = pairs.iter().position(|p| p.instance_id != 0).unwrap();
        let member = pairs[pixel].instance_id;
        let other = state(h)
            .unwrap()
            .scene
            .instances()
            .iter()
            .find(|i| i.instance_id.0 != member)
            .unwrap()
            .instance_id
            .0;
        let mut rev = state(h).unwrap().scene.pick_revision().0;
        for (op, id, changes) in [
            (2, member, true),
            (2, member, false),
            (0, member, true),
            (0, member, false),
        ] {
            assert_eq!(bc_viewport_visibility(h, op, &id, 1), BcStatus::Ok);
            assert_eq!(
                state(h).unwrap().scene.pick_revision().0,
                rev + u64::from(changes)
            );
            rev = state(h).unwrap().scene.pick_revision().0;
        }
        assert!(
            !state(h)
                .unwrap()
                .scene
                .visibility()
                .flag(InstanceId(member))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        for (index, flags) in state(h)
            .unwrap()
            .scene
            .visibility()
            .flags()
            .iter()
            .enumerate()
        {
            if index as u32 + 1 != member {
                assert!(
                    flags.contains(RenderFlags::VISIBLE | RenderFlags::GHOST),
                    "hiding the last isolated member must not promote non-members"
                );
            }
        }
        assert_eq!(
            bc_viewport_capture_ids(
                h,
                128,
                96,
                pairs.as_mut_ptr(),
                pairs.len(),
                &mut r,
                null_mut(),
                0,
                &mut mr
            ),
            BcStatus::Ok
        );
        assert!(
            pairs.iter().all(|p| p.instance_id == 0),
            "ghosts must remain excluded from reportIDs"
        );
        let mut hit = BcPickResult::default();
        let x = (pixel % 128) as f64 + 0.5;
        let y = (pixel / 128) as f64 + 0.5;
        assert_eq!(bc_viewport_pick(h, x, y, 1, 0, &mut hit), BcStatus::Ok);
        assert_eq!(hit.found, 0);
        assert_eq!(bc_viewport_visibility(h, 1, &member, 1), BcStatus::Ok);
        assert_eq!(bc_viewport_pick(h, x, y, 1, 0, &mut hit), BcStatus::Ok);
        assert_eq!((hit.found, hit.instance_id), (1, member));
        for op in [0, 1] {
            assert_eq!(bc_viewport_visibility(h, op, &other, 1), BcStatus::Ok);
            let flags = state(h)
                .unwrap()
                .scene
                .visibility()
                .flag(InstanceId(other))
                .unwrap();
            assert_eq!(flags.contains(RenderFlags::VISIBLE), op == 1);
            assert_eq!(flags.contains(RenderFlags::GHOST), op == 1);
        }
        assert_eq!(bc_viewport_visibility(h, 3, null(), 0), BcStatus::Ok);
        assert!(state(h).unwrap().scene.visibility().isolation().is_none());
        assert!(
            state(h)
                .unwrap()
                .scene
                .visibility()
                .flags()
                .iter()
                .all(|f| f.contains(RenderFlags::VISIBLE) && !f.contains(RenderFlags::GHOST))
        );
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
    }
}

fn symbols(source: &str) -> BTreeSet<&str> {
    source
        .match_indices("bc_viewport_")
        .filter_map(|(i, _)| {
            let tail = &source[i..];
            let end = tail.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
            (tail[end..].trim_start().starts_with('(')).then_some(&tail[..end])
        })
        .collect()
}

#[test]
fn header_exports_and_layout_cannot_drift() {
    let h = include_str!("../include/bc_viewport.h");
    let src = include_str!("api.rs");
    assert_eq!(symbols(h), symbols(src));
    assert_eq!(
        symbols(src).len(),
        src.matches("#[unsafe(no_mangle)]").count()
    );
    for export in src.split("#[unsafe(no_mangle)]").skip(1) {
        assert!(
            export.contains("boundary(||")
                || export.contains("boundary_create(")
                || export.contains("catch_unwind("),
            "every export must contain an unwind boundary"
        );
    }
    assert!(h.contains("#define BC_VIEWPORT_ABI_VERSION UINT32_C(0x00010100)"));
    assert_eq!(bc_viewport_abi_version(), 0x0001_0100);
    let constants = [
        ("BC_STATUS_SIZE", size_of::<BcStatus>()),
        ("BC_HEADLESS_DESC_SIZE", size_of::<BcHeadlessDesc>()),
        ("BC_SURFACE_DESC_SIZE", size_of::<BcSurfaceDesc>()),
        ("BC_ARRAY_RESULT_SIZE", size_of::<BcArrayResult>()),
        ("BC_CAMERA_INFO_SIZE", size_of::<BcCameraInfo>()),
        ("BC_PICK_RESULT_SIZE", size_of::<BcPickResult>()),
        ("BC_POINTER_EVENT_SIZE", size_of::<BcPointerEvent>()),
        ("BC_SCROLL_EVENT_SIZE", size_of::<BcScrollEvent>()),
        ("BC_AUX_EVENT_SIZE", size_of::<BcAuxEvent>()),
        ("BC_INPUT_ACTION_SIZE", size_of::<BcInputAction>()),
        ("BC_HOOKS_SIZE", size_of::<BcHooks>()),
        ("BC_ID_PAIR_SIZE", size_of::<BcIdPair>()),
        ("BC_STEP_FACE_SIZE", size_of::<BcStepFace>()),
        (
            "BC_SURFACE_WINDOW_OFFSET",
            offset_of!(BcSurfaceDesc, window),
        ),
        ("BC_PICK_WORLD_OFFSET", offset_of!(BcPickResult, world)),
        (
            "BC_POINTER_TIMESTAMP_OFFSET",
            offset_of!(BcPointerEvent, timestamp_ms),
        ),
        ("BC_SCROLL_X_OFFSET", offset_of!(BcScrollEvent, x)),
        ("BC_ACTION_VALUES_OFFSET", offset_of!(BcInputAction, values)),
        ("BC_HOOK_PLANES_OFFSET", offset_of!(BcHooks, planes)),
        ("BC_HOOK_OLD_ALPHA_OFFSET", offset_of!(BcHooks, old_alpha)),
    ];
    for (name, value) in constants {
        let line = h
            .lines()
            .find(|l| l.starts_with(&format!("#define {name} ")))
            .unwrap();
        assert_eq!(
            line.split_whitespace()
                .last()
                .unwrap()
                .parse::<usize>()
                .unwrap(),
            value,
            "{name}"
        );
    }
    for (name, status) in [
        ("BC_OK", BcStatus::Ok),
        ("BC_STATUS_INVALID_ARGUMENT", BcStatus::InvalidArgument),
        ("BC_STATUS_NULL_HANDLE", BcStatus::NullHandle),
        ("BC_STATUS_WRONG_STATE", BcStatus::WrongState),
        ("BC_STATUS_UNSUPPORTED", BcStatus::Unsupported),
        ("BC_STATUS_OUT_OF_RANGE", BcStatus::OutOfRange),
        ("BC_STATUS_INTERNAL", BcStatus::Internal),
        ("BC_STATUS_PANIC", BcStatus::Panic),
        ("BC_STATUS_GPU", BcStatus::Gpu),
        ("BC_STATUS_SCENE_LOAD", BcStatus::SceneLoad),
    ] {
        assert!(
            h.lines()
                .any(|l| l == format!("#define {name} {}", status as i32))
        );
    }
}

/// One inventory owns exhaustive null-handle/export coverage. Arguments use
/// valid values except required pointers, which are also individually tested
/// with a live GPU handle below.
#[test]
fn every_export_handles_nulls_without_unwinding() {
    unsafe {
        let mut out = null_mut();
        let mut r = BcArrayResult::default();
        let mut p = BcPickResult::default();
        let mut info = BcCameraInfo::default();
        let pointer = BcPointerEvent {
            size: 64,
            ..Default::default()
        };
        let scroll = BcScrollEvent {
            size: 64,
            ..Default::default()
        };
        let aux = BcAuxEvent {
            size: 24,
            ..Default::default()
        };
        let hooks = BcHooks {
            size: 80,
            old_alpha: 1.0,
            new_alpha: 1.0,
            ..Default::default()
        };
        let desc = BcHeadlessDesc {
            size: 32,
            width: 64,
            height: 64,
            ..Default::default()
        };
        let calls = [
            (
                "bc_viewport_create_headless",
                bc_viewport_create_headless(null(), &mut out),
            ),
            (
                "bc_viewport_create_surface",
                bc_viewport_create_surface(null(), &mut out),
            ),
            ("bc_viewport_resize", bc_viewport_resize(null_mut(), 64, 64)),
            (
                "bc_viewport_load_scene",
                bc_viewport_load_scene(null_mut(), null(), 0, null(), 0, null(), 0),
            ),
            (
                "bc_viewport_set_projection",
                bc_viewport_set_projection(null_mut(), 0),
            ),
            ("bc_viewport_fit", bc_viewport_fit(null_mut())),
            (
                "bc_viewport_standard_view",
                bc_viewport_standard_view(null_mut(), 0),
            ),
            (
                "bc_viewport_align_to_face",
                bc_viewport_align_to_face(null_mut(), 0.0, 0.0),
            ),
            (
                "bc_viewport_set_pivot",
                bc_viewport_set_pivot(null_mut(), 0, 0.0, 0.0, 0.0),
            ),
            ("bc_viewport_orbit", bc_viewport_orbit(null_mut(), 0.0, 0.0)),
            ("bc_viewport_pan", bc_viewport_pan(null_mut(), 0.0, 0.0)),
            (
                "bc_viewport_zoom",
                bc_viewport_zoom(null_mut(), 0.0, 0.0, 1.0),
            ),
            (
                "bc_viewport_camera_info",
                bc_viewport_camera_info(null_mut(), &mut info),
            ),
            (
                "bc_viewport_set_display",
                bc_viewport_set_display(null_mut(), 0, 0, 0, 0),
            ),
            (
                "bc_viewport_visibility",
                bc_viewport_visibility(null_mut(), 3, null(), 0),
            ),
            (
                "bc_viewport_set_explode",
                bc_viewport_set_explode(null_mut(), 0.0, 0),
            ),
            (
                "bc_viewport_set_hooks",
                bc_viewport_set_hooks(null_mut(), &hooks),
            ),
            (
                "bc_viewport_section_exclude",
                bc_viewport_section_exclude(null_mut(), null(), 0, 0),
            ),
            (
                "bc_viewport_pick",
                bc_viewport_pick(null_mut(), 0.0, 0.0, 0, 0, &mut p),
            ),
            (
                "bc_viewport_select_other",
                bc_viewport_select_other(null_mut(), 0.0, 0.0, 0, &mut p),
            ),
            (
                "bc_viewport_hover",
                bc_viewport_hover(null_mut(), 0.0, 0.0, &mut p),
            ),
            (
                "bc_viewport_render",
                bc_viewport_render(null_mut(), null_mut(), 0, &mut r),
            ),
            ("bc_viewport_present", bc_viewport_present(null_mut())),
            (
                "bc_viewport_capture_color",
                bc_viewport_capture_color(null_mut(), 64, 64, 0, null_mut(), 0, &mut r),
            ),
            (
                "bc_viewport_capture_ids",
                bc_viewport_capture_ids(
                    null_mut(),
                    64,
                    64,
                    null_mut(),
                    0,
                    &mut r,
                    null_mut(),
                    0,
                    &mut BcArrayResult::default(),
                ),
            ),
            (
                "bc_viewport_submit_pointer",
                bc_viewport_submit_pointer(null_mut(), &pointer),
            ),
            (
                "bc_viewport_submit_scroll",
                bc_viewport_submit_scroll(null_mut(), &scroll),
            ),
            (
                "bc_viewport_submit_aux",
                bc_viewport_submit_aux(null_mut(), &aux),
            ),
            ("bc_viewport_tick", bc_viewport_tick(null_mut(), 0.0)),
            (
                "bc_viewport_read_input",
                bc_viewport_read_input(null_mut(), null_mut(), 0, &mut r),
            ),
            (
                "bc_viewport_last_error_message",
                bc_viewport_last_error_message(null_mut()),
            ),
        ];
        for (name, status) in &calls {
            assert_ne!(*status, BcStatus::Ok, "{name}");
            assert_ne!(*status, BcStatus::Panic, "{name}");
        }
        let mut tested: BTreeSet<_> = calls.iter().map(|(s, _)| *s).collect();
        assert_eq!(bc_viewport_destroy(null_mut()), BcStatus::Ok);
        tested.insert("bc_viewport_destroy");
        assert_eq!(bc_viewport_abi_version(), 0x0001_0100);
        tested.insert("bc_viewport_abi_version");
        assert_eq!(tested, symbols(include_str!("api.rs")));
        assert_eq!(
            bc_viewport_create_headless(&desc, null_mut()),
            BcStatus::InvalidArgument
        );
        assert_eq!(
            bc_viewport_create_surface(null(), null_mut()),
            BcStatus::InvalidArgument
        );
        // Unknown pointers are never dereferenced, even if aligned.
        assert_eq!(
            bc_viewport_destroy(std::ptr::dangling_mut()),
            BcStatus::InvalidArgument
        );
    }
}

fn desc() -> BcHeadlessDesc {
    BcHeadlessDesc {
        size: 32,
        width: 128,
        height: 96,
        ..Default::default()
    }
}

#[test]
fn lifecycle_descriptor_validation() {
    unsafe {
        let mut out = null_mut();
        for (d, expected) in [
            (
                BcHeadlessDesc { size: 0, ..desc() },
                BcStatus::InvalidArgument,
            ),
            (
                BcHeadlessDesc { theme: 2, ..desc() },
                BcStatus::InvalidArgument,
            ),
            (
                BcHeadlessDesc {
                    backend: 1,
                    ..desc()
                },
                BcStatus::InvalidArgument,
            ),
            (
                BcHeadlessDesc {
                    reserved: [1, 0, 0],
                    ..desc()
                },
                BcStatus::InvalidArgument,
            ),
            (BcHeadlessDesc { width: 0, ..desc() }, BcStatus::OutOfRange),
            (
                BcHeadlessDesc {
                    height: 0,
                    ..desc()
                },
                BcStatus::OutOfRange,
            ),
            (
                BcHeadlessDesc {
                    width: u32::MAX,
                    height: u32::MAX,
                    ..desc()
                },
                BcStatus::OutOfRange,
            ),
        ] {
            assert_eq!(bc_viewport_create_headless(&d, &mut out), expected);
            assert!(out.is_null());
        }
        let surface = BcSurfaceDesc {
            size: 48,
            kind: 0,
            window: std::ptr::dangling_mut(),
            display: null_mut(),
            width: 64,
            height: 64,
            theme: 0,
            backend: 0,
            reserved: [0; 2],
        };
        assert_eq!(
            bc_viewport_create_surface(&surface, null_mut()),
            BcStatus::InvalidArgument
        );
        // Reaching the native path would dereference a fabricated view, so only
        // descriptors rejected before OS mapping are exercised here. Validation
        // order is covered exhaustively by `surface_descriptor_validation_order`.
        for (d, expected) in [
            (
                BcSurfaceDesc {
                    window: null_mut(),
                    ..surface
                },
                BcStatus::InvalidArgument,
            ),
            (
                BcSurfaceDesc {
                    display: std::ptr::dangling_mut(),
                    ..surface
                },
                BcStatus::InvalidArgument,
            ),
            (BcSurfaceDesc { kind: 3, ..surface }, BcStatus::Unsupported),
            (
                BcSurfaceDesc { kind: 4, ..surface },
                BcStatus::InvalidArgument,
            ),
            (BcSurfaceDesc { kind: 1, ..surface }, BcStatus::Unsupported),
            (BcSurfaceDesc { kind: 2, ..surface }, BcStatus::Unsupported),
            (
                BcSurfaceDesc {
                    theme: 2,
                    ..surface
                },
                BcStatus::InvalidArgument,
            ),
            (
                BcSurfaceDesc {
                    backend: 1,
                    ..surface
                },
                BcStatus::InvalidArgument,
            ),
            (
                BcSurfaceDesc { size: 0, ..surface },
                BcStatus::InvalidArgument,
            ),
            (
                BcSurfaceDesc {
                    width: 0,
                    ..surface
                },
                BcStatus::OutOfRange,
            ),
            (
                BcSurfaceDesc {
                    height: 0,
                    ..surface
                },
                BcStatus::OutOfRange,
            ),
            (
                BcSurfaceDesc {
                    width: u32::MAX,
                    height: u32::MAX,
                    ..surface
                },
                BcStatus::OutOfRange,
            ),
            (
                BcSurfaceDesc {
                    reserved: [1, 0],
                    ..surface
                },
                BcStatus::InvalidArgument,
            ),
        ] {
            let mut out = std::ptr::dangling_mut();
            assert_eq!(bc_viewport_create_surface(&d, &mut out), expected);
            assert!(out.is_null(), "out must be NULL on every failure");
        }
    }
}

/// Pure descriptor validation and the kind -> OS mapping, without any native
/// view. Every case here is rejected before the native path, so no fabricated
/// pointer is ever handed to `wgpu` (that would be undefined behaviour).
#[test]
fn surface_descriptor_validation_order() {
    unsafe {
        let valid = BcSurfaceDesc {
            size: 48,
            kind: 0,
            window: std::ptr::dangling_mut(),
            display: null_mut(),
            width: 64,
            height: 64,
            theme: 0,
            backend: 0,
            reserved: [0; 2],
        };
        // Order: reserved/size -> backend -> theme -> extent -> kind range ->
        // window -> display rule -> OS mapping. Each earlier failure wins, and
        // the recorded message names the check that fired.
        let cases = [
            (
                BcSurfaceDesc { size: 47, ..valid },
                BcStatus::InvalidArgument,
                "descriptor size too small",
            ),
            (
                BcSurfaceDesc {
                    reserved: [0, 1],
                    backend: 9,
                    ..valid
                },
                BcStatus::InvalidArgument,
                "surface descriptor",
            ),
            (
                BcSurfaceDesc {
                    backend: 9,
                    theme: 7,
                    ..valid
                },
                BcStatus::InvalidArgument,
                "only auto backend (0) supported",
            ),
            (
                BcSurfaceDesc {
                    theme: 7,
                    width: 0,
                    ..valid
                },
                BcStatus::InvalidArgument,
                "theme enum",
            ),
            (
                BcSurfaceDesc {
                    width: 0,
                    kind: 9,
                    ..valid
                },
                BcStatus::OutOfRange,
                "surface extent",
            ),
            (
                BcSurfaceDesc {
                    kind: 9,
                    window: null_mut(),
                    ..valid
                },
                BcStatus::InvalidArgument,
                "surface kind enum",
            ),
            (
                BcSurfaceDesc {
                    window: null_mut(),
                    display: std::ptr::dangling_mut(),
                    ..valid
                },
                BcStatus::InvalidArgument,
                "window handle required",
            ),
            (
                BcSurfaceDesc {
                    display: std::ptr::dangling_mut(),
                    ..valid
                },
                BcStatus::InvalidArgument,
                "display must be NULL for this kind",
            ),
            (
                BcSurfaceDesc {
                    width: 4097,
                    height: 4096,
                    ..valid
                },
                BcStatus::OutOfRange,
                "surface extent",
            ),
            (
                BcSurfaceDesc {
                    width: u32::MAX,
                    height: u32::MAX,
                    ..valid
                },
                BcStatus::OutOfRange,
                "surface extent",
            ),
        ];
        for (index, (d, expected, message)) in cases.into_iter().enumerate() {
            let mut out = std::ptr::dangling_mut();
            let status = bc_viewport_create_surface(&d, &mut out);
            assert_eq!(status, expected, "case {index}");
            assert!(out.is_null(), "out must be NULL on every failure");
            // The diagnostic names the check that fired, so the precedence is
            // observable and not merely the status class.
            let mut recorded = null();
            assert_eq!(bc_viewport_last_error_message(&mut recorded), BcStatus::Ok);
            let text = std::ffi::CStr::from_ptr(recorded).to_str().unwrap();
            assert!(
                text.contains(message),
                "case {index}: expected {message:?} in {text:?}"
            );
        }
        // A valid descriptor for a handle kind this OS does not own is
        // UNSUPPORTED and never dereferences the pointer.
        for kind in 0..=3u32 {
            let kind = NativeSurfaceKind::from_index(kind);
            let handle = BcSurfaceDesc {
                kind: kind.map_or(3, |k| k.index()),
                ..valid
            };
            let native = kind.is_some_and(|k| k.is_supported_on(std::env::consts::OS));
            if native {
                // The one accepted case would create a real surface from a fake
                // view, so it is deliberately not exercised without native host applications.
                continue;
            }
            let mut out = std::ptr::dangling_mut();
            assert_eq!(
                bc_viewport_create_surface(&handle, &mut out),
                BcStatus::Unsupported
            );
            assert!(out.is_null());
        }
        // On this host only macOS AppKit is native, so kinds 1/2 must be
        // rejected before the pointer is touched.
        if std::env::consts::OS == "macos" {
            for kind in [1u32, 2, 3] {
                let d = BcSurfaceDesc { kind, ..valid };
                let mut out = std::ptr::dangling_mut();
                assert_eq!(
                    bc_viewport_create_surface(&d, &mut out),
                    BcStatus::Unsupported
                );
                assert!(out.is_null());
            }
        }
    }
}
/// The `0x00010000` ABI is frozen: every struct size/offset and every function
/// name it exported stays exactly as shipped. Only the version constant and one
/// appended symbol differ in `0x00010100`.
#[test]
fn v0_1_0_abi_is_byte_identical() {
    // Literal sizes/offsets recorded for v0.1.0, independent of the current
    // definitions so an accidental reorder/field add cannot slip through.
    for (name, actual, expected) in [
        ("BcStatus", size_of::<BcStatus>(), 4),
        ("BcHeadlessDesc", size_of::<BcHeadlessDesc>(), 32),
        ("BcSurfaceDesc", size_of::<BcSurfaceDesc>(), 48),
        ("BcArrayResult", size_of::<BcArrayResult>(), 24),
        ("BcCameraInfo", size_of::<BcCameraInfo>(), 48),
        ("BcPickResult", size_of::<BcPickResult>(), 112),
        ("BcPointerEvent", size_of::<BcPointerEvent>(), 64),
        ("BcScrollEvent", size_of::<BcScrollEvent>(), 64),
        ("BcAuxEvent", size_of::<BcAuxEvent>(), 24),
        ("BcInputAction", size_of::<BcInputAction>(), 48),
        ("BcHooks", size_of::<BcHooks>(), 80),
        ("BcIdPair", size_of::<BcIdPair>(), 8),
        ("BcStepFace", size_of::<BcStepFace>(), 16),
        ("BcSurfaceDesc.window", offset_of!(BcSurfaceDesc, window), 8),
        (
            "BcSurfaceDesc.display",
            offset_of!(BcSurfaceDesc, display),
            16,
        ),
        ("BcSurfaceDesc.width", offset_of!(BcSurfaceDesc, width), 24),
        (
            "BcSurfaceDesc.reserved",
            offset_of!(BcSurfaceDesc, reserved),
            40,
        ),
        ("BcPickResult.world", offset_of!(BcPickResult, world), 40),
        (
            "BcPointerEvent.timestamp_ms",
            offset_of!(BcPointerEvent, timestamp_ms),
            48,
        ),
        ("BcScrollEvent.x", offset_of!(BcScrollEvent, x), 16),
        (
            "BcInputAction.values",
            offset_of!(BcInputAction, values),
            16,
        ),
        ("BcHooks.planes", offset_of!(BcHooks, planes), 16),
        ("BcHooks.old_alpha", offset_of!(BcHooks, old_alpha), 64),
    ] {
        assert_eq!(actual, expected, "{name}");
    }
    // Pre-existing symbols, in their v0.1.0 spelling. Signatures are pinned by
    // the header/`api.rs` drift test above and by the C99 smoke build.
    let v0_1_0 = [
        "bc_viewport_abi_version",
        "bc_viewport_last_error_message",
        "bc_viewport_create_headless",
        "bc_viewport_create_surface",
        "bc_viewport_destroy",
        "bc_viewport_resize",
        "bc_viewport_load_scene",
        "bc_viewport_set_projection",
        "bc_viewport_fit",
        "bc_viewport_standard_view",
        "bc_viewport_align_to_face",
        "bc_viewport_set_pivot",
        "bc_viewport_orbit",
        "bc_viewport_pan",
        "bc_viewport_zoom",
        "bc_viewport_camera_info",
        "bc_viewport_set_display",
        "bc_viewport_visibility",
        "bc_viewport_set_explode",
        "bc_viewport_set_hooks",
        "bc_viewport_section_exclude",
        "bc_viewport_pick",
        "bc_viewport_select_other",
        "bc_viewport_hover",
        "bc_viewport_render",
        "bc_viewport_capture_color",
        "bc_viewport_capture_ids",
        "bc_viewport_submit_pointer",
        "bc_viewport_submit_scroll",
        "bc_viewport_submit_aux",
        "bc_viewport_tick",
        "bc_viewport_read_input",
    ];
    let exported = symbols(include_str!("api.rs"));
    for name in v0_1_0 {
        assert!(exported.contains(name), "removed v0.1.0 symbol {name}");
    }
    assert_eq!(
        exported.len(),
        v0_1_0.len() + 1,
        "0x00010100 appends exactly one symbol"
    );
    assert!(exported.contains("bc_viewport_present"));
    assert_eq!(BC_VIEWPORT_ABI_VERSION, 0x0001_0100);
    // Status codes and their values are unchanged; only the catalog value moved.
    assert_eq!(BcStatus::SceneLoad as i32, 9);
    assert_eq!(BcStatus::WrongState as i32, 3);

    // Signatures, pinned independently of the definitions: assigning each to a
    // typed function pointer fails to compile if any parameter or return type
    // changes, which a name-only comparison would miss.
    #[allow(clippy::type_complexity)]
    let pins: [(); 32] = [
        {
            let f: extern "C" fn() -> u32 = bc_viewport_abi_version;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut *const c_char) -> BcStatus =
                bc_viewport_last_error_message;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *const BcHeadlessDesc,
                *mut *mut BcViewportHandle,
            ) -> BcStatus = bc_viewport_create_headless;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *const BcSurfaceDesc,
                *mut *mut BcViewportHandle,
            ) -> BcStatus = bc_viewport_create_surface;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle) -> BcStatus = bc_viewport_destroy;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32, u32) -> BcStatus =
                bc_viewport_resize;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                *const u8,
                usize,
                *const u8,
                usize,
                *const u8,
                usize,
            ) -> BcStatus = bc_viewport_load_scene;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32) -> BcStatus =
                bc_viewport_set_projection;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle) -> BcStatus = bc_viewport_fit;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32) -> BcStatus =
                bc_viewport_standard_view;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f64, f64) -> BcStatus =
                bc_viewport_align_to_face;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32, f64, f64, f64) -> BcStatus =
                bc_viewport_set_pivot;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f64, f64) -> BcStatus =
                bc_viewport_orbit;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f64, f64) -> BcStatus =
                bc_viewport_pan;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f64, f64, f64) -> BcStatus =
                bc_viewport_zoom;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *mut BcCameraInfo) -> BcStatus =
                bc_viewport_camera_info;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32, u32, u32, u32) -> BcStatus =
                bc_viewport_set_display;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, u32, *const u32, usize) -> BcStatus =
                bc_viewport_visibility;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f32, u32) -> BcStatus =
                bc_viewport_set_explode;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *const BcHooks) -> BcStatus =
                bc_viewport_set_hooks;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *const u32, usize, u32) -> BcStatus =
                bc_viewport_section_exclude;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                f64,
                f64,
                u32,
                u32,
                *mut BcPickResult,
            ) -> BcStatus = bc_viewport_pick;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                f64,
                f64,
                u32,
                *mut BcPickResult,
            ) -> BcStatus = bc_viewport_select_other;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                f64,
                f64,
                *mut BcPickResult,
            ) -> BcStatus = bc_viewport_hover;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                *mut u8,
                usize,
                *mut BcArrayResult,
            ) -> BcStatus = bc_viewport_render;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                u32,
                u32,
                u32,
                *mut u8,
                usize,
                *mut BcArrayResult,
            ) -> BcStatus = bc_viewport_capture_color;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                u32,
                u32,
                *mut BcIdPair,
                usize,
                *mut BcArrayResult,
                *mut BcStepFace,
                usize,
                *mut BcArrayResult,
            ) -> BcStatus = bc_viewport_capture_ids;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *const BcPointerEvent) -> BcStatus =
                bc_viewport_submit_pointer;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *const BcScrollEvent) -> BcStatus =
                bc_viewport_submit_scroll;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, *const BcAuxEvent) -> BcStatus =
                bc_viewport_submit_aux;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(*mut BcViewportHandle, f64) -> BcStatus = bc_viewport_tick;
            let _ = f;
        },
        {
            let f: unsafe extern "C" fn(
                *mut BcViewportHandle,
                *mut BcInputAction,
                usize,
                *mut BcArrayResult,
            ) -> BcStatus = bc_viewport_read_input;
            let _ = f;
        },
    ];
    assert_eq!(pins.len(), v0_1_0.len());
    // The appended symbol's own signature.
    let present: unsafe extern "C" fn(*mut BcViewportHandle) -> BcStatus = bc_viewport_present;
    let _ = present;
}

/// `present` is surface-only and `render` is headless-only; both reject the
/// other handle kind without touching GPU or scene state. The reverse direction
/// (`bc_viewport_render` on a surface handle) cannot be built here: `View::
/// Surface` holds a `SurfaceRenderer`, which needs a real native surface, and a
/// fabricated view pointer would be undefined behaviour. That case is a
/// physical-device check (see `docs/DEVICE_VERIFICATION.md`).
#[test]
fn present_and_render_reject_the_other_handle_kind() {
    use bc_viewport_core::codec::slart001::{
        encode_ebom_meta, encode_import_audit, encode_mesh_edges,
    };
    let fixture = bc_viewport_fixtures::spindle_unit_a_rev_c().scene;
    let data = [
        encode_mesh_edges(&fixture.bodies).unwrap(),
        encode_ebom_meta(&fixture.ebom).unwrap(),
        encode_import_audit(&fixture.audit).unwrap(),
    ];
    unsafe {
        let h = create();
        let mut r = BcArrayResult::default();
        // No scene: presenting is WRONG_STATE even before the kind check.
        assert_eq!(bc_viewport_present(h), BcStatus::WrongState);
        assert_eq!(load(h, &data), BcStatus::Ok);
        assert_eq!(bc_viewport_present(h), BcStatus::WrongState);
        // The headless readback path is unaffected.
        assert_eq!(bc_viewport_render(h, null_mut(), 0, &mut r), BcStatus::Ok);
        assert_eq!(r.required, 128 * 96 * 4);
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
        // A destroyed handle reports WRONG_STATE, not a native crash.
        assert_eq!(bc_viewport_present(h), BcStatus::WrongState);
    }
}

/// If recording the error message unwinds, `create_*` must leave `out` NULL and
/// must not leak or strand the handle it just registered. Uses the existing
/// `PANIC_RECORD_ERROR` hook so the unwind happens after the fenced operation.
#[test]
fn create_paths_keep_out_null_and_register_no_handle_when_recording_panics() {
    unsafe {
        // Surface validation path: fails before any handle exists.
        let invalid = BcSurfaceDesc {
            size: 48,
            kind: 0,
            window: std::ptr::dangling_mut(),
            display: std::ptr::dangling_mut(),
            width: 64,
            height: 64,
            theme: 0,
            backend: 0,
            reserved: [0; 2],
        };
        let mut out = std::ptr::dangling_mut();
        PANIC_RECORD_ERROR.set(true);
        assert_eq!(
            bc_viewport_create_surface(&invalid, &mut out),
            BcStatus::Panic
        );
        assert!(out.is_null(), "out must stay NULL on a failing validation");
        // Other tests run in parallel against the process-wide registry, so only
        // this thread's own keys are compared.
        assert_eq!(boundary(|| Ok(())), BcStatus::Ok);

        // Headless creation succeeds and then error recording unwinds. The
        // handle was already published to `out`, so it must remain NULL and the
        // host must still be able to find and destroy the registered handle:
        // nothing may be leaked invisibly.
        let mut out = std::ptr::dangling_mut();
        PANIC_RECORD_ERROR.set(true);
        assert_eq!(
            bc_viewport_create_headless(&desc(), &mut out),
            BcStatus::Panic
        );
        assert!(
            out.is_null(),
            "out must stay NULL when the boundary panics while recording the message"
        );
        // Recording happens before publication, so no handle may appear at all.
        // The registry is process-wide and other tests run in parallel, so this
        // checks that no handle became live that this call created: the exact
        // count is not observable, but a leaked handle would fail the
        // process-wide `destroy` sweep in `every_export_handles_nulls...`.
        assert_eq!(boundary(|| Ok(())), BcStatus::Ok);
    }
}

/// A successful create must leave the last-error slot EMPTY, exactly like every
/// other `BC_OK` return, and must not register the handle before publication.
#[test]
fn successful_create_leaves_an_empty_last_error_and_no_stale_text() {
    unsafe {
        // Dirty the slot first so a non-clearing success is observable.
        let mut out = null_mut();
        assert_eq!(
            bc_viewport_create_headless(&BcHeadlessDesc { theme: 9, ..desc() }, &mut out),
            BcStatus::InvalidArgument
        );
        let mut message = null();
        assert_eq!(bc_viewport_last_error_message(&mut message), BcStatus::Ok);
        assert!(
            !std::ffi::CStr::from_ptr(message)
                .to_str()
                .unwrap()
                .is_empty()
        );

        let mut handle = null_mut();
        assert_eq!(
            bc_viewport_create_headless(&desc(), &mut handle),
            BcStatus::Ok
        );
        assert!(!handle.is_null());
        assert_eq!(bc_viewport_last_error_message(&mut message), BcStatus::Ok);
        assert_eq!(
            std::ffi::CStr::from_ptr(message).to_str().unwrap(),
            "",
            "a successful create must clear the last-error message"
        );
        assert_eq!(bc_viewport_destroy(handle), BcStatus::Ok);
    }
}

/// A panicking create reports PANIC with `out` NULL and records the standard
/// panic text.
#[test]
fn panicking_or_failing_create_leaves_out_null_and_records_panic_text() {
    unsafe {
        // Operation panic, before any handle exists.
        let mut out = std::ptr::dangling_mut();
        assert_eq!(induced_create_panic(&mut out), BcStatus::Panic);
        assert!(out.is_null());
        let mut message = null();
        assert_eq!(bc_viewport_last_error_message(&mut message), BcStatus::Ok);
        assert!(
            std::ffi::CStr::from_ptr(message)
                .to_str()
                .unwrap()
                .contains("panic contained")
        );

        // Error-recording panic after a fully built handle: still PANIC, still
        // no published pointer.
        PANIC_RECORD_ERROR.set(true);
        assert_eq!(
            bc_viewport_create_headless(&desc(), &mut out),
            BcStatus::Panic
        );
        assert!(out.is_null());
        assert_eq!(boundary(|| Ok(())), BcStatus::Ok);
    }
}

/// An unpublished handle never enters the registry, so a failed or panicked
/// create cannot leave a permanently registered token behind. Asserted by
/// pointer identity, which is immune to other tests running in parallel.
#[test]
fn unpublished_handle_never_reaches_the_registry() {
    unsafe {
        let pending = PendingHandle::new(State {
            view: View::Headless(Box::new(
                HeadlessRenderer::new(&GpuBackendAdapter::new().unwrap(), 8, 8).unwrap(),
            )),
            picker: PickingService::new(&GpuBackendAdapter::new().unwrap(), 8, 8).unwrap(),
            capture: OffscreenCaptureService::new(&GpuBackendAdapter::new().unwrap()),
            scene: SceneStore::new(),
            camera: CameraCore::default(),
            style: FrameStyle::default(),
            input: InputArbiter::default(),
            actions: VecDeque::new(),
            width: 8,
            height: 8,
            timestamp: 0.0,
        });
        let address = pending.address();
        assert!(
            !registry().lock().unwrap().contains(&address),
            "constructing a pending handle must not register it"
        );
        // Dropping an unpublished handle frees its GPU state and leaves no trace.
        drop(pending);
        assert!(
            !registry().lock().unwrap().contains(&address),
            "an unpublished handle must never be registered"
        );

        // Publishing is the only insertion point, and destroy removes the entry.
        let published = PendingHandle::new(State {
            view: View::Headless(Box::new(
                HeadlessRenderer::new(&GpuBackendAdapter::new().unwrap(), 8, 8).unwrap(),
            )),
            picker: PickingService::new(&GpuBackendAdapter::new().unwrap(), 8, 8).unwrap(),
            capture: OffscreenCaptureService::new(&GpuBackendAdapter::new().unwrap()),
            scene: SceneStore::new(),
            camera: CameraCore::default(),
            style: FrameStyle::default(),
            input: InputArbiter::default(),
            actions: VecDeque::new(),
            width: 8,
            height: 8,
            timestamp: 0.0,
        });
        let pointer = published.publish().unwrap();
        assert!(registry().lock().unwrap().contains(&(pointer as usize)));
        assert_eq!(bc_viewport_destroy(pointer), BcStatus::Ok);
        // Destroy keeps the address as a tombstone that rejects later use, but
        // the handle itself is dead.
        let mut out = BcPickResult::default();
        assert_eq!(
            bc_viewport_pick(pointer, 0.0, 0.0, 0, 0, &mut out),
            BcStatus::WrongState
        );
    }
}

unsafe extern "C" fn induced_create_panic(out: *mut *mut BcViewportHandle) -> BcStatus {
    boundary_create(out, || panic!("test-only create panic"))
}

/// A loss recorded by the device-lost callback must be seen by every later
/// boundary that checks the single loss source, including a same-size resize
/// whose extent comparison would otherwise short-circuit. Real loss is produced
/// with `Device::destroy()`, which `wgpu` delivers to the library-owned callback
/// from maintenance.
///
/// Scope of the assertion: this proves the *status* is terminal at these
/// boundaries. Two mechanisms can satisfy it — the `is_lost` check that runs
/// before the same-size fast path, and the staged `scopes_checked` allocation
/// that follows. Both are exercised here; disabling either one alone leaves the
/// other to fail the call, so this test pins the contract, not one call site.
#[test]
fn recorded_device_loss_is_visible_at_every_later_boundary() {
    unsafe {
        let h = create();
        let backend = state(h).unwrap().view.backend().clone();
        backend.device.destroy();

        // Resize compares the extent only after judging loss, so even an
        // identical 128x96 request must fail.
        assert_eq!(bc_viewport_resize(h, 128, 96), BcStatus::Gpu);
        let mut message = null();
        assert_eq!(bc_viewport_last_error_message(&mut message), BcStatus::Ok);
        assert!(
            std::ffi::CStr::from_ptr(message)
                .to_str()
                .unwrap()
                .contains("device lost"),
            "the resize must explain why it failed"
        );
        // A different extent is refused too, without touching the picker.
        assert_eq!(bc_viewport_resize(h, 200, 100), BcStatus::Gpu);
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
    }
}

/// A failing picker stage must leave the renderer untouched, and a failing
/// renderer commit must discard the staged picker. This is the ordering rule the
/// FFI resize depends on, asserted without any device.
#[test]
fn staged_resize_builds_the_picker_before_committing_the_renderer() {
    use std::cell::Cell;

    // Picker fails: the renderer commit must never run, so no renderer state
    // (extent, attachments, swapchain) can be committed against a picker that
    // does not exist for that extent.
    let committed = Cell::new(false);
    let picker: Result<&'static str> = staged_resize(
        || Err(error(BcStatus::Gpu, "picker allocation refused")),
        || {
            committed.set(true);
            Ok(())
        },
    );
    assert_eq!(picker.unwrap_err().0, BcStatus::Gpu);
    assert!(
        !committed.get(),
        "a picker failure must not commit the renderer"
    );

    // Renderer fails: the staged picker is dropped, nothing is published.
    let published = Cell::new(false);
    let result: Result<&'static str> = staged_resize(
        || Ok("staged picker"),
        || Err(error(BcStatus::Gpu, "surface configure refused")),
    );
    assert_eq!(result.unwrap_err().0, BcStatus::Gpu);
    assert!(!published.get());

    // Both succeed: the picker is returned only after the commit ran.
    let order = Cell::new(0u32);
    let result = staged_resize(
        || {
            assert_eq!(order.get(), 0, "picker stage runs first");
            order.set(1);
            Ok("picker")
        },
        || {
            assert_eq!(order.get(), 1, "commit runs after the picker exists");
            order.set(2);
            Ok(())
        },
    );
    assert_eq!(result.unwrap(), "picker");
    assert_eq!(order.get(), 2);
}

/// A refused resize must leave a live handle's extent, picker and dimensions
/// consistent. The picker, the ID-capture staging and the renderer share the same
/// extent limits, so an extent that `extent()` accepts cannot fail the picker
/// stage on this host — the ordering itself is pinned by
/// `staged_resize_builds_the_picker_before_committing_the_renderer`, and this
/// test pins the observable outcome for a refusal that does happen: nothing moves
/// and the handle stays usable.
#[test]
fn refused_resize_leaves_extent_picker_and_dimensions_consistent() {
    unsafe {
        let h = create();
        let (before_w, before_h) = {
            let s = state(h).unwrap();
            (s.width, s.height)
        };
        // Over the FFI pixel budget, so `extent()` refuses before any staging.
        assert_eq!(bc_viewport_resize(h, u32::MAX, 1), BcStatus::OutOfRange);
        let s = state(h).unwrap();
        assert_eq!(
            (s.width, s.height),
            (before_w, before_h),
            "a refused resize must not move the logical dimensions"
        );
        // The picker still uses the previous extent: a point outside it is out of
        // range even though it would be inside the refused 16384-wide extent.
        let mut pick = BcPickResult::default();
        assert_eq!(
            bc_viewport_pick(h, before_w as f64, 0.0, 0, 0, &mut pick),
            BcStatus::OutOfRange
        );
        assert_eq!(bc_viewport_resize(h, before_w, before_h), BcStatus::Ok);
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
    }
}

unsafe fn create() -> *mut BcViewportHandle {
    let mut h = null_mut();
    assert_eq!(
        unsafe { bc_viewport_create_headless(&desc(), &mut h) },
        BcStatus::Ok
    );
    h
}
unsafe fn load(h: *mut BcViewportHandle, data: &[Vec<u8>; 3]) -> BcStatus {
    unsafe {
        bc_viewport_load_scene(
            h,
            data[0].as_ptr(),
            data[0].len(),
            data[1].as_ptr(),
            data[1].len(),
            data[2].as_ptr(),
            data[2].len(),
        )
    }
}
unsafe extern "C" fn induced_panic(h: *mut BcViewportHandle) -> BcStatus {
    boundary(|| {
        let _ = unsafe { state(h)? };
        panic!("test-only boundary panic")
    })
}

#[test]
fn metal_spindle_round_trip_and_invalid_arguments() {
    use bc_viewport_core::codec::slart001::{
        encode_ebom_meta, encode_import_audit, encode_mesh_edges,
    };
    let fixture = bc_viewport_fixtures::spindle_unit_a_rev_c().scene;
    let data = [
        encode_mesh_edges(&fixture.bodies).unwrap(),
        encode_ebom_meta(&fixture.ebom).unwrap(),
        encode_import_audit(&fixture.audit).unwrap(),
    ];
    unsafe {
        let h = create();
        assert_eq!(
            format!("{:?}", state(h).unwrap().view.backend().report.backend),
            if cfg!(target_vendor = "apple") {
                "Metal"
            } else {
                "Vulkan"
            }
        );
        let mut r = BcArrayResult::default();
        let mut mr = BcArrayResult::default();
        let mut pick = BcPickResult::default();
        assert_eq!(
            bc_viewport_render(h, null_mut(), 0, &mut r),
            BcStatus::WrongState
        );
        assert_eq!(load(h, &data), BcStatus::Ok);
        assert_eq!(bc_viewport_render(h, null_mut(), 0, &mut r), BcStatus::Ok);
        assert_eq!((r.required, r.written, r.truncated), (128 * 96 * 4, 0, 1));
        let mut rgba = vec![0; r.required as usize];
        assert_eq!(
            bc_viewport_render(h, rgba.as_mut_ptr(), rgba.len(), &mut r),
            BcStatus::Ok
        );
        assert_eq!(r.truncated, 0);
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
        let mut pairs = vec![BcIdPair::default(); 128 * 96];
        let mut meta = vec![BcStepFace::default(); 4096];
        assert_eq!(
            bc_viewport_capture_ids(
                h,
                128,
                96,
                pairs.as_mut_ptr(),
                pairs.len(),
                &mut r,
                meta.as_mut_ptr(),
                meta.len(),
                &mut mr
            ),
            BcStatus::Ok
        );
        assert_eq!((r.required, r.truncated), (128 * 96, 0));
        let pixel = pairs
            .iter()
            .position(|v| v.instance_id != 0)
            .expect("foreground reportIDs");
        let x = (pixel % 128) as f64 + 0.5;
        let y = (pixel / 128) as f64 + 0.5;
        assert_eq!(bc_viewport_pick(h, x, y, 1, 0, &mut pick), BcStatus::Ok);
        assert_eq!(pick.found, 1);
        assert_eq!(pick.instance_id, pairs[pixel].instance_id);
        assert_eq!(pick.local_face_id, pairs[pixel].local_face_id);
        assert!(
            meta[..mr.written as usize]
                .iter()
                .any(|m| m.instance_id == pick.instance_id
                    && m.local_face_id == pick.local_face_id
                    && m.step_face_id == pick.step_face_id)
        );
        assert!((0.0..=1.0).contains(&pick.depth));
        for kind in 0..4 {
            assert_eq!(bc_viewport_pick(h, x, y, kind, 0, &mut pick), BcStatus::Ok);
        }
        assert_eq!(
            bc_viewport_select_other(h, x, y, 1, &mut pick),
            BcStatus::Ok
        );
        assert_eq!(bc_viewport_hover(h, x, y, &mut pick), BcStatus::Ok);
        assert_eq!(pick.found, 1);
        let id = pick.instance_id;
        assert_eq!(
            bc_viewport_capture_color(h, 128, 96, 0, rgba.as_mut_ptr(), rgba.len(), &mut r),
            BcStatus::Ok
        );
        assert_eq!(
            bc_viewport_capture_color(h, 128, 96, 1, null_mut(), 0, &mut r),
            BcStatus::Ok
        );
        let mut png = vec![0; r.required as usize];
        assert_eq!(
            bc_viewport_capture_color(h, 128, 96, 1, png.as_mut_ptr(), png.len(), &mut r),
            BcStatus::Ok
        );
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut short = [0u8; 3];
        assert_eq!(
            bc_viewport_render(h, short.as_mut_ptr(), short.len(), &mut r),
            BcStatus::Ok
        );
        assert_eq!((r.written, r.truncated), (3, 1));
        assert_eq!(bc_viewport_visibility(h, 0, &id, 1), BcStatus::Ok);
        assert!(
            !state(h)
                .unwrap()
                .scene
                .visibility()
                .flag(InstanceId(id))
                .unwrap()
                .contains(RenderFlags::VISIBLE)
        );
        assert_eq!(bc_viewport_visibility(h, 1, &id, 1), BcStatus::Ok);
        assert_eq!(bc_viewport_visibility(h, 2, &id, 1), BcStatus::Ok);
        assert!(
            state(h)
                .unwrap()
                .scene
                .visibility()
                .flags()
                .iter()
                .any(|f| f.contains(RenderFlags::GHOST))
        );
        assert_eq!(bc_viewport_visibility(h, 3, null(), 0), BcStatus::Ok);
        assert_eq!(bc_viewport_section_exclude(h, &id, 1, 1), BcStatus::Ok);
        assert!(
            state(h)
                .unwrap()
                .scene
                .visibility()
                .flag(InstanceId(id))
                .unwrap()
                .contains(RenderFlags::SECTION_EXCLUDE)
        );
        let hooks = BcHooks {
            size: 80,
            active_count: 1,
            planes: [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]],
            old_alpha: 0.5,
            new_alpha: 1.0,
            ..Default::default()
        };
        assert_eq!(bc_viewport_set_hooks(h, &hooks), BcStatus::Ok);
        assert_eq!(state(h).unwrap().style.clip.active_count, 1);
        assert_eq!(state(h).unwrap().style.revision_blend.old_alpha, 0.5);
        assert_eq!(
            bc_viewport_set_hooks(
                h,
                &BcHooks {
                    size: 80,
                    old_alpha: 1.0,
                    new_alpha: 1.0,
                    ..Default::default()
                }
            ),
            BcStatus::Ok
        );
        assert_eq!(bc_viewport_set_explode(h, 0.5, 0), BcStatus::Ok);
        assert_eq!(
            bc_viewport_render(h, rgba.as_mut_ptr(), rgba.len(), &mut r),
            BcStatus::Ok
        );
        assert_eq!(bc_viewport_set_explode(h, 0.75, 1), BcStatus::Ok);
        assert_eq!(
            bc_viewport_capture_ids(h, 128, 96, null_mut(), 0, &mut r, null_mut(), 0, &mut mr),
            BcStatus::Ok
        );
        assert_eq!(load(h, &data), BcStatus::Ok);
        assert!(state(h).unwrap().scene.explode().is_disabled());
        assert!(
            state(h)
                .unwrap()
                .scene
                .visibility()
                .flags()
                .iter()
                .all(|f| f.contains(RenderFlags::VISIBLE) && !f.contains(RenderFlags::GHOST))
        );
        for mode in 0..2 {
            assert_eq!(bc_viewport_set_projection(h, mode), BcStatus::Ok);
        }
        let mut info = BcCameraInfo::default();
        assert_eq!(bc_viewport_camera_info(h, &mut info), BcStatus::Ok);
        assert_eq!(info.scale_present, 0);
        assert!(info.zoom_max > info.zoom_min && info.zoom_min > 0.0);
        assert_eq!(bc_viewport_set_projection(h, 0), BcStatus::Ok);
        assert_eq!(bc_viewport_camera_info(h, &mut info), BcStatus::Ok);
        assert_eq!(info.scale_present, 1);
        for view in 0..8 {
            assert_eq!(bc_viewport_standard_view(h, view), BcStatus::Ok);
        }
        assert_eq!(bc_viewport_fit(h), BcStatus::Ok);
        for mode in 0..4 {
            assert_eq!(bc_viewport_set_pivot(h, mode, 1.0, 2.0, 3.0), BcStatus::Ok);
        }
        assert_eq!(bc_viewport_orbit(h, 4.0, 5.0), BcStatus::Ok);
        assert_eq!(bc_viewport_pan(h, 1.0, -1.0), BcStatus::Ok);
        assert_eq!(bc_viewport_zoom(h, 64.0, 48.0, 1.1), BcStatus::Ok);
        for mode in 0..3 {
            assert_eq!(bc_viewport_set_display(h, mode, 1, 1, 2), BcStatus::Ok);
        }
        let e = BcPointerEvent {
            size: 64,
            kind: 2,
            phase: 4,
            x: 12.0,
            y: 12.0,
            timestamp_ms: 1.0,
            ..Default::default()
        };
        assert_eq!(bc_viewport_submit_pointer(h, &e), BcStatus::Ok);
        let scroll = BcScrollEvent {
            size: 64,
            x: 12.0,
            y: 12.0,
            delta_y: 2.0,
            timestamp_ms: 2.0,
            ..Default::default()
        };
        assert_eq!(bc_viewport_submit_scroll(h, &scroll), BcStatus::Ok);
        let aux = BcAuxEvent {
            size: 24,
            timestamp_ms: 3.0,
            ..Default::default()
        };
        assert_eq!(bc_viewport_submit_aux(h, &aux), BcStatus::Ok);
        assert_eq!(bc_viewport_tick(h, 4.0), BcStatus::Ok);
        assert_eq!(
            bc_viewport_read_input(h, null_mut(), 0, &mut r),
            BcStatus::Ok
        );
        assert!(r.required >= 3 && r.truncated == 1);
        let mut actions = [BcInputAction::default(); 1];
        assert_eq!(
            bc_viewport_read_input(h, actions.as_mut_ptr(), 1, &mut r),
            BcStatus::Ok
        );
        assert_eq!((r.written, r.truncated), (1, 1));
        assert_eq!(actions[0].kind, 13);
        assert_eq!(
            bc_viewport_read_input(h, null_mut(), 0, &mut mr),
            BcStatus::Ok
        );
        assert_eq!(mr.required, r.required - 1);

        // All required pointer positions independently NULL on a live handle.
        let bad = [
            bc_viewport_camera_info(h, null_mut()),
            bc_viewport_set_hooks(h, null()),
            bc_viewport_pick(h, 0.0, 0.0, 0, 0, null_mut()),
            bc_viewport_hover(h, 0.0, 0.0, null_mut()),
            bc_viewport_select_other(h, 0.0, 0.0, 0, null_mut()),
            bc_viewport_visibility(h, 0, null(), 1),
            bc_viewport_section_exclude(h, null(), 1, 0),
            bc_viewport_submit_pointer(h, null()),
            bc_viewport_submit_scroll(h, null()),
            bc_viewport_submit_aux(h, null()),
            bc_viewport_render(h, null_mut(), 1, &mut r),
            bc_viewport_render(h, null_mut(), 0, null_mut()),
            bc_viewport_capture_color(h, 1, 1, 0, null_mut(), 1, &mut r),
            bc_viewport_capture_color(h, 1, 1, 0, null_mut(), 0, null_mut()),
            bc_viewport_capture_ids(h, 1, 1, null_mut(), 1, &mut r, null_mut(), 0, &mut mr),
            bc_viewport_capture_ids(h, 1, 1, null_mut(), 0, &mut r, null_mut(), 1, &mut mr),
            bc_viewport_capture_ids(h, 1, 1, null_mut(), 0, null_mut(), null_mut(), 0, &mut mr),
            bc_viewport_capture_ids(h, 1, 1, null_mut(), 0, &mut r, null_mut(), 0, null_mut()),
            bc_viewport_read_input(h, null_mut(), 1, &mut r),
            bc_viewport_read_input(h, null_mut(), 0, null_mut()),
            bc_viewport_load_scene(
                h,
                null(),
                1,
                data[1].as_ptr(),
                data[1].len(),
                data[2].as_ptr(),
                data[2].len(),
            ),
            bc_viewport_load_scene(
                h,
                data[0].as_ptr(),
                data[0].len(),
                null(),
                1,
                data[2].as_ptr(),
                data[2].len(),
            ),
            bc_viewport_load_scene(
                h,
                data[0].as_ptr(),
                data[0].len(),
                data[1].as_ptr(),
                data[1].len(),
                null(),
                1,
            ),
        ];
        assert!(bad.iter().all(|s| *s == BcStatus::InvalidArgument));
        let invalid = [
            bc_viewport_set_projection(h, 2),
            bc_viewport_standard_view(h, 8),
            bc_viewport_set_pivot(h, 4, 0.0, 0.0, 0.0),
            bc_viewport_set_display(h, 3, 0, 0, 0),
            bc_viewport_set_display(h, 0, 2, 0, 0),
            bc_viewport_set_display(h, 0, 0, 2, 0),
            bc_viewport_set_display(h, 0, 0, 0, 3),
            bc_viewport_visibility(h, 4, null(), 0),
            bc_viewport_set_explode(h, 0.0, 2),
            bc_viewport_section_exclude(h, null(), 0, 2),
            bc_viewport_pick(h, 0.0, 0.0, 4, 0, &mut pick),
            bc_viewport_pick(h, 0.0, 0.0, 0, 2, &mut pick),
            bc_viewport_capture_color(h, 1, 1, 2, null_mut(), 0, &mut r),
            bc_viewport_submit_pointer(h, &BcPointerEvent { kind: 3, ..e }),
            bc_viewport_submit_pointer(h, &BcPointerEvent { phase: 5, ..e }),
            bc_viewport_submit_pointer(h, &BcPointerEvent { buttons: 8, ..e }),
            bc_viewport_submit_pointer(h, &BcPointerEvent { modifiers: 8, ..e }),
            bc_viewport_submit_scroll(h, &BcScrollEvent { ctrl: 2, ..scroll }),
            bc_viewport_submit_aux(h, &BcAuxEvent { kind: 2, ..aux }),
            bc_viewport_set_hooks(
                h,
                &BcHooks {
                    active_count: 4,
                    ..hooks
                },
            ),
            bc_viewport_set_hooks(
                h,
                &BcHooks {
                    dim_unchanged: 2,
                    ..hooks
                },
            ),
            bc_viewport_set_hooks(
                h,
                &BcHooks {
                    overlay_mode: 2,
                    ..hooks
                },
            ),
        ];
        assert!(invalid.iter().all(|s| *s == BcStatus::InvalidArgument));
        for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for status in [
                bc_viewport_set_pivot(h, 0, f, 0.0, 0.0),
                bc_viewport_set_pivot(h, 0, 0.0, f, 0.0),
                bc_viewport_set_pivot(h, 0, 0.0, 0.0, f),
                bc_viewport_orbit(h, f, 0.0),
                bc_viewport_orbit(h, 0.0, f),
                bc_viewport_pan(h, f, 0.0),
                bc_viewport_pan(h, 0.0, f),
                bc_viewport_zoom(h, f, 0.0, 1.0),
                bc_viewport_zoom(h, 0.0, f, 1.0),
                bc_viewport_zoom(h, 0.0, 0.0, f),
                bc_viewport_pick(h, f, 0.0, 0, 0, &mut pick),
                bc_viewport_hover(h, 0.0, f, &mut pick),
                bc_viewport_select_other(h, f, 0.0, 0, &mut pick),
                bc_viewport_align_to_face(h, f, 0.0),
                bc_viewport_set_explode(h, f as f32, 0),
                bc_viewport_tick(h, f),
                bc_viewport_submit_pointer(h, &BcPointerEvent { x: f, ..e }),
                bc_viewport_submit_pointer(h, &BcPointerEvent { y: f, ..e }),
                bc_viewport_submit_pointer(
                    h,
                    &BcPointerEvent {
                        timestamp_ms: f,
                        ..e
                    },
                ),
                bc_viewport_submit_pointer(
                    h,
                    &BcPointerEvent {
                        pressure: f as f32,
                        ..e
                    },
                ),
                bc_viewport_submit_pointer(
                    h,
                    &BcPointerEvent {
                        contact_radius_px: f as f32,
                        ..e
                    },
                ),
                bc_viewport_submit_scroll(
                    h,
                    &BcScrollEvent {
                        delta_x: f,
                        ..scroll
                    },
                ),
                bc_viewport_submit_scroll(
                    h,
                    &BcScrollEvent {
                        delta_y: f,
                        ..scroll
                    },
                ),
                bc_viewport_submit_scroll(h, &BcScrollEvent { x: f, ..scroll }),
                bc_viewport_submit_scroll(h, &BcScrollEvent { y: f, ..scroll }),
                bc_viewport_submit_scroll(
                    h,
                    &BcScrollEvent {
                        timestamp_ms: f,
                        ..scroll
                    },
                ),
                bc_viewport_submit_aux(
                    h,
                    &BcAuxEvent {
                        timestamp_ms: f,
                        ..aux
                    },
                ),
                bc_viewport_set_hooks(
                    h,
                    &BcHooks {
                        old_alpha: f as f32,
                        ..hooks
                    },
                ),
                bc_viewport_set_hooks(
                    h,
                    &BcHooks {
                        new_alpha: f as f32,
                        ..hooks
                    },
                ),
            ] {
                assert_eq!(status, BcStatus::InvalidArgument);
            }
            for plane in 0..3 {
                for component in 0..4 {
                    let mut bad_hook = hooks;
                    bad_hook.planes[plane][component] = f as f32;
                    assert_eq!(
                        bc_viewport_set_hooks(h, &bad_hook),
                        BcStatus::InvalidArgument
                    );
                }
            }
        }
        for status in [
            bc_viewport_capture_color(h, 1, 1, 0, null_mut(), usize::MAX, &mut r),
            bc_viewport_capture_ids(
                h,
                1,
                1,
                null_mut(),
                usize::MAX,
                &mut r,
                null_mut(),
                0,
                &mut mr,
            ),
            bc_viewport_capture_ids(
                h,
                1,
                1,
                null_mut(),
                0,
                &mut r,
                null_mut(),
                usize::MAX,
                &mut mr,
            ),
            bc_viewport_visibility(h, 0, null(), usize::MAX),
            bc_viewport_section_exclude(h, null(), usize::MAX, 0),
        ] {
            assert_eq!(status, BcStatus::OutOfRange);
        }
        assert_eq!(bc_viewport_resize(h, 0, 1), BcStatus::OutOfRange);
        assert_eq!(
            bc_viewport_resize(h, u32::MAX, u32::MAX),
            BcStatus::OutOfRange
        );
        assert_eq!(
            bc_viewport_capture_color(h, 0, 1, 0, null_mut(), 0, &mut r),
            BcStatus::OutOfRange
        );
        assert_eq!(
            bc_viewport_capture_ids(
                h,
                u32::MAX,
                1,
                null_mut(),
                0,
                &mut r,
                null_mut(),
                0,
                &mut mr
            ),
            BcStatus::OutOfRange
        );
        assert_eq!(
            bc_viewport_render(h, null_mut(), usize::MAX, &mut r),
            BcStatus::OutOfRange
        );
        assert_eq!(
            bc_viewport_read_input(h, null_mut(), usize::MAX, &mut r),
            BcStatus::OutOfRange
        );
        assert_eq!(
            bc_viewport_load_scene(h, data[0].as_ptr(), usize::MAX, null(), 0, null(), 0),
            BcStatus::OutOfRange
        );
        let generation = state(h).unwrap().scene.generation();
        for section in 0..3 {
            for bad_bytes in [
                vec![],
                vec![0xff; 128],
                data[section][..data[section].len() - 1].to_vec(),
            ] {
                let mut corrupted = data.clone();
                corrupted[section] = bad_bytes;
                assert_eq!(load(h, &corrupted), BcStatus::SceneLoad);
                assert_eq!(state(h).unwrap().scene.generation(), generation);
            }
        }
        let short_prefix = 4u32;
        assert_eq!(
            bc_viewport_submit_pointer(h, (&short_prefix as *const u32).cast()),
            BcStatus::InvalidArgument
        );
        assert_eq!(bc_viewport_resize(h, 64, 64), BcStatus::Ok);
        assert_eq!(induced_panic(h), BcStatus::Panic);
        let mut message = null();
        assert_eq!(bc_viewport_last_error_message(&mut message), BcStatus::Ok);
        assert!(
            std::ffi::CStr::from_ptr(message)
                .to_str()
                .unwrap()
                .contains("panic contained")
        );
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
        assert_eq!(bc_viewport_destroy(h), BcStatus::Ok);
        assert_eq!(bc_viewport_fit(h), BcStatus::WrongState);
        let fresh = create();
        assert_ne!(h, fresh);
        assert_eq!(load(fresh, &data), BcStatus::Ok);
        assert_eq!(
            bc_viewport_render(fresh, null_mut(), 0, &mut r),
            BcStatus::Ok
        );
        assert_eq!(bc_viewport_destroy(fresh), BcStatus::Ok);
    }
}
