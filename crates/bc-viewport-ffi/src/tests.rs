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
            export.contains("boundary(||") || export.contains("catch_unwind("),
            "every export must contain an unwind boundary"
        );
    }
    assert!(h.contains("#define BC_VIEWPORT_ABI_VERSION UINT32_C(0x00010000)"));
    assert_eq!(bc_viewport_abi_version(), 0x0001_0000);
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
        assert_eq!(bc_viewport_abi_version(), 0x00010000);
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
            display: std::ptr::dangling_mut(),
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
        for kind in 0..4 {
            assert_eq!(
                bc_viewport_create_surface(&BcSurfaceDesc { kind, ..surface }, &mut out),
                BcStatus::Unsupported
            );
            assert!(out.is_null());
        }
        for d in [
            BcSurfaceDesc {
                window: null_mut(),
                ..surface
            },
            BcSurfaceDesc {
                display: null_mut(),
                ..surface
            },
            BcSurfaceDesc { kind: 4, ..surface },
            BcSurfaceDesc {
                theme: 2,
                ..surface
            },
            BcSurfaceDesc {
                backend: 1,
                ..surface
            },
            BcSurfaceDesc { size: 0, ..surface },
            BcSurfaceDesc {
                width: 0,
                ..surface
            },
            BcSurfaceDesc {
                height: 0,
                ..surface
            },
            BcSurfaceDesc {
                reserved: [1, 0],
                ..surface
            },
        ] {
            assert_eq!(
                bc_viewport_create_surface(&d, &mut out),
                BcStatus::InvalidArgument
            );
        }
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
            format!("{:?}", state(h).unwrap().renderer.backend().report.backend),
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
