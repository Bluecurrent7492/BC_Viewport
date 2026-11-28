// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use std::ffi::c_void;

pub const BC_VIEWPORT_ABI_VERSION: u32 = 0x0001_0000;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BcStatus {
    Ok = 0,
    InvalidArgument = 1,
    NullHandle = 2,
    WrongState = 3,
    Unsupported = 4,
    OutOfRange = 5,
    Internal = 6,
    Panic = 7,
    Gpu = 8,
    SceneLoad = 9,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcHeadlessDesc {
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub theme: u32,
    pub backend: u32,
    pub reserved: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BcSurfaceDesc {
    pub size: u32,
    pub kind: u32,
    pub window: *mut c_void,
    pub display: *mut c_void,
    pub width: u32,
    pub height: u32,
    pub theme: u32,
    pub backend: u32,
    pub reserved: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcArrayResult {
    pub required: u64,
    pub written: u64,
    pub truncated: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcCameraInfo {
    pub zoom_min: f64,
    pub zoom_max: f64,
    pub scale_length_mm: f64,
    pub scale_width_px: f64,
    pub pivot_locked: u32,
    pub projection: u32,
    pub scale_present: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcPickResult {
    pub kind: u32,
    pub found: u32,
    pub instance_id: u32,
    pub local_face_id: u32,
    pub local_edge_id: u32,
    pub local_vertex_id: u32,
    pub rank: u32,
    pub reserved: u32,
    pub step_face_id: u64,
    pub world: [f64; 3],
    pub normal: [f64; 3],
    pub depth: f64,
    pub ray_t: f64,
    pub scene_generation: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcPointerEvent {
    pub size: u32,
    pub id: u32,
    pub kind: u32,
    pub phase: u32,
    pub x: f64,
    pub y: f64,
    pub buttons: u32,
    pub modifiers: u32,
    pub pressure: f32,
    pub contact_radius_px: f32,
    pub timestamp_ms: f64,
    pub reserved: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcScrollEvent {
    pub size: u32,
    pub ctrl: u32,
    pub reserved: [u32; 2],
    pub x: f64,
    pub y: f64,
    pub delta_x: f64,
    pub delta_y: f64,
    pub timestamp_ms: f64,
    pub reserved_tail: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcAuxEvent {
    pub size: u32,
    pub kind: u32,
    pub timestamp_ms: f64,
    pub reserved: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcInputAction {
    pub kind: u32,
    pub flags: u32,
    pub device: u32,
    pub detail: u32,
    pub values: [f64; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcHooks {
    pub size: u32,
    pub active_count: u32,
    pub reserved: [u32; 2],
    pub planes: [[f32; 4]; 3],
    pub old_alpha: f32,
    pub new_alpha: f32,
    pub dim_unchanged: u32,
    pub overlay_mode: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcIdPair {
    pub instance_id: u32,
    pub local_face_id: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BcStepFace {
    pub instance_id: u32,
    pub local_face_id: u32,
    pub step_face_id: u64,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<BcStatus>() == 4);
    assert!(size_of::<BcHeadlessDesc>() == 32);
    assert!(size_of::<BcSurfaceDesc>() == 48);
    assert!(size_of::<BcArrayResult>() == 24);
    assert!(size_of::<BcCameraInfo>() == 48);
    assert!(size_of::<BcPickResult>() == 112);
    assert!(size_of::<BcPointerEvent>() == 64);
    assert!(size_of::<BcScrollEvent>() == 64);
    assert!(size_of::<BcAuxEvent>() == 24);
    assert!(size_of::<BcInputAction>() == 48);
    assert!(size_of::<BcHooks>() == 80);
    assert!(size_of::<BcIdPair>() == 8);
    assert!(size_of::<BcStepFace>() == 16);
    assert!(offset_of!(BcSurfaceDesc, window) == 8);
    assert!(offset_of!(BcPickResult, world) == 40);
    assert!(offset_of!(BcPointerEvent, timestamp_ms) == 48);
    assert!(offset_of!(BcScrollEvent, x) == 16);
    assert!(offset_of!(BcInputAction, values) == 16);
    assert!(offset_of!(BcHooks, planes) == 16);
    assert!(offset_of!(BcHooks, old_alpha) == 64);
};
