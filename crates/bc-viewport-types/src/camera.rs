// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Camera conventions and the camera GPU uniform.
//!
//! Conventions (fixed):
//! - World and view space are right-handed; matrices are column-major (WGSL).
//! - Camera basis `(right, up, back)` with `right × up = back`; the camera
//!   looks along `-back`. `eye = center + back · distance`.
//! - Clip space is `[0, 1]` finite Reversed-Z: near → `z_ndc = 1`, far → `0`.
//! - Screen space is logical px, origin top-left, `+x` right, `+y` down.

use bytemuck::{Pod, Zeroable};

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProjectionMode {
    #[default]
    Ortho = 0,
    Perspective = 1,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UpAxis {
    #[default]
    ZUp = 0,
    YUp = 1,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OrbitStyle {
    #[default]
    Turntable = 0,
    Trackball = 1,
}

/// Standard view directions. `Iso` is the reference UI home view
/// (`HOME_N = norm(0.74, -1, 0.58)` in Z-up); `IsoFrontRight` is the true
/// isometric front-right-top view (`norm(1, -1, 1)` in Z-up).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StandardView {
    Front = 0,
    Back = 1,
    Left = 2,
    Right = 3,
    Top = 4,
    Bottom = 5,
    Iso = 6,
    IsoFrontRight = 7,
}

impl StandardView {
    pub const ALL: [Self; 8] = [
        Self::Front,
        Self::Back,
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
        Self::Iso,
        Self::IsoFrontRight,
    ];
}

/// Camera uniform (bind group 0). All vectors are world space with `w = 0`
/// except `eye_world` (`w = 1`). `viewport_params = (width, height,
/// ortho_height, is_persp)` in logical px / mm / {0, 1}.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub eye_world: [f32; 4],
    pub right_world: [f32; 4],
    pub up_world: [f32; 4],
    pub back_world: [f32; 4],
    pub viewport_params: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn camera_uniform_layout_is_16b_aligned() {
        assert_eq!(size_of::<CameraUniform>(), 272);
        assert_eq!(size_of::<CameraUniform>() % 16, 0);
        assert_eq!(align_of::<CameraUniform>(), 16);
        assert_eq!(offset_of!(CameraUniform, view), 64);
        assert_eq!(offset_of!(CameraUniform, proj), 128);
        assert_eq!(offset_of!(CameraUniform, eye_world), 192);
        assert_eq!(offset_of!(CameraUniform, back_world), 240);
        assert_eq!(offset_of!(CameraUniform, viewport_params), 256);
        let z = CameraUniform::zeroed();
        assert_eq!(bytemuck::bytes_of(&z).len(), 272);
    }

    #[test]
    fn enum_defaults_match_contract() {
        assert_eq!(ProjectionMode::default(), ProjectionMode::Ortho);
        assert_eq!(UpAxis::default(), UpAxis::ZUp);
        assert_eq!(OrbitStyle::default(), OrbitStyle::Turntable);
        assert_eq!(StandardView::ALL.len(), 8);
        assert_eq!(StandardView::IsoFrontRight as u32, 7);
    }
}
