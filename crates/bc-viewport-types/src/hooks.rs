// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! 16-byte aligned GPU uniform POD contracts, including reserved extension hooks.
//!
//! Core only ships neutral defaults: no clip planes active, no revision blend.

use crate::display::DisplayMode;
use crate::params::ViewportParams;
use crate::theme::{ThemeKind, ThemePalette, srgb3_to_linear, srgba_to_linear};
use bytemuck::{Pod, Zeroable};

/// Reserved clip-plane extension hook: up to 3 clip planes `(n.xyz, w)`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ClipPlaneUniform {
    pub planes: [[f32; 4]; 3],
    pub active_count: u32,
    pub _pad: [u32; 3],
}

impl Default for ClipPlaneUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Reserved revision-overlay extension hook: blend factors.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RevisionBlendUniform {
    pub old_alpha: f32,
    pub new_alpha: f32,
    pub dim_unchanged: u32,
    pub overlay_mode: u32,
}

impl Default for RevisionBlendUniform {
    fn default() -> Self {
        Self {
            old_alpha: 1.0,
            new_alpha: 1.0,
            dim_unchanged: 0,
            overlay_mode: 0,
        }
    }
}

/// Theme/material uniform. Colors are linear RGB(A); `use_step_color` defaults to OFF.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MaterialThemeUniform {
    /// rgb + `a = 1`.
    pub default_light_gray: [f32; 4],
    pub edge_color: [f32; 4],
    pub wire_color: [f32; 4],
    /// rgb + `a = 1`.
    pub sel_color: [f32; 4],
    /// rgb + ghost wire alpha.
    pub ghost_wire_color: [f32; 4],
    pub ghost_surface_alpha: f32,
    pub use_step_color: u32,
    pub display_mode: u32,
    pub theme_kind: u32,
}

impl MaterialThemeUniform {
    pub fn new(theme: ThemeKind, display_mode: DisplayMode, use_step_color: bool) -> Self {
        let pal = ThemePalette::for_kind(theme);
        let p = ViewportParams::BASELINE;
        let rgb1 = |c: [f32; 3]| {
            let l = srgb3_to_linear(c);
            [l[0], l[1], l[2], 1.0]
        };
        let gw = srgb3_to_linear(pal.ghost_wire_rgb);
        Self {
            default_light_gray: rgb1(pal.default_light_gray),
            edge_color: srgba_to_linear(pal.edge_rgba),
            wire_color: srgba_to_linear(pal.wire_rgba),
            sel_color: rgb1(pal.selection_rgb),
            ghost_wire_color: [gw[0], gw[1], gw[2], p.ghost_wire_alpha],
            ghost_surface_alpha: p.ghost_surface_alpha,
            use_step_color: u32::from(use_step_color),
            display_mode: display_mode as u32,
            theme_kind: theme as u32,
        }
    }
}

impl Default for MaterialThemeUniform {
    fn default() -> Self {
        Self::new(ThemeKind::default(), DisplayMode::default(), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::srgb_to_linear;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn clip_plane_uniform_layout() {
        assert_eq!(size_of::<ClipPlaneUniform>(), 64);
        assert_eq!(size_of::<ClipPlaneUniform>() % 16, 0);
        assert_eq!(align_of::<ClipPlaneUniform>(), 16);
        assert_eq!(offset_of!(ClipPlaneUniform, planes), 0);
        assert_eq!(offset_of!(ClipPlaneUniform, active_count), 48);
        assert_eq!(offset_of!(ClipPlaneUniform, _pad), 52);
        let d = ClipPlaneUniform::default();
        assert_eq!(d.active_count, 0);
        assert!(bytemuck::bytes_of(&d).iter().all(|b| *b == 0));
        assert_eq!(bytemuck::bytes_of(&d).len(), 64);
    }

    #[test]
    fn revision_blend_uniform_layout() {
        assert_eq!(size_of::<RevisionBlendUniform>(), 16);
        assert_eq!(align_of::<RevisionBlendUniform>(), 16);
        assert_eq!(offset_of!(RevisionBlendUniform, overlay_mode), 12);
        let d = RevisionBlendUniform::default();
        assert_eq!(
            (d.old_alpha, d.new_alpha, d.dim_unchanged, d.overlay_mode),
            (1.0, 1.0, 0, 0)
        );
        let b = bytemuck::bytes_of(&d);
        assert_eq!(&b[0..4], &1.0f32.to_ne_bytes());
        assert_eq!(&b[8..16], &[0u8; 8]);
    }

    #[test]
    fn material_theme_uniform_layout_and_defaults() {
        assert_eq!(size_of::<MaterialThemeUniform>(), 96);
        assert_eq!(size_of::<MaterialThemeUniform>() % 16, 0);
        assert_eq!(align_of::<MaterialThemeUniform>(), 16);
        assert_eq!(offset_of!(MaterialThemeUniform, ghost_wire_color), 64);
        assert_eq!(offset_of!(MaterialThemeUniform, ghost_surface_alpha), 80);
        assert_eq!(offset_of!(MaterialThemeUniform, theme_kind), 92);
        let d = MaterialThemeUniform::default();
        assert_eq!(d.use_step_color, 0, "use_step_color defaults OFF");
        assert_eq!(d.display_mode, DisplayMode::ShadedWithEdges as u32);
        assert_eq!(d.theme_kind, ThemeKind::Dark as u32);
        assert_eq!(d.ghost_surface_alpha, 0.10);
        assert_eq!(d.ghost_wire_color[3], 0.20);
        assert_eq!(d.default_light_gray[0], srgb_to_linear(0.80));
        assert_eq!(d.edge_color[3], 0.92, "alpha is not gamma converted");
        assert_eq!(bytemuck::bytes_of(&d).len(), 96);
    }

    #[test]
    fn light_theme_uniform_uses_light_wire() {
        let u = MaterialThemeUniform::new(ThemeKind::Light, DisplayMode::Wireframe, true);
        assert_eq!(u.wire_color[0], srgb_to_linear(0.13));
        assert_eq!(u.use_step_color, 1);
        assert_eq!(u.theme_kind, 1);
        assert_eq!(u.display_mode, 2);
    }
}
