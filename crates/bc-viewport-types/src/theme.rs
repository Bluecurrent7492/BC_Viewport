// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! reference UI canonical dark/light design tokens.
//!
//! Values are sRGB-encoded tokens taken 1:1 from
//! the reference UI prototype (CSS variables and `TH()`); GPU upload
//! goes through [`srgb_to_linear`] only.

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThemeKind {
    #[default]
    Dark = 0,
    Light = 1,
}

/// sRGB transfer function (IEC 61966-2-1) for one channel in `[0, 1]`.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb3_to_linear(c: [f32; 3]) -> [f32; 3] {
    c.map(srgb_to_linear)
}

/// Converts RGB and keeps alpha (alpha is linear by definition).
pub fn srgba_to_linear(c: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
        c[3],
    ]
}

const fn hex(rgb: u32) -> [f32; 3] {
    [
        ((rgb >> 16) & 0xFF) as f32 / 255.0,
        ((rgb >> 8) & 0xFF) as f32 / 255.0,
        (rgb & 0xFF) as f32 / 255.0,
    ]
}

/// Prototype selection tint mix (`mix(b, uSel, .62)`) and hover mix (`.26`).
pub const SELECTION_MIX: f32 = 0.62;
pub const HOVER_MIX: f32 = 0.26;

/// sRGB design tokens for one theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThemePalette {
    pub kind: ThemeKind,
    pub vp_top: [f32; 3],
    pub vp_bot: [f32; 3],
    pub accent: [f32; 3],
    pub default_light_gray: [f32; 3],
    pub edge_rgba: [f32; 4],
    pub wire_rgba: [f32; 4],
    pub ghost_wire_rgb: [f32; 3],
    pub selection_rgb: [f32; 3],
    pub grid_rgba: [f32; 4],
    pub axis_x: [f32; 3],
    pub axis_y: [f32; 3],
    pub axis_z: [f32; 3],
    pub pivot_pin_rgb: [f32; 3],
    pub pivot_pin_highlight_rgb: [f32; 3],
    /// Reserved extension tokens (constants only; no logic in core).
    pub pro_cap_rgb: [f32; 3],
    pub pro_hatch_rgb: [f32; 3],
    /// Section plane handle tint (`TH().plane`).
    pub pro_section_plane_rgb: [f32; 3],
    pub pro_diff_modified: [f32; 3],
    pub pro_diff_added: [f32; 3],
    pub pro_diff_removed: [f32; 3],
}

impl ThemePalette {
    pub const DARK: Self = Self {
        kind: ThemeKind::Dark,
        vp_top: hex(0x3a414b),
        vp_bot: hex(0x15171b),
        accent: hex(0x4aa3ff),
        default_light_gray: [0.80, 0.815, 0.835],
        edge_rgba: [0.07, 0.08, 0.10, 0.92],
        wire_rgba: [0.84, 0.87, 0.91, 1.0],
        ghost_wire_rgb: [0.80, 0.84, 0.90],
        selection_rgb: [0.20, 0.58, 1.0],
        grid_rgba: [0.72, 0.78, 0.86, 0.34],
        axis_x: hex(0xe5484d),
        axis_y: hex(0x30a46c),
        axis_z: hex(0x3b82f6),
        pivot_pin_rgb: hex(0xf5a524),
        pivot_pin_highlight_rgb: hex(0xffe9a8),
        pro_cap_rgb: [0.93, 0.90, 0.84],
        pro_hatch_rgb: [0.30, 0.33, 0.39],
        pro_section_plane_rgb: [0.29, 0.64, 1.0],
        pro_diff_modified: hex(0xf3b54b),
        pro_diff_added: hex(0x45d08f),
        pro_diff_removed: hex(0xff6f66),
    };

    pub const LIGHT: Self = Self {
        kind: ThemeKind::Light,
        vp_top: hex(0xf6f7f9),
        vp_bot: hex(0xc5ccd4),
        accent: hex(0x0b6fe0),
        default_light_gray: [0.80, 0.815, 0.835],
        edge_rgba: [0.07, 0.08, 0.10, 0.92],
        wire_rgba: [0.13, 0.15, 0.19, 1.0],
        ghost_wire_rgb: [0.20, 0.24, 0.30],
        selection_rgb: [0.05, 0.45, 0.95],
        grid_rgba: [0.20, 0.26, 0.34, 0.30],
        axis_x: hex(0xe5484d),
        axis_y: hex(0x30a46c),
        axis_z: hex(0x3b82f6),
        pivot_pin_rgb: hex(0xf5a524),
        pivot_pin_highlight_rgb: hex(0xffe9a8),
        pro_cap_rgb: [0.97, 0.95, 0.90],
        pro_hatch_rgb: [0.30, 0.33, 0.39],
        pro_section_plane_rgb: [0.04, 0.43, 0.88],
        pro_diff_modified: hex(0xb97400),
        pro_diff_added: hex(0x14915a),
        pro_diff_removed: hex(0xd23c33),
    };

    pub const fn for_kind(kind: ThemeKind) -> Self {
        match kind {
            ThemeKind::Dark => Self::DARK,
            ThemeKind::Light => Self::LIGHT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent inverse transfer function used only to check `srgb_to_linear`.
    fn linear_to_srgb(l: f32) -> f32 {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    }

    #[test]
    fn srgb_to_linear_endpoints_threshold_and_inverse() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() <= f32::EPSILON);
        // Continuity at the piecewise threshold.
        let t = 0.040_45f32;
        let lo = t / 12.92;
        let hi = ((t + 0.055) / 1.055).powf(2.4);
        assert!((lo - hi).abs() < 1e-6);
        let mut prev = -1.0;
        for i in 0..=255u32 {
            let c = i as f32 / 255.0;
            let l = srgb_to_linear(c);
            assert!(l > prev, "monotonic");
            prev = l;
            assert!((linear_to_srgb(l) - c).abs() < 1e-5, "inverse at {i}");
        }
    }

    #[test]
    fn studio_tokens_match_prototype() {
        // CSS: --vp-top:#3a414b (dark) / #f6f7f9 (light)
        assert_eq!(
            ThemePalette::DARK.vp_top,
            [58.0 / 255.0, 65.0 / 255.0, 75.0 / 255.0]
        );
        assert_eq!(
            ThemePalette::LIGHT.vp_bot,
            [197.0 / 255.0, 204.0 / 255.0, 212.0 / 255.0]
        );
        assert_eq!(
            ThemePalette::DARK.accent,
            [74.0 / 255.0, 163.0 / 255.0, 1.0]
        );
        assert_eq!(
            ThemePalette::LIGHT.accent,
            [11.0 / 255.0, 111.0 / 255.0, 224.0 / 255.0]
        );
        assert_eq!(
            ThemePalette::DARK.default_light_gray,
            ThemePalette::LIGHT.default_light_gray
        );
        assert_eq!(ThemePalette::DARK.edge_rgba, ThemePalette::LIGHT.edge_rgba);
        assert_eq!(
            ThemePalette::DARK.axis_x,
            [229.0 / 255.0, 72.0 / 255.0, 77.0 / 255.0]
        );
        assert_eq!(
            ThemePalette::for_kind(ThemeKind::default()),
            ThemePalette::DARK
        );
    }

    #[test]
    fn every_prototype_th_token_is_present() {
        // TH(): gray, edge, wire, grid, sel, cap, hatch, plane (dark | light).
        let (d, l) = (ThemePalette::DARK, ThemePalette::LIGHT);
        assert_eq!(
            (d.default_light_gray, l.default_light_gray),
            ([0.80, 0.815, 0.835], [0.80, 0.815, 0.835])
        );
        assert_eq!(
            (d.edge_rgba, l.edge_rgba),
            ([0.07, 0.08, 0.10, 0.92], [0.07, 0.08, 0.10, 0.92])
        );
        assert_eq!(
            (d.wire_rgba, l.wire_rgba),
            ([0.84, 0.87, 0.91, 1.0], [0.13, 0.15, 0.19, 1.0])
        );
        assert_eq!(
            (d.grid_rgba, l.grid_rgba),
            ([0.72, 0.78, 0.86, 0.34], [0.20, 0.26, 0.34, 0.30])
        );
        assert_eq!(
            (d.selection_rgb, l.selection_rgb),
            ([0.20, 0.58, 1.0], [0.05, 0.45, 0.95])
        );
        assert_eq!(
            (d.pro_cap_rgb, l.pro_cap_rgb),
            ([0.93, 0.90, 0.84], [0.97, 0.95, 0.90])
        );
        assert_eq!(
            (d.pro_hatch_rgb, l.pro_hatch_rgb),
            ([0.30, 0.33, 0.39], [0.30, 0.33, 0.39])
        );
        assert_eq!(
            (d.pro_section_plane_rgb, l.pro_section_plane_rgb),
            ([0.29, 0.64, 1.0], [0.04, 0.43, 0.88])
        );
    }

    #[test]
    fn light_gray_converts_to_linear() {
        let lin = srgb3_to_linear(ThemePalette::DARK.default_light_gray);
        for (s, l) in ThemePalette::DARK.default_light_gray.iter().zip(lin) {
            assert!(l < *s && l > 0.0, "linear is darker than sRGB mid-tone");
            assert!((linear_to_srgb(l) - s).abs() < 1e-5);
        }
    }
}
