// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Baseline parameters.
//!
//! The edge bias and cross-GPU criteria are deliberately absent: they are
//! fixed only after measurement.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportParams {
    /// Picking radius (logical px).
    pub pick_radius_mouse_px: f32,
    pub pick_radius_touch_px: f32,
    pub pick_radius_vertex_extra_px: f32,
    /// `Select Other` maximum depth `K`.
    pub select_other_max_depth: u32,
    /// OIT Tier-A exact layers (Tier-B = WBOIT).
    pub oit_tier_a_layers: u32,
    /// `Align to Face`.
    pub align_to_face_max_residual_rad: f64,
    pub align_to_face_singular_dot: f64,
    /// Projection switch.
    pub default_fov_y_deg: f64,
    pub ortho_persp_roundtrip_rel_tol: f64,
    /// Reversed-Z auto clip factors.
    pub ortho_clip_radius_factor: f64,
    pub persp_near_distance_factor: f64,
    pub persp_near_radius_factor: f64,
    pub persp_far_radius_factor: f64,
    /// Orthographic scale bar.
    pub scale_bar_max_logical_px: f32,
    pub scale_bar_mantissas_mm: [u32; 3],
    /// Ghost isolation alpha.
    pub ghost_surface_alpha: f32,
    pub ghost_wire_alpha: f32,
    /// Same-GPU golden criteria.
    pub golden_width: u32,
    pub golden_height: u32,
    pub golden_max_channel_diff: f32,
    pub golden_max_diff_pixel_ratio: f32,
    /// 1,200-instance performance gate.
    pub perf_width: u32,
    pub perf_height: u32,
    pub perf_warmup_frames: u32,
    pub perf_measured_frames: u32,
    pub perf_p50_budget_ms: f32,
    /// B-Rep edge stroke width in logical px,
    /// approximating the reference UI's 1 px line drawn at four ±0.28 px offsets.
    pub edge_width_logical_px: f32,
    /// Opacity floor of a translucent instance's outline.
    pub transparent_edge_alpha_min: f32,
}

impl ViewportParams {
    pub const BASELINE: Self = Self {
        pick_radius_mouse_px: 6.0,
        pick_radius_touch_px: 12.0,
        pick_radius_vertex_extra_px: 2.0,
        select_other_max_depth: 8,
        oit_tier_a_layers: 8,
        align_to_face_max_residual_rad: 1e-5,
        align_to_face_singular_dot: 0.999,
        default_fov_y_deg: 35.0,
        ortho_persp_roundtrip_rel_tol: 1e-6,
        ortho_clip_radius_factor: 1.5,
        persp_near_distance_factor: 0.005,
        persp_near_radius_factor: 1.5,
        persp_far_radius_factor: 2.0,
        scale_bar_max_logical_px: 120.0,
        scale_bar_mantissas_mm: [1, 2, 5],
        ghost_surface_alpha: 0.10,
        ghost_wire_alpha: 0.20,
        golden_width: 1280,
        golden_height: 720,
        golden_max_channel_diff: 1.0 / 255.0,
        golden_max_diff_pixel_ratio: 0.001,
        perf_width: 1280,
        perf_height: 720,
        perf_warmup_frames: 60,
        perf_measured_frames: 300,
        perf_p50_budget_ms: 16.67,
        edge_width_logical_px: 1.5,
        transparent_edge_alpha_min: 0.25,
    };
}

impl Default for ViewportParams {
    fn default() -> Self {
        Self::BASELINE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_matches_expected_values() {
        let p = ViewportParams::default();
        assert_eq!(
            (
                p.pick_radius_mouse_px,
                p.pick_radius_touch_px,
                p.pick_radius_vertex_extra_px
            ),
            (6.0, 12.0, 2.0)
        );
        assert_eq!(p.select_other_max_depth, 8);
        assert_eq!(p.oit_tier_a_layers, 8);
        assert_eq!(p.default_fov_y_deg, 35.0);
        assert_eq!(p.scale_bar_max_logical_px, 120.0);
        assert_eq!((p.ghost_surface_alpha, p.ghost_wire_alpha), (0.10, 0.20));
        assert_eq!((p.golden_width, p.golden_height), (1280, 720));
        assert_eq!((p.perf_warmup_frames, p.perf_measured_frames), (60, 300));
        assert_eq!(
            (p.edge_width_logical_px, p.transparent_edge_alpha_min),
            (1.5, 0.25)
        );
    }
}
