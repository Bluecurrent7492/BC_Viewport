// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Orthographic millimetre scale bar.
//!
//! reference UI `hud()`: `upp = s / viewport_height`, `raw = max_px · upp`, then the
//! largest `mantissa · 10^n` (`n` integer) that still fits `raw`; the bar is
//! drawn `length / upp` logical pixels wide. Perspective hides the bar.

use bc_viewport_types::{ProjectionMode, ViewportParams};

use super::{CameraCore, ViewportRect};

/// Bar length in world millimetres plus the logical-pixel width it occupies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleBarSpec {
    pub length_mm: f64,
    pub width_logical_px: f64,
}

/// Exponent window of the representable positives of `f64`: `10^-323` is the
/// smallest nonzero `pow10`, `10^308` the largest finite one. Outside it no
/// candidate exists, so clamping there both bounds the search and keeps the
/// result the maximal *representable* member of the family.
const EXP_MIN: i32 = -323;
const EXP_MAX: i32 = 308;

/// Number of walk steps that may follow the `log10` estimate. `log10` is
/// accurate to about one ulp, so a single step either way settles a boundary.
const WALK_STEPS: u32 = 4;

fn pow10(n: i32) -> f64 {
    10f64.powi(n)
}

/// Largest `mantissa · 10^n` (`n` integer) that does not exceed `raw`.
///
/// `log10` only suggests the exponent; the candidate is compared against `raw`
/// and the exponent is then walked in both directions, so the result is the
/// maximal member of the family and not an artefact of rounding at an exact
/// power of ten or at a mantissa boundary. `None` for a nonpositive/non-finite
/// mantissa or when nothing in the family is positive and finite.
fn largest_at_most(mantissa: f64, raw: f64) -> Option<f64> {
    if !mantissa.is_finite() || mantissa <= 0.0 {
        return None;
    }
    let estimate = (raw / mantissa).log10();
    if !estimate.is_finite() {
        return None;
    }
    let mut n = estimate
        .floor()
        .clamp(f64::from(EXP_MIN), f64::from(EXP_MAX)) as i32;
    // Down first: a candidate above `raw` is never acceptable.
    for _ in 0..WALK_STEPS {
        let candidate = mantissa * pow10(n);
        if candidate.is_finite() && candidate <= raw {
            break;
        }
        n -= 1;
    }
    let mut candidate = mantissa * pow10(n);
    if !candidate.is_finite() || candidate <= 0.0 || candidate > raw {
        return None;
    }
    // Then up: stop at the largest exponent that still fits.
    for _ in 0..WALK_STEPS {
        let next = mantissa * pow10(n + 1);
        if !next.is_finite() || next > raw || next <= candidate {
            break;
        }
        n += 1;
        candidate = next;
    }
    Some(candidate)
}

impl CameraCore {
    /// Scale bar for `viewport`, or `None` in perspective (the prototype hides
    /// it) and for degenerate inputs.
    pub fn scale_bar_mm(
        &self,
        viewport: ViewportRect,
        params: &ViewportParams,
    ) -> Option<ScaleBarSpec> {
        if self.projection() != ProjectionMode::Ortho {
            return None;
        }
        let upp = self.ortho_height() / viewport.height();
        if !upp.is_finite() || upp <= 0.0 {
            return None;
        }
        let raw = f64::from(params.scale_bar_max_logical_px) * upp;
        if !raw.is_finite() || raw <= 0.0 {
            return None;
        }
        let length_mm = params
            .scale_bar_mantissas_mm
            .iter()
            .filter_map(|&m| largest_at_most(f64::from(m), raw))
            .reduce(f64::max)?;
        let width_logical_px = length_mm / upp;
        if !length_mm.is_finite() || length_mm <= 0.0 {
            return None;
        }
        if !width_logical_px.is_finite() || width_logical_px <= 0.0 {
            return None;
        }
        Some(ScaleBarSpec {
            length_mm,
            width_logical_px,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The baseline mantissa set (1, 2, 5); the implementation reads it from
    /// `ViewportParams`, so tests enumerate the same family independently.
    const MANTISSAS: [f64; 3] = [1.0, 2.0, 5.0];

    /// Exact `m · 10^n` values, ascending, for a bounded exponent window.
    fn candidate_window(lo: i32, hi: i32) -> Vec<f64> {
        let mut v = Vec::new();
        for n in lo..=hi {
            let e = 10f64.powi(n);
            for m in MANTISSAS {
                v.push(m * e);
            }
        }
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    }

    /// Largest window candidate `≤ raw`; `-inf` when `raw` is below the window.
    fn expected_at_most(raw: f64, window: &[f64]) -> f64 {
        window
            .iter()
            .copied()
            .filter(|&c| c <= raw)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn assert_bar(spec: &ScaleBarSpec, raw: f64, max_px: f64, upp: f64, window: &[f64]) {
        let length = spec.length_mm;
        assert!(
            length.is_finite() && length > 0.0,
            "length must be finite and positive: {length}"
        );
        assert!(length <= raw, "length {length} must not exceed raw {raw}");
        assert!(
            window.contains(&length),
            "length {length} is not mantissa · 10^n"
        );
        let next = window
            .iter()
            .copied()
            .find(|&c| c > length)
            .expect("window covers the next candidate");
        assert!(
            next > raw,
            "maximality: next candidate {next} must exceed raw {raw}"
        );
        let width = spec.width_logical_px;
        assert!(
            width.is_finite() && width > 0.0,
            "width must be finite and positive: {width}"
        );
        // `≤ max_px` up to the two roundings (raw = max_px · upp, then length / upp).
        assert!(
            width <= max_px * (1.0 + 1e-12),
            "width {width} must not exceed {max_px}"
        );
        assert!(
            width >= max_px / 2.5 * (1.0 - 1e-12),
            "width {width} must be at least {}",
            max_px / 2.5
        );
        assert!(
            (width * upp / length - 1.0).abs() <= 1e-12,
            "width {width} / upp {upp} disagrees with length {length}"
        );
    }

    #[test]
    fn length_is_the_largest_mantissa_times_power_of_ten_at_or_below_raw() {
        let params = ViewportParams::BASELINE;
        let max_px = f64::from(params.scale_bar_max_logical_px);
        let viewport_height = 720.0;
        let viewport = ViewportRect::try_new(1280.0, viewport_height).unwrap();
        let window = candidate_window(-14, 10);
        let mut covered: Vec<f64> = Vec::new();
        for n in -5..=7 {
            let e = 10f64.powi(n);
            for m in MANTISSAS {
                // Exact powers of ten / exact 2·10^n and 5·10^n, plus values a
                // hair below and above them.
                for scale in [1.0 - 1e-9, 1.0, 1.0 + 1e-9] {
                    let target_raw = m * e * scale;
                    let ortho_height = target_raw * viewport_height / max_px;
                    let mut camera = CameraCore::default();
                    camera.set_ortho_height(ortho_height).unwrap();
                    camera
                        .set_center(glam::DVec3::new(10.0, -20.0, 30.0))
                        .unwrap();

                    let upp = ortho_height / viewport_height;
                    let raw = max_px * upp;
                    let spec = camera.scale_bar_mm(viewport, &params).unwrap();
                    assert_bar(&spec, raw, max_px, upp, &window);
                    assert_eq!(
                        spec.length_mm,
                        expected_at_most(raw, &window),
                        "raw {raw} (target {target_raw})"
                    );
                    covered.push(spec.length_mm);
                }
            }
        }
        let lo = covered.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = covered.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "boundary sweep: length_mm ∈ [{lo:e}, {hi:e}] over {} cases",
            covered.len()
        );
        assert!(
            lo <= 1e-2 && hi >= 1e5,
            "sweep must cover 1e-2 mm … 1e5 mm, got {lo:e} … {hi:e}"
        );
        // Every decade of the required 1e-2 mm … 1e5 mm span is actually produced,
        // for every mantissa: the `1.0 + 1e-9` case picks the exact candidate.
        let mut required = 0;
        for n in -2..=5 {
            for m in MANTISSAS {
                let target = m * 10f64.powi(n);
                assert!(covered.contains(&target), "sweep must produce {target:e}");
                required += 1;
            }
        }
        assert_eq!(required, 24);
    }

    #[test]
    fn geometric_height_sweep_keeps_every_invariant() {
        let params = ViewportParams::BASELINE;
        let max_px = f64::from(params.scale_bar_max_logical_px);
        let window = candidate_window(-20, 20);
        let mut lo = f64::INFINITY;
        let mut hi = 0.0_f64;
        let mut previous = f64::NAN;
        for (viewport_w, viewport_h) in [
            (1280.0, 720.0),
            (800.0, 800.0),
            (2560.0, 400.0),
            (300.0, 1000.0),
        ] {
            let viewport = ViewportRect::try_new(viewport_w, viewport_h).unwrap();
            for step in -60..=60 {
                let ortho_height = 10f64.powf(f64::from(step) * 0.25);
                let mut camera = CameraCore::default();
                camera.set_ortho_height(ortho_height).unwrap();
                let upp = ortho_height / viewport_h;
                let raw = max_px * upp;
                let spec = camera
                    .scale_bar_mm(viewport, &params)
                    .expect("ortho bar for a positive height");
                assert_bar(&spec, raw, max_px, upp, &window);
                assert_eq!(spec.length_mm, expected_at_most(raw, &window));
                lo = lo.min(spec.length_mm);
                hi = hi.max(spec.length_mm);
                // Monotone in `ortho_height` for a fixed viewport: the bar never shrinks
                // while the image grows.
                if viewport_w == 1280.0 && !previous.is_nan() {
                    assert!(
                        spec.length_mm >= previous * (1.0 - 1e-12),
                        "bar shrank from {previous:e} to {:e}",
                        spec.length_mm
                    );
                }
                if viewport_w == 1280.0 {
                    previous = spec.length_mm;
                }
            }
        }
        println!("geometric sweep: length_mm ∈ [{lo:e}, {hi:e}]");
        assert!(lo <= 1e-2 && hi >= 1e5);
    }

    #[test]
    fn perspective_hides_the_bar_and_params_are_honoured() {
        let viewport = ViewportRect::try_new(1280.0, 720.0).unwrap();
        let mut camera = CameraCore::default();
        camera.set_projection(ProjectionMode::Perspective);
        assert_eq!(
            camera.scale_bar_mm(viewport, &ViewportParams::BASELINE),
            None
        );
        camera.set_projection(ProjectionMode::Ortho);
        let exported: crate::camera::ScaleBarSpec = camera
            .scale_bar_mm(viewport, &ViewportParams::BASELINE)
            .unwrap();
        assert!(exported.length_mm > 0.0);

        // The bar length comes from the passed params, never from a hard-coded 120.
        let window = candidate_window(-14, 10);
        for (max_px, viewport_px) in [(120.0_f32, 120.0_f64), (60.0, 120.0), (240.0, 120.0)] {
            let params = ViewportParams {
                scale_bar_max_logical_px: max_px,
                ..ViewportParams::BASELINE
            };
            let ortho_height = 240.0 * viewport_px / f64::from(max_px);
            camera.set_ortho_height(ortho_height).unwrap();
            let upp = ortho_height / viewport.height();
            let raw = f64::from(max_px) * upp;
            let spec = camera.scale_bar_mm(viewport, &params).unwrap();
            assert_bar(&spec, raw, f64::from(max_px), upp, &window);
            assert_eq!(spec.length_mm, expected_at_most(raw, &window));
        }

        // A mantissa set without 1 still yields a maximal member of its own family.
        let params = ViewportParams {
            scale_bar_mantissas_mm: [0, 2, 5],
            ..ViewportParams::BASELINE
        };
        camera.set_ortho_height(360.0).unwrap();
        let spec = camera.scale_bar_mm(viewport, &params).unwrap();
        let raw = 120.0 * (360.0 / viewport.height());
        let own_family = [2.0, 5.0, 20.0, 50.0, 200.0, 500.0, 0.2, 0.5, 2000.0];
        let expected = own_family
            .iter()
            .copied()
            .filter(|&c| c <= raw)
            .fold(f64::NEG_INFINITY, f64::max);
        let next = own_family
            .iter()
            .copied()
            .filter(|&c| c > expected)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(spec.length_mm, expected);
        assert!(
            next > raw,
            "maximality within the 2-5 family: {next} must exceed raw {raw}"
        );

        // Extreme-but-computable scales still yield a usable bar.
        for height in [1e-250, 1e-60, 1e60, 1e250] {
            camera.set_ortho_height(height).unwrap();
            let spec = camera
                .scale_bar_mm(viewport, &ViewportParams::BASELINE)
                .expect("bar at an extreme height");
            let raw = 120.0 * (height / viewport.height());
            assert!(spec.length_mm.is_finite() && spec.length_mm > 0.0 && spec.length_mm <= raw);
            assert!(
                spec.width_logical_px.is_finite()
                    && spec.width_logical_px > 0.0
                    && spec.width_logical_px <= 120.0
            );
        }

        // Degenerate scales fail closed instead of returning a non-finite or zero bar:
        // here `upp` overflows to `∞` and underflows to `0`.
        let narrow = ViewportRect::try_new(1280.0, 1e-300).unwrap();
        camera.set_ortho_height(f64::MAX).unwrap();
        assert_eq!(camera.scale_bar_mm(narrow, &ViewportParams::BASELINE), None);
        let wide = ViewportRect::try_new(1280.0, 1e300).unwrap();
        camera.set_ortho_height(f64::MIN_POSITIVE).unwrap();
        assert_eq!(camera.scale_bar_mm(wide, &ViewportParams::BASELINE), None);
    }
}
