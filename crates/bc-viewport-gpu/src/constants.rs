// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `bc-viewport-gpu` internal implementation/test constants and
//! diagnostics. Baseline render parameters (edge width, translucent
//! outline opacity floor, OIT exact layer count) live in
//! `bc_viewport_types::ViewportParams::BASELINE` and are referenced from there.

/// Experimental edge-bias candidate, in Reversed-Z `[0,1]` clip units of w.
/// Box analytic sweep, 256² / 4x MSAA, 2 projections x 2 zooms x 7 views:
/// the sole common passing tested value was 5e-4 (geometric centre of
/// [5e-4, 5e-4]). Subsequent Spindle single-sample opaque-depth measurements
/// REJECTED this as a global value, including round two's Always-floor metric.
/// Retained as the requested box-only candidate, NOT used as a renderer default.
/// No box/Spindle intersection or continuous-window guarantee exists.
pub const EDGE_DEPTH_BIAS_CANDIDATE: f32 = 5e-4;

/// Round-two family-B diagnostic best: smallest k among candidates
/// minimising raw leaks then excess misses. Not globally passing, NOT a default.
/// Perspective pull = k*eye distance along ray; ortho pull = k*ortho height.
pub const EDGE_VIEW_PULL_CANDIDATE: f32 = 5e-4;

/// Round-to-nearest float-depth quantization error bound, in preceding ULPs.
/// A measurement rule, not an empirical rendering-bias tuning parameter.
pub const EDGE_DEPTH_TOLERANCE_ULPS: f64 = 0.5;

/// OIT-only opaque-line depth protection excludes the AA fringe below50%.
pub(crate) const EDGE_DEPTH_CORE_COVERAGE: f32 = 0.5;
