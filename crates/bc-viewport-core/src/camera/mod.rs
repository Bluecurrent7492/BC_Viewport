// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `CameraCore`: `f64` camera state, `[0,1]` finite Reversed-Z
//! projection, navigation, Align to Face, scale bar and camera sync.
//! Conventions are documented in `bc_viewport_types::camera`.

mod align;
mod navigation;
mod projection;
mod scale_bar;
mod state;
mod sync;

pub use projection::Ray;
pub use scale_bar::ScaleBarSpec;
pub use state::{
    CameraBasis, CameraCore, CameraError, FALLBACK_ZOOM_MAX, FALLBACK_ZOOM_MIN, PivotState,
    ViewportRect, ZOOM_MAX_RADIUS_FACTOR, ZOOM_MIN_RADIUS_FACTOR, ZoomLimits, home_back,
};
pub use sync::CameraSyncGroup;
