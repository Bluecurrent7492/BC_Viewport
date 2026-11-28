// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! BC Viewport pure types.
//!
//! Single source of truth for IDs, orthogonal render flags, reference UI theme tokens,
//! baseline parameters, `SLART001` constants and the
//! 16-byte aligned GPU POD contracts. Zero GPU dependencies.

pub mod aabb;
pub mod camera;
pub mod display;
pub mod explode;
pub mod flags;
pub mod hooks;
pub mod ids;
pub mod input;
pub mod params;
pub mod picking;
pub mod slart;
pub mod theme;

pub use aabb::Aabb3;
pub use camera::{CameraUniform, OrbitStyle, ProjectionMode, StandardView, UpAxis};
pub use display::{DisplayMode, OitMode, SelectionFilter};
pub use explode::{ExplodeError, ExplodeMode, ExplodeSpec};
pub use flags::RenderFlags;
pub use hooks::{ClipPlaneUniform, MaterialThemeUniform, RevisionBlendUniform};
pub use ids::{
    BodyDefId, InstanceId, LocalEdgeId, LocalFaceId, LocalVertexId, NodeId, PickRevision,
    SceneGeneration, StepEntityId,
};
pub use input::*;
pub use params::ViewportParams;
pub use picking::{HoverSurfaceQuery, PickHit, PickInputKind};
pub use slart::{
    ArtifactKind, DiffTag, FailureScope, FilteredCategory, NodeKind, PublishCompleteness,
    RevisionTag,
};
pub use theme::{ThemeKind, ThemePalette, srgb_to_linear};
