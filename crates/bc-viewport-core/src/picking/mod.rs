// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! CPU-only two-level picking. Refresh after scene changes: store UID or generation rebuilds
//! mesh and instance trees, pick revision rebuilds only the instance tree.
//! Only VISIBLE, non-GHOST instances participate. Positive clip-plane distances
//! discard points, except on SECTION_EXCLUDE instances; discarded front faces
//! do not hide deeper faces of the same instance.
//! Cursor coordinates are exact logical pixels, top-left origin, without a
//! half-pixel offset. Surface hits are double-sided, one per instance, ordered
//! by (distance, instance, face); normals are geometric, unit and ray-facing,
//! including mirrored transforms. Face IDs come from triangle-local IDs and
//! the body's STEP bijection; edge/vertex fields are absent on surface hits.
//! Select Other defaults at the caller to
//! `ViewportParams::BASELINE.select_other_max_depth` (8); explicit K=0
//! returns nothing. `pick_surface` is the K=1 convenience.
//! Snaps use the baseline radii (Mouse 6, Touch 12, vertices +2), hierarchical projected
//! bounds culling, screen distance then depth then instance/primitive ordering.
//! Bounds include positions, edge endpoints and vertex anchors, cached per body
//! per generation. Instance bounds and every ray/segment test use the exploded
//! world transform (`SceneStore::exploded_world`), so picks follow what an
//! exploded scene draws; at `amount = 0` those matrices are the originals. Edges are clipped to the visible interval against all section
//! planes (unless exempt) and both camera depth planes before minimizing screen
//! distance, then perspective-correctly interpolated. View depth from the eye
//! along camera forward must lie in the inclusive `[near, far]` interval for
//! every surface, snap and occlusion sample; see [`within_depth_interval`].
//! Occlusion uses the nearest unclipped surface along the snapped point's ray:
//! it may be nearer by at most `2 * world_units_per_pixel + 1e-6 * abs(ray_t)`.
//! Vertex anchors are strictly clip/depth-tested; edge points are visible by
//! construction within the clipped interval, without strictly re-testing
//! rounded boundary coordinates. Snap depth is
//! measured from the pixel ray origin through that point, not the cursor ray;
//! the normal is that of the occlusion surface, or zero if no surface exists.
//! Edge IDs index edge groups; vertex IDs index vertex anchors.
//! Invalid cursors return no results. No GPU, unsafe code or external BVH crate.

mod bvh;
mod edge;
mod query;
pub use bvh::{RefreshOutcome, SceneBvh};
pub use query::within_depth_interval;
