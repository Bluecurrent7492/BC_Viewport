// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! BC Viewport deterministic synthetic CAD fixtures.
//!
//! Three fixture families, generated without any CAD kernel and without a STEP
//! parser: a two-revision spindle assembly (`SpindleUnit_A`), a 1,200-part
//! stress assembly and a three-layer picking scene. Geometry, assembly trees
//! and colors are ported 1:1 from the reference UI prototype
//! (the reference UI prototype: `MB`/`tri`/`quad`/`edge`/`addLathe`/
//! `addBox`/`addSphere`/`addArcSheet`/`fin`, the `MESH` table, `P(...)` and
//! `TREE`), so every fixture is byte-for-byte reproducible.
//!
//! Every fixture is produced through the `bc-viewport-core` validation gates
//! (`BodyMeshData::try_new`, `SceneStore::load`) and can be encoded into the
//! three `SLART001` artifacts.

#![forbid(unsafe_code)]

pub mod large_scene;
pub mod mesh_builder;
pub mod prototype;
pub mod spindle;
pub mod stress;
pub mod three_layer;

pub use mesh_builder::MeshBuilder;
pub use prototype::{MESH_COUNT, MESH_KEYS};
pub use spindle::{Fixture, spindle_unit_a_dual_revisions, spindle_unit_a_rev_c};
pub use stress::stress_assembly_1200;
pub use three_layer::{
    LayerAnchor, PICK_RAY_DIRECTION, PICK_RAY_ORIGIN, PickAnchors, PickingScene, RayHit, edge_step,
    face_step, ray_hits, three_layer_picking_scene, vertex_step,
};
