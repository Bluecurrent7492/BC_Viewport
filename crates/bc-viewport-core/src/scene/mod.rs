// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Scene state: validated immutable mesh pool, assembly tree,
//! occurrences, import audit, visibility/style table and the scene store.
//!
//! Every constructor here is a validation gate ("parse, don't validate"): the
//! codec and fixtures can only produce scene data through these types.

mod audit;
mod error;
mod explode_table;
mod mesh;
mod store;
mod tree;
mod visibility;

pub use audit::{FailedEntity, FilteredItem, ImportAudit, ImportAuditSummary};
pub use error::{MeshDefect, SceneError};
pub use mesh::{BodyMeshData, BodyMeshDesc, EdgeGroup, VertexAnchor, validate_body_pool};
pub use store::{EbomMeta, RevisionView, SceneDesc, SceneStore};
pub use tree::{InstanceRecord, TreeNode, validate_instances, validate_tree};
pub use visibility::{
    BatchPartition, InstanceBatch, IsolateMode, VisibilityError, VisibilityStyleTable,
};

#[cfg(test)]
pub(crate) mod test_support;
