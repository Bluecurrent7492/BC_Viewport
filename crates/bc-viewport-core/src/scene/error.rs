// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Scene validation errors (std-only).

use bc_viewport_types::{BodyDefId, ExplodeError};
use core::fmt;

/// A single body-mesh invariant violation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshDefect {
    Empty,
    TooLarge {
        what: &'static str,
    },
    LengthMismatch {
        what: &'static str,
        expected: u64,
        found: u64,
    },
    IndexOutOfRange {
        what: &'static str,
        index: u64,
        bound: u64,
    },
    NonFinite {
        what: &'static str,
        index: u64,
    },
    ZeroNormal {
        vertex: u64,
    },
    ColorOutOfRange,
    InvalidStepId {
        what: &'static str,
        index: u64,
    },
    DuplicateStepId {
        what: &'static str,
        id: u64,
    },
    /// A local face index with no triangle breaks the face-id bijection.
    OrphanFace {
        face: u64,
    },
    EdgeCsr {
        group: u64,
    },
    EmptyEdgeGroup {
        group: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneError {
    Mesh {
        body: BodyDefId,
        defect: MeshDefect,
    },
    BodyPool {
        body: u64,
        reason: &'static str,
    },
    DuplicateStepId {
        what: &'static str,
        id: u64,
    },
    Tree {
        node: u64,
        reason: &'static str,
    },
    Instance {
        instance: u64,
        reason: &'static str,
    },
    Audit {
        reason: &'static str,
    },
    Ebom {
        reason: &'static str,
    },
    Inconsistent {
        reason: &'static str,
    },
    /// `ExplodeSpec::amount` was NaN or infinite (see [`ExplodeError`]).
    Explode(ExplodeError),
    GenerationExhausted,
}

impl fmt::Display for MeshDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mesh { body, defect } => write!(f, "body {}: {defect}", body.0),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for SceneError {}
