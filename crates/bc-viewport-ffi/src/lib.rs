// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Serialized, blocking C99 facade. See `include/bc_viewport.h` for the full
//! ownership, pointer validity, panic recovery and native-surface contract.
#![allow(clippy::missing_safety_doc)]

mod abi;
mod api;
pub use abi::*;
pub use api::*;
