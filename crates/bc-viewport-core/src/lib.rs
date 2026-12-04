// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! BC Viewport core (`scene`, `codec`). Zero GPU: depends only on
//! `bc-viewport-types` and `glam`.

pub mod camera;
pub mod codec;
pub mod cull;
pub mod explode;
pub mod guides;
pub mod input;
pub mod picking;
pub mod scene;
