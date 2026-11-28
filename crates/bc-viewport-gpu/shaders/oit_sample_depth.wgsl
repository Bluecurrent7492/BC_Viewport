// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

@group(1) @binding(5) var original_depth: texture_depth_multisampled_2d;
fn oit_sample_visible(z: f32, pixel: vec2<i32>, sample: u32) -> bool {
    return z >= textureLoad(original_depth, pixel, i32(sample));
}
