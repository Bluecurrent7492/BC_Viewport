// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

@group(1) @binding(0) var accum_texture: texture_2d<f32>;
@group(1) @binding(1) var reveal_texture: texture_2d<f32>;
@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let accum = textureLoad(accum_texture, vec2<i32>(p.xy), 0);
    let alpha = 1.0 - textureLoad(reveal_texture, vec2<i32>(p.xy), 0).r;
    return vec4(accum.rgb / max(accum.a, 1e-5) * alpha, alpha);
}
