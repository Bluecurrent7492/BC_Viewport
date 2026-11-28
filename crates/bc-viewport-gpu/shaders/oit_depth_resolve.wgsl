// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

@group(1) @binding(0) var opaque_depth: texture_depth_multisampled_2d;
@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    // Keep every layer visible in ANY opaque sample. Resolve subsequently
    // tests the original per-sample depth before sorting/compositing.
    var farthest = 1.0;
    for (var s = 0; s < 4; s++) {
        farthest = min(farthest, textureLoad(opaque_depth, vec2<i32>(p.xy), s));
    }
    return farthest;
}
