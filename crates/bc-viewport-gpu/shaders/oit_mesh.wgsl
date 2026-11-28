// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct OitVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) face: u32,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) n0: vec3<f32>,
    @location(8) n1: vec3<f32>,
    @location(9) n2: vec3<f32>,
    @location(10) rgb: vec3<f32>,
    @location(11) flags: u32,
    @location(12) mirrored: u32,
    @location(13) alpha: f32,
}
struct OitVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) rgb: vec3<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) mirrored: u32,
    @location(5) @interpolate(flat) alpha: f32,
}
@vertex fn vs_main(v: OitVertex) -> OitVarying {
    let world = mat4x4(v.m0, v.m1, v.m2, v.m3) * vec4(v.position, 1.0);
    var o: OitVarying;
    o.position = camera.view_proj * world;
    o.world = world.xyz;
    o.normal = mat3x3(v.n0, v.n1, v.n2) * v.normal;
    o.rgb = v.rgb; o.flags = v.flags; o.mirrored = v.mirrored; o.alpha = v.alpha;
    return o;
}
fn oit_clip(v: OitVarying) {
    // SECTION_EXCLUDE is frozen bit 2; branch avoids needing split batches.
    if (v.flags & 4u) == 0u {
        for (var i = 0u; i < min(clip.active_count, 3u); i++) {
            if dot(clip.planes[i], vec4(v.world, 1.0)) > 0.0 { discard; }
        }
    }
}
