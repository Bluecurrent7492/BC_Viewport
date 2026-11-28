// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct Accumulation { @location(0) accum: vec4<f32>, @location(1) reveal: vec4<f32> }
@fragment fn fs_main(v: OitVarying, @builtin(front_facing) front: bool) -> Accumulation {
    oit_clip(v);
    let a = clamp(v.alpha, 0.0, 1.0);
    let c = srgb_to_linear(studio_shade_srgb(instance_base_srgb(v.rgb), v.normal, front, v.mirrored));
    // McGuire & Bavoil (JCGT 2013), practical weight from McGuire 2015:
    // clamp((min(1,10a)+.01)^3 * 1e8 * (1-.9z)^3, .01, 3000).
    // Reverse z for Reversed-Z. Upper cap 300 (instead of 3000) provides
    // f16 accumulation headroom for CAD stacks; common scaling cancels.
    // https://casual-effects.blogspot.com/2015/03/implemented-weighted-blended-order.html
    let w = clamp(pow(min(1.0, a * 10.0) + 0.01, 3.0) * 1e8
                  * pow(0.1 + 0.9 * v.position.z, 3.0), 0.01, 300.0);
    var o: Accumulation;
    o.accum = vec4(c * a, a) * w;
    o.reveal = vec4(a);
    return o;
}
