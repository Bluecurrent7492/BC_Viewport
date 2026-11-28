// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

@fragment fn fs_main(v: OitVarying, @builtin(front_facing) front: bool) {
    oit_clip(v);
    // Exact GreaterEqual, epsilon = 0. This must precede EVERY storage write:
    // hardware late-Z rejection cannot suppress fragment storage side effects.
    let z = textureLoad(opaque_depth, vec2<i32>(v.position.xy), 0);
    if v.position.z < z { discard; }
    let a = clamp(v.alpha, 0.0, 1.0);
    if a <= 0.0 { discard; }
    let n = atomicAdd(&counters.allocated, 1u);
    if n >= size.capacity { atomicAdd(&counters.dropped, 1u); return; }
    let c = studio_shade_srgb(instance_base_srgb(v.rgb), v.normal, front, v.mirrored);
    nodes[n].rgba = pack4x8unorm(vec4(c, a));
    nodes[n].depth = v.position.z;
    let pixel = u32(v.position.y) * size.width + u32(v.position.x);
    let previous = atomicExchange(&heads[pixel], n);
    nodes[n].next = previous;
}
