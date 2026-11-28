// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

// 64-bit unsigned addition using two u32 words. No float sums, no atomics
// and no traversal-order-dependent saturation in the recovered tail.
fn add64(a: vec2<u32>, b: u32) -> vec2<u32> {
    let lo = a.x + b;
    return vec2(lo, a.y + select(0u, 1u, lo < a.x));
}
fn float64(a: vec2<u32>) -> f32 { return f32(a.y) * 4294967296.0 + f32(a.x); }
fn nearer(a: Node, b: Node) -> bool {
    return a.depth > b.depth || (a.depth == b.depth && a.rgba > b.rgba);
}
@fragment fn fs_main(@builtin(position) p: vec4<f32>,
                    @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    var best: array<Node, 8>;
    var count = 0u;
    var sums: array<vec2<u32>, 5>;
    var tail_opaque = false;
    var cursor = atomicLoad(&heads[u32(p.y) * size.width + u32(p.x)]);
    for (var walked = 0u; walked < size.capacity && cursor != 0xffffffffu; walked++) {
        if cursor >= size.capacity { break; }
        var candidate = nodes[cursor];
        cursor = candidate.next;
        if !oit_sample_visible(candidate.depth, vec2<i32>(p.xy), sample) { continue; }
        var at = count;
        for (var i = 0u; i < count; i++) {
            if nearer(candidate, best[i]) { at = i; break; }
        }
        var tail = candidate;
        var has_tail = count == 8u;
        if at < 8u {
            if count == 8u { tail = best[7]; }
            var j = min(count, 7u);
            loop {
                if j <= at { break; }
                best[j] = best[j - 1u]; j--;
            }
            best[at] = candidate;
            count = min(count + 1u, 8u);
        }
        if has_tail {
            let packed = tail.rgba;
            let a = packed >> 24u;
            sums[0] = add64(sums[0], (packed & 255u) * a);
            sums[1] = add64(sums[1], ((packed >> 8u) & 255u) * a);
            sums[2] = add64(sums[2], ((packed >> 16u) & 255u) * a);
            sums[3] = add64(sums[3], a);
            tail_opaque = tail_opaque || a == 255u;
            let tau = u32(round(-log(max(1.0 - f32(a) / 255.0, 1.0 / 255.0)) * OPTICAL_DEPTH_SCALE));
            sums[4] = add64(sums[4], tau);
        }
    }
    var result = vec4(0.0);
    let weight = float64(sums[3]);
    if weight > 0.0 {
        let rgb = vec3(float64(sums[0]), float64(sums[1]), float64(sums[2])) / (255.0 * weight);
        let alpha = select(1.0 - exp(-float64(sums[4]) / OPTICAL_DEPTH_SCALE), 1.0, tail_opaque);
        result = vec4(srgb_to_linear(rgb) * alpha, alpha);
    }
    // Entries are reversed-Z descending; evaluate back-to-front.
    for (var i = count; i > 0u; i--) {
        let c = unpack4x8unorm(best[i-1u].rgba);
        result = vec4(srgb_to_linear(c.rgb) * c.a, c.a) + result * (1.0 - c.a);
    }
    return result;
}
