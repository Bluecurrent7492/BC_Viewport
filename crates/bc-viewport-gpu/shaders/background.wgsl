// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let size = background.viewport_size.xy;
    let t = clamp(length((p.xy - vec2(0.5, 0.18) * size)
                        / (vec2(1.2, 0.9) * size)) / 0.78, 0.0, 1.0);
    let c_srgb = mix(background.vp_top.rgb, background.vp_bot.rgb, t);
    return vec4(srgb_to_linear(c_srgb), 1.0);
}
