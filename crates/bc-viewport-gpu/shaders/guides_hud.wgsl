// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) local: vec4<f32>,
    @location(2) highlight: vec4<f32>,
}
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> Output {
    let v = hud_vertices[i];
    var o: Output;
    o.position = v.position;
    o.color = v.color;
    o.local = v.local;
    o.highlight = v.highlight;
    return o;
}
@fragment fn fs_main(i: Output) -> @location(0) vec4<f32> {
    var coverage = 1.0;
    var rgb = i.color.rgb;
    if i.local.z > 0.5 {
        let d = length(i.local.xy);
        coverage = 1.0 - smoothstep(1.0-fwidth(d), 1.0, d);
        if i.local.z > 3.5 {
            coverage = coverage * smoothstep(i.local.w-fwidth(d),i.local.w,d);
        } else if i.local.z > 2.5 {
            coverage = coverage * (1.0-d)*(1.0-d);
        } else if i.local.z > 1.5 {
            let centre = PIN_HIGHLIGHT_CENTRE * 2.0 - 1.0;
            let radius = length(vec2(1.0)-centre) * PIN_HIGHLIGHT_STOP;
            let t = clamp(length(i.local.xy-centre)/radius,0.0,1.0);
            rgb = srgb_to_linear(mix(linear_to_srgb(i.highlight.rgb),linear_to_srgb(rgb),t));
        }
    }
    let a = i.color.a * coverage;
    return vec4(rgb*a,a);
}
