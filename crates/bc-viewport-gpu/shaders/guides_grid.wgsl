// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) plane: vec2<f32>,
}
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> Output {
    let corners = array<vec2<f32>,6>(vec2(-1.0,-1.0),vec2(1.0,-1.0),
        vec2(1.0,1.0),vec2(-1.0,-1.0),vec2(1.0,1.0),vec2(-1.0,1.0));
    let xy = hud.centre.xy + corners[i]*hud.grid.z;
    var world = vec3(xy,hud.grid.w);
    if hud.viewport.w > 0.5 { world = vec3(xy.x,hud.grid.w,xy.y); }
    var o: Output;
    o.position = hud.view_proj*vec4(world,1.0);
    o.plane = xy;
    return o;
}
fn line_coverage(p: vec2<f32>, spacing: f32) -> f32 {
    let q = p/spacing;
    let d = abs(fract(q+0.5)-0.5)/max(fwidth(q),vec2(GRID_DERIVATIVE_EPS));
    return 1.0-min(min(d.x,d.y),1.0);
}
@fragment fn fs_main(i: Output) -> @location(0) vec4<f32> {
    let minor = line_coverage(i.plane,hud.grid.x)*0.45*hud.grid.y;
    let major = line_coverage(i.plane,hud.grid.x*10.0)*0.9;
    let radial = 1.0-smoothstep(hud.grid.z*0.45,hud.grid.z,distance(i.plane,hud.centre.xy));
    let a = max(minor,major)*radial*hud.grid_color.a;
    return vec4(hud.grid_color.rgb*a,a);
}
