// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

// Endpoint pairs occupy two vec4 values, avoiding host/storage vec3 padding.
@group(1) @binding(0) var<storage, read> endpoints: array<vec4<f32>>;
struct EdgeSettings {
    width_px: f32,
    bias: f32,
    pull_k: f32,
    ortho_height: f32,
}
@group(2) @binding(0) var<uniform> edge: EdgeSettings;
struct EdgeInput {
    @location(3) model0: vec4<f32>,
    @location(4) model1: vec4<f32>,
    @location(5) model2: vec4<f32>,
    @location(6) model3: vec4<f32>,
    @location(11) flags: u32,
    @location(13) alpha: f32,
}
struct EdgeOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) @interpolate(linear) distance_px: f32,
    @location(2) @interpolate(flat) flags: u32,
    @location(3) @interpolate(flat) alpha: f32,
}
@vertex
fn vs_main(v: EdgeInput, @builtin(vertex_index) index: u32) -> EdgeOutput {
    let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[index % 6u];
    return edge_vertex(v, (index / 6u) * 4u + corner);
}
@vertex
fn vs_indexed(v: EdgeInput, @builtin(vertex_index) index: u32) -> EdgeOutput {
    return edge_vertex(v, index);
}
fn edge_vertex(v: EdgeInput, index: u32) -> EdgeOutput {
    let model = mat4x4(v.model0, v.model1, v.model2, v.model3);
    let segment = index / 4u;
    var a = model * endpoints[2u * segment];
    var b = model * endpoints[2u * segment + 1u];
    // Family B: perspective pulls along each view ray by k*eye distance,
    // preserving its projected xy; ortho pulls +back by k*visible height.
    // Original a/b remain unshifted for section-plane world clipping.
    var pull_a = camera.back_world.xyz * edge.pull_k * edge.ortho_height;
    var pull_b = pull_a;
    if camera.proj[3][3] == 0.0 {
        pull_a = (camera.eye_world.xyz - a.xyz) * edge.pull_k;
        pull_b = (camera.eye_world.xyz - b.xyz) * edge.pull_k;
    }
    var ca = camera.view_proj * vec4(a.xyz + pull_a, a.w);
    var cb = camera.view_proj * vec4(b.xyz + pull_b, b.w);
    // Homogeneous near clipping (Reversed-Z near is z=w), then positive w.
    // Interpolate world endpoints too, so section clipping remains identical.
    var rejected = false;
    for (var plane = 0u; plane < 2u; plane += 1u) {
        var da = ca.w - ca.z;
        var db = cb.w - cb.z;
        if plane == 1u { da = ca.w - 1e-6; db = cb.w - 1e-6; }
        if da < 0.0 && db < 0.0 { rejected = true; }
        if (da < 0.0) != (db < 0.0) {
            let t = da / (da - db);
            let c = mix(ca, cb, t);
            let p = mix(a, b, t);
            if da < 0.0 { ca = c; a = p; } else { cb = c; b = p; }
        }
    }
    var out: EdgeOutput;
    out.flags = v.flags;
    out.alpha = v.alpha;
    if rejected {
        out.position = vec4(2.0, 2.0, 0.0, 1.0);
        out.world_pos = vec3(0.0);
        out.distance_px = 0.0;
        return out;
    }
    let size = background.viewport_size.xy;
    let delta = (cb.xy / max(cb.w, 1e-6) - ca.xy / max(ca.w, 1e-6)) * size * 0.5;
    let perpendicular = vec2(-delta.y, delta.x) / max(length(delta), 1e-6);
    let corner = array<vec2<f32>, 4>(
        vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(0.0, 1.0),
        vec2(1.0, 1.0))[index % 4u];
    let radius = edge.width_px * 0.5 + 1.0;
    var p = mix(ca, cb, corner.x);
    p = vec4(p.xy + perpendicular * corner.y * radius * 2.0 / size * p.w,
             p.z + edge.bias * p.w, p.w);
    out.position = p;
    out.world_pos = mix(a.xyz, b.xyz, corner.x);
    out.distance_px = corner.y * radius;
    return out;
}
fn clip_world(world_pos: vec3<f32>) {
    for (var i = 0u; i < min(clip.active_count, 3u); i += 1u) {
        if dot(clip.planes[i].xyz, world_pos) + clip.planes[i].w > 0.0 { discard; }
    }
}
@fragment
fn fs_main(v: EdgeOutput) -> @location(0) vec4<f32> {
    if (v.flags & 4u) == 0u { clip_world(v.world_pos); }
    let coverage = clamp(edge.width_px * 0.5 + 1.0 - abs(v.distance_px), 0.0, 1.0);
    let color = select(material.edge_color, material.wire_color, material.display_mode == 2u);
    if (v.flags & 2u) != 0u {
        let alpha = material.ghost_wire_color.a * coverage;
        return vec4(srgb_to_linear(linear_to_srgb(material.ghost_wire_color.rgb)) * alpha, alpha);
    }
    let opacity = select(color.a, max(TRANSPARENT_EDGE_ALPHA_MIN, v.alpha), v.alpha < 1.0);
    // Material is linear; reconstruct display colour then decode exactly once.
    return vec4(srgb_to_linear(linear_to_srgb(color.rgb)),
        coverage * opacity);
}

@fragment
fn fs_depth(v: EdgeOutput) -> @location(0) vec4<f32> {
    if (v.flags & 4u) == 0u { clip_world(v.world_pos); }
    let coverage = clamp(edge.width_px * 0.5 + 1.0 - abs(v.distance_px), 0.0, 1.0);
    if coverage < EDGE_DEPTH_CORE_COVERAGE { discard; }
    // The pipeline disables all colour writes; only the solid core writes depth.
    return vec4(0.0);
}
