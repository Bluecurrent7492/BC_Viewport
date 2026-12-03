// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) local_face_id: u32,
    @location(3) model0: vec4<f32>,
    @location(4) model1: vec4<f32>,
    @location(5) model2: vec4<f32>,
    @location(6) model3: vec4<f32>,
    @location(7) normal0: vec3<f32>,
    @location(8) normal1: vec3<f32>,
    @location(9) normal2: vec3<f32>,
    @location(10) step_rgb: vec3<f32>,
    @location(11) flags: u32,
    @location(12) mirrored: u32,
}
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) local_face_id: u32,
    @location(3) @interpolate(flat) step_rgb: vec3<f32>,
    @location(4) @interpolate(flat) flags: u32,
    @location(5) @interpolate(flat) mirrored: u32,
}
@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    let model = mat4x4(v.model0, v.model1, v.model2, v.model3);
    let world = model * vec4(v.position, 1.0);
    var out: VertexOutput;
    out.position = camera.view_proj * world;
    out.world_pos = world.xyz;
    out.normal = mat3x3(v.normal0, v.normal1, v.normal2) * v.normal;
    out.local_face_id = v.local_face_id;
    out.step_rgb = v.step_rgb;
    out.flags = v.flags;
    out.mirrored = v.mirrored;
    return out;
}

fn clip_world(world_pos: vec3<f32>) {
    if clip.active_count == 0u { return; }
    for (var i = 0u; i < min(clip.active_count, 3u); i += 1u) {
        if dot(clip.planes[i].xyz, world_pos) + clip.planes[i].w > 0.0 {
            discard;
        }
    }
}

fn shade_opaque(v: VertexOutput, front_facing: bool) -> vec4<f32> {
    let c_srgb = studio_shade_srgb(instance_base_srgb(v.step_rgb), v.normal, front_facing, v.mirrored);
    return vec4(srgb_to_linear(c_srgb), 1.0);
}

@fragment
fn fs_main(v: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    clip_world(v.world_pos);
    return shade_opaque(v, front_facing);
}

@fragment
fn fs_main_unclipped(v: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return shade_opaque(v, front_facing);
}

@fragment
fn fs_ghost(v: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    if (v.flags & 4u) == 0u { clip_world(v.world_pos); }
    let c_srgb = studio_shade_srgb(instance_base_srgb(v.step_rgb), v.normal, front_facing, v.mirrored);
    let alpha = material.ghost_surface_alpha;
    return vec4(srgb_to_linear(c_srgb) * alpha, alpha);
}
