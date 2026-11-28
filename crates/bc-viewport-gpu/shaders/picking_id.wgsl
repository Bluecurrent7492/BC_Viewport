// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(2) local_face_id: u32,
    @location(3) model0: vec4<f32>,
    @location(4) model1: vec4<f32>,
    @location(5) model2: vec4<f32>,
    @location(6) model3: vec4<f32>,
    @location(14) instance_id: u32,
}
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) @interpolate(flat) instance_id: u32,
    @location(2) @interpolate(flat) local_face_id: u32,
}
@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    let world = mat4x4(v.model0, v.model1, v.model2, v.model3) * vec4(v.position, 1.0);
    var out: VertexOutput;
    out.position = camera.view_proj * world;
    out.world_pos = world.xyz;
    out.instance_id = v.instance_id;
    out.local_face_id = v.local_face_id;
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
@fragment
fn fs_main(v: VertexOutput) -> @location(0) vec4<u32> {
    clip_world(v.world_pos);
    // Architecture extension: channel B carries depth bits instead of zero,
    // avoiding a separate depth texture readback for world reconstruction.
    return vec4(v.instance_id, v.local_face_id, bitcast<u32>(v.position.z), 0u);
}
