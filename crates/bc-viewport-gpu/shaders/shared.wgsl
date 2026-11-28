// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    eye_world: vec4<f32>,
    right_world: vec4<f32>,
    up_world: vec4<f32>,
    back_world: vec4<f32>,
    viewport_params: vec4<f32>,
}
struct MaterialThemeUniform {
    default_light_gray: vec4<f32>,
    edge_color: vec4<f32>,
    wire_color: vec4<f32>,
    sel_color: vec4<f32>,
    ghost_wire_color: vec4<f32>,
    ghost_surface_alpha: f32,
    use_step_color: u32,
    display_mode: u32,
    theme_kind: u32,
}
struct ClipPlaneUniform {
    planes: array<vec4<f32>, 3>,
    active_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
struct RevisionBlendUniform {
    old_alpha: f32,
    new_alpha: f32,
    dim_unchanged: u32,
    overlay_mode: u32,
}
struct BackgroundUniform {
    vp_top: vec4<f32>,
    vp_bot: vec4<f32>,
    viewport_size: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> material: MaterialThemeUniform;
@group(0) @binding(2) var<uniform> clip: ClipPlaneUniform;
@group(0) @binding(3) var<uniform> revision: RevisionBlendUniform;
@group(0) @binding(4) var<uniform> background: BackgroundUniform;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((max(c, vec3(0.0)) + 0.055) / 1.055, vec3(2.4)),
                  c / 12.92, c <= vec3(0.04045));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055,
                  12.92 * c, c <= vec3(0.0031308));
}

// Display-space base colour of an instance: CAD light gray (default) or the
// body's STEP colour when `use_step_color` is on. `step_rgb` is linear.
fn instance_base_srgb(step_rgb: vec3<f32>) -> vec3<f32> {
    return linear_to_srgb(select(material.default_light_gray.rgb, step_rgb,
                                 material.use_step_color != 0u));
}

// reference UI three-point studio lighting (prototype `PM_` fragment shader), evaluated
// in sRGB display space. `base_srgb` is the display-space material colour; the
// result is a display-space colour (callers decode it once with srgb_to_linear).
// Every pipeline that shades surfaces (opaque, ghost, OIT) must use this function.
fn studio_shade_srgb(base_srgb: vec3<f32>, world_normal: vec3<f32>,
                    front_facing: bool, mirrored: u32) -> vec3<f32> {
    var n = normalize(world_normal);
    var bf = 1.0;
    if !(front_facing != (mirrored != 0u)) {
        n = -n;
        bf = 0.74;
    }
    let nv = vec3(dot(camera.right_world.xyz, n),
                  dot(camera.up_world.xyz, n),
                  dot(camera.back_world.xyz, n));
    let l1 = normalize(vec3(-0.5, 0.66, 0.58));
    let l2 = normalize(vec3(0.78, 0.05, 0.50));
    let d = 0.30 + 0.52 * max(dot(nv, l1), 0.0)
          + 0.20 * max(dot(nv, l2), 0.0) + 0.10 * (nv.y * 0.5 + 0.5);
    let sp = pow(max(dot(nv, normalize(l1 + vec3(0.0, 0.0, 1.0))), 0.0), 46.0) * 0.20;
    return (base_srgb * d + vec3(sp)) * bf + vec3(pow(1.0 - max(nv.z, 0.0), 3.0) * 0.05);
}
