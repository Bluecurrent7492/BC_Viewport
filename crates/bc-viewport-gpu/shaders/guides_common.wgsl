// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct HudProjectionBuffer {
    view_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    grid: vec4<f32>,
    centre: vec4<f32>,
    grid_color: vec4<f32>,
}
struct HudVertex {
    position: vec4<f32>,
    color: vec4<f32>,
    local: vec4<f32>,
    highlight: vec4<f32>,
}
@group(1) @binding(0) var<uniform> hud: HudProjectionBuffer;
@group(1) @binding(1) var<storage,read> hud_vertices: array<HudVertex>;
