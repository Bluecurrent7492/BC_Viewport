// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::{
    SceneBvh,
    bvh::Bounds,
    query::{clipped, within_depth_interval},
};
use crate::{
    camera::{CameraCore, ViewportRect},
    scene::SceneStore,
};
use bc_viewport_types::{
    ClipPlaneUniform, InstanceId, LocalEdgeId, LocalVertexId, PickHit, PickInputKind,
    ProjectionMode, RenderFlags,
};
use glam::{DVec2, DVec3};

// Intersect a segment parameter interval with one linear half-space f(t)<=0.
fn restrict(interval: &mut [f64; 2], start: f64, end: f64) -> bool {
    if start > 0.0 && end > 0.0 {
        return false;
    }
    if start > 0.0 {
        interval[0] = interval[0].max(start / (start - end));
    } else if end > 0.0 {
        interval[1] = interval[1].min(start / (start - end));
    }
    interval[0] <= interval[1]
}

fn visible_segment(
    scene: &SceneStore,
    id: InstanceId,
    a: DVec3,
    b: DVec3,
    camera: &CameraCore,
    clip: &ClipPlaneUniform,
) -> Option<(DVec3, DVec3)> {
    let mut interval = [0.0, 1.0];
    let (near, far) = camera.clip_range();
    let da = (a - camera.eye()).dot(camera.basis().forward());
    let db = (b - camera.eye()).dot(camera.basis().forward());
    if !restrict(&mut interval, near - da, near - db)
        || !restrict(&mut interval, da - far, db - far)
    {
        return None;
    }
    if !scene
        .visibility()
        .flag(id)
        .is_some_and(|f| f.contains(RenderFlags::SECTION_EXCLUDE))
    {
        for plane in clip.planes.iter().take(clip.active_count.min(3) as usize) {
            let normal = DVec3::new(plane[0] as f64, plane[1] as f64, plane[2] as f64);
            if !restrict(
                &mut interval,
                normal.dot(a) + plane[3] as f64,
                normal.dot(b) + plane[3] as f64,
            ) {
                return None;
            }
        }
    }
    Some((a.lerp(b, interval[0]), a.lerp(b, interval[1])))
}

fn screen_bounds(
    b: Bounds,
    x: f64,
    y: f64,
    r: f64,
    camera: &CameraCore,
    viewport: ViewportRect,
) -> bool {
    let points = b
        .corners()
        .map(|p| camera.project_world_to_screen(p, viewport));
    // A box straddling the eye has an unbounded projected footprint.
    if points.iter().any(Option::is_none) {
        return true;
    }
    let mut lo = DVec2::splat(f64::INFINITY);
    let mut hi = -lo;
    for p in points.into_iter().flatten() {
        lo = lo.min(p.truncate());
        hi = hi.max(p.truncate());
    }
    x >= lo.x - r && x <= hi.x + r && y >= lo.y - r && y <= hi.y + r
}
impl SceneBvh {
    #[allow(clippy::too_many_arguments)]
    pub fn pick_edge(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        input_kind: PickInputKind,
        viewport: ViewportRect,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<PickHit> {
        self.snap(scene, x, y, input_kind, viewport, camera, clip, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn pick_vertex(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        input_kind: PickInputKind,
        viewport: ViewportRect,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<PickHit> {
        self.snap(scene, x, y, input_kind, viewport, camera, clip, true)
    }
    /// Edges lie on surfaces. A snapped point is visible when the nearest
    /// unclipped surface is no nearer than t - (2 world-units-per-pixel at
    /// that depth + 1e-6 |t|). Missing surfaces yield a zero normal.
    #[allow(clippy::too_many_arguments)]
    fn snap(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        input: PickInputKind,
        viewport: ViewportRect,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
        vertex: bool,
    ) -> Option<PickHit> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let radius = f64::from(input.radius_px(vertex));
        let cursor = DVec2::new(x, y);
        let mut best: Option<(f64, u32, PickHit)> = None;
        self.instances.visit(
            |b| screen_bounds(b, x, y, radius, camera, viewport),
            |index| {
                let Some(record) = scene.instances().get(index) else {
                    return;
                };
                let Some(body) = scene.body(record.body_def_id) else {
                    return;
                };
                let world = scene
                    .exploded_world(record.instance_id)
                    .unwrap_or(record.world)
                    .as_dmat4();
                let mut consider = |point: DVec3, id: u32| {
                    // Edges already lie in the clipped parameter interval.
                    // Re-testing reconstructed endpoints can reject a boundary
                    // point solely because interpolation rounded outward.
                    if vertex
                        && (!within_depth_interval(camera, point)
                            || clipped(scene, record.instance_id, point, clip))
                    {
                        return;
                    }
                    let Some(pixel) = camera.project_world_to_screen(point, viewport) else {
                        return;
                    };
                    let distance = pixel.truncate().distance(cursor);
                    if distance > radius {
                        return;
                    }
                    let ray = camera.screen_ray(pixel.x, pixel.y, viewport);
                    let t = (point - ray.origin).dot(ray.dir);
                    if t < 0.0 || !t.is_finite() {
                        return;
                    }
                    let depth = (point - camera.eye()).dot(camera.basis().forward());
                    let upp = camera.ortho_height() / viewport.height()
                        * if camera.projection() == ProjectionMode::Perspective {
                            depth / camera.persp_distance()
                        } else {
                            1.0
                        };
                    let surface = self.ray_hits(scene, ray, camera, clip).into_iter().next();
                    if surface.is_some_and(|s| s.ray_t < t - (2.0 * upp + 1e-6 * t.abs())) {
                        return;
                    }
                    let hit = PickHit {
                        instance_id: record.instance_id,
                        local_face_id: None,
                        step_face_id: None,
                        local_edge_id: (!vertex).then_some(LocalEdgeId(id)),
                        local_vertex_id: vertex.then_some(LocalVertexId(id)),
                        world_point: point.to_array(),
                        world_normal: surface.map_or([0.0; 3], |s| s.world_normal),
                        ray_t: t,
                    };
                    let better = best.as_ref().is_none_or(|(d, i, h)| {
                        distance
                            .total_cmp(d)
                            .then(t.total_cmp(&h.ray_t))
                            .then(record.instance_id.cmp(&h.instance_id))
                            .then(id.cmp(i))
                            .is_lt()
                    });
                    if better {
                        best = Some((distance, id, hit));
                    }
                };
                if vertex {
                    for (id, v) in body.vertex_anchors().iter().enumerate() {
                        consider(
                            world.transform_point3(DVec3::from_array(v.position.map(f64::from))),
                            id as u32,
                        );
                    }
                } else {
                    for (id, group) in body.edge_groups().iter().enumerate() {
                        for segment in &body.edge_segments()
                            [group.seg_start as usize..(group.seg_start + group.seg_count) as usize]
                        {
                            let a = world
                                .transform_point3(DVec3::from_array(segment[0].map(f64::from)));
                            let b = world
                                .transform_point3(DVec3::from_array(segment[1].map(f64::from)));
                            let Some((a, b)) =
                                visible_segment(scene, record.instance_id, a, b, camera, clip)
                            else {
                                continue;
                            };
                            let (Some(pa), Some(pb)) = (
                                camera.project_world_to_screen(a, viewport),
                                camera.project_world_to_screen(b, viewport),
                            ) else {
                                continue;
                            };
                            let delta = pb.truncate() - pa.truncate();
                            let s = if delta.length_squared() == 0.0 {
                                0.0
                            } else {
                                ((cursor - pa.truncate()).dot(delta) / delta.length_squared())
                                    .clamp(0.0, 1.0)
                            };
                            let q = if camera.projection() == ProjectionMode::Perspective {
                                let wa = (a - camera.eye()).dot(camera.basis().forward());
                                let wb = (b - camera.eye()).dot(camera.basis().forward());
                                s * wa / ((1.0 - s) * wb + s * wa)
                            } else {
                                s
                            };
                            consider(a.lerp(b, q), id as u32);
                        }
                    }
                }
            },
        );
        best.map(|(_, _, h)| h)
    }
}
