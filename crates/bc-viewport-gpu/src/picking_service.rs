// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Integrated logical-pixel picking. Synchronize uploaded scene styles before
//! `sync`, and synchronize again after scene, camera, clip or extent changes.
//! Stale queries return no hit (pivot updates return an error).
//! GPU samples decide identity; pixel-centre f64 intersections restricted to
//! that instance and face refine geometry without changing the chosen IDs.
//!
//! Coordinates are logical pixels with a top-left origin.
//! The extent is the logical viewport: any caller-supplied `ViewportRect`
//! must have exactly the same width/height. Cameras do not own a viewport;
//! `sync` uses this extent, while `sync_with_viewport` validates an external one.
//! Part/Face and hover sample `(floor(x), floor(y))` at pixel centre `+0.5`.
//! Select Other, edge and vertex queries use the exact cursor `(x, y)`; their
//! results can legitimately differ at non-centre cursors by that subpixel offset.
//! Surface hits carry face/STEP IDs and exact geometric, ray-facing normals
//! (missing usable ray hits use depth/nearest-surviving-triangle-portion fallback
//! geometry). Edge and
//! vertex snaps carry only their respective primitive ID; their normal is the
//! occluder-test surface triangle normal, or zero when there is no such surface.
//! A failed upload/viewport preflight preserves the previous snapshot.
//! Picking uses ONE DRAW PER ELIGIBLE INSTANCE sorted by
//! `(body_def_id, instance_id)`, not by routing-dependent packed batches. This
//! makes coincident-depth identity stable across alpha routing at the cost of
//! more draw submissions during `sync` for many-instance scenes.
//! `render_count` counts successful render+readback publications, not GPU
//! submissions that fail before publication.
//! `refine_fallbacks()` counts successful surface queries using stored-depth
//! geometry because no exact intersection survived depth/section clipping.
//! `refine_rejections()` counts attempted fallbacks returning `None` because the
//! unprojected point was outside the depth interval or no selected-face triangle
//! portion survived depth/section clipping. Background and stale queries count
//! toward neither counter; both counters accumulate across sync and resize.

use crate::picking::normalized_clip;
use crate::{GpuBackendAdapter, GpuError, GpuPicker, GpuSceneBuffers};
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    picking::{RefreshOutcome, SceneBvh, within_depth_interval},
    scene::SceneStore,
};
use bc_viewport_types::{
    ClipPlaneUniform, HoverSurfaceQuery, PickHit, PickInputKind, PickRevision, RenderFlags,
    SceneGeneration, SelectionFilter, ViewportParams,
};
use glam::{DMat4, DVec3, DVec4};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
#[path = "picking_service_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncOutcome {
    pub mesh_bvhs_rebuilt: bool,
    pub instance_bvh_rebuilt: bool,
    pub gpu_pass_rebuilt: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PivotUpdate {
    Updated([f64; 3]),
    KeptLocked,
    KeptNoHit,
}

#[derive(PartialEq)]
struct StateKey {
    store_uid: u64,
    generation: SceneGeneration,
    revision: PickRevision,
    matrix: [f64; 16],
    clip: Vec<u8>,
}

impl StateKey {
    fn new(
        scene: &SceneStore,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
        vp: ViewportRect,
    ) -> Self {
        Self {
            store_uid: scene.uid(),
            generation: scene.generation(),
            revision: scene.pick_revision(),
            matrix: camera.view_proj_f64(vp).to_cols_array(),
            clip: bytemuck::bytes_of(&normalized_clip(clip)).to_vec(),
        }
    }
}

pub struct PickingService {
    bvh: Option<SceneBvh>,
    gpu: GpuPicker,
    viewport: ViewportRect,
    state: Option<StateKey>,
    refine_fallbacks: AtomicU64,
    refine_rejections: AtomicU64,
}

impl PickingService {
    pub fn new(backend: &GpuBackendAdapter, width: u32, height: u32) -> Result<Self, GpuError> {
        Ok(Self {
            gpu: GpuPicker::new(backend, width, height)?,
            bvh: None,
            viewport: ViewportRect::try_new(width as f64, height as f64)
                .map_err(|e| GpuError(e.to_string()))?,
            state: None,
            refine_fallbacks: AtomicU64::new(0),
            refine_rejections: AtomicU64::new(0),
        })
    }

    pub fn resize(
        &mut self,
        backend: &GpuBackendAdapter,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        self.gpu.resize(backend, width, height)?;
        if self.viewport.width() != width as f64 || self.viewport.height() != height as f64 {
            self.viewport = ViewportRect::try_new(width as f64, height as f64)
                .map_err(|e| GpuError(e.to_string()))?;
            self.state = None;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn sync(
        &mut self,
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        gpu_scene: &GpuSceneBuffers,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Result<SyncOutcome, GpuError> {
        pollster::block_on(self.sync_async(backend, scene, gpu_scene, camera, clip))
    }

    pub async fn sync_async(
        &mut self,
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        gpu_scene: &GpuSceneBuffers,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Result<SyncOutcome, GpuError> {
        // Reject stale uploads before mutating either CPU level or state.
        let gpu_pass_rebuilt = self
            .gpu
            .ensure_current_async(backend, gpu_scene, scene, camera, clip)
            .await?;
        let refreshed = if let Some(bvh) = &mut self.bvh {
            bvh.refresh(scene)
        } else {
            self.bvh = Some(SceneBvh::build(scene));
            RefreshOutcome {
                mesh_bvhs_rebuilt: true,
                instance_bvh_rebuilt: true,
            }
        };
        self.state = Some(StateKey::new(scene, camera, clip, self.viewport));
        Ok(SyncOutcome {
            mesh_bvhs_rebuilt: refreshed.mesh_bvhs_rebuilt,
            instance_bvh_rebuilt: refreshed.instance_bvh_rebuilt,
            gpu_pass_rebuilt,
        })
    }

    /// Successful render+readback publications, excluding failed submissions.
    pub fn render_count(&self) -> u64 {
        self.gpu.render_count()
    }

    /// Checked entrypoint for callers that already have a logical viewport.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_viewport(
        &mut self,
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        gpu_scene: &GpuSceneBuffers,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
        viewport: ViewportRect,
    ) -> Result<SyncOutcome, GpuError> {
        pollster::block_on(
            self.sync_with_viewport_async(backend, scene, gpu_scene, camera, clip, viewport),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sync_with_viewport_async(
        &mut self,
        backend: &GpuBackendAdapter,
        scene: &SceneStore,
        gpu_scene: &GpuSceneBuffers,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
        viewport: ViewportRect,
    ) -> Result<SyncOutcome, GpuError> {
        if viewport.width() != self.viewport.width() || viewport.height() != self.viewport.height()
        {
            return Err(GpuError(
                "Picking viewport differs from logical extent".into(),
            ));
        }
        self.sync_async(backend, scene, gpu_scene, camera, clip)
            .await
    }

    /// Successful raster-depth fallbacks when no face intersection survives
    /// depth and section clipping. Sync/resize retain this cumulative count.
    pub fn refine_fallbacks(&self) -> u64 {
        self.refine_fallbacks.load(Ordering::Relaxed)
    }

    /// Fallback attempts rejected for an out-of-range unprojected point or no
    /// surviving depth/section-clipped face portion. Sync/resize retain the count.
    pub fn refine_rejections(&self) -> u64 {
        self.refine_rejections.load(Ordering::Relaxed)
    }

    fn current(&self, scene: &SceneStore, camera: &CameraCore, clip: &ClipPlaneUniform) -> bool {
        self.state.as_ref().is_some_and(|s| {
            s.store_uid == scene.uid()
                && s.generation == scene.generation()
                && s.revision == scene.pick_revision()
                && s.matrix == camera.view_proj_f64(self.viewport).to_cols_array()
                && s.clip == bytemuck::bytes_of(&normalized_clip(clip))
        })
    }

    fn in_bounds(&self, x: f64, y: f64) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= 0.0
            && y >= 0.0
            && x < self.viewport.width()
            && y < self.viewport.height()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pick(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        filter: SelectionFilter,
        input_kind: PickInputKind,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<PickHit> {
        if !self.current(scene, camera, clip) || !self.in_bounds(x, y) {
            return None;
        }
        match filter {
            SelectionFilter::Part | SelectionFilter::Face => {
                self.surface(scene, x, y, camera, clip)
            }
            SelectionFilter::Edge => {
                self.bvh
                    .as_ref()?
                    .pick_edge(scene, x, y, input_kind, self.viewport, camera, clip)
            }
            SelectionFilter::Vertex => {
                self.bvh
                    .as_ref()?
                    .pick_vertex(scene, x, y, input_kind, self.viewport, camera, clip)
            }
        }
    }

    fn surface(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<PickHit> {
        let sample = self.gpu.query_pixel(x.floor() as u32, y.floor() as u32)?;
        let x = x.floor() + 0.5;
        let y = y.floor() + 0.5;
        let ray = camera.screen_ray(x, y, self.viewport);
        let record = scene.instance(sample.instance_id)?;
        let body = scene.body(record.body_def_id)?;
        let world = scene.exploded_world(record.instance_id)?.as_dmat4();
        let flags = scene.visibility().flag(record.instance_id)?;
        if !flags.contains(RenderFlags::VISIBLE) || flags.contains(RenderFlags::GHOST) {
            return None;
        }
        let inverse = world.inverse();
        let origin = inverse.transform_point3(ray.origin);
        let dir = inverse.transform_vector3(ray.dir);
        let excluded = flags.contains(RenderFlags::SECTION_EXCLUDE);
        let normal_of = |ab: DVec3, ac: DVec3| {
            let mut normal = world
                .transform_vector3(ab)
                .cross(world.transform_vector3(ac))
                .normalize_or_zero();
            if normal.dot(ray.dir) > 0.0 {
                normal = -normal;
            }
            normal
        };
        let mut exact: Option<(f64, DVec3)> = None;
        for (tri, &face) in body.tri_local_face_ids().iter().enumerate() {
            if face != sample.local_face_id.0 {
                continue;
            }
            let ix = &body.indices()[tri * 3..tri * 3 + 3];
            let [a, b, c] = std::array::from_fn(|i| {
                DVec3::from_array(body.positions()[ix[i] as usize].map(f64::from))
            });
            let ab = b - a;
            let ac = c - a;
            let h = dir.cross(ac);
            let det = ab.dot(h);
            if det == 0.0 {
                continue;
            }
            let s = origin - a;
            let u = s.dot(h) / det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(ab);
            let v = dir.dot(q) / det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = ac.dot(q) / det;
            if t < 0.0 || !t.is_finite() {
                continue;
            }
            let point = ray.origin + ray.dir * t;
            if surviving_polygon(
                std::slice::from_ref(&point),
                DMat4::IDENTITY,
                camera,
                clip,
                excluded,
            )
            .is_empty()
            {
                continue;
            }
            // Ascending source order keeps the lowest triangle index on ties.
            if exact.as_ref().is_none_or(|(distance, _)| t < *distance) {
                exact = Some((t, normal_of(ab, ac)));
            }
        }
        let make_hit = |point: DVec3, normal: DVec3, ray_t: f64| PickHit {
            instance_id: sample.instance_id,
            local_face_id: Some(sample.local_face_id),
            step_face_id: scene.step_face_id_of(sample.instance_id, sample.local_face_id),
            local_edge_id: None,
            local_vertex_id: None,
            world_point: point.to_array(),
            world_normal: normal.to_array(),
            ray_t,
        };
        if let Some((t, normal)) = exact {
            return Some(make_hit(ray.origin + ray.dir * t, normal, t));
        }
        let ndc = DVec4::new(
            2.0 * x / self.viewport.width() - 1.0,
            1.0 - 2.0 * y / self.viewport.height(),
            f64::from(sample.depth),
            1.0,
        );
        let homogeneous = camera.view_proj_f64(self.viewport).inverse() * ndc;
        let point = homogeneous.truncate() / homogeneous.w;
        if !within_depth_interval(camera, point) {
            self.refine_rejections.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        debug_assert!(
            within_depth_interval(camera, point),
            "raster depth must unproject inside the rendered interval"
        );
        let local_point = inverse.transform_point3(point);
        let mut best: Option<(f64, DVec3)> = None;
        for (tri, &face) in body.tri_local_face_ids().iter().enumerate() {
            if face != sample.local_face_id.0 {
                continue;
            }
            let ix = &body.indices()[tri * 3..tri * 3 + 3];
            let [a, b, c] = std::array::from_fn(|i| {
                DVec3::from_array(body.positions()[ix[i] as usize].map(f64::from))
            });
            let Some(distance) = surviving_triangle_distance_squared(
                local_point,
                [a, b, c],
                world,
                camera,
                clip,
                excluded,
            ) else {
                continue;
            };
            // Ascending source order keeps the lowest triangle index on ties.
            if best.as_ref().is_none_or(|(d, _)| distance < *d) {
                best = Some((distance, normal_of(b - a, c - a)));
            }
        }
        let Some((_, normal)) = best else {
            self.refine_rejections.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.refine_fallbacks.fetch_add(1, Ordering::Relaxed);
        Some(make_hit(point, normal, point.distance(ray.origin)))
    }

    /// K=8 is the default maximum; K=0 returns no candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn select_other(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        max_k: usize,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Vec<PickHit> {
        if !self.current(scene, camera, clip) || !self.in_bounds(x, y) {
            return Vec::new();
        }
        self.bvh.as_ref().map_or_else(Vec::new, |bvh| {
            bvh.pick_through(
                scene,
                x,
                y,
                max_k.min(ViewportParams::BASELINE.select_other_max_depth as usize),
                self.viewport,
                camera,
                clip,
            )
        })
    }

    pub fn select_other_default(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Vec<PickHit> {
        self.select_other(
            scene,
            x,
            y,
            ViewportParams::BASELINE.select_other_max_depth as usize,
            camera,
            clip,
        )
    }

    pub fn hover_surface_query(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<HoverSurfaceQuery> {
        let hit = self.pick(
            scene,
            x,
            y,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            camera,
            clip,
        )?;
        Some(HoverSurfaceQuery {
            instance_id: hit.instance_id,
            local_face_id: hit.local_face_id?,
            step_face_id: hit.step_face_id?,
            world_point: hit.world_point,
            world_normal: hit.world_normal,
        })
    }

    /// Never invents a pivot. For an unset pivot, callers use
    /// `camera.reset_pivot(DVec3::from_array(scene_center_pivot(scene)))`.
    pub fn update_auto_pivot(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        camera: &mut CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Result<PivotUpdate, GpuError> {
        if !self.current(scene, camera, clip) {
            return Err(GpuError("PickingService is stale; sync first".into()));
        }
        if camera.pivot().is_locked() {
            return Ok(PivotUpdate::KeptLocked);
        }
        let Some(hit) = self.hover_surface_query(scene, x, y, camera, clip) else {
            return Ok(PivotUpdate::KeptNoHit);
        };
        camera
            .set_auto_pivot(DVec3::from_array(hit.world_point))
            .map_err(|e| GpuError(e.to_string()))?;
        Ok(PivotUpdate::Updated(hit.world_point))
    }
}

pub fn scene_center_pivot(scene: &SceneStore) -> [f64; 3] {
    let bounds = scene.world_aabb(scene.revision_view());
    std::array::from_fn(|i| (f64::from(bounds.min[i]) + f64::from(bounds.max[i])) * 0.5)
}

fn surviving_polygon(
    polygon: &[DVec3],
    world: DMat4,
    camera: &CameraCore,
    clip: &ClipPlaneUniform,
    section_excluded: bool,
) -> Vec<DVec3> {
    let eye = camera.eye();
    let forward = camera.basis().forward();
    let (near, far) = camera.clip_range();
    let section_count = if section_excluded {
        0
    } else {
        clip.active_count.min(3) as usize
    };
    let mut polygon = polygon.to_vec();
    if polygon
        .iter()
        .any(|&p| !world.transform_point3(p).is_finite())
    {
        return Vec::new();
    }
    // A singleton polygon is the exact hit's point test. The fallback uses
    // this same routine on a triangle, retaining only its visible portions.
    for plane in 0..2 + section_count {
        let signed_distance = |p| {
            let p = world.transform_point3(p);
            match plane {
                0 => (p - eye).dot(forward) - near,
                1 => far - (p - eye).dot(forward),
                _ => {
                    let section = clip.planes[plane - 2];
                    -(DVec3::new(section[0] as f64, section[1] as f64, section[2] as f64).dot(p)
                        + section[3] as f64)
                }
            }
        };
        let Some(&last) = polygon.last() else {
            return polygon;
        };
        let mut previous = last;
        let mut previous_distance = signed_distance(previous);
        let mut clipped = Vec::new();
        for &current in &polygon {
            let distance = signed_distance(current);
            if (distance >= 0.0) != (previous_distance >= 0.0) {
                clipped.push(
                    previous.lerp(current, previous_distance / (previous_distance - distance)),
                );
            }
            if distance >= 0.0 {
                clipped.push(current);
            }
            previous = current;
            previous_distance = distance;
        }
        polygon = clipped;
    }
    polygon
}

fn surviving_triangle_distance_squared(
    p: DVec3,
    triangle: [DVec3; 3],
    world: DMat4,
    camera: &CameraCore,
    clip: &ClipPlaneUniform,
    section_excluded: bool,
) -> Option<f64> {
    let polygon = surviving_polygon(&triangle, world, camera, clip, section_excluded);
    match polygon.as_slice() {
        [] => None,
        [a] => Some(p.distance_squared(*a)),
        [a, b] => Some(triangle_distance_squared(p, *a, *b, *b)),
        _ => (1..polygon.len() - 1)
            .map(|i| triangle_distance_squared(p, polygon[0], polygon[i], polygon[i + 1]))
            .min_by(f64::total_cmp),
    }
}

fn triangle_distance_squared(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let n2 = n.length_squared();
    if n2 > 0.0 {
        let q = p - n * (p - a).dot(n) / n2;
        let u = (b - q).cross(c - q).dot(n);
        let v = (c - q).cross(a - q).dot(n);
        let w = (a - q).cross(b - q).dot(n);
        if u >= 0.0 && v >= 0.0 && w >= 0.0 {
            return p.distance_squared(q);
        }
    }
    [(a, b), (b, c), (c, a)]
        .into_iter()
        .map(|(a, b)| {
            let edge = b - a;
            let t = if edge.length_squared() == 0.0 {
                0.0
            } else {
                ((p - a).dot(edge) / edge.length_squared()).clamp(0.0, 1.0)
            };
            p.distance_squared(a + t * edge)
        })
        .fold(f64::INFINITY, f64::min)
}
