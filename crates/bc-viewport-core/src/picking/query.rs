// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::SceneBvh;
use super::bvh::eligible;
use crate::{
    camera::{CameraCore, Ray, ViewportRect},
    scene::SceneStore,
};
use bc_viewport_types::{ClipPlaneUniform, LocalFaceId, PickHit, RenderFlags};
use glam::DVec3;

/// Raster visibility in camera view depth (not distance along a pixel ray).
/// Both boundaries are inclusive: near maps to Reversed-Z depth 1 and far
/// maps to depth 0, matching the raster clip volume `0 <= z_clip <= w_clip`.
/// Non-finite points are outside. Section planes are a separate test.
pub fn within_depth_interval(camera: &CameraCore, point: DVec3) -> bool {
    let depth = (point - camera.eye()).dot(camera.basis().forward());
    let (near, far) = camera.clip_range();
    point.is_finite() && depth.is_finite() && depth >= near && depth <= far
}

pub(crate) fn clipped(
    scene: &SceneStore,
    instance: bc_viewport_types::InstanceId,
    p: DVec3,
    clip: &ClipPlaneUniform,
) -> bool {
    if scene
        .visibility()
        .flag(instance)
        .is_some_and(|f| f.contains(RenderFlags::SECTION_EXCLUDE))
    {
        return false;
    }
    clip.planes
        .iter()
        .take(clip.active_count.min(3) as usize)
        .any(|plane| {
            DVec3::new(plane[0] as f64, plane[1] as f64, plane[2] as f64).dot(p) + plane[3] as f64
                > 0.0
        })
}
pub(crate) fn order(a: &PickHit, b: &PickHit) -> std::cmp::Ordering {
    a.ray_t
        .total_cmp(&b.ray_t)
        .then(a.instance_id.cmp(&b.instance_id))
        .then(a.local_face_id.cmp(&b.local_face_id))
}
impl SceneBvh {
    #[allow(clippy::too_many_arguments)]
    pub fn pick_through(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        max_k: usize,
        viewport: ViewportRect,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Vec<PickHit> {
        if max_k == 0 || !x.is_finite() || !y.is_finite() {
            return Vec::new();
        }
        let mut hits = self.ray_hits(scene, camera.screen_ray(x, y, viewport), camera, clip);
        hits.truncate(max_k);
        hits
    }
    #[allow(clippy::too_many_arguments)]
    pub fn pick_surface(
        &self,
        scene: &SceneStore,
        x: f64,
        y: f64,
        viewport: ViewportRect,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Option<PickHit> {
        self.pick_through(scene, x, y, 1, viewport, camera, clip)
            .into_iter()
            .next()
    }
    pub(crate) fn ray_hits(
        &self,
        scene: &SceneStore,
        ray: Ray,
        camera: &CameraCore,
        clip: &ClipPlaneUniform,
    ) -> Vec<PickHit> {
        let mut hits = Vec::new();
        if !ray.origin.is_finite() || !ray.dir.is_finite() {
            return hits;
        }
        self.instances.visit(
            |b| b.intersects(ray),
            |index| {
                let Some(record) = scene.instances().get(index) else {
                    return;
                };
                if !scene
                    .visibility()
                    .flag(record.instance_id)
                    .is_some_and(eligible)
                {
                    return;
                }
                let body_id = record.body_def_id.0 as usize;
                let (Some(body), Some(tree)) =
                    (scene.bodies().get(body_id), self.meshes.get(body_id))
                else {
                    return;
                };
                let world = scene
                    .exploded_world(record.instance_id)
                    .unwrap_or(record.world)
                    .as_dmat4();
                let inverse = world.inverse();
                let local = Ray {
                    origin: inverse.transform_point3(ray.origin),
                    dir: inverse.transform_vector3(ray.dir),
                };
                let mut best: Option<PickHit> = None;
                tree.visit(
                    |b| b.intersects(local),
                    |tri| {
                        let ix = &body.indices()[tri * 3..tri * 3 + 3];
                        let [a, b, c] = std::array::from_fn(|i| {
                            DVec3::from_array(body.positions()[ix[i] as usize].map(f64::from))
                        });
                        let e1 = b - a;
                        let e2 = c - a;
                        let h = local.dir.cross(e2);
                        let det = e1.dot(h);
                        if det == 0.0 {
                            return;
                        }
                        let s = local.origin - a;
                        let u = s.dot(h) / det;
                        if !(0.0..=1.0).contains(&u) {
                            return;
                        }
                        let q = s.cross(e1);
                        let v = local.dir.dot(q) / det;
                        if v < 0.0 || u + v > 1.0 {
                            return;
                        }
                        let t = e2.dot(q) / det;
                        if t < 0.0 || !t.is_finite() {
                            return;
                        }
                        let point = ray.origin + ray.dir * t;
                        if !within_depth_interval(camera, point)
                            || clipped(scene, record.instance_id, point, clip)
                        {
                            return;
                        }
                        let mut normal = world
                            .transform_vector3(e1)
                            .cross(world.transform_vector3(e2))
                            .normalize_or_zero();
                        if normal.dot(ray.dir) > 0.0 {
                            normal = -normal;
                        }
                        let face = LocalFaceId(body.tri_local_face_ids()[tri]);
                        let hit = PickHit {
                            instance_id: record.instance_id,
                            local_face_id: Some(face),
                            step_face_id: body.step_face_id(face),
                            local_edge_id: None,
                            local_vertex_id: None,
                            world_point: point.to_array(),
                            world_normal: normal.to_array(),
                            ray_t: t,
                        };
                        if best.as_ref().is_none_or(|b| order(&hit, b).is_lt()) {
                            best = Some(hit);
                        }
                    },
                );
                if let Some(hit) = best {
                    hits.push(hit);
                }
            },
        );
        hits.sort_by(order);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{CameraBasis, CameraCore, ViewportRect};
    use crate::picking::SceneBvh;
    use crate::scene::{RevisionView, SceneStore};
    use bc_viewport_types::{ExplodeMode, ExplodeSpec, InstanceId};
    use glam::{DVec3, Vec3};

    fn store() -> SceneStore {
        let mut desc = crate::scene::test_support::small_scene();
        // Explode along +X so the offset moves the part across the screen
        // instead of along the view ray (a top view cannot see a Z offset).
        for r in &mut desc.ebom.instances {
            r.explode_axis = [10.0, 0.0, 0.0];
        }
        let mut s = SceneStore::new();
        s.load(desc).unwrap();
        s.set_revision_view(RevisionView::Overlay).unwrap();
        // Probe one instance at a time so occlusion ordering cannot mask the
        // transform under test.
        s.edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
        s
    }

    /// A pick through the exploded position reaches the part, and the same
    /// pixel misses it once the explode is collapsed again.
    #[test]
    fn ray_queries_use_the_exploded_transforms() {
        let vp = ViewportRect::try_new(800.0, 600.0).unwrap();
        let clip = ClipPlaneUniform::default();
        let mut camera = CameraCore::default();
        camera.set_ortho_height(8.0).unwrap();
        // Look down -Z at the unit square (z = 0).
        camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
        camera.set_center(DVec3::new(5.5, 0.5, 0.0)).unwrap();
        assert!(camera.eye().z > 0.0);

        // Unexploded: instance 1 covers x = 0..1, so x = 10.5 misses it.
        let mut s = store();
        let original = s.exploded_world(InstanceId(1)).unwrap();
        assert_eq!(original, s.instances()[0].world);
        let original_pixel = camera
            .project_world_to_screen(DVec3::new(0.5, 0.5, 0.0), vp)
            .unwrap();
        let exploded_pixel = camera
            .project_world_to_screen(DVec3::new(10.5, 0.5, 0.0), vp)
            .unwrap();
        let bvh = SceneBvh::build(&s);
        assert_eq!(
            bvh.pick_surface(&s, original_pixel.x, original_pixel.y, vp, &camera, &clip)
                .map(|h| h.instance_id),
            Some(InstanceId(1)),
            "collapsed: the part sits at its authored position"
        );
        assert!(
            bvh.pick_surface(&s, exploded_pixel.x, exploded_pixel.y, vp, &camera, &clip)
                .is_none(),
            "collapsed: the exploded pixel is empty"
        );

        // Exploded by +10 mm: the mapping swaps.
        s.set_explode(ExplodeSpec::new(1.0, ExplodeMode::Axial).unwrap())
            .unwrap();
        let bvh = SceneBvh::build(&s);
        assert_eq!(
            s.exploded_world(InstanceId(1)).unwrap().w_axis.truncate(),
            Vec3::new(10.0, 0.0, 0.0)
        );
        assert!(
            s.exploded_world_aabb(InstanceId(1))
                .is_some_and(|a| (a.min[0] - 10.0).abs() < 1e-6)
        );
        let hit = bvh
            .pick_surface(&s, exploded_pixel.x, exploded_pixel.y, vp, &camera, &clip)
            .expect("exploded position must pick");
        assert_eq!(hit.instance_id, InstanceId(1));
        assert!((hit.world_point[0] - 10.5).abs() < 1e-9);
        assert!(
            bvh.pick_surface(&s, original_pixel.x, original_pixel.y, vp, &camera, &clip)
                .is_none(),
            "exploded: the authored position is empty"
        );
    }

    /// A rejected NaN explode must leave picking fully usable: `PickRevision`
    /// does not move, so a live BVH is not invalidated, and queries keep
    /// returning the same result as before the rejected call.
    #[test]
    fn picking_survives_a_rejected_non_finite_explode() {
        let vp = ViewportRect::try_new(800.0, 600.0).unwrap();
        let clip = ClipPlaneUniform::default();
        let mut camera = CameraCore::default();
        camera.set_ortho_height(8.0).unwrap();
        camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
        let mut s = store();
        s.set_explode(ExplodeSpec::new(1.0, ExplodeMode::Axial).unwrap())
            .unwrap();
        let camera_center = s.exploded_world_aabb(InstanceId(1)).unwrap().center();
        camera
            .set_center(DVec3::from_array(camera_center.map(f64::from)))
            .unwrap();
        let mut bvh = SceneBvh::build(&s);
        let before = bvh.pick_surface(&s, 400.0, 300.0, vp, &camera, &clip);
        assert!(before.is_some(), "the exploded part must be pickable");
        // `SceneStore::refresh` needs the store to be the authority; assert the
        // starting outcome so a stale-cache pass cannot mask a revision bump.
        assert_eq!(
            bvh.refresh(&s),
            crate::picking::RefreshOutcome::default(),
            "an unchanged store must not rebuild the BVH"
        );

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let spec = ExplodeSpec {
                amount: bad,
                mode: ExplodeMode::Radial,
            };
            assert!(
                s.set_explode(spec).is_err(),
                "amount {bad} must be rejected"
            );
            // Revision unchanged, so the live BVH stays valid (no rebuild).
            assert_eq!(
                bvh.refresh(&s),
                crate::picking::RefreshOutcome::default(),
                "a rejected spec must not invalidate the picking cache"
            );
            assert_eq!(
                bvh.pick_surface(&s, 400.0, 300.0, vp, &camera, &clip),
                before,
                "amount {bad}: picking must be unchanged"
            );
            assert!(
                s.exploded_worlds()
                    .iter()
                    .flat_map(|m| m.to_cols_array())
                    .all(f32::is_finite),
                "amount {bad}: no non-finite transform may be published"
            );
        }
    }
}
