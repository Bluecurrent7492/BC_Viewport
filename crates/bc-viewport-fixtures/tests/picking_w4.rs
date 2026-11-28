// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

mod picking {
    use bc_viewport_core::camera::{CameraBasis, CameraCore, Ray, ViewportRect};
    use bc_viewport_core::picking::*;
    use bc_viewport_core::scene::{BodyMeshData, RevisionView, SceneDesc, SceneStore};
    use bc_viewport_fixtures::{
        PICK_RAY_DIRECTION, PICK_RAY_ORIGIN, ray_hits, spindle_unit_a_rev_c, stress_assembly_1200,
        three_layer_picking_scene,
    };
    use bc_viewport_types::{
        ClipPlaneUniform, InstanceId, LocalFaceId, PickHit, PickInputKind, ProjectionMode,
        RenderFlags,
    };
    use glam::{DVec2, DVec3, Mat4, Vec3};
    use std::time::Instant;

    fn store(desc: SceneDesc) -> SceneStore {
        let mut scene = SceneStore::new();
        scene.load(desc).unwrap();
        scene
    }
    fn viewport() -> ViewportRect {
        ViewportRect::try_new(1280.0, 720.0).unwrap()
    }
    fn home(scene: &SceneStore) -> CameraCore {
        let bounds = scene.world_aabb(RevisionView::New);
        let min = DVec3::from_array(bounds.min.map(f64::from));
        let max = DVec3::from_array(bounds.max.map(f64::from));
        let mut camera = CameraCore::default();
        camera.set_center((min + max) * 0.5).unwrap();
        camera
            .set_ortho_height((max - min).length() * 1.15)
            .unwrap();
        camera.set_scene_bounds(&bounds).unwrap();
        camera
    }
    fn top() -> CameraCore {
        let mut camera = CameraCore::default();
        camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
        camera.set_ortho_height(100.0).unwrap();
        camera
    }
    fn box_store(mut desc: SceneDesc) -> SceneStore {
        // Retain the validated pool/tree and audit, but only the first box is
        // eligible. This avoids incidental candidates from the other layers.
        desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 0.0, 60.0));
        let mut scene = store(desc);
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.isolate_hide();
            })
            .unwrap();
        scene
    }
    fn pixels(n: usize) -> impl Iterator<Item = (f64, f64)> {
        (0..n).map(|i| {
            (
                ((i * 733 + 17) % 1280) as f64 + 0.173,
                ((i * 431 + 29) % 720) as f64 + 0.319,
            )
        })
    }

    // Independent reference: world-space triangles, with no production BVH/helpers.
    type ReferenceTriangles = Vec<([DVec3; 3], LocalFaceId)>;
    struct Reference {
        instances: Vec<(InstanceId, ReferenceTriangles)>,
    }
    impl Reference {
        fn new(scene: &SceneStore) -> Self {
            Self {
                instances: scene
                    .instances()
                    .iter()
                    .map(|r| {
                        let body = scene.body(r.body_def_id).unwrap();
                        (
                            r.instance_id,
                            body.indices()
                                .chunks_exact(3)
                                .enumerate()
                                .map(|(i, ix)| {
                                    (
                                        std::array::from_fn(|j| {
                                            r.world.as_dmat4().transform_point3(DVec3::from_array(
                                                body.positions()[ix[j] as usize].map(f64::from),
                                            ))
                                        }),
                                        LocalFaceId(body.tri_local_face_ids()[i]),
                                    )
                                })
                                .collect(),
                        )
                    })
                    .collect(),
            }
        }
        fn hits(
            &self,
            scene: &SceneStore,
            ray: Ray,
            camera: &CameraCore,
            clip: &ClipPlaneUniform,
        ) -> (Vec<PickHit>, bool) {
            let mut hits = Vec::new();
            let mut boundary = false;
            for (id, triangles) in &self.instances {
                let flags = scene.visibility().flag(*id).unwrap();
                if !flags.contains(RenderFlags::VISIBLE) || flags.contains(RenderFlags::GHOST) {
                    continue;
                }
                let mut best: Option<PickHit> = None;
                for ([a, b, c], face) in triangles {
                    let ab = *b - *a;
                    let ac = *c - *a;
                    let cross = ray.dir.cross(ac);
                    let determinant = ab.dot(cross);
                    if determinant == 0.0 {
                        continue;
                    }
                    let offset = ray.origin - *a;
                    let u = offset.dot(cross) / determinant;
                    let q = offset.cross(ab);
                    let v = ray.dir.dot(q) / determinant;
                    let t = ac.dot(q) / determinant;
                    if t < 0.0 || u < -1e-9 || v < -1e-9 || u + v > 1.0 + 1e-9 {
                        continue;
                    }
                    if u.abs() < 1e-9 || v.abs() < 1e-9 || (1.0 - u - v).abs() < 1e-9 {
                        boundary = true;
                    }
                    if u < 0.0 || v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let point = ray.origin + ray.dir * t;
                    let depth = (point - camera.eye()).dot(camera.basis().forward());
                    let (near, far) = camera.clip_range();
                    if !(near..=far).contains(&depth) {
                        continue;
                    }
                    if !flags.contains(RenderFlags::SECTION_EXCLUDE)
                        && clip
                            .planes
                            .iter()
                            .take(clip.active_count.min(3) as usize)
                            .any(|p| {
                                point.dot(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
                                    + p[3] as f64
                                    > 0.0
                            })
                    {
                        continue;
                    }
                    let mut normal = ab.cross(ac).normalize_or_zero();
                    if normal.dot(ray.dir) > 0.0 {
                        normal = -normal;
                    }
                    let hit = PickHit {
                        instance_id: *id,
                        local_face_id: Some(*face),
                        step_face_id: scene.step_face_id_of(*id, *face),
                        local_edge_id: None,
                        local_vertex_id: None,
                        world_point: point.to_array(),
                        world_normal: normal.to_array(),
                        ray_t: t,
                    };
                    if best.is_none_or(|b| {
                        t < b.ray_t || (t == b.ray_t && Some(*face) < b.local_face_id)
                    }) {
                        best = Some(hit);
                    }
                }
                if let Some(hit) = best {
                    hits.push(hit);
                }
            }
            hits.sort_by(|a, b| {
                a.ray_t
                    .total_cmp(&b.ray_t)
                    .then(a.instance_id.cmp(&b.instance_id))
                    .then(a.local_face_id.cmp(&b.local_face_id))
            });
            (hits, boundary)
        }
    }
    fn equal(actual: &[PickHit], expected: &[PickHit]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(
                (a.instance_id, a.local_face_id),
                (e.instance_id, e.local_face_id)
            );
            assert!(
                (a.ray_t - e.ray_t).abs() <= 1e-9 * e.ray_t.abs().max(1.0),
                "{a:?} != {e:?}"
            );
        }
    }

    #[test]
    fn three_layer_exact_cursor_and_k() {
        let fixture = three_layer_picking_scene();
        let expected = ray_hits(&fixture.scene, PICK_RAY_ORIGIN, PICK_RAY_DIRECTION);
        let anchors = fixture.anchors.front_to_back();
        let scene = store(fixture.scene);
        let mut camera = top();
        // Keep all three layers inside the rendered depth interval while
        // retaining the independent fixture's exact ray origin.
        camera.set_ortho_height(80.0).unwrap();
        // Match the fixture ray's origin, not just its projected XY position.
        let stand_off = camera.eye().z;
        camera
            .set_center(DVec3::new(
                0.0,
                0.0,
                f64::from(PICK_RAY_ORIGIN[2]) - stand_off,
            ))
            .unwrap();
        let vp = viewport();
        let bvh = SceneBvh::build(&scene);
        let clip = ClipPlaneUniform::default();
        let pixel = camera
            .project_world_to_screen(DVec3::from_array(PICK_RAY_ORIGIN.map(f64::from)), vp)
            .unwrap();
        let hits = bvh.pick_through(&scene, pixel.x, pixel.y, 8, vp, &camera, &clip);
        assert_eq!(
            hits.iter().map(|h| h.instance_id.0).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert!(
            (camera.screen_ray(pixel.x, pixel.y, vp).origin
                - DVec3::from_array(PICK_RAY_ORIGIN.map(f64::from)))
            .length()
                < 1e-10
        );
        for (hit, anchor) in hits.iter().zip(anchors) {
            let reference = expected
                .iter()
                .find(|r| r.instance_id == anchor.instance_id)
                .unwrap();
            assert!((hit.ray_t - reference.t).abs() < 1e-6 * hit.ray_t);
            assert_eq!(hit.local_face_id, Some(anchor.face));
            assert_eq!(hit.step_face_id, Some(anchor.face_step));
        }
        assert_eq!(
            bvh.pick_through(&scene, pixel.x, pixel.y, 2, vp, &camera, &clip),
            hits[..2]
        );
        assert!(
            bvh.pick_through(&scene, pixel.x, pixel.y, 0, vp, &camera, &clip)
                .is_empty()
        );
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                bvh.pick_surface(&scene, invalid, 0.0, vp, &camera, &clip)
                    .is_none()
            );
            assert!(
                bvh.pick_edge(
                    &scene,
                    0.0,
                    invalid,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip
                )
                .is_none()
            );
            assert!(
                bvh.pick_vertex(
                    &scene,
                    invalid,
                    0.0,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip
                )
                .is_none()
            );
        }
    }

    #[test]
    fn spindle_surface_accuracy() {
        let scene = store(spindle_unit_a_rev_c().scene);
        let reference = Reference::new(&scene);
        let bvh = SceneBvh::build(&scene);
        let mut camera = home(&scene);
        let clip = ClipPlaneUniform::default();
        let vp = viewport();
        for mode in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            camera.set_projection(mode);
            let mut compared = 0;
            let mut skipped = 0;
            let mut hits = 0;
            let mut misses = 0;
            for row in 0..48 {
                for col in 0..48 {
                    let x = (col as f64 + 0.371) * 1280.0 / 48.0;
                    let y = (row as f64 + 0.619) * 720.0 / 48.0;
                    let (expected, boundary) =
                        reference.hits(&scene, camera.screen_ray(x, y, vp), &camera, &clip);
                    if boundary {
                        skipped += 1;
                        continue;
                    }
                    let actual = bvh.pick_through(&scene, x, y, 8, vp, &camera, &clip);
                    equal(&actual, &expected[..expected.len().min(8)]);
                    assert_eq!(
                        bvh.pick_surface(&scene, x, y, vp, &camera, &clip),
                        actual.first().copied()
                    );
                    for hit in &actual {
                        let body = scene
                            .body(scene.instance(hit.instance_id).unwrap().body_def_id)
                            .unwrap();
                        assert_eq!(
                            body.local_face_of(hit.step_face_id.unwrap()),
                            hit.local_face_id
                        );
                    }
                    compared += 1;
                    hits += actual.len();
                    misses += usize::from(actual.is_empty());
                }
            }
            assert!(compared >= 2000);
            assert!(hits > 0 && misses > 0);
            println!(
                "Part/Face {mode:?}: pixels={compared} hits={hits} background={misses} mismatches=0 edge-barycentric-skipped={skipped} accuracy=100%"
            );
        }
    }

    #[test]
    fn visibility_clip_refresh_and_mirror() {
        let fixture = three_layer_picking_scene();
        let mut desc = fixture.scene;
        desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 0.0, 60.0))
            * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        desc.ebom.instances[0].is_mirrored = true;
        let mut scene = store(desc.clone());
        let mut bvh = SceneBvh::build(&scene);
        let camera = top();
        let vp = viewport();
        let pixel = camera
            .project_world_to_screen(DVec3::new(1.3, 0.7, 70.0), vp)
            .unwrap();
        let mut clip = ClipPlaneUniform::default();
        let get = |bvh: &SceneBvh, scene: &SceneStore, clip: &ClipPlaneUniform| {
            bvh.pick_surface(scene, pixel.x, pixel.y, vp, &camera, clip)
                .unwrap()
        };
        let hit = get(&bvh, &scene, &clip);
        assert_eq!(
            (hit.instance_id, hit.local_face_id),
            (InstanceId(1), Some(LocalFaceId(4)))
        );
        assert!((DVec3::from_array(hit.world_normal) - DVec3::Z).length() < 1e-12);
        assert_eq!(bvh.refresh(&scene), RefreshOutcome::default());
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.hide_selected();
            })
            .unwrap();
        let refreshed = bvh.refresh(&scene);
        assert!(!refreshed.mesh_bvhs_rebuilt && refreshed.instance_bvh_rebuilt);
        assert_eq!(bvh.mesh_bvh_builds(), 3);
        assert_eq!(bvh.instance_bvh_builds(), 2);
        assert_eq!(get(&bvh, &scene, &clip).instance_id, InstanceId(2));
        scene
            .edit_visibility(|v| {
                v.show_all();
                v.set_selection(&[InstanceId(2)]).unwrap();
                v.isolate_ghost();
            })
            .unwrap();
        bvh.refresh(&scene);
        assert_eq!(get(&bvh, &scene, &clip).instance_id, InstanceId(2));
        scene.edit_visibility(|v| v.show_all()).unwrap();
        bvh.refresh(&scene);
        clip.active_count = 1;
        clip.planes[0] = [0.0, 0.0, 1.0, -60.0];
        let interior = get(&bvh, &scene, &clip);
        assert_eq!(interior.instance_id, InstanceId(1));
        assert!((interior.world_point[2] - 50.0).abs() < 1e-9);
        clip.planes[0][3] = -40.0;
        assert_eq!(get(&bvh, &scene, &clip).instance_id, InstanceId(2));
        scene
            .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], true).unwrap())
            .unwrap();
        bvh.refresh(&scene);
        assert!((get(&bvh, &scene, &clip).world_point[2] - 70.0).abs() < 1e-9);
        let before = bvh.instance_bvh_builds();
        scene.load(desc).unwrap();
        assert_eq!(
            bvh.refresh(&scene),
            RefreshOutcome {
                mesh_bvhs_rebuilt: true,
                instance_bvh_rebuilt: true
            }
        );
        assert_eq!(bvh.mesh_bvh_builds(), 6);
        assert_eq!(bvh.instance_bvh_builds(), before + 1);
    }

    #[derive(Clone, Copy)]
    struct Primitive {
        instance: InstanceId,
        id: u32,
        a: DVec3,
        b: DVec3,
    }
    fn primitives(scene: &SceneStore, vertex: bool) -> Vec<Primitive> {
        let mut out = Vec::new();
        for record in scene.instances() {
            let f = scene.visibility().flag(record.instance_id).unwrap();
            if !f.contains(RenderFlags::VISIBLE) || f.contains(RenderFlags::GHOST) {
                continue;
            }
            let body = scene.body(record.body_def_id).unwrap();
            let transform = |p: [f32; 3]| {
                record
                    .world
                    .as_dmat4()
                    .transform_point3(DVec3::from_array(p.map(f64::from)))
            };
            if vertex {
                for (id, v) in body.vertex_anchors().iter().enumerate() {
                    let a = transform(v.position);
                    out.push(Primitive {
                        instance: record.instance_id,
                        id: id as u32,
                        a,
                        b: a,
                    });
                }
            } else {
                for (id, g) in body.edge_groups().iter().enumerate() {
                    for s in &body.edge_segments()
                        [g.seg_start as usize..(g.seg_start + g.seg_count) as usize]
                    {
                        out.push(Primitive {
                            instance: record.instance_id,
                            id: id as u32,
                            a: transform(s[0]),
                            b: transform(s[1]),
                        });
                    }
                }
            }
        }
        out
    }
    fn visible(
        reference: &Reference,
        scene: &SceneStore,
        camera: &CameraCore,
        point: DVec3,
    ) -> bool {
        let vp = viewport();
        let Some(p) = camera.project_world_to_screen(point, vp) else {
            return false;
        };
        let ray = camera.screen_ray(p.x, p.y, vp);
        let t = (point - ray.origin).dot(ray.dir);
        let nearest = reference
            .hits(scene, ray, camera, &ClipPlaneUniform::default())
            .0;
        let depth = (point - camera.eye()).dot(camera.basis().forward());
        let (near, far) = camera.clip_range();
        if !(near..=far).contains(&depth) {
            return false;
        }
        let upp = camera.ortho_height() / vp.height()
            * if camera.projection() == ProjectionMode::Perspective {
                depth / camera.persp_distance()
            } else {
                1.0
            };
        nearest
            .first()
            .is_none_or(|h| h.ray_t >= t - 2.0 * upp - 1e-6 * t.abs())
    }
    #[test]
    fn spindle_snap_accuracy() {
        let scene = store(spindle_unit_a_rev_c().scene);
        let camera = home(&scene);
        let bvh = SceneBvh::build(&scene);
        let reference = Reference::new(&scene);
        let clip = ClipPlaneUniform::default();
        let vp = viewport();
        for vertex in [false, true] {
            let all = primitives(&scene, vertex);
            // Precompute independent projected primitives and visibility at each
            // probe's closest point, not visibility of the cursor's surface.
            let projected: Vec<_> = all
                .iter()
                .filter_map(|p| {
                    Some((
                        *p,
                        camera.project_world_to_screen(p.a, vp)?.truncate(),
                        camera.project_world_to_screen(p.b, vp)?.truncate(),
                    ))
                })
                .collect();
            let mut tested = 0;
            let mut ambiguous = 0;
            let mut oracle_prefers_other = 0;
            let mut no_candidate = 0;
            let mut occluded = 0;
            for p in &all {
                let midpoint = (p.a + p.b) * 0.5;
                if !visible(&reference, &scene, &camera, midpoint) {
                    occluded += 1;
                    if let Some(pixel) = camera.project_world_to_screen(midpoint, vp) {
                        let hit = if vertex {
                            bvh.pick_vertex(
                                &scene,
                                pixel.x,
                                pixel.y,
                                PickInputKind::Mouse,
                                vp,
                                &camera,
                                &clip,
                            )
                        } else {
                            bvh.pick_edge(
                                &scene,
                                pixel.x,
                                pixel.y,
                                PickInputKind::Mouse,
                                vp,
                                &camera,
                                &clip,
                            )
                        };
                        if let Some(hit) = hit {
                            assert!(visible(
                                &reference,
                                &scene,
                                &camera,
                                DVec3::from_array(hit.world_point)
                            ));
                            if vertex {
                                assert_ne!(
                                    (hit.instance_id, hit.local_vertex_id.unwrap().0),
                                    (p.instance, p.id)
                                );
                            }
                        }
                    }
                    continue;
                }
                let center = camera
                    .project_world_to_screen(midpoint, vp)
                    .unwrap()
                    .truncate();
                for offset in [
                    DVec2::new(2.0, 0.0),
                    DVec2::new(-2.0, 1.0),
                    DVec2::new(0.0, -3.0),
                ] {
                    let cursor = center + offset;
                    let mut candidates = Vec::new();
                    for (other, a, b) in &projected {
                        let delta = *b - *a;
                        let t = if delta.length_squared() == 0.0 {
                            0.0
                        } else {
                            ((cursor - *a).dot(delta) / delta.length_squared()).clamp(0.0, 1.0)
                        };
                        let distance = cursor.distance(*a + delta * t);
                        if distance > f64::from(PickInputKind::Mouse.radius_px(vertex)) {
                            continue;
                        }
                        if visible(&reference, &scene, &camera, other.a.lerp(other.b, t)) {
                            candidates.push((distance, other.instance, other.id));
                        }
                    }
                    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let Some(first) = candidates.first() else {
                        no_candidate += 1;
                        let hit = if vertex {
                            bvh.pick_vertex(
                                &scene,
                                cursor.x,
                                cursor.y,
                                PickInputKind::Mouse,
                                vp,
                                &camera,
                                &clip,
                            )
                        } else {
                            bvh.pick_edge(
                                &scene,
                                cursor.x,
                                cursor.y,
                                PickInputKind::Mouse,
                                vp,
                                &camera,
                                &clip,
                            )
                        };
                        assert!(hit.is_none());
                        continue;
                    };
                    if candidates
                        .iter()
                        .skip(1)
                        .any(|c| (c.1, c.2) != (first.1, first.2) && (c.0 - first.0).abs() < 1e-7)
                    {
                        ambiguous += 1;
                        continue;
                    }
                    let hit = if vertex {
                        bvh.pick_vertex(
                            &scene,
                            cursor.x,
                            cursor.y,
                            PickInputKind::Mouse,
                            vp,
                            &camera,
                            &clip,
                        )
                    } else {
                        bvh.pick_edge(
                            &scene,
                            cursor.x,
                            cursor.y,
                            PickInputKind::Mouse,
                            vp,
                            &camera,
                            &clip,
                        )
                    }
                    .unwrap();
                    let id = if vertex {
                        hit.local_vertex_id.unwrap().0
                    } else {
                        hit.local_edge_id.unwrap().0
                    };
                    // Offsetting a projected primitive can put the cursor
                    // closer to a different primitive in this dense assembly.
                    // Check that oracle winner too, rather than silently
                    // dropping the probe as "ambiguous".
                    assert_eq!((hit.instance_id, id), (first.1, first.2));
                    if (first.1, first.2) != (p.instance, p.id) {
                        oracle_prefers_other += 1;
                    }
                    tested += 1;
                }
            }
            assert!(tested > 0);
            println!(
                "{} accuracy: probes={tested} original-target-probes={} mismatches=0 ambiguous-skipped={ambiguous} oracle-prefers-other-checked={oracle_prefers_other} no-candidate-checked={no_candidate} occluded-primitives={occluded} accuracy=100%",
                if vertex { "Vertex" } else { "Edge" },
                tested - oracle_prefers_other
            );
        }
    }

    #[test]
    fn radius_boundaries_and_occluded_anchors() {
        let mut scene = store(three_layer_picking_scene().scene);
        // Other layers extend beyond the box silhouette and are legitimate
        // radius candidates; isolate the box for a single-primitive boundary.
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.isolate_hide();
            })
            .unwrap();
        let bvh = SceneBvh::build(&scene);
        let camera = top();
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let corner = camera
            .project_world_to_screen(DVec3::new(20.0, 20.0, 70.0), vp)
            .unwrap();
        let edge = camera
            .project_world_to_screen(DVec3::new(0.0, 20.0, 70.0), vp)
            .unwrap();
        let mut probes = 0;
        for (kind, r) in [
            (PickInputKind::Mouse, 6.0),
            (PickInputKind::TouchOrStylus, 12.0),
        ] {
            for (delta, want) in [(r - 0.1, true), (r + 0.1, false)] {
                assert_eq!(
                    bvh.pick_edge(&scene, edge.x, edge.y - delta, kind, vp, &camera, &clip)
                        .is_some(),
                    want
                );
                probes += 1;
                assert_eq!(
                    bvh.pick_vertex(
                        &scene,
                        corner.x + delta + 2.0,
                        corner.y,
                        kind,
                        vp,
                        &camera,
                        &clip
                    )
                    .is_some(),
                    want
                );
                probes += 1;
            }
        }
        // The back box corners share screen pixels with the front corners: depth
        // selection must always return the front vertex (indices 4..8).
        let hit = bvh
            .pick_vertex(
                &scene,
                corner.x,
                corner.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert_eq!(hit.instance_id, InstanceId(1));
        assert_eq!(hit.local_vertex_id.unwrap().0, 7);
        println!("Radius probes={probes} mismatches=0 accuracy=100%");
    }

    #[test]
    fn perspective_eye_crossing_edges_are_finite() {
        let mut scene = store(three_layer_picking_scene().scene);
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.isolate_hide();
            })
            .unwrap();
        let bvh = SceneBvh::build(&scene);
        let mut camera = top();
        camera.set_projection(ProjectionMode::Perspective);
        camera.set_center(DVec3::new(0.0, 0.0, 55.0)).unwrap();
        camera.set_ortho_height(6.0).unwrap();
        assert!(camera.eye().z > 50.0 && camera.eye().z < 70.0);
        let clip = ClipPlaneUniform::default();
        let vp = viewport();
        let mut checked = 0;
        // Vertical box edges cross w=0; bottom endpoints remain in front of
        // the eye. Projection can be outside the viewport and is still valid.
        for point in [DVec3::new(20.0, 20.0, 50.0), DVec3::new(-20.0, -20.0, 50.0)] {
            let pixel = camera.project_world_to_screen(point, vp).unwrap();
            let hit = bvh
                .pick_edge(
                    &scene,
                    pixel.x + 1.0,
                    pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip,
                )
                .unwrap();
            assert!(hit.ray_t.is_finite());
            assert!(within_depth_interval(
                &camera,
                DVec3::from_array(hit.world_point)
            ));
            assert!(
                hit.world_point
                    .iter()
                    .chain(&hit.world_normal)
                    .all(|v| v.is_finite())
            );
            let snapped = camera
                .project_world_to_screen(DVec3::from_array(hit.world_point), vp)
                .unwrap();
            assert!(
                snapped
                    .truncate()
                    .distance(DVec2::new(pixel.x + 1.0, pixel.y))
                    <= 6.0
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn clipped_snaps_section_exclusion_and_equal_depth_order() {
        let mut desc = three_layer_picking_scene().scene;
        desc.ebom.instances[1].body_def_id = desc.ebom.instances[0].body_def_id;
        desc.ebom.instances[1].world = desc.ebom.instances[0].world;
        let mut scene = store(desc);
        let mut bvh = SceneBvh::build(&scene);
        let camera = top();
        let vp = viewport();
        let mut clip = ClipPlaneUniform::default();
        let center = camera
            .project_world_to_screen(DVec3::new(1.3, 0.7, 70.0), vp)
            .unwrap();
        let hits = bvh.pick_through(&scene, center.x, center.y, 2, vp, &camera, &clip);
        assert_eq!(
            hits.iter().map(|h| h.instance_id.0).collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(hits[0].ray_t, hits[1].ray_t);
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.isolate_hide();
            })
            .unwrap();
        bvh.refresh(&scene);
        let pixel = camera
            .project_world_to_screen(DVec3::new(20.0, 20.0, 70.0), vp)
            .unwrap();
        clip.active_count = 1;
        clip.planes[0] = [0.0, 0.0, 1.0, -60.0];
        let vertex = bvh
            .pick_vertex(
                &scene,
                pixel.x,
                pixel.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert!(vertex.world_point[2] <= 60.0);
        assert_ne!(vertex.local_vertex_id.unwrap().0, 7);
        let edge = bvh
            .pick_edge(
                &scene,
                pixel.x,
                pixel.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert!(edge.world_point[2] <= 60.0);
        scene
            .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], true).unwrap())
            .unwrap();
        bvh.refresh(&scene);
        let vertex = bvh
            .pick_vertex(
                &scene,
                pixel.x,
                pixel.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert_eq!(vertex.local_vertex_id.unwrap().0, 7);
        assert!((vertex.world_point[2] - 70.0).abs() < 1e-9);
    }

    #[test]
    fn audit_section_cut_edge_uses_visible_subsegment() {
        let mut scene = box_store(three_layer_picking_scene().scene);
        let mut bvh = SceneBvh::build(&scene);
        let camera = top();
        let vp = viewport();
        let pixel = camera
            .project_world_to_screen(DVec3::new(0.0, 20.0, 70.0), vp)
            .unwrap();
        for sign in [-1.0_f32, 1.0] {
            let clip = ClipPlaneUniform {
                active_count: 1,
                planes: [[sign, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]],
                ..ClipPlaneUniform::default()
            };
            for dx in [-1.0, 1.0, 5.9] {
                let hit = bvh
                    .pick_edge(
                        &scene,
                        pixel.x + dx * f64::from(sign),
                        pixel.y,
                        PickInputKind::Mouse,
                        vp,
                        &camera,
                        &clip,
                    )
                    .unwrap();
                assert_eq!(hit.instance_id, InstanceId(1));
                assert_eq!(hit.local_edge_id.unwrap().0, 9);
                if dx > 0.0 {
                    assert!(hit.world_point[0].abs() < 1e-12);
                } else {
                    assert!(hit.world_point[0] * f64::from(sign) < 0.0);
                }
            }
            assert!(
                bvh.pick_edge(
                    &scene,
                    pixel.x + 6.1 * f64::from(sign),
                    pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip
                )
                .is_none()
            );
            // With exemption, the original (zero-distance) point is valid.
            scene
                .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], true).unwrap())
                .unwrap();
            bvh.refresh(&scene);
            let hit = bvh
                .pick_edge(
                    &scene,
                    pixel.x + 1.0 * f64::from(sign),
                    pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip,
                )
                .unwrap();
            assert!(hit.world_point[0] * f64::from(sign) > 0.0);
            scene
                .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1)], false).unwrap())
                .unwrap();
            bvh.refresh(&scene);
        }
    }

    #[test]
    fn audit_near_far_filter_surfaces_and_snaps() {
        let camera = top();
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let (near, far) = camera.clip_range();
        assert_eq!((camera.eye().z, near, far), (300.0, 150.0, 450.0));
        for mode in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            let mut c = camera.clone();
            c.set_projection(mode);
            c.set_center(-c.eye()).unwrap();
            let (n, f) = c.clip_range();
            for (depth, inside) in [(n, true), (f, true), (n * 0.5, false), (f * 2.0, false)] {
                let point = c.eye() + c.basis().forward() * depth;
                assert_eq!(within_depth_interval(&c, point), inside);
                let projected = c.project_world_to_screen(point, vp).unwrap();
                if inside {
                    assert!((projected.z - if depth == n { 1.0 } else { 0.0 }).abs() < 1e-12);
                }
            }
            assert!(!within_depth_interval(&c, DVec3::splat(f64::NAN)));
        }
        for (z, expected_z) in [(150.0, 140.0), (-150.0, -140.0)] {
            let mut desc = three_layer_picking_scene().scene;
            desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 0.0, z));
            let mut scene = store(desc);
            scene
                .edit_visibility(|v| {
                    v.set_selection(&[InstanceId(1)]).unwrap();
                    v.isolate_hide();
                })
                .unwrap();
            let bvh = SceneBvh::build(&scene);
            let center = camera
                .project_world_to_screen(DVec3::new(1.3, 0.7, expected_z), vp)
                .unwrap();
            let hits = bvh.pick_through(&scene, center.x, center.y, 8, vp, &camera, &clip);
            assert_eq!(hits.len(), 1);
            assert!((hits[0].world_point[2] - expected_z).abs() < 1e-10);
            let corner = camera
                .project_world_to_screen(DVec3::new(20.0, 20.0, expected_z), vp)
                .unwrap();
            let vertex = bvh
                .pick_vertex(
                    &scene,
                    corner.x,
                    corner.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip,
                )
                .unwrap();
            assert!((vertex.world_point[2] - expected_z).abs() < 1e-10);
            let edge_pixel = camera
                .project_world_to_screen(DVec3::new(0.0, 20.0, expected_z), vp)
                .unwrap();
            let edge = bvh
                .pick_edge(
                    &scene,
                    edge_pixel.x,
                    edge_pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip,
                )
                .unwrap();
            assert!((edge.world_point[2] - expected_z).abs() < 1e-10);
        }
        for z in [200.0, -200.0] {
            let mut desc = three_layer_picking_scene().scene;
            desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 0.0, z));
            let mut scene = store(desc);
            scene
                .edit_visibility(|v| {
                    v.set_selection(&[InstanceId(1)]).unwrap();
                    v.isolate_hide();
                })
                .unwrap();
            let bvh = SceneBvh::build(&scene);
            let pixel = camera
                .project_world_to_screen(DVec3::new(20.0, 20.0, f64::from(z)), vp)
                .unwrap();
            assert!(
                bvh.pick_through(&scene, pixel.x, pixel.y, 8, vp, &camera, &clip)
                    .is_empty()
            );
            assert!(
                bvh.pick_edge(
                    &scene,
                    pixel.x,
                    pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip
                )
                .is_none()
            );
            assert!(
                bvh.pick_vertex(
                    &scene,
                    pixel.x,
                    pixel.y,
                    PickInputKind::Mouse,
                    vp,
                    &camera,
                    &clip
                )
                .is_none()
            );
        }
    }

    #[test]
    fn audit_snap_bounds_include_outlying_anchors() {
        let mut desc = three_layer_picking_scene().scene;
        let mut body = desc.bodies[0].desc().clone();
        body.vertex_anchors[0].position = [80.0, 0.0, 10.0];
        body.edge_segments[0] = [[75.0, 0.0, 10.0], [80.0, 0.0, 10.0]];
        desc.bodies[0] = BodyMeshData::try_new(body).unwrap();
        assert_eq!(desc.bodies[0].aabb().max[0], 20.0);
        let scene = box_store(desc);
        let bvh = SceneBvh::build(&scene);
        let camera = top();
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let vertex_pixel = camera
            .project_world_to_screen(DVec3::new(80.0, 0.0, 70.0), vp)
            .unwrap();
        let vertex = bvh
            .pick_vertex(
                &scene,
                vertex_pixel.x,
                vertex_pixel.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert_eq!(
            (vertex.instance_id, vertex.local_vertex_id.unwrap().0),
            (InstanceId(1), 0)
        );
        let edge_pixel = camera
            .project_world_to_screen(DVec3::new(77.5, 0.0, 70.0), vp)
            .unwrap();
        let edge = bvh
            .pick_edge(
                &scene,
                edge_pixel.x,
                edge_pixel.y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            )
            .unwrap();
        assert_eq!(
            (edge.instance_id, edge.local_edge_id.unwrap().0),
            (InstanceId(1), 0)
        );
    }

    #[test]
    fn audit_store_uid_forces_full_rebuild() {
        let first = store(three_layer_picking_scene().scene);
        let mut shifted = three_layer_picking_scene().scene;
        for r in &mut shifted.ebom.instances {
            r.world = Mat4::from_translation(Vec3::new(100.0, 0.0, 0.0)) * r.world;
        }
        let second = store(shifted);
        assert_ne!(first.uid(), second.uid());
        assert_eq!(first.generation(), second.generation());
        assert_eq!(first.pick_revision(), second.pick_revision());
        let mut bvh = SceneBvh::build(&first);
        assert_eq!(
            bvh.refresh(&second),
            RefreshOutcome {
                mesh_bvhs_rebuilt: true,
                instance_bvh_rebuilt: true
            }
        );
        assert_eq!((bvh.mesh_bvh_builds(), bvh.instance_bvh_builds()), (6, 2));
        let camera = top();
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let pixel = camera
            .project_world_to_screen(DVec3::new(101.3, 0.7, 70.0), vp)
            .unwrap();
        assert_eq!(
            bvh.pick_surface(&second, pixel.x, pixel.y, vp, &camera, &clip)
                .unwrap()
                .instance_id,
            InstanceId(1)
        );
        let clone = second.clone();
        assert_ne!(clone.uid(), second.uid());
        assert_eq!(
            bvh.refresh(&clone),
            RefreshOutcome {
                mesh_bvhs_rebuilt: true,
                instance_bvh_rebuilt: true
            }
        );
        assert_eq!(bvh.refresh(&clone), RefreshOutcome::default());
    }

    fn isolated_edge(segment: [[f32; 3]; 2]) -> SceneStore {
        let mut desc = three_layer_picking_scene().scene;
        let mut body = desc.bodies[0].desc().clone();
        body.edge_groups.truncate(1);
        body.edge_groups[0].seg_count = 1;
        body.edge_segments = vec![segment];
        desc.bodies[0] = BodyMeshData::try_new(body).unwrap();
        box_store(desc)
    }

    #[test]
    fn rounded_section_endpoint_remains_a_candidate() {
        let camera = top();
        let vp = viewport();
        let upp = camera.ortho_height() / vp.height();
        let mut seed = 0x6710_43a9_u32;
        for case in 0..256 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let length = if case == 0 {
                49.0
            } else {
                f64::from(20 + seed % 180)
            };
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let cut = if case == 0 {
                1.0
            } else {
                f64::from(1 + seed % ((length as u32 - 2) * 8)) / 8.0
            };
            let segment = if case % 2 == 0 {
                [[0.0, 80.0, 10.0], [length as f32, 80.0, 10.0]]
            } else {
                [[length as f32, 80.0, 10.0], [0.0, 80.0, 10.0]]
            };
            let scene = isolated_edge(segment);
            let bvh = SceneBvh::build(&scene);
            let clip = ClipPlaneUniform {
                planes: [[-1.0, 0.0, 0.0, cut as f32], [0.0; 4], [0.0; 4]],
                active_count: 1,
                ..ClipPlaneUniform::default()
            };
            for offset in [-2.0, 2.0] {
                let expected = DVec3::new(
                    cut + if offset > 0.0 { offset * upp } else { 0.0 },
                    80.0,
                    70.0,
                );
                let pixel = camera
                    .project_world_to_screen(DVec3::new(cut, 80.0, 70.0), vp)
                    .unwrap();
                let hit = bvh
                    .pick_edge(
                        &scene,
                        pixel.x + offset,
                        pixel.y,
                        PickInputKind::Mouse,
                        vp,
                        &camera,
                        &clip,
                    )
                    .unwrap_or_else(|| {
                        panic!("section case={case} length={length} cut={cut} offset={offset}")
                    });
                assert_eq!(
                    (hit.instance_id, hit.local_edge_id.unwrap().0),
                    (InstanceId(1), 0)
                );
                assert!((DVec3::from_array(hit.world_point) - expected).length() < 1e-10);
            }
        }
        println!("Rounded section endpoints: cases=256 probes=512 mismatches=0");
    }

    #[test]
    fn rounded_depth_endpoint_remains_a_candidate() {
        let camera = top();
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let (near, far) = camera.clip_range();
        let mut seed = 0x941e_2b73_u32;
        for boundary in [near, far] {
            for case in 0..256 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let before = f64::from(1 + seed % 49);
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let after = f64::from(1 + seed % 199);
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let length = f64::from(20 + seed % 180);
                let da = boundary - before;
                let db = boundary + after;
                // The box occurrence adds z=60. Endpoints and the depth
                // plane are exact integers; their intersection ratio is not.
                let segment = [
                    [0.0, 80.0, (camera.eye().z - 60.0 - da) as f32],
                    [length as f32, 80.0, (camera.eye().z - 60.0 - db) as f32],
                ];
                let scene = isolated_edge(segment);
                let bvh = SceneBvh::build(&scene);
                let endpoint = DVec3::new(
                    length * before / (before + after),
                    80.0,
                    camera.eye().z - boundary,
                );
                let pixel = camera.project_world_to_screen(endpoint, vp).unwrap();
                let offset = if boundary == near { -2.0 } else { 2.0 };
                let hit=bvh.pick_edge(&scene,pixel.x+offset,pixel.y,PickInputKind::Mouse,vp,&camera,&clip)
                    .unwrap_or_else(||panic!("depth boundary={boundary} case={case} before={before} after={after} length={length}"));
                assert_eq!(
                    (hit.instance_id, hit.local_edge_id.unwrap().0),
                    (InstanceId(1), 0)
                );
                assert!((DVec3::from_array(hit.world_point) - endpoint).length() < 1e-10);
                assert!(hit.ray_t.is_finite());
            }
        }
        println!("Rounded depth endpoints: near=256 far=256 mismatches=0");
    }

    fn timing(label: &str, values: &mut [f64]) {
        values.sort_by(f64::total_cmp);
        println!(
            "{label} us: p50={:.3} p95={:.3} p99={:.3} max={:.3}",
            values[values.len() / 2],
            values[values.len() * 95 / 100],
            values[values.len() * 99 / 100],
            values[values.len() - 1]
        );
    }
    #[test]
    fn picking_latency() {
        let scene = store(stress_assembly_1200().scene);
        let start = Instant::now();
        let bvh = SceneBvh::build(&scene);
        println!(
            "BVH build total (18 meshes, 1200 instances) ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.0
        );
        println!(
            "BVH mesh-level ms={:.3} instance-level ms={:.3}",
            bvh.mesh_bvh_build_time().as_secs_f64() * 1000.0,
            bvh.instance_bvh_build_time().as_secs_f64() * 1000.0
        );
        assert_eq!(bvh.mesh_bvh_builds(), 18);
        let camera = home(&scene);
        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        let mut surface = Vec::new();
        let mut edges = Vec::new();
        let mut vertices = Vec::new();
        for (x, y) in pixels(1000) {
            let start = Instant::now();
            std::hint::black_box(bvh.pick_through(&scene, x, y, 8, vp, &camera, &clip));
            surface.push(start.elapsed().as_secs_f64() * 1e6);
            let start = Instant::now();
            std::hint::black_box(bvh.pick_edge(
                &scene,
                x,
                y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            ));
            edges.push(start.elapsed().as_secs_f64() * 1e6);
            let start = Instant::now();
            std::hint::black_box(bvh.pick_vertex(
                &scene,
                x,
                y,
                PickInputKind::Mouse,
                vp,
                &camera,
                &clip,
            ));
            vertices.push(start.elapsed().as_secs_f64() * 1e6);
        }
        timing("pick_through K=8", &mut surface);
        timing("pick_edge", &mut edges);
        timing("pick_vertex", &mut vertices);
        let reference = Reference::new(&scene);
        let mut compared = 0;
        let mut skipped = 0;
        for (x, y) in pixels(120) {
            let (expected, boundary) =
                reference.hits(&scene, camera.screen_ray(x, y, vp), &camera, &clip);
            if boundary {
                skipped += 1;
                continue;
            }
            equal(
                &bvh.pick_through(&scene, x, y, 8, vp, &camera, &clip),
                &expected[..expected.len().min(8)],
            );
            compared += 1;
        }
        assert!(compared >= 100);
        println!("Stress reference pixels={compared} mismatches=0 boundary-skipped={skipped}");
    }

    /// Tech-debt #9 coverage test: a 1.0 mm plate whose back-face edge is
    /// occluded by the plate by exactly the wall thickness, tilted 10° so the
    /// two parallel edges are offset perpendicular to their own screen
    /// direction.
    ///
    /// The picker's edge-occlusion tolerance is `eps = 2*upp + 1e-6*|t|`. This
    /// test pins two orthographic zooms, one on each side of that tolerance:
    /// - zoom A, `upp = 0.25 mm/px` -> `eps = 0.5005 mm`, thickness = `2.0*eps`:
    ///   **the occluded back edge is rejected and only the front edge is
    ///   picked.** This is the behaviour the test guarantees.
    /// - zoom B, `upp = 0.75 mm/px` -> `eps = 1.5016 mm`, thickness =
    ///   `0.67*eps`: the back edge passes the occlusion test, so the rule
    ///   CANNOT separate the faces. The observed wrong picks are pinned below
    ///   as an explicit limit; they are documented tech-debt #9, NOT fixed.
    ///
    /// The oracle decides occlusion with its own ray-vs-triangle depth test and
    /// a numerical tolerance only (`1e-6 mm`), never with the picker's `upp`.
    #[test]
    fn thin_wall_1mm_back_edge_rejected_above_eps_and_limit_documented_below() {
        use bc_viewport_core::scene::{EbomMeta, ImportAudit, InstanceRecord, TreeNode};
        use bc_viewport_fixtures::MeshBuilder;
        use bc_viewport_types::{
            BodyDefId, DiffTag, NodeId, NodeKind, PublishCompleteness, RevisionTag, StepEntityId,
        };

        const THICKNESS_MM: f64 = 1.0;
        const HALF_EXTENT_MM: f64 = 20.0;

        let mut plate = MeshBuilder::new();
        plate.add_box(
            [0.0, 0.0, 0.0],
            [2.0 * HALF_EXTENT_MM, 2.0 * HALF_EXTENT_MM, THICKNESS_MM],
        );
        let bodies = vec![plate.finish(BodyDefId(0), 70_000, Some([0.80, 0.81, 0.83]))];
        let total_faces: u32 = bodies.iter().map(|b| b.face_count() as u32).sum();
        let desc = SceneDesc {
            bodies,
            ebom: EbomMeta {
                publish_completeness: PublishCompleteness::Complete,
                unit_scale_to_mm: 1.0,
                nodes: vec![
                    TreeNode {
                        node_id: NodeId(1),
                        parent: NodeId::NONE,
                        step_entity_id: StepEntityId(950_000),
                        kind: NodeKind::Asm,
                        name: "Thin_Wall".to_owned(),
                    },
                    TreeNode {
                        node_id: NodeId(2),
                        parent: NodeId(1),
                        step_entity_id: StepEntityId(950_001),
                        kind: NodeKind::SolidPart,
                        name: "Plate_1mm".to_owned(),
                    },
                ],
                instances: vec![InstanceRecord {
                    instance_id: InstanceId(1),
                    node_id: NodeId(2),
                    body_def_id: BodyDefId(0),
                    world: Mat4::IDENTITY,
                    is_mirrored: false,
                    rev_tag: RevisionTag::Both,
                    diff_tag: DiffTag::Unchanged,
                    explode_axis: [0.0, 0.0, 0.0],
                }],
            },
            audit: ImportAudit::complete(1, total_faces),
        };
        let scene = store(desc);
        let body = scene.body(BodyDefId(0)).unwrap();
        let front_z = (THICKNESS_MM * 0.5) as f32;
        let back_z = -front_z;

        // Front/back plane edge groups and the y = +20 target lines, derived
        // from the geometry rather than from hard-coded `add_box` indices.
        let group_z = |g: usize| {
            let group = body.edge_groups()[g];
            let segs = &body.edge_segments()
                [group.seg_start as usize..(group.seg_start + group.seg_count) as usize];
            let z = segs[0][0][2];
            let flat = segs.iter().all(|s| s[0][2] == z && s[1][2] == z);
            (z, flat, segs.to_vec())
        };
        let front_groups: Vec<usize> = (0..body.edge_groups().len())
            .filter(|g| {
                let (z, flat, _) = group_z(*g);
                flat && z == front_z
            })
            .collect();
        let back_groups: Vec<usize> = (0..body.edge_groups().len())
            .filter(|g| {
                let (z, flat, _) = group_z(*g);
                flat && z == back_z
            })
            .collect();
        assert_eq!(
            (front_groups.len(), back_groups.len()),
            (4, 4),
            "four x/y edges per face, plus four spanning z edges"
        );
        // The far side of the plate (`y = -20`) is the edge pair this test
        // needs: the ray from a back-face point there towards the camera
        // re-enters the plate and exits through the front face, so the back
        // edge is genuinely occluded, while the front edge at the same `y`
        // stays visible. Both edges stay parallel on screen and are offset
        // perpendicular to their own direction by `thickness * sin(tilt)`.
        let target_line = |groups: &[usize], y: f32| -> usize {
            *groups
                .iter()
                .find(|g| {
                    let (_, _, segs) = group_z(**g);
                    segs.iter().all(|s| s[0][1] == y && s[1][1] == y)
                })
                .expect("one edge group per face runs along x at the target y")
        };
        let front_line = target_line(&front_groups, -HALF_EXTENT_MM as f32);
        let back_line = target_line(&back_groups, -HALF_EXTENT_MM as f32);
        assert_ne!(front_line, back_line);

        // Independent visibility oracle: world triangles of the plate, no BVH.
        let triangles: Vec<[DVec3; 3]> = body
            .indices()
            .chunks_exact(3)
            .map(|ix| {
                std::array::from_fn(|j| {
                    DVec3::from_array(body.positions()[ix[j] as usize].map(f64::from))
                })
            })
            .collect();
        let nearest_surface_t = |ray: Ray| -> f64 {
            let mut best = f64::INFINITY;
            for [a, b, c] in &triangles {
                let (e1, e2) = (*b - *a, *c - *a);
                let pv = ray.dir.cross(e2);
                let det = e1.dot(pv);
                if det.abs() < 1e-12 {
                    continue;
                }
                let inv = 1.0 / det;
                let tv = ray.origin - *a;
                let u = tv.dot(pv) * inv;
                if u < -1e-9 || u > 1.0 + 1e-9 {
                    continue;
                }
                let qv = tv.cross(e1);
                let v = ray.dir.dot(qv) * inv;
                if v < -1e-9 || u + v > 1.0 + 1e-9 {
                    continue;
                }
                let t = e2.dot(qv) * inv;
                if t > 0.0 && t < best {
                    best = t;
                }
            }
            best
        };

        let vp = viewport();
        let clip = ClipPlaneUniform::default();
        // Tilt about X by 10 deg so the two parallel front/back edges stay
        // parallel on screen but are offset PERPENDICULAR to their own screen
        // direction. A tilt about Y would leave them screen-collinear, where
        // the distance metric cannot separate them at all and the depth
        // tie-break always wins; the perpendicular offset is what the `eps`
        // occlusion band actually decides.
        let tilt = 10.0_f64.to_radians();
        let mut camera = CameraCore::default();
        camera.set_basis(
            CameraBasis::from_back_up(DVec3::new(0.0, tilt.sin(), tilt.cos()), DVec3::Z).unwrap(),
        );
        camera.set_center(DVec3::ZERO).unwrap();

        // Projected point of one edge segment closest to the cursor.
        fn snap(
            camera: &CameraCore,
            seg: [DVec3; 2],
            cursor: DVec2,
            vp: ViewportRect,
        ) -> Option<(DVec2, DVec3)> {
            let (Some(pa), Some(pb)) = (
                camera.project_world_to_screen(seg[0], vp),
                camera.project_world_to_screen(seg[1], vp),
            ) else {
                return None;
            };
            let delta = pb.truncate() - pa.truncate();
            let s = if delta.length_squared() == 0.0 {
                0.0
            } else {
                ((cursor - pa.truncate()).dot(delta) / delta.length_squared()).clamp(0.0, 1.0)
            };
            let q = seg[0].lerp(seg[1], s);
            let pixel = camera.project_world_to_screen(q, vp)?.truncate();
            Some((pixel, q))
        }

        // Screen midpoints of the two parallel edges and the unit vector that
        // points from the front edge towards the occluded back edge.
        let front_seg = group_z(front_line).2[0].map(|p| DVec3::from_array(p.map(f64::from)));
        let back_seg = group_z(back_line).2[0].map(|p| DVec3::from_array(p.map(f64::from)));
        let mid = |seg: [DVec3; 2]| (seg[0] + seg[1]) * 0.5;

        for (label, upp, back_edge_separable) in [
            ("thickness = 2.0 eps (separable)", 0.25_f64, true),
            ("thickness = 0.67 eps (below tolerance)", 0.75_f64, false),
        ] {
            let ortho_height = upp * vp.height();
            camera.set_ortho_height(ortho_height).unwrap();
            let bvh = SceneBvh::build(&scene);
            let stand_off = (camera.eye() - DVec3::ZERO).dot(camera.basis().back());
            let eps = 2.0 * upp + 1e-6 * stand_off.abs();
            assert_eq!(
                (THICKNESS_MM * 1.015 > eps),
                back_edge_separable,
                "{label}: the chosen zoom must sit on the intended side of eps"
            );
            let front_pixel = camera.project_world_to_screen(mid(front_seg), vp).unwrap();
            let back_pixel = camera.project_world_to_screen(mid(back_seg), vp).unwrap();
            let towards_back = (back_pixel.truncate() - front_pixel.truncate()).normalize();
            let band_px = (back_pixel.truncate() - front_pixel.truncate()).length();
            println!(
                "{label}: upp={upp} mm/px, ortho_height={ortho_height} mm, eps={eps:.4} mm, projected edge gap={band_px:.3} px"
            );
            assert!(
                band_px > 0.1 && band_px < 6.0,
                "{label}: the two edges must be distinct yet share the pick radius ({band_px} px)"
            );

            // Independent occlusion gap of the back edge (its own pixel ray).
            let back_ray = camera.screen_ray(back_pixel.x, back_pixel.y, vp);
            let (_, back_point) = snap(&camera, back_seg, back_pixel.truncate(), vp).unwrap();
            let back_gap =
                (back_point - back_ray.origin).dot(back_ray.dir) - nearest_surface_t(back_ray);
            assert!(
                back_gap > 100.0 * 1e-6,
                "{label}: the oracle must call the back edge occluded (gap {back_gap} mm)"
            );
            println!(
                "{label}: oracle back-edge occlusion gap={back_gap:.4} mm, eps={eps:.4} mm, gap/eps={:.3}",
                back_gap / eps
            );

            let mut front_picks = 0;
            let mut back_picks = 0;
            for step in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                let cursor = front_pixel.truncate() + towards_back * step;
                let hit = bvh
                    .pick_edge(
                        &scene,
                        cursor.x,
                        cursor.y,
                        PickInputKind::Mouse,
                        vp,
                        &camera,
                        &clip,
                    )
                    .unwrap_or_else(|| panic!("{label}: an edge must be picked at step {step}"));
                assert_eq!(hit.instance_id, InstanceId(1));
                let picked = hit.local_edge_id.unwrap().0 as usize;
                let point = DVec3::from_array(hit.world_point);
                // Invariant that must hold at EVERY zoom: a pick may not lie
                // more than `eps` behind the nearest surface along its own
                // pixel ray. This is the occlusion tolerance.
                let pixel = camera
                    .project_world_to_screen(point, vp)
                    .expect("the picked point projects");
                let ray = camera.screen_ray(pixel.x, pixel.y, vp);
                let gap = (point - ray.origin).dot(ray.dir) - nearest_surface_t(ray);
                assert!(
                    gap <= eps + 1e-9,
                    "{label}: step {step} picked a point {gap} mm behind the nearest surface, beyond eps = {eps} mm"
                );
                if front_groups.contains(&picked) {
                    front_picks += 1;
                } else {
                    assert!(
                        back_groups.contains(&picked),
                        "{label}: unexpected edge group {picked}"
                    );
                    back_picks += 1;
                }
                if step <= 0.0 {
                    // On or in front of the visible edge: the front edge is the
                    // nearest candidate by construction.
                    assert!(
                        front_groups.contains(&picked),
                        "{label}: step {step} must return the front edge, got group {picked}"
                    );
                    assert!((point[2] - f64::from(front_z)).abs() < 1e-9);
                } else if back_edge_separable {
                    // Above the tolerance the occluded back edge is rejected
                    // even though it is the nearest candidate on screen.
                    assert!(
                        front_groups.contains(&picked),
                        "{label}: step {step} must reject the occluded back edge, got group {picked}"
                    );
                }
            }
            println!(
                "{label}: probes=5 front-plane picks={front_picks} back-plane picks={back_picks}"
            );
            if back_edge_separable {
                // GUARANTEE above the tolerance: the occluded back edge is
                // rejected at every probe.
                assert_eq!(back_picks, 0, "{label}: no back-plane pick above eps");
            } else {
                // DOCUMENTED LIMIT, not a fix (open tech-debt #9): below `eps`
                // the occlusion rule cannot separate the planes. The
                // back edge passes the occlusion test and, for a cursor on its
                // side of the midline, is the nearest candidate on screen.
                //
                // Measured with five probes at steps [-2, -1, 0, +1, +2] px
                // across the two edges: the 3 non-positive steps return the
                // front edge and the 2 positive steps (cursor moved onto the
                // back edge's side) return the back edge. Those exact counts are
                // pinned so that any change in this regime is a deliberate,
                // reviewed event rather than silent drift.
                assert_eq!(
                    (front_picks, back_picks),
                    (3, 2),
                    "{label}: the documented sub-tolerance split changed"
                );
                assert_eq!(
                    back_picks + front_picks,
                    5,
                    "{label}: every probe must produce a pick"
                );
            }
        }
    }
}
