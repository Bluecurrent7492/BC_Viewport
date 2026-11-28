// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::{
    camera::{CameraBasis, Ray},
    scene::SceneDesc,
};
use bc_viewport_fixtures::{
    PICK_RAY_DIRECTION, PICK_RAY_ORIGIN, ray_hits, spindle_unit_a_rev_c, stress_assembly_1200,
    three_layer_picking_scene,
};
use bc_viewport_types::{InstanceId, LocalFaceId, NodeId, ProjectionMode, RenderFlags};
use glam::{DVec2, Mat4, Vec3};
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
    let bounds = scene.world_aabb(scene.revision_view());
    let mut camera = CameraCore::default();
    camera.home(&bounds, viewport()).unwrap();
    camera
}

fn top() -> CameraCore {
    let mut camera = CameraCore::default();
    camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
    camera
        .set_center(DVec3::new(1.3_f32 as f64, 0.7_f32 as f64, 0.0))
        .unwrap();
    camera.set_ortho_height(120.0).unwrap();
    camera
}

fn clean(backend: &GpuBackendAdapter) {
    assert_eq!(
        backend.validation.errors(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    assert_eq!(
        backend.validation.warnings(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    println!("service validation errors=0 warnings=0");
}

fn synced(
    backend: &GpuBackendAdapter,
    scene: &SceneStore,
    camera: &CameraCore,
) -> (PickingService, GpuSceneBuffers) {
    let gpu = GpuSceneBuffers::new(backend, scene).unwrap();
    let mut service = PickingService::new(backend, 1280, 720).unwrap();
    service
        .sync(backend, scene, &gpu, camera, &ClipPlaneUniform::default())
        .unwrap();
    (service, gpu)
}

// Independent world-space reference, built from source geometry once. Neither
// the service nor the BVH supplies expected triangle intersections or normals.
struct Triangle {
    a: DVec3,
    ab: DVec3,
    ac: DVec3,
    instance: InstanceId,
    face: LocalFaceId,
}

fn triangles(scene: &SceneStore) -> Vec<Triangle> {
    let mut result = Vec::new();
    for record in scene.instances() {
        let flags = scene.visibility().flag(record.instance_id).unwrap();
        if !flags.contains(RenderFlags::VISIBLE) || flags.contains(RenderFlags::GHOST) {
            continue;
        }
        let body = scene.body(record.body_def_id).unwrap();
        for (i, ix) in body.indices().chunks_exact(3).enumerate() {
            let [a, b, c] = std::array::from_fn(|j| {
                record.world.as_dmat4().transform_point3(DVec3::from_array(
                    body.positions()[ix[j] as usize].map(f64::from),
                ))
            });
            result.push(Triangle {
                a,
                ab: b - a,
                ac: c - a,
                instance: record.instance_id,
                face: LocalFaceId(body.tri_local_face_ids()[i]),
            });
        }
    }
    result
}

fn intersection(tri: &Triangle, ray: Ray) -> Option<(f64, f64, f64)> {
    let h = ray.dir.cross(tri.ac);
    let determinant = tri.ab.dot(h);
    if determinant == 0.0 {
        return None;
    }
    let offset = ray.origin - tri.a;
    let u = offset.dot(h) / determinant;
    let q = offset.cross(tri.ab);
    let v = ray.dir.dot(q) / determinant;
    let t = tri.ac.dot(q) / determinant;
    (t >= 0.0 && u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6).then_some((t, u, v))
}

fn reference(tris: &[Triangle], ray: Ray) -> (Option<(&Triangle, f64)>, bool) {
    let mut best: Option<(&Triangle, f64)> = None;
    let mut boundary = false;
    for tri in tris {
        let Some((t, u, v)) = intersection(tri, ray) else {
            continue;
        };
        boundary |= u.abs() <= 1e-6 || v.abs() <= 1e-6 || (1.0 - u - v).abs() <= 1e-6;
        if u < 0.0 || v < 0.0 || u + v > 1.0 {
            continue;
        }
        if best.is_none_or(|(b, d)| {
            t.total_cmp(&d)
                .then(tri.instance.cmp(&b.instance))
                .then(tri.face.cmp(&b.face))
                .is_lt()
        }) {
            best = Some((tri, t));
        }
    }
    (best, boundary)
}

fn pixels(n: usize) -> impl Iterator<Item = (f64, f64)> {
    (0..n).map(|i| {
        (
            ((i * 733 + 17) % 1280) as f64 + 0.5,
            ((i * 431 + 29) % 720) as f64 + 0.5,
        )
    })
}

#[test]
fn service_gpu_cpu_crosscheck() {
    let start = Instant::now();
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    for (name, desc) in [
        ("three-layer", three_layer_picking_scene().scene),
        ("spindle", spindle_unit_a_rev_c().scene),
    ] {
        let scene = store(desc);
        let bvh = SceneBvh::build(&scene);
        let tris = triangles(&scene);
        let clip = ClipPlaneUniform::default();
        for mode in [ProjectionMode::Ortho, ProjectionMode::Perspective] {
            let mut camera = home(&scene);
            camera.set_projection(mode);
            let (service, _gpu) = synced(&backend, &scene, &camera);
            let mut compared = 0;
            let mut matched = 0;
            let mut excluded = 0;
            let mut background = 0;
            let mut max_error = 0.0_f64;
            let mut max_depth_error = 0.0_f64;
            let mut max_ray_t_error = 0.0_f64;
            let mut face_probes = 0;
            for row in 0..48 {
                for col in 0..48 {
                    let x = ((col as f64 + 0.371) * 1280.0 / 48.0).floor() + 0.5;
                    let y = ((row as f64 + 0.619) * 720.0 / 48.0).floor() + 0.5;
                    let (independent, boundary) =
                        reference(&tris, camera.screen_ray(x, y, viewport()));
                    if boundary {
                        excluded += 1;
                        continue;
                    }
                    let expected = bvh.pick_surface(&scene, x, y, viewport(), &camera, &clip);
                    let hit = service.pick(
                        &scene,
                        x,
                        y,
                        SelectionFilter::Face,
                        PickInputKind::Mouse,
                        &camera,
                        &clip,
                    );
                    compared += 1;
                    assert_eq!(
                        hit.map(|h| (h.instance_id, h.local_face_id)),
                        expected.map(|h| (h.instance_id, h.local_face_id)),
                        "{name} {mode:?} ({x},{y})"
                    );
                    matched += 1;
                    match (hit, expected) {
                        (Some(h), Some(e)) => {
                            let error = DVec3::from_array(h.world_point)
                                .distance(DVec3::from_array(e.world_point));
                            max_error = max_error.max(error);
                            let point_scale = DVec3::from_array(e.world_point).length().max(1.0);
                            assert!(
                                error <= 1e-9 * point_scale,
                                "{name} {mode:?} ({x},{y}) point error={error}"
                            );
                            let ray_t_error = (h.ray_t - e.ray_t).abs();
                            max_ray_t_error = max_ray_t_error.max(ray_t_error);
                            assert!(ray_t_error <= 1e-9 * e.ray_t.abs().max(1.0));
                            let sample = service.gpu.query_pixel(x as u32, y as u32).unwrap();
                            let ndc = glam::DVec4::new(
                                2.0 * x / viewport().width() - 1.0,
                                1.0 - 2.0 * y / viewport().height(),
                                f64::from(sample.depth),
                                1.0,
                            );
                            let homogeneous = camera.view_proj_f64(viewport()).inverse() * ndc;
                            let depth_point = homogeneous.truncate() / homogeneous.w;
                            max_depth_error = max_depth_error
                                .max(depth_point.distance(DVec3::from_array(h.world_point)));
                            assert!(
                                DVec3::from_array(h.world_normal)
                                    .dot(DVec3::from_array(e.world_normal))
                                    >= 1.0 - 1e-9
                            );
                            let (tri, _) = independent.unwrap();
                            assert_eq!(
                                (h.instance_id, h.local_face_id.unwrap()),
                                (tri.instance, tri.face)
                            );
                            let body = scene
                                .body(scene.instance(h.instance_id).unwrap().body_def_id)
                                .unwrap();
                            assert_eq!(
                                body.local_face_of(h.step_face_id.unwrap()),
                                h.local_face_id
                            );
                            let part = service
                                .pick(
                                    &scene,
                                    x,
                                    y,
                                    SelectionFilter::Part,
                                    PickInputKind::TouchOrStylus,
                                    &camera,
                                    &clip,
                                )
                                .unwrap();
                            assert_eq!(part, h);
                            assert_eq!(
                                service.pick(
                                    &scene,
                                    x - 0.4,
                                    y - 0.4,
                                    SelectionFilter::Face,
                                    PickInputKind::Mouse,
                                    &camera,
                                    &clip
                                ),
                                Some(h)
                            );
                            face_probes += 1;
                        }
                        (None, None) => background += 1,
                        _ => unreachable!(),
                    }
                }
            }
            println!(
                "crosscheck {name} {mode:?}: compared={compared} matched={matched} excluded={excluded} background={background} max_point_error_mm={max_error:.12e} max_depth_unprojection_error_mm={max_depth_error:.9} max_ray_t_error={max_ray_t_error:.12e} refine_fallbacks={}",
                service.refine_fallbacks()
            );
            println!(
                "accuracy {name} {mode:?}: Part={face_probes}/{face_probes} Face={face_probes}/{face_probes} ambiguous-skipped={excluded}"
            );
            assert!(compared >= 2000 && face_probes > 0 && background > 0);
        }
    }
    clean(&backend);
    println!(
        "crosscheck wall_seconds={:.3}",
        start.elapsed().as_secs_f64()
    );
}

#[derive(Clone, Copy)]
struct Primitive {
    instance: InstanceId,
    id: u32,
    a: DVec3,
    b: DVec3,
}

fn primitives(scene: &SceneStore, vertex: bool) -> Vec<Primitive> {
    let mut result = Vec::new();
    for record in scene.instances() {
        let body = scene.body(record.body_def_id).unwrap();
        let transform = |p: [f32; 3]| {
            record
                .world
                .as_dmat4()
                .transform_point3(DVec3::from_array(p.map(f64::from)))
        };
        if vertex {
            for (i, v) in body.vertex_anchors().iter().enumerate() {
                result.push(Primitive {
                    instance: record.instance_id,
                    id: i as u32,
                    a: transform(v.position),
                    b: transform(v.position),
                });
            }
        } else {
            for (i, group) in body.edge_groups().iter().enumerate() {
                for segment in &body.edge_segments()
                    [group.seg_start as usize..(group.seg_start + group.seg_count) as usize]
                {
                    result.push(Primitive {
                        instance: record.instance_id,
                        id: i as u32,
                        a: transform(segment[0]),
                        b: transform(segment[1]),
                    });
                }
            }
        }
    }
    result
}

fn visible(tris: &[Triangle], camera: &CameraCore, p: DVec3) -> bool {
    let Some(pixel) = camera.project_world_to_screen(p, viewport()) else {
        return false;
    };
    let ray = camera.screen_ray(pixel.x, pixel.y, viewport());
    let t = (p - ray.origin).dot(ray.dir);
    let depth = (p - camera.eye()).dot(camera.basis().forward());
    let upp = camera.ortho_height() / viewport().height()
        * if camera.projection() == ProjectionMode::Perspective {
            depth / camera.persp_distance()
        } else {
            1.0
        };
    reference(tris, ray)
        .0
        .is_none_or(|(_, nearest)| nearest >= t - 2.0 * upp - 1e-6 * t.abs())
}

#[test]
fn service_four_kinds_snap_accuracy() {
    let start = Instant::now();
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let scene = store(spindle_unit_a_rev_c().scene);
    let camera = home(&scene);
    let tris = triangles(&scene);
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    for vertex in [false, true] {
        let all = primitives(&scene, vertex);
        let projected: Vec<_> = all
            .iter()
            .filter_map(|p| {
                Some((
                    *p,
                    camera.project_world_to_screen(p.a, viewport())?.truncate(),
                    camera.project_world_to_screen(p.b, viewport())?.truncate(),
                ))
            })
            .collect();
        for input in [PickInputKind::Mouse, PickInputKind::TouchOrStylus] {
            let mut tested = 0;
            let mut ambiguous = 0;
            let mut occluded = 0;
            // Evenly spread source probes bound the independent brute-force cost.
            for p in all.iter().step_by((all.len() / 80).max(1)) {
                let midpoint = (p.a + p.b) * 0.5;
                if !visible(&tris, &camera, midpoint) {
                    occluded += 1;
                    continue;
                }
                let center = camera
                    .project_world_to_screen(midpoint, viewport())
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
                        let d = cursor.distance(*a + delta * t);
                        if d <= f64::from(input.radius_px(vertex))
                            && visible(&tris, &camera, other.a.lerp(other.b, t))
                        {
                            candidates.push((d, other.instance, other.id));
                        }
                    }
                    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let Some(first) = candidates.first() else {
                        continue;
                    };
                    if (first.1, first.2) != (p.instance, p.id)
                        || candidates.iter().skip(1).any(|c| {
                            (c.1, c.2) != (first.1, first.2) && (c.0 - first.0).abs() < 1e-7
                        })
                    {
                        ambiguous += 1;
                        continue;
                    }
                    let filter = if vertex {
                        SelectionFilter::Vertex
                    } else {
                        SelectionFilter::Edge
                    };
                    let h = service
                        .pick(&scene, cursor.x, cursor.y, filter, input, &camera, &clip)
                        .unwrap();
                    let id = if vertex {
                        h.local_vertex_id.unwrap().0
                    } else {
                        h.local_edge_id.unwrap().0
                    };
                    assert_eq!((h.instance_id, id), (first.1, first.2));
                    assert!(visible(&tris, &camera, DVec3::from_array(h.world_point)));
                    tested += 1;
                }
            }
            assert!(tested > 0);
            println!(
                "accuracy {} {input:?}: probes={tested} matched={tested} skipped-ambiguous={ambiguous} occluded={occluded}",
                if vertex { "Vertex" } else { "Edge" }
            );
        }
    }
    clean(&backend);
    println!("snap wall_seconds={:.3}", start.elapsed().as_secs_f64());
}

#[test]
fn service_select_other_depth_and_cap() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let fixture = three_layer_picking_scene();
    let expected = ray_hits(&fixture.scene, PICK_RAY_ORIGIN, PICK_RAY_DIRECTION);
    let scene = store(fixture.scene);
    let camera = top();
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let hits = service.select_other_default(&scene, 640.0, 360.0, &camera, &clip);
    assert_eq!(
        hits.iter().map(|h| h.instance_id.0).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let origin_delta =
        camera.screen_ray(640.0, 360.0, viewport()).origin.z - f64::from(PICK_RAY_ORIGIN[2]);
    for h in &hits {
        let e = expected
            .iter()
            .find(|e| e.instance_id == h.instance_id)
            .unwrap();
        assert_eq!(h.local_face_id, Some(e.local_face_id));
        assert!((h.ray_t - origin_delta - e.t).abs() < 1e-6);
    }
    assert!(
        service
            .select_other(&scene, 640.0, 360.0, 0, &camera, &clip)
            .is_empty()
    );
    assert_eq!(
        service.select_other(&scene, 640.0, 360.0, 20, &camera, &clip),
        hits
    );

    let mut desc = three_layer_picking_scene().scene;
    let prototype = desc.ebom.instances[0].clone();
    let node = desc.ebom.nodes[1].clone();
    desc.ebom.instances.clear();
    desc.ebom.nodes.truncate(1);
    for i in 0..10 {
        let mut instance = prototype.clone();
        instance.instance_id = InstanceId(i + 1);
        instance.node_id = NodeId(i + 2);
        instance.world = Mat4::from_translation(Vec3::new(0.0, 0.0, 60.0 - i as f32 * 25.0));
        desc.ebom.instances.push(instance);
        let mut n = node.clone();
        n.node_id = NodeId(i + 2);
        n.step_entity_id = bc_viewport_types::StepEntityId(1_000_000 + i as u64);
        desc.ebom.nodes.push(n);
    }
    let scene = store(desc);
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let eight = service.select_other(&scene, 640.0, 360.0, 20, &camera, &clip);
    assert_eq!(eight.len(), 8);
    assert_eq!(
        eight.iter().map(|h| h.instance_id.0).collect::<Vec<_>>(),
        (1..=8).collect::<Vec<_>>()
    );
    for (i, h) in eight.iter().enumerate() {
        assert!((h.world_point[2] - (70.0 - i as f64 * 25.0)).abs() < 1e-9);
    }
    assert_eq!(
        eight,
        service.select_other_default(&scene, 640.0, 360.0, &camera, &clip)
    );
    clean(&backend);
}

#[test]
fn service_hover_surface_and_background() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    for (desc, layer) in [
        (three_layer_picking_scene().scene, true),
        (spindle_unit_a_rev_c().scene, false),
    ] {
        let scene = store(desc);
        let camera = if layer { top() } else { home(&scene) };
        let tris = triangles(&scene);
        let (service, _gpu) = synced(&backend, &scene, &camera);
        let clip = ClipPlaneUniform::default();
        let (x, y, tri, t) = pixels(2304)
            .find_map(|(x, y)| {
                let (hit, boundary) = reference(&tris, camera.screen_ray(x, y, viewport()));
                if boundary {
                    return None;
                }
                let (tri, t) = hit?;
                (!layer || (tri.instance == InstanceId(1) && tri.face == LocalFaceId(4)))
                    .then_some((x, y, tri, t))
            })
            .unwrap();
        let ray = camera.screen_ray(x, y, viewport());
        let h = service
            .hover_surface_query(&scene, x, y, &camera, &clip)
            .unwrap();
        assert_eq!((h.instance_id, h.local_face_id), (tri.instance, tri.face));
        assert_eq!(
            Some(h.step_face_id),
            scene.step_face_id_of(tri.instance, tri.face)
        );
        let expected_point = ray.origin + t * ray.dir;
        assert!(
            DVec3::from_array(h.world_point).distance(expected_point)
                <= 1e-9 * expected_point.length().max(1.0)
        );
        let mut normal = tri.ab.cross(tri.ac).normalize();
        if normal.dot(ray.dir) > 0.0 {
            normal = -normal;
        }
        assert!(normal.dot(DVec3::from_array(h.world_normal)) >= 1.0 - 1e-9);
        let (bx, by) = pixels(2304)
            .find(|&(x, y)| {
                reference(&tris, camera.screen_ray(x, y, viewport()))
                    .0
                    .is_none()
            })
            .unwrap();
        assert_eq!(
            service.hover_surface_query(&scene, bx, by, &camera, &clip),
            None
        );
    }
    clean(&backend);
}

#[test]
fn service_auto_pivot_lifecycle() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let scene = store(three_layer_picking_scene().scene);
    let mut camera = top();
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let center = scene_center_pivot(&scene);
    let bounds = scene.world_aabb(scene.revision_view());
    assert_eq!(
        center,
        std::array::from_fn(|i| (bounds.min[i] as f64 + bounds.max[i] as f64) * 0.5)
    );
    camera.reset_pivot(DVec3::from_array(center)).unwrap();
    assert_eq!(camera.pivot().point().to_array(), center);
    let hit = service
        .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
        .unwrap();
    assert_eq!(
        service
            .update_auto_pivot(&scene, 640.5, 360.5, &mut camera, &clip)
            .unwrap(),
        PivotUpdate::Updated(hit.world_point)
    );
    assert_eq!(camera.pivot().point().to_array(), hit.world_point);
    assert_eq!(
        service
            .update_auto_pivot(&scene, 0.5, 0.5, &mut camera, &clip)
            .unwrap(),
        PivotUpdate::KeptNoHit
    );
    assert_eq!(camera.pivot().point().to_array(), hit.world_point);
    let locked = DVec3::new(4.0, 5.0, 6.0);
    camera.lock_pivot(locked).unwrap();
    for (x, y) in [(640.5, 360.5), (0.5, 0.5)] {
        assert_eq!(
            service
                .update_auto_pivot(&scene, x, y, &mut camera, &clip)
                .unwrap(),
            PivotUpdate::KeptLocked
        );
        assert_eq!(camera.pivot().point(), locked);
    }
    camera.unlock_pivot();
    assert_eq!(
        service
            .update_auto_pivot(&scene, 640.5, 360.5, &mut camera, &clip)
            .unwrap(),
        PivotUpdate::Updated(hit.world_point)
    );
    assert_eq!(camera.pivot().point().to_array(), hit.world_point);
    clean(&backend);
}

fn stale(
    service: &PickingService,
    scene: &SceneStore,
    camera: &mut CameraCore,
    clip: &ClipPlaneUniform,
) {
    for filter in [
        SelectionFilter::Part,
        SelectionFilter::Face,
        SelectionFilter::Edge,
        SelectionFilter::Vertex,
    ] {
        assert_eq!(
            service.pick(
                scene,
                640.5,
                360.5,
                filter,
                PickInputKind::Mouse,
                camera,
                clip
            ),
            None
        );
    }
    assert_eq!(
        service.hover_surface_query(scene, 640.5, 360.5, camera, clip),
        None
    );
    assert!(
        service
            .select_other_default(scene, 640.5, 360.5, camera, clip)
            .is_empty()
    );
    assert!(
        service
            .update_auto_pivot(scene, 640.5, 360.5, camera, clip)
            .is_err()
    );
}

#[test]
fn service_lazy_invalidation_and_stale_queries() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let desc = three_layer_picking_scene().scene;
    let mut scene = store(desc.clone());
    let mut camera = top();
    let mut clip = ClipPlaneUniform::default();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    stale(&service, &scene, &mut camera, &clip);
    let initial = service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        initial,
        SyncOutcome {
            mesh_bvhs_rebuilt: true,
            instance_bvh_rebuilt: true,
            gpu_pass_rebuilt: true
        }
    );
    println!("lazy initial: mesh=true instance=true gpu=true render_count=1");
    for _ in 0..10 {
        assert_eq!(
            service
                .sync(&backend, &scene, &gpu, &camera, &clip)
                .unwrap(),
            SyncOutcome::default()
        );
        assert!(
            service
                .pick(
                    &scene,
                    640.5,
                    360.5,
                    SelectionFilter::Face,
                    PickInputKind::Mouse,
                    &camera,
                    &clip
                )
                .is_some()
        );
        assert_eq!(service.render_count(), 1);
    }
    println!("lazy unchanged x10: mesh=false instance=false gpu=false render_count=1");
    camera.set_ortho_height(121.0).unwrap();
    stale(&service, &scene, &mut camera, &clip);
    let outcome = service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        outcome,
        SyncOutcome {
            gpu_pass_rebuilt: true,
            ..Default::default()
        }
    );
    assert_eq!(service.render_count(), 2);
    println!("lazy camera: mesh=false instance=false gpu=true render_count=2");
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.hide_selected();
        })
        .unwrap();
    stale(&service, &scene, &mut camera, &clip);
    gpu.sync_styles(&scene).unwrap();
    let outcome = service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        outcome,
        SyncOutcome {
            mesh_bvhs_rebuilt: false,
            instance_bvh_rebuilt: true,
            gpu_pass_rebuilt: true
        }
    );
    assert_eq!(service.render_count(), 3);
    assert_eq!(
        service
            .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
            .unwrap()
            .instance_id,
        InstanceId(2)
    );
    println!("lazy visibility: mesh=false instance=true gpu=true render_count=3");
    scene.load(desc).unwrap();
    stale(&service, &scene, &mut camera, &clip);
    // A failed sync must not resurrect an earlier CPU image.
    assert!(
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .is_err()
    );
    stale(&service, &scene, &mut camera, &clip);
    gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let outcome = service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    // Failed upload validation leaves both levels untouched.
    assert!(outcome.mesh_bvhs_rebuilt && outcome.instance_bvh_rebuilt && outcome.gpu_pass_rebuilt);
    assert_eq!(service.bvh.as_ref().unwrap().mesh_bvh_builds(), 6);
    assert_eq!(service.bvh.as_ref().unwrap().instance_bvh_builds(), 3);
    assert_eq!(service.render_count(), 4);
    println!(
        "lazy reload (including failed upload sync): mesh=true instance=true gpu=true render_count=4"
    );
    clip.active_count = 1;
    clip.planes[0] = [0.0, 0.0, 1.0, -40.0];
    stale(&service, &scene, &mut camera, &clip);
    assert!(
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .unwrap()
            .gpu_pass_rebuilt
    );
    assert_eq!(
        service
            .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
            .unwrap()
            .instance_id,
        InstanceId(2)
    );
    service.resize(&backend, 640, 360).unwrap();
    stale(&service, &scene, &mut camera, &clip);
    assert!(
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .unwrap()
            .gpu_pass_rebuilt
    );
    for (x, y) in [
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (-0.1, 1.0),
        (640.0, 1.0),
        (1.0, 360.0),
    ] {
        assert!(
            service
                .hover_surface_query(&scene, x, y, &camera, &clip)
                .is_none()
        );
    }
    clean(&backend);
}

#[test]
fn service_refinement_clip_and_mirror() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    desc.ebom.instances[0].world *= Mat4::from_scale(Vec3::new(-1.3, 1.0, 1.0));
    desc.ebom.instances[0].is_mirrored = true;
    let mut scene = store(desc);
    let camera = top();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    let mut bvh = SceneBvh::build(&scene);
    for (cut, exempt, expected_id, expected_z) in [
        (None, false, 1, Some(70.0)),
        (Some(60.0), false, 1, Some(50.0)),
        (Some(0.0), false, 2, None),
        (Some(0.0), true, 1, Some(70.0)),
    ] {
        scene
            .edit_visibility(|v| {
                v.set_section_exclude(&[InstanceId(1)], exempt).unwrap();
            })
            .unwrap();
        gpu.sync_styles(&scene).unwrap();
        bvh.refresh(&scene);
        let mut clip = ClipPlaneUniform::default();
        if let Some(z) = cut {
            clip.active_count = 1;
            clip.planes[0] = [0.0, 0.0, 1.0, -z];
        }
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .unwrap();
        let h = service
            .pick(
                &scene,
                640.5,
                360.5,
                SelectionFilter::Face,
                PickInputKind::Mouse,
                &camera,
                &clip,
            )
            .unwrap();
        let expected = bvh
            .pick_surface(&scene, 640.5, 360.5, viewport(), &camera, &clip)
            .unwrap();
        assert_eq!(h.instance_id, InstanceId(expected_id));
        if let Some(z) = expected_z {
            assert!((h.world_point[2] - z).abs() < 1e-9);
        }
        assert!(
            DVec3::from_array(h.world_point).distance(DVec3::from_array(expected.world_point))
                <= 1e-9
        );
        assert!((h.ray_t - expected.ray_t).abs() <= 1e-9);
        assert!(
            DVec3::from_array(h.world_normal).dot(DVec3::from_array(expected.world_normal))
                >= 1.0 - 1e-9
        );
        assert_eq!(service.refine_fallbacks(), 0);
    }
    clean(&backend);
}

#[test]
fn service_refinement_raster_edge_fallback_count() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    // The left edge lies 0.0001 px right of this pixel centre. Raster subpixel
    // snapping includes the centre on the edge; the exact f64 ray misses it.
    desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(20.08335, 0.0, 60.0));
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
    let mut camera = top();
    camera.set_center(DVec3::ZERO).unwrap();
    let (mut service, gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let x = 640.5;
    let y = 360.5;
    assert!(
        SceneBvh::build(&scene)
            .pick_surface(&scene, x, y, viewport(), &camera, &clip)
            .is_none()
    );
    assert_eq!(service.refine_fallbacks(), 0);
    let h = service
        .pick(
            &scene,
            x,
            y,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &camera,
            &clip,
        )
        .unwrap();
    assert_eq!(
        (h.instance_id, h.local_face_id),
        (InstanceId(1), Some(LocalFaceId(4)))
    );
    let sample = service.gpu.query_pixel(x as u32, y as u32).unwrap();
    let ndc = glam::DVec4::new(
        2.0 * x / viewport().width() - 1.0,
        1.0 - 2.0 * y / viewport().height(),
        f64::from(sample.depth),
        1.0,
    );
    let homogeneous = camera.view_proj_f64(viewport()).inverse() * ndc;
    let depth_point = homogeneous.truncate() / homogeneous.w;
    assert_eq!(h.world_point, depth_point.to_array());
    assert_eq!(
        h.ray_t,
        depth_point.distance(camera.screen_ray(x, y, viewport()).origin)
    );
    assert_eq!(h.world_normal, DVec3::Z.to_array());
    assert_eq!(service.refine_fallbacks(), 1);
    let hover = service
        .hover_surface_query(&scene, x, y, &camera, &clip)
        .unwrap();
    assert_eq!(hover.world_point, h.world_point);
    assert_eq!(service.refine_fallbacks(), 2);
    assert!(
        service
            .hover_surface_query(&scene, 0.5, 0.5, &camera, &clip)
            .is_none()
    );
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    service.resize(&backend, 640, 360).unwrap();
    assert_eq!(service.refine_fallbacks(), 2);
    clean(&backend);
}

#[test]
fn service_stale_upload_rejected_without_cache_poisoning() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    for alpha in [false, true] {
        let mut scene = store(three_layer_picking_scene().scene);
        let camera = top();
        let clip = ClipPlaneUniform::default();
        let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
        let overrides = [(InstanceId(1), 0.25)];
        if alpha {
            gpu.sync_with_alpha(&scene, &overrides).unwrap();
        }
        let mut service = PickingService::new(&backend, 1280, 720).unwrap();
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .unwrap();
        let cached = service.gpu.query_pixel(640, 360).unwrap();
        assert_eq!(cached.instance_id, InstanceId(1));
        assert_eq!(service.render_count(), 1);
        scene
            .edit_visibility(|v| {
                v.set_selection(&[InstanceId(1)]).unwrap();
                v.hide_selected();
            })
            .unwrap();
        assert_ne!(gpu.style_revision(), scene.pick_revision());
        assert!(
            service
                .sync(&backend, &scene, &gpu, &camera, &clip)
                .is_err()
        );
        assert_eq!(service.render_count(), 1);
        assert_eq!(service.gpu.query_pixel(640, 360), Some(cached));
        assert!(
            service
                .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
                .is_none()
        );
        if alpha {
            gpu.sync_with_alpha(&scene, &overrides).unwrap();
        } else {
            gpu.sync_styles(&scene).unwrap();
        }
        assert!(
            service
                .sync(&backend, &scene, &gpu, &camera, &clip)
                .unwrap()
                .gpu_pass_rebuilt
        );
        assert_eq!(service.render_count(), 2);
        assert_eq!(
            service
                .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
                .unwrap()
                .instance_id,
            InstanceId(2)
        );
        assert_eq!(
            service
                .sync(&backend, &scene, &gpu, &camera, &clip)
                .unwrap(),
            SyncOutcome::default()
        );
        assert_eq!(service.render_count(), 2);
        println!("stale upload alpha={alpha}: initial=1 rejected=1 corrected=2 unchanged=2");
    }
    clean(&backend);
}

#[test]
fn service_store_identity_with_equal_counters() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let first = store(three_layer_picking_scene().scene);
    let mut desc = three_layer_picking_scene().scene;
    desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(0.0, 0.0, 80.0));
    let second = store(desc);
    assert_eq!(first.generation(), second.generation());
    assert_eq!(first.pick_revision(), second.pick_revision());
    assert_ne!(first.uid(), second.uid());
    let camera = top();
    let clip = ClipPlaneUniform::default();
    let (mut service, mut gpu) = synced(&backend, &first, &camera);
    let old_body = gpu.bodies[0].vertices.clone();
    assert!(
        service
            .hover_surface_query(&second, 640.5, 360.5, &camera, &clip)
            .is_none()
    );
    assert!(
        service
            .select_other_default(&second, 640.5, 360.5, &camera, &clip)
            .is_empty()
    );
    assert!(
        service
            .sync(&backend, &second, &gpu, &camera, &clip)
            .is_err()
    );
    assert_eq!(service.render_count(), 1);
    assert!(
        gpu.sync_with_alpha(&second, &[(InstanceId(1), 0.25)])
            .unwrap()
    );
    assert_eq!(gpu.store_uid(), second.uid());
    assert_ne!(gpu.bodies[0].vertices, old_body);
    let outcome = service
        .sync(&backend, &second, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        outcome,
        SyncOutcome {
            mesh_bvhs_rebuilt: true,
            instance_bvh_rebuilt: true,
            gpu_pass_rebuilt: true
        }
    );
    let hit = service
        .hover_surface_query(&second, 640.5, 360.5, &camera, &clip)
        .unwrap();
    assert!((hit.world_point[2] - 90.0).abs() < 1e-9);
    assert!(
        (service.select_other_default(&second, 640.5, 360.5, &camera, &clip)[0].world_point[2]
            - 90.0)
            .abs()
            < 1e-9
    );
    assert_eq!(service.render_count(), 2);
    let second_body = gpu.bodies[0].vertices.clone();
    assert!(gpu.sync_styles(&first).unwrap());
    assert_ne!(gpu.bodies[0].vertices, second_body);
    assert!(
        service
            .sync(&backend, &first, &gpu, &camera, &clip)
            .unwrap()
            .mesh_bvhs_rebuilt
    );
    assert_eq!(service.render_count(), 3);
    println!(
        "store identity equal counters: first=1 rejected_other_upload=1 second=2 first_again=3"
    );
    clean(&backend);
}

#[test]
fn service_equal_depth_alpha_routing_is_stable() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    let mut builder = bc_viewport_fixtures::MeshBuilder::new();
    builder.add_box([0.0; 3], [40.0, 40.0, 20.0]);
    desc.bodies[1] = builder.finish(bc_viewport_types::BodyDefId(1), 80_000, None);
    desc.audit = bc_viewport_core::scene::ImportAudit::complete(
        desc.bodies.len() as u32,
        desc.bodies.iter().map(|b| b.face_count() as u32).sum(),
    );
    desc.ebom.instances[1].world = desc.ebom.instances[0].world;
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(3)]).unwrap();
            v.hide_selected();
        })
        .unwrap();
    let camera = top();
    let clip = ClipPlaneUniform::default();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut before = GpuPicker::new(&backend, 1280, 720).unwrap();
    before
        .ensure_current(&backend, &gpu, &scene, &camera, &clip)
        .unwrap();
    let expected = before.query_pixel(640, 360).unwrap();
    gpu.sync_with_alpha(&scene, &[(InstanceId(1), 0.25)])
        .unwrap();
    // A cached image remains valid, but a fresh pass must agree as well.
    assert!(
        !before
            .ensure_current(&backend, &gpu, &scene, &camera, &clip)
            .unwrap()
    );
    let mut after = GpuPicker::new(&backend, 1280, 720).unwrap();
    after
        .ensure_current(&backend, &gpu, &scene, &camera, &clip)
        .unwrap();
    assert_eq!(after.query_pixel(640, 360), Some(expected));
    clean(&backend);
}

#[test]
fn service_inactive_clip_planes_and_checked_viewport() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let scene = store(three_layer_picking_scene().scene);
    let camera = top();
    let mut clip = ClipPlaneUniform::default();
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    let wrong = ViewportRect::try_new(640.0, 720.0).unwrap();
    assert!(
        service
            .sync_with_viewport(&backend, &scene, &gpu, &camera, &clip, wrong)
            .is_err()
    );
    assert_eq!(service.render_count(), 0);
    service
        .sync_with_viewport(&backend, &scene, &gpu, &camera, &clip, viewport())
        .unwrap();
    let hit = service
        .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
        .unwrap();
    clip.planes[0] = [0.0, 0.0, 1.0, -40.0];
    clip.planes[2] = [1.0, 0.0, 0.0, -100.0];
    assert_eq!(
        service.hover_surface_query(&scene, 640.5, 360.5, &camera, &clip),
        Some(hit)
    );
    assert_eq!(
        service
            .sync(&backend, &scene, &gpu, &camera, &clip)
            .unwrap(),
        SyncOutcome::default()
    );
    assert!(
        service
            .sync_with_viewport(&backend, &scene, &gpu, &camera, &clip, wrong)
            .is_err()
    );
    assert_eq!(service.render_count(), 1);
    assert_eq!(
        service.hover_surface_query(&scene, 640.5, 360.5, &camera, &clip),
        Some(hit)
    );
    clip.active_count = 1;
    assert!(
        service
            .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
            .is_none()
    );
    clean(&backend);
}

#[test]
fn service_refinement_respects_raster_near_plane_for_same_face() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    let mut builder = bc_viewport_fixtures::MeshBuilder::new();
    // An off-cursor open patch supplies the sheet's topological edge metadata.
    builder.add_arc_sheet(1000.0, 1001.0, 1.0, -2.0, -1.0, 1);
    for z in [200.0, 50.0, -200.0] {
        let n = [0.0, 0.0, 1.0];
        builder.tri(
            [-10.0, -10.0, z],
            [10.0, -10.0, z],
            [0.0, 10.0, z],
            n,
            n,
            n,
            0,
        );
    }
    desc.bodies[2] = builder.finish(bc_viewport_types::BodyDefId(2), 90_000, None);
    desc.ebom.instances[2].world = Mat4::IDENTITY;
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(3)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
    let mut camera = top();
    camera.set_center(DVec3::ZERO).unwrap();
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let hit = service
        .pick(
            &scene,
            640.5,
            360.5,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &camera,
            &clip,
        )
        .unwrap();
    assert_eq!(
        (hit.instance_id, hit.local_face_id),
        (InstanceId(3), Some(LocalFaceId(0)))
    );
    assert!((hit.world_point[2] - 50.0).abs() < 1e-9);
    assert_eq!(service.refine_fallbacks(), 0);
    assert_eq!(
        Some(hit),
        SceneBvh::build(&scene).pick_surface(&scene, 640.5, 360.5, viewport(), &camera, &clip)
    );
    clean(&backend);
}

#[test]
fn service_near_clipped_intersection_does_not_suppress_edge_fallback() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    let mut builder = bc_viewport_fixtures::MeshBuilder::new();
    builder.add_box([0.0; 3], [40.0, 40.0, 20.0]);
    // Same face as the box top, but this tilted triangle is entirely pre-near.
    let n = [-1.0, 0.0, 1.0];
    builder.tri(
        [-30.0, -10.0, 140.0],
        [-10.0, -10.0, 160.0],
        [-20.0, 10.0, 150.0],
        n,
        n,
        n,
        4,
    );
    desc.bodies[0] = builder.finish(bc_viewport_types::BodyDefId(0), 70_000, None);
    // Reuse the subpixel edge construction: GPU covers this centre, f64 misses.
    desc.ebom.instances[0].world = Mat4::from_translation(Vec3::new(20.08335, 0.0, 60.0));
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
    let mut camera = top();
    camera.set_center(DVec3::ZERO).unwrap();
    let (service, _gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let x = 640.5;
    let y = 360.5;
    let sample = service
        .gpu
        .query_pixel(640, 360)
        .expect("raster covers the in-range box edge");
    assert_eq!(
        (sample.instance_id, sample.local_face_id),
        (InstanceId(1), LocalFaceId(4))
    );
    assert!(
        SceneBvh::build(&scene)
            .pick_surface(&scene, x, y, viewport(), &camera, &clip)
            .is_none()
    );
    let tris = triangles(&scene);
    let ray = camera.screen_ray(x, y, viewport());
    let intersections: Vec<_> = tris
        .iter()
        .filter(|tri| tri.face == LocalFaceId(4))
        .filter_map(|tri| intersection(tri, ray))
        .filter(|&(_, u, v)| u >= 0.0 && v >= 0.0 && u + v <= 1.0)
        .collect();
    assert!(!intersections.is_empty());
    assert!(
        intersections
            .iter()
            .all(|&(t, _, _)| !within_depth_interval(&camera, ray.origin + ray.dir * t))
    );
    let hit = service
        .pick(
            &scene,
            x,
            y,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &camera,
            &clip,
        )
        .expect("near-clipped triangle must not suppress the in-range raster-edge fallback");
    assert!(within_depth_interval(
        &camera,
        DVec3::from_array(hit.world_point)
    ));
    assert!((hit.world_point[2] - 70.0).abs() < 1e-3);
    assert_eq!(hit.world_normal, DVec3::Z.to_array());
    assert_eq!(service.refine_fallbacks(), 1);
    assert_eq!(service.refine_rejections(), 0);
    clean(&backend);
}

#[test]
fn service_rejects_fallback_when_face_has_no_in_range_triangle() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let mut desc = three_layer_picking_scene().scene;
    let mut builder = bc_viewport_fixtures::MeshBuilder::new();
    builder.add_arc_sheet(1000.0, 1001.0, 1.0, -2.0, -1.0, 1);
    // f32 world addition rounds z back to the near plane; f64 geometry is
    // wholly pre-near. The unrelated metadata patch belongs to a different face.
    let n = [0.0, 0.0, 1.0];
    builder.tri(
        [-10.0, -10.0, 1e-6],
        [10.0, -10.0, 1e-6],
        [0.0, 10.0, 1e-6],
        n,
        n,
        n,
        1,
    );
    desc.bodies[2] = builder.finish(bc_viewport_types::BodyDefId(2), 90_000, None);
    desc.audit = bc_viewport_core::scene::ImportAudit::complete(
        desc.bodies.len() as u32,
        desc.bodies.iter().map(|b| b.face_count() as u32).sum(),
    );
    desc.ebom.instances[2].world = Mat4::from_translation(Vec3::new(0.0, 0.0, 180.0));
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(3)]).unwrap();
            v.isolate_hide();
        })
        .unwrap();
    let mut camera = top();
    camera.set_center(DVec3::ZERO).unwrap();
    let (mut service, gpu) = synced(&backend, &scene, &camera);
    let clip = ClipPlaneUniform::default();
    let sample = service
        .gpu
        .query_pixel(640, 360)
        .expect("f32 raster covers the near-plane triangle");
    assert_eq!(
        (sample.instance_id, sample.local_face_id),
        (InstanceId(3), LocalFaceId(1))
    );
    assert_eq!(service.refine_rejections(), 0);
    assert!(
        service
            .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
            .is_none()
    );
    assert_eq!(service.refine_rejections(), 1);
    assert_eq!(service.refine_fallbacks(), 0);
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    service.resize(&backend, 640, 360).unwrap();
    assert_eq!(service.refine_rejections(), 1);
    clean(&backend);
}

#[test]
fn service_section_clipped_triangle_cannot_supply_fallback_normal() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let (scene, camera, clip) = section_fallback_fixture(false, false);
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        service.gpu.query_pixel(640, 360).unwrap().local_face_id,
        LocalFaceId(1)
    );
    let hit = service
        .pick(
            &scene,
            640.5,
            360.5,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &camera,
            &clip,
        )
        .unwrap();
    assert_eq!(
        hit.world_normal,
        DVec3::Z.to_array(),
        "wholly section-clipped triangle must not win fallback ranking"
    );
    assert_eq!(service.refine_fallbacks(), 1);
    assert_eq!(service.refine_rejections(), 0);
    clean(&backend);
}

#[test]
fn service_section_exclude_keeps_nearer_fallback_triangle_eligible() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let (scene, camera, clip) = section_fallback_fixture(true, false);
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    let hit = service
        .pick(
            &scene,
            640.5,
            360.5,
            SelectionFilter::Face,
            PickInputKind::Mouse,
            &camera,
            &clip,
        )
        .unwrap();
    assert_eq!(hit.world_normal, DVec3::X.to_array());
    assert_eq!(service.refine_fallbacks(), 1);
    assert_eq!(service.refine_rejections(), 0);
    clean(&backend);
}

#[test]
fn service_fully_section_clipped_face_rejects_fallback() {
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let (scene, camera, clip) = section_fallback_fixture(false, true);
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    assert_eq!(
        service.gpu.query_pixel(640, 360).unwrap().local_face_id,
        LocalFaceId(1)
    );
    assert!(
        service
            .hover_surface_query(&scene, 640.5, 360.5, &camera, &clip)
            .is_none()
    );
    assert_eq!(service.refine_fallbacks(), 0);
    assert_eq!(service.refine_rejections(), 1);
    clean(&backend);
}

fn section_fallback_fixture(
    exempt: bool,
    all_clipped: bool,
) -> (SceneStore, CameraCore, ClipPlaneUniform) {
    let mut desc = three_layer_picking_scene().scene;
    let mut builder = bc_viewport_fixtures::MeshBuilder::new();
    builder.add_arc_sheet(1000.0, 1001.0, 1.0, -2.0, -1.0, 1);
    let pixel_x = 0.5 / 6.0;
    let translation = (pixel_x + 1e-5) as f32;
    // The visible triangle's left edge is ~1e-5 mm beyond the exact ray.
    // f32 addition drops this tiny local offset, retaining GPU edge coverage.
    let edge = 1e-9;
    let z = [0.0, 0.0, 1.0];
    builder.tri(
        [edge, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [edge, 1.0, 0.0],
        z,
        z,
        z,
        1,
    );
    // This vertical triangle misses the ray but is only sqrt(2)*1e-6 mm
    // from its depth-unprojected point, closer than the visible triangle.
    let nearer_x = if all_clipped {
        edge
    } else {
        pixel_x + 1e-6 - f64::from(translation)
    };
    let x = [1.0, 0.0, 0.0];
    builder.tri(
        [nearer_x, -1.0, 1e-6],
        [nearer_x, 1.0, 1e-6],
        [nearer_x, 0.0, 1.0],
        x,
        x,
        x,
        1,
    );
    desc.bodies[2] = builder.finish(bc_viewport_types::BodyDefId(2), 90_000, None);
    desc.audit = bc_viewport_core::scene::ImportAudit::complete(
        desc.bodies.len() as u32,
        desc.bodies.iter().map(|b| b.face_count() as u32).sum(),
    );
    desc.ebom.instances[2].world = Mat4::from_translation(Vec3::new(translation, 0.0, 0.0));
    let mut scene = store(desc);
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(3)]).unwrap();
            v.isolate_hide();
            v.set_section_exclude(&[InstanceId(3)], exempt).unwrap();
        })
        .unwrap();
    let mut camera = top();
    camera.set_center(DVec3::ZERO).unwrap();
    let mut clip = ClipPlaneUniform {
        active_count: 1,
        ..Default::default()
    };
    clip.planes[0] = if all_clipped {
        // All f64 vertices are strictly beyond this plane, although the GPU
        // rounds the left edge onto it and covers the pixel on that edge.
        [1.0, 0.0, 0.0, -translation]
    } else {
        [-1.0, 0.0, 0.0, (pixel_x + 5e-6) as f32]
    };
    (scene, camera, clip)
}

#[test]
fn service_stress_latency() {
    let wall = Instant::now();
    let backend = GpuBackendAdapter::new().expect("Metal GPU required; never skip");
    let scene = store(stress_assembly_1200().scene);
    let camera = home(&scene);
    let clip = ClipPlaneUniform::default();
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut service = PickingService::new(&backend, 1280, 720).unwrap();
    let start = Instant::now();
    service
        .sync(&backend, &scene, &gpu, &camera, &clip)
        .unwrap();
    println!(
        "stress sync_ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    for family in ["Face", "SelectOther8", "Edge", "Vertex", "Hover"] {
        let mut times = Vec::with_capacity(1000);
        for (x, y) in pixels(1000) {
            let start = Instant::now();
            match family {
                "SelectOther8" => {
                    std::hint::black_box(service.select_other(&scene, x, y, 8, &camera, &clip));
                }
                "Hover" => {
                    std::hint::black_box(service.hover_surface_query(&scene, x, y, &camera, &clip));
                }
                _ => {
                    let filter = match family {
                        "Face" => SelectionFilter::Face,
                        "Edge" => SelectionFilter::Edge,
                        _ => SelectionFilter::Vertex,
                    };
                    std::hint::black_box(service.pick(
                        &scene,
                        x,
                        y,
                        filter,
                        PickInputKind::Mouse,
                        &camera,
                        &clip,
                    ));
                }
            }
            times.push(start.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "latency {family} n=1000 us: p50={:.3} p95={:.3} p99={:.3} max={:.3}",
            times[499], times[949], times[989], times[999]
        );
    }
    clean(&backend);
    println!("stress refine_fallbacks={}", service.refine_fallbacks());
    println!("stress refine_rejections={}", service.refine_rejections());
    println!("stress wall_seconds={:.3}", wall.elapsed().as_secs_f64());
}
