// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_core::camera::CameraBasis;
use bc_viewport_fixtures::{spindle_unit_a_rev_c, three_layer_picking_scene};
use bc_viewport_types::{ProjectionMode, RenderFlags};
use glam::{DVec3, DVec4, Vec3};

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
    println!("picking validation errors=0 warnings=0");
}

fn layer_camera() -> CameraCore {
    let mut camera = CameraCore::default();
    camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
    camera.set_center(DVec3::new(1.3, 0.7, 0.0)).unwrap();
    camera.set_ortho_height(120.0).unwrap();
    camera
}

#[test]
fn picking_three_layers_depth() {
    use bc_viewport_fixtures::three_layer::{PICK_RAY_DIRECTION, PICK_RAY_ORIGIN, ray_hits};
    let backend = GpuBackendAdapter::new().expect("hardware GPU required");
    let fixture = three_layer_picking_scene();
    let hits = ray_hits(&fixture.scene, PICK_RAY_ORIGIN, PICK_RAY_DIRECTION);
    let mut scene = SceneStore::new();
    scene.load(fixture.scene).unwrap();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    // Odd extent puts the fixture ray exactly at pixel (640,640)'s centre.
    // The high resolution limits rasterizer subpixel snapping on sloped faces.
    let mut picker = GpuPicker::new(&backend, 1281, 1281).unwrap();
    let camera = layer_camera();
    let viewport = ViewportRect::try_new(1281.0, 1281.0).unwrap();
    for layer in fixture.anchors.front_to_back() {
        picker
            .ensure_current(
                &backend,
                &gpu,
                &scene,
                &camera,
                &ClipPlaneUniform::default(),
            )
            .unwrap();
        let sample = picker.query_pixel(640, 640).unwrap();
        let hit = hits
            .iter()
            .find(|h| h.instance_id == layer.instance_id)
            .unwrap();
        assert_eq!(
            (sample.instance_id, sample.local_face_id),
            (hit.instance_id, hit.local_face_id)
        );
        assert_eq!(
            scene.step_face_id_of(sample.instance_id, sample.local_face_id),
            Some(layer.face_step)
        );
        let ndc = DVec4::new(0.0, 0.0, sample.depth as f64, 1.0);
        let world = camera.view_proj_f64(viewport).inverse() * ndc;
        let z = world.z / world.w;
        let expected_z = PICK_RAY_ORIGIN[2] as f64 - hit.t;
        let next = f32::from_bits(sample.depth.to_bits() + 1);
        let neighbour =
            camera.view_proj_f64(viewport).inverse() * DVec4::new(0.0, 0.0, next as f64, 1.0);
        let ulp_mm = (neighbour.z / neighbour.w - z).abs();
        let error = (z - expected_z).abs();
        println!(
            "layer {} depth reconstruction error={error:.9} mm depth_ulp={ulp_mm:.9} mm",
            layer.instance_id.0
        );
        assert!(error <= ulp_mm, "z={z} expected={expected_z}");
        scene
            .edit_visibility(|v| {
                v.set_selection(&[layer.instance_id]).unwrap();
                v.hide_selected();
            })
            .unwrap();
        gpu.sync_styles(&scene).unwrap();
    }
    picker
        .ensure_current(
            &backend,
            &gpu,
            &scene,
            &camera,
            &ClipPlaneUniform::default(),
        )
        .unwrap();
    assert_eq!(picker.query_pixel(640, 640), None);
    assert_eq!(picker.query_pixel(1281, 640), None);
    assert_eq!(picker.query_pixel(640, 1281), None);
    clean(&backend);
}

struct Triangle {
    a: DVec3,
    e1: DVec3,
    e2: DVec3,
    instance: InstanceId,
    face: LocalFaceId,
    excluded: bool,
}

// Independent reference: source triangles transformed in f64, no GPU batches,
// picking service, acceleration structure, or shader code.
fn triangles(scene: &SceneStore) -> Vec<Triangle> {
    let mut result = Vec::new();
    for record in scene.instances() {
        let flags = scene.visibility().flag(record.instance_id).unwrap();
        if !flags.contains(RenderFlags::VISIBLE) || flags.contains(RenderFlags::GHOST) {
            continue;
        }
        let body = scene.body(record.body_def_id).unwrap();
        let m = record.world.as_dmat4();
        for (indices, face) in body
            .indices()
            .chunks_exact(3)
            .zip(body.tri_local_face_ids())
        {
            let p: Vec<_> = indices
                .iter()
                .map(|&i| {
                    m.transform_point3(Vec3::from_array(body.positions()[i as usize]).as_dvec3())
                })
                .collect();
            result.push(Triangle {
                a: p[0],
                e1: p[1] - p[0],
                e2: p[2] - p[0],
                instance: record.instance_id,
                face: LocalFaceId(*face),
                excluded: flags.contains(RenderFlags::SECTION_EXCLUDE),
            });
        }
    }
    result
}

#[derive(Clone, Copy)]
struct Hit {
    t: f64,
    id: (InstanceId, LocalFaceId),
    depth: f32,
    edge: bool,
}

fn reference(
    triangles: &[Triangle],
    camera: &CameraCore,
    viewport: ViewportRect,
    clip: &ClipPlaneUniform,
    x: u32,
    y: u32,
) -> (Option<(InstanceId, LocalFaceId)>, bool) {
    let ray = camera.screen_ray(x as f64 + 0.5, y as f64 + 0.5, viewport);
    let vp = camera.view_proj_f64(viewport);
    let mut hits = Vec::new();
    for tri in triangles {
        let p = ray.dir.cross(tri.e2);
        let det = tri.e1.dot(p);
        if det == 0.0 {
            continue;
        }
        let s = ray.origin - tri.a;
        let u = s.dot(p) / det;
        let q = s.cross(tri.e1);
        let v = ray.dir.dot(q) / det;
        // Include the narrowly permitted edge neighbourhood on either side.
        if u < -1e-6 || v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = tri.e2.dot(q) / det;
        if t <= 0.0 {
            continue;
        }
        let world = ray.origin + ray.dir * t;
        if !tri.excluded
            && clip
                .planes
                .iter()
                .take(clip.active_count.min(3) as usize)
                .any(|p| {
                    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64).dot(world) + p[3] as f64 > 0.0
                })
        {
            continue;
        }
        let projected = vp * world.extend(1.0);
        let depth = projected.z / projected.w;
        if !(0.0..=1.0).contains(&depth) {
            continue;
        }
        hits.push(Hit {
            t,
            id: (tri.instance, tri.face),
            depth: depth as f32,
            edge: u.abs() <= 1e-6 || v.abs() <= 1e-6 || (1.0 - u - v).abs() <= 1e-6,
        });
    }
    hits.sort_by(|a, b| a.t.total_cmp(&b.t));
    let Some(first) = hits.first() else {
        return (None, false);
    };
    let ambiguous_depth = hits
        .get(1)
        .is_some_and(|second| first.depth.to_bits().abs_diff(second.depth.to_bits()) <= 1);
    (Some(first.id), first.edge || ambiguous_depth)
}

fn compare_grid(
    label: &str,
    backend: &GpuBackendAdapter,
    scene: &SceneStore,
    gpu: &GpuSceneBuffers,
    camera: &CameraCore,
    clip: &ClipPlaneUniform,
) {
    let mut picker = GpuPicker::new(backend, 1280, 720).unwrap();
    assert!(
        picker
            .ensure_current(backend, gpu, scene, camera, clip)
            .unwrap()
    );
    let viewport = ViewportRect::try_new(1280.0, 720.0).unwrap();
    let triangles = triangles(scene);
    let (mut compared, mut excluded, mut background, mut matched) = (0, 0, 0, 0);
    for gy in 0..36 {
        for gx in 0..64 {
            let (x, y) = (gx * 20 + 7, gy * 20 + 9);
            let (expected, exclude) = reference(&triangles, camera, viewport, clip, x, y);
            if exclude {
                excluded += 1;
                continue;
            }
            let actual = picker
                .query_pixel(x, y)
                .map(|s| (s.instance_id, s.local_face_id));
            compared += 1;
            background += u32::from(expected.is_none());
            matched += u32::from(actual == expected);
            assert_eq!(actual, expected, "{label} pixel ({x},{y})");
        }
    }
    println!(
        "picking {label}: compared={compared} matched={matched} excluded={excluded} background={background}"
    );
    assert!(compared >= 2000);
    assert!(background > 0);
    assert!(
        excluded as f64 / 2304.0 <= 0.005,
        "investigate edge/depth exclusions"
    );
    clean(backend);
}

#[test]
fn picking_spindle_brute_force_ortho_and_perspective() {
    let backend = GpuBackendAdapter::new().expect("hardware GPU required");
    let mut scene = SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut camera = CameraCore::default();
    compare_grid(
        "Spindle Home ortho",
        &backend,
        &scene,
        &gpu,
        &camera,
        &ClipPlaneUniform::default(),
    );
    camera.set_projection(ProjectionMode::Perspective);
    compare_grid(
        "Spindle perspective",
        &backend,
        &scene,
        &gpu,
        &camera,
        &ClipPlaneUniform::default(),
    );
}

#[test]
fn picking_eligibility_clip_alpha_mirror() {
    let backend = GpuBackendAdapter::new().expect("hardware GPU required");
    let mut scene = SceneStore::new();
    scene.load(three_layer_picking_scene().scene).unwrap();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let camera = layer_camera();
    let neutral = ClipPlaneUniform::default();
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.hide_selected();
        })
        .unwrap();
    gpu.sync_styles(&scene).unwrap();
    compare_grid("hidden", &backend, &scene, &gpu, &camera, &neutral);
    scene
        .edit_visibility(|v| {
            v.show_all();
            v.set_selection(&[InstanceId(3)]).unwrap();
            v.isolate_ghost();
        })
        .unwrap();
    gpu.sync_styles(&scene).unwrap();
    compare_grid("isolate ghost", &backend, &scene, &gpu, &camera, &neutral);
    scene.edit_visibility(|v| v.show_all()).unwrap();
    gpu.sync_styles(&scene).unwrap();
    let clip = ClipPlaneUniform {
        planes: [[0.0, 0.0, 1.0, 0.0], [0.0; 4], [0.0; 4]],
        active_count: 1,
        ..Default::default()
    };
    compare_grid("active clip", &backend, &scene, &gpu, &camera, &clip);
    gpu.sync_with_alpha(&scene, &[(InstanceId(1), 0.2), (InstanceId(2), 0.4)])
        .unwrap();
    compare_grid(
        "transparent normal clip",
        &backend,
        &scene,
        &gpu,
        &camera,
        &clip,
    );
    compare_grid(
        "transparent no clip",
        &backend,
        &scene,
        &gpu,
        &camera,
        &neutral,
    );
    scene
        .edit_visibility(|v| v.set_section_exclude(&[InstanceId(1), InstanceId(3)], true))
        .unwrap()
        .unwrap();
    gpu.sync_styles(&scene).unwrap();
    compare_grid(
        "SECTION_EXCLUDE closed and open",
        &backend,
        &scene,
        &gpu,
        &camera,
        &clip,
    );
    gpu.sync_with_alpha(&scene, &[(InstanceId(1), 0.2), (InstanceId(2), 0.4)])
        .unwrap();
    compare_grid(
        "transparent including SECTION_EXCLUDE",
        &backend,
        &scene,
        &gpu,
        &camera,
        &clip,
    );
    let mut desc = three_layer_picking_scene().scene;
    desc.ebom.instances[0].world *= glam::Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    desc.ebom.instances[0].is_mirrored = true;
    scene.load(desc).unwrap();
    gpu.sync(&scene).unwrap();
    compare_grid("mirrored", &backend, &scene, &gpu, &camera, &neutral);
}

fn changed(
    label: &str,
    picker: &mut GpuPicker,
    backend: &GpuBackendAdapter,
    gpu: &GpuSceneBuffers,
    scene: &SceneStore,
    camera: &CameraCore,
    clip: &ClipPlaneUniform,
) {
    let expected = picker.render_count() + 1;
    assert!(
        picker
            .ensure_current(backend, gpu, scene, camera, clip)
            .unwrap(),
        "{label}"
    );
    assert_eq!(picker.render_count(), expected, "{label}");
    assert!(
        !picker
            .ensure_current(backend, gpu, scene, camera, clip)
            .unwrap(),
        "{label} repeated"
    );
    assert_eq!(picker.render_count(), expected, "{label} repeated");
    println!("picking cache {label}: render_count={expected}, repeat={expected}");
}

#[test]
fn picking_cache_revisions_and_extent() {
    let backend = GpuBackendAdapter::new().expect("hardware GPU required");
    let mut scene = SceneStore::new();
    scene.load(three_layer_picking_scene().scene).unwrap();
    let mut gpu = GpuSceneBuffers::new(&backend, &scene).unwrap();
    let mut picker = GpuPicker::new(&backend, 129, 129).unwrap();
    assert_eq!(picker.query_pixel(64, 64), None);
    let mut camera = layer_camera();
    let mut clip = ClipPlaneUniform::default();
    changed(
        "initial",
        &mut picker,
        &backend,
        &gpu,
        &scene,
        &camera,
        &clip,
    );
    for _ in 0..10 {
        assert!(
            !picker
                .ensure_current(&backend, &gpu, &scene, &camera, &clip)
                .unwrap()
        );
        assert!(picker.query_pixel(64, 64).is_some());
    }
    assert_eq!(picker.render_count(), 1);
    println!("picking cache ten identical queries: render_count=1");
    let viewport = ViewportRect::try_new(129.0, 129.0).unwrap();
    camera.pan(2.0, 3.0, viewport).unwrap();
    changed("pan", &mut picker, &backend, &gpu, &scene, &camera, &clip);
    camera.zoom_at(64.5, 64.5, 0.9, viewport).unwrap();
    changed("zoom", &mut picker, &backend, &gpu, &scene, &camera, &clip);
    let revision = scene.pick_revision();
    scene
        .edit_visibility(|v| {
            v.set_selection(&[InstanceId(1)]).unwrap();
            v.hide_selected();
        })
        .unwrap();
    assert_ne!(scene.pick_revision(), revision);
    gpu.sync_styles(&scene).unwrap();
    changed(
        "visibility",
        &mut picker,
        &backend,
        &gpu,
        &scene,
        &camera,
        &clip,
    );
    let revision = scene.pick_revision();
    scene.edit_visibility(|v| v.show_all()).unwrap();
    gpu.sync_styles(&scene).unwrap();
    changed(
        "show all",
        &mut picker,
        &backend,
        &gpu,
        &scene,
        &camera,
        &clip,
    );
    assert_ne!(scene.pick_revision(), revision);
    let revision = scene.pick_revision();
    scene.edit_visibility(|v| v.show_all()).unwrap();
    assert_eq!(scene.pick_revision(), revision);
    assert!(
        !picker
            .ensure_current(&backend, &gpu, &scene, &camera, &clip)
            .unwrap()
    );
    assert_eq!(picker.render_count(), 5);
    println!("picking cache no-op visibility: render_count=5 revision unchanged");
    clip.active_count = 1;
    clip.planes[0] = [1.0, 0.0, 0.0, 0.0];
    changed("clip", &mut picker, &backend, &gpu, &scene, &camera, &clip);
    clip.planes[2] = [99.0, 88.0, 77.0, 66.0];
    assert!(
        !picker
            .ensure_current(&backend, &gpu, &scene, &camera, &clip)
            .unwrap()
    );
    assert_eq!(picker.render_count(), 6);
    println!("picking cache inactive clip plane: render_count=6");
    scene.load(three_layer_picking_scene().scene).unwrap();
    assert!(
        picker
            .ensure_current(&backend, &gpu, &scene, &camera, &clip)
            .is_err()
    );
    assert_eq!(picker.render_count(), 6);
    gpu.sync(&scene).unwrap();
    changed(
        "reload",
        &mut picker,
        &backend,
        &gpu,
        &scene,
        &camera,
        &clip,
    );
    picker.resize(&backend, 137, 131).unwrap();
    assert_eq!(picker.query_pixel(64, 64), None);
    changed(
        "extent",
        &mut picker,
        &backend,
        &gpu,
        &scene,
        &camera,
        &clip,
    );
    picker.resize(&backend, 137, 131).unwrap();
    assert!(
        !picker
            .ensure_current(&backend, &gpu, &scene, &camera, &clip)
            .unwrap()
    );
    assert_eq!(picker.render_count(), 8);
    assert!(GpuPicker::new(&backend, 0, 1).is_err());
    assert!(picker.resize(&backend, 1, 0).is_err());
    assert_eq!(picker.render_count(), 8);
    clean(&backend);
}
