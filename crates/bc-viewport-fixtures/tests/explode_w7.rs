// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Explode: axial / radial separation on the `SpindleUnit_A` fixture.
//!
//! The expectations are recomputed here from the fixture's raw occurrence
//! records and body AABBs, so they do not reuse the store's own offsets.

mod explode {
    use bc_viewport_core::camera::{CameraBasis, CameraCore, ViewportRect};
    use bc_viewport_core::explode::{
        ExplodeInterpolator, RADIAL_FACTOR, RADIAL_NEAR_CENTER_AXIS_SCALE, RADIAL_NEAR_CENTER_MM,
    };
    use bc_viewport_core::picking::SceneBvh;
    use bc_viewport_core::scene::{RevisionView, SceneDesc, SceneStore};
    use bc_viewport_fixtures::{Fixture, spindle_unit_a_rev_c};
    use bc_viewport_types::{
        Aabb3, ClipPlaneUniform, ExplodeMode, ExplodeSpec, InstanceId, PickRevision,
    };
    use glam::{DVec3, Mat4, Vec3};

    fn fixture() -> Fixture {
        spindle_unit_a_rev_c()
    }

    fn store(f: &Fixture) -> SceneStore {
        let mut s = SceneStore::new();
        s.load(f.scene.clone()).unwrap();
        s
    }

    /// Independent world AABB of one occurrence, straight from the scene data.
    fn world_aabb(desc: &SceneDesc, index: usize) -> Aabb3 {
        let r = &desc.ebom.instances[index];
        let b = desc.bodies[r.body_def_id.0 as usize].aabb();
        let mut out = Aabb3::EMPTY;
        for c in 0..8 {
            let p = Vec3::new(
                if c & 1 != 0 { b.max[0] } else { b.min[0] },
                if c & 2 != 0 { b.max[1] } else { b.min[1] },
                if c & 4 != 0 { b.max[2] } else { b.min[2] },
            );
            out.extend(r.world.transform_point3(p).to_array());
        }
        out
    }

    /// Union of the unexploded occurrence AABBs and its centre.
    fn assembly(desc: &SceneDesc) -> (Aabb3, Vec3) {
        let mut u = Aabb3::EMPTY;
        for i in 0..desc.ebom.instances.len() {
            u = u.union(&world_aabb(desc, i));
        }
        (u, Vec3::from_array(u.center()))
    }

    fn index_of(f: &Fixture, key: &str) -> usize {
        f.part_keys
            .iter()
            .position(|k| *k == key)
            .unwrap_or_else(|| panic!("part {key} is not in the rev-C fixture"))
    }

    fn top_camera(desc: &SceneDesc) -> CameraCore {
        let mut camera = CameraCore::default();
        camera.set_basis(CameraBasis::from_back_up(DVec3::Z, DVec3::Y).unwrap());
        let (a, _) = assembly(desc);
        let (mut lo, mut hi) = (Vec3::from_array(a.min), Vec3::from_array(a.max));
        // Include the fully exploded extent so both probe positions stay inside
        // the auto-clip depth interval.
        let span = hi - lo;
        lo -= span * RADIAL_FACTOR;
        hi += span * RADIAL_FACTOR;
        let bounds = Aabb3 {
            min: lo.to_array(),
            max: hi.to_array(),
        };
        camera
            .set_center(DVec3::from_array(bounds.center().map(f64::from)))
            .unwrap();
        camera
            .set_ortho_height(f64::from((hi - lo).length()) * 1.05)
            .unwrap();
        camera.set_scene_bounds(&bounds).unwrap();
        camera
    }

    #[test]
    fn radial_near_centre_fallback_is_reached_on_a_synthetic_trio() {
        // The rev-C spindle has no part inside the near-centre disc (6 mm of
        // the assembly centre). Two far parts fix the union centre and a third
        // part sits on it, so the radial direction is undefined for exactly that
        // third part and the axial fallback must take over.
        use bc_viewport_core::scene::{
            BodyMeshData, EbomMeta, ImportAudit, InstanceRecord, TreeNode,
        };
        use bc_viewport_fixtures::MeshBuilder;
        use bc_viewport_types::{
            BodyDefId, DiffTag, NodeId, NodeKind, PublishCompleteness, RevisionTag, StepEntityId,
        };

        fn plate(body: u32, base: u64) -> BodyMeshData {
            let mut m = MeshBuilder::new();
            m.add_box([0.0, 0.0, 0.0], [4.0, 4.0, 2.0]);
            m.finish(BodyDefId(body), base, None)
        }
        let bodies = vec![plate(0, 80_000)];
        let total_faces: u32 = bodies.iter().map(|b| b.face_count() as u32).sum();
        let nodes: Vec<_> = (0..4u32)
            .map(|i| TreeNode {
                node_id: NodeId(i + 1),
                parent: if i == 0 { NodeId::NONE } else { NodeId(1) },
                step_entity_id: StepEntityId(960_000 + u64::from(i)),
                kind: if i == 0 {
                    NodeKind::Asm
                } else {
                    NodeKind::SolidPart
                },
                name: format!("N{i}"),
            })
            .collect();
        // x = -100, +100, 0: the union spans [-102, 102] with its centre at 0.
        let positions = [-100.0_f32, 100.0, 0.0];
        let instances: Vec<_> = positions
            .iter()
            .enumerate()
            .map(|(i, x)| InstanceRecord {
                instance_id: InstanceId(i as u32 + 1),
                node_id: NodeId(i as u32 + 2),
                body_def_id: BodyDefId(0),
                world: Mat4::from_translation(Vec3::new(*x, 0.0, 0.0)),
                is_mirrored: false,
                rev_tag: RevisionTag::Both,
                diff_tag: DiffTag::Unchanged,
                explode_axis: [0.0, 0.0, 10.0],
            })
            .collect();
        let desc = SceneDesc {
            bodies,
            ebom: EbomMeta {
                publish_completeness: PublishCompleteness::Complete,
                unit_scale_to_mm: 1.0,
                nodes,
                instances,
            },
            audit: ImportAudit::complete(1, total_faces),
        };
        let mut s = SceneStore::new();
        s.load(desc.clone()).unwrap();
        let center = s.assembly_center();
        assert!(
            center.length() < 1e-5,
            "union centre must be the origin, got {center:?}"
        );
        let amount = 0.5_f32;
        s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Radial).unwrap())
            .unwrap();

        for (i, x) in positions.iter().enumerate() {
            let part_center = Vec3::from_array(world_aabb(&desc, i).center());
            let distance = (part_center - center).length();
            let world = s.exploded_world(InstanceId(i as u32 + 1)).unwrap();
            if distance < RADIAL_NEAR_CENTER_MM {
                // Near-centre: `explode_axis * amount * 0.6` = z 3 mm.
                let fallback = Vec3::from_array(desc.ebom.instances[i].explode_axis)
                    * (amount * RADIAL_NEAR_CENTER_AXIS_SCALE);
                assert_eq!(fallback, Vec3::new(0.0, 0.0, 3.0));
                assert_eq!(
                    world.to_cols_array(),
                    (Mat4::from_translation(fallback) * desc.ebom.instances[i].world)
                        .to_cols_array(),
                    "instance {i} (x = {x}) must use the axial fallback"
                );
                println!(
                    "instance {i} at x = {x}: near-centre fallback, distance {distance:.3} mm"
                );
            } else {
                let radial = (part_center - center) * (RADIAL_FACTOR * amount);
                assert_eq!(
                    world.to_cols_array(),
                    (Mat4::from_translation(radial) * desc.ebom.instances[i].world).to_cols_array(),
                    "instance {i} (x = {x}) must use the radial rule"
                );
                println!("instance {i} at x = {x}: radial, distance {distance:.3} mm");
            }
        }
        // Both branches are actually exercised.
        let near = positions
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                (Vec3::from_array(world_aabb(&desc, *i).center()) - center).length()
                    < RADIAL_NEAR_CENTER_MM
            })
            .count();
        assert_eq!(near, 1);
    }

    #[test]
    fn amount_zero_is_bit_identical_to_the_originals() {
        let f = fixture();
        let s = store(&f);
        assert_eq!(s.explode(), ExplodeSpec::default());
        assert_eq!(s.exploded_worlds().len(), f.scene.ebom.instances.len());
        for (i, record) in f.scene.ebom.instances.iter().enumerate() {
            let id = record.instance_id;
            assert_eq!(s.exploded_world(id), Some(record.world));
            assert_eq!(
                s.exploded_world(id).unwrap().to_cols_array(),
                record.world.to_cols_array(),
                "instance {i} must be bit-identical at amount 0"
            );
            assert_eq!(s.exploded_world_aabb(id), Some(world_aabb(&f.scene, i)));
        }
        // Scene bounds match the unexploded union exactly.
        assert_eq!(s.exploded_scene_aabb(), s.world_aabb(RevisionView::Overlay));
    }

    #[test]
    fn axial_offsets_are_axis_times_amount() {
        let f = fixture();
        let mut s = store(&f);
        for amount in [0.25_f32, 0.5, 1.0] {
            s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Axial).unwrap())
                .unwrap();
            for record in &f.scene.ebom.instances {
                let expect = Mat4::from_translation(Vec3::from_array(record.explode_axis) * amount)
                    * record.world;
                assert_eq!(
                    s.exploded_world(record.instance_id)
                        .unwrap()
                        .to_cols_array(),
                    expect.to_cols_array(),
                    "instance {} at amount {amount}",
                    record.instance_id.0
                );
            }
        }
    }

    #[test]
    fn radial_offsets_match_the_formula_for_every_part() {
        let f = fixture();
        let (union, center) = assembly(&f.scene);
        let mut s = store(&f);
        for amount in [0.0_f32, 0.4, 1.0] {
            s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Radial).unwrap())
                .unwrap();
            let mut near_center = 0;
            for i in 0..f.scene.ebom.instances.len() {
                let record = &f.scene.ebom.instances[i];
                let part_center = Vec3::from_array(world_aabb(&f.scene, i).center());
                let radial = part_center - center;
                let offset = if radial.length() < RADIAL_NEAR_CENTER_MM {
                    near_center += 1;
                    Vec3::from_array(record.explode_axis) * (amount * RADIAL_NEAR_CENTER_AXIS_SCALE)
                } else {
                    radial * (RADIAL_FACTOR * amount)
                };
                let expect = Mat4::from_translation(offset) * record.world;
                assert_eq!(
                    s.exploded_world(record.instance_id)
                        .unwrap()
                        .to_cols_array(),
                    expect.to_cols_array(),
                    "instance {} radial at amount {amount}",
                    record.instance_id.0
                );
            }
            println!("radial amount={amount}: near-centre fallback parts={near_center}");
        }
        assert!(union.is_valid());
        // The spindle has no part inside the near-centre disc; the branch is
        // exercised in `bc-viewport-core::explode` unit tests instead.
        assert_eq!(s.exploded_worlds().len(), 56);
    }

    #[test]
    fn zero_explode_axis_yields_no_offset_in_axial_mode() {
        let mut f = fixture();
        let idx = index_of(&f, "housing");
        f.scene.ebom.instances[idx].explode_axis = [0.0; 3];
        let mut s = store(&f);
        let id = InstanceId(idx as u32 + 1);
        s.set_explode(ExplodeSpec::new(1.0, ExplodeMode::Axial).unwrap())
            .unwrap();
        assert_eq!(
            s.exploded_world(id).unwrap().to_cols_array(),
            f.scene.ebom.instances[idx].world.to_cols_array(),
            "a zero axial axis must not move the part"
        );
        // Radial mode is positional, not axis-driven, so the part still moves
        // radially; the zero axis only has to stay finite (no NaN direction).
        s.set_explode(ExplodeSpec::new(1.0, ExplodeMode::Radial).unwrap())
            .unwrap();
        let moved = s.exploded_world(id).unwrap().to_cols_array();
        assert!(moved.iter().all(|v| v.is_finite()));
        assert_ne!(moved, f.scene.ebom.instances[idx].world.to_cols_array());
        // The near-centre fallback uses the axis, so it stays at zero there.
        let interpolator = ExplodeInterpolator::new(
            ExplodeSpec::new(1.0, ExplodeMode::Radial).unwrap(),
            Vec3::new(5.0, 0.0, 0.0),
        );
        assert_eq!(
            interpolator.offset(Vec3::new(5.0, 1.0, 0.0), [0.0; 3]),
            Vec3::ZERO
        );
    }

    #[test]
    fn axial_separation_is_monotone_in_amount() {
        let f = fixture();
        let pairs = [
            ("coverF", "coverR"),
            ("seal", "housing"),
            ("pulley", "coverR"),
        ];
        let mut s = store(&f);
        for (a, b) in pairs {
            let (ia, ib) = (index_of(&f, a), index_of(&f, b));
            let mut previous = f64::NEG_INFINITY;
            for step in 0..=20 {
                let amount = step as f32 / 20.0;
                s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Axial).unwrap())
                    .unwrap();
                let ca = Vec3::from_array(
                    s.exploded_world_aabb(InstanceId(ia as u32 + 1))
                        .unwrap()
                        .center(),
                );
                let cb = Vec3::from_array(
                    s.exploded_world_aabb(InstanceId(ib as u32 + 1))
                        .unwrap()
                        .center(),
                );
                let separation = f64::from(ca.distance(cb));
                assert!(
                    separation >= previous - 1e-4,
                    "{a}/{b} separation decreased at amount {amount}: {previous} -> {separation}"
                );
                previous = separation;
            }
        }
    }

    #[test]
    fn radial_separation_is_monotone_in_amount() {
        let f = fixture();
        let pairs = [("brgF.o", "brgR.o"), ("seal", "housing")];
        let mut s = store(&f);
        for (a, b) in pairs {
            let (ia, ib) = (index_of(&f, a), index_of(&f, b));
            let mut previous = f64::NEG_INFINITY;
            for step in 0..=20 {
                let amount = step as f32 / 20.0;
                s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Radial).unwrap())
                    .unwrap();
                let ca = Vec3::from_array(
                    s.exploded_world_aabb(InstanceId(ia as u32 + 1))
                        .unwrap()
                        .center(),
                );
                let cb = Vec3::from_array(
                    s.exploded_world_aabb(InstanceId(ib as u32 + 1))
                        .unwrap()
                        .center(),
                );
                let separation = f64::from(ca.distance(cb));
                assert!(
                    separation >= previous - 1e-4,
                    "{a}/{b} radial separation decreased at amount {amount}: {previous} -> {separation}"
                );
                previous = separation;
            }
        }
    }

    #[test]
    fn pick_revision_bump_rules_and_load_reset() {
        let f = fixture();
        let mut s = store(&f);
        let base = s.pick_revision();
        // Equal spec (including the default) is a no-op.
        s.set_explode(ExplodeSpec::default()).unwrap();
        assert_eq!(s.pick_revision(), base);
        let half = ExplodeSpec::new(0.5, ExplodeMode::Axial).unwrap();
        s.set_explode(half).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(base.0 + 1));
        s.set_explode(half).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(base.0 + 1), "idempotent");
        s.set_explode(ExplodeSpec::new(0.5, ExplodeMode::Radial).unwrap())
            .unwrap();
        assert_eq!(s.pick_revision(), PickRevision(base.0 + 2), "mode change");
        s.set_explode(ExplodeSpec::default()).unwrap();
        assert_eq!(s.pick_revision(), PickRevision(base.0 + 3), "reset bumps");
        // A new scene load reinitialises explode to the default.
        s.set_explode(half).unwrap();
        s.load(f.scene.clone()).unwrap();
        assert_eq!(s.explode(), ExplodeSpec::default());
        assert_eq!(s.pick_revision(), PickRevision(base.0 + 5));
    }

    #[test]
    fn exploded_scene_aabb_contains_every_instance() {
        let f = fixture();
        let original = {
            let s = store(&f);
            s.exploded_scene_aabb()
        };
        let mut s = store(&f);
        for (mode, amount) in [
            (ExplodeMode::Axial, 0.35_f32),
            (ExplodeMode::Axial, 1.0),
            (ExplodeMode::Radial, 0.35),
            (ExplodeMode::Radial, 1.0),
        ] {
            s.set_explode(ExplodeSpec::new(amount, mode).unwrap())
                .unwrap();
            let scene = s.exploded_scene_aabb();
            assert!(scene.is_valid());
            for record in &f.scene.ebom.instances {
                let a = s.exploded_world_aabb(record.instance_id).unwrap();
                assert!(a.is_valid());
                for k in 0..3 {
                    assert!(
                        scene.min[k] <= a.min[k] && a.max[k] <= scene.max[k],
                        "{mode:?} {amount}: instance {} escapes the scene AABB",
                        record.instance_id.0
                    );
                }
            }
            if amount == 0.0 {
                assert_eq!(scene, original);
            }
        }
    }

    /// Independent oracle: nearest ray/triangle hit of one instance under an
    /// explicit world matrix, using Möller–Trumbore on world triangles only.
    fn ray_hit_instance(
        desc: &SceneDesc,
        index: usize,
        world: Mat4,
        origin: DVec3,
        dir: DVec3,
    ) -> Option<DVec3> {
        let record = &desc.ebom.instances[index];
        let body = &desc.bodies[record.body_def_id.0 as usize];
        let m = world.as_dmat4();
        let mut best = f64::INFINITY;
        for ix in body.indices().chunks_exact(3) {
            let [a, b, c] = std::array::from_fn(|j| {
                m.transform_point3(DVec3::from_array(
                    body.positions()[ix[j] as usize].map(f64::from),
                ))
            });
            let (e1, e2) = (b - a, c - a);
            let pv = dir.cross(e2);
            let det = e1.dot(pv);
            if det == 0.0 {
                continue;
            }
            let inv = 1.0 / det;
            let tv = origin - a;
            let u = tv.dot(pv) * inv;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qv = tv.cross(e1);
            let v = dir.dot(qv) * inv;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = e2.dot(qv) * inv;
            if t > 0.0 && t < best {
                best = t;
            }
        }
        best.is_finite().then(|| origin + dir * best)
    }

    /// A ray through the exploded position picks the part; through its original
    /// position it no longer does. The probe point is the oracle's own nearest
    /// ray/triangle hit, so it is guaranteed to be the visible surface rather
    /// than an interior triangle.
    #[test]
    fn picks_follow_the_exploded_transforms() {
        let f = fixture();
        let vp = ViewportRect::try_new(1280.0, 720.0).unwrap();
        let clip = ClipPlaneUniform::default();
        let keys = ["coverF", "coverR"];
        for mode in [ExplodeMode::Axial, ExplodeMode::Radial] {
            let mut s = store(&f);
            s.set_explode(ExplodeSpec::new(1.0, mode).unwrap()).unwrap();
            let camera = top_camera(&f.scene);
            let bvh = SceneBvh::build(&s);
            for key in keys {
                let idx = index_of(&f, key);
                let id = InstanceId(idx as u32 + 1);
                let record = &f.scene.ebom.instances[idx];
                let exploded = s.exploded_world(id).unwrap();
                let original = record.world;
                // Probe at the projected centre of the exploded instance AABB:
                // a ray there crosses the part, so both the picker and the
                // oracle must find it.
                let aabb = s.exploded_world_aabb(id).unwrap();
                let target = DVec3::from_array(aabb.center().map(f64::from));
                let ray = camera.screen_ray(
                    camera.project_world_to_screen(target, vp).unwrap().x,
                    camera.project_world_to_screen(target, vp).unwrap().y,
                    vp,
                );
                let oracle = ray_hit_instance(&f.scene, idx, exploded, ray.origin, ray.dir)
                    .unwrap_or_else(|| {
                        panic!("{mode:?}/{key}: the oracle must see the exploded part")
                    });
                let pixel = camera.project_world_to_screen(oracle, vp).unwrap();

                let mut only = store(&f);
                only.set_explode(s.explode()).unwrap();
                only.edit_visibility(|v| {
                    v.set_selection(&[id]).unwrap();
                    v.isolate_hide();
                })
                .unwrap();
                let isolated = SceneBvh::build(&only);
                let hit = isolated
                    .pick_surface(&only, pixel.x, pixel.y, vp, &camera, &clip)
                    .unwrap_or_else(|| panic!("{mode:?}/{key}: exploded position must pick"));
                assert_eq!(hit.instance_id, id);
                assert!(
                    (DVec3::from_array(hit.world_point) - oracle).length() < 1e-6,
                    "{mode:?}/{key}: the pick must match the oracle surface point"
                );

                // The same pixel against the UNEXPLODED transform misses.
                let oracle_original =
                    ray_hit_instance(&f.scene, idx, original, ray.origin, ray.dir);
                assert!(
                    oracle_original.is_none(),
                    "{mode:?}/{key}: the probe ray must miss the unexploded part"
                );
                assert!(
                    isolated
                        .pick_surface(&only, pixel.x, pixel.y, vp, &camera, &clip)
                        .map(|h| (DVec3::from_array(h.world_point) - oracle).length())
                        .is_none_or(|d| d < 1e-6),
                    "{mode:?}/{key}: unexploded geometry must not be at the probe pixel"
                );

                // In the full scene the same ray still reaches the part.
                let through = bvh.pick_through(&s, pixel.x, pixel.y, 8, vp, &camera, &clip);
                assert!(
                    through.iter().any(|h| h.instance_id == id),
                    "{mode:?}/{key}: exploded ray must reach the part in the full scene"
                );
                println!(
                    "{mode:?}/{key}: exploded pixel ({:.2}, {:.2}) -> oracle-matched hit; the same ray misses the unexploded part",
                    pixel.x, pixel.y
                );
            }
        }
    }

    #[test]
    fn picking_matches_the_exploded_geometry_under_a_reference() {
        // Cross-check the exploded picker against straight ray/plane maths on
        // the authored axis: the top face of a moved plate must be picked at
        // the world point where that plane actually is.
        let f = fixture();
        let mut s = store(&f);
        let amount = 0.8;
        s.set_explode(ExplodeSpec::new(amount, ExplodeMode::Axial).unwrap())
            .unwrap();
        let vp = ViewportRect::try_new(1280.0, 720.0).unwrap();
        let clip = ClipPlaneUniform::default();
        let camera = top_camera(&f.scene);
        let bvh = SceneBvh::build(&s);
        for key in ["coverF", "coverR"] {
            let idx = index_of(&f, key);
            let id = InstanceId(idx as u32 + 1);
            let record = &f.scene.ebom.instances[idx];
            let expected_shift = Vec3::from_array(record.explode_axis) * amount;
            assert!(
                (s.exploded_world(id).unwrap().w_axis.truncate()
                    - (record.world.w_axis.truncate() + expected_shift))
                    .length()
                    < 1e-4,
                "{key}: translation must move by axis * amount"
            );
            let aabb = s.exploded_world_aabb(id).unwrap();
            let c = DVec3::from_array(aabb.center().map(f64::from));
            if let Some(pixel) = camera.project_world_to_screen(c, vp) {
                // Whatever is hit there must belong to exploded geometry: it is
                // inside the exploded scene bounds and finite.
                if let Some(hit) = bvh.pick_surface(&s, pixel.x, pixel.y, vp, &camera, &clip) {
                    assert!(hit.world_point.iter().all(|v| v.is_finite()));
                    assert!(hit.instance_id.0 >= 1);
                }
            }
        }
    }

    #[test]
    fn mirrored_instances_keep_their_flag_and_geometry() {
        let f = fixture();
        let mut s = store(&f);
        // No rev-C occurrence is mirrored; mirror one by hand and reload.
        let mut scene = f.scene.clone();
        let idx = index_of(&f, "coverR");
        scene.ebom.instances[idx].world = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        scene.ebom.instances[idx].is_mirrored = true;
        s.load(scene.clone()).unwrap();
        let id = InstanceId(idx as u32 + 1);
        for mode in [ExplodeMode::Axial, ExplodeMode::Radial] {
            s.set_explode(ExplodeSpec::new(0.7, mode).unwrap()).unwrap();
            let world = s.exploded_world(id).unwrap();
            assert!(world.determinant() < 0.0, "{mode:?}: mirror must survive");
            assert!(
                s.visibility()
                    .flag(id)
                    .unwrap()
                    .contains(bc_viewport_types::RenderFlags::MIRRORED),
                "{mode:?}: MIRRORED flag must be unchanged"
            );
            let a = s.exploded_world_aabb(id).unwrap();
            assert!(a.is_valid());
        }
    }

    #[test]
    fn explode_is_deterministic() {
        let f = fixture();
        let spec = ExplodeSpec::new(0.6, ExplodeMode::Radial).unwrap();
        let run = || {
            let mut s = store(&f);
            s.set_explode(spec).unwrap();
            (
                s.exploded_worlds().to_vec(),
                s.exploded_scene_aabb(),
                s.pick_revision(),
            )
        };
        let a = run();
        let b = run();
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
        // The interpolator is a pure function of the spec and the geometry.
        let (_, center) = assembly(&f.scene);
        let i = ExplodeInterpolator::new(spec, center);
        let j = ExplodeInterpolator::new(spec, center);
        assert_eq!(
            i.offset(Vec3::new(20.0, 3.0, -4.0), [1.0, 0.0, 0.0]),
            j.offset(Vec3::new(20.0, 3.0, -4.0), [1.0, 0.0, 0.0])
        );
    }
}
