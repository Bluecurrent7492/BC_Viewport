// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Fixture gate: every fixture must pass the core gates and every
//! `SLART001` artifact must round-trip byte-identically.

use bc_viewport_core::codec::slart001::{
    decode_ebom_meta, decode_import_audit, decode_mesh_edges, encode_ebom_meta,
    encode_import_audit, encode_mesh_edges,
};
use bc_viewport_core::scene::{RevisionView, SceneDesc, SceneStore};
use bc_viewport_fixtures::{
    Fixture, spindle_unit_a_dual_revisions, spindle_unit_a_rev_c, stress_assembly_1200,
    three_layer_picking_scene,
};
use bc_viewport_types::LocalFaceId;

fn fixtures() -> Vec<(&'static str, Fixture)> {
    vec![
        ("SpindleUnit_A_dual", spindle_unit_a_dual_revisions()),
        ("SpindleUnit_A_rev_c", spindle_unit_a_rev_c()),
        ("Stress_1200", stress_assembly_1200()),
        (
            "Three_Layer_Pick",
            Fixture {
                scene: three_layer_picking_scene().scene,
                mesh_names: three_layer_picking_scene().mesh_names,
                part_keys: three_layer_picking_scene().mesh_names,
            },
        ),
    ]
}

/// Round-trips the three artifacts of one scene and returns the byte sizes.
fn round_trip(label: &str, scene: &SceneDesc) -> (usize, usize, usize) {
    let mesh = encode_mesh_edges(&scene.bodies).expect("mesh encodes");
    let decoded = decode_mesh_edges(&mesh).expect("mesh decodes");
    assert_eq!(
        decoded, scene.bodies,
        "{label}: mesh decode must equal the pool"
    );
    assert_eq!(
        encode_mesh_edges(&decoded).unwrap(),
        mesh,
        "{label}: mesh re-encode differs"
    );

    let ebom = encode_ebom_meta(&scene.ebom).expect("ebom encodes");
    let decoded = decode_ebom_meta(&ebom).expect("ebom decodes");
    assert_eq!(
        decoded, scene.ebom,
        "{label}: ebom decode must equal the source"
    );
    assert_eq!(
        encode_ebom_meta(&decoded).unwrap(),
        ebom,
        "{label}: ebom re-encode differs"
    );

    let audit = encode_import_audit(&scene.audit).expect("audit encodes");
    let decoded = decode_import_audit(&audit).expect("audit decodes");
    assert_eq!(
        decoded, scene.audit,
        "{label}: audit decode must equal the source"
    );
    assert_eq!(
        encode_import_audit(&decoded).unwrap(),
        audit,
        "{label}: audit re-encode differs"
    );

    (mesh.len(), ebom.len(), audit.len())
}

#[test]
fn every_fixture_loads_and_round_trips_byte_identically() {
    for (label, f) in fixtures() {
        let mut store = SceneStore::new();
        store
            .load(f.scene.clone())
            .unwrap_or_else(|e| panic!("{label}: load failed: {e}"));
        let sizes = round_trip(label, &f.scene);
        assert!(
            sizes.0 > 0 && sizes.1 > 0 && sizes.2 > 0,
            "{label}: empty artifact"
        );
    }
}

#[test]
fn encoding_is_deterministic_across_rebuilds() {
    let pairs: Vec<(&str, Fixture, Fixture)> = vec![
        (
            "dual",
            spindle_unit_a_dual_revisions(),
            spindle_unit_a_dual_revisions(),
        ),
        ("rev_c", spindle_unit_a_rev_c(), spindle_unit_a_rev_c()),
        ("stress", stress_assembly_1200(), stress_assembly_1200()),
    ];
    for (label, a, b) in pairs {
        assert_eq!(
            encode_mesh_edges(&a.scene.bodies).unwrap(),
            encode_mesh_edges(&b.scene.bodies).unwrap(),
            "{label}: mesh bytes differ between builds"
        );
        assert_eq!(
            encode_ebom_meta(&a.scene.ebom).unwrap(),
            encode_ebom_meta(&b.scene.ebom).unwrap(),
            "{label}: ebom bytes differ between builds"
        );
        assert_eq!(
            encode_import_audit(&a.scene.audit).unwrap(),
            encode_import_audit(&b.scene.audit).unwrap(),
            "{label}: audit bytes differ between builds"
        );
    }
    let a = three_layer_picking_scene().scene;
    let b = three_layer_picking_scene().scene;
    assert_eq!(
        encode_mesh_edges(&a.bodies).unwrap(),
        encode_mesh_edges(&b.bodies).unwrap()
    );
    assert_eq!(
        encode_ebom_meta(&a.ebom).unwrap(),
        encode_ebom_meta(&b.ebom).unwrap()
    );
    assert_eq!(
        encode_import_audit(&a.audit).unwrap(),
        encode_import_audit(&b.audit).unwrap()
    );
}

#[test]
fn face_bijection_holds_on_every_fixture() {
    for (label, f) in fixtures() {
        for body in &f.scene.bodies {
            assert_eq!(body.face_count(), body.face_step_ids().len());
            let mut seen = vec![false; body.face_count()];
            for t in body.tri_local_face_ids() {
                seen[*t as usize] = true;
            }
            assert!(
                seen.iter().all(|s| *s),
                "{label}: body {} has an orphan face",
                body.body_def_id().0
            );
            for face in 0..body.face_count() as u32 {
                let step = body
                    .step_face_id(LocalFaceId(face))
                    .expect("face has a STEP id");
                assert_eq!(
                    body.local_face_of(step),
                    Some(LocalFaceId(face)),
                    "{label}: face {face}"
                );
            }
            // STEP ids of body/face/edge/vertex stay unique inside each body.
            assert!(body.step_entity_id().is_valid());
            let mut ids: Vec<u64> = vec![body.step_entity_id().0];
            ids.extend(body.face_step_ids().iter().map(|s| s.0));
            ids.extend(body.edge_groups().iter().map(|g| g.step_edge_entity_id.0));
            ids.extend(
                body.vertex_anchors()
                    .iter()
                    .map(|v| v.step_vertex_entity_id.0),
            );
            let total = ids.len();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), total, "{label}: duplicate STEP ids in a body");
        }
    }
}

#[test]
fn measured_counts_match_the_fixture_gate() {
    let mut report = Vec::new();

    let dual = spindle_unit_a_dual_revisions();
    let mut store = SceneStore::new();
    store.load(dual.scene.clone()).unwrap();
    let rev_b = store.instances_in_view(RevisionView::Old).len();
    let rev_c = store.instances_in_view(RevisionView::New).len();
    let dual_bodies_c = store.bodies_in_view(RevisionView::New).len();
    let fasteners = dual
        .scene
        .ebom
        .nodes
        .iter()
        .find(|n| n.name == "Fasteners")
        .map(|n| store.subtree_instances(n.node_id).len())
        .unwrap();
    report.push(format!(
        "dual: instances={} bodies={} revB(old)={} revC(new)={} revC_bodies={} fasteners={} nodes={}",
        dual.scene.ebom.instances.len(),
        dual.scene.bodies.len(),
        rev_b,
        rev_c,
        dual_bodies_c,
        fasteners,
        dual.scene.ebom.nodes.len()
    ));
    assert_eq!(
        (dual.scene.ebom.instances.len(), dual.scene.bodies.len()),
        (59, 21)
    );
    assert_eq!((rev_b, rev_c), (52, 56));
    assert_eq!(dual_bodies_c, 18);
    assert_eq!(fasteners, 18);

    let rev_c_fixture = spindle_unit_a_rev_c();
    let closed = rev_c_fixture
        .scene
        .bodies
        .iter()
        .filter(|b| b.is_closed_solid())
        .count();
    let open = rev_c_fixture.scene.bodies.len() - closed;
    report.push(format!(
        "rev_c: instances={} bodies={} closed={} open={}",
        rev_c_fixture.scene.ebom.instances.len(),
        rev_c_fixture.scene.bodies.len(),
        closed,
        open
    ));
    assert_eq!(
        (
            rev_c_fixture.scene.ebom.instances.len(),
            rev_c_fixture.scene.bodies.len()
        ),
        (56, 18)
    );
    assert_eq!((closed, open), (17, 1));
    let guard_node = rev_c_fixture
        .scene
        .ebom
        .nodes
        .iter()
        .find(|n| n.name == "Belt_Guard")
        .expect("Belt_Guard node");
    let guard_instance = rev_c_fixture
        .scene
        .ebom
        .instances
        .iter()
        .find(|r| r.node_id == guard_node.node_id)
        .expect("Belt_Guard occurrence");
    assert!(!rev_c_fixture.scene.bodies[guard_instance.body_def_id.0 as usize].is_closed_solid());

    let stress = stress_assembly_1200();
    let mut stress_store = SceneStore::new();
    stress_store.load(stress.scene.clone()).unwrap();
    let aabb = stress_store.world_aabb(RevisionView::Overlay);
    report.push(format!(
        "stress: instances={} bodies={} aabb_min={:?} aabb_max={:?}",
        stress.scene.ebom.instances.len(),
        stress.scene.bodies.len(),
        aabb.min,
        aabb.max
    ));
    assert_eq!(
        (stress.scene.ebom.instances.len(), stress.scene.bodies.len()),
        (1_200, 18)
    );
    assert!(aabb.is_valid());

    let picking = three_layer_picking_scene();
    report.push(format!(
        "picking: instances={} bodies={} faces={:?}",
        picking.scene.ebom.instances.len(),
        picking.scene.bodies.len(),
        picking
            .scene
            .bodies
            .iter()
            .map(|b| b.face_count())
            .collect::<Vec<_>>()
    ));
    for line in report {
        println!("{line}");
    }
}
