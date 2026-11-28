// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! 1:1 port of the reference UI prototype's mesh table, part list and assembly tree
//! (the reference UI prototype, lines 392-488).
//!
//! * `SG` / `MESH` — the 21 prototype meshes, in declaration order (the order
//!   fixes `BodyDefId` and the STEP id block `(k+1) * 10_000`).
//! * `P(...)` — the 59 prototype parts, in call order (the order fixes
//!   `InstanceId`).
//! * `TREE` — the prototype assembly tree, in preorder.
//!
//! Colors are stored per mesh: the prototype assigns one color per part and
//! every mesh is used by parts of a single color, which [`parts`] asserts.

use crate::mesh_builder::MeshBuilder;
use bc_viewport_core::scene::BodyMeshData;
use bc_viewport_types::{BodyDefId, DiffTag, NodeKind, RevisionTag};
use glam::DMat4;

/// Prototype `SG`: lathe segments for every revolved mesh.
pub const SG: u32 = 56;

/// Prototype color constants (sRGB).
pub const STEEL: [f32; 3] = [0.70, 0.72, 0.76];
pub const BLK: [f32; 3] = [0.20, 0.21, 0.23];
pub const PAINT: [f32; 3] = [0.30, 0.44, 0.62];
pub const ORG: [f32; 3] = [0.88, 0.58, 0.22];

/// Number of prototype meshes (`MESH` table size).
pub const MESH_COUNT: usize = 21;

/// One prototype `MESH` entry.
pub struct MeshSpec {
    /// Prototype object key (`MESH.housing` → `"housing"`).
    pub key: &'static str,
    /// Prototype `fin(m, name)` name.
    pub name: &'static str,
    /// Part color of every part referencing this mesh.
    pub color: [f32; 3],
    /// Geometry of the entry.
    pub build: fn(&mut MeshBuilder),
}

macro_rules! mesh {
    ($key:literal, $name:literal, $color:expr, $fn:ident) => {
        MeshSpec {
            key: $key,
            name: $name,
            color: $color,
            build: $fn,
        }
    };
}

/// The prototype `MESH` table, in declaration order.
pub static MESH: [MeshSpec; MESH_COUNT] = [
    mesh!("housing", "Housing", PAINT, m_housing),
    mesh!("coverF", "Front_Cover", ORG, m_cover_f),
    mesh!("coverFold", "Front_Cover", ORG, m_cover_fold),
    mesh!("coverR", "Rear_Cover", ORG, m_cover_r),
    mesh!("seal", "Oil_Seal", [0.10, 0.10, 0.11], m_seal),
    mesh!("shaft", "Shaft", STEEL, m_shaft),
    mesh!("brgO", "Outer_Ring", [0.80, 0.78, 0.72], m_brg_o),
    mesh!("brgI", "Inner_Ring", [0.80, 0.78, 0.72], m_brg_i),
    mesh!("ball", "Ball", [0.90, 0.90, 0.92], m_ball),
    mesh!("pulley", "Pulley", [0.27, 0.29, 0.33], m_pulley),
    mesh!("key", "Key", [0.74, 0.63, 0.32], m_key),
    mesh!("washer", "Washer", STEEL, m_washer),
    mesh!("endBolt", "End_Bolt_M10", BLK, m_end_bolt),
    mesh!("bolt8", "Bolt_M8x25", BLK, m_bolt8),
    mesh!("bolt10", "Bolt_M10x12", BLK, m_bolt10),
    mesh!("plug", "Vent_Plug_M30", [0.75, 0.63, 0.30], m_plug),
    mesh!("plate", "Base_Plate", [0.30, 0.33, 0.37], m_plate),
    mesh!("plateOld", "Base_Plate", [0.30, 0.33, 0.37], m_plate_old),
    mesh!("saddle", "Saddle", PAINT, m_saddle),
    mesh!("rib", "Stiffener_Rib", PAINT, m_rib),
    mesh!("guard", "Belt_Guard", [0.94, 0.76, 0.18], m_guard),
];

/// Prototype mesh keys in `MESH` order.
pub static MESH_KEYS: [&str; MESH_COUNT] = [
    "housing",
    "coverF",
    "coverFold",
    "coverR",
    "seal",
    "shaft",
    "brgO",
    "brgI",
    "ball",
    "pulley",
    "key",
    "washer",
    "endBolt",
    "bolt8",
    "bolt10",
    "plug",
    "plate",
    "plateOld",
    "saddle",
    "rib",
    "guard",
];

fn m_housing(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [-100.0, 88.0],
            [-70.0, 88.0],
            [-70.0, 70.0],
            [60.0, 70.0],
            [60.0, 95.0],
            [100.0, 95.0],
            [100.0, 52.0],
            [72.0, 52.0],
            [72.0, 45.0],
            [-72.0, 45.0],
            [-72.0, 52.0],
            [-100.0, 52.0],
        ],
        SG,
        false,
    );
}

fn m_cover_f(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [100.0, 95.0],
            [112.0, 95.0],
            [112.0, 42.0],
            [120.0, 42.0],
            [120.0, 27.0],
            [104.0, 27.0],
            [104.0, 46.0],
            [96.0, 46.0],
            [96.0, 52.0],
            [100.0, 52.0],
        ],
        SG,
        false,
    );
}

fn m_cover_fold(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [100.0, 95.0],
            [112.0, 95.0],
            [112.0, 27.0],
            [104.0, 27.0],
            [104.0, 46.0],
            [96.0, 46.0],
            [96.0, 52.0],
            [100.0, 52.0],
        ],
        SG,
        false,
    );
}

fn m_cover_r(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [-112.0, 0.0],
            [-112.0, 88.0],
            [-100.0, 88.0],
            [-100.0, 52.0],
            [-96.0, 52.0],
            [-96.0, 46.0],
            [-103.0, 46.0],
            [-103.0, 0.0],
        ],
        SG,
        false,
    );
}

fn m_seal(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[105.0, 25.0], [112.0, 25.0], [112.0, 27.0], [105.0, 27.0]],
        SG,
        false,
    );
}

fn m_shaft(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [-98.0, 0.0],
            [-98.0, 25.0],
            [-72.0, 25.0],
            [-72.0, 30.0],
            [72.0, 30.0],
            [72.0, 25.0],
            [118.0, 25.0],
            [118.0, 20.0],
            [185.0, 20.0],
            [185.0, 0.0],
        ],
        SG,
        false,
    );
}

fn m_brg_o(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-12.0, 45.0], [12.0, 45.0], [12.0, 52.0], [-12.0, 52.0]],
        SG,
        false,
    );
}

fn m_brg_i(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-12.0, 25.0], [12.0, 25.0], [12.0, 32.0], [-12.0, 32.0]],
        SG,
        false,
    );
}

fn m_ball(m: &mut MeshBuilder) {
    m.add_sphere(6.3, 20);
}

fn m_pulley(m: &mut MeshBuilder) {
    m.add_lathe(
        &[
            [130.0, 20.0],
            [185.0, 20.0],
            [185.0, 34.0],
            [176.0, 34.0],
            [176.0, 62.0],
            [170.0, 62.0],
            [165.0, 52.0],
            [160.0, 62.0],
            [154.0, 62.0],
            [149.0, 52.0],
            [144.0, 62.0],
            [138.0, 62.0],
            [138.0, 34.0],
            [130.0, 34.0],
        ],
        SG,
        false,
    );
}

fn m_key(m: &mut MeshBuilder) {
    m.add_box([0.0, 0.0, 0.0], [40.0, 6.0, 5.0]);
}

fn m_washer(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[0.0, 5.0], [4.0, 5.0], [4.0, 27.0], [0.0, 27.0]],
        40,
        false,
    );
}

fn m_end_bolt(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-20.0, 0.0], [-20.0, 5.0], [0.0, 5.0], [0.0, 0.0]],
        20,
        false,
    )
    .add_lathe(&[[0.0, 0.0], [0.0, 9.0], [7.0, 9.0], [7.0, 0.0]], 6, true);
}

fn m_bolt8(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-22.0, 0.0], [-22.0, 4.0], [0.0, 4.0], [0.0, 0.0]],
        18,
        false,
    )
    .add_lathe(&[[0.0, 0.0], [0.0, 7.5], [6.0, 7.5], [6.0, 0.0]], 6, true);
}

fn m_bolt10(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-11.0, 0.0], [-11.0, 5.0], [0.0, 5.0], [0.0, 0.0]],
        18,
        false,
    )
    .add_lathe(&[[0.0, 0.0], [0.0, 9.0], [7.0, 9.0], [7.0, 0.0]], 6, true);
}

fn m_plug(m: &mut MeshBuilder) {
    m.add_lathe(
        &[[-8.0, 0.0], [-8.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
        24,
        false,
    )
    .add_lathe(
        &[[0.0, 0.0], [0.0, 15.0], [11.0, 15.0], [11.0, 0.0]],
        6,
        true,
    );
}

fn m_plate(m: &mut MeshBuilder) {
    m.add_box([0.0, 0.0, -108.0], [260.0, 220.0, 16.0]);
}

fn m_plate_old(m: &mut MeshBuilder) {
    m.add_box([0.0, 0.0, -106.0], [260.0, 220.0, 12.0]);
}

fn m_saddle(m: &mut MeshBuilder) {
    m.add_box([0.0, 0.0, -72.5], [24.0, 120.0, 55.0]);
}

fn m_rib(m: &mut MeshBuilder) {
    m.add_box([-5.0, 0.0, -86.0], [46.0, 12.0, 28.0]);
}

fn m_guard(m: &mut MeshBuilder) {
    let pi = core::f64::consts::PI;
    m.add_arc_sheet(124.0, 192.0, 72.0, -pi / 6.0, pi * 7.0 / 6.0, 40);
}

/// Builds prototype mesh `k` with the given pool index; STEP ids are always
/// the prototype block `(k + 1) * 10_000`, so a densified pool keeps them.
pub fn body_at(body_def_id: u32, k: usize) -> BodyMeshData {
    let spec = &MESH[k];
    let mut m = MeshBuilder::new();
    (spec.build)(&mut m);
    let base = (k as u64 + 1) * 10_000;
    m.finish(BodyDefId(body_def_id), base, Some(spec.color))
}

/// Prototype `MESH` index of a mesh key.
pub fn mesh_index(key: &str) -> usize {
    MESH_KEYS
        .iter()
        .position(|k| *k == key)
        .expect("unknown prototype mesh key")
}

/// One prototype part (`P(id, mesh, base, o)`).
#[derive(Clone, Debug)]
pub struct PartSpec {
    /// Prototype part id (`"brgF.b3"`, `"coverF_old"`, `"plug"`).
    pub key: &'static str,
    /// Index into [`MESH`].
    pub mesh: usize,
    /// Prototype `base` (identity when the call passed `0`).
    pub base: DMat4,
    /// Prototype `ex` explode axis.
    pub explode: [f32; 3],
    /// Prototype part color; equals `MESH[mesh].color`.
    pub color: [f32; 3],
    /// Prototype `rev`: both/new/old.
    pub rev: RevisionTag,
    /// Prototype `diff`: U/M/A/R.
    pub diff: DiffTag,
}

const NO_EX: [f32; 3] = [0.0, 0.0, 0.0];

fn p(
    key: &'static str,
    mesh: usize,
    base: DMat4,
    explode: [f32; 3],
    color: [f32; 3],
    rev: RevisionTag,
    diff: DiffTag,
) -> PartSpec {
    PartSpec {
        key,
        mesh,
        base,
        explode,
        color,
        rev,
        diff,
    }
}

/// Prototype `mT`.
fn m_t(x: f64, y: f64, z: f64) -> DMat4 {
    DMat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        x, y, z, 1.0,
    ])
}

/// Prototype `mRX`.
fn m_rx(a: f64) -> DMat4 {
    let (c, s) = (a.cos(), a.sin());
    DMat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, //
        0.0, c, s, 0.0, //
        0.0, -s, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ])
}

/// Prototype `mRY`.
fn m_ry(a: f64) -> DMat4 {
    let (c, s) = (a.cos(), a.sin());
    DMat4::from_cols_array(&[
        c, 0.0, -s, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        s, 0.0, c, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ])
}

/// Prototype `mRZ`.
fn m_rz(a: f64) -> DMat4 {
    let (c, s) = (a.cos(), a.sin());
    DMat4::from_cols_array(&[
        c, s, 0.0, 0.0, //
        -s, c, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ])
}

/// The 59 prototype parts in `P(...)` call order.
pub fn parts() -> Vec<PartSpec> {
    use DiffTag::{Added, Modified, Removed, Unchanged};
    use RevisionTag::{Both, New, Old};
    let pi = core::f64::consts::PI;
    let mut v = Vec::with_capacity(59);
    v.push(p(
        "housing",
        0,
        DMat4::IDENTITY,
        NO_EX,
        PAINT,
        Both,
        Unchanged,
    ));
    v.push(p(
        "coverF",
        1,
        DMat4::IDENTITY,
        [62.0, 0.0, 0.0],
        ORG,
        New,
        Modified,
    ));
    v.push(p(
        "coverF_old",
        2,
        DMat4::IDENTITY,
        [62.0, 0.0, 0.0],
        ORG,
        Old,
        Modified,
    ));
    v.push(p(
        "coverR",
        3,
        DMat4::IDENTITY,
        [-62.0, 0.0, 0.0],
        ORG,
        Both,
        Unchanged,
    ));
    v.push(p(
        "seal",
        4,
        DMat4::IDENTITY,
        [88.0, 0.0, 0.0],
        [0.10, 0.10, 0.11],
        Both,
        Unchanged,
    ));
    v.push(p(
        "shaft",
        5,
        DMat4::IDENTITY,
        NO_EX,
        STEEL,
        Both,
        Unchanged,
    ));
    v.push(p(
        "key",
        10,
        m_t(157.0, 0.0, 20.5),
        [150.0, 0.0, 34.0],
        [0.74, 0.63, 0.32],
        Both,
        Unchanged,
    ));
    v.push(p(
        "pulley",
        9,
        DMat4::IDENTITY,
        [150.0, 0.0, 0.0],
        [0.27, 0.29, 0.33],
        Both,
        Unchanged,
    ));
    v.push(p(
        "washer",
        11,
        m_t(185.0, 0.0, 0.0),
        [188.0, 0.0, 0.0],
        STEEL,
        Both,
        Unchanged,
    ));
    v.push(p(
        "endBolt",
        12,
        m_t(189.0, 0.0, 0.0),
        [222.0, 0.0, 0.0],
        BLK,
        Both,
        Unchanged,
    ));
    for (k, x, e) in [("F", 84.0, 34.0), ("R", -84.0, -34.0)] {
        let ex = [e, 0.0, 0.0];
        let ring = [0.80, 0.78, 0.72];
        let key_o: &'static str = if k == "F" { "brgF.o" } else { "brgR.o" };
        let key_i: &'static str = if k == "F" { "brgF.i" } else { "brgR.i" };
        v.push(p(key_o, 6, m_t(x, 0.0, 0.0), ex, ring, Both, Unchanged));
        v.push(p(key_i, 7, m_t(x, 0.0, 0.0), ex, ring, Both, Unchanged));
        for i in 0..10 {
            let a = i as f64 / 10.0 * pi * 2.0;
            let key_b: &'static str = if k == "F" {
                BALL_KEYS_F[i]
            } else {
                BALL_KEYS_R[i]
            };
            v.push(p(
                key_b,
                8,
                m_t(x, 38.5 * a.cos(), 38.5 * a.sin()),
                ex,
                [0.90, 0.90, 0.92],
                Both,
                Unchanged,
            ));
        }
    }
    for (i, key) in BOLT8_KEYS.iter().enumerate() {
        let added = i % 2 == 1;
        let (rev, diff) = if added {
            (New, Added)
        } else {
            (Both, Unchanged)
        };
        v.push(p(
            key,
            13,
            m_rx(i as f64 * pi / 4.0) * m_t(112.0, 82.5, 0.0),
            [112.0, 0.0, 0.0],
            BLK,
            rev,
            diff,
        ));
    }
    for (i, key) in BOLT8_R_KEYS.iter().enumerate() {
        v.push(p(
            key,
            13,
            m_rx(i as f64 * pi / 3.0 + 0.5) * (m_t(-112.0, 79.0, 0.0) * m_rz(pi)),
            [-112.0, 0.0, 0.0],
            BLK,
            Both,
            Unchanged,
        ));
    }
    v.push(p(
        "plate",
        16,
        DMat4::IDENTITY,
        [0.0, 0.0, -52.0],
        [0.30, 0.33, 0.37],
        New,
        Modified,
    ));
    v.push(p(
        "plate_old",
        17,
        DMat4::IDENTITY,
        [0.0, 0.0, -52.0],
        [0.30, 0.33, 0.37],
        Old,
        Modified,
    ));
    v.push(p(
        "sad0",
        18,
        m_t(-40.0, 0.0, 0.0),
        [0.0, 0.0, -26.0],
        PAINT,
        Both,
        Unchanged,
    ));
    v.push(p(
        "sad1",
        18,
        m_t(30.0, 0.0, 0.0),
        [0.0, 0.0, -26.0],
        PAINT,
        Both,
        Unchanged,
    ));
    v.push(p(
        "rib",
        19,
        DMat4::IDENTITY,
        [0.0, 0.0, -26.0],
        PAINT,
        Both,
        Unchanged,
    ));
    for (i, (qx, qy)) in [
        (110.0, 90.0),
        (110.0, -90.0),
        (-110.0, 90.0),
        (-110.0, -90.0),
    ]
    .into_iter()
    .enumerate()
    {
        v.push(p(
            BOLT10_KEYS[i],
            14,
            m_t(qx, qy, -100.0) * m_ry(-pi / 2.0),
            [0.0, 0.0, 6.0],
            BLK,
            Both,
            Unchanged,
        ));
    }
    v.push(p(
        "guard",
        20,
        DMat4::IDENTITY,
        [40.0, 0.0, 70.0],
        [0.94, 0.76, 0.18],
        New,
        Added,
    ));
    v.push(p(
        "plug",
        15,
        m_t(0.0, 0.0, 70.0) * m_ry(-pi / 2.0),
        [0.0, 0.0, 48.0],
        [0.75, 0.63, 0.30],
        Old,
        Removed,
    ));
    for part in &v {
        assert_eq!(
            part.color, MESH[part.mesh].color,
            "part {} color must equal mesh {} color",
            part.key, MESH[part.mesh].key
        );
    }
    v
}

// The prototype generates these ids with `ids(pre)`; keeping them as constant
// tables makes the tree below static and the part/instance order checkable.
const BALL_KEYS_F: [&str; 10] = [
    "brgF.b0", "brgF.b1", "brgF.b2", "brgF.b3", "brgF.b4", "brgF.b5", "brgF.b6", "brgF.b7",
    "brgF.b8", "brgF.b9",
];
const BALL_KEYS_R: [&str; 10] = [
    "brgR.b0", "brgR.b1", "brgR.b2", "brgR.b3", "brgR.b4", "brgR.b5", "brgR.b6", "brgR.b7",
    "brgR.b8", "brgR.b9",
];
const BOLT8_KEYS: [&str; 8] = ["bf0", "bf1", "bf2", "bf3", "bf4", "bf5", "bf6", "bf7"];
const BOLT8_R_KEYS: [&str; 6] = ["rr0", "rr1", "rr2", "rr3", "rr4", "rr5"];
const BOLT10_KEYS: [&str; 4] = ["bb0", "bb1", "bb2", "bb3"];

/// Prototype `TREE` node (`{name, k, ch}` / `{name, p}`).
pub enum NodeSpec {
    Asm(&'static str, &'static [NodeSpec]),
    /// A leaf listing one or more prototype parts.
    Leaf(&'static str, &'static [&'static str]),
}

/// The prototype `TREE`, dual-revision shape: it lists both revisions of the
/// changed parts, so filtering by revision produces the rev-C tree.
pub static TREE: NodeSpec = NodeSpec::Asm(
    "SpindleUnit_A",
    &[
        NodeSpec::Asm(
            "Housing_Assy",
            &[
                NodeSpec::Leaf("Housing", &["housing"]),
                NodeSpec::Leaf("Front_Cover", &["coverF", "coverF_old"]),
                NodeSpec::Leaf("Rear_Cover", &["coverR"]),
                NodeSpec::Leaf("Oil_Seal", &["seal"]),
                // Rev B only: the plug is removed in rev C.
                NodeSpec::Leaf("Vent_Plug_M30", &["plug"]),
            ],
        ),
        NodeSpec::Asm(
            "Shaft_Assy",
            &[
                NodeSpec::Leaf("Shaft", &["shaft"]),
                NodeSpec::Leaf("Key_6x5x40", &["key"]),
                NodeSpec::Leaf("Pulley_SPA_2G", &["pulley"]),
                NodeSpec::Leaf("Washer", &["washer"]),
                NodeSpec::Leaf("End_Bolt_M10", &["endBolt"]),
            ],
        ),
        NodeSpec::Asm(
            "Bearing_Front",
            &[
                NodeSpec::Leaf("Outer_Ring", &["brgF.o"]),
                NodeSpec::Leaf("Inner_Ring", &["brgF.i"]),
                NodeSpec::Leaf("Ball", &BALL_KEYS_F),
            ],
        ),
        NodeSpec::Asm(
            "Bearing_Rear",
            &[
                NodeSpec::Leaf("Outer_Ring", &["brgR.o"]),
                NodeSpec::Leaf("Inner_Ring", &["brgR.i"]),
                NodeSpec::Leaf("Ball", &BALL_KEYS_R),
            ],
        ),
        NodeSpec::Asm(
            "Fasteners",
            &[
                NodeSpec::Leaf("Bolt_M8x25 (Front)", &BOLT8_KEYS),
                NodeSpec::Leaf("Bolt_M8x25 (Rear)", &BOLT8_R_KEYS),
                NodeSpec::Leaf("Bolt_M10x12 (Base)", &BOLT10_KEYS),
            ],
        ),
        NodeSpec::Asm(
            "Base",
            &[
                NodeSpec::Leaf("Base_Plate", &["plate", "plate_old"]),
                NodeSpec::Leaf("Saddle", &["sad0", "sad1"]),
                NodeSpec::Leaf("Stiffener_Rib", &["rib"]),
            ],
        ),
        NodeSpec::Leaf("Belt_Guard", &["guard"]),
    ],
);

/// Node kind of a leaf, fixed by its prototype `k` flag: `Belt_Guard` is the
/// only `k: 'sheet'` node.
pub fn leaf_kind(name: &str) -> NodeKind {
    if name == "Belt_Guard" {
        NodeKind::OpenSheet
    } else {
        NodeKind::SolidPart
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_in_prototype_call_order() {
        let parts = parts();
        assert_eq!(parts.len(), 59);
        assert_eq!(parts[0].key, "housing");
        assert_eq!(parts[9].key, "endBolt");
        assert_eq!(parts[10].key, "brgF.o");
        assert_eq!(parts[33].key, "brgR.b9");
        assert_eq!(parts[34].key, "bf0");
        assert_eq!(parts[41].key, "bf7");
        assert_eq!(parts[42].key, "rr0");
        assert_eq!(parts[47].key, "rr5");
        assert_eq!(parts[48].key, "plate");
        assert_eq!(parts[49].key, "plate_old");
        assert_eq!(parts[50].key, "sad0");
        assert_eq!(parts[51].key, "sad1");
        assert_eq!(parts[52].key, "rib");
        assert_eq!(parts[53].key, "bb0");
        assert_eq!(parts[56].key, "bb3");
        assert_eq!(parts[57].key, "guard");
        assert_eq!(parts[58].key, "plug");
    }

    #[test]
    fn revision_tags_split_into_52_old_and_56_new() {
        let parts = parts();
        let old = parts.iter().filter(|p| p.rev != RevisionTag::New).count();
        let new = parts.iter().filter(|p| p.rev != RevisionTag::Old).count();
        assert_eq!(old, 52);
        assert_eq!(new, 56);
        let olds: Vec<&str> = parts
            .iter()
            .filter(|p| p.rev == RevisionTag::Old)
            .map(|p| p.key)
            .collect();
        assert_eq!(olds, vec!["coverF_old", "plate_old", "plug"]);
        let news: Vec<&str> = parts
            .iter()
            .filter(|p| p.rev == RevisionTag::New)
            .map(|p| p.key)
            .collect();
        assert_eq!(
            news,
            vec!["coverF", "bf1", "bf3", "bf5", "bf7", "plate", "guard"]
        );
    }

    #[test]
    fn matrices_are_column_major_like_the_prototype() {
        let parts = parts();
        let key = parts.iter().find(|p| p.key == "key").unwrap();
        assert_eq!(
            key.base.transform_point3(glam::DVec3::ZERO),
            glam::DVec3::new(157.0, 0.0, 20.5)
        );
        // bf1 = mRX(pi/4) * mT(112, 82.5, 0): the translation is rotated about X.
        let bf1 = parts.iter().find(|p| p.key == "bf1").unwrap();
        let t = bf1.base.transform_point3(glam::DVec3::ZERO);
        let (c, s) = (
            std::f64::consts::FRAC_PI_4.cos(),
            std::f64::consts::FRAC_PI_4.sin(),
        );
        assert!(
            (t - glam::DVec3::new(112.0, 82.5 * c, 82.5 * s)).length() < 1e-12,
            "{t:?}"
        );
        // rr0 = mRX(0.5) * (mT(-112, 79, 0) * mRZ(pi)).
        let rr0 = parts.iter().find(|p| p.key == "rr0").unwrap();
        let t = rr0.base.transform_point3(glam::DVec3::ZERO);
        let (c, s) = (0.5f64.cos(), 0.5f64.sin());
        assert!(
            (t - glam::DVec3::new(-112.0, 79.0 * c, 79.0 * s)).length() < 1e-12,
            "{t:?}"
        );
        // The part's own axis is unchanged by the rigid transform.
        let dir = bf1.base.transform_vector3(glam::DVec3::X);
        assert!((dir - glam::DVec3::X).length() < 1e-12);
    }

    #[test]
    fn every_part_uses_a_known_mesh_and_one_color() {
        let mut by_mesh = [None::<[f32; 3]>; MESH_COUNT];
        for part in parts() {
            by_mesh[part.mesh] = Some(MESH[part.mesh].color);
        }
        assert_eq!(by_mesh.iter().filter(|c| c.is_some()).count(), MESH_COUNT);
    }

    #[test]
    fn tree_lists_every_part_exactly_once() {
        fn walk(n: &'static NodeSpec, out: &mut Vec<&'static str>) {
            match n {
                NodeSpec::Asm(_, ch) => ch.iter().for_each(|c| walk(c, out)),
                NodeSpec::Leaf(_, parts) => out.extend(parts.iter().copied()),
            }
        }
        let mut listed = Vec::new();
        walk(&TREE, &mut listed);
        let parts = parts();
        let mut expected: Vec<&str> = parts.iter().map(|p| p.key).collect();
        let mut listed_sorted = listed.clone();
        listed_sorted.sort_unstable();
        expected.sort_unstable();
        assert_eq!(listed_sorted, expected);
        assert_eq!(listed.len(), 59);
    }
}
