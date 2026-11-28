// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Cross-backend frame dump. Renders the ten reference frames (the four
//! theme/colour combinations, the three display modes, Ghost isolation, OIT Tier-A/B) and,
//! when `BC_CROSS_DUMP_DIR` is set, writes raw RGBA8 to `<dir>/<backend>/<name>.rgba`
//! so Metal and Vulkan (MoltenVK) output can be compared offline. Test builds only.

use super::*;
use bc_viewport_core::camera::{CameraCore, ViewportRect};
use bc_viewport_core::scene::{RevisionView, SceneStore};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_types::{DisplayMode, InstanceId, OitMode, ThemeKind};

const W: u32 = 1280;
const H: u32 = 720;

fn scene() -> SceneStore {
    let mut s = SceneStore::new();
    s.load(spindle_unit_a_rev_c().scene).unwrap();
    s
}

fn home(scene: &SceneStore) -> CameraCore {
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(f64::from(W), f64::from(H)).unwrap(),
        )
        .unwrap();
    camera
}

fn instances_of(scene: &SceneStore, names: &[&str]) -> Vec<InstanceId> {
    let mut ids = Vec::new();
    for node in scene.nodes() {
        if names.contains(&node.name.as_str()) {
            ids.extend(scene.subtree_instances(node.node_id));
        }
    }
    ids.sort_by_key(|id| id.0);
    ids.dedup();
    ids
}

fn style(theme: ThemeKind, step: bool, mode: DisplayMode) -> FrameStyle {
    FrameStyle {
        theme,
        use_step_color: step,
        display_mode: mode,
        ..Default::default()
    }
}

#[test]
fn cross_backend_dump() {
    let backend = GpuBackendAdapter::new().unwrap();
    let kind = format!("{:?}", backend.report.backend).to_lowercase();
    let mut renderer = HeadlessRenderer::new(&backend, W, H).unwrap();
    let mut s = scene();
    let camera = home(&s);
    let mut frames: Vec<(String, RgbaImage)> = Vec::new();
    let mut render = |name: &str, scene: &SceneStore, style: &FrameStyle| {
        let img = renderer.render_rgba8(scene, &camera, style).unwrap();
        frames.push((name.to_owned(), img));
    };
    for (theme, step, name) in [
        (ThemeKind::Dark, false, "dark_light_gray"),
        (ThemeKind::Dark, true, "dark_step_color"),
        (ThemeKind::Light, false, "light_light_gray"),
        (ThemeKind::Light, true, "light_step_color"),
    ] {
        render(name, &s, &style(theme, step, DisplayMode::Shaded));
    }
    for (mode, name) in [
        (DisplayMode::ShadedWithEdges, "w3_shaded_edges"),
        (DisplayMode::Shaded, "w3_shaded"),
        (DisplayMode::Wireframe, "w3_wireframe"),
    ] {
        render(name, &s, &style(ThemeKind::Dark, false, mode));
    }
    // OIT: translucent housing and covers, both tiers.
    let mut alpha = Vec::new();
    for (node, a) in [
        ("Housing", 0.30),
        ("Front_Cover", 0.45),
        ("Rear_Cover", 0.45),
    ] {
        alpha.extend(instances_of(&s, &[node]).into_iter().map(|id| (id, a)));
    }
    for (mode, name) in [
        (OitMode::ExactTierA, "w3_oit_tier_a"),
        (OitMode::WboitTierB, "w3_oit_tier_b"),
    ] {
        let mut st = style(ThemeKind::Dark, false, DisplayMode::ShadedWithEdges);
        st.oit_mode = mode;
        st.instance_alpha = alpha.clone();
        render(name, &s, &st);
    }
    // Ghost isolation (shot_04 set).
    let keep = instances_of(
        &s,
        &[
            "Shaft_Assy",
            "Bearing_Front",
            "Front_Cover",
            "Oil_Seal",
            "Bolt_M8x25 (Front)",
        ],
    );
    s.edit_visibility(|v| {
        v.set_selection(&keep).unwrap();
        assert!(v.isolate_ghost());
    })
    .unwrap();
    render(
        "w3_ghost_isolate",
        &s,
        &style(ThemeKind::Dark, false, DisplayMode::ShadedWithEdges),
    );
    assert_eq!(frames.len(), 10);
    if let Ok(dir) = std::env::var("BC_CROSS_DUMP_DIR") {
        let dir = std::path::Path::new(&dir).join(&kind);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, img) in &frames {
            std::fs::write(dir.join(format!("{name}.rgba")), &img.pixels).unwrap();
        }
    }
    println!("cross_backend_dump backend={kind} frames={}", frames.len());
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
}

/// Regression for the Vulkan (MoltenVK) OIT-depth WAW layout transition.
/// Run each BC_SEQ with the Khronos validation layer and a fresh validation log.
/// Measured Metal↔Vulkan comparison of ten 1280×720 frames: six had zero
/// differing pixels; four had at most 69 differing pixels and max channel
/// difference 29/255. That pixel comparison is separate from synchronization.
#[test]
fn oit_sequence_probe() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, W, H).unwrap();
    let s = scene();
    let camera = home(&s);
    let mut alpha = Vec::new();
    for (node, a) in [
        ("Housing", 0.30),
        ("Front_Cover", 0.45),
        ("Rear_Cover", 0.45),
    ] {
        alpha.extend(instances_of(&s, &[node]).into_iter().map(|id| (id, a)));
    }
    let seq: &[(&str, Option<OitMode>)] = match std::env::var("BC_SEQ").as_deref() {
        Ok("a_only") => &[
            ("A", Some(OitMode::ExactTierA)),
            ("A", Some(OitMode::ExactTierA)),
        ],
        Ok("b_only") => &[
            ("B", Some(OitMode::WboitTierB)),
            ("B", Some(OitMode::WboitTierB)),
        ],
        Ok("b_then_plain") => &[("B", Some(OitMode::WboitTierB)), ("plain", None)],
        Ok("b_then_a") => &[
            ("B", Some(OitMode::WboitTierB)),
            ("A", Some(OitMode::ExactTierA)),
        ],
        _ => &[
            ("A", Some(OitMode::ExactTierA)),
            ("B", Some(OitMode::WboitTierB)),
            ("plain", None),
        ],
    };
    for (label, mode) in seq {
        let mut st = style(ThemeKind::Dark, false, DisplayMode::ShadedWithEdges);
        if let Some(mode) = mode {
            st.oit_mode = *mode;
            st.instance_alpha = alpha.clone();
        }
        renderer.render_frame(&s, &camera, &st).unwrap();
        println!("SEQ frame {label} done");
    }
    assert_eq!(
        backend.validation.errors(),
        0,
        "{:?}",
        backend.validation.messages()
    );
    if let Some(path) = std::env::var_os("VK_KHRONOS_VALIDATION_LOG_FILENAME") {
        assert_no_vulkan_sync_hazard(std::path::Path::new(&path));
    }
}

/// Message classes tolerated in the Khronos log: the SPIR-V explicit-layout
/// message that naga's generated shader modules trigger in `vkCreateShaderModule`.
/// Every other VUID class and every `SYNC-HAZARD` fails the assertion.
const TOLERATED_VUIDS: [&str; 1] = ["VUID-StandaloneSpirv-None-10684"];

/// Layer activation is checked from the environment, not from log content, so a
/// future upstream fix that silences the tolerated message cannot break it.
/// Limitation: the loader's request is verified, not the layer's own report.
fn assert_validation_layer_requested() {
    let layers = std::env::var("VK_INSTANCE_LAYERS").unwrap_or_default();
    assert!(
        layers
            .split(':')
            .any(|layer| layer == "VK_LAYER_KHRONOS_validation"),
        "VK_INSTANCE_LAYERS must request VK_LAYER_KHRONOS_validation, got {layers:?}"
    );
}

pub(crate) fn assert_no_vulkan_sync_hazard(log_path: &std::path::Path) {
    assert_validation_layer_requested();
    // The layer creates the log on its first message; an absent file means no message.
    let log = match std::fs::read_to_string(log_path) {
        Ok(log) => log,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => panic!("read Khronos validation log {log_path:?}: {error}"),
    };
    let hazards: Vec<_> = log
        .lines()
        .filter(|line| line.contains("SYNC-HAZARD"))
        .collect();
    assert!(
        hazards.is_empty(),
        "Khronos synchronization hazards: {hazards:#?}"
    );
    let vuids: std::collections::BTreeSet<_> = log
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .filter(|token| token.starts_with("VUID-"))
        .collect();
    let unexpected: Vec<_> = vuids
        .iter()
        .filter(|vuid| !TOLERATED_VUIDS.contains(vuid))
        .collect();
    assert!(
        unexpected.is_empty(),
        "unexpected Khronos VUIDs {unexpected:?} in {log_path:?}"
    );
    println!(
        "Khronos synchronization hazards=0; VUIDs={vuids:?}; log={}",
        log_path.display()
    );
}
