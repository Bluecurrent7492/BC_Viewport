// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bc_viewport_types::{ProjectionMode, StandardView};

fn viewport() -> ViewportRect {
    ViewportRect::try_new(1280.0, 720.0).unwrap()
}
fn layout() -> GuideLayout {
    GuideLayout::new(viewport(), SafeInsets::default())
}
fn middle(p: [[f64; 2]; 4]) -> [f64; 2] {
    [
        p.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        p.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    ]
}

#[test]
fn layout_is_pure_and_matches_css() {
    let l = layout();
    assert_eq!(
        l.view_cube,
        HudRect {
            x: 1144.0,
            y: 62.0,
            width: 132.0,
            height: 150.0
        }
    );
    assert_eq!(
        l.cube_box,
        HudRect {
            x: 1163.0,
            y: 82.0,
            width: 94.0,
            height: 94.0
        }
    );
    assert_eq!(
        l.trident,
        HudRect {
            x: 2.0,
            y: 628.0,
            width: 76.0,
            height: 76.0
        }
    );
    assert_eq!(l.scale_origin, [100.0, 698.0]);
    let shifted = GuideLayout::new(
        viewport(),
        SafeInsets {
            left: 30.0,
            right: 40.0,
            top: 50.0,
            bottom: 60.0,
        },
    );
    assert_eq!(shifted.view_cube.x, l.view_cube.x - 40.0);
    assert_eq!(shifted.view_cube.y, l.view_cube.y + 50.0);
    assert_eq!(shifted.trident.x, l.trident.x + 30.0);
    assert_eq!(shifted.trident.y, l.trident.y - 60.0);
    assert_eq!(l, layout());
}

#[test]
fn cube_centres_match_standard_views_both_up_axes_and_preserve_state() {
    let views = [
        ("FRONT", StandardView::Front),
        ("BACK", StandardView::Back),
        ("RIGHT", StandardView::Right),
        ("LEFT", StandardView::Left),
        ("TOP", StandardView::Top),
        ("BOTTOM", StandardView::Bottom),
    ];
    for up in [UpAxis::ZUp, UpAxis::YUp] {
        for (_, view) in views {
            let mut camera = CameraCore::default();
            camera.set_up_axis(up);
            camera.set_standard_view(view, false);
            for locked in [false, true] {
                let pivot = DVec3::new(17.0, 28.0, 39.0);
                if locked {
                    camera.lock_pivot(pivot).unwrap();
                } else {
                    camera.set_auto_pivot(pivot).unwrap();
                }
                camera.set_center(DVec3::new(-5.0, 12.0, 73.0)).unwrap();
                let frame = ViewCubeFrame::from_camera(&camera, layout());
                assert_eq!(frame.faces.len(), 1);
                let face = &frame.faces[0];
                let p = face.centre;
                let hit = frame.hit_test(p[0], p[1]).unwrap();
                assert_eq!(hit.kind, ViewCubeHitKind::Face);
                let expected = views
                    .iter()
                    .find(|(label, _)| *label == face.label)
                    .unwrap()
                    .1;
                let mut target = camera.clone();
                target.set_standard_view(expected, false);
                let old = camera.clone();
                hit.apply(&mut camera).unwrap();
                for (a, b) in [
                    (camera.basis().back(), target.basis().back()),
                    (camera.basis().up(), target.basis().up()),
                    (camera.basis().right(), target.basis().right()),
                ] {
                    assert!((a - b).length() < 1e-12);
                }
                assert_eq!(camera.center(), old.center());
                assert_eq!(camera.pivot(), old.pivot());
                assert_eq!(camera.ortho_height(), old.ortho_height());
                assert!(frame.hit_test(-10.0, -10.0).is_none());
            }
        }
    }
}

#[test]
fn cube_all_26_directions_and_visible_cells_hit_correctly() {
    for up in [UpAxis::ZUp, UpAxis::YUp] {
        let mut distinct = std::collections::BTreeSet::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    let mut c = CameraCore::default();
                    c.set_up_axis(up);
                    c.set_basis(
                        CameraBasis::from_back_up(
                            map_up(DVec3::new(x, y, z), up),
                            map_up(DVec3::Z, up),
                        )
                        .unwrap(),
                    );
                    let frame = ViewCubeFrame::from_camera(&c, layout());
                    assert_eq!(frame.faces.len(), 3);
                    for face in &frame.faces {
                        assert!(face.normal_view.z > 0.02);
                        for (index, cell) in face.cells.iter().enumerate() {
                            let p = middle(cell.corners);
                            let hit = frame.hit_test(p[0], p[1]).unwrap();
                            let expected = cell.hit.direction.normalize();
                            assert!(
                                (hit.direction.normalize() - expected).length() < 1e-12,
                                "{} cell {index}",
                                face.label
                            );
                            distinct.insert(cell.hit.direction.to_array().map(|n| n as i32));
                            let mut target = c.clone();
                            hit.apply(&mut target).unwrap();
                            assert!((target.basis().back() - expected).length() < 1e-12);
                        }
                    }
                }
            }
        }
        assert_eq!(distinct.len(), 26);
    }
    let c = CameraCore::default();
    let frame = ViewCubeFrame::from_camera(&c, layout());
    assert_eq!(frame.faces.len(), 3);
    for face in &frame.faces {
        let expected = ((0.70
            + 0.30
                * face
                    .normal_view
                    .dot(DVec3::new(-0.4, 0.6, 0.7).normalize())
                    .max(0.0))
            * 232.0)
            .round();
        assert_eq!(face.shade, [expected, expected + 2.0, expected + 5.0]);
        let p = face.centre;
        assert_eq!(
            frame.hit_test(p[0], p[1]).unwrap().kind,
            ViewCubeHitKind::Face
        );
    }
}

#[test]
fn trident_hit_depth_order_opacity_and_axis_application() {
    for up in [UpAxis::ZUp, UpAxis::YUp] {
        let mut c = CameraCore::default();
        c.set_up_axis(up);
        let t = TridentFrame::from_camera(&c, layout());
        assert!(t.axes.windows(2).all(|a| a[0].depth <= a[1].depth));
        for a in t.axes {
            assert_eq!(t.hit_test(a.dot[0], a.dot[1]), Some(a.axis));
            assert_eq!(a.opacity, if a.depth < -0.3 { 0.55 } else { 1.0 });
            assert_eq!(a.radius, 7.5);
            let expected = to_view(&c, a.axis.direction());
            assert_eq!(
                a.line_end,
                [
                    t.centre[0] + expected.x * 25.0,
                    t.centre[1] - expected.y * 25.0
                ]
            );
            let mut target = c.clone();
            a.axis.apply(&mut target).unwrap();
            assert!((target.basis().back() - a.axis.direction()).length() < 1e-12);
            let view = match (up, a.axis) {
                (_, Axis::X) => StandardView::Right,
                (UpAxis::ZUp, Axis::Y) => StandardView::Back,
                (UpAxis::ZUp, Axis::Z) | (UpAxis::YUp, Axis::Y) => StandardView::Top,
                (UpAxis::YUp, Axis::Z) => StandardView::Front,
            };
            let mut standard = c.clone();
            standard.set_standard_view(view, false);
            assert!(
                (target.basis().up() - standard.basis().up()).length() < 1e-12,
                "{up:?} {:?}: screen-up differs from {view:?}",
                a.axis
            );
        }
        assert!(t.hit_test(-1.0, -1.0).is_none());
    }
}

#[test]
fn grid_matches_prototype_over_1000_heights_and_both_planes() {
    for up in [UpAxis::ZUp, UpAxis::YUp] {
        let mut c = CameraCore::default();
        c.set_up_axis(up);
        c.set_standard_view(StandardView::Iso, false);
        let mut last = 0.0;
        for i in 0..1000 {
            let height = 10_f64.powf(-2.0 + i as f64 * 0.01);
            c.set_ortho_height(height).unwrap();
            let g = GridState::from_camera(&c, &viewport(), -116.2).unwrap();
            let upp = height / 720.0;
            let sp = 10_f64.powf((upp * 9.0).log10().ceil());
            let fade = ((sp / upp - 9.0) / 60.0).clamp(0.0, 1.0);
            assert_eq!(g.spacing_mm, sp);
            assert_eq!(g.spacing_label_mm, if fade < 0.12 { sp * 10.0 } else { sp });
            assert_eq!(g.fade, fade);
            assert!((0.0..=1.0).contains(&g.fade));
            assert!(g.spacing_mm >= last);
            last = g.spacing_mm;
            assert!((g.spacing_mm.log10() - g.spacing_mm.log10().round()).abs() < 1e-12);
            assert_eq!(g.radius, (height * 1.6).max(700.0));
            let p = g.world_point(g.centre_xy);
            assert_eq!(if up == UpAxis::ZUp { p.z } else { p.y }, -116.2);
            c.set_projection(ProjectionMode::Perspective);
            assert_eq!(GridState::from_camera(&c, &viewport(), -116.2), Some(g));
            c.set_projection(ProjectionMode::Ortho);
        }
        c.set_standard_view(StandardView::Front, false);
        assert!(GridState::from_camera(&c, &viewport(), 0.0).is_none());
        c.set_standard_view(StandardView::Top, false);
        assert!(GridState::from_camera(&c, &viewport(), 0.0).is_some());
    }
}

#[test]
fn pivot_visibility_and_scale_projection_contracts() {
    for locked in [false, true] {
        for orbiting in [false, true] {
            for show in [false, true] {
                for behind in [false, true] {
                    let mut c = CameraCore::default();
                    let point = if behind {
                        c.eye() + c.basis().back() * 100.0
                    } else {
                        c.center()
                    };
                    if locked {
                        c.lock_pivot(point).unwrap();
                    } else {
                        c.set_auto_pivot(point).unwrap();
                    }
                    let pin = PivotPinState::from_camera(&c, viewport(), orbiting, show);
                    assert_eq!(pin.is_some(), show && (orbiting || locked) && !behind);
                    if let Some(p) = pin {
                        assert_eq!(p.locked, locked);
                        assert!((p.screen[0] - 640.0).abs() < 1e-12);
                        assert!((p.screen[1] - 360.0).abs() < 1e-12);
                    }
                }
            }
        }
    }
    let mut c = CameraCore::default();
    let b = ScaleBarHud::from_camera(&c, viewport(), &ViewportParams::BASELINE).unwrap();
    assert_eq!(
        b.spec,
        c.scale_bar_mm(viewport(), &ViewportParams::BASELINE)
            .unwrap()
    );
    assert_eq!(b.rect.width, b.spec.width_logical_px);
    c.set_projection(ProjectionMode::Perspective);
    assert!(ScaleBarHud::from_camera(&c, viewport(), &ViewportParams::BASELINE).is_none());
}
