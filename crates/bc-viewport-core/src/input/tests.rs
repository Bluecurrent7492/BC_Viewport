// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::f64::consts::{FRAC_PI_2, PI};

fn event(id: u32, kind: PointerKind, phase: PointerPhase, x: f64, y: f64, t: f64) -> PointerEvent {
    PointerEvent {
        id: PointerId(id),
        kind,
        phase,
        x,
        y,
        buttons: Buttons::PRIMARY,
        modifiers: Modifiers::EMPTY,
        pressure: 0.5,
        contact_radius_px: 1.0,
        timestamp_ms: t,
    }
}

fn mouse(phase: PointerPhase, x: f64, y: f64, t: f64) -> PointerEvent {
    event(1, PointerKind::Mouse, phase, x, y, t)
}

fn touch(id: u32, phase: PointerPhase, x: f64, y: f64, t: f64) -> PointerEvent {
    event(id, PointerKind::Touch, phase, x, y, t)
}

fn stylus(phase: PointerPhase, x: f64, y: f64, t: f64) -> PointerEvent {
    event(90, PointerKind::Stylus, phase, x, y, t)
}

fn orbit_sum(actions: &[InputAction]) -> DVec2 {
    actions.iter().fold(DVec2::ZERO, |s, a| match *a {
        InputAction::Orbit { dx, dy } => s + DVec2::new(dx, dy),
        _ => s,
    })
}

#[test]
fn mouse_threshold_accumulates_once_and_orbit_telescopes_without_amplification() {
    let mut a = InputArbiter::default();
    assert_eq!(
        a.handle(mouse(PointerPhase::Down, 10.0, 20.0, 0.0)),
        vec![InputAction::PivotRequest { x: 10.0, y: 20.0 }]
    );
    assert!(
        a.handle(mouse(PointerPhase::Move, 11.0, 21.0, 1.0))
            .is_empty()
    );
    assert!(
        a.handle(mouse(PointerPhase::Move, 12.0, 22.0, 2.0))
            .is_empty()
    );
    let mut actions = a.handle(mouse(PointerPhase::Move, 14.0, 20.0, 3.0));
    assert_eq!(
        actions,
        vec![
            InputAction::ShowPivot(true),
            InputAction::Orbit { dx: 4.0, dy: 0.0 }
        ]
    );
    actions.extend(a.handle(mouse(PointerPhase::Move, 20.0, 25.0, 4.0)));
    actions.extend(a.handle(mouse(PointerPhase::Move, 17.0, 22.0, 5.0)));
    actions.extend(a.handle(mouse(PointerPhase::Up, 18.0, 23.0, 6.0)));
    assert_eq!(orbit_sum(&actions), DVec2::new(8.0, 3.0));
    let emitted_length: f64 = actions
        .iter()
        .map(|a| match *a {
            InputAction::Orbit { dx, dy } => dx.hypot(dy),
            _ => 0.0,
        })
        .sum();
    let raw_length = 2.0_f64.sqrt() * 2.0
        + 2.0_f64.hypot(-2.0)
        + 6.0_f64.hypot(5.0)
        + (-3.0_f64).hypot(-3.0)
        + 1.0_f64.hypot(1.0);
    assert!(emitted_length <= raw_length);
}

#[test]
fn orbit_displacement_property_for_2000_generated_drags() {
    let mut seed = 17_u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 41) as i32 - 20
    };
    for _ in 0..2000 {
        let mut a = InputArbiter::default();
        let start = DVec2::new(f64::from(rnd()), f64::from(rnd()));
        let mut p = start;
        a.handle(mouse(PointerPhase::Down, p.x, p.y, 0.0));
        let mut sum = DVec2::ZERO;
        let mut emitted_length = 0.0;
        let mut raw_length = 0.0;
        let mut crossed = false;
        for t in 1..=30 {
            let delta = DVec2::new(f64::from(rnd()), f64::from(rnd()));
            raw_length += delta.length();
            p += delta;
            crossed |= p.distance(start) >= 4.0;
            let out = a.handle(mouse(PointerPhase::Move, p.x, p.y, f64::from(t)));
            sum += orbit_sum(&out);
            for action in out {
                if let InputAction::Orbit { dx, dy } = action {
                    emitted_length += dx.hypot(dy);
                }
            }
            if crossed {
                assert!((sum - (p - start)).length() < 1e-10);
            } else {
                assert_eq!(sum, DVec2::ZERO);
            }
            assert!(emitted_length <= raw_length + 1e-10);
        }
    }
}

#[test]
fn mouse_pan_modes_and_alt_box_direction() {
    for (buttons, modifiers) in [
        (Buttons::SECONDARY, Modifiers::EMPTY),
        (Buttons::MIDDLE, Modifiers::EMPTY),
        (Buttons::PRIMARY, Modifiers::SHIFT),
        (Buttons::SECONDARY, Modifiers::ALT),
    ] {
        let mut a = InputArbiter::default();
        let mut down = mouse(PointerPhase::Down, 0.0, 0.0, 0.0);
        down.buttons = buttons;
        down.modifiers = modifiers;
        assert!(a.handle(down).is_empty());
        let mut mv = down;
        mv.phase = PointerPhase::Move;
        mv.x = 4.0;
        mv.timestamp_ms = 1.0;
        assert_eq!(a.handle(mv), vec![InputAction::Pan { dx: 4.0, dy: 0.0 }]);
    }
    for (end, mode) in [(20.0, BoxMode::Window), (-20.0, BoxMode::Crossing)] {
        let mut a = InputArbiter::default();
        let mut e = mouse(PointerPhase::Down, 3.0, 4.0, 0.0);
        e.modifiers = Modifiers::ALT;
        a.handle(e);
        e.phase = PointerPhase::Move;
        e.x = end;
        e.y = 14.0;
        e.timestamp_ms = 1.0;
        assert_eq!(
            a.handle(e),
            vec![InputAction::BoxSelectUpdate {
                x0: 3.0,
                y0: 4.0,
                x1: end,
                y1: 14.0,
                mode
            }]
        );
        e.phase = PointerPhase::Up;
        e.timestamp_ms = 2.0;
        assert_eq!(
            a.handle(e),
            vec![InputAction::BoxSelectEnd {
                x0: 3.0,
                y0: 4.0,
                x1: end,
                y1: 14.0,
                mode
            }]
        );
    }
}

#[test]
fn additive_tap_right_click_and_drag_suppression() {
    let mut a = InputArbiter::default();
    a.handle(mouse(PointerPhase::Down, 5.0, 6.0, 0.0));
    let mut up = mouse(PointerPhase::Up, 5.0, 6.0, 1.0);
    up.modifiers = Modifiers::CTRL_OR_CMD;
    assert_eq!(
        a.handle(up),
        vec![InputAction::Tap {
            x: 5.0,
            y: 6.0,
            filter_hint: None,
            additive: true,
            kind: PointerKind::Mouse
        }]
    );
    for drag in [false, true] {
        let mut a = InputArbiter::default();
        let mut e = mouse(PointerPhase::Down, 0.0, 0.0, 0.0);
        e.buttons = Buttons::SECONDARY;
        a.handle(e);
        if drag {
            e.phase = PointerPhase::Move;
            e.x = 10.0;
            e.timestamp_ms = 1.0;
            a.handle(e);
        }
        e.phase = PointerPhase::Up;
        e.timestamp_ms = 2.0;
        let out = a.handle(e);
        if drag {
            assert!(out.is_empty());
        } else {
            assert_eq!(
                out,
                vec![InputAction::ContextActionRequest {
                    x: 0.0,
                    y: 0.0,
                    source: ContextSource::RightClick
                }]
            );
        }
    }
}

#[test]
fn double_tap_time_and_distance_boundaries() {
    for delay in [319.0, 320.0, 321.0] {
        for distance in [7.0, 8.0, 9.0] {
            let mut a = InputArbiter::default();
            a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 0.0));
            a.handle(mouse(PointerPhase::Up, 0.0, 0.0, 1.0));
            a.handle(mouse(PointerPhase::Down, distance, 0.0, delay));
            let out = a.handle(mouse(PointerPhase::Up, distance, 0.0, delay + 1.0));
            assert_eq!(
                matches!(out.as_slice(), [InputAction::DoubleTap { .. }]),
                delay <= 320.0 && distance <= 8.0,
                "{delay} {distance}: {out:?}"
            );
        }
    }
}

#[test]
fn touch_long_press_exact_boundaries_and_no_tap_or_orbit_afterward() {
    for delay in [559.0, 560.0, 561.0] {
        let mut a = InputArbiter::default();
        a.handle(touch(1, PointerPhase::Down, 10.0, 20.0, 0.0));
        let out = a.tick(delay);
        if delay < 560.0 {
            assert!(out.is_empty());
        } else {
            assert_eq!(
                out,
                vec![
                    InputAction::LongPress {
                        x: 10.0,
                        y: 20.0,
                        kind: PointerKind::Touch
                    },
                    InputAction::ContextActionRequest {
                        x: 10.0,
                        y: 20.0,
                        source: ContextSource::LongPress
                    },
                ]
            );
            assert!(a.tick(delay + 1.0).is_empty());
            assert!(
                a.handle(touch(1, PointerPhase::Move, 100.0, 20.0, delay + 2.0))
                    .is_empty()
            );
            assert!(
                a.handle(touch(1, PointerPhase::Up, 100.0, 20.0, delay + 3.0))
                    .is_empty()
            );
        }
    }
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    assert!(
        a.handle(touch(1, PointerPhase::Up, 0.0, 0.0, 560.0))
            .iter()
            .any(|a| matches!(a, InputAction::LongPress { .. }))
    );
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(touch(1, PointerPhase::Move, 4.0, 0.0, 559.0));
    assert!(a.tick(560.0).is_empty());
}

#[test]
fn pivot_hide_boundaries_and_new_orbit_cancels_pending_hide() {
    for delay in [699.0, 700.0, 701.0] {
        let mut a = InputArbiter::default();
        a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 0.0));
        a.handle(mouse(PointerPhase::Move, 4.0, 0.0, 1.0));
        a.handle(mouse(PointerPhase::Up, 4.0, 0.0, 10.0));
        assert_eq!(
            a.tick(10.0 + delay),
            if delay < 700.0 {
                vec![]
            } else {
                vec![InputAction::ShowPivot(false)]
            }
        );
    }
    let mut a = InputArbiter::default();
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(mouse(PointerPhase::Move, 4.0, 0.0, 1.0));
    a.handle(mouse(PointerPhase::Up, 4.0, 0.0, 2.0));
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 500.0));
    a.handle(mouse(PointerPhase::Move, 4.0, 0.0, 501.0));
    assert!(a.tick(1000.0).is_empty());
    a.handle(mouse(PointerPhase::Up, 4.0, 0.0, 1001.0));
    assert_eq!(a.tick(1701.0), vec![InputAction::ShowPivot(false)]);
}

#[test]
fn touch_pinch_pan_twist_closed_form_and_product() {
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    assert!(
        a.handle(touch(2, PointerPhase::Down, 10.0, 0.0, 1.0))
            .is_empty()
    );
    let out = a.handle(touch(2, PointerPhase::Move, 0.0, 20.0, 2.0));
    assert_eq!(out.len(), 3);
    assert_eq!(out[0], InputAction::Pan { dx: -5.0, dy: 10.0 });
    assert_eq!(
        out[1],
        InputAction::ZoomAt {
            x: 0.0,
            y: 10.0,
            factor: 0.5
        }
    );
    if let InputAction::Twist { radians } = out[2] {
        assert!((radians - FRAC_PI_2).abs() < 1e-14);
    } else {
        panic!("missing twist");
    }
    let out2 = a.handle(touch(2, PointerPhase::Move, -40.0, 0.0, 3.0));
    let factor: f64 = out
        .iter()
        .chain(&out2)
        .filter_map(|a| match a {
            InputAction::ZoomAt { factor, .. } => Some(factor),
            _ => None,
        })
        .product();
    assert!((factor - 0.25).abs() < 1e-14);
    // Exactly half a turn normalizes to +pi, not -pi.
    let out3 = a.handle(touch(2, PointerPhase::Move, 40.0, 0.0, 4.0));
    assert!(
        out3.iter()
            .any(|a| matches!(a, InputAction::Twist { radians } if (*radians - PI).abs() < 1e-14))
    );
}

#[test]
fn touch_count_changes_rebaseline_and_three_fingers_ignore_movement() {
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(touch(1, PointerPhase::Move, 10.0, 0.0, 1.0));
    a.handle(touch(2, PointerPhase::Down, 20.0, 0.0, 2.0));
    a.handle(touch(3, PointerPhase::Down, 30.0, 0.0, 3.0));
    assert!(
        a.handle(touch(1, PointerPhase::Move, 100.0, 100.0, 4.0))
            .is_empty()
    );
    a.handle(touch(3, PointerPhase::Up, 30.0, 0.0, 5.0));
    let out = a.handle(touch(2, PointerPhase::Move, 22.0, 0.0, 6.0));
    assert_eq!(out[0], InputAction::Pan { dx: 1.0, dy: 0.0 });
    a.handle(touch(2, PointerPhase::Up, 22.0, 0.0, 7.0));
    assert!(
        a.handle(touch(1, PointerPhase::Move, 102.0, 100.0, 8.0))
            .is_empty()
    );
    let out = a.handle(touch(1, PointerPhase::Move, 104.0, 100.0, 9.0));
    assert_eq!(orbit_sum(&out), DVec2::new(4.0, 0.0));
    assert!(
        !a.handle(touch(1, PointerPhase::Up, 104.0, 100.0, 10.0))
            .iter()
            .any(|a| matches!(a, InputAction::Tap { .. } | InputAction::DoubleTap { .. }))
    );
}

#[test]
fn zero_pinch_distances_never_emit_invalid_factors() {
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(touch(2, PointerPhase::Down, 0.0, 0.0, 1.0));
    let first = a.handle(touch(2, PointerPhase::Move, 10.0, 0.0, 2.0));
    let second = a.handle(touch(2, PointerPhase::Move, 0.0, 0.0, 3.0));
    for out in [first, second] {
        assert!(out.iter().all(action_finite));
        assert!(
            !out.iter()
                .any(|a| matches!(a, InputAction::ZoomAt { .. } | InputAction::Twist { .. }))
        );
    }
}

#[test]
fn stylus_hover_precise_tap_box_aux_and_small_concurrent_fingers() {
    let mut a = InputArbiter::default();
    assert_eq!(
        a.handle(stylus(PointerPhase::Hover, 5.0, 6.0, 0.0)),
        vec![InputAction::Hover {
            x: 5.0,
            y: 6.0,
            kind: PointerKind::Stylus
        }]
    );
    assert_eq!(
        a.handle_aux(AuxEvent {
            kind: AuxKind::Squeeze,
            timestamp_ms: 1.0
        }),
        vec![InputAction::PaletteRequest { x: 5.0, y: 6.0 }]
    );
    assert_eq!(
        a.handle_aux(AuxEvent {
            kind: AuxKind::DoubleTap,
            timestamp_ms: 2.0
        }),
        vec![InputAction::ToggleProjection]
    );
    a.handle(stylus(PointerPhase::Down, 5.0, 6.0, 3.0));
    assert!(matches!(
        a.handle(stylus(PointerPhase::Up, 5.0, 6.0, 4.0)).as_slice(),
        [InputAction::Tap {
            kind: PointerKind::Stylus,
            ..
        }]
    ));
    a.handle(stylus(PointerPhase::Down, 5.0, 6.0, 5.0));
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 6.0));
    assert_eq!(
        orbit_sum(&a.handle(touch(1, PointerPhase::Move, 5.0, 0.0, 7.0))),
        DVec2::new(5.0, 0.0)
    );
    assert!(matches!(
        a.handle(stylus(PointerPhase::Move, -5.0, 6.0, 8.0))
            .as_slice(),
        [InputAction::BoxSelectUpdate {
            mode: BoxMode::Crossing,
            ..
        }]
    ));
    assert!(matches!(
        a.handle(stylus(PointerPhase::Up, 15.0, 6.0, 9.0)).last(),
        Some(InputAction::BoxSelectEnd {
            mode: BoxMode::Window,
            ..
        })
    ));
    let mut hover = mouse(PointerPhase::Hover, 8.0, 9.0, 10.0);
    hover.id = PointerId(91);
    hover.buttons = Buttons::EMPTY;
    assert_eq!(
        a.handle(hover),
        vec![InputAction::Hover {
            x: 8.0,
            y: 9.0,
            kind: PointerKind::Mouse
        }]
    );
}

#[test]
fn wheel_matches_prototype_exponent_and_guards_extremes() {
    let mut a = InputArbiter::default();
    for (ctrl, expected) in [(false, 0.16_f64.exp()), (true, 1.0_f64.exp())] {
        let e = ScrollEvent {
            x: 12.0,
            y: 13.0,
            delta_x: 2.0,
            delta_y: 100.0,
            ctrl,
            timestamp_ms: 0.0,
        };
        assert_eq!(
            a.handle_scroll(e),
            vec![InputAction::ZoomAt {
                x: 12.0,
                y: 13.0,
                factor: expected
            }]
        );
    }
    for delta_y in [f64::MAX, -f64::MAX, f64::NAN] {
        assert!(
            a.handle_scroll(ScrollEvent {
                x: 0.0,
                y: 0.0,
                delta_x: 0.0,
                delta_y,
                ctrl: true,
                timestamp_ms: 1.0
            })
            .is_empty()
        );
    }
}

#[test]
fn palm_grace_boundaries_hard_palm_and_quarantine() {
    for grace in [499.0, 500.0, 501.0] {
        let mut a = InputArbiter::default();
        a.handle(stylus(PointerPhase::Hover, 0.0, 0.0, 0.0));
        let mut e = touch(1, PointerPhase::Down, 1.0, 1.0, grace);
        e.contact_radius_px = 24.0;
        let out = a.handle(e);
        assert_eq!(
            matches!(
                out.as_slice(),
                [InputAction::Rejected {
                    reason: RejectReason::Palm,
                    ..
                }]
            ),
            grace <= 500.0
        );
        if grace <= 500.0 {
            e.phase = PointerPhase::Move;
            e.x = 100.0;
            e.contact_radius_px = 1.0;
            e.timestamp_ms += 1.0;
            assert!(a.handle(e).is_empty());
            e.phase = PointerPhase::Down;
            e.timestamp_ms += 1.0;
            assert!(a.handle(e).is_empty());
            e.phase = PointerPhase::Cancel;
            e.timestamp_ms += 1.0;
            assert!(a.handle(e).is_empty());
            e.phase = PointerPhase::Down;
            e.timestamp_ms += 1.0;
            assert!(!a.handle(e).is_empty());
        }
    }
    for radius in [23.0, 24.0, 47.0, 48.0] {
        let mut a = InputArbiter::default();
        let mut e = touch(1, PointerPhase::Down, 0.0, 0.0, 0.0);
        e.contact_radius_px = radius;
        assert_eq!(
            matches!(a.handle(e).as_slice(), [InputAction::Rejected { .. }]),
            radius >= 48.0
        );
    }
    // Contact remains authoritative beyond the hover grace.
    let mut a = InputArbiter::default();
    a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 0.0));
    let mut e = touch(1, PointerPhase::Down, 0.0, 0.0, 1000.0);
    e.contact_radius_px = 24.0;
    assert!(matches!(
        a.handle(e).as_slice(),
        [InputAction::Rejected { .. }]
    ));
}

#[test]
fn growing_palm_cancels_contribution_and_rebaselines_survivor() {
    let mut a = InputArbiter::default();
    a.handle(stylus(PointerPhase::Hover, 0.0, 0.0, 0.0));
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 1.0));
    a.handle(touch(2, PointerPhase::Down, 20.0, 0.0, 2.0));
    a.handle(touch(1, PointerPhase::Move, 5.0, 0.0, 3.0));
    let mut e = touch(2, PointerPhase::Move, 22.0, 0.0, 4.0);
    e.contact_radius_px = 24.0;
    assert_eq!(
        a.handle(e),
        vec![InputAction::Rejected {
            id: PointerId(2),
            reason: RejectReason::Palm
        }]
    );
    assert!(
        a.handle(touch(1, PointerPhase::Move, 7.0, 0.0, 5.0))
            .is_empty()
    );
    assert_eq!(
        orbit_sum(&a.handle(touch(1, PointerPhase::Move, 9.0, 0.0, 6.0))),
        DVec2::new(4.0, 0.0)
    );
    assert!(
        a.handle(touch(2, PointerPhase::Up, 22.0, 0.0, 7.0))
            .is_empty()
    );
}

#[test]
fn unknown_cancelled_wrong_kind_and_out_of_order_samples_emit_nothing() {
    let mut a = InputArbiter::default();
    for phase in [PointerPhase::Move, PointerPhase::Up, PointerPhase::Cancel] {
        assert!(a.handle(mouse(phase, 0.0, 0.0, 0.0)).is_empty());
    }
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 10.0));
    assert!(
        a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 10.0))
            .is_empty()
    );
    assert!(
        a.handle(touch(1, PointerPhase::Move, 50.0, 0.0, 11.0))
            .is_empty()
    );
    assert!(
        a.handle(mouse(PointerPhase::Move, 50.0, 0.0, 9.0))
            .is_empty()
    );
    a.handle(mouse(PointerPhase::Cancel, 0.0, 0.0, 12.0));
    assert!(
        a.handle(mouse(PointerPhase::Move, 50.0, 0.0, 13.0))
            .is_empty()
    );
    assert!(
        a.handle(mouse(PointerPhase::Up, 50.0, 0.0, 14.0))
            .is_empty()
    );
}

#[test]
fn cancellation_and_reset_clear_all_state_and_emit_needed_actions() {
    let mut a = InputArbiter::default();
    a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(stylus(PointerPhase::Move, 10.0, 0.0, 1.0));
    assert_eq!(
        a.handle(stylus(PointerPhase::Cancel, 10.0, 0.0, 2.0)),
        vec![InputAction::BoxSelectCancel]
    );
    a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 3.0));
    a.handle(stylus(PointerPhase::Move, 10.0, 0.0, 4.0));
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 5.0));
    a.handle(touch(1, PointerPhase::Move, 10.0, 0.0, 6.0));
    assert_eq!(
        a.reset(),
        vec![InputAction::BoxSelectCancel, InputAction::ShowPivot(false)]
    );
    assert!(a.reset().is_empty());
    assert!(a.tick(5000.0).is_empty());
    assert!(
        a.handle(stylus(PointerPhase::Up, 10.0, 0.0, 5001.0))
            .is_empty()
    );
    a.reset();
    let mut e = touch(2, PointerPhase::Down, 0.0, 0.0, 0.0);
    e.contact_radius_px = 24.0;
    assert_eq!(
        a.handle(e),
        vec![InputAction::PivotRequest { x: 0.0, y: 0.0 }]
    );
}

fn action_finite(a: &InputAction) -> bool {
    match *a {
        InputAction::Orbit { dx, dy } | InputAction::Pan { dx, dy } => {
            dx.is_finite() && dy.is_finite()
        }
        InputAction::ZoomAt { x, y, factor } => {
            x.is_finite() && y.is_finite() && factor.is_finite() && factor > 0.0
        }
        InputAction::Twist { radians } => radians.is_finite() && radians > -PI && radians <= PI,
        InputAction::PivotRequest { x, y }
        | InputAction::Tap { x, y, .. }
        | InputAction::DoubleTap { x, y }
        | InputAction::LongPress { x, y, .. }
        | InputAction::ContextActionRequest { x, y, .. }
        | InputAction::Hover { x, y, .. }
        | InputAction::PaletteRequest { x, y } => x.is_finite() && y.is_finite(),
        InputAction::BoxSelectUpdate { x0, y0, x1, y1, .. }
        | InputAction::BoxSelectEnd { x0, y0, x1, y1, .. } => {
            [x0, y0, x1, y1].iter().all(|v| v.is_finite())
        }
        _ => true,
    }
}

#[test]
fn stylus_terminal_grace_uses_finite_sample_time_independent_of_payload() {
    for (phase, invalid_payload, delay) in [
        (PointerPhase::Cancel, false, 1.0),
        (PointerPhase::Up, false, 499.0),
        (PointerPhase::Up, false, 501.0),
        (PointerPhase::Cancel, true, 1.0),
        (PointerPhase::Up, true, 499.0),
        (PointerPhase::Up, true, 501.0),
    ] {
        let mut a = InputArbiter::default();
        a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 0.0));
        let mut terminal = stylus(phase, 0.0, 0.0, 1000.0);
        if invalid_payload {
            terminal.x = f64::NAN;
            terminal.y = f64::INFINITY;
            terminal.pressure = f32::NAN;
            terminal.contact_radius_px = f32::NAN;
        }
        a.handle(terminal);
        assert!(a.is_idle());
        let mut finger = touch(1, PointerPhase::Down, 0.0, 0.0, 1000.0 + delay);
        finger.contact_radius_px = 24.0;
        assert_eq!(
            a.handle(finger),
            if delay <= 500.0 {
                vec![InputAction::Rejected {
                    id: PointerId(1),
                    reason: RejectReason::Palm,
                }]
            } else {
                vec![InputAction::PivotRequest { x: 0.0, y: 0.0 }]
            },
            "{phase:?}, invalid_payload={invalid_payload}, delay={delay}"
        );
    }
    // An unusable terminal timestamp must neither rewind the old grace nor
    // extend it to the arbiter's later clock time.
    for phase in [PointerPhase::Cancel, PointerPhase::Up] {
        for delay in [499.0, 501.0] {
            let mut a = InputArbiter::default();
            a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 1000.0));
            a.tick(1400.0);
            a.handle(stylus(phase, 0.0, 0.0, f64::NAN));
            assert!(a.is_idle());
            let mut finger = touch(1, PointerPhase::Down, 0.0, 0.0, 1000.0 + delay);
            finger.contact_radius_px = 24.0;
            assert_eq!(
                a.handle(finger),
                if delay <= 500.0 {
                    vec![InputAction::Rejected {
                        id: PointerId(1),
                        reason: RejectReason::Palm,
                    }]
                } else {
                    vec![InputAction::PivotRequest { x: 0.0, y: 0.0 }]
                },
                "{phase:?}, nonfinite timestamp, delay={delay}"
            );
        }
    }
}

#[test]
fn audit_cancel_ignores_unused_payload_and_clears_capture_and_long_press() {
    let mut a = InputArbiter::default();
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(mouse(PointerPhase::Move, 5.0, 0.0, 1.0));
    let mut cancel = mouse(PointerPhase::Cancel, f64::NAN, f64::INFINITY, 10.0);
    cancel.pressure = f32::NAN;
    cancel.contact_radius_px = f32::NAN;
    a.handle(cancel);
    assert!(
        a.handle(mouse(PointerPhase::Move, 20.0, 0.0, 11.0))
            .is_empty()
    );
    assert!(a.tick(709.0).is_empty());
    assert_eq!(a.tick(710.0), vec![InputAction::ShowPivot(false)]);
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    cancel.kind = PointerKind::Touch;
    a.handle(cancel);
    assert!(a.tick(560.0).is_empty());
}

#[test]
fn audit_terminal_palm_and_invalid_up_never_tap_or_emit_final_orbit() {
    for dragged in [false, true] {
        let mut a = InputArbiter::default();
        a.handle(stylus(PointerPhase::Hover, 0.0, 0.0, 0.0));
        a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 1.0));
        if dragged {
            a.handle(touch(1, PointerPhase::Move, 5.0, 0.0, 2.0));
        }
        let mut up = touch(1, PointerPhase::Up, 20.0, 0.0, 3.0);
        up.contact_radius_px = 24.0;
        assert_eq!(
            a.handle(up),
            vec![InputAction::Rejected {
                id: PointerId(1),
                reason: RejectReason::Palm
            }]
        );
        assert!(
            a.handle(touch(1, PointerPhase::Move, 30.0, 0.0, 4.0))
                .is_empty()
        );
    }
    let mut a = InputArbiter::default();
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    assert!(
        a.handle(touch(1, PointerPhase::Up, f64::NAN, 0.0, 1.0))
            .is_empty()
    );
    assert!(a.tick(560.0).is_empty());
    // Pressure does not participate in any Up action; mouse radius is unused.
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 600.0));
    let mut up = mouse(PointerPhase::Up, 0.0, 0.0, 601.0);
    up.pressure = f32::NAN;
    up.contact_radius_px = f32::NAN;
    assert!(matches!(a.handle(up).as_slice(), [InputAction::Tap { .. }]));
}

#[test]
fn audit_unique_unmatched_downs_have_bounded_deterministic_storage_and_reset() {
    let mut a = InputArbiter::default();
    let mut b = InputArbiter::default();
    for id in 0..10000 {
        let mut e = touch(id, PointerPhase::Down, 0.0, 0.0, f64::from(id));
        if id % 2 == 0 {
            e.contact_radius_px = 48.0;
        }
        assert_eq!(a.handle(e), b.handle(e));
        assert!(a.contacts.len() + a.rejected.len() <= 16);
        assert!(a.ignored_order.len() <= 16);
        assert!(a.ignored_order.capacity() <= 16);
    }
    // The earliest quarantined palm and ignored third touch were evicted.
    assert!(!a.rejected.contains(&PointerId(0)));
    assert!(!a.contacts.contains_key(&PointerId(5)));
    assert!(
        a.handle(touch(5, PointerPhase::Move, 20.0, 0.0, 10000.0))
            .is_empty()
    );
    let out = a.reset();
    assert_eq!(out, b.reset());
    assert!(out.len() <= 2);
    assert!(a.reset().is_empty());
}

#[test]
fn single_box_owner_bounds_cancel_output_and_active_capacity_rejects_new_ids() {
    let mut a = InputArbiter::default();
    a.handle(stylus(PointerPhase::Down, 0.0, 0.0, 0.0));
    a.handle(stylus(PointerPhase::Move, 10.0, 0.0, 1.0));
    for id in 100..10100 {
        let e = event(
            id,
            PointerKind::Stylus,
            PointerPhase::Down,
            0.0,
            0.0,
            f64::from(id),
        );
        assert_eq!(
            a.handle(e),
            vec![InputAction::Rejected {
                id: PointerId(id),
                reason: RejectReason::Unexpected
            }]
        );
        assert!(a.contacts.len() + a.rejected.len() <= MAX_TRACKED_CONTACTS);
    }
    assert_eq!(a.reset(), vec![InputAction::BoxSelectCancel]);
    for id in 0..16 {
        a.handle(event(
            id,
            PointerKind::Mouse,
            PointerPhase::Down,
            0.0,
            0.0,
            f64::from(id),
        ));
    }
    assert_eq!(
        a.handle(event(
            16,
            PointerKind::Mouse,
            PointerPhase::Down,
            0.0,
            0.0,
            16.0
        )),
        vec![InputAction::Rejected {
            id: PointerId(16),
            reason: RejectReason::Unexpected
        }]
    );
    assert!(
        a.handle(event(
            16,
            PointerKind::Mouse,
            PointerPhase::Move,
            10.0,
            0.0,
            17.0
        ))
        .is_empty()
    );
    assert_eq!(a.contacts.len(), MAX_TRACKED_CONTACTS);
}

#[test]
fn deterministic_replay_and_2000_lcg_illegal_event_streams_are_finite_and_resettable() {
    let mut seed = 0x1234_5678_90ab_cdef_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    for _ in 0..2000 {
        let mut a = InputArbiter::default();
        let mut b = InputArbiter::default();
        let mut t = 0.0;
        for _ in 0..80 {
            t += f64::from(rnd() % 200);
            let phase = [
                PointerPhase::Down,
                PointerPhase::Move,
                PointerPhase::Up,
                PointerPhase::Cancel,
                PointerPhase::Hover,
            ][(rnd() % 5) as usize];
            let kind =
                [PointerKind::Mouse, PointerKind::Touch, PointerKind::Stylus][(rnd() % 3) as usize];
            let mut e = event(
                rnd() % 6,
                kind,
                phase,
                f64::from(rnd() % 1000),
                f64::from(rnd() % 1000),
                t,
            );
            e.buttons = Buttons::from_bits(rnd() % 8).unwrap();
            e.modifiers = Modifiers::from_bits(rnd() % 8).unwrap();
            e.contact_radius_px = (rnd() % 60) as f32;
            match rnd() % 16 {
                0 => e.x = f64::NAN,
                1 => e.y = f64::INFINITY,
                2 => e.x = f64::MAX,
                3 => e.x = -f64::MAX,
                4 => e.timestamp_ms -= 1000.0,
                _ => {}
            }
            let out = a.handle(e);
            assert_eq!(out, b.handle(e));
            assert!(out.iter().all(action_finite));
            let out = a.tick(t);
            assert_eq!(out, b.tick(t));
            assert!(out.iter().all(action_finite));
            if rnd() % 7 == 0 {
                let aux = AuxEvent {
                    kind: if rnd() % 2 == 0 {
                        AuxKind::Squeeze
                    } else {
                        AuxKind::DoubleTap
                    },
                    timestamp_ms: t,
                };
                let out = a.handle_aux(aux);
                assert_eq!(out, b.handle_aux(aux));
                assert!(out.iter().all(action_finite));
                let e = ScrollEvent {
                    x: e.x,
                    y: e.y,
                    delta_x: 0.0,
                    delta_y: f64::from(rnd() % 1000) - 500.0,
                    ctrl: rnd() % 2 == 0,
                    timestamp_ms: t,
                };
                let out = a.handle_scroll(e);
                assert_eq!(out, b.handle_scroll(e));
                assert!(out.iter().all(action_finite));
            }
        }
        // Cancel must clear captures even with unusable terminal payload and
        // a mismatched kind. Only the scheduled visual pivot hide may remain.
        for id in 0..6 {
            let mut cancel = event(
                id,
                PointerKind::Mouse,
                PointerPhase::Cancel,
                f64::NAN,
                f64::NAN,
                t,
            );
            cancel.pressure = f32::NAN;
            cancel.contact_radius_px = f32::NAN;
            if id % 2 == 0 {
                cancel.timestamp_ms = f64::NAN;
            }
            assert_eq!(a.handle(cancel), b.handle(cancel));
        }
        assert_eq!(
            a.tick(t + PIVOT_HIDE_DELAY_MS),
            b.tick(t + PIVOT_HIDE_DELAY_MS)
        );
        assert!(a.is_idle());
        assert!(b.is_idle());
        assert_eq!(a.reset(), b.reset());
        assert!(a.reset().is_empty());
        assert!(a.tick(t + 10000.0).is_empty());
        for id in 0..6 {
            assert!(
                a.handle(event(
                    id,
                    PointerKind::Touch,
                    PointerPhase::Up,
                    0.0,
                    0.0,
                    t + 10001.0
                ))
                .is_empty()
            );
        }
    }
}

#[test]
fn custom_policy_is_used_and_invalid_policy_cannot_poison_actions() {
    let mut a = InputArbiter::new(InputConfig {
        drag_threshold_px: 10.0,
        long_press_ms: 100.0,
        palm_contact_radius_px: 10.0,
        ..InputConfig::default()
    });
    a.handle(touch(1, PointerPhase::Down, 0.0, 0.0, 0.0));
    assert!(
        a.handle(touch(1, PointerPhase::Move, 5.0, 0.0, 1.0))
            .is_empty()
    );
    assert!(matches!(
        a.tick(100.0).as_slice(),
        [
            InputAction::LongPress { .. },
            InputAction::ContextActionRequest { .. }
        ]
    ));
    let mut a = InputArbiter::new(InputConfig {
        drag_threshold_px: f64::NAN,
        wheel_zoom_rate: f64::INFINITY,
        palm_contact_radius_px: f32::NAN,
        ..InputConfig::default()
    });
    a.handle(mouse(PointerPhase::Down, 0.0, 0.0, 0.0));
    assert_eq!(
        orbit_sum(&a.handle(mouse(PointerPhase::Move, 4.0, 0.0, 1.0))),
        DVec2::new(4.0, 0.0)
    );
}
