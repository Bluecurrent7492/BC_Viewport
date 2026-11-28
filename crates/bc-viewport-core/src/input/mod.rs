// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Deterministic CPU pointer arbitration.
//!
//! Hosts supply monotonic timestamps and call `tick` each frame or on a timer.
//! No camera/picking calls or wall clock occur here. Contacts are ordered by
//! ID, so replay does not depend on hash iteration. Three or more fingers are
//! ignored; every finger-count change re-baselines survivors and suppresses
//! taps/long presses until the multi-touch sequence ends.
//! Combined contact/quarantine storage is bounded by MAX_TRACKED_CONTACTS.
//! At capacity the oldest ignored (third-or-later touch) or quarantined ID is
//! evicted. Its later Move/Up/Cancel samples are unknown and ignored. If all
//! entries own live gestures, a new down is rejected without retaining its ID.
//! One box owner is reserved at Down; competing box contacts are quarantined
//! with Rejected(Unexpected). Thus reset emits at most one box cancel and one
//! pivot-hide action.
//!
//! Palm rejection: large new/growing touches are quarantined through Up/Cancel
//! if a stylus is in contact or was sampled within the configured grace window.
//! Twice that radius is always a palm. Removing a palm re-baselines surviving
//! touches without synthesizing movement. Small fingers remain usable alongside
//! a stylus. Explicit Hover is independent of contact; unknown Move/Up/Cancel
//! are ignored (including mouse Move: hosts should translate uncaptured moves
//! into Hover). The host must gate PivotRequest on its locked-pivot state.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub use bc_viewport_types::input::*;
use glam::DVec2;

/// Reference UI drag circle radius, logical px; crossing includes equality.
pub const DRAG_THRESHOLD_PX: f64 = 4.0;
/// Reference UI double-tap interval, milliseconds (inclusive).
pub const DOUBLE_TAP_MS: f64 = 320.0;
/// Default: maximum separation of two taps, logical px (inclusive).
pub const DOUBLE_TAP_DISTANCE_PX: f64 = 8.0;
/// Reference UI finger long-press delay, milliseconds (inclusive).
pub const LONG_PRESS_MS: f64 = 560.0;
/// Reference UI pivot marker release delay, milliseconds.
pub const PIVOT_HIDE_DELAY_MS: f64 = 700.0;
/// Reference UI wheel exponential coefficient per logical pixel.
pub const WHEEL_ZOOM_RATE: f64 = 0.0016;
/// Reference UI Ctrl-wheel exponential coefficient per logical pixel.
pub const CTRL_WHEEL_ZOOM_RATE: f64 = 0.01;
/// Default palm policy: stylus proximity grace, milliseconds (inclusive).
pub const PALM_STYLUS_GRACE_MS: f64 = 500.0;
/// Default palm policy: contact ellipse major radius, logical pixels.
pub const PALM_CONTACT_RADIUS_PX: f32 = 24.0;
/// Default maximum combined captured/quarantined pointers.
/// Sixteen accommodates ordinary multi-device input while bounding scan cost.
pub const MAX_TRACKED_CONTACTS: usize = 16;

/// Tunable prototype/palm policy. Invalid/nonpositive values fall back to
/// the corresponding default; finite zero is allowed for delays and rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputConfig {
    pub drag_threshold_px: f64,
    pub double_tap_ms: f64,
    pub double_tap_distance_px: f64,
    pub long_press_ms: f64,
    pub pivot_hide_delay_ms: f64,
    pub wheel_zoom_rate: f64,
    pub ctrl_wheel_zoom_rate: f64,
    pub palm_stylus_grace_ms: f64,
    pub palm_contact_radius_px: f32,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            drag_threshold_px: DRAG_THRESHOLD_PX,
            double_tap_ms: DOUBLE_TAP_MS,
            double_tap_distance_px: DOUBLE_TAP_DISTANCE_PX,
            long_press_ms: LONG_PRESS_MS,
            pivot_hide_delay_ms: PIVOT_HIDE_DELAY_MS,
            wheel_zoom_rate: WHEEL_ZOOM_RATE,
            ctrl_wheel_zoom_rate: CTRL_WHEEL_ZOOM_RATE,
            palm_stylus_grace_ms: PALM_STYLUS_GRACE_MS,
            palm_contact_radius_px: PALM_CONTACT_RADIUS_PX,
        }
    }
}

impl InputConfig {
    fn normalized(mut self) -> Self {
        fn valid(v: f64, default: f64, zero: bool) -> f64 {
            if v.is_finite() && (v > 0.0 || (zero && v == 0.0)) {
                v
            } else {
                default
            }
        }
        self.drag_threshold_px = valid(self.drag_threshold_px, DRAG_THRESHOLD_PX, false);
        self.double_tap_ms = valid(self.double_tap_ms, DOUBLE_TAP_MS, true);
        self.double_tap_distance_px =
            valid(self.double_tap_distance_px, DOUBLE_TAP_DISTANCE_PX, true);
        self.long_press_ms = valid(self.long_press_ms, LONG_PRESS_MS, true);
        self.pivot_hide_delay_ms = valid(self.pivot_hide_delay_ms, PIVOT_HIDE_DELAY_MS, true);
        self.wheel_zoom_rate = valid(self.wheel_zoom_rate, WHEEL_ZOOM_RATE, true);
        self.ctrl_wheel_zoom_rate = valid(self.ctrl_wheel_zoom_rate, CTRL_WHEEL_ZOOM_RATE, true);
        self.palm_stylus_grace_ms = valid(self.palm_stylus_grace_ms, PALM_STYLUS_GRACE_MS, true);
        self.palm_contact_radius_px = valid(
            f64::from(self.palm_contact_radius_px),
            f64::from(PALM_CONTACT_RADIUS_PX),
            false,
        ) as f32;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Orbit,
    Pan,
    Box,
}

#[derive(Clone, Copy, Debug)]
struct Contact {
    kind: PointerKind,
    mode: Mode,
    down: DVec2,
    pos: DVec2,
    down_ms: f64,
    moved: bool,
    consumed: bool,
    long_pressed: bool,
    orbiting: bool,
    secondary: bool,
}

/// A pure state machine. First threshold-crossing movement includes *all*
/// displacement from down exactly once; subsequent movement is incremental.
#[derive(Clone, Debug)]
pub struct InputArbiter {
    config: InputConfig,
    contacts: BTreeMap<PointerId, Contact>,
    rejected: BTreeSet<PointerId>,
    ignored_order: VecDeque<PointerId>,
    last_tap: Option<(DVec2, f64, PointerKind)>,
    last_stylus_ms: Option<f64>,
    stylus_pos: Option<DVec2>,
    last_pos: DVec2,
    now_ms: f64,
    pivot_visible: bool,
    pivot_release_ms: Option<f64>,
}

impl Default for InputArbiter {
    fn default() -> Self {
        Self::new(InputConfig::default())
    }
}

impl InputArbiter {
    pub fn new(config: InputConfig) -> Self {
        Self {
            config: config.normalized(),
            contacts: BTreeMap::new(),
            rejected: BTreeSet::new(),
            ignored_order: VecDeque::new(),
            last_tap: None,
            last_stylus_ms: None,
            stylus_pos: None,
            last_pos: DVec2::ZERO,
            now_ms: 0.0,
            pivot_visible: false,
            pivot_release_ms: None,
        }
    }

    fn time(&mut self, now: f64) -> bool {
        if !now.is_finite() || now < self.now_ms {
            return false;
        }
        self.now_ms = now;
        true
    }

    fn touch_ids(&self) -> Vec<PointerId> {
        self.contacts
            .iter()
            .filter_map(|(&id, c)| (c.kind == PointerKind::Touch).then_some(id))
            .collect()
    }

    fn release_orbit(&mut self, c: &mut Contact) {
        if c.orbiting {
            c.orbiting = false;
            self.pivot_release_ms = Some(self.now_ms);
        }
    }

    fn rebaseline_touches(&mut self) {
        let ids = self.touch_ids();
        if ids.len() <= 2 {
            self.ignored_order.retain(|id| !ids.contains(id));
        }
        for id in ids {
            let mut c = self.contacts[&id];
            self.release_orbit(&mut c);
            c.down = c.pos;
            c.moved = false;
            c.consumed = true;
            self.contacts.insert(id, c);
        }
    }

    fn show_orbit(&mut self, c: &mut Contact, out: &mut Vec<InputAction>) {
        c.orbiting = true;
        self.pivot_release_ms = None;
        if !self.pivot_visible {
            self.pivot_visible = true;
            out.push(InputAction::ShowPivot(true));
        }
    }

    fn palm(&self, event: &PointerEvent) -> bool {
        let radius = f64::from(event.contact_radius_px);
        let threshold = f64::from(self.config.palm_contact_radius_px);
        let near_stylus = self
            .contacts
            .values()
            .any(|c| c.kind == PointerKind::Stylus)
            || self
                .last_stylus_ms
                .is_some_and(|t| event.timestamp_ms - t <= self.config.palm_stylus_grace_ms);
        event.kind == PointerKind::Touch
            && (radius >= 2.0 * threshold || (radius >= threshold && near_stylus))
    }

    fn cancel_contact(&mut self, id: PointerId, out: &mut Vec<InputAction>) {
        self.ignored_order.retain(|&other| other != id);
        if let Some(mut c) = self.contacts.remove(&id) {
            self.release_orbit(&mut c);
            if c.moved && c.mode == Mode::Box {
                out.push(InputAction::BoxSelectCancel);
            }
            if c.kind == PointerKind::Touch {
                self.rebaseline_touches();
            }
            self.last_tap = None;
        }
    }

    fn make_room(&mut self) -> bool {
        if self.contacts.len() + self.rejected.len() < MAX_TRACKED_CONTACTS {
            return true;
        }
        if let Some(id) = self.ignored_order.pop_front() {
            if self.contacts.remove(&id).is_some() {
                self.rebaseline_touches();
            }
            self.rejected.remove(&id);
            return true;
        }
        false
    }

    fn quarantine(&mut self, id: PointerId) {
        if self.make_room() {
            self.rejected.insert(id);
            self.ignored_order.push_back(id);
        }
    }

    /// True when no pointer is captured and no gesture/visual timer remains.
    /// Tap history, stylus grace and quarantined IDs are passive history, not
    /// armed timers. After cancelling an orbit, tick its delayed pivot hide
    /// before expecting idle.
    pub fn is_idle(&self) -> bool {
        self.contacts.is_empty() && !self.pivot_visible && self.pivot_release_ms.is_none()
    }

    /// Invalid nonterminal samples are ignored. Known Cancel always releases
    /// capture; Up ignores pressure and non-touch radius, and cancels if its
    /// position or touch radius is unusable. Terminal timestamps advance time
    /// when valid, otherwise use the last accepted time. Known stylus terminals
    /// refresh grace from their finite timestamp independently of payload;
    /// nonfinite timestamps retain the previous grace.
    /// Unknown samples never run timers implicitly.
    pub fn handle(&mut self, mut event: PointerEvent) -> Vec<InputAction> {
        let mut out = Vec::new();
        let pos = DVec2::new(event.x, event.y);
        let terminal = matches!(event.phase, PointerPhase::Up | PointerPhase::Cancel);
        if self.rejected.contains(&event.id) {
            if terminal {
                self.rejected.remove(&event.id);
                self.ignored_order.retain(|&id| id != event.id);
            }
            return out;
        }
        let existing = self.contacts.get(&event.id).copied();
        if terminal {
            let Some(c) = existing else { return out };
            if c.kind == PointerKind::Stylus && event.timestamp_ms.is_finite() {
                self.last_stylus_ms = Some(
                    self.last_stylus_ms
                        .map_or(event.timestamp_ms, |last| last.max(event.timestamp_ms)),
                );
            }
            self.time(event.timestamp_ms);
            event.timestamp_ms = self.now_ms;
            event.kind = c.kind;
            if event.phase == PointerPhase::Cancel
                || !pos.is_finite()
                || (c.kind == PointerKind::Touch
                    && (!event.contact_radius_px.is_finite() || event.contact_radius_px < 0.0))
            {
                self.cancel_contact(event.id, &mut out);
                return out;
            }
        } else if !pos.is_finite()
            || !event.pressure.is_finite()
            || !event.contact_radius_px.is_finite()
            || event.contact_radius_px < 0.0
            || !event.timestamp_ms.is_finite()
            || event.timestamp_ms < self.now_ms
        {
            return out;
        }
        if !matches!(event.phase, PointerPhase::Down | PointerPhase::Hover) && existing.is_none() {
            return out;
        }
        if existing.is_some_and(|c| c.kind != event.kind) {
            return out;
        }
        if event.phase == PointerPhase::Down && existing.is_some() {
            return out;
        }
        self.time(event.timestamp_ms);
        self.last_pos = pos;
        if event.kind == PointerKind::Stylus {
            if !terminal {
                self.last_stylus_ms = Some(self.now_ms);
            }
            self.stylus_pos = Some(pos);
        }
        if self.palm(&event)
            && matches!(
                event.phase,
                PointerPhase::Down | PointerPhase::Move | PointerPhase::Up
            )
        {
            self.cancel_contact(event.id, &mut out);
            if !terminal {
                self.quarantine(event.id);
            }
            out.push(InputAction::Rejected {
                id: event.id,
                reason: RejectReason::Palm,
            });
            return out;
        }
        match event.phase {
            PointerPhase::Hover => {
                if event.kind != PointerKind::Touch && existing.is_none() {
                    out.push(InputAction::Hover {
                        x: event.x,
                        y: event.y,
                        kind: event.kind,
                    });
                }
            }
            PointerPhase::Down => {
                let secondary = event.buttons.contains(Buttons::SECONDARY);
                let mode = if secondary
                    || event.buttons.contains(Buttons::MIDDLE)
                    || event.modifiers.contains(Modifiers::SHIFT)
                {
                    Mode::Pan
                } else if event.kind == PointerKind::Stylus
                    || (event.modifiers.contains(Modifiers::ALT)
                        && event.buttons.contains(Buttons::PRIMARY))
                {
                    Mode::Box
                } else {
                    Mode::Orbit
                };
                let mode = if event.kind == PointerKind::Touch {
                    Mode::Orbit
                } else {
                    mode
                };
                if mode == Mode::Box && self.contacts.values().any(|c| c.mode == Mode::Box) {
                    self.quarantine(event.id);
                    out.push(InputAction::Rejected {
                        id: event.id,
                        reason: RejectReason::Unexpected,
                    });
                    return out;
                }
                if !self.make_room() {
                    out.push(InputAction::Rejected {
                        id: event.id,
                        reason: RejectReason::Unexpected,
                    });
                    return out;
                }
                let ignored_touch = event.kind == PointerKind::Touch && self.touch_ids().len() >= 2;
                let c = Contact {
                    kind: event.kind,
                    mode,
                    down: pos,
                    pos,
                    down_ms: self.now_ms,
                    moved: false,
                    consumed: false,
                    long_pressed: false,
                    orbiting: false,
                    secondary,
                };
                self.contacts.insert(event.id, c);
                if ignored_touch {
                    self.ignored_order.push_back(event.id);
                }
                if event.kind == PointerKind::Touch && self.touch_ids().len() > 1 {
                    self.rebaseline_touches();
                    self.last_tap = None;
                } else if mode == Mode::Orbit {
                    out.push(InputAction::PivotRequest {
                        x: event.x,
                        y: event.y,
                    });
                }
            }
            PointerPhase::Move | PointerPhase::Up => {
                // Process the final coordinate too: an Up may carry the last
                // coalesced movement even when no Move sample was delivered.
                self.move_contact(event.id, pos, &mut out);
                if event.phase == PointerPhase::Up {
                    // Movement must precede long-press expiry, so crossing the
                    // threshold exactly at expiry cannot open a stale menu.
                    out.extend(self.tick(self.now_ms));
                    let mut c = self.contacts.remove(&event.id).expect("known contact");
                    self.ignored_order.retain(|&id| id != event.id);
                    self.release_orbit(&mut c);
                    if c.moved && c.mode == Mode::Box {
                        out.push(box_action(c.down, pos, true));
                    } else if !c.moved && !c.consumed {
                        if c.secondary {
                            out.push(InputAction::ContextActionRequest {
                                x: pos.x,
                                y: pos.y,
                                source: ContextSource::RightClick,
                            });
                            self.last_tap = None;
                        } else {
                            self.tap(pos, c.kind, event.modifiers, &mut out);
                        }
                    }
                    if c.kind == PointerKind::Touch && !self.touch_ids().is_empty() {
                        self.rebaseline_touches();
                    }
                }
            }
            PointerPhase::Cancel => {
                unreachable!("Cancel is handled before payload validation");
            }
        }
        out
    }

    fn move_contact(&mut self, id: PointerId, pos: DVec2, out: &mut Vec<InputAction>) {
        let mut c = self.contacts[&id];
        let delta = pos - c.pos;
        let from_down = pos - c.down;
        if !delta.is_finite() || !from_down.is_finite() {
            return;
        }
        if c.kind == PointerKind::Touch {
            let ids = self.touch_ids();
            if ids.len() >= 2 {
                if ids.len() == 2 {
                    let other = self.contacts[&ids[usize::from(ids[0] == id)]];
                    let old_vector = c.pos - other.pos;
                    let new_vector = pos - other.pos;
                    let old_dist = old_vector.x.hypot(old_vector.y);
                    let new_dist = new_vector.x.hypot(new_vector.y);
                    let midpoint = pos * 0.5 + other.pos * 0.5;
                    let pan = delta * 0.5;
                    if midpoint.is_finite() {
                        out.push(InputAction::Pan {
                            dx: pan.x,
                            dy: pan.y,
                        });
                        if old_dist > 0.0
                            && new_dist > 0.0
                            && old_dist.is_finite()
                            && new_dist.is_finite()
                        {
                            let factor = old_dist / new_dist;
                            if factor.is_finite() && factor > 0.0 {
                                out.push(InputAction::ZoomAt {
                                    x: midpoint.x,
                                    y: midpoint.y,
                                    factor,
                                });
                            }
                            let angle =
                                new_vector.y.atan2(new_vector.x) - old_vector.y.atan2(old_vector.x);
                            let mut radians = (angle + std::f64::consts::PI)
                                .rem_euclid(std::f64::consts::TAU)
                                - std::f64::consts::PI;
                            if radians <= -std::f64::consts::PI {
                                radians = std::f64::consts::PI;
                            }
                            out.push(InputAction::Twist { radians });
                        }
                    }
                }
                c.pos = pos;
                self.contacts.insert(id, c);
                return;
            }
        }
        if c.long_pressed {
            return;
        }
        if !c.moved && from_down.x.hypot(from_down.y) >= self.config.drag_threshold_px {
            c.moved = true;
            self.last_tap = None;
            if c.mode == Mode::Orbit {
                self.show_orbit(&mut c, out);
            }
            match c.mode {
                Mode::Orbit => out.push(InputAction::Orbit {
                    dx: from_down.x,
                    dy: from_down.y,
                }),
                Mode::Pan => out.push(InputAction::Pan {
                    dx: from_down.x,
                    dy: from_down.y,
                }),
                Mode::Box => out.push(box_action(c.down, pos, false)),
            }
        } else if c.moved && delta != DVec2::ZERO {
            match c.mode {
                Mode::Orbit => out.push(InputAction::Orbit {
                    dx: delta.x,
                    dy: delta.y,
                }),
                Mode::Pan => out.push(InputAction::Pan {
                    dx: delta.x,
                    dy: delta.y,
                }),
                Mode::Box => out.push(box_action(c.down, pos, false)),
            }
        }
        c.pos = pos;
        self.contacts.insert(id, c);
    }

    fn tap(
        &mut self,
        pos: DVec2,
        kind: PointerKind,
        modifiers: Modifiers,
        out: &mut Vec<InputAction>,
    ) {
        if self.last_tap.is_some_and(|(p, t, k)| {
            k == kind
                && self.now_ms - t <= self.config.double_tap_ms
                && (pos.x - p.x).hypot(pos.y - p.y) <= self.config.double_tap_distance_px
        }) {
            self.last_tap = None;
            out.push(InputAction::DoubleTap { x: pos.x, y: pos.y });
        } else {
            self.last_tap = Some((pos, self.now_ms, kind));
            out.push(InputAction::Tap {
                x: pos.x,
                y: pos.y,
                filter_hint: None,
                additive: modifiers.contains(Modifiers::CTRL_OR_CMD),
                kind,
            });
        }
    }

    pub fn handle_scroll(&mut self, event: ScrollEvent) -> Vec<InputAction> {
        if ![event.x, event.y, event.delta_x, event.delta_y]
            .iter()
            .all(|v| v.is_finite())
            || !self.time(event.timestamp_ms)
        {
            return Vec::new();
        }
        let rate = if event.ctrl {
            self.config.ctrl_wheel_zoom_rate
        } else {
            self.config.wheel_zoom_rate
        };
        let factor = (event.delta_y * rate).exp();
        if factor.is_finite() && factor > 0.0 {
            vec![InputAction::ZoomAt {
                x: event.x,
                y: event.y,
                factor,
            }]
        } else {
            Vec::new()
        }
    }

    pub fn handle_aux(&mut self, event: AuxEvent) -> Vec<InputAction> {
        if !self.time(event.timestamp_ms) {
            return Vec::new();
        }
        match event.kind {
            AuxKind::Squeeze => {
                let p = self.stylus_pos.unwrap_or(self.last_pos);
                vec![InputAction::PaletteRequest { x: p.x, y: p.y }]
            }
            AuxKind::DoubleTap => vec![InputAction::ToggleProjection],
        }
    }

    pub fn tick(&mut self, now_ms: f64) -> Vec<InputAction> {
        let mut out = Vec::new();
        if !self.time(now_ms) {
            return out;
        }
        if self.touch_ids().len() == 1 {
            for c in self.contacts.values_mut() {
                if c.kind == PointerKind::Touch
                    && !c.moved
                    && !c.consumed
                    && now_ms - c.down_ms >= self.config.long_press_ms
                {
                    c.consumed = true;
                    c.long_pressed = true;
                    out.push(InputAction::LongPress {
                        x: c.down.x,
                        y: c.down.y,
                        kind: c.kind,
                    });
                    out.push(InputAction::ContextActionRequest {
                        x: c.down.x,
                        y: c.down.y,
                        source: ContextSource::LongPress,
                    });
                }
            }
        }
        if self.pivot_visible
            && !self.contacts.values().any(|c| c.orbiting)
            && self
                .pivot_release_ms
                .is_some_and(|t| now_ms - t >= self.config.pivot_hide_delay_ms)
        {
            self.pivot_visible = false;
            self.pivot_release_ms = None;
            out.push(InputAction::ShowPivot(false));
        }
        out
    }

    /// Focus-loss cancellation. Retains policy but clears capture, quarantine,
    /// double-tap history, grace, positions, clock and both timer families.
    pub fn reset(&mut self) -> Vec<InputAction> {
        let mut out = Vec::new();
        for c in self.contacts.values() {
            if c.mode == Mode::Box && c.moved {
                out.push(InputAction::BoxSelectCancel);
            }
        }
        if self.pivot_visible {
            out.push(InputAction::ShowPivot(false));
        }
        *self = Self::new(self.config);
        out
    }
}

fn box_action(start: DVec2, end: DVec2, final_sample: bool) -> InputAction {
    let mode = if end.x >= start.x {
        BoxMode::Window
    } else {
        BoxMode::Crossing
    };
    if final_sample {
        InputAction::BoxSelectEnd {
            x0: start.x,
            y0: start.y,
            x1: end.x,
            y1: end.y,
            mode,
        }
    } else {
        InputAction::BoxSelectUpdate {
            x0: start.x,
            y0: start.y,
            x1: end.x,
            y1: end.y,
            mode,
        }
    }
}

#[cfg(test)]
mod tests;
