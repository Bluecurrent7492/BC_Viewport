// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! CPU input contracts. Coordinates and contact radii are logical pixels,
//! top-left origin; timestamps are host-supplied monotonic milliseconds.

use crate::SelectionFilter;

/// Input device family, independent of platform pointer APIs.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerKind {
    Mouse,
    Touch,
    Stylus,
}

/// Host-stable identifier, unique among concurrently active pointers.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointerId(pub u32);

/// Explicit hover needs no preceding down; other phases belong to a contact.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerPhase {
    Down,
    Move,
    Up,
    Cancel,
    Hover,
}

macro_rules! input_bits {
    ($name:ident, $doc:literal, $a:ident, $b:ident, $c:ident) => {
        #[doc = $doc]
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name(u32);
        impl $name {
            pub const EMPTY: Self = Self(0);
            pub const $a: Self = Self(1);
            pub const $b: Self = Self(2);
            pub const $c: Self = Self(4);
            pub const ALL_KNOWN: Self = Self(7);
            pub const fn bits(self) -> u32 {
                self.0
            }
            /// Reject reserved bits rather than silently assigning meaning.
            pub const fn from_bits(bits: u32) -> Option<Self> {
                if bits & !7 == 0 {
                    Some(Self(bits))
                } else {
                    None
                }
            }
            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }
            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }
            pub const fn intersects(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }
            pub fn insert(&mut self, other: Self) {
                self.0 |= other.0;
            }
            pub fn remove(&mut self, other: Self) {
                self.0 &= !other.0;
            }
            pub fn set(&mut self, other: Self, on: bool) {
                if on {
                    self.insert(other);
                } else {
                    self.remove(other);
                }
            }
        }
        impl core::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                self.union(rhs)
            }
        }
        impl core::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, rhs: Self) {
                self.insert(rhs);
            }
        }
        impl core::ops::BitAnd for $name {
            type Output = Self;
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }
        impl core::ops::Not for $name {
            type Output = Self;
            fn not(self) -> Self {
                Self(!self.0 & 7)
            }
        }
    };
}

input_bits!(
    Buttons,
    "Pressed pointer buttons (bits 0–2).",
    PRIMARY,
    SECONDARY,
    MIDDLE
);
input_bits!(
    Modifiers,
    "Platform-normalized modifiers (bits 0–2).",
    SHIFT,
    ALT,
    CTRL_OR_CMD
);

/// One pointer sample. Pressure is normalized by the host; radius zero means
/// unknown. Tilt is deliberately not part of this contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerEvent {
    pub id: PointerId,
    pub kind: PointerKind,
    pub phase: PointerPhase,
    pub x: f64,
    pub y: f64,
    pub buttons: Buttons,
    pub modifiers: Modifiers,
    pub pressure: f32,
    pub contact_radius_px: f32,
    pub timestamp_ms: f64,
}

/// Wheel deltas in the host's normalized logical-pixel convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollEvent {
    pub x: f64,
    pub y: f64,
    pub delta_x: f64,
    pub delta_y: f64,
    pub ctrl: bool,
    pub timestamp_ms: f64,
}

/// Stylus hardware intents, not keyboard bindings or UI.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxKind {
    Squeeze,
    DoubleTap,
}

/// Platform stylus-event vocabulary.
pub type StylusEvent = AuxKind;

/// Auxiliary events are independent of pointer contact/capture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuxEvent {
    pub kind: AuxKind,
    pub timestamp_ms: f64,
}

/// Window contains the whole object; Crossing accepts any overlap.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxMode {
    Window,
    Crossing,
}

/// Source for host-owned context actions; no menu UI lives in core.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextSource {
    RightClick,
    LongPress,
    StylusSqueeze,
}

/// Diagnostic reason for rejecting a pointer sample/contact.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    Palm,
    Unexpected,
}

/// Requests for the host to execute. No picking or camera calls occur in the
/// arbiter. Tap filter `None` means use the host's current selection filter;
/// Stylus maps to `PickInputKind::TouchOrStylus` in the host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputAction {
    Orbit {
        dx: f64,
        dy: f64,
    },
    Pan {
        dx: f64,
        dy: f64,
    },
    ZoomAt {
        x: f64,
        y: f64,
        factor: f64,
    },
    /// Two-finger angle delta, radians in (−π, π]; host maps to camera roll
    /// or pivot-orbit according to its navigation convention.
    Twist {
        radians: f64,
    },
    /// Host ignores this when pivot is locked, otherwise calls
    /// `PickingService::update_auto_pivot` using a surface hit at this point.
    PivotRequest {
        x: f64,
        y: f64,
    },
    ShowPivot(bool),
    Tap {
        x: f64,
        y: f64,
        filter_hint: Option<SelectionFilter>,
        additive: bool,
        kind: PointerKind,
    },
    DoubleTap {
        x: f64,
        y: f64,
    },
    LongPress {
        x: f64,
        y: f64,
        kind: PointerKind,
    },
    ContextActionRequest {
        x: f64,
        y: f64,
        source: ContextSource,
    },
    /// Live rectangle; x0/y0 retain the down corner (not sorted).
    BoxSelectUpdate {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        mode: BoxMode,
    },
    BoxSelectEnd {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        mode: BoxMode,
    },
    BoxSelectCancel,
    Hover {
        x: f64,
        y: f64,
        kind: PointerKind,
    },
    /// Squeeze at the latest stylus position (last pointer position if none).
    PaletteRequest {
        x: f64,
        y: f64,
    },
    ToggleProjection,
    Rejected {
        id: PointerId,
        reason: RejectReason,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitsets_compose_remove_and_reject_reserved_bits() {
        let mut b = Buttons::PRIMARY | Buttons::SECONDARY;
        assert!(b.contains(Buttons::PRIMARY));
        assert!(!b.intersects(Buttons::MIDDLE));
        b |= Buttons::MIDDLE;
        b.remove(Buttons::SECONDARY);
        b.set(Buttons::PRIMARY, false);
        assert_eq!(b, Buttons::MIDDLE);
        assert_eq!((!b & Buttons::ALL_KNOWN).bits(), 3);
        assert_eq!(Buttons::from_bits(8), None);
        assert_eq!(Buttons::from_bits(7), Some(Buttons::ALL_KNOWN));
        let mut m = Modifiers::SHIFT.union(Modifiers::ALT);
        m.insert(Modifiers::CTRL_OR_CMD);
        m.set(Modifiers::ALT, false);
        assert_eq!(m.bits(), 5);
        assert!(m.contains(Modifiers::SHIFT | Modifiers::CTRL_OR_CMD));
        assert_eq!(Modifiers::from_bits(8), None);
        assert_eq!(Modifiers::from_bits(5), Some(m));
        assert_eq!((!m).bits(), 2);
    }
}
