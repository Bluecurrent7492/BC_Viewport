// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Display mode and selection filter enumerations.

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisplayMode {
    #[default]
    ShadedWithEdges = 0,
    Shaded = 1,
    Wireframe = 2,
}

/// Order-independent transparency policy. `Auto` picks Tier-A when the
/// adapter supports fragment storage buffers with atomics, otherwise Tier-B.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OitMode {
    #[default]
    Auto = 0,
    ExactTierA = 1,
    WboitTierB = 2,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectionFilter {
    #[default]
    Part = 0,
    Face = 1,
    Edge = 2,
    Vertex = 3,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_architecture() {
        assert_eq!(DisplayMode::default(), DisplayMode::ShadedWithEdges);
        assert_eq!(SelectionFilter::default(), SelectionFilter::Part);
        assert_eq!(OitMode::default(), OitMode::Auto);
        assert_eq!(DisplayMode::Wireframe as u32, 2);
        assert_eq!(SelectionFilter::Vertex as u32, 3);
    }
}
