// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

struct Node { rgba: u32, depth: f32, next: u32 }
struct Counters { allocated: atomic<u32>, dropped: atomic<u32>, pad0: u32, pad1: u32 }
struct OitSize { width: u32, height: u32, pad: u32, capacity: u32 }
@group(1) @binding(0) var<storage, read_write> nodes: array<Node>;
@group(1) @binding(1) var<storage, read_write> heads: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> counters: Counters;
@group(1) @binding(3) var<uniform> size: OitSize;
@group(1) @binding(4) var opaque_depth: texture_depth_2d;
