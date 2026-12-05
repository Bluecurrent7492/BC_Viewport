// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use crate::camera::Ray;
use crate::scene::SceneStore;
use bc_viewport_types::{PickRevision, RenderFlags, SceneGeneration};
use glam::DVec3;
use std::time::Duration;

/// `Instant::now()` panics on wasm32-unknown-unknown, and these timings are diagnostic only.
#[derive(Clone, Copy)]
struct Stopwatch(#[cfg(not(target_arch = "wasm32"))] std::time::Instant);

impl Stopwatch {
    fn start() -> Self {
        Self(
            #[cfg(not(target_arch = "wasm32"))]
            std::time::Instant::now(),
        )
    }
    fn elapsed(self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.elapsed();
        #[cfg(target_arch = "wasm32")]
        Duration::ZERO
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}
impl Bounds {
    pub fn points(points: impl IntoIterator<Item = DVec3>) -> Self {
        let mut b = Self {
            min: DVec3::splat(f64::INFINITY),
            max: DVec3::splat(f64::NEG_INFINITY),
        };
        for p in points {
            b.min = b.min.min(p);
            b.max = b.max.max(p);
        }
        b
    }
    pub fn corners(self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            DVec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            )
        })
    }
    pub fn intersects(self, ray: Ray) -> bool {
        let mut lo = 0.0_f64;
        let mut hi = f64::INFINITY;
        for a in 0..3 {
            if ray.dir[a] == 0.0 {
                if ray.origin[a] < self.min[a] || ray.origin[a] > self.max[a] {
                    return false;
                }
            } else {
                let x = (self.min[a] - ray.origin[a]) / ray.dir[a];
                let y = (self.max[a] - ray.origin[a]) / ray.dir[a];
                lo = lo.max(x.min(y));
                hi = hi.min(x.max(y));
                if lo > hi {
                    return false;
                }
            }
        }
        true
    }
}
#[derive(Debug)]
pub(crate) struct Node {
    pub bounds: Bounds,
    pub children: Option<(usize, usize)>,
    pub items: Vec<usize>,
}
#[derive(Debug, Default)]
pub(crate) struct Bvh {
    pub nodes: Vec<Node>,
}
impl Bvh {
    pub fn build(bounds: &[(usize, Bounds)]) -> Self {
        let mut tree = Self::default();
        if !bounds.is_empty() {
            tree.branch(bounds.to_vec());
        }
        tree
    }
    fn branch(&mut self, mut entries: Vec<(usize, Bounds)>) -> usize {
        let bounds = Bounds::points(entries.iter().flat_map(|(_, b)| [b.min, b.max]));
        let index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            children: None,
            items: Vec::new(),
        });
        if entries.len() <= 4 {
            self.nodes[index].items = entries.iter().map(|e| e.0).collect();
        } else {
            let extent = bounds.max - bounds.min;
            let axis = if extent.x >= extent.y && extent.x >= extent.z {
                0
            } else if extent.y >= extent.z {
                1
            } else {
                2
            };
            entries.sort_by(|a, b| {
                (a.1.min[axis] + a.1.max[axis])
                    .total_cmp(&(b.1.min[axis] + b.1.max[axis]))
                    .then(a.0.cmp(&b.0))
            });
            let right = entries.split_off(entries.len() / 2);
            let left = self.branch(entries);
            let right = self.branch(right);
            self.nodes[index].children = Some((left, right));
        }
        index
    }
    pub fn visit(&self, accepts: impl Fn(Bounds) -> bool, mut item: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            if !accepts(n.bounds) {
                continue;
            }
            if let Some((a, b)) = n.children {
                stack.push(b);
                stack.push(a);
            } else {
                for &id in &n.items {
                    item(id);
                }
            }
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub mesh_bvhs_rebuilt: bool,
    pub instance_bvh_rebuilt: bool,
}
#[derive(Debug)]
pub struct SceneBvh {
    pub(crate) meshes: Vec<Bvh>,
    pub(crate) instances: Bvh,
    local_bounds: Vec<Bounds>,
    uid: u64,
    generation: SceneGeneration,
    revision: PickRevision,
    mesh_builds: usize,
    instance_builds: usize,
    mesh_build_time: Duration,
    instance_build_time: Duration,
}
pub(crate) fn eligible(flags: RenderFlags) -> bool {
    flags.contains(RenderFlags::VISIBLE) && !flags.contains(RenderFlags::GHOST)
}
impl SceneBvh {
    pub fn build(scene: &SceneStore) -> Self {
        let mut result = Self {
            meshes: Vec::new(),
            instances: Bvh::default(),
            local_bounds: Vec::new(),
            uid: scene.uid(),
            generation: scene.generation(),
            revision: scene.pick_revision(),
            mesh_builds: 0,
            instance_builds: 0,
            mesh_build_time: Duration::ZERO,
            instance_build_time: Duration::ZERO,
        };
        result.build_meshes(scene);
        result.build_instances(scene);
        result
    }
    pub fn refresh(&mut self, scene: &SceneStore) -> RefreshOutcome {
        let meshes = self.uid != scene.uid() || self.generation != scene.generation();
        let instances = meshes || self.revision != scene.pick_revision();
        if meshes {
            self.build_meshes(scene);
        }
        if instances {
            self.build_instances(scene);
        }
        self.uid = scene.uid();
        self.generation = scene.generation();
        self.revision = scene.pick_revision();
        RefreshOutcome {
            mesh_bvhs_rebuilt: meshes,
            instance_bvh_rebuilt: instances,
        }
    }
    pub fn mesh_bvh_builds(&self) -> usize {
        self.mesh_builds
    }
    pub fn instance_bvh_builds(&self) -> usize {
        self.instance_builds
    }
    /// Diagnostic elapsed time of the most recent mesh-level rebuild.
    pub fn mesh_bvh_build_time(&self) -> Duration {
        self.mesh_build_time
    }
    /// Diagnostic elapsed time of the most recent instance-level rebuild.
    pub fn instance_bvh_build_time(&self) -> Duration {
        self.instance_build_time
    }
    fn build_meshes(&mut self, scene: &SceneStore) {
        let start = Stopwatch::start();
        self.local_bounds = scene
            .bodies()
            .iter()
            .map(|body| {
                Bounds::points(
                    body.positions()
                        .iter()
                        .copied()
                        .chain(body.edge_segments().iter().flat_map(|s| s.iter().copied()))
                        .chain(body.vertex_anchors().iter().map(|v| v.position))
                        .map(|p| DVec3::from_array(p.map(f64::from))),
                )
            })
            .collect();
        self.meshes = scene
            .bodies()
            .iter()
            .map(|body| {
                let entries: Vec<_> = body
                    .indices()
                    .chunks_exact(3)
                    .enumerate()
                    .map(|(i, ix)| {
                        (
                            i,
                            Bounds::points(ix.iter().map(|&v| {
                                DVec3::from_array(body.positions()[v as usize].map(f64::from))
                            })),
                        )
                    })
                    .collect();
                Bvh::build(&entries)
            })
            .collect();
        self.mesh_builds += self.meshes.len();
        self.mesh_build_time = start.elapsed();
    }
    fn build_instances(&mut self, scene: &SceneStore) {
        let start = Stopwatch::start();
        let entries: Vec<_> = scene
            .instances()
            .iter()
            .enumerate()
            .filter(|(_, r)| scene.visibility().flag(r.instance_id).is_some_and(eligible))
            .map(|(i, r)| {
                let local = self.local_bounds[r.body_def_id.0 as usize];
                (
                    i,
                    Bounds::points(
                        local
                            .corners()
                            // Exploded transforms so the instance tree bounds
                            // match the geometry the picks actually use.
                            .map(|p| {
                                scene
                                    .exploded_world(r.instance_id)
                                    .unwrap_or(r.world)
                                    .as_dmat4()
                                    .transform_point3(p)
                            }),
                    ),
                )
            })
            .collect();
        self.instances = Bvh::build(&entries);
        self.instance_builds += 1;
        self.instance_build_time = start.elapsed();
    }
}
