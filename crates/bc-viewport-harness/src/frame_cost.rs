// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Single-view frame costs; sizes describe resources, not driver allocations.
use super::{PERF_FRAMES, PERF_WARMUP, percentile, rss_kib};
use bc_viewport_core::{
    camera::{CameraCore, ViewportRect},
    scene::{RevisionView, SceneStore},
};
use bc_viewport_fixtures::large_scene::Preset;
use bc_viewport_gpu::{FrameStyle, GpuBackendAdapter, GpuSceneBuffers, HeadlessRenderer};
use bc_viewport_types::DisplayMode;
use std::{ffi::OsString, fmt, time::Instant};

#[derive(Clone, Copy, Debug)]
pub struct Factors {
    pub preset: Preset,
    pub size: [u32; 2],
    pub mode: DisplayMode,
    pub close_up: bool,
    /// Require the auto-selected sample count. This never changes renderer policy.
    pub require_msaa: Option<u32>,
}

#[derive(Debug)]
pub struct Timings {
    /// Nearest-rank p50/p95/p99 in milliseconds for each interval.
    pub frame: [f64; 3],
    pub prepare_encode: Option<[f64; 3]>,
    pub submit_wait: Option<[f64; 3]>,
}

/// The caller encodes, submits, waits, and returns the instant immediately
/// before submit if exposed. No image copy, map or present belongs in `frame`.
pub fn measure_frames(
    mut frame: impl FnMut() -> Result<Option<Instant>, String>,
) -> Result<Timings, String> {
    for _ in 0..PERF_WARMUP {
        frame()?;
    }
    let mut times = [const { Vec::new() }; 3];
    for _ in 0..PERF_FRAMES {
        let start = Instant::now();
        let split = frame()?;
        let end = Instant::now();
        times[0].push((end - start).as_secs_f64() * 1000.0);
        if let Some(mid) = split {
            times[1].push((mid - start).as_secs_f64() * 1000.0);
            times[2].push((end - mid).as_secs_f64() * 1000.0);
        }
    }
    let [frame, prepare_encode, submit_wait] = times.map(|mut v| {
        if v.len() != PERF_FRAMES {
            return None;
        }
        v.sort_by(f64::total_cmp);
        Some([50., 95., 99.].map(|p| percentile(&v, p)))
    });
    Ok(Timings {
        frame: frame.unwrap(),
        prepare_encode,
        submit_wait,
    })
}

impl fmt::Display for Timings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cell = |a: Option<[f64; 3]>| match a {
            Some([x, y, z]) => format!("fact:{x:.3}/{y:.3}/{z:.3}"),
            None => "not measured".into(),
        };
        write!(
            f,
            "p50/p95/p99_ms frame={} prepare_encode={} submit_wait={}",
            cell(Some(self.frame)),
            cell(self.prepare_encode),
            cell(self.submit_wait)
        )
    }
}

#[derive(Debug, Default)]
pub struct BufferBytes {
    pub vertices: u64,
    pub indices: u64,
    pub edges: u64,
    pub instances: u64,
    pub copies: usize,
}
impl BufferBytes {
    /// Pass each distinct resident scene upload once (not once per draw or pane).
    pub fn from_uploads<'a>(uploads: impl IntoIterator<Item = &'a GpuSceneBuffers>) -> Self {
        let mut b = Self::default();
        for gpu in uploads {
            b.copies += 1;
            b.instances += gpu.instances.size();
            b.indices += gpu.edge_index_bytes();
            for body in &gpu.bodies {
                b.vertices += body.vertices.size();
                b.indices += body.indices.size();
                b.edges += body.edges.size();
            }
        }
        b
    }
    pub fn total(&self) -> u64 {
        self.vertices + self.indices + self.edges + self.instances
    }
}

#[derive(Debug)]
pub struct Measurement {
    pub factors: Factors,
    pub adapter: String,
    pub samples: u32,
    pub timings: Timings,
    pub draws: usize,
    pub buffers: BufferBytes,
    pub target_bytes: u64,
    pub target_formats: String,
    pub rss_kib: Option<u64>,
}
impl fmt::Display for Measurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "fact: {:?} adapter={} samples={} warmup={PERF_WARMUP} frames={PERF_FRAMES}\n{}\nfact:draws={} computed:{:?} buffer_total={} logical_target_bytes={} formats={} rss_KiB_reference={} gpu_pass_times=not measured device_residency=not measured",
            self.factors,
            self.adapter,
            self.samples,
            self.timings,
            self.draws,
            self.buffers,
            self.buffers.total(),
            self.target_bytes,
            self.target_formats,
            self.rss_kib
                .map_or("not measured".into(), |v| format!("fact:{v}"))
        )
    }
}

pub fn measure_single(factors: Factors) -> Result<Measurement, String> {
    measure_single_output(factors, None, true, false).map(|(measurement, ..)| measurement)
}

fn measure_single_output(
    factors: Factors,
    rgba: Option<&std::path::Path>,
    culling: bool,
    backface: bool,
) -> Result<(Measurement, usize, bool), String> {
    let [w, h] = factors.size;
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut renderer = HeadlessRenderer::new(&backend, w, h).map_err(|e| e.to_string())?;
    renderer.set_culling_enabled(culling);
    renderer.set_backface_culling_enabled(backface);
    let target = renderer.target_report();
    if factors
        .require_msaa
        .is_some_and(|s| s != target.sample_count)
    {
        return Err(format!(
            "MSAA not measured: public renderer auto-selected {} samples; no override",
            target.sample_count
        ));
    }
    let mut scene = SceneStore::new();
    scene
        .load(factors.preset.scene())
        .map_err(|e| format!("{e:?}"))?;
    let viewport = ViewportRect::try_new(w.into(), h.into()).map_err(|e| e.to_string())?;
    let mut camera = CameraCore::default();
    camera
        .home(&scene.world_aabb(RevisionView::New), viewport)
        .map_err(|e| e.to_string())?;
    if factors.close_up {
        camera
            .zoom_at(f64::from(w) / 2., f64::from(h) / 2., 0.20, viewport)
            .map_err(|e| e.to_string())?;
    }
    let style = FrameStyle {
        display_mode: factors.mode,
        ..Default::default()
    };
    if let Some(path) = rgba {
        let image = renderer
            .render_rgba8(&scene, &camera, &style)
            .map_err(|e| e.to_string())?;
        std::fs::write(path, image.pixels).map_err(|e| e.to_string())?;
    }
    let timings = measure_frames(|| {
        let mut split = None;
        renderer
            .render_frame_before_submit(&scene, &camera, &style, || split = Some(Instant::now()))
            .map_err(|e| e.to_string())?;
        Ok(split)
    })?;
    let buffers =
        BufferBytes::from_uploads([renderer.scene_buffers().ok_or("missing scene buffers")?]);
    let s = u64::from(target.sample_count);
    // Logical format bits only: D32+S8 or D24+S8. Excludes driver padding.
    let depth = if backend.report.depth32_stencil8 {
        5
    } else {
        4
    };
    let target_bytes =
        u64::from(w) * u64::from(h) * (4 + if s > 1 { 4 * s } else { 0 } + depth * s);
    let stats = renderer.last_stats();
    Ok((
        Measurement {
            factors,
            adapter: backend.report.to_string(),
            samples: target.sample_count,
            timings,
            draws: stats.total_draws,
            buffers,
            target_bytes,
            target_formats: format!("{:?}+{:?}", target.color_format, target.depth_format),
            rss_kib: rss_kib(),
        },
        stats.instances_drawn,
        renderer.last_backface_culling_applied(),
    ))
}

pub fn command(args: impl Iterator<Item = OsString>) -> Result<Measurement, String> {
    const USAGE: &str = "frame-cost [--scene S|L1|L2|p10] [--size WxH] [--msaa 4|1] [--display shaded|edges|wireframe] [--camera full|close] [--cull on|off] [--backface on|off] [--rgba PATH]";
    let mut rgba = None;
    let mut culling = true;
    let mut backface = false;
    let mut config = Factors {
        preset: Preset::L1,
        size: [3840, 2160],
        mode: DisplayMode::ShadedWithEdges,
        close_up: false,
        require_msaa: None,
    };
    let mut args = args.map(|a| a.into_string().map_err(|_| USAGE));
    while let Some(key) = args.next() {
        let val = args.next().ok_or(USAGE)??;
        match (key?.as_str(), val.as_str()) {
            ("--scene", "S") => config.preset = Preset::S,
            ("--scene", "p10") => {
                config.preset = Preset::S;
                config.size = [crate::w3::WIDTH, crate::w3::HEIGHT];
            }
            ("--rgba", path) => rgba = Some(std::path::PathBuf::from(path)),
            ("--scene", "L1") => config.preset = Preset::L1,
            ("--scene", "L2") => config.preset = Preset::L2,
            ("--size", size) => {
                let (w, h) = size.split_once('x').ok_or(USAGE)?;
                config.size = [w.parse().map_err(|_| USAGE)?, h.parse().map_err(|_| USAGE)?];
            }
            ("--msaa", "4") => config.require_msaa = Some(4),
            ("--msaa", "1") => config.require_msaa = Some(1),
            ("--display", "shaded") => config.mode = DisplayMode::Shaded,
            ("--display", "edges") => config.mode = DisplayMode::ShadedWithEdges,
            ("--display", "wireframe") => config.mode = DisplayMode::Wireframe,
            ("--camera", "full") => config.close_up = false,
            ("--camera", "close") => config.close_up = true,
            ("--cull", "on") => culling = true,
            ("--cull", "off") => culling = false,
            ("--backface", "on") => backface = true,
            ("--backface", "off") => backface = false,
            _ => return Err(USAGE.into()),
        }
    }
    let (measurement, instances_drawn, applied) =
        measure_single_output(config, rgba.as_deref(), culling, backface)?;
    println!(
        "fact: culling={culling} backface_culling={backface} backface_applied={applied} instances_drawn={instances_drawn}"
    );
    Ok(measurement)
}
