// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! BC Viewport headless golden harness. Internal tool, `publish = false`.
//!
//! Renders SpindleUnit_A rev C at 1280×720 (reference UI Home, orthographic) for the
//! four `(Dark | Light) × (LightGray | StepColor)` combinations, writes PNGs and
//! runs the quantitative checks. Every check is recorded with its measured
//! value; nothing is skipped when an adapter is missing (the run fails instead).

pub mod w3;
pub mod w7;
pub use w3::frame_cost;

use bc_viewport_core::camera::{CameraCore, ViewportRect};
use bc_viewport_core::scene::{RevisionView, SceneStore};
use bc_viewport_fixtures::spindle_unit_a_rev_c;
use bc_viewport_gpu::{FrameStyle, GpuBackendAdapter, HeadlessRenderer, RgbaImage};
use bc_viewport_types::{ClipPlaneUniform, ThemeKind, ThemePalette};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Combo {
    pub theme: ThemeKind,
    pub step_color: bool,
}

pub const COMBOS: [Combo; 4] = [
    Combo {
        theme: ThemeKind::Dark,
        step_color: false,
    },
    Combo {
        theme: ThemeKind::Dark,
        step_color: true,
    },
    Combo {
        theme: ThemeKind::Light,
        step_color: false,
    },
    Combo {
        theme: ThemeKind::Light,
        step_color: true,
    },
];

impl Combo {
    pub fn file_name(&self) -> &'static str {
        match (self.theme, self.step_color) {
            (ThemeKind::Dark, false) => "dark_light_gray.png",
            (ThemeKind::Dark, true) => "dark_step_color.png",
            (ThemeKind::Light, false) => "light_light_gray.png",
            (ThemeKind::Light, true) => "light_step_color.png",
        }
    }
    /// The base goldens are the edge-less `Shaded` frames; edges are the
    /// default display mode, so this style pins the regression baseline.
    fn style(&self) -> FrameStyle {
        FrameStyle {
            theme: self.theme,
            use_step_color: self.step_color,
            display_mode: bc_viewport_types::DisplayMode::Shaded,
            ..Default::default()
        }
    }
}

/// One named check with its measured value.
#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Default)]
pub struct GoldenReport {
    pub adapter: String,
    pub outputs: Vec<PathBuf>,
    pub checks: Vec<Check>,
}

impl GoldenReport {
    pub fn all_passed(&self) -> bool {
        self.checks.iter().all(|c| c.passed)
    }
    fn push(&mut self, name: impl Into<String>, passed: bool, detail: String) {
        self.checks.push(Check {
            name: name.into(),
            passed,
            detail,
        });
    }
    pub fn render(&self) -> String {
        let mut s = format!("adapter: {}\n", self.adapter);
        for p in &self.outputs {
            let _ = writeln!(s, "png: {}", p.display());
        }
        for c in &self.checks {
            let _ = writeln!(
                s,
                "[{}] {} — {}",
                if c.passed { "PASS" } else { "FAIL" },
                c.name,
                c.detail
            );
        }
        s
    }
}

/// Golden criteria: `max_channel_diff ≤ 1/255` and `diff_pixel_ratio ≤ 0.1 %`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffStats {
    pub max_channel_diff: u8,
    pub diff_pixels: usize,
    pub total_pixels: usize,
}

impl DiffStats {
    pub fn ratio(&self) -> f64 {
        self.diff_pixels as f64 / self.total_pixels as f64
    }
    pub fn within_p9(&self) -> bool {
        self.max_channel_diff <= 1 && self.ratio() <= 0.001
    }
}

/// A pixel differs when any of its four channels differs at all.
pub fn diff_stats(a: &RgbaImage, b: &RgbaImage) -> DiffStats {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "image sizes must match"
    );
    let mut max_channel_diff = 0;
    let mut diff_pixels = 0;
    for (pa, pb) in a.pixels.chunks_exact(4).zip(b.pixels.chunks_exact(4)) {
        let d = pa
            .iter()
            .zip(pb)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        max_channel_diff = max_channel_diff.max(d);
        diff_pixels += usize::from(d != 0);
    }
    DiffStats {
        max_channel_diff,
        diff_pixels,
        total_pixels: a.pixels.len() / 4,
    }
}

/// CSS `radial-gradient(120% 90% at 50% 18%, vp_top, vp_bot 78%)` evaluated in
/// `f64` at the pixel centre, interpolated in sRGB like a browser does.
pub fn css_background_rgb8(x: u32, y: u32, width: u32, height: u32, theme: ThemeKind) -> [u8; 3] {
    let p = ThemePalette::for_kind(theme);
    let (w, h) = (f64::from(width), f64::from(height));
    let dx = (f64::from(x) + 0.5 - 0.5 * w) / (1.2 * w);
    let dy = (f64::from(y) + 0.5 - 0.18 * h) / (0.9 * h);
    let t = (dx.hypot(dy) / 0.78).clamp(0.0, 1.0);
    core::array::from_fn(|c| {
        let top = f64::from(p.vp_top[c]);
        let bot = f64::from(p.vp_bot[c]);
        ((top * (1.0 - t) + bot * t) * 255.0).round() as u8
    })
}

/// reference UI tokens as 8-bit hex values (`--vp-top` / `--vp-bot` in the prototype).
pub fn studio_background_hex(theme: ThemeKind) -> ([u8; 3], [u8; 3]) {
    match theme {
        ThemeKind::Dark => ([0x3a, 0x41, 0x4b], [0x15, 0x17, 0x1b]),
        ThemeKind::Light => ([0xf6, 0xf7, 0xf9], [0xc5, 0xcc, 0xd4]),
    }
}

fn pixel(img: &RgbaImage, x: u32, y: u32) -> [u8; 3] {
    let i = (y * img.width + x) as usize * 4;
    [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]]
}

fn max_diff3(a: [u8; 3], b: [u8; 3]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

pub fn write_png(path: &Path, img: &RgbaImage) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), img.width, img.height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    // The pixels are display-encoded sRGB; say so instead of leaving it to viewers.
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut w = enc.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(&img.pixels).map_err(|e| e.to_string())
}

pub fn read_png(path: &Path) -> Result<RgbaImage, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader = png::Decoder::new(BufReader::new(file))
        .read_info()
        .map_err(|e| e.to_string())?;
    let mut buf = vec![
        0;
        reader
            .output_buffer_size()
            .ok_or("png buffer size overflows")?
    ];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "unexpected png format {:?}/{:?}",
            info.color_type, info.bit_depth
        ));
    }
    buf.truncate(info.buffer_size());
    Ok(RgbaImage {
        width: info.width,
        height: info.height,
        pixels: buf,
    })
}

/// Mean over the mask of the mean absolute channel difference (0–255 scale).
fn mean_abs_diff(a: &RgbaImage, b: &RgbaImage, mask: &[bool]) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for (i, &m) in mask.iter().enumerate() {
        if m {
            let d: f64 = (0..3)
                .map(|c| f64::from(a.pixels[i * 4 + c].abs_diff(b.pixels[i * 4 + c])))
                .sum();
            sum += d / 3.0;
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

/// Mean per-pixel chroma (`max − min` of RGB) over the mask.
fn mean_chroma(img: &RgbaImage, mask: &[bool]) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for (i, &m) in mask.iter().enumerate() {
        if m {
            let px = &img.pixels[i * 4..i * 4 + 3];
            sum += f64::from(
                px.iter().max().copied().unwrap_or(0) - px.iter().min().copied().unwrap_or(0),
            );
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

pub fn run_golden(out_dir: &Path) -> Result<GoldenReport, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let backend = GpuBackendAdapter::new().map_err(|e| e.to_string())?;
    let mut report = GoldenReport {
        adapter: backend.report.to_string(),
        ..Default::default()
    };

    let mut scene = SceneStore::new();
    scene
        .load(spindle_unit_a_rev_c().scene)
        .map_err(|e| format!("{e:?}"))?;
    let empty = SceneStore::new();
    let viewport =
        ViewportRect::try_new(f64::from(WIDTH), f64::from(HEIGHT)).map_err(|e| e.to_string())?;
    let mut camera = CameraCore::default(); // reference UI Home orthographic view
    camera
        .home(&scene.world_aabb(RevisionView::New), viewport)
        .map_err(|e| e.to_string())?;

    let mut renderer = HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;
    let target = renderer.target_report();
    report.push(
        "render target",
        format!("{:?}", target.color_format) == "Rgba8UnormSrgb",
        format!("{target:?}"),
    );

    let mut images: Vec<(Combo, RgbaImage, Vec<bool>)> = Vec::new();
    for combo in COMBOS {
        let bg = renderer
            .render_rgba8(&empty, &camera, &combo.style())
            .map_err(|e| e.to_string())?;
        let img = renderer
            .render_rgba8(&scene, &camera, &combo.style())
            .map_err(|e| e.to_string())?;
        let name = combo.file_name();

        // 1. Background vs the CSS gradient (independent f64 evaluation, whole frame).
        let mut worst = 0;
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                worst = worst.max(max_diff3(
                    pixel(&bg, x, y),
                    css_background_rgb8(x, y, WIDTH, HEIGHT, combo.theme),
                ));
            }
        }
        report.push(
            format!("{name}: background == CSS gradient"),
            worst <= 1,
            format!("max_channel_diff={worst}/255 over {} px", WIDTH * HEIGHT),
        );

        // 2. reference UI tokens: gradient centre = vp_top, bottom corners = vp_bot (no double gamma).
        let (top, bot) = studio_background_hex(combo.theme);
        let centre = pixel(&bg, WIDTH / 2, (0.18 * f64::from(HEIGHT)) as u32);
        let corners = [pixel(&bg, 0, HEIGHT - 1), pixel(&bg, WIDTH - 1, HEIGHT - 1)];
        let top_ok = max_diff3(centre, top) <= 1;
        let bot_ok = corners.iter().all(|c| max_diff3(*c, bot) <= 1);
        report.push(
            format!("{name}: token pixels"),
            top_ok && bot_ok,
            format!("centre(640,129)={centre:?} vs vp_top={top:?}; corners={corners:?} vs vp_bot={bot:?}"),
        );
        let top_mid = pixel(&bg, WIDTH / 2, 0);
        report.push(
            format!("{name}: top-centre probe"),
            max_diff3(
                top_mid,
                css_background_rgb8(WIDTH / 2, 0, WIDTH, HEIGHT, combo.theme),
            ) <= 1,
            format!("(640,0)={top_mid:?} (CSS gradient is already ~26% toward vp_bot there)"),
        );

        // Model mask: pixels the model changed relative to the empty scene.
        let mask: Vec<bool> = bg
            .pixels
            .chunks_exact(4)
            .zip(img.pixels.chunks_exact(4))
            .map(|(a, b)| a.iter().zip(b).any(|(x, y)| x.abs_diff(*y) > 1))
            .collect();
        let covered = mask.iter().filter(|m| **m).count();
        report.push(
            format!("{name}: model drawn"),
            covered > 20_000,
            format!(
                "covered={covered} px ({:.1}%)",
                100.0 * covered as f64 / f64::from(WIDTH * HEIGHT)
            ),
        );

        // 3. Determinism: same renderer again, and a renderer created for this
        //    combination (so every combination exercises first-use initialisation).
        let again = renderer
            .render_rgba8(&scene, &camera, &combo.style())
            .map_err(|e| e.to_string())?;
        let mut second =
            HeadlessRenderer::new(&backend, WIDTH, HEIGHT).map_err(|e| e.to_string())?;
        let fresh = second
            .render_rgba8(&scene, &camera, &combo.style())
            .map_err(|e| e.to_string())?;
        for (label, other) in [("repeat", &again), ("fresh renderer", &fresh)] {
            let d = diff_stats(&img, other);
            report.push(
                format!("{name}: determinism ({label})"),
                d.within_p9(),
                format!(
                    "max_channel_diff={}/255, diff_pixels={} ({:.4}%)",
                    d.max_channel_diff,
                    d.diff_pixels,
                    100.0 * d.ratio()
                ),
            );
        }

        let path = out_dir.join(name);
        write_png(&path, &img)?;
        let back = read_png(&path)?;
        report.push(
            format!("{name}: png round trip"),
            back == img,
            format!(
                "{} bytes",
                std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0)
            ),
        );
        report.outputs.push(path);
        images.push((combo, img, mask));
    }

    // 4. LightGray vs StepColor inside the model region.
    for theme in [ThemeKind::Dark, ThemeKind::Light] {
        let find = |step| {
            images
                .iter()
                .find(|(c, ..)| c.theme == theme && c.step_color == step)
                .expect("combo rendered")
        };
        let (_, gray, gray_mask) = find(false);
        let (_, step, step_mask) = find(true);
        let mask: Vec<bool> = gray_mask
            .iter()
            .zip(step_mask)
            .map(|(a, b)| *a || *b)
            .collect();
        let diff = mean_abs_diff(gray, step, &mask);
        let (cg, cs) = (mean_chroma(gray, gray_mask), mean_chroma(step, step_mask));
        report.push(
            format!("{theme:?}: LightGray vs StepColor model colour"),
            diff >= 10.0 && cs > cg,
            format!("mean |Δ| over model = {diff:.2}/255; mean chroma gray={cg:.2}, step={cs:.2}"),
        );
    }

    // 5. ClipPlaneUniform.active_count = 0 must not change a single pixel.
    let base = Combo {
        theme: ThemeKind::Dark,
        step_color: false,
    };
    let ignored = FrameStyle {
        clip: ClipPlaneUniform {
            planes: [[0.0, 0.0, 0.0, 1.0]; 3],
            active_count: 0,
            _pad: [0; 3],
        },
        ..base.style()
    };
    let reference = &images[0].1;
    let with_inactive = renderer
        .render_rgba8(&scene, &camera, &ignored)
        .map_err(|e| e.to_string())?;
    let d = diff_stats(reference, &with_inactive);
    report.push(
        "ClipPlaneUniform.active_count=0 has no effect",
        d.diff_pixels == 0,
        format!(
            "planes set to reject everything but inactive: diff_pixels={}, max_channel_diff={}",
            d.diff_pixels, d.max_channel_diff
        ),
    );

    // 6. wgpu validation log.
    let (errors, warnings) = (backend.validation.errors(), backend.validation.warnings());
    report.push(
        "wgpu validation",
        errors == 0 && warnings == 0,
        format!("errors={errors}, warnings={warnings}"),
    );
    Ok(report)
}
