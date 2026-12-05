// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{FrameStyle, HeadlessRenderer, RgbaImage};
use bc_viewport_types::{ProjectionMode, StandardView};

fn viewport() -> ViewportRect {
    ViewportRect::try_new(1280.0, 720.0).unwrap()
}
fn off() -> GuideFlags {
    GuideFlags {
        grid: false,
        view_cube: false,
        trident: false,
        scale_bar: false,
        pivot_pin: false,
    }
}
fn draw(
    renderer: &mut HeadlessRenderer,
    scene: &SceneStore,
    camera: &CameraCore,
    theme: ThemePalette,
    style: GuideStyle,
) -> RgbaImage {
    let mut guides = GuideHudPass::new(renderer.backend(), renderer.target_report()).unwrap();
    guides.prepare(renderer.backend(), scene, camera, viewport(), theme, &style);
    assert!(guides.draw_call_count() <= 5);
    renderer.set_overlay_pass(Box::new(guides));
    renderer
        .render_rgba8(
            scene,
            camera,
            &FrameStyle {
                theme: theme.kind,
                ..Default::default()
            },
        )
        .unwrap()
}
fn pixel(image: &RgbaImage, x: i32, y: i32) -> [u8; 4] {
    let i = (y as usize * image.width as usize + x as usize) * 4;
    image.pixels[i..i + 4].try_into().unwrap()
}
fn near_color(image: &RgbaImage, p: [f64; 2], rgb: [u8; 3], radius: i32, tolerance: u8) -> bool {
    let x = p[0].round() as i32;
    let y = p[1].round() as i32;
    (-radius..=radius).any(|dy| {
        (-radius..=radius).any(|dx| {
            if x + dx < 0
                || x + dx >= image.width as i32
                || y + dy < 0
                || y + dy >= image.height as i32
            {
                return false;
            }
            let c = pixel(image, x + dx, y + dy);
            (0..3).all(|i| c[i].abs_diff(rgb[i]) <= tolerance)
        })
    })
}

#[test]
fn guides_metal_frames_and_cpu_pixel_probes() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene
        .load(bc_viewport_fixtures::spindle_unit_a_rev_c().scene)
        .unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(&scene.world_aabb(scene.revision_view()), viewport())
        .unwrap();
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    // The retained handle exercises repeated prepare after renderer ownership,
    // with the same two pipelines and buffers for all four style variants.
    let shared = std::sync::Arc::new(std::sync::Mutex::new(
        GuideHudPass::new(&backend, renderer.target_report()).unwrap(),
    ));
    for theme in [ThemePalette::DARK, ThemePalette::LIGHT] {
        for use_step_color in [false, true] {
            let frame = FrameStyle {
                theme: theme.kind,
                use_step_color,
                display_mode: bc_viewport_types::DisplayMode::Shaded,
                ..Default::default()
            };
            renderer.set_overlay_pass(Box::new(crate::NoopOverlayPass));
            let before = renderer.render_rgba8(&scene, &camera, &frame).unwrap();
            renderer.set_overlay_pass(Box::new(shared.clone()));
            shared.lock().unwrap().prepare(
                &backend,
                &scene,
                &camera,
                viewport(),
                theme,
                &GuideStyle {
                    flags: off(),
                    ..Default::default()
                },
            );
            let after = renderer.render_rgba8(&scene, &camera, &frame).unwrap();
            assert_eq!(
                before, after,
                "all-off {:?} step={use_step_color}",
                theme.kind
            );
        }
    }
    let layout = GuideLayout::new(viewport(), SafeInsets::default());
    let out = std::env::temp_dir().join("w5");
    std::fs::create_dir_all(&out).unwrap();
    for theme in [ThemePalette::DARK, ThemePalette::LIGHT] {
        renderer.set_overlay_pass(Box::new(crate::NoopOverlayPass));
        let baseline = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    theme: theme.kind,
                    ..Default::default()
                },
            )
            .unwrap();
        let disabled = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: off(),
                ..Default::default()
            },
        );
        assert_eq!(disabled, baseline, "all-off must be byte identical");
        let image = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                orbiting: true,
                ..Default::default()
            },
        );
        let repeat = renderer
            .render_rgba8(
                &scene,
                &camera,
                &FrameStyle {
                    theme: theme.kind,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(image, repeat, "determinism");
        let name = if theme.kind == ThemeKind::Dark {
            "dark"
        } else {
            "light"
        };
        let path = out.join(format!("{name}_guides.rgba"));
        std::fs::write(&path, &image.pixels).unwrap();
        println!("frame {} 1280x720 RGBA8", path.display());

        // The 1px neighborhood avoids the label stroke at the exact endpoint.
        let trident = TridentFrame::from_camera(&camera, layout);
        for a in trident.axes {
            let rgb = match a.axis {
                Axis::X => theme.axis_x,
                Axis::Y => theme.axis_y,
                Axis::Z => theme.axis_z,
            };
            if a.opacity == 1.0 {
                let p = a.dot;
                assert!(
                    near_color(&image, p, rgb.map(|v| (v * 255.0).round() as u8), 1, 1),
                    "axis {:?} endpoint {:?}",
                    a.axis,
                    a.dot
                );
                println!(
                    "{name} {:?} RGB probe {:?}: tolerance 1/255, location ±1px PASS",
                    a.axis, p
                );
            }
        }
        for face in ViewCubeFrame::with_theme(&camera, layout, theme.kind == ThemeKind::Dark).faces
        {
            let p = face.centre;
            assert!(
                near_color(&image, p, face.shade.map(|v| v as u8), 1, 1),
                "face {} shade {:?} at {:?}",
                face.label,
                face.shade,
                p
            );
            println!("{name} {} shade {:?}: ±1/255 PASS", face.label, face.shade);
        }
        let pin = PivotPinState::from_camera(&camera, viewport(), true, true).unwrap();
        let pin_only = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                orbiting: true,
                flags: GuideFlags {
                    pivot_pin: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        // Independent evaluation of the CSS disc: 14px diameter, highlight at
        // 35%/30%, stop at 70%, opacity .92. Fully covered interior pixels avoid
        // dependence on the backend's MSAA sample pattern.
        for (label, offset) in [("highlight", [-2.1, -2.8]), ("orange", [3.0, 2.0])] {
            let x = (pin.screen[0] + offset[0]).floor() as i32;
            let y = (pin.screen[1] + offset[1]).floor() as i32;
            let dx = x as f64 + 0.5 - pin.screen[0];
            let dy = y as f64 + 0.5 - pin.screen[1];
            let t = (((dx / 7.0 + 0.3).hypot(dy / 7.0 + 0.4)) / (1.3_f64.hypot(1.4) * 0.7))
                .clamp(0.0, 1.0) as f32;
            let glow = (0.7 * (1.0 - dx.hypot(dy) / 19.0).powi(2)) as f32;
            let bg = pixel(&baseline, x, y);
            let expected: [u8; 3] = std::array::from_fn(|i| {
                let orange = bc_viewport_types::srgb_to_linear(theme.pivot_pin_rgb[i]);
                let underneath = orange * glow
                    + bc_viewport_types::srgb_to_linear(bg[i] as f32 / 255.0) * (1.0 - glow);
                let srgb =
                    theme.pivot_pin_highlight_rgb[i] * (1.0 - t) + theme.pivot_pin_rgb[i] * t;
                let linear = bc_viewport_types::srgb_to_linear(srgb) * 0.92 + underneath * 0.08;
                let result = if linear <= 0.0031308 {
                    linear * 12.92
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                (result * 255.0).round() as u8
            });
            let actual = pixel(&pin_only, x, y);
            assert!(
                (0..3).all(|i| actual[i].abs_diff(expected[i]) <= 2),
                "pivot {label}: actual={actual:?} expected={expected:?}"
            );
            println!("{name} pivot {label}: RGB={actual:?} expected={expected:?}, ±2/255 PASS");
        }

        let scale =
            ScaleBarHud::from_camera(&camera, viewport(), &ViewportParams::BASELINE).unwrap();
        let scale_only = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: GuideFlags {
                    scale_bar: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        let y = layout.scale_origin[1] as i32;
        let xs: Vec<_> = (80..250)
            .filter(|x| pixel(&scale_only, *x, y) != pixel(&baseline, *x, y))
            .collect();
        let measured = xs.last().unwrap() - xs.first().unwrap();
        assert!((measured as f64 - scale.spec.width_logical_px).abs() <= 1.0);
        println!(
            "{name} scale CPU={} measured={measured} tolerance ±1px PASS",
            scale.spec.width_logical_px
        );

        // The grid-only image isolates depth behavior from screen-space HUD.
        let grid_image = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: GuideFlags {
                    grid: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        let empty = SceneStore::new();
        renderer.set_overlay_pass(Box::new(crate::NoopOverlayPass));
        let background = renderer
            .render_rgba8(
                &empty,
                &camera,
                &FrameStyle {
                    theme: theme.kind,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut floor_pixels = 0;
        let mut occluded = 0;
        for y in (100..650).step_by(3) {
            for x in (100..1150).step_by(3) {
                let model = pixel(&baseline, x, y) != pixel(&background, x, y);
                let changed = pixel(&grid_image, x, y) != pixel(&baseline, x, y);
                if !model && changed {
                    floor_pixels += 1;
                }
                if model && !changed {
                    occluded += 1;
                }
            }
        }
        assert!(floor_pixels > 100, "floor grid visible: {floor_pixels}");
        assert!(occluded > 1000, "opaque depth occludes grid: {occluded}");
        println!(
            "{name} floor pixels={floor_pixels}, depth-occluded model samples={occluded} PASS"
        );
        let bvh = bc_viewport_core::picking::SceneBvh::build(&scene);
        let floor = scene.world_aabb(scene.revision_view()).min[2] as f64;
        let g = GridState::from_camera(&camera, &viewport(), floor).unwrap();
        let mut ray_occluded = 0;
        let mut ray_visible = 0;
        for k in -20..=20 {
            for j in -40..=40 {
                let world =
                    g.world_point([k as f64 * g.spacing_mm, j as f64 * g.spacing_mm * 0.25]);
                let Some(p) = camera.project_world_to_screen(world, viewport()) else {
                    continue;
                };
                if p.x < 100.0 || p.x > 1100.0 || p.y < 100.0 || p.y > 650.0 {
                    continue;
                }
                let x = p.x.round() as i32;
                let y = p.y.round() as i32;
                if let Some(hit) =
                    bvh.pick_surface(&scene, p.x, p.y, viewport(), &camera, &Default::default())
                {
                    let point = glam::DVec3::from_array(hit.world_point);
                    if (world - point).dot(camera.basis().forward())
                        > camera.ortho_height() / 720.0 * 2.0
                        && (-1..=1).all(|dy| {
                            (-1..=1).all(|dx| {
                                pixel(&baseline, x + dx, y + dy)
                                    != pixel(&background, x + dx, y + dy)
                            })
                        })
                    {
                        assert_eq!(
                            pixel(&grid_image, x, y),
                            pixel(&baseline, x, y),
                            "floor line behind CPU ray-hit model"
                        );
                        ray_occluded += 1;
                    }
                } else if pixel(&grid_image, x, y) != pixel(&baseline, x, y) {
                    ray_visible += 1;
                }
            }
        }
        assert!(
            ray_occluded > 10,
            "CPU ray occlusion samples {ray_occluded}"
        );
        assert!(
            ray_visible > 10,
            "CPU floor projection samples {ray_visible}"
        );
        println!(
            "{name} CPU-projected grid lines: visible={ray_visible}, ray-occluded={ray_occluded} PASS"
        );

        let tri_only = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: GuideFlags {
                    trident: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        for a in TridentFrame::from_camera(&camera, layout).axes {
            let rgb = match a.axis {
                Axis::X => theme.axis_x,
                Axis::Y => theme.axis_y,
                Axis::Z => theme.axis_z,
            };
            let p = a.dot;
            let bg = pixel(&baseline, p[0].round() as i32, p[1].round() as i32);
            let expected = std::array::from_fn(|i| {
                let l = bc_viewport_types::srgb_to_linear(rgb[i]) * a.opacity as f32
                    + bc_viewport_types::srgb_to_linear(bg[i] as f32 / 255.0)
                        * (1.0 - a.opacity as f32);
                let s = if l <= 0.0031308 {
                    l * 12.92
                } else {
                    1.055 * l.powf(1.0 / 2.4) - 0.055
                };
                (s * 255.0).round() as u8
            });
            assert!(
                near_color(&tri_only, p, expected, 1, 1),
                "axis {:?} premultiplied alpha",
                a.axis
            );
            println!(
                "{name} {:?} alpha={} blended RGB={expected:?} ±1/255 PASS",
                a.axis, a.opacity
            );
        }

        let idle = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: GuideFlags {
                    pivot_pin: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        assert_eq!(idle, baseline, "idle auto pin absent");
        let old_pivot = camera.pivot().point();
        camera.lock_pivot(camera.center()).unwrap();
        let locked = draw(
            &mut renderer,
            &scene,
            &camera,
            theme,
            GuideStyle {
                flags: GuideFlags {
                    pivot_pin: true,
                    ..off()
                },
                ..Default::default()
            },
        );
        assert_ne!(locked, baseline, "locked idle pin present");
        camera.unlock_pivot();
        camera.set_auto_pivot(old_pivot).unwrap();
    }
    camera.set_projection(ProjectionMode::Perspective);
    let image = draw(
        &mut renderer,
        &scene,
        &camera,
        ThemePalette::DARK,
        GuideStyle::default(),
    );
    std::fs::write(out.join("perspective_guides.rgba"), image.pixels).unwrap();
    let scale_only = draw(
        &mut renderer,
        &scene,
        &camera,
        ThemePalette::DARK,
        GuideStyle {
            flags: GuideFlags {
                scale_bar: true,
                ..off()
            },
            ..Default::default()
        },
    );
    let disabled = draw(
        &mut renderer,
        &scene,
        &camera,
        ThemePalette::DARK,
        GuideStyle {
            flags: off(),
            ..Default::default()
        },
    );
    assert_eq!(scale_only, disabled, "perspective scale absent");
    camera.set_projection(ProjectionMode::Ortho);
    camera.set_standard_view(StandardView::Top, false);
    let top = draw(
        &mut renderer,
        &scene,
        &camera,
        ThemePalette::DARK,
        GuideStyle::default(),
    );
    std::fs::write(out.join("top_guides.rgba"), top.pixels).unwrap();
    println!(
        "extra frames {}/{{perspective,top}}_guides.rgba",
        out.display()
    );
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
    println!("guides validation errors=0 warnings=0; max draws=5");
}

#[test]
fn guides_frame_paths() {
    println!(
        "guides 1280x720 RGBA8 frames: {}/w5/{{dark,light,perspective,top}}_guides.rgba",
        std::env::temp_dir().display()
    );
}

#[test]
fn guides_locked_home_reference_frames() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene
        .load(bc_viewport_fixtures::spindle_unit_a_rev_c().scene)
        .unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(&scene.world_aabb(scene.revision_view()), viewport())
        .unwrap();
    camera.lock_pivot(camera.center()).unwrap();
    let pin = PivotPinState::from_camera(&camera, viewport(), false, true).unwrap();
    assert!(pin.locked);
    assert!((0.0..viewport().width()).contains(&pin.screen[0]));
    assert!((0.0..viewport().height()).contains(&pin.screen[1]));
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    let out = std::env::temp_dir().join("w5");
    std::fs::create_dir_all(&out).unwrap();
    let out = out.canonicalize().unwrap();
    for (theme, name) in [
        (ThemePalette::DARK, "w5_guides_dark.rgba"),
        (ThemePalette::LIGHT, "w5_guides_light.rgba"),
    ] {
        let image = draw(&mut renderer, &scene, &camera, theme, GuideStyle::default());
        assert_eq!(
            (image.width, image.height, image.pixels.len()),
            (1280, 720, 1280 * 720 * 4)
        );
        let path = out.join(name);
        std::fs::write(&path, &image.pixels).unwrap();
        println!("locked Home reference RGBA: {}", path.display());
    }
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

#[test]
fn guides_grid_renders_unpromoted_spacing_when_label_advances() {
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = SceneStore::new();
    scene
        .load(bc_viewport_fixtures::spindle_unit_a_rev_c().scene)
        .unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(&scene.world_aabb(scene.revision_view()), viewport())
        .unwrap();
    camera
        .set_ortho_height(CameraCore::default().ortho_height())
        .unwrap();
    let floor = scene.world_aabb(scene.revision_view()).min[2] as f64;
    let grid = GridState::from_camera(&camera, &viewport(), floor).unwrap();
    assert!(grid.fade < 0.12);
    assert_eq!(grid.spacing_label_mm, grid.spacing_mm * 10.0);
    let theme = ThemePalette::DARK;
    let mut renderer = HeadlessRenderer::new(&backend, 1280, 720).unwrap();
    let baseline = draw(
        &mut renderer,
        &scene,
        &camera,
        theme,
        GuideStyle {
            flags: off(),
            ..Default::default()
        },
    );
    let image = draw(
        &mut renderer,
        &scene,
        &camera,
        theme,
        GuideStyle {
            flags: GuideFlags {
                grid: true,
                ..off()
            },
            ..Default::default()
        },
    );
    // These are major lines of shader spacing, but only faint minor lines if
    // the UI label spacing is accidentally uploaded instead. Avoid either
    // label-major origin line. Its maximum possible alpha bounds the wrong
    // result independently of radial falloff and antialias coverage.
    let wrong_alpha_max = theme.grid_rgba[3] * 0.45 * grid.fade as f32;
    let mut major_probes = 0;
    for i in [-4, -3, -2, -1, 1, 2, 3, 4] {
        for j in -40..=40 {
            let world = grid.world_point([
                i as f64 * grid.spacing_mm * 10.0,
                (j as f64 + 0.5) * grid.spacing_mm,
            ]);
            let Some(p) = camera.project_world_to_screen(world, viewport()) else {
                continue;
            };
            if p.x < 2.0 || p.x >= 1278.0 || p.y < 2.0 || p.y >= 718.0 {
                continue;
            }
            let x = p.x.round() as i32;
            let y = p.y.round() as i32;
            let visible = (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let base = pixel(&baseline, x + dx, y + dy);
                    let actual = pixel(&image, x + dx, y + dy);
                    (0..3).any(|c| {
                        let linear = bc_viewport_types::srgb_to_linear(theme.grid_rgba[c])
                            * wrong_alpha_max
                            + bc_viewport_types::srgb_to_linear(base[c] as f32 / 255.0)
                                * (1.0 - wrong_alpha_max);
                        let srgb = if linear <= 0.0031308 {
                            12.92 * linear
                        } else {
                            1.055 * linear.powf(1.0 / 2.4) - 0.055
                        };
                        let bound = ((srgb * 255.0).round() as u8).abs_diff(base[c]);
                        u16::from(actual[c].abs_diff(base[c])) > u16::from(bound) + 2
                    })
                })
            });
            major_probes += usize::from(visible);
        }
    }
    assert!(
        major_probes > 10,
        "unpromoted major-line probes: {major_probes}"
    );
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
    println!(
        "grid shader spacing={} label={} fade={} major-line probes={major_probes}",
        grid.spacing_mm, grid.spacing_label_mm, grid.fade
    );
}

#[test]
fn guides_shader_portability_and_layout() {
    use wgpu::naga;
    for body in [
        include_str!("../shaders/guides_grid.wgsl"),
        include_str!("../shaders/guides_hud.wgsl"),
    ] {
        let module = naga::front::wgsl::parse_str(&source(body)).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options {
                lang_version: (1, 3),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(words[1], 0x0001_0300);
        let mut options = naga::back::msl::Options {
            lang_version: (2, 0),
            fake_missing_bindings: false,
            ..Default::default()
        };
        for entry in &module.entry_points {
            let mut resources = naga::back::msl::EntryPointResources {
                sizes_buffer: Some(7),
                ..Default::default()
            };
            for binding in 0..5 {
                resources.resources.insert(
                    naga::ResourceBinding { group: 0, binding },
                    naga::back::msl::BindTarget {
                        buffer: Some(binding as u8),
                        ..Default::default()
                    },
                );
            }
            for binding in 0..2 {
                resources.resources.insert(
                    naga::ResourceBinding { group: 1, binding },
                    naga::back::msl::BindTarget {
                        buffer: Some(5 + binding as u8),
                        ..Default::default()
                    },
                );
            }
            options
                .per_entry_point_map
                .insert(entry.name.clone(), resources);
        }
        let (msl, translation) =
            naga::back::msl::write_string(&module, &info, &options, &Default::default()).unwrap();
        assert!(!msl.is_empty());
        for entry in translation.entry_point_names {
            entry.unwrap();
        }
        crate::shaders::assert_hlsl(&module, &info);
        for (_, ty) in module.types.iter() {
            if ty.name.as_deref() == Some("HudProjectionBuffer") {
                let naga::TypeInner::Struct { members, span } = &ty.inner else {
                    panic!()
                };
                assert_eq!(*span as usize, size_of::<HudProjectionBuffer>());
                assert_eq!(
                    members.iter().map(|m| m.offset).collect::<Vec<_>>(),
                    vec![0, 64, 80, 96, 112]
                );
                assert_eq!(align_of::<HudProjectionBuffer>(), 16);
            }
            if ty.name.as_deref() == Some("HudVertex") {
                let naga::TypeInner::Struct { members, span } = &ty.inner else {
                    panic!()
                };
                assert_eq!(*span as usize, size_of::<HudVertex>());
                assert_eq!(
                    members.iter().map(|m| m.offset).collect::<Vec<_>>(),
                    vec![0, 16, 32, 48]
                );
                assert_eq!(align_of::<HudVertex>(), 16);
            }
        }
    }
}
