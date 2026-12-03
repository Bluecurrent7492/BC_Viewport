// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! `cargo run -p bc-viewport-harness --offline [-- <command> [output dir]]`
//! - `golden` (default): the four base golden PNGs + checks (default `target/golden`)
//! - `w3`: display-mode / Ghost / OIT goldens + checks
//! - `w7`: exploded Ghost frame, determinism and pixel-sanity gates
//! - `p10`: the 1,200-instance performance gate (use `--release`)
//! - `swaps`: ten alternating scene generations
//!
//! Exits non-zero on any failed check.

use bc_viewport_harness::{GoldenReport, run_golden, w3, w7};
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let first = args.next();
    if first.as_deref() == Some(std::ffi::OsStr::new("frame-cost")) {
        return match bc_viewport_harness::frame_cost::command(args) {
            Ok(report) => {
                println!("{report}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        };
    }
    let (command, dir) = match first.as_deref().and_then(|a| a.to_str()) {
        Some(c @ ("golden" | "w3" | "w7" | "p10" | "swaps")) => (c.to_owned(), args.next()),
        _ => ("golden".to_owned(), first),
    };
    let out = dir.map_or_else(|| PathBuf::from("target/golden"), PathBuf::from);
    let result: Result<GoldenReport, String> = match command.as_str() {
        "w3" => w3::run_w3_golden(&out),
        "w7" => w7::run_w7_golden(&out),
        "p10" => w3::run_p10(w3::PERF_WARMUP, w3::PERF_FRAMES),
        "swaps" => w3::run_scene_swaps(),
        _ => run_golden(&out),
    };
    match result {
        Ok(report) => {
            print!("{}", report.render());
            if report.all_passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("golden run failed: {e}");
            ExitCode::FAILURE
        }
    }
}
