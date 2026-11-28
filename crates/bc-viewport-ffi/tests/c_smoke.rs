// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

use bc_viewport_core::codec::slart001::{encode_ebom_meta, encode_import_audit, encode_mesh_edges};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

fn checked(output: Output, label: &str) -> Output {
    eprintln!(
        "{label} stdout:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
    eprintln!(
        "{label} stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{label}: {}", output.status);
    output
}

#[test]
fn c99_staticlib_spindle_smoke() {
    match Command::new("cc").arg("--version").output() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP C smoke: cc executable is missing");
            return;
        }
        result => {
            checked(result.expect("execute cc"), "cc version");
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    checked(
        Command::new("cc")
            .args([
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-fsyntax-only",
            ])
            .arg(root.join("include/bc_viewport.h"))
            .output()
            .unwrap(),
        "C99 header gate",
    );
    // Build the staticlib even when this integration test is invoked alone;
    // rustc reports the exact platform-native linker dependencies.
    let build = Command::new(env!("CARGO"))
        .current_dir(&root)
        .args([
            "rustc",
            "--offline",
            "-p",
            "bc-viewport-ffi",
            "--lib",
            "--message-format=json",
            "--",
            "--print",
            "native-static-libs",
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "staticlib build:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    eprintln!(
        "staticlib build: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let artifacts = String::from_utf8(build.stdout).unwrap();
    let flags = artifacts
        .split("\"message\":\"native-static-libs: ")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .expect("rustc native-static-libs diagnostic");
    // Cargo's artifact path is authoritative even with a custom build-dir.
    // This workspace's fixed path has no JSON string escapes.
    let staticlib = PathBuf::from(
        artifacts
            .lines()
            .filter(|l| l.contains("\"compiler-artifact\""))
            .flat_map(|l| l.split('"'))
            .find(|s| s.ends_with("/libbc_viewport_ffi.a"))
            .expect("Cargo staticlib artifact"),
    );
    assert!(staticlib.is_file(), "missing {}", staticlib.display());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // create_dir is the allocator: do not clear or reuse any existing workspace.
    let temp = std::env::temp_dir().join(format!(
        "bc-ffi-c-smoke-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&temp).unwrap();
    let fixture = bc_viewport_fixtures::spindle_unit_a_rev_c().scene;
    let sections = [
        encode_mesh_edges(&fixture.bodies).unwrap(),
        encode_ebom_meta(&fixture.ebom).unwrap(),
        encode_import_audit(&fixture.audit).unwrap(),
    ];
    let mut bin = Vec::new();
    for section in &sections {
        bin.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    for section in sections {
        bin.extend(section);
    }
    let fixture_path = temp.join("spindle.bin");
    fs::write(&fixture_path, bin).unwrap();
    let executable = temp.join("c_smoke");
    checked(
        Command::new("cc")
            .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic"])
            .arg(root.join("tests/c_smoke/main.c"))
            .arg("-I")
            .arg(root.join("include"))
            .arg(&staticlib)
            .args(flags.split_whitespace())
            .arg("-o")
            .arg(&executable)
            .output()
            .unwrap(),
        "C99 smoke link",
    );
    checked(
        Command::new(&executable)
            .arg(&fixture_path)
            .output()
            .unwrap(),
        "C99 smoke run",
    );
    fs::remove_dir_all(temp).unwrap();
}
