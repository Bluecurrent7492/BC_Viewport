// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Exploded Ghost image integration gate.
#[test]
fn exploded_ghost_frame_gate() {
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("w7-{}-{id}", std::process::id()));
    std::fs::create_dir(&out).unwrap();
    let report = bc_viewport_harness::w7::run_w7_golden(&out).expect("exploded frame");
    println!("{}", report.render());
    assert!(report.all_passed(), "{}", report.render());
    assert_eq!(report.outputs.len(), 1);
    std::fs::remove_dir_all(out).unwrap();
}
