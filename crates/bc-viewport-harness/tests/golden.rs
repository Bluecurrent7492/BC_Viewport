// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Gate 2.5: the four golden combinations render and every quantitative check passes.

#[test]
fn four_combination_golden_gate() {
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden");
    let report = bc_viewport_harness::run_golden(&out).expect("golden run");
    println!("{}", report.render());
    assert_eq!(report.outputs.len(), 4);
    assert!(report.all_passed(), "{}", report.render());
}
