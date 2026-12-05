// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Pure surface decision logic. Real surface creation needs a live `NSView`,
//! `UIView` or `ANativeWindow` on its own OS; fabricating one here would be
//! undefined behaviour and hand-written platform bindings are excluded by the
//! crate's contract, so creation/presentation are physical-device checks.

use super::*;
use wgpu::CompositeAlphaMode;
use wgpu::TextureFormat;

#[test]
fn bgra_srgb_is_preferred_then_rgba_srgb() {
    assert_eq!(
        choose_color_format(&[
            TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Rgba8Unorm,
        ])
        .unwrap(),
        TextureFormat::Bgra8UnormSrgb
    );
    assert_eq!(
        choose_color_format(&[TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm]).unwrap(),
        TextureFormat::Rgba8UnormSrgb
    );
    // Capability order never overrides the sRGB requirement.
    assert_eq!(
        choose_color_format(&[
            TextureFormat::Rgba8Unorm,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8UnormSrgb,
        ])
        .unwrap(),
        TextureFormat::Rgba8UnormSrgb
    );
}

#[test]
fn non_srgb_and_empty_format_lists_fail_closed() {
    for formats in [
        Vec::new(),
        vec![TextureFormat::Rgba8Unorm],
        vec![TextureFormat::Bgra8Unorm],
        vec![TextureFormat::Bgra8Unorm, TextureFormat::Rgba8Unorm],
        vec![TextureFormat::Rgba16Float],
    ] {
        let error = choose_color_format(&formats).unwrap_err();
        assert!(
            error.0.contains("no BGRA8/RGBA8 sRGB format"),
            "{}",
            error.0
        );
    }
}

#[test]
fn fifo_and_opaque_are_chosen_from_capabilities() {
    for alpha_modes in [
        vec![CompositeAlphaMode::Opaque],
        vec![
            CompositeAlphaMode::Inherit,
            CompositeAlphaMode::Opaque,
            CompositeAlphaMode::PostMultiplied,
        ],
    ] {
        let config =
            choose_config(&[TextureFormat::Bgra8UnormSrgb], &alpha_modes, 640, 480).unwrap();
        assert_eq!(config.format, TextureFormat::Bgra8UnormSrgb);
        assert_eq!(config.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(config.alpha_mode, CompositeAlphaMode::Opaque);
        assert_eq!(config.usage, wgpu::TextureUsages::RENDER_ATTACHMENT);
        assert_eq!([config.width, config.height], [640, 480]);
    }
    // No Opaque offered: the first mode is taken rather than failing.
    assert_eq!(
        choose_alpha_mode(&[CompositeAlphaMode::PreMultiplied]).unwrap(),
        CompositeAlphaMode::PreMultiplied
    );
    assert_eq!(
        choose_alpha_mode(&[
            CompositeAlphaMode::Inherit,
            CompositeAlphaMode::PostMultiplied
        ])
        .unwrap(),
        CompositeAlphaMode::Inherit
    );
    assert!(choose_alpha_mode(&[]).is_err());
}

#[test]
fn extent_axis_budget_and_overflow_are_rejected() {
    let max = 8192;
    assert!(validate_extent(1, 1, max).is_ok());
    assert!(validate_extent(max, max, max).is_err(), "budget");
    assert!(validate_extent(4096, 4096, max).is_ok(), "exactly 16777216");
    assert!(validate_extent(4097, 4096, max).is_err(), "one over budget");
    assert!(validate_extent(0, 1, max).is_err());
    assert!(validate_extent(1, 0, max).is_err());
    assert!(validate_extent(max + 1, 1, max).is_err());
    assert!(validate_extent(1, max + 1, max).is_err());
    // u32::MAX * u32::MAX must not wrap into an accepted tiny product.
    assert!(validate_extent(u32::MAX, u32::MAX, u32::MAX).is_err());
    assert!(validate_extent(65536, 256, u32::MAX).is_ok());
    assert!(validate_extent(65536, 257, u32::MAX).is_err());
    assert_eq!(MAX_SURFACE_PIXELS, 16_777_216);
}

#[test]
fn recovery_machine_allows_one_reconfigure_per_lost_or_outdated() {
    for recovered in [AcquireOutcome::Lost, AcquireOutcome::Outdated] {
        let mut machine = AcquireRecovery::default();
        assert_eq!(machine.step(recovered), RecoveryAction::Reconfigure);
        assert_eq!(
            machine.step(AcquireOutcome::Acquired),
            RecoveryAction::Draw { suboptimal: false }
        );
    }
}

#[test]
fn recovery_machine_second_failure_is_typed() {
    for (recovered, expected) in [
        (AcquireOutcome::Lost, SurfaceAcquireError::Lost),
        (AcquireOutcome::Outdated, SurfaceAcquireError::Outdated),
    ] {
        let mut machine = AcquireRecovery::default();
        assert_eq!(machine.step(recovered), RecoveryAction::Reconfigure);
        assert_eq!(
            machine.step(recovered),
            RecoveryAction::Fail(expected),
            "only one reconfigure is allowed"
        );
        assert_eq!(machine.step(recovered), RecoveryAction::Fail(expected));
    }
    // The single recovery budget is shared: Outdated then Lost also fails.
    let mut machine = AcquireRecovery::default();
    assert_eq!(
        machine.step(AcquireOutcome::Outdated),
        RecoveryAction::Reconfigure
    );
    assert_eq!(
        machine.step(AcquireOutcome::Lost),
        RecoveryAction::Fail(SurfaceAcquireError::Lost)
    );
}

#[test]
fn timeout_occluded_and_validation_are_typed_without_retry() {
    for (outcome, expected) in [
        (AcquireOutcome::Timeout, SurfaceAcquireError::Timeout),
        (AcquireOutcome::Occluded, SurfaceAcquireError::Occluded),
        (AcquireOutcome::Validation, SurfaceAcquireError::Validation),
    ] {
        let mut machine = AcquireRecovery::default();
        assert_eq!(machine.step(outcome), RecoveryAction::Fail(expected));
        // A failure is not a recovery attempt, so a later Lost still recovers once.
        assert_eq!(
            machine.step(AcquireOutcome::Lost),
            RecoveryAction::Reconfigure
        );
    }
    for error in [
        SurfaceAcquireError::Lost,
        SurfaceAcquireError::Outdated,
        SurfaceAcquireError::Timeout,
        SurfaceAcquireError::Occluded,
        SurfaceAcquireError::Validation,
    ] {
        assert!(!GpuError::from(error).0.is_empty());
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn recovery_machine_draws_suboptimal_and_never_reconfigures_inline() {
    let mut machine = AcquireRecovery::default();
    assert_eq!(
        machine.step(AcquireOutcome::Suboptimal),
        RecoveryAction::Draw { suboptimal: true }
    );
    // The next acquire is a fresh frame and is not itself a recovery attempt.
    assert_eq!(
        machine.step(AcquireOutcome::Acquired),
        RecoveryAction::Draw { suboptimal: false }
    );
}

/// A scripted swapchain drives the real acquire driver, so configure order,
/// the pending `Suboptimal` flag and configure failures are asserted without a
/// native surface. This is the seam that makes the claims testable.
struct Scripted {
    script: Vec<(AcquireOutcome, &'static str)>,
    cursor: usize,
    configures: Vec<usize>,
    fail_configure: Option<SurfaceAcquireError>,
    fails_left: usize,
    unusable: bool,
    /// Polls the shared driver performed on this fake.
    polls: usize,
    /// Outcomes consumed by `ConfigureOps::configure`, in order.
    outcomes: Vec<AttemptOutcome>,
    /// Reason this fake ended the swapchain, reported like the native driver.
    terminal_reason: Option<String>,
}

impl Scripted {
    fn new(script: Vec<(AcquireOutcome, &'static str)>) -> Self {
        Self {
            script,
            cursor: 0,
            configures: Vec::new(),
            fail_configure: None,
            fails_left: 0,
            unusable: false,
            polls: 0,
            outcomes: Vec::new(),
            terminal_reason: None,
        }
    }

    fn failing(mut self, error: SurfaceAcquireError, times: usize) -> Self {
        self.fail_configure = Some(error);
        self.fails_left = times;
        self
    }
}

/// The seam's image: identical lifecycle to the native one, no queue.
#[derive(Debug)]
struct SeamFrame {
    label: &'static str,
}

// Only the label is compared, so `Result<SeamFrame, _>` stays assertable.
impl PartialEq for SeamFrame {
    fn eq(&self, other: &Self) -> bool {
        self.label == other.label
    }
}

impl SeamFrame {
    fn label(&self) -> &'static str {
        self.label
    }
}

impl FrameImage for SeamFrame {
    fn present(self) {}
}

impl SwapchainOps for Scripted {
    type Image = SeamFrame;

    fn reconfigure(&mut self) -> Result<(), SurfaceAcquireError> {
        if self.fails_left > 0 {
            self.fails_left -= 1;
            // The same recorder the native swapchain calls, so a failure cannot be
            // reported here without persisting a reason.
            let spread = record_configure_verdict(
                &mut self.terminal_reason,
                configure_verdict(true, false),
                "configure failed",
            );
            self.unusable = spread.is_err();
            return spread.map_err(|_| self.fail_configure.unwrap());
        }
        // Logged as "after N acquires" so ordering between acquire and
        // reconfigure is visible in the assertions.
        self.configures.push(self.cursor);
        Ok(())
    }

    fn acquire(&mut self) -> (AcquireOutcome, Option<Self::Image>) {
        let (outcome, frame) = self.script[self.cursor.min(self.script.len() - 1)];
        self.cursor += 1;
        (outcome, Some(SeamFrame { label: frame }))
    }

    fn terminal(&self) -> Option<SurfaceAcquireError> {
        self.unusable.then_some(SurfaceAcquireError::Unusable)
    }

    fn poll(&mut self) -> Option<String> {
        self.polls += 1;
        self.unusable.then(|| "lost".to_string())
    }

    fn mark_unusable(&mut self, reason: String) {
        self.unusable = true;
        self.terminal_reason.get_or_insert(reason);
    }

    fn take_terminal_reason(&mut self) -> Option<String> {
        self.terminal_reason.clone()
    }
}

impl ConfigureOps for Scripted {
    fn configure(&mut self, extent: [u32; 2]) -> AttemptOutcome {
        if self.outcomes.is_empty() {
            return AttemptOutcome::Ok;
        }
        let _ = extent;
        self.outcomes.remove(0)
    }
}

/// One presentation through the production driver, with the seam recording what
/// the frame did. `prepare_fails` models input the renderer rejects before it
/// needs an image.
#[derive(Default)]
struct SeamSink {
    /// Labels of the frames the driver handed to `draw`.
    drawn: Vec<&'static str>,
    prepare_fails: bool,
    /// Return an error without presenting: the guard is dropped unpresented.
    draw_fails: bool,
}

impl FrameSink<SeamFrame> for SeamSink {
    fn prepare(&mut self) -> Result<(), GpuError> {
        if self.prepare_fails {
            return Err(GpuError("rejected before acquisition".into()));
        }
        Ok(())
    }

    fn draw(&mut self, frame: FrameGuard<'_, SeamFrame>) -> Result<(), GpuError> {
        self.drawn.push(frame.image().label);
        if self.draw_fails {
            // Dropped unpresented: the guard records the abandonment.
            return Err(GpuError("failed after acquisition".into()));
        }
        frame.present();
        Ok(())
    }
}

/// Poll counts are the production driver's, not a re-description of it: the
/// renderer and this test call the same `drive_frame`.
#[test]
fn production_driver_polls_device_loss_twice_per_frame_and_thrice_with_a_reconfigure() {
    let mut sink = SeamSink::default();

    let mut normal = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    let mut state = AcquireState::default();
    drive_frame(&mut normal, &mut sink, &mut state).unwrap();
    assert_eq!(
        normal.polls, 2,
        "one poll before acquire, one after present"
    );
    assert_eq!(sink.drawn, vec!["frame"]);

    // A frame whose acquire has to reconfigure first pays one extra poll: the
    // reconfigure is its own wgpu boundary.
    sink.drawn.clear();
    let mut reconfiguring = Scripted::new(vec![
        (AcquireOutcome::Suboptimal, "first"),
        (AcquireOutcome::Acquired, "second"),
    ]);
    let mut state = AcquireState::default();
    drive_frame(&mut reconfiguring, &mut sink, &mut state).unwrap();
    assert!(
        state.pending_reconfigure,
        "a Suboptimal frame asks for the next reconfigure"
    );
    let with_suboptimal = reconfiguring.polls;
    assert_eq!(
        with_suboptimal, 2,
        "the first frame itself did not reconfigure"
    );

    reconfiguring.polls = 0;
    sink.drawn.clear();
    drive_frame(&mut reconfiguring, &mut sink, &mut state).unwrap();
    assert_eq!(
        reconfiguring.polls, 3,
        "pre-acquire, the reconfigure, and after present"
    );
    // The driver owns every poll: two per frame plus one per configure boundary.
    // `configure_once` performs none, and `reconfigure_and_poll` is the only
    // caller that pairs a configure with a poll.
    assert_eq!(
        reconfiguring.polls,
        2 + reconfiguring.configures.len(),
        "polls are two per frame plus one per configure boundary"
    );
    assert!(!state.pending_reconfigure);
    assert_eq!(sink.drawn, vec!["second"]);
}

/// A frame rejected before the acquire never touches the swapchain, and a failure
/// after the acquire asks the next acquire for one reconfigure.
/// A configure boundary is one poll, owned by the driver: the configure call
/// itself contains no loss poll, so native and scripted cannot differ in count.
#[test]
fn configure_boundary_owns_exactly_one_poll() {
    // The pure policy has no device access at all.
    assert_eq!(configure_verdict(false, false), ConfigureVerdict::Ready);
    assert_eq!(configure_verdict(true, false), ConfigureVerdict::Unusable);

    // One pending reconfigure plus one acquire is three polls: the driver's
    // pre-acquire poll, the boundary poll, and the post-present poll.
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    let mut state = AcquireState {
        pending_reconfigure: true,
    };
    let mut sink = SeamSink::default();
    drive_frame(&mut scripted, &mut sink, &mut state).unwrap();
    assert_eq!(scripted.configures.len(), 1);
    assert_eq!(
        scripted.polls, 3,
        "pre-acquire + one configure boundary + post-present"
    );
}

/// The native branch and the scripted branch record through one function, so a
/// configure verdict can never become `Unusable` without a persisted reason. This
/// exercises the function the native swapchain calls, then proves a later frame
/// sees the reason through the production gate.
#[test]
fn configure_verdict_records_the_reason_before_returning_unusable() {
    let mut terminal: Option<String> = None;
    let error = record_configure_verdict(
        &mut terminal,
        configure_verdict(true, false),
        "configure failed: out of memory",
    )
    .expect_err("a failed configure is terminal");
    assert_eq!(error, SurfaceAcquireError::Unusable);
    assert_eq!(
        terminal.as_deref(),
        Some("configure failed: out of memory"),
        "the native branch records before returning"
    );

    // A second failure keeps the first reason.
    record_configure_verdict(&mut terminal, configure_verdict(true, true), "device lost")
        .expect_err("still terminal");
    assert_eq!(terminal.as_deref(), Some("configure failed: out of memory"));

    // A clean configure is the only ready path and records nothing.
    let mut fresh: Option<String> = None;
    record_configure_verdict(&mut fresh, configure_verdict(false, false), "unused")
        .expect("a clean configure is ready");
    assert_eq!(fresh, None);

    // The reason survives into a later frame: the target adopts it and then
    // refuses, so a dead native swapchain cannot be used again silently.
    let mut target = TerminalState::default();
    if let Some(reason) = terminal {
        target.set(reason);
    }
    let mut ops = Scripted::new(vec![(AcquireOutcome::Acquired, "never")]);
    let mut sink = SeamSink::default();
    let mut state = AcquireState::default();
    let refused = guarded_frame(&mut target, &mut ops, &mut sink, &mut state);
    assert_eq!(
        refused.err().map(|error| error.0),
        Some("surface is unusable: configure failed: out of memory".to_string())
    );
    assert_eq!(ops.polls, 0);
    assert_eq!(ops.cursor, 0);
}

/// A terminal reason is kept by the target, seeded into every driver call, and
/// never replaced: every later public operation reports the same reason and
/// reaches no swapchain call at all.
#[test]
fn terminal_reason_survives_and_blocks_every_operation() {
    let mut state = AcquireState::default();
    let mut sink = SeamSink::default();

    // The driver's own reconfigure failure ends the swapchain. `guarded_frame` is
    // the production gate, so this seeds the target the way production does.
    let mut terminal = TerminalState::default();
    let mut failing = Scripted::new(vec![(AcquireOutcome::Lost, "discarded")])
        .failing(SurfaceAcquireError::Unusable, usize::MAX);
    let result = guarded_frame(&mut terminal, &mut failing, &mut sink, &mut state);
    assert_eq!(
        result.err().map(|error| error.0),
        Some(SurfaceAcquireError::Unusable.to_string())
    );
    assert_eq!(terminal.reason(), Some("configure failed"));

    // Every later call is refused by the gate, and the first reason survives even
    // though the driver would now report a different one.
    let mut blocked = Scripted::new(vec![(AcquireOutcome::Acquired, "never")]);
    for _ in 0..3 {
        assert_eq!(
            guarded_frame(&mut terminal, &mut blocked, &mut sink, &mut state)
                .err()
                .map(|error| error.0),
            Some("surface is unusable: configure failed".to_string())
        );
    }
    assert_eq!(terminal.reason(), Some("configure failed"));
    assert_eq!(blocked.cursor, 0, "no acquire was attempted");
    assert_eq!(blocked.configures, Vec::<usize>::new());
    assert_eq!(blocked.polls, 0, "not even a loss poll");
    assert_eq!(
        terminal.acquire_error(),
        Some(SurfaceAcquireError::Unusable),
        "acquire is refused with the same reason"
    );

    // The single writer cannot replace a recorded reason either.
    terminal.set("a later failure".to_string());
    assert_eq!(terminal.reason(), Some("configure failed"));
}

/// (a) Dropping a frame without presenting abandons it, so the next acquire
/// reconfigures exactly once.
#[test]
fn dropping_a_frame_without_presenting_reconfigures_the_next_acquire_once() {
    let mut state = AcquireState::default();
    {
        let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "abandoned")]);
        let image = drive_acquire(&mut scripted, &mut state).unwrap();
        drop(FrameGuard::new(image, &mut state));
    }
    assert!(
        state.pending_reconfigure,
        "an abandoned image asks for a reconfigure"
    );
    let mut next = Scripted::new(vec![(AcquireOutcome::Acquired, "next")]);
    drive_acquire(&mut next, &mut state).unwrap();
    assert_eq!(
        next.configures,
        vec![0],
        "the reconfigure runs once, before the acquire"
    );
    assert!(!state.pending_reconfigure);
}

/// (b) Presenting consumes the frame without recording an abandonment.
#[test]
fn presenting_a_frame_leaves_the_next_acquire_alone() {
    let mut state = AcquireState::default();
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "presented")]);
    let image = drive_acquire(&mut scripted, &mut state).unwrap();
    let frame = FrameGuard::new(image, &mut state);
    assert_eq!(frame.image().label(), "presented");
    frame.present();
    assert!(
        !state.pending_reconfigure,
        "a presented frame is not abandoned"
    );
    let mut next = Scripted::new(vec![(AcquireOutcome::Acquired, "next")]);
    drive_acquire(&mut next, &mut state).unwrap();
    assert_eq!(next.configures, Vec::<usize>::new());
}

/// (c) A panic inside a draw unwinds through the frame, which records the
/// abandonment on the way out.
#[test]
fn panic_in_draw_still_marks_the_next_acquire_for_reconfigure() {
    struct PanickingSink;
    impl FrameSink<SeamFrame> for PanickingSink {
        fn prepare(&mut self) -> Result<(), GpuError> {
            Ok(())
        }
        fn draw(&mut self, _frame: FrameGuard<'_, SeamFrame>) -> Result<(), GpuError> {
            panic!("draw panicked");
        }
    }
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    let mut state = AcquireState::default();
    let mut sink = PanickingSink;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drive_frame(&mut scripted, &mut sink, &mut state)
    }));
    assert!(outcome.is_err(), "the panic propagated out of draw");
    assert!(
        state.pending_reconfigure,
        "the unwound frame still abandoned its image"
    );
    let mut next = Scripted::new(vec![(AcquireOutcome::Acquired, "next")]);
    drive_acquire(&mut next, &mut state).unwrap();
    assert_eq!(next.configures, vec![0], "exactly one reconfigure");
}

#[test]
fn post_acquire_failure_marks_the_next_acquire_for_one_reconfigure() {
    // Rejected input: no poll, no acquire, no flag. Rendered frames cost two
    // polls, so a rejected one must cost zero.
    let mut sink = SeamSink {
        prepare_fails: true,
        ..SeamSink::default()
    };
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    let mut state = AcquireState::default();
    assert!(drive_frame(&mut scripted, &mut sink, &mut state).is_err());
    assert_eq!(scripted.polls, 0, "prepare runs before any poll or acquire");
    assert_eq!(scripted.cursor, 0, "no image was acquired");
    assert!(!state.pending_reconfigure, "nothing was stranded");

    // Failure after acquisition: the image may never come back to the
    // swapchain, so exactly one reconfigure is requested for the next acquire.
    sink.prepare_fails = false;
    sink.draw_fails = true;
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    assert!(drive_frame(&mut scripted, &mut sink, &mut state).is_err());
    assert_eq!(
        scripted.polls, 1,
        "no post-present poll after a failed draw"
    );
    assert!(
        state.pending_reconfigure,
        "the next acquire must reconfigure"
    );

    // The requested reconfigure happens once, then normal frames resume.
    sink.draw_fails = false;
    scripted.polls = 0;
    scripted.configures.clear();
    let mut next = Scripted::new(vec![(AcquireOutcome::Acquired, "next")]);
    drive_frame(&mut next, &mut sink, &mut state).unwrap();
    assert!(!state.pending_reconfigure);
    assert_eq!(next.polls, 3, "the reconfigure is one extra poll");
}

#[test]
fn suboptimal_draws_now_and_reconfigures_exactly_once_on_the_next_acquire() {
    let mut scripted = Scripted::new(vec![
        (AcquireOutcome::Suboptimal, "first"),
        (AcquireOutcome::Acquired, "second"),
    ]);
    let mut state = AcquireState::default();
    assert_eq!(
        drive_acquire(&mut scripted, &mut state).unwrap().label(),
        "first"
    );
    assert_eq!(
        scripted.configures,
        Vec::<usize>::new(),
        "no reconfigure yet"
    );
    assert!(
        state.pending_reconfigure,
        "a Suboptimal frame requests the next reconfigure"
    );
    assert_eq!(
        drive_acquire(&mut scripted, &mut state).unwrap().label(),
        "second"
    );
    assert_eq!(
        scripted.configures,
        vec![1],
        "the pending reconfigure runs once, before the second acquire"
    );
    assert!(!state.pending_reconfigure);
}

/// The configure-failure policy is a pure function, tested directly and used by
/// both the native swapchain and the scripted seam, so the two cannot diverge.
/// Scripted configure step: the same `drive_resize`/`plan_resize` policy the real
/// target uses, so attempt order and rollback handling are executed here.
struct ScriptedConfigure {
    /// Outcome per configure call, consumed in order.
    outcomes: Vec<AttemptOutcome>,
    /// Extents requested, in order.
    calls: Vec<[u32; 2]>,
}

impl ScriptedConfigure {
    fn new(outcomes: Vec<AttemptOutcome>) -> Self {
        Self {
            outcomes,
            calls: Vec::new(),
        }
    }
}

impl ConfigureOps for ScriptedConfigure {
    fn configure(&mut self, extent: [u32; 2]) -> AttemptOutcome {
        self.calls.push(extent);
        if self.outcomes.is_empty() {
            AttemptOutcome::Ok
        } else {
            self.outcomes.remove(0)
        }
    }
}

/// A successful rollback already configured the previous extent, so a pending
/// `Suboptimal` request is satisfied: it clears, and the next acquire performs no
/// reconfigure at all.
#[test]
fn successful_rollback_clears_the_pending_reconfigure() {
    let mut configure = ScriptedConfigure::new(vec![AttemptOutcome::Failed, AttemptOutcome::Ok]);
    let mut state = AcquireState {
        pending_reconfigure: true,
    };
    let plan = drive_resize(&mut configure, [128, 96], [640, 480]);
    assert_eq!(plan, ResizePlan::Reject);
    // The verified function decides the post-condition; the real target applies
    // exactly this value, so the assertion below is about shipped behaviour.
    let outcome = resize_outcome(plan, state.pending_reconfigure);
    assert!(
        !outcome.pending_reconfigure,
        "a successful rollback satisfies the pending Suboptimal request"
    );
    assert_eq!(outcome.extent, None, "the previous extent stays current");
    state.pending_reconfigure = outcome.pending_reconfigure;
    let mut acquire = Scripted::new(vec![(AcquireOutcome::Acquired, "frame")]);
    assert_eq!(
        drive_acquire(&mut acquire, &mut state).unwrap().label(),
        "frame"
    );
    assert_eq!(
        acquire.configures,
        Vec::<usize>::new(),
        "a recovered target must not reconfigure again"
    );
}

#[test]
fn failed_first_configure_rolls_back_and_stays_usable() {
    let mut ops = ScriptedConfigure::new(vec![AttemptOutcome::Failed, AttemptOutcome::Ok]);
    let plan = drive_resize(&mut ops, [128, 96], [640, 480]);
    assert_eq!(plan, ResizePlan::Reject, "the new extent is refused");
    assert_eq!(
        ops.calls,
        vec![[640, 480], [128, 96]],
        "the previous extent is configured again, in that order"
    );
    // The target is still usable afterwards: a later resize to a good extent works.
    let mut again = ScriptedConfigure::new(vec![AttemptOutcome::Ok]);
    assert_eq!(
        drive_resize(&mut again, [128, 96], [800, 600]),
        ResizePlan::Commit
    );
}

#[test]
fn failed_rollback_is_terminal() {
    let mut ops = ScriptedConfigure::new(vec![AttemptOutcome::Failed, AttemptOutcome::Failed]);
    assert_eq!(
        drive_resize(&mut ops, [128, 96], [640, 480]),
        ResizePlan::Terminal
    );
    assert_eq!(ops.calls.len(), 2);
    // Device loss is terminal without any rollback attempt.
    let mut lost = ScriptedConfigure::new(vec![AttemptOutcome::DeviceLost]);
    assert_eq!(
        drive_resize(&mut lost, [128, 96], [640, 480]),
        ResizePlan::Terminal
    );
    assert_eq!(
        lost.calls,
        vec![[640, 480]],
        "a lost device skips the rollback"
    );
}

#[test]
fn successful_first_configure_commits_without_rollback() {
    let mut ops = ScriptedConfigure::new(vec![AttemptOutcome::Ok]);
    assert_eq!(
        drive_resize(&mut ops, [128, 96], [640, 480]),
        ResizePlan::Commit
    );
    assert_eq!(ops.calls, vec![[640, 480]]);
}

#[test]
fn resize_plan_covers_every_outcome_pair() {
    use AttemptOutcome::{DeviceLost, Failed, Ok as Configured};
    assert_eq!(plan_resize(Configured, None), ResizePlan::Commit);
    assert_eq!(plan_resize(Configured, Some(Failed)), ResizePlan::Commit);
    assert_eq!(plan_resize(Failed, Some(Configured)), ResizePlan::Reject);
    assert_eq!(plan_resize(Failed, Some(Failed)), ResizePlan::Terminal);
    assert_eq!(plan_resize(Failed, Some(DeviceLost)), ResizePlan::Terminal);
    assert_eq!(plan_resize(Failed, None), ResizePlan::Terminal);
    assert_eq!(plan_resize(DeviceLost, None), ResizePlan::Terminal);
    assert_eq!(
        plan_resize(DeviceLost, Some(Configured)),
        ResizePlan::Terminal
    );
}

#[test]
fn configure_verdict_is_terminal_for_any_failure() {
    assert_eq!(configure_verdict(false, false), ConfigureVerdict::Ready);
    assert_eq!(configure_verdict(true, false), ConfigureVerdict::Unusable);
    assert_eq!(configure_verdict(false, true), ConfigureVerdict::Unusable);
    assert_eq!(configure_verdict(true, true), ConfigureVerdict::Unusable);
    // The scripted seam derives its terminal state from the same function.
    for (fails, lost, expected) in [
        (false, false, ConfigureVerdict::Ready),
        (true, false, ConfigureVerdict::Unusable),
        (false, true, ConfigureVerdict::Unusable),
    ] {
        assert_eq!(configure_verdict(fails, lost), expected);
    }
}

#[test]
fn failed_pending_reconfigure_is_terminal_and_keeps_the_flag() {
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Suboptimal, "first")]);
    let mut state = AcquireState::default();
    assert_eq!(
        drive_acquire(&mut scripted, &mut state).unwrap().label(),
        "first"
    );
    assert!(state.pending_reconfigure);

    // One policy for scripted and native swapchains: a failed configure is
    // terminal `Unusable` (wgpu has already dropped the presentation, so a retry
    // could only hit the fatal unconfigured-surface path). The pending flag is
    // kept visible so the unapplied extent is not silently "succeeded".
    let mut failing = Scripted::new(vec![(AcquireOutcome::Acquired, "second")])
        .failing(SurfaceAcquireError::Unusable, usize::MAX);
    let mut retry_state = AcquireState {
        pending_reconfigure: true,
    };
    assert_eq!(
        drive_acquire(&mut failing, &mut retry_state),
        Err(SurfaceAcquireError::Unusable)
    );
    assert!(
        retry_state.pending_reconfigure,
        "a terminal configure failure keeps the flag visible"
    );
    assert_eq!(failing.configures, Vec::<usize>::new());
    assert_eq!(
        failing.fails_left,
        usize::MAX - 1,
        "exactly one configure attempt, never a retry loop"
    );
    // A later acquire reports the terminal error without acquiring or
    // configuring again: the terminal check runs before both.
    let before = failing.cursor;
    let attempts = failing.fails_left;
    assert_eq!(
        drive_acquire(&mut failing, &mut retry_state),
        Err(SurfaceAcquireError::Unusable)
    );
    assert_eq!(failing.cursor, before, "no acquire after terminal failure");
    assert_eq!(
        failing.fails_left, attempts,
        "no configure after terminal failure"
    );
}

#[test]
fn scripted_seam_applies_the_same_terminal_policy_as_configure_verdict() {
    // The scripted fake derives its terminal state from `configure_verdict`, so a
    // configure failure and a lost device both end as `Unusable` without retry.
    for (fails, lost) in [(true, false), (false, true)] {
        assert_eq!(
            configure_verdict(fails, lost),
            ConfigureVerdict::Unusable,
            "policy input fails={fails} lost={lost}"
        );
        let mut scripted = Scripted::new(vec![(AcquireOutcome::Lost, "discarded")])
            .failing(SurfaceAcquireError::Unusable, usize::MAX);
        let mut state = AcquireState::default();
        assert_eq!(
            drive_acquire(&mut scripted, &mut state),
            Err(SurfaceAcquireError::Unusable)
        );
    }
}

/// A recovery reconfigure inside one acquire has no rollback, and wgpu leaves
/// the surface unconfigured, so the driver must stop instead of acquiring again.
#[test]
fn failed_recovery_reconfigure_never_acquires_again() {
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Lost, "discarded")])
        .failing(SurfaceAcquireError::Unusable, usize::MAX);
    let mut state = AcquireState::default();
    assert_eq!(
        drive_acquire(&mut scripted, &mut state),
        Err(SurfaceAcquireError::Unusable)
    );
    assert_eq!(
        scripted.fails_left,
        usize::MAX - 1,
        "exactly one reconfigure attempt, then a typed failure"
    );
    assert_eq!(scripted.configures, Vec::<usize>::new());
}

#[test]
fn lost_and_outdated_reconfigure_between_acquires() {
    for outcome in [AcquireOutcome::Lost, AcquireOutcome::Outdated] {
        let mut scripted = Scripted::new(vec![
            (outcome, "discarded"),
            (AcquireOutcome::Acquired, "recovered"),
        ]);
        let mut state = AcquireState::default();
        assert_eq!(
            drive_acquire(&mut scripted, &mut state).unwrap().label(),
            "recovered"
        );
        assert_eq!(
            scripted.configures,
            vec![1],
            "one reconfigure between the two acquires"
        );
        assert!(!state.pending_reconfigure);
    }
}

#[test]
fn second_recovery_failure_configures_once_then_fails_typed() {
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Outdated, "discarded")]);
    let mut state = AcquireState::default();
    assert_eq!(
        drive_acquire(&mut scripted, &mut state),
        Err(SurfaceAcquireError::Outdated)
    );
    assert_eq!(
        scripted.configures,
        vec![1],
        "exactly one reconfigure between the two acquires"
    );
}

#[test]
fn unusable_reconfigure_stops_the_driver_without_a_second_configure() {
    let mut scripted = Scripted::new(vec![(AcquireOutcome::Lost, "discarded")])
        .failing(SurfaceAcquireError::Unusable, usize::MAX);
    let mut state = AcquireState::default();
    assert_eq!(
        drive_acquire(&mut scripted, &mut state),
        Err(SurfaceAcquireError::Unusable)
    );
    assert_eq!(scripted.configures, Vec::<usize>::new());
    assert_eq!(
        scripted.fails_left,
        usize::MAX - 1,
        "no retry after Unusable"
    );
}

#[test]
fn handle_kinds_map_to_their_own_os_only() {
    let hosts = ["macos", "ios", "android", "linux", "windows"];
    for kind in [
        NativeSurfaceKind::AppKit,
        NativeSurfaceKind::UiKit,
        NativeSurfaceKind::AndroidNdk,
        NativeSurfaceKind::Win32,
        NativeSurfaceKind::Wayland,
        NativeSurfaceKind::Xlib,
    ] {
        let supported: Vec<_> = hosts
            .iter()
            .copied()
            .filter(|os| kind.is_supported_on(os))
            .collect();
        let expected = match kind {
            NativeSurfaceKind::AppKit => vec!["macos"],
            NativeSurfaceKind::UiKit => vec!["ios"],
            NativeSurfaceKind::AndroidNdk => vec!["android"],
            NativeSurfaceKind::Win32 => vec!["windows"],
            NativeSurfaceKind::Wayland | NativeSurfaceKind::Xlib => vec!["linux"],
        };
        assert_eq!(supported, expected, "{}", kind.name());
    }
    for (index, kind) in [
        NativeSurfaceKind::AppKit,
        NativeSurfaceKind::UiKit,
        NativeSurfaceKind::AndroidNdk,
        NativeSurfaceKind::Win32,
        NativeSurfaceKind::Wayland,
        NativeSurfaceKind::Xlib,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(NativeSurfaceKind::from_index(index as u32), Some(kind));
        assert_eq!(kind.index(), index as u32);
    }
    assert_eq!(NativeSurfaceKind::from_index(6), None);
    assert_eq!(NativeSurfaceKind::from_index(u32::MAX), None);
}

/// The swapchain itself cannot be created here, but everything the surface path
/// does after acquisition can: the SAME `render_into_view` is driven into a
/// caller-supplied offscreen resolve view for each swapchain channel order.
#[test]
fn shared_core_matches_bgra_and_rgba_resolve_targets() {
    use crate::renderer::{FrameStyle, RenderCore};
    use bc_viewport_core::camera::{CameraCore, ViewportRect};
    use bc_viewport_core::scene::RevisionView;
    use bc_viewport_fixtures::spindle_unit_a_rev_c;

    const SIZE: u32 = 160;
    let backend = GpuBackendAdapter::new().unwrap();
    let mut scene = bc_viewport_core::scene::SceneStore::new();
    scene.load(spindle_unit_a_rev_c().scene).unwrap();
    let mut camera = CameraCore::default();
    camera
        .home(
            &scene.world_aabb(RevisionView::New),
            ViewportRect::try_new(SIZE as f64, SIZE as f64).unwrap(),
        )
        .unwrap();

    let render = |format: TextureFormat| {
        let mut core = RenderCore::new(&backend, SIZE, SIZE, format).unwrap();
        let target = core_target(&backend, format);
        let submission = core
            .render_into_view(&scene, &camera, &FrameStyle::default(), &target)
            .unwrap();
        core.wait(submission).unwrap();
        read_back(&backend, target.texture(), format)
    };
    let rgba = render(TextureFormat::Rgba8UnormSrgb);
    let mut bgra = render(TextureFormat::Bgra8UnormSrgb);
    // Swapchain BGRA presents red/blue reversed relative to the RGBA reference.
    for pixel in bgra.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    let differing = rgba.iter().zip(&bgra).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "BGRA vs RGBA resolve mismatch");
    assert!(rgba.chunks_exact(4).any(|p| p[3] == 255));
    assert_eq!(backend.validation.errors(), 0);
    assert_eq!(backend.validation.warnings(), 0);
    println!(
        "shared render core: BGRA8/RGBA8 resolve identical after channel swap (0/{differing})"
    );
}

fn core_target(backend: &GpuBackendAdapter, format: TextureFormat) -> wgpu::TextureView {
    backend
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen resolve"),
            size: wgpu::Extent3d {
                width: 160,
                height: 160,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn read_back(
    backend: &GpuBackendAdapter,
    texture: &wgpu::Texture,
    format: TextureFormat,
) -> Vec<u8> {
    const SIZE: u32 = 160;
    let pitch = (SIZE * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen readback"),
        size: u64::from(pitch) * u64::from(SIZE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = backend.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    let submission = backend.queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    backend
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    receive.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for row in mapped.chunks_exact(pitch as usize) {
        pixels.extend_from_slice(&row[..(SIZE * 4) as usize]);
    }
    drop(mapped);
    buffer.unmap();
    assert_eq!(format.block_copy_size(None), Some(4));
    pixels
}
