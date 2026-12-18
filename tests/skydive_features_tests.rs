use palito::manager::CancelFlag;
use palito_dive::agent::{
    ActionSchema, ActionSpeed, AgentResult, DiveSession, DiveSessionConfig, Grounder, PlanStep,
    Planner, SessionStopReason, build_planner_request_with_options, is_clear_overlay_instruction,
    is_pointer_action, is_sensitive_destructive_step, is_visual_guide_only_instruction,
};
use palito_dive::os::bridge::{BridgeControlEvent, BridgeOsAdapter};
use palito_dive::os::{
    CapturedFrame, DoubleEscapeDetector, HumanTakeoverState, MockOsAdapter, NormalizedCoord,
    OsAdapter, RegionRect, UiAction,
};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn spawn_mock_bridge<F>(handler: F) -> (String, thread::JoinHandle<()>)
where
    F: FnMut(Value) -> Value + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let mut handler = handler;
        if let Ok((stream, _)) = listener.accept() {
            let mut writer = stream.try_clone().expect("clone stream");
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let req: Value =
                            serde_json::from_str(line.trim()).expect("valid JSON request");
                        let resp = handler(req);
                        let mut out = serde_json::to_string(&resp).unwrap();
                        out.push('\n');
                        if writer.write_all(out.as_bytes()).is_err() {
                            break;
                        }
                        let _ = writer.flush();
                    }
                }
            }
        }
    });
    (addr, handle)
}

fn test_frame(seq: u64) -> CapturedFrame {
    CapturedFrame {
        width: 16,
        height: 16,
        rgba: vec![42u8; 16 * 16 * 4],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 3840.0,
            height: 2160.0,
            scale: 1.0,
        },
        sequence: seq,
    }
}

struct SequencePlanner {
    steps: Vec<PlanStep>,
    idx: AtomicUsize,
}

impl SequencePlanner {
    fn new(steps: Vec<PlanStep>) -> Self {
        Self {
            steps,
            idx: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.idx.load(Ordering::SeqCst)
    }
}

impl Planner for SequencePlanner {
    fn plan(
        &self,
        _instruction: &str,
        _frame: &CapturedFrame,
        _history: &[ActionSchema],
        _cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        let i = self.idx.fetch_add(1, Ordering::SeqCst);
        Ok(self.steps.get(i).cloned().unwrap_or(PlanStep {
            thought: "done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        }))
    }
}

struct CountingGrounder {
    calls: AtomicUsize,
    coord: NormalizedCoord,
}

impl CountingGrounder {
    fn new(u: u16, v: u16) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            coord: NormalizedCoord::clamped(u, v),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Grounder for CountingGrounder {
    fn ground(
        &self,
        _plan: &PlanStep,
        _frame: &CapturedFrame,
        _cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.coord)
    }
}

#[test]
fn annotate_and_clear_overlay_actions_ground_and_serialize_over_bridge() {
    assert!(is_pointer_action("annotate"));
    assert!(!is_pointer_action("clear_overlay"));

    let rgba_path = std::env::temp_dir().join(format!(
        "palito_skydive_annotate_{}.rgba",
        std::process::id()
    ));
    std::fs::write(&rgba_path, vec![100u8; 4 * 2 * 4]).expect("write test rgba frame");
    let rgba_path_str = rgba_path.to_string_lossy().into_owned();

    let recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let server_recorded = Arc::clone(&recorded);
    let seq = Arc::new(AtomicUsize::new(0));
    let server_seq = Arc::clone(&seq);

    let (addr, server) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        Some("capture") => {
            let s = server_seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            json!({
                "ok": true,
                "width": 4,
                "height": 2,
                "scale": 1.0,
                "sequence": s,
                "rgba_path": rgba_path_str
            })
        }
        Some("inject") => {
            server_recorded.lock().unwrap().push(req);
            json!({ "ok": true })
        }
        _ => json!({ "ok": true }),
    });

    let bridge = Arc::new(BridgeOsAdapter::connect(&addr).expect("connect to mock bridge"));
    let planner = Arc::new(SequencePlanner::new(vec![
        PlanStep {
            thought: "Highlight the search bar without clicking".into(),
            target_desc: "Search bar".into(),
            action: "annotate".into(),
            text: Some("Here is the search bar".into()),
        },
        PlanStep {
            thought: "Clear screen annotations".into(),
            target_desc: "overlay".into(),
            action: "clear_overlay".into(),
            text: None,
        },
        PlanStep {
            thought: "Finished".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(CountingGrounder::new(500, 250));

    let session = DiveSession::new(
        bridge.clone(),
        planner,
        grounder.clone(),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report = session
        .run_instruction("Point out the search bar without clicking, then clear annotations")
        .expect("session run should succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 2);
    // Grounder must be invoked for annotate (1), and skipped for clear_overlay (0).
    assert_eq!(grounder.calls(), 1);

    drop(session);
    drop(bridge);
    let _ = server.join();
    let _ = std::fs::remove_file(&rgba_path);

    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    // Note: capture updates region to 4x2 @ 1.0, so (500, 250) maps to (2.0, 0.5) physical px.
    assert_eq!(
        reqs[0],
        json!({
            "op": "inject",
            "action": {
                "kind": "annotate",
                "x": 2.0,
                "y": 0.5,
                "label": "Here is the search bar"
            }
        })
    );
    assert_eq!(
        reqs[1],
        json!({
            "op": "inject",
            "action": {
                "kind": "clear_overlay"
            }
        })
    );
}

#[test]
fn double_escape_detector_triggers_within_1s_and_ignores_slow_or_other_keys() {
    let mut detector = DoubleEscapeDetector::new(Duration::from_secs(1));
    let t0 = Instant::now();

    // Esc at t=0 + Esc at t=600ms -> triggers true and resets.
    assert!(!detector.record_key("Escape", t0));
    assert!(detector.record_key("Esc", t0 + Duration::from_millis(600)));
    // Subsequent Esc after reset is treated as a fresh first press.
    assert!(!detector.record_key("Escape", t0 + Duration::from_millis(700)));

    // Slow second Esc (> 1s) does not trigger.
    let mut slow = DoubleEscapeDetector::new(Duration::from_secs(1));
    assert!(!slow.record_key("Esc", t0));
    assert!(!slow.record_key("Esc", t0 + Duration::from_millis(1200)));

    // Intervening non-Escape key resets state.
    let mut interrupted = DoubleEscapeDetector::new(Duration::from_secs(1));
    assert!(!interrupted.record_key("Escape", t0));
    assert!(!interrupted.record_key("a", t0 + Duration::from_millis(100)));
    assert!(!interrupted.record_key("Escape", t0 + Duration::from_millis(200)));
}

#[test]
fn human_takeover_pauses_dive_session_and_resumes_without_cancelling() {
    let state = HumanTakeoverState::new();
    assert!(!state.is_active());
    state.record_human_activity(Duration::from_millis(50));
    assert!(state.is_active());
    state.clear();
    assert!(!state.is_active());

    let os = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    os.human_takeover_state()
        .record_human_activity(Duration::from_millis(120));

    let planner = Arc::new(SequencePlanner::new(vec![
        PlanStep {
            thought: "step 1".into(),
            target_desc: "button".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "step 2".into(),
            target_desc: "done".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(CountingGrounder::new(300, 400));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 4,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let t0 = Instant::now();
    let report = session
        .run_instruction("Click the button")
        .expect("session should resume after takeover");
    let elapsed = t0.elapsed();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 1);
    assert!(
        elapsed >= Duration::from_millis(100),
        "expected >= 100ms human takeover pause, got {elapsed:?}"
    );
}

#[test]
fn sensitive_destructive_button_triggers_safeguard_pause_without_clicking() {
    let destructive_plan = PlanStep {
        thought: "Click delete account button".into(),
        target_desc: "Delete Account Permanently button".into(),
        action: "click".into(),
        text: None,
    };
    assert!(
        is_sensitive_destructive_step("Delete my account", &destructive_plan).is_some(),
        "unconfirmed destructive click must trigger safeguard"
    );
    assert!(
        is_sensitive_destructive_step("Unconfirmed: delete my account", &destructive_plan)
            .is_some(),
        "'unconfirmed' must never bypass destructive safeguard"
    );
    assert!(
        is_sensitive_destructive_step("Confirmed: delete my account", &destructive_plan).is_none(),
        "explicitly confirmed instruction must bypass safeguard"
    );

    // Intermediate navigation click under a destructive instruction must NOT false-positive.
    let nav_plan = PlanStep {
        thought: "Navigate to account settings first".into(),
        target_desc: "Account Settings link".into(),
        action: "click".into(),
        text: None,
    };
    assert!(
        is_sensitive_destructive_step("Open Account Settings and delete account", &nav_plan)
            .is_none(),
        "intermediate navigation click on benign target_desc must not trigger safeguard"
    );

    // Non-submit key_press (e.g. Tab) under a destructive instruction must NOT false-positive.
    let tab_plan = PlanStep {
        thought: "Move focus with Tab".into(),
        target_desc: "Delete Account Permanently button".into(),
        action: "key_press".into(),
        text: Some("Tab".into()),
    };
    assert!(
        is_sensitive_destructive_step("Click Delete Account Permanently", &tab_plan).is_none(),
        "non-submit key_press('Tab') must not trigger safeguard"
    );

    // Submit key_press (Enter) under a destructive instruction MUST trigger safeguard.
    let enter_plan = PlanStep {
        thought: "Confirm focused delete button".into(),
        target_desc: "Delete Account Permanently button".into(),
        action: "key_press".into(),
        text: Some("Enter".into()),
    };
    assert!(
        is_sensitive_destructive_step("Click Delete Account Permanently", &enter_plan).is_some(),
        "submit key_press('Enter') on destructive target must trigger safeguard"
    );

    // Unconfirmed run: must stop with SafeguardPaused, inject Annotate warning, 0 clicks.
    let os_unconfirmed = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    let planner_unconfirmed = Arc::new(SequencePlanner::new(vec![destructive_plan.clone()]));
    let grounder_unconfirmed = Arc::new(CountingGrounder::new(720, 610));
    let session_unconfirmed = DiveSession::new(
        os_unconfirmed.clone(),
        planner_unconfirmed,
        grounder_unconfirmed,
        DiveSessionConfig {
            max_steps: 4,
            record_dir: None,
        },
    );

    let report = session_unconfirmed
        .run_instruction("Delete my account permanently")
        .expect("safeguard pause should return Ok(SessionReport)");
    assert_eq!(report.stop_reason, SessionStopReason::SafeguardPaused);

    let actions = os_unconfirmed.recorded_actions();
    let click_count = actions
        .iter()
        .filter(|a| matches!(a, UiAction::Click { .. } | UiAction::DoubleClick { .. }))
        .count();
    assert_eq!(click_count, 0, "safeguard must prevent destructive click");
    assert!(
        actions.iter().any(|a| matches!(
            a,
            UiAction::Annotate {
                coord,
                label: Some(lbl)
            } if *coord == NormalizedCoord::clamped(720, 610) && lbl.contains("Safeguard")
        )),
        "safeguard must inject UiAction::Annotate warning badge, got: {actions:?}"
    );

    // Confirmed run: click proceeds.
    let os_confirmed = Arc::new(MockOsAdapter::with_frame(test_frame(2)));
    let planner_confirmed = Arc::new(SequencePlanner::new(vec![
        destructive_plan,
        PlanStep {
            thought: "done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder_confirmed = Arc::new(CountingGrounder::new(720, 610));
    let session_confirmed = DiveSession::new(
        os_confirmed.clone(),
        planner_confirmed,
        grounder_confirmed,
        DiveSessionConfig {
            max_steps: 4,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let confirmed_report = session_confirmed
        .run_instruction("Confirmed: delete my account permanently")
        .expect("confirmed destructive action should proceed");
    assert_eq!(confirmed_report.stop_reason, SessionStopReason::Completed);
    let confirmed_clicks = os_confirmed
        .recorded_actions()
        .iter()
        .filter(|a| matches!(a, UiAction::Click { .. }))
        .count();
    assert_eq!(confirmed_clicks, 1);
}

#[test]
fn custom_instructions_and_action_speed_wire_into_planner_and_settle() {
    let frame = test_frame(1);
    let req = build_planner_request_with_options(
        "Open documentation",
        &frame,
        &[],
        false,
        Some("Prefer Rust documentation"),
    )
    .expect("planner request with custom instructions must build");

    assert!(
        req.prompt
            .contains("Custom instructions (always obey): Prefer Rust documentation"),
        "planner prompt must embed custom instructions, got:\n{}",
        req.prompt
    );
    assert!(
        req.prompt.contains("action=\"annotate\"") && req.prompt.contains("action=\"clear_overlay\""),
        "planner prompt must include annotate and clear_overlay rules, got:\n{}",
        req.prompt
    );

    assert_eq!(
        ActionSpeed::Deliberate.settle_duration(),
        Duration::from_millis(400)
    );
    assert_eq!(
        ActionSpeed::Balanced.settle_duration(),
        Duration::from_millis(150)
    );
    assert_eq!(
        ActionSpeed::Fast.settle_duration(),
        Duration::from_millis(40)
    );
}

#[test]
fn bridge_poll_control_events_parses_events_and_tolerates_empty_legacy_response() {
    let poll_idx = Arc::new(AtomicUsize::new(0));
    let server_poll_idx = Arc::clone(&poll_idx);

    let (addr, server) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        Some("poll_events") => {
            let n = server_poll_idx.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Legacy mock server response with no "events" field.
                json!({ "ok": true })
            } else {
                json!({
                    "ok": true,
                    "events": [
                        { "type": "set_mic_muted", "muted": true },
                        { "type": "submit_text", "text": "Open settings" },
                        { "type": "double_escape" },
                        { "type": "human_activity", "duration_ms": 500 }
                    ]
                })
            }
        }
        other => panic!("unexpected op: {other:?}"),
    });

    let adapter = BridgeOsAdapter::connect(&addr).expect("connect to mock bridge");
    assert!(!adapter.human_takeover_active());

    let legacy_events = adapter
        .poll_control_events()
        .expect("legacy response without events must succeed");
    assert!(legacy_events.is_empty());

    let events = adapter
        .poll_control_events()
        .expect("structured control events must parse");
    assert_eq!(
        events,
        vec![
            BridgeControlEvent::SetMicMuted { muted: true },
            BridgeControlEvent::SubmitText {
                text: "Open settings".to_string()
            },
            BridgeControlEvent::DoubleEscape,
            BridgeControlEvent::HumanActivity { duration_ms: 500 },
        ]
    );
    assert!(
        adapter.human_takeover_active(),
        "HumanActivity control event must activate human_takeover_active()"
    );

    drop(adapter);
    let _ = server.join();
}

#[test]
fn type_text_none_coerces_to_click_and_duplicate_type_text_upgrades_to_enter() {
    let os = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    let planner = Arc::new(SequencePlanner::new(vec![
        // Step 0: unfocused type_text with text: None must be coerced to click on "address bar".
        PlanStep {
            thought: "Focus and type into address bar".into(),
            target_desc: "address bar".into(),
            action: "type_text".into(),
            text: None,
        },
        // Step 1: now focused, type wikipedia.org.
        PlanStep {
            thought: "Type URL".into(),
            target_desc: "address bar".into(),
            action: "type_text".into(),
            text: Some("wikipedia.org".into()),
        },
        // Step 2: duplicate consecutive type_text("Wikipedia.org") must upgrade to key_press("Enter").
        PlanStep {
            thought: "Type URL again".into(),
            target_desc: "address bar".into(),
            action: "type_text".into(),
            text: Some("Wikipedia.org".into()),
        },
        PlanStep {
            thought: "Done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(CountingGrounder::new(320, 60));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder.clone(),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report = session
        .run_instruction("Go to wikipedia.org")
        .expect("session run should succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 3);
    assert_eq!(
        grounder.calls(),
        1,
        "grounder should only run for the coerced click step"
    );
    assert_eq!(
        os.recorded_actions(),
        vec![
            UiAction::Click {
                coord: NormalizedCoord::clamped(320, 60),
                button: palito_dive::os::MouseButton::Left,
            },
            UiAction::TypeText {
                text: "wikipedia.org".into(),
            },
            UiAction::KeyPress {
                key: "Enter".into(),
            },
        ]
    );
}

#[test]
fn visual_guide_only_instruction_converts_click_to_annotate_and_stops_after_one_step() {
    assert!(is_visual_guide_only_instruction(
        "Show me where the search bar is"
    ));
    assert!(is_visual_guide_only_instruction(
        "Point to the settings icon"
    ));
    assert!(is_visual_guide_only_instruction(
        "Highlight where the submit button is"
    ));
    assert!(is_visual_guide_only_instruction(
        "Locate the address bar without clicking"
    ));
    assert!(is_visual_guide_only_instruction(
        "Find the login button, don't click it"
    ));
    assert!(is_visual_guide_only_instruction(
        "Locate the menu, do not click"
    ));
    assert!(!is_visual_guide_only_instruction(
        "Click the search bar and type Rust"
    ));

    let os = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    let planner = Arc::new(SequencePlanner::new(vec![
        PlanStep {
            thought: "Locate the search bar".into(),
            target_desc: "Search bar".into(),
            action: "click".into(),
            text: None,
        },
        // Must never be reached because visual-guide-only stops before calling planner a second time.
        PlanStep {
            thought: "Should not be called".into(),
            target_desc: "Search bar".into(),
            action: "click".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(CountingGrounder::new(512, 180));

    let session = DiveSession::new(
        os.clone(),
        planner.clone(),
        grounder.clone(),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report = session
        .run_instruction("Show me where the search bar is without clicking")
        .expect("visual guide run should succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(
        planner.calls(),
        1,
        "planner must not be called a second time after annotate in guide-only mode"
    );
    assert_eq!(grounder.calls(), 1);

    let actions = os.recorded_actions();
    assert_eq!(
        actions,
        vec![UiAction::Annotate {
            coord: NormalizedCoord::clamped(512, 180),
            label: Some("Search bar".into()),
        }]
    );
}

#[test]
fn clear_overlay_instruction_converts_premature_done_and_completes_immediately() {
    assert!(is_clear_overlay_instruction("Clear all annotations"));
    assert!(is_clear_overlay_instruction("Remove the overlay"));
    assert!(is_clear_overlay_instruction("Hide screen drawings"));
    assert!(!is_clear_overlay_instruction("Open settings"));

    // Multi-clause instruction (contains " and ") goes through Planner; premature "done" on empty
    // history must be converted to UiAction::ClearOverlay, then allow Planner to emit "done".
    let os_multi = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    let planner_multi = Arc::new(SequencePlanner::new(vec![
        PlanStep {
            thought: "Nothing visible to clear".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
        PlanStep {
            thought: "Finished".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder_multi = Arc::new(CountingGrounder::new(500, 500));

    let session_multi = DiveSession::new(
        os_multi.clone(),
        planner_multi.clone(),
        grounder_multi.clone(),
        DiveSessionConfig {
            max_steps: 4,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report_multi = session_multi
        .run_instruction("Clear annotations and finish up")
        .expect("clear overlay run should succeed");

    assert_eq!(report_multi.stop_reason, SessionStopReason::Completed);
    assert_eq!(report_multi.steps_executed, 1);
    assert_eq!(planner_multi.calls(), 2);
    assert_eq!(grounder_multi.calls(), 0);
    assert_eq!(os_multi.recorded_actions(), vec![UiAction::ClearOverlay]);

    // Single-clause clear overlay instruction also executes UiAction::ClearOverlay once and completes.
    let os_single = Arc::new(MockOsAdapter::with_frame(test_frame(2)));
    let planner_single = Arc::new(SequencePlanner::new(vec![PlanStep {
        thought: "Already clean".into(),
        target_desc: "none".into(),
        action: "done".into(),
        text: None,
    }]));
    let grounder_single = Arc::new(CountingGrounder::new(500, 500));
    let session_single = DiveSession::new(
        os_single.clone(),
        planner_single,
        grounder_single.clone(),
        DiveSessionConfig {
            max_steps: 4,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report_single = session_single
        .run_instruction("Clear all annotations")
        .expect("single-clause clear overlay run should succeed");

    assert_eq!(report_single.stop_reason, SessionStopReason::Completed);
    assert_eq!(report_single.steps_executed, 1);
    assert_eq!(grounder_single.calls(), 0);
    assert_eq!(os_single.recorded_actions(), vec![UiAction::ClearOverlay]);
}

#[test]
fn multi_clause_clear_overlay_continues_to_follow_up_click_before_done() {
    let os = Arc::new(MockOsAdapter::with_frame(test_frame(1)));
    let planner = Arc::new(SequencePlanner::new(vec![
        PlanStep {
            thought: "Clear screen annotations first".into(),
            target_desc: "overlay".into(),
            action: "clear_overlay".into(),
            text: None,
        },
        PlanStep {
            thought: "Now click settings".into(),
            target_desc: "Settings button".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Completed both clauses".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(CountingGrounder::new(820, 120));

    let session = DiveSession::new(
        os.clone(),
        planner.clone(),
        grounder.clone(),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0);

    let report = session
        .run_instruction("Clear the screen annotations and click settings")
        .expect("multi-clause clear_overlay + click run should succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 2);
    assert_eq!(planner.calls(), 3);
    assert_eq!(grounder.calls(), 1);
    assert_eq!(
        os.recorded_actions(),
        vec![
            UiAction::ClearOverlay,
            UiAction::Click {
                coord: NormalizedCoord::clamped(820, 120),
                button: palito_dive::os::MouseButton::Left,
            },
        ]
    );
}

#[test]
fn native_adapters_record_and_clear_overlay_targets_on_annotate_and_clear_overlay() {
    use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
    use palito_dive::os::x11::{X11Adapter, X11SessionConfig};
    use palito_dive::os::OverlayTarget;

    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    let coord = NormalizedCoord::clamped(420, 310);
    let annotate = UiAction::Annotate {
        coord,
        label: Some("Search input".to_string()),
    };
    let expected = vec![OverlayTarget {
        coord,
        label: Some("Search input".to_string()),
    }];

    // X11Adapter
    let x11 = X11Adapter::new(X11SessionConfig::default(), region);
    assert!(x11.active_overlay_targets().is_empty());
    x11.inject_action(&annotate)
        .expect("X11Adapter annotate must succeed");
    assert_eq!(x11.active_overlay_targets(), expected);
    x11.inject_action(&UiAction::ClearOverlay)
        .expect("X11Adapter clear_overlay must succeed");
    assert!(x11.active_overlay_targets().is_empty());

    // WaylandAdapter
    let wayland = WaylandAdapter::new_headless(WaylandSessionConfig::default(), region);
    assert!(wayland.active_overlay_targets().is_empty());
    wayland
        .inject_action(&annotate)
        .expect("WaylandAdapter annotate must succeed");
    assert_eq!(wayland.active_overlay_targets(), expected);
    wayland
        .inject_action(&UiAction::ClearOverlay)
        .expect("WaylandAdapter clear_overlay must succeed");
    assert!(wayland.active_overlay_targets().is_empty());
}
