use palito::engine::FinishReason;
use palito::manager::client::ImageInput;
use palito::manager::{
    CancelFlag, EvictableModel, HardwareProbe, LlmFinish, LlmRequest, LlmStreamSender,
    ManagedEngine, Manifest, ModelCapabilities, ModelId, ModelKind, ModelManager, VramArbiter,
};
use palito_dive::agent::{
    ActionSchema, AgentError, AgentResult, CropRect, DiveSession, DiveSessionConfig, Grounder,
    PlanStep, Planner, SessionStopReason, StopReason, TrajectoryEntry, UnifiedSingleModelAgent,
    compute_crop_window, downscale_rgba_for_vlm, frame_diff_ratio, frame_rgba_to_rgb,
    reproject_crop_coord,
};
use palito_dive::os::{
    CapturedFrame, KillSwitchFlag, MockOsAdapter, MouseButton, NormalizedCoord, OsAdapter,
    RegionRect, UiAction,
};
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn sample_frame() -> CapturedFrame {
    CapturedFrame {
        width: 1920,
        height: 1080,
        rgba: vec![0; 4 * 4],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            scale: 1.0,
        },
        sequence: 1,
    }
}

struct ScriptedPlanner {
    steps: Vec<PlanStep>,
    index: AtomicUsize,
    trip_kill_switch_on_step: Option<(usize, KillSwitchFlag)>,
}

impl ScriptedPlanner {
    fn new(steps: Vec<PlanStep>) -> Self {
        Self {
            steps,
            index: AtomicUsize::new(0),
            trip_kill_switch_on_step: None,
        }
    }

    fn with_kill_switch_trip(mut self, step: usize, flag: KillSwitchFlag) -> Self {
        self.trip_kill_switch_on_step = Some((step, flag));
        self
    }
}

impl Planner for ScriptedPlanner {
    fn plan(
        &self,
        _instruction: &str,
        _frame: &CapturedFrame,
        _history: &[ActionSchema],
        _cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        let idx = self.index.fetch_add(1, Ordering::SeqCst);
        if let Some((trip_idx, ref flag)) = self.trip_kill_switch_on_step
            && idx == trip_idx
        {
            flag.cancel();
        }
        Ok(self.steps.get(idx).cloned().unwrap_or(PlanStep {
            thought: "Task finished".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        }))
    }
}

struct ScriptedGrounder {
    coords: Vec<NormalizedCoord>,
    index: AtomicUsize,
}

impl ScriptedGrounder {
    fn new(coords: Vec<NormalizedCoord>) -> Self {
        Self {
            coords,
            index: AtomicUsize::new(0),
        }
    }
}

impl Grounder for ScriptedGrounder {
    fn ground(
        &self,
        _plan: &PlanStep,
        _frame: &CapturedFrame,
        _cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        let idx = self.index.fetch_add(1, Ordering::SeqCst);
        Ok(self
            .coords
            .get(idx)
            .copied()
            .unwrap_or_else(|| NormalizedCoord::new(500, 500).unwrap()))
    }
}

#[test]
fn test_action_grammar_parses_decomposed_payload() {
    let valid_json = r#"{
        "thought": "Open the application menu",
        "target_desc": "Activities button in top-left corner",
        "action": "click",
        "x": 42,
        "y": 15
    }"#;

    let parsed = ActionSchema::parse_and_validate(valid_json).expect("valid payload must parse");
    assert_eq!(parsed.thought, "Open the application menu");
    assert_eq!(parsed.target_desc, "Activities button in top-left corner");
    assert_eq!(parsed.action, "click");
    assert_eq!(parsed.x, 42);
    assert_eq!(parsed.y, 15);
    assert_eq!(
        parsed.to_ui_action().unwrap(),
        Some(UiAction::Click {
            coord: NormalizedCoord::new(42, 15).unwrap(),
            button: MouseButton::Left,
        })
    );

    // Boundary coordinates (0, 0) and (1000, 1000) are valid.
    let boundary_json = r#"{
        "thought": "Move to bottom-right corner",
        "target_desc": "Bottom-right edge",
        "action": "move",
        "x": 1000,
        "y": 1000
    }"#;
    assert!(ActionSchema::parse_and_validate(boundary_json).is_ok());

    // Reject x > 1000.
    let bad_x = r#"{
        "thought": "Invalid x",
        "target_desc": "Offscreen right",
        "action": "click",
        "x": 1001,
        "y": 500
    }"#;
    assert!(matches!(
        ActionSchema::parse_and_validate(bad_x),
        Err(AgentError::InvalidAction(_))
    ));

    // Reject y > 1000.
    let bad_y = r#"{
        "thought": "Invalid y",
        "target_desc": "Offscreen bottom",
        "action": "click",
        "x": 500,
        "y": 1001
    }"#;
    assert!(matches!(
        ActionSchema::parse_and_validate(bad_y),
        Err(AgentError::InvalidAction(_))
    ));

    // Also verify the compiled JSON Schema is valid.
    let _schema = ActionSchema::json_schema();
}

#[test]
fn test_kill_switch_stops_loop_and_flushes_input() {
    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let kill_switch = os.kill_switch_flag();

    // Step 0 runs normally; during Step 1 planning, the Kill Switch is tripped mid-turn.
    let planner = Arc::new(
        ScriptedPlanner::new(vec![
            PlanStep {
                thought: "Focus search bar".into(),
                target_desc: "Search input".into(),
                action: "click".into(),
                text: None,
            },
            PlanStep {
                thought: "Should be aborted before injection".into(),
                target_desc: "Dangerous submit button".into(),
                action: "click".into(),
                text: None,
            },
            PlanStep {
                thought: "Never reached".into(),
                target_desc: "Other button".into(),
                action: "click".into(),
                text: None,
            },
        ])
        .with_kill_switch_trip(1, kill_switch),
    );
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(200, 100).unwrap(),
        NormalizedCoord::new(800, 900).unwrap(),
    ]));

    let session = DiveSession::new(os.clone(), planner, grounder, DiveSessionConfig::default());
    let report = session
        .run_instruction("Search for notes")
        .expect("kill switch cancellation should return cleanly");

    assert_eq!(report.stop_reason, SessionStopReason::Cancelled);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(
        os.recorded_actions().len(),
        1,
        "zero subsequent actions should be injected after Kill Switch trips"
    );
    assert!(
        os.flush_count() >= 1,
        "flush_pending_input() must be called when Kill Switch stops the loop"
    );
}

#[test]
fn test_record_flag_writes_local_trajectory_jsonl() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let record_dir = std::env::temp_dir().join(format!(
        "palito-dive-record-test-{}-{unique}",
        std::process::id()
    ));

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click the file menu".into(),
            target_desc: "File menu in top bar".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Click Save option".into(),
            target_desc: "Save menu item".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "File is saved".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(120, 40).unwrap(),
        NormalizedCoord::new(135, 180).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 10,
            record_dir: Some(record_dir.clone()),
        },
    );

    let report = session
        .run_instruction("Save the current document")
        .expect("2-step mock session should succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 2);
    assert_eq!(os.recorded_actions().len(), 2);

    let trajectory_path = record_dir.join("trajectory.jsonl");
    assert_eq!(
        report.trajectory_path.as_deref(),
        Some(trajectory_path.as_path())
    );
    let contents = fs::read_to_string(&trajectory_path).expect("trajectory.jsonl must exist");
    let lines: Vec<&str> = contents.lines().collect();
    assert_eq!(lines.len(), 2, "expected 2 JSONL entries");

    let e0: TrajectoryEntry = serde_json::from_str(lines[0]).expect("valid JSONL line 0");
    assert_eq!(e0.step, 0);
    assert_eq!(e0.thought, "Click the file menu");
    assert_eq!(e0.target_desc, "File menu in top bar");
    assert_eq!(e0.action, "click");
    assert_eq!(e0.x, 120);
    assert_eq!(e0.y, 40);

    let e1: TrajectoryEntry = serde_json::from_str(lines[1]).expect("valid JSONL line 1");
    assert_eq!(e1.step, 1);
    assert_eq!(e1.thought, "Click Save option");
    assert_eq!(e1.target_desc, "Save menu item");
    assert_eq!(e1.action, "click");
    assert_eq!(e1.x, 135);
    assert_eq!(e1.y, 180);

    let _ = fs::remove_dir_all(&record_dir);
}

struct MockManagedVlm {
    id: ModelId,
    caps: ModelCapabilities,
    calls: AtomicUsize,
}

impl EvictableModel for MockManagedVlm {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }

    fn reload_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for MockManagedVlm {
    fn model_id(&self) -> &ModelId {
        &self.id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Vlm
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.caps
    }

    fn generate_llm_stream(
        &self,
        request: LlmRequest,
        _cancel: CancelFlag,
        tx: &LlmStreamSender,
    ) -> palito::Result<LlmFinish> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let reply = if request.prompt.contains("desktop automation planner") {
            if call == 0 {
                r#"{"thought":"Open terminal","target_desc":"Terminal icon","action":"click"}"#
            } else {
                r#"{"thought":"Done","target_desc":"none","action":"done"}"#
            }
        } else {
            r#"{"x":320,"y":640}"#
        };
        tx.send_text(reply)?;
        Ok(LlmFinish {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 16,
            cached_tokens: 0,
            generated_tokens: 12,
            ttft_ns: 1_000,
            tokens_per_second: 100.0,
        })
    }
}

#[test]
fn test_unified_single_model_agent_routes_planner_and_grounder_via_model_manager() {
    let manifest_toml = r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.vlm]
kind = "vlm"
source = "file:///tmp/mock-vlm.gguf"
residency = "cpu_only"

[roles]
planner = "vlm"
grounder = "vlm"
"#;
    let manifest = Manifest::from_toml_str(manifest_toml).expect("valid inline manifest");
    let hw = HardwareProbe::detect(Some("cpu"), 0);
    let resolved = manifest.resolve_profile(&hw, None).expect("resolve profile");
    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 512 * 1024 * 1024));
    let factory: palito::manager::EngineFactory = Arc::new(|id, spec| {
        Ok(Arc::new(MockManagedVlm {
            id: id.clone(),
            caps: spec.effective_capabilities(),
            calls: AtomicUsize::new(0),
        }))
    });
    let manager = ModelManager::from_manifest_with_factory(resolved, arbiter, factory)
        .expect("build ModelManager");

    let agent = Arc::new(UnifiedSingleModelAgent::new(Arc::clone(&manager)));
    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let session = DiveSession::new(
        os.clone(),
        agent.clone(),
        agent,
        DiveSessionConfig::default(),
    );

    let report = session
        .run_instruction("Open the terminal")
        .expect("unified agent session must succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(
        os.recorded_actions(),
        vec![UiAction::Click {
            coord: NormalizedCoord::new(320, 640).unwrap(),
            button: MouseButton::Left,
        }]
    );
    assert_eq!(
        manager.physical_load_count(&ModelId::from("vlm")),
        1,
        "planner and grounder roles must share a single deduplicated physical model load"
    );
}

#[test]
fn test_compute_crop_window_center_and_clamped_edges() {
    // Center of 1920x1080 with 512x512 crop -> centered around (960, 540).
    let center = compute_crop_window(NormalizedCoord::new(500, 500).unwrap(), 1920, 1080, 512);
    assert_eq!(
        center,
        CropRect {
            x: 704,
            y: 284,
            width: 512,
            height: 512,
        }
    );

    // Top-left (0, 0) must clamp to origin without underflow.
    let top_left = compute_crop_window(NormalizedCoord::new(0, 0).unwrap(), 1920, 1080, 512);
    assert_eq!(
        top_left,
        CropRect {
            x: 0,
            y: 0,
            width: 512,
            height: 512,
        }
    );

    // Near top-left (20, 20) also clamps to origin.
    let near_top_left = compute_crop_window(NormalizedCoord::new(20, 20).unwrap(), 1920, 1080, 512);
    assert_eq!(
        near_top_left,
        CropRect {
            x: 0,
            y: 0,
            width: 512,
            height: 512,
        }
    );

    // Bottom-right (1000, 1000) must clamp to frame bounds (x + width == 1920, y + height == 1080).
    let bottom_right =
        compute_crop_window(NormalizedCoord::new(1000, 1000).unwrap(), 1920, 1080, 512);
    assert_eq!(
        bottom_right,
        CropRect {
            x: 1408,
            y: 568,
            width: 512,
            height: 512,
        }
    );
    assert_eq!(bottom_right.x + bottom_right.width, 1920);
    assert_eq!(bottom_right.y + bottom_right.height, 1080);

    // Crop larger than frame clamps to full frame dimensions.
    let oversized = compute_crop_window(NormalizedCoord::new(500, 500).unwrap(), 1280, 720, 2048);
    assert_eq!(
        oversized,
        CropRect {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
        }
    );
}

#[test]
fn test_reproject_crop_coord_round_trip_no_drift() {
    let frame_w = 1920;
    let frame_h = 1080;
    let crop_size = 512;

    // Exact center round-trip.
    let center_crop =
        compute_crop_window(NormalizedCoord::new(500, 500).unwrap(), frame_w, frame_h, crop_size);
    assert_eq!(
        reproject_crop_coord(
            NormalizedCoord::new(500, 500).unwrap(),
            center_crop,
            frame_w,
            frame_h
        ),
        NormalizedCoord::new(500, 500).unwrap()
    );

    // Edge-clamped top-left (0, 0) round-trip.
    let tl_crop =
        compute_crop_window(NormalizedCoord::new(0, 0).unwrap(), frame_w, frame_h, crop_size);
    assert_eq!(
        reproject_crop_coord(
            NormalizedCoord::new(0, 0).unwrap(),
            tl_crop,
            frame_w,
            frame_h
        ),
        NormalizedCoord::new(0, 0).unwrap()
    );

    // Edge-clamped bottom-right (1000, 1000) round-trip.
    let br_crop = compute_crop_window(
        NormalizedCoord::new(1000, 1000).unwrap(),
        frame_w,
        frame_h,
        crop_size,
    );
    assert_eq!(
        reproject_crop_coord(
            NormalizedCoord::new(1000, 1000).unwrap(),
            br_crop,
            frame_w,
            frame_h
        ),
        NormalizedCoord::new(1000, 1000).unwrap()
    );

    // Dense grid round-trip across interior and clamped edges on 1920x1080 and 2560x1440.
    for &(w, h) in &[(1920u32, 1080u32), (2560u32, 1440u32)] {
        for &u in &[0u16, 1, 17, 125, 333, 500, 667, 875, 983, 999, 1000] {
            for &v in &[0u16, 1, 29, 250, 499, 500, 501, 750, 971, 999, 1000] {
                let target = NormalizedCoord::new(u, v).unwrap();
                let crop = compute_crop_window(target, w, h, crop_size);

                // Project target's global pixel into fine [0, 1000] inside `crop`.
                let px = (u as f64 / 1000.0) * w as f64;
                let py = (v as f64 / 1000.0) * h as f64;
                let fine_u = (((px - crop.x as f64) / crop.width as f64) * 1000.0)
                    .round()
                    .clamp(0.0, 1000.0) as u16;
                let fine_v = (((py - crop.y as f64) / crop.height as f64) * 1000.0)
                    .round()
                    .clamp(0.0, 1000.0) as u16;
                let fine = NormalizedCoord::new(fine_u, fine_v).unwrap();

                let reprojected = reproject_crop_coord(fine, crop, w, h);
                assert_eq!(
                    reprojected, target,
                    "round-trip drift at ({u}, {v}) on {w}x{h} with crop {crop:?} and fine {fine:?}"
                );
            }
        }
    }
}

struct CapturingGrounder {
    coords: Vec<NormalizedCoord>,
    index: AtomicUsize,
    seen_frames: std::sync::Mutex<Vec<(u32, u32, Vec<u8>)>>,
}

impl CapturingGrounder {
    fn new(coords: Vec<NormalizedCoord>) -> Self {
        Self {
            coords,
            index: AtomicUsize::new(0),
            seen_frames: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn seen_frames(&self) -> Vec<(u32, u32, Vec<u8>)> {
        self.seen_frames.lock().unwrap().clone()
    }
}

impl Grounder for CapturingGrounder {
    fn ground(
        &self,
        _plan: &PlanStep,
        frame: &CapturedFrame,
        _cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        let idx = self.index.fetch_add(1, Ordering::SeqCst);
        self.seen_frames
            .lock()
            .unwrap()
            .push((frame.width, frame.height, frame.rgba.clone()));
        Ok(self.coords[idx])
    }
}

#[test]
fn test_two_pass_coarse_to_fine_click_in_dive_session() {
    // Build a real 1920x1080 RGBA frame and paint a marker pixel at (832, 668)
    // which corresponds to fine (250, 750) inside the 512x512 crop at (704, 284).
    let frame_w = 1920u32;
    let frame_h = 1080u32;
    let mut rgba = vec![0u8; (frame_w * frame_h * 4) as usize];
    let marker_x = 832usize;
    let marker_y = 668usize;
    let marker_offset = (marker_y * frame_w as usize + marker_x) * 4;
    rgba[marker_offset] = 0xDE;
    rgba[marker_offset + 1] = 0xAD;
    rgba[marker_offset + 2] = 0xBE;
    rgba[marker_offset + 3] = 0xFF;

    let frame = CapturedFrame {
        width: frame_w,
        height: frame_h,
        rgba,
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: frame_w as f64,
            height: frame_h as f64,
            scale: 1.0,
        },
        sequence: 7,
    };

    let os = Arc::new(MockOsAdapter::with_frame(frame));
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click small close icon".into(),
            target_desc: "Close tab button".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));

    // Pass 1 (coarse): (500, 500) -> crop (704, 284, 512, 512)
    // Pass 2 (fine): (250, 750) inside crop -> global pixel (832, 668) -> global normalized (433, 619)
    let grounder = Arc::new(CapturingGrounder::new(vec![
        NormalizedCoord::new(500, 500).unwrap(),
        NormalizedCoord::new(250, 750).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder.clone(),
        DiveSessionConfig::default(),
    )
    .with_two_pass_crop(512);

    let report = session
        .run_instruction("Close the active tab")
        .expect("two-pass dive session must succeed");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 1);

    // Verify grounder received full frame first, then 512x512 cropped frame containing our marker pixel.
    let seen = grounder.seen_frames();
    assert_eq!(seen.len(), 2, "expected coarse pass + fine pass");
    assert_eq!((seen[0].0, seen[0].1), (1920, 1080));
    assert_eq!((seen[1].0, seen[1].1), (512, 512));
    assert_eq!(seen[1].2.len(), 512 * 512 * 4);

    // Marker pixel at global (832, 668) must appear at local (128, 384) inside the crop.
    let local_offset = (384 * 512 + 128) * 4;
    assert_eq!(
        &seen[1].2[local_offset..local_offset + 4],
        &[0xDE, 0xAD, 0xBE, 0xFF]
    );

    // Verify global reprojected click was injected into OsAdapter.
    assert_eq!(
        os.recorded_actions(),
        vec![UiAction::Click {
            coord: NormalizedCoord::new(433, 619).unwrap(),
            button: MouseButton::Left,
        }]
    );
}

#[test]
fn test_frame_rgba_to_rgb_strips_alpha() {
    let frame = CapturedFrame {
        width: 2,
        height: 2,
        rgba: vec![
            10, 20, 30, 255, 40, 50, 60, 128, 70, 80, 90, 0, 100, 110, 120, 255,
        ],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            scale: 1.0,
        },
        sequence: 1,
    };
    let rgb = frame_rgba_to_rgb(&frame).expect("valid RGBA frame must convert to RGB");
    assert_eq!(
        &*rgb,
        &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    );
}

#[test]
fn test_frame_diff_ratio_identical_and_changed_frames() {
    let base = CapturedFrame {
        width: 2,
        height: 2,
        rgba: vec![
            10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
        ],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            scale: 1.0,
        },
        sequence: 1,
    };

    // Identical frames must have 0.0 diff ratio.
    assert_eq!(frame_diff_ratio(&base, &base), 0.0);

    // Alpha-only change with identical RGB must also be 0.0.
    let mut alpha_only = base.clone();
    alpha_only.rgba[3] = 0;
    assert_eq!(frame_diff_ratio(&base, &alpha_only), 0.0);

    // Changing 1 of 4 pixels yields 0.25 (> 0.0).
    let mut one_pixel_changed = base.clone();
    one_pixel_changed.rgba[0] = 250;
    let ratio = frame_diff_ratio(&base, &one_pixel_changed);
    assert!(
        (ratio - 0.25).abs() < 1e-6,
        "expected 0.25 diff ratio for 1/4 changed pixels, got {ratio}"
    );
    assert!(ratio > 0.0);

    // Dimension mismatch yields 1.0.
    let mut resized = base.clone();
    resized.width = 4;
    assert_eq!(frame_diff_ratio(&base, &resized), 1.0);
}

#[test]
fn test_stuck_detection_stops_after_three_unchanged_frames() {
    let static_frame = CapturedFrame {
        width: 4,
        height: 4,
        rgba: vec![128; 4 * 4 * 4],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 4.0,
            height: 4.0,
            scale: 1.0,
        },
        sequence: 1,
    };
    let os = Arc::new(MockOsAdapter::with_frame(static_frame));

    // Script 6 click actions (never "done"); with default max_stuck_steps == 3,
    // the session must stop after 3 actions that produced unchanged frames.
    let steps = (0..6)
        .map(|i| PlanStep {
            thought: format!("Click attempt {i}"),
            target_desc: "Unresponsive button".into(),
            action: "click".into(),
            text: None,
        })
        .collect();
    let planner = Arc::new(ScriptedPlanner::new(steps));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(500, 500).unwrap();
        6
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 10,
            record_dir: None,
        },
    );

    let report = session
        .run_instruction("Click the frozen button")
        .expect("stuck detection must terminate cleanly");

    assert_eq!(report.stop_reason, StopReason::StuckDetected);
    assert_eq!(report.stop_reason, SessionStopReason::StuckDetected);
    assert_eq!(
        report.steps_executed, 3,
        "should stop after 3 consecutive unchanged actions"
    );
    assert_eq!(os.recorded_actions().len(), 3);
}

struct RecordingMockEngine {
    id: ModelId,
    kind: ModelKind,
    caps: ModelCapabilities,
    calls: AtomicUsize,
    recorded_images: Arc<std::sync::Mutex<Vec<Vec<ImageInput>>>>,
}

impl EvictableModel for RecordingMockEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }

    fn reload_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for RecordingMockEngine {
    fn model_id(&self) -> &ModelId {
        &self.id
    }

    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.caps
    }

    fn generate_llm_stream(
        &self,
        request: LlmRequest,
        _cancel: CancelFlag,
        tx: &LlmStreamSender,
    ) -> palito::Result<LlmFinish> {
        self.recorded_images
            .lock()
            .unwrap()
            .push(request.images.clone());
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let reply = if request.prompt.contains("desktop automation planner") {
            if call == 0 {
                r#"{"thought":"Click icon","target_desc":"Icon","action":"click"}"#
            } else {
                r#"{"thought":"Done","target_desc":"none","action":"done"}"#
            }
        } else {
            r#"{"x":250,"y":750}"#
        };
        tx.send_text(reply)?;
        Ok(LlmFinish {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 16,
            cached_tokens: 0,
            generated_tokens: 8,
            ttft_ns: 1_000,
            tokens_per_second: 100.0,
        })
    }
}

#[test]
fn test_unified_agent_wires_raw_rgb_for_vlm_and_falls_back_for_text_only() {
    let full_rgba_frame = CapturedFrame {
        width: 2,
        height: 2,
        rgba: vec![
            1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255,
        ],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            scale: 1.0,
        },
        sequence: 1,
    };
    let expected_rgb: Arc<[u8]> = Arc::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);

    // 1. Vision-capable role (kind = "vlm") receives ImageInput::RawRgb directly.
    let vlm_manifest = Manifest::from_toml_str(
        r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.vlm]
kind = "vlm"
source = "file:///tmp/mock-vlm.gguf"
residency = "cpu_only"

[roles]
planner = "vlm"
grounder = "vlm"
"#,
    )
    .expect("valid vlm manifest");
    let hw = HardwareProbe::detect(Some("cpu"), 0);
    let resolved_vlm = vlm_manifest
        .resolve_profile(&hw, None)
        .expect("resolve vlm");
    let vlm_images = Arc::new(std::sync::Mutex::new(Vec::new()));
    let vlm_images_ref = Arc::clone(&vlm_images);
    let vlm_factory: palito::manager::EngineFactory = Arc::new(move |id, spec| {
        Ok(Arc::new(RecordingMockEngine {
            id: id.clone(),
            kind: spec.kind,
            caps: spec.effective_capabilities(),
            calls: AtomicUsize::new(0),
            recorded_images: Arc::clone(&vlm_images_ref),
        }))
    });
    let vlm_manager = ModelManager::from_manifest_with_factory(
        resolved_vlm,
        Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 512 * 1024 * 1024)),
        vlm_factory,
    )
    .expect("build vlm ModelManager");

    let vlm_agent = Arc::new(UnifiedSingleModelAgent::new(vlm_manager));
    let vlm_os = Arc::new(MockOsAdapter::with_frame(full_rgba_frame.clone()));
    let vlm_session = DiveSession::new(
        vlm_os,
        vlm_agent.clone(),
        vlm_agent,
        DiveSessionConfig::default(),
    );
    let vlm_report = vlm_session
        .run_instruction("Click icon")
        .expect("VLM session must succeed");
    assert_eq!(vlm_report.stop_reason, SessionStopReason::Completed);

    let captured_vlm = vlm_images.lock().unwrap();
    assert!(
        captured_vlm.len() >= 2,
        "expected planner and grounder requests"
    );
    for (idx, imgs) in captured_vlm.iter().enumerate() {
        assert_eq!(
            imgs.as_slice(),
            &[ImageInput::RawRgb {
                width: 2,
                height: 2,
                data: Arc::clone(&expected_rgb),
            }],
            "VLM request {idx} must include ImageInput::RawRgb"
        );
    }

    // 2. Text-only role (kind = "llm", e.g. SmolLM2-135M) gracefully falls back to text-only.
    let llm_manifest = Manifest::from_toml_str(
        r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.smollm2]
kind = "llm"
source = "file:///tmp/mock-smollm2.gguf"
residency = "cpu_only"

[roles]
planner = "smollm2"
grounder = "smollm2"
"#,
    )
    .expect("valid llm manifest");
    let resolved_llm = llm_manifest
        .resolve_profile(&hw, None)
        .expect("resolve llm");
    let llm_images = Arc::new(std::sync::Mutex::new(Vec::new()));
    let llm_images_ref = Arc::clone(&llm_images);
    let llm_factory: palito::manager::EngineFactory = Arc::new(move |id, spec| {
        Ok(Arc::new(RecordingMockEngine {
            id: id.clone(),
            kind: spec.kind,
            caps: spec.effective_capabilities(),
            calls: AtomicUsize::new(0),
            recorded_images: Arc::clone(&llm_images_ref),
        }))
    });
    let llm_manager = ModelManager::from_manifest_with_factory(
        resolved_llm,
        Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 512 * 1024 * 1024)),
        llm_factory,
    )
    .expect("build llm ModelManager");

    let llm_agent = Arc::new(UnifiedSingleModelAgent::new(llm_manager));
    let llm_os = Arc::new(MockOsAdapter::with_frame(full_rgba_frame));
    let llm_session = DiveSession::new(
        llm_os,
        llm_agent.clone(),
        llm_agent,
        DiveSessionConfig::default(),
    );
    let llm_report = llm_session
        .run_instruction("Click icon")
        .expect("text-only LLM session must gracefully fall back without CapabilityMismatch");
    assert_eq!(llm_report.stop_reason, SessionStopReason::Completed);

    let captured_llm = llm_images.lock().unwrap();
    assert!(
        captured_llm.len() >= 2,
        "expected planner and grounder requests"
    );
    for (idx, imgs) in captured_llm.iter().enumerate() {
        assert!(
            imgs.is_empty(),
            "text-only LLM request {idx} must omit images"
        );
    }
}

#[test]
fn test_debug_mode_runs_cleanly_on_multi_step_session() {
    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Open application launcher".into(),
            target_desc: "Launcher icon".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Type browser name".into(),
            target_desc: "Search field".into(),
            action: "type_text".into(),
            text: Some("firefox".into()),
        },
        PlanStep {
            thought: "Press Enter to launch".into(),
            target_desc: "Return".into(),
            action: "key_press".into(),
            text: Some("Return".into()),
        },
        PlanStep {
            thought: "Browser launched".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(50, 950).unwrap(),
        NormalizedCoord::new(500, 120).unwrap(),
        NormalizedCoord::new(500, 120).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 10,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0)
    .with_debug(true);

    let report = session
        .run_instruction("Open Firefox")
        .expect("multi-step debug session must complete cleanly");

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 3);
    assert_eq!(os.recorded_actions().len(), 3);
}

#[test]
fn test_downscale_rgba_for_vlm_4k_to_720p_and_512_crop_passthrough() {
    // 1. Synthetic 4K (3840x2160) RGBA frame -> downscaled to 1280x720 RGB (1280 * 720 * 3 bytes).
    let w_4k = 3840u32;
    let h_4k = 2160u32;
    let mut rgba_4k = vec![0u8; (w_4k as usize) * (h_4k as usize) * 4];
    for px in rgba_4k.chunks_exact_mut(4) {
        px[0] = 64;
        px[1] = 128;
        px[2] = 192;
        px[3] = 255;
    }
    let frame_4k = CapturedFrame {
        width: w_4k,
        height: h_4k,
        rgba: rgba_4k,
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: w_4k as f64,
            height: h_4k as f64,
            scale: 2.0,
        },
        sequence: 1,
    };

    let (out_w, out_h, rgb_720p) = downscale_rgba_for_vlm(&frame_4k, 1280, 720);
    assert_eq!((out_w, out_h), (1280, 720));
    assert_eq!(rgb_720p.len(), 1280 * 720 * 3);
    assert_eq!(&rgb_720p[0..3], &[64, 128, 192]);
    assert_eq!(&rgb_720p[rgb_720p.len() - 3..], &[64, 128, 192]);

    // 2. 512x512 fine crop stays at native 512x512 (no resizing, alpha stripped).
    let w_crop = 512u32;
    let h_crop = 512u32;
    let mut rgba_crop = vec![0u8; (w_crop as usize) * (h_crop as usize) * 4];
    for (i, px) in rgba_crop.chunks_exact_mut(4).enumerate() {
        px[0] = (i % 251) as u8;
        px[1] = ((i * 3) % 251) as u8;
        px[2] = ((i * 7) % 251) as u8;
        px[3] = 200;
    }
    let frame_crop = CapturedFrame {
        width: w_crop,
        height: h_crop,
        rgba: rgba_crop,
        region: RegionRect {
            x: 100.0,
            y: 100.0,
            width: w_crop as f64,
            height: h_crop as f64,
            scale: 1.0,
        },
        sequence: 2,
    };

    let (crop_w, crop_h, rgb_crop) = downscale_rgba_for_vlm(&frame_crop, 1280, 720);
    assert_eq!((crop_w, crop_h), (512, 512));
    assert_eq!(rgb_crop.len(), 512 * 512 * 3);
    assert_eq!(&rgb_crop[0..6], &[0, 0, 0, 1, 3, 7]);
}
