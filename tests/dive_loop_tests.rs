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

#[test]
fn test_planner_prompt_requires_focusing_input_before_type_text_and_uses_1024x576() {
    use palito_dive::agent::{build_grounder_request, build_planner_request};

    let w_4k = 3840u32;
    let h_4k = 2160u32;
    let frame_4k = CapturedFrame {
        width: w_4k,
        height: h_4k,
        rgba: vec![200u8; (w_4k as usize) * (h_4k as usize) * 4],
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: w_4k as f64,
            height: h_4k as f64,
            scale: 1.0,
        },
        sequence: 1,
    };

    let planner_req =
        build_planner_request("Go to wikipedia.org", &frame_4k, &[], true).expect("planner req");
    assert_eq!(planner_req.max_tokens, Some(192));
    let lower = planner_req.prompt.to_ascii_lowercase();
    assert!(
        lower.contains("does not click") && lower.contains("click"),
        "planner prompt must instruct clicking/focusing an input field before type_text: {}",
        planner_req.prompt
    );
    match planner_req.images.as_slice() {
        [ImageInput::RawRgb { width, height, .. }] => {
            assert_eq!((*width, *height), (1024, 576));
        }
        other => panic!("expected 1024x576 RawRgb planner image, got {other:?}"),
    }

    // Grounder must continue receiving full 1344x756 for fine 4K coordinate grounding.
    let plan = PlanStep {
        thought: "Click address bar".into(),
        target_desc: "the browser address bar".into(),
        action: "click".into(),
        text: None,
    };
    let (grounder_req, pixel_dims) = build_grounder_request(&plan, &frame_4k, true, true);
    assert_eq!(pixel_dims, Some((1344, 756)));
    match grounder_req.images.as_slice() {
        [ImageInput::RawRgb { width, height, .. }] => {
            assert_eq!((*width, *height), (1344, 756));
        }
        other => panic!("expected 1344x756 RawRgb grounder image, got {other:?}"),
    }
}

#[test]
fn test_post_action_settle_waits_between_action_and_capture_and_aborts_on_cancel() {
    use std::time::{Duration, Instant};

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click address bar".into(),
            target_desc: "Address bar".into(),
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
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(500, 50).unwrap(),
    ]));
    let session = DiveSession::new(
        os,
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 5,
            record_dir: None,
        },
    )
    .with_max_stuck_steps(0)
    .with_post_action_settle(Duration::from_millis(80));

    let t0 = Instant::now();
    let report = session.run_instruction("Click address bar").unwrap();
    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(
        t0.elapsed() >= Duration::from_millis(70),
        "expected >= 70ms settle delay after click, got {:?}",
        t0.elapsed()
    );

    // Cancellation during a long post-action settle must abort promptly (< 150ms).
    let os_cancel = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let planner_cancel = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click".into(),
            target_desc: "Button".into(),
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
    let grounder_cancel = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(500, 500).unwrap(),
    ]));
    let session_cancel = DiveSession::new(
        os_cancel,
        planner_cancel,
        grounder_cancel,
        DiveSessionConfig::default(),
    )
    .with_max_stuck_steps(0)
    .with_post_action_settle(Duration::from_millis(600));

    let cancel = CancelFlag::new();
    let cancel_bg = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        cancel_bg.cancel();
    });
    let t_cancel = Instant::now();
    let rep = session_cancel
        .run_instruction_with_cancel("Click", cancel)
        .unwrap();
    assert_eq!(rep.stop_reason, SessionStopReason::Cancelled);
    assert_eq!(
        rep.steps_executed, 1,
        "action already injected before settle cancellation must be recorded in history"
    );
    assert!(
        t_cancel.elapsed() < Duration::from_millis(200),
        "settle wait must abort promptly on cancel, took {:?}",
        t_cancel.elapsed()
    );
}

#[test]
fn test_dive_session_auto_focuses_unfocused_target_before_type_text() {
    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    // Eager planner tries to `type_text` directly on Step 0 (empty history) and on Step 3
    // (immediately after `Enter` navigation reset focus). DiveSession must coerce both
    // unfocused `type_text` attempts into `click` on `target_desc` first, then allow the
    // follow-up `type_text` to execute without calling Grounder.
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Type URL right away".into(),
            target_desc: "Address bar".into(),
            action: "type_text".into(),
            text: Some("wikipedia.org".into()),
        },
        PlanStep {
            thought: "Now address bar is clicked, type URL".into(),
            target_desc: "Address bar".into(),
            action: "type_text".into(),
            text: Some("wikipedia.org".into()),
        },
        PlanStep {
            thought: "Submit URL".into(),
            target_desc: "Address bar".into(),
            action: "key_press".into(),
            text: Some("Enter".into()),
        },
        PlanStep {
            thought: "Eagerly type search query on new page".into(),
            target_desc: "Search box".into(),
            action: "type_text".into(),
            text: Some("Rust".into()),
        },
        PlanStep {
            thought: "Select all existing text in search box".into(),
            target_desc: "Search box".into(),
            action: "key_press".into(),
            text: Some("Ctrl+A".into()),
        },
        PlanStep {
            thought: "Now search box is clicked and selected, type query".into(),
            target_desc: "Search box".into(),
            action: "type_text".into(),
            text: Some("Rust".into()),
        },
        PlanStep {
            thought: "All done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    // Only 2 Grounder coords supplied — proving Grounder runs ONLY on the 2 coerced Click steps
    // and is skipped on the 2 focused TypeText steps + KeyPress/Ctrl+A steps!
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(235, 29).unwrap(),
        NormalizedCoord::new(464, 263).unwrap(),
    ]));

    let session = DiveSession::new(os.clone(), planner, grounder, DiveSessionConfig::default())
        .with_max_stuck_steps(0);
    let report = session
        .run_instruction("Go to wikipedia.org and search Rust")
        .unwrap();
    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 6);
    assert_eq!(
        os.recorded_actions(),
        vec![
            UiAction::Click {
                coord: NormalizedCoord::new(235, 29).unwrap(),
                button: MouseButton::Left,
            },
            UiAction::TypeText {
                text: "wikipedia.org".into(),
            },
            UiAction::KeyPress {
                key: "Enter".into(),
            },
            UiAction::Click {
                coord: NormalizedCoord::new(464, 263).unwrap(),
                button: MouseButton::Left,
            },
            UiAction::KeyCombo {
                keys: vec!["Ctrl".into(), "A".into()],
            },
            UiAction::TypeText {
                text: "Rust".into(),
            },
        ]
    );

    // Key chord ("Ctrl+T") in key_press maps to UiAction::KeyCombo.
    let chord_schema = ActionSchema {
        thought: "New tab shortcut".into(),
        target_desc: "Browser".into(),
        action: "key_press".into(),
        x: 500,
        y: 500,
        text: Some("Ctrl+T".into()),
    };
    assert_eq!(
        chord_schema.to_ui_action().unwrap(),
        Some(UiAction::KeyCombo {
            keys: vec!["Ctrl".to_string(), "T".to_string()]
        })
    );
}

#[test]
fn test_4k_typing_pixel_diff_does_not_trigger_false_stuck_detection() {
    use palito_dive::os::{KillSwitchFlag, OsAdapter, OsResult};
    use std::sync::Mutex;

    // 100x100 = 10,000 pixels; mutating 3 pixels per step gives frame_diff = 0.0003 (0.03%),
    // matching typing "wikipedia.org" inside a 4K (3840x2160) browser address bar.
    struct Subtle4kProgressOs {
        step_counter: AtomicUsize,
        actions: Mutex<Vec<UiAction>>,
        kill: KillSwitchFlag,
    }
    impl OsAdapter for Subtle4kProgressOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let k = self.step_counter.fetch_add(1, Ordering::SeqCst);
            let mut rgba = vec![240u8; 100 * 100 * 4];
            for i in 0..(k * 3).min(100) {
                rgba[i * 4] = 10;
            }
            Ok(CapturedFrame {
                width: 100,
                height: 100,
                rgba,
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 100.0,
                    scale: 1.0,
                },
                sequence: k as u64 + 1,
            })
        }
        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            Ok(())
        }
        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }
        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill.clone()
        }
    }

    let os = Arc::new(Subtle4kProgressOs {
        step_counter: AtomicUsize::new(0),
        actions: Mutex::new(Vec::new()),
        kill: KillSwitchFlag::new(),
    });
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click omnibox".into(),
            target_desc: "Address bar".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Type domain".into(),
            target_desc: "Address bar".into(),
            action: "type_text".into(),
            text: Some("wikipedia.org".into()),
        },
        PlanStep {
            thought: "Submit".into(),
            target_desc: "Address bar".into(),
            action: "key_press".into(),
            text: Some("Enter".into()),
        },
        PlanStep {
            thought: "Type query into already-focused field".into(),
            target_desc: "none".into(),
            action: "type_text".into(),
            text: Some("Rust".into()),
        },
        PlanStep {
            thought: "Done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(300, 30).unwrap(),
    ]));

    let session = DiveSession::new(os, planner, grounder, DiveSessionConfig::default());
    let report = session
        .run_instruction("Go to wikipedia.org and search Rust")
        .unwrap();
    assert_eq!(
        report.stop_reason,
        SessionStopReason::Completed,
        "0.03% 4K typing pixel change must not trigger false StuckDetected"
    );
    assert_eq!(report.steps_executed, 4);
}

#[test]
fn test_apply_default_dive_kv_caps_sets_4096_without_overriding_explicit_toml() {
    use palito::manager::ModelId;
    use palito_dive::agent::{DEFAULT_DIVE_VLM_CONTEXT_TOKENS, apply_default_dive_kv_caps};

    let manifest = Manifest::from_toml_str(
        r#"
manifest_version = 1

[runtime]
backend = "cuda"

[models.planner_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.grounder_custom]
kind = "vlm"
source = "file:///tmp/uitars.gguf"
residency = "pinned_gpu"

[models.grounder_custom.kv]
context_tokens = 8192
quant = "q8_0"

[models.stt]
kind = "stt"
source = "file:///tmp/whisper.bin"
residency = "pinned_gpu"

[roles]
planner = "planner_4b"
grounder = "grounder_custom"
stt = "stt"
"#,
    )
    .unwrap();
    let hw = HardwareProbe::detect(Some("cuda"), 0);
    let mut resolved = manifest.resolve_profile(&hw, None).unwrap();

    apply_default_dive_kv_caps(&mut resolved);

    assert_eq!(DEFAULT_DIVE_VLM_CONTEXT_TOKENS, 4096);
    assert_eq!(
        resolved.models[&ModelId::from("planner_4b")]
            .kv
            .as_ref()
            .and_then(|kv| kv.context_tokens),
        Some(4096)
    );
    let custom_kv = resolved.models[&ModelId::from("grounder_custom")]
        .kv
        .as_ref()
        .unwrap();
    assert_eq!(custom_kv.context_tokens, Some(8192));
    assert_eq!(custom_kv.quant.as_deref(), Some("q8_0"));
    assert!(resolved.models[&ModelId::from("stt")].kv.is_none());
}

#[test]
fn test_planner_prompt_distinguishes_open_already_visible_from_close_instructions() {
    use palito_dive::agent::build_planner_request;

    let frame = sample_frame();
    let req = build_planner_request("Close the Google Chrome.", &frame, &[], false).unwrap();
    let lower = req.prompt.to_ascii_lowercase();
    assert!(
        lower.contains("close") && lower.contains("alt+f4") && lower.contains("still visible"),
        "planner prompt must instruct closing visible windows via X/Alt+F4 rather than returning done while still visible: {}",
        req.prompt
    );
}

#[test]
fn test_planner_open_prompt_omits_close_rule_and_strips_stale_thought_from_history() {
    use palito_dive::agent::build_planner_request;

    let frame = sample_frame();
    let history = vec![ActionSchema {
        thought: "Google Chrome is not open. Need to open it by clicking the Chrome icon on the taskbar.".to_string(),
        target_desc: "Google Chrome icon on the taskbar/dock".to_string(),
        action: "click".to_string(),
        x: 379,
        y: 985,
        text: None,
    }];

    let req = build_planner_request("Open Google Chrome.", &frame, &history, false).unwrap();
    let lower = req.prompt.to_ascii_lowercase();
    assert!(
        !lower.contains("alt+f4") && !lower.contains("never respond with action=\"done\""),
        "open instructions must not include close-window 'NEVER respond with action=done' wording: {}",
        req.prompt
    );
    assert!(
        req.prompt.contains("Google Chrome icon on the taskbar/dock") && req.prompt.contains("click"),
        "action history must preserve executed action and target_desc: {}",
        req.prompt
    );
    assert!(
        !req.prompt.contains("Google Chrome is not open."),
        "action history must omit stale visual `thought` text to prevent 4B self-conditioning loops: {}",
        req.prompt
    );
}

#[test]
fn test_dock_click_waits_until_window_maps_onto_screen_before_next_planner_step() {
    use palito_dive::os::OsResult;
    use std::sync::Mutex;
    use std::time::Duration;

    struct DelayedLaunchOs {
        clicked: AtomicUsize,
        captures_after_click: AtomicUsize,
        kill_switch: KillSwitchFlag,
    }

    impl DelayedLaunchOs {
        fn make_frame(fill: u8, ripple_px: bool, seq: u64) -> CapturedFrame {
            let mut rgba = vec![fill; 100 * 10 * 4];
            if ripple_px {
                // 0.2% dock highlight ripple (< 5% window map threshold)
                rgba[0] = fill.wrapping_add(50);
                rgba[4] = fill.wrapping_add(50);
            }
            CapturedFrame {
                width: 100,
                height: 10,
                rgba,
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 10.0,
                    scale: 1.0,
                },
                sequence: seq,
            }
        }
    }

    impl OsAdapter for DelayedLaunchOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            if self.clicked.load(Ordering::SeqCst) == 0 {
                return Ok(Self::make_frame(10, false, 1));
            }
            let n = self.captures_after_click.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                // Cold-starting process: window not mapped yet, only tiny dock highlight.
                Ok(Self::make_frame(10, true, 2 + n as u64))
            } else {
                // Window mapped across screen!
                Ok(Self::make_frame(240, false, 10 + n as u64))
            }
        }

        fn inject_action(&self, _action: &UiAction) -> OsResult<()> {
            self.clicked.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    struct InspectingPlanner {
        seen_first_px: Mutex<Vec<u8>>,
    }

    impl Planner for InspectingPlanner {
        fn plan(
            &self,
            _instruction: &str,
            frame: &CapturedFrame,
            history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            let px = frame.rgba.get(8).copied().unwrap_or(0);
            self.seen_first_px.lock().unwrap().push(px);
            if history.is_empty() {
                Ok(PlanStep {
                    thought: "Open Chrome from dock".into(),
                    target_desc: "Google Chrome icon on the taskbar/dock".into(),
                    action: "click".into(),
                    text: None,
                })
            } else if px == 240 {
                Ok(PlanStep {
                    thought: "Chrome window is now open".into(),
                    target_desc: "Google Chrome window".into(),
                    action: "done".into(),
                    text: None,
                })
            } else {
                Ok(PlanStep {
                    thought: "Still terminal".into(),
                    target_desc: "Google Chrome icon on the taskbar/dock".into(),
                    action: "click".into(),
                    text: None,
                })
            }
        }
    }

    let os = Arc::new(DelayedLaunchOs {
        clicked: AtomicUsize::new(0),
        captures_after_click: AtomicUsize::new(0),
        kill_switch: KillSwitchFlag::new(),
    });
    let planner = Arc::new(InspectingPlanner {
        seen_first_px: Mutex::new(Vec::new()),
    });
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(379, 985).unwrap(),
    ]));

    let session = DiveSession::new(os.clone(), planner.clone(), grounder, DiveSessionConfig::default())
        .with_post_action_settle(Duration::from_millis(15));
    let report = session.run_instruction("Open Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(
        *planner.seen_first_px.lock().unwrap(),
        vec![10, 240],
        "step 1 planner must receive the mapped window frame (240), not the pre-map terminal frame (10)"
    );
}

#[test]
fn test_open_app_dock_minimize_guard_completes_instead_of_reclicking_dock_after_window_opens() {
    use palito_dive::os::OsResult;
    use std::sync::Mutex;

    struct ToggleDockOs {
        window_open: AtomicUsize,
        clicks: Mutex<Vec<UiAction>>,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for ToggleDockOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let open = self.window_open.load(Ordering::SeqCst) % 2 == 1;
            let fill = if open { 240u8 } else { 10u8 };
            Ok(CapturedFrame {
                width: 40,
                height: 40,
                rgba: vec![fill; 40 * 40 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 40.0,
                    height: 40.0,
                    scale: 1.0,
                },
                sequence: (self.window_open.load(Ordering::SeqCst) + 1) as u64,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.clicks.lock().unwrap().push(action.clone());
            // Clicking dock icon toggles open <-> minimized!
            self.window_open.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    // Stubborn 4B planner keeps outputting click on Chrome dock icon forever even after Chrome opens.
    let stubborn_steps = (0..8)
        .map(|_| PlanStep {
            thought: "Google Chrome is not open. Need to open it by clicking the Chrome icon on the taskbar.".into(),
            target_desc: "Google Chrome icon on the taskbar/dock".into(),
            action: "click".into(),
            text: None,
        })
        .collect();

    let os = Arc::new(ToggleDockOs {
        window_open: AtomicUsize::new(0),
        clicks: Mutex::new(Vec::new()),
        kill_switch: KillSwitchFlag::new(),
    });
    let planner = Arc::new(ScriptedPlanner::new(stubborn_steps));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(379, 985).unwrap(),
        NormalizedCoord::new(391, 987).unwrap(),
        NormalizedCoord::new(379, 985).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 8,
            record_dir: None,
        },
    );
    let report = session.run_instruction("Open Google Chrome.").unwrap();

    assert_eq!(
        report.stop_reason,
        SessionStopReason::Completed,
        "once clicking the dock icon opens the window across the screen, re-clicking the dock icon must be blocked and 'Open Google Chrome.' must complete"
    );
    assert_eq!(
        os.clicks.lock().unwrap().len(),
        1,
        "must inject exactly 1 dock click so the newly opened window is NOT minimized"
    );
    assert_eq!(os.window_open.load(Ordering::SeqCst) % 2, 1, "window must remain open");
}

#[test]
fn test_dive_session_detects_ab_ab_ping_pong_toggle_oscillation_as_stuck() {
    use palito_dive::os::OsResult;

    struct PingPongOs {
        toggles: AtomicUsize,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for PingPongOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let state = self.toggles.load(Ordering::SeqCst);
            let fill = if state % 2 == 1 { 220u8 } else { 20u8 };
            Ok(CapturedFrame {
                width: 32,
                height: 32,
                rgba: vec![fill; 32 * 32 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                    scale: 1.0,
                },
                sequence: (state + 1) as u64,
            })
        }

        fn inject_action(&self, _action: &UiAction) -> OsResult<()> {
            self.toggles.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    let steps = (0..12)
        .map(|_| PlanStep {
            thought: "Click sidebar toggle".into(),
            target_desc: "Sidebar toggle button".into(),
            action: "click".into(),
            text: None,
        })
        .collect();
    let coords = (0..12)
        .map(|i| NormalizedCoord::new(200 + (i % 2) * 4, 300).unwrap())
        .collect();

    let os = Arc::new(PingPongOs {
        toggles: AtomicUsize::new(0),
        kill_switch: KillSwitchFlag::new(),
    });
    let session = DiveSession::new(
        os,
        Arc::new(ScriptedPlanner::new(steps)),
        Arc::new(ScriptedGrounder::new(coords)),
        DiveSessionConfig {
            max_steps: 12,
            record_dir: None,
        },
    );
    let report = session
        .run_instruction("Navigate to settings and export CSV.")
        .unwrap();

    assert_eq!(
        report.stop_reason,
        SessionStopReason::StuckDetected,
        "A->B->A->B repeated toggle clicks must stop with StuckDetected instead of hitting MaxStepsReached"
    );
    assert!(
        report.steps_executed <= 4,
        "expected ping-pong detection within <= 4 steps, got {}",
        report.steps_executed
    );
}

#[test]
fn test_close_window_escalates_missed_x_click_to_escape_and_alt_f4_without_regrounding() {
    use palito_dive::os::OsResult;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    struct WaylandPopupGrabChromeOs {
        chrome_open: AtomicBool,
        chrome_focused: AtomicBool,
        popup_grab_open: AtomicBool,
        seq: AtomicUsize,
        actions: Mutex<Vec<UiAction>>,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for WaylandPopupGrabChromeOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let s = self.seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let mut rgba = if self.chrome_open.load(Ordering::SeqCst) {
                vec![210u8; 100 * 10 * 4]
            } else {
                vec![25u8; 100 * 10 * 4]
            };
            if self.chrome_open.load(Ordering::SeqCst) && self.popup_grab_open.load(Ordering::SeqCst)
            {
                // 1.5% toolbar popup/menu opened by near-miss click at (975, 46)
                for px in rgba.iter_mut().take(15 * 4) {
                    *px = 90;
                }
            }
            Ok(CapturedFrame {
                width: 100,
                height: 10,
                rgba,
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 10.0,
                    scale: 1.0,
                },
                sequence: s,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            match action {
                UiAction::Click { coord, .. } => {
                    self.chrome_focused.store(true, Ordering::SeqCst);
                    if coord.u >= 990 && coord.v <= 30 {
                        // Exact tiny 5x5 'X' glyph hit
                        self.chrome_open.store(false, Ordering::SeqCst);
                    } else {
                        // Near-miss toolbar click at (975, 46): opens popup grab without closing Chrome!
                        let cur = self.popup_grab_open.load(Ordering::SeqCst);
                        self.popup_grab_open.store(!cur, Ordering::SeqCst);
                    }
                }
                UiAction::KeyPress { key } if key.eq_ignore_ascii_case("escape") => {
                    self.popup_grab_open.store(false, Ordering::SeqCst);
                }
                UiAction::KeyCombo { keys } => {
                    let is_alt_f4 = keys.len() == 2
                        && keys[0].eq_ignore_ascii_case("alt")
                        && keys[1].eq_ignore_ascii_case("f4");
                    // Just like GNOME mutter + Wayland xdg_popup grab: Alt+F4 closes Chrome
                    // only when Chrome is focused and no popup grab is swallowing keys!
                    if is_alt_f4
                        && self.chrome_focused.load(Ordering::SeqCst)
                        && !self.popup_grab_open.load(Ordering::SeqCst)
                    {
                        self.chrome_open.store(false, Ordering::SeqCst);
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    struct VisualClosePlanner;
    impl Planner for VisualClosePlanner {
        fn plan(
            &self,
            _instruction: &str,
            frame: &CapturedFrame,
            _history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            // Check pixel outside popup area: 210 means Chrome still open, 25 means desktop/terminal.
            let bg = frame.rgba.get(50 * 4).copied().unwrap_or(0);
            if bg == 210 {
                Ok(PlanStep {
                    thought: "Google Chrome is open and visible. I will close it by clicking the top-right 'X' close button.".into(),
                    target_desc: "Google Chrome window's top-right corner 'X' close button".into(),
                    action: "click".into(),
                    text: None,
                })
            } else {
                Ok(PlanStep {
                    thought: "Google Chrome is now closed.".into(),
                    target_desc: "desktop".into(),
                    action: "done".into(),
                    text: None,
                })
            }
        }
    }

    struct CountingGrounder {
        calls: AtomicUsize,
    }
    impl Grounder for CountingGrounder {
        fn ground(
            &self,
            _plan: &PlanStep,
            _frame: &CapturedFrame,
            _cancel: &CancelFlag,
        ) -> AgentResult<NormalizedCoord> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            // Exact near-miss from live 4K log: (975, 46)
            Ok(NormalizedCoord::new(975, 46).unwrap())
        }
    }

    let os = Arc::new(WaylandPopupGrabChromeOs {
        chrome_open: AtomicBool::new(true),
        chrome_focused: AtomicBool::new(false),
        popup_grab_open: AtomicBool::new(false),
        seq: AtomicUsize::new(0),
        actions: Mutex::new(Vec::new()),
        kill_switch: KillSwitchFlag::new(),
    });
    let grounder = Arc::new(CountingGrounder {
        calls: AtomicUsize::new(0),
    });

    let session = DiveSession::new(
        os.clone(),
        Arc::new(VisualClosePlanner),
        grounder.clone(),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    );
    let report = session.run_instruction("Close Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(
        !os.chrome_open.load(Ordering::SeqCst),
        "Chrome window must be closed"
    );
    assert_eq!(
        grounder.calls.load(Ordering::SeqCst),
        1,
        "step 1 must escalate to keyboard Alt+F4 without wasting a 2nd 5.7s Grounder pass"
    );
}

#[test]
fn test_close_window_waits_for_close_fade_animation_and_falls_back_to_ctrl_q_if_alt_f4_ignored() {
    use palito_dive::os::OsResult;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    struct CtrlQDelayedCloseOs {
        ctrl_q_sent: AtomicBool,
        polls_after_ctrl_q: AtomicUsize,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for CtrlQDelayedCloseOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let open = if !self.ctrl_q_sent.load(Ordering::SeqCst) {
                true
            } else {
                // Simulate 2 compositor fade-out frames before window disappears
                self.polls_after_ctrl_q.fetch_add(1, Ordering::SeqCst) < 2
            };
            let fill = if open { 200u8 } else { 20u8 };
            Ok(CapturedFrame {
                width: 40,
                height: 40,
                rgba: vec![fill; 40 * 40 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 40.0,
                    height: 40.0,
                    scale: 1.0,
                },
                sequence: 1,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            if let UiAction::KeyCombo { keys } = action
                && keys.len() == 2
                && keys[0].eq_ignore_ascii_case("ctrl")
                && keys[1].eq_ignore_ascii_case("q")
            {
                self.ctrl_q_sent.store(true, Ordering::SeqCst);
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    struct OpenCheckPlanner;
    impl Planner for OpenCheckPlanner {
        fn plan(
            &self,
            _instruction: &str,
            frame: &CapturedFrame,
            _history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            if frame.rgba[0] == 200 {
                Ok(PlanStep {
                    thought: "Still open".into(),
                    target_desc: "top-right 'X' close button".into(),
                    action: "click".into(),
                    text: None,
                })
            } else {
                Ok(PlanStep {
                    thought: "Closed".into(),
                    target_desc: "desktop".into(),
                    action: "done".into(),
                    text: None,
                })
            }
        }
    }

    let os = Arc::new(CtrlQDelayedCloseOs {
        ctrl_q_sent: AtomicBool::new(false),
        polls_after_ctrl_q: AtomicUsize::new(0),
        kill_switch: KillSwitchFlag::new(),
    });
    let session = DiveSession::new(
        os.clone(),
        Arc::new(OpenCheckPlanner),
        Arc::new(ScriptedGrounder::new(vec![
            NormalizedCoord::new(975, 46).unwrap(),
        ])),
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    )
    .with_post_action_settle(Duration::from_millis(15));

    let report = session.run_instruction("Close Google Chrome.").unwrap();
    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(os.ctrl_q_sent.load(Ordering::SeqCst));
    assert_eq!(
        report.steps_executed, 3,
        "expected step 0 click -> step 1 Alt+F4 -> step 2 Ctrl+Q (waits fade) -> step 3 done"
    );
}

#[test]
fn test_planner_close_prompt_forbids_zero_step_done_and_enables_already_closed_on_step_1() {
    use palito_dive::agent::build_planner_request;

    let frame = sample_frame();
    let req_step0 = build_planner_request("Close Rust Rover.", &frame, &[], false).unwrap();
    let lower0 = req_step0.prompt.to_ascii_lowercase();
    assert!(
        !lower0.contains("already closed"),
        "step 0 close prompt must not invite premature 0-step 'already closed -> done' exit: {}",
        req_step0.prompt
    );
    assert!(
        lower0.contains("never respond with action=\"done\"") && lower0.contains("alt+f4"),
        "step 0 close prompt must forbid premature done and instruct closing: {}",
        req_step0.prompt
    );

    let prev = vec![ActionSchema {
        thought: "Close window".into(),
        target_desc: "close button".into(),
        action: "key_press".into(),
        x: 500,
        y: 500,
        text: Some("Alt+F4".into()),
    }];
    let req_step1 = build_planner_request("Close Rust Rover.", &frame, &prev, false).unwrap();
    let lower1 = req_step1.prompt.to_ascii_lowercase();
    let done_pos = lower1
        .find("already closed")
        .expect("step 1+ close prompt must mention 'already closed'");
    let never_pos = lower1
        .find("never respond with action=\"done\"")
        .expect("step 1+ close prompt must still guard while visible");
    assert!(
        done_pos < never_pos,
        "'already closed -> done' check must come first on step 1+: {}",
        req_step1.prompt
    );
}

#[test]
fn test_close_window_zero_step_done_falls_back_to_alt_f4_and_closes_ide() {
    use palito_dive::os::OsResult;
    use std::sync::atomic::AtomicBool;

    struct IdeWindowOs {
        ide_open: AtomicBool,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for IdeWindowOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let fill = if self.ide_open.load(Ordering::SeqCst) {
                45u8
            } else {
                15u8
            };
            Ok(CapturedFrame {
                width: 40,
                height: 40,
                rgba: vec![fill; 40 * 40 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 40.0,
                    height: 40.0,
                    scale: 1.0,
                },
                sequence: 1,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            if let UiAction::KeyCombo { keys } = action
                && keys.len() == 2
                && keys[0].eq_ignore_ascii_case("alt")
                && keys[1].eq_ignore_ascii_case("f4")
            {
                self.ide_open.store(false, Ordering::SeqCst);
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    // Reproduces exact live failure: Planner falsely outputs action="done" on step 0
    // for phonetic 'Close Rust Brover.' even though the IDE window is open.
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Rust Brover is not visible on screen, likely already closed.".into(),
            target_desc: "Rust Brover window".into(),
            action: "done".into(),
            text: None,
        },
        PlanStep {
            thought: "Window is now closed.".into(),
            target_desc: "desktop".into(),
            action: "done".into(),
            text: None,
        },
    ]));

    let os = Arc::new(IdeWindowOs {
        ide_open: AtomicBool::new(true),
        kill_switch: KillSwitchFlag::new(),
    });
    let session = DiveSession::new(
        os.clone(),
        planner,
        Arc::new(ScriptedGrounder::new(vec![])),
        DiveSessionConfig::default(),
    );

    let report = session.run_instruction("Close Rust Brover.").unwrap();
    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(
        report.steps_executed, 1,
        "step 0 premature done must be converted to Alt+F4 rather than exiting in 0 steps"
    );
    assert!(
        !os.ide_open.load(Ordering::SeqCst),
        "active IDE window must be closed by Alt+F4"
    );
}

#[test]
fn test_dive_session_passes_previous_completed_instruction_to_contextual_followup() {
    use std::sync::Mutex;

    struct RecordingInstructionPlanner {
        seen_instructions: Mutex<Vec<String>>,
    }

    impl Planner for RecordingInstructionPlanner {
        fn plan(
            &self,
            instruction: &str,
            _frame: &CapturedFrame,
            history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            if history.is_empty() {
                self.seen_instructions
                    .lock()
                    .unwrap()
                    .push(instruction.to_string());
            }
            if instruction.to_ascii_lowercase().starts_with("close ") && history.is_empty() {
                Ok(PlanStep {
                    thought: "Close window via Alt+F4".into(),
                    target_desc: "active window".into(),
                    action: "key_press".into(),
                    text: Some("Alt+F4".into()),
                })
            } else {
                Ok(PlanStep {
                    thought: "Done".into(),
                    target_desc: "none".into(),
                    action: "done".into(),
                    text: None,
                })
            }
        }
    }

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let planner = Arc::new(RecordingInstructionPlanner {
        seen_instructions: Mutex::new(Vec::new()),
    });
    let session = DiveSession::new(
        os,
        planner.clone(),
        Arc::new(ScriptedGrounder::new(vec![])),
        DiveSessionConfig::default(),
    );

    // Turn 1: Open Mozilla Thunderbird
    let r1 = session.run_instruction("Open Mozilla Thunderbird").unwrap();
    assert_eq!(r1.stop_reason, SessionStopReason::Completed);

    // Turn 2: Contextual follow-up ("Close the last program.") must receive Turn 1 context
    let r2 = session.run_instruction("Close the last program.").unwrap();
    assert_eq!(r2.stop_reason, SessionStopReason::Completed);

    // Turn 3: Standalone explicit instruction ("Open Google Chrome.") stays clean without old turn noise
    let r3 = session.run_instruction("Open Google Chrome.").unwrap();
    assert_eq!(r3.stop_reason, SessionStopReason::Completed);

    let seen = planner.seen_instructions.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0], "Open Mozilla Thunderbird");
    assert!(
        seen[1].contains("Close the last program.")
            && seen[1].contains("Open Mozilla Thunderbird"),
        "contextual follow-up must include previous completed instruction, got: {}",
        seen[1]
    );
    assert_eq!(
        seen[2], "Open Google Chrome.",
        "non-contextual explicit instruction must not be polluted with prior turn text"
    );
}

#[test]
fn test_close_app_ignores_large_popup_pixel_diff_while_desktop_state_shows_app_still_running() {
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, OsResult, WindowBounds};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    struct PopupDiffChromeOs {
        chrome_running: AtomicBool,
        popup_open: AtomicBool,
        seq: AtomicUsize,
        actions: Mutex<Vec<UiAction>>,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for PopupDiffChromeOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let s = self.seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let running = self.chrome_running.load(Ordering::SeqCst);
            let mut rgba = if running {
                vec![210u8; 100 * 10 * 4]
            } else {
                vec![20u8; 100 * 10 * 4]
            };
            if running && self.popup_open.load(Ordering::SeqCst) {
                // 40% pixel diff (400 / 1000 pixels) simulating GNOME Quick Settings popup
                // opened by clicking near (946, 8) — well above the legacy 25% diff threshold.
                for px in rgba.iter_mut().take(400 * 4) {
                    *px = 50;
                }
            }
            Ok(CapturedFrame {
                width: 100,
                height: 10,
                rgba,
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 10.0,
                    scale: 1.0,
                },
                sequence: s,
            })
        }

        fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
            if self.chrome_running.load(Ordering::SeqCst) {
                Some(DesktopStateSnapshot {
                    running_apps: vec!["Google Chrome".to_string()],
                    windows: vec![DesktopWindowInfo {
                        app_name: "Google Chrome".to_string(),
                        title: "New Tab - Google Chrome".to_string(),
                        active: true,
                        minimized: false,
                        showing: true,
                        bounds: Some(WindowBounds {
                            x: 0,
                            y: 0,
                            width: 1920,
                            height: 1080,
                        }),
                        on_captured_region: true,
                    }],
                })
            } else {
                Some(DesktopStateSnapshot {
                    running_apps: vec!["Terminal".to_string()],
                    windows: vec![],
                })
            }
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            match action {
                UiAction::Click { .. } => {
                    self.popup_open.store(true, Ordering::SeqCst);
                }
                UiAction::KeyCombo { keys } => {
                    let is_ctrl_q = keys.len() == 2
                        && keys[0].eq_ignore_ascii_case("ctrl")
                        && keys[1].eq_ignore_ascii_case("q");
                    let is_alt_f4 = keys.len() == 2
                        && keys[0].eq_ignore_ascii_case("alt")
                        && keys[1].eq_ignore_ascii_case("f4");
                    if is_ctrl_q || is_alt_f4 {
                        self.chrome_running.store(false, Ordering::SeqCst);
                        self.popup_open.store(false, Ordering::SeqCst);
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    let os = Arc::new(PopupDiffChromeOs {
        chrome_running: AtomicBool::new(true),
        popup_open: AtomicBool::new(false),
        seq: AtomicUsize::new(0),
        actions: Mutex::new(Vec::new()),
        kill_switch: KillSwitchFlag::new(),
    });
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Click close button".into(),
            target_desc: "Google Chrome top-right 'X' close button".into(),
            action: "click".into(),
            text: None,
        },
        PlanStep {
            thought: "Click close button again".into(),
            target_desc: "Google Chrome top-right 'X' close button".into(),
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
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(946, 8).unwrap(),
        NormalizedCoord::new(946, 8).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    );
    let report = session.run_instruction("Close Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(
        !os.chrome_running.load(Ordering::SeqCst),
        "DiveSession must NOT complete early on a 40% popup pixel diff while Google Chrome is still running in desktop_state()"
    );
    assert!(
        report.steps_executed >= 2,
        "expected step 0 click + step 1 keyboard quit escalation, got {} steps",
        report.steps_executed
    );
    let actions = os.actions.lock().unwrap();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            UiAction::KeyCombo { keys }
                if keys.len() == 2
                    && ((keys[0].eq_ignore_ascii_case("ctrl") && keys[1].eq_ignore_ascii_case("q"))
                        || (keys[0].eq_ignore_ascii_case("alt") && keys[1].eq_ignore_ascii_case("f4")))
        )),
        "expected Ctrl+Q or Alt+F4 escalation after popup diff, got actions: {actions:?}"
    );
}

#[test]
fn test_close_minimized_app_restores_from_dock_before_quitting_and_never_closes_active_terminal() {
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, OsResult, WindowBounds};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    struct MinimizedChromeTerminalActiveOs {
        chrome_running: AtomicBool,
        chrome_minimized: AtomicBool,
        terminal_killed: AtomicBool,
        seq: AtomicUsize,
        actions: Mutex<Vec<UiAction>>,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for MinimizedChromeTerminalActiveOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let s = self.seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let chrome_visible = self.chrome_running.load(Ordering::SeqCst)
                && !self.chrome_minimized.load(Ordering::SeqCst);
            let fill = if chrome_visible { 220u8 } else { 30u8 };
            Ok(CapturedFrame {
                width: 40,
                height: 40,
                rgba: vec![fill; 40 * 40 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 40.0,
                    height: 40.0,
                    scale: 1.0,
                },
                sequence: s,
            })
        }

        fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
            let chrome_running = self.chrome_running.load(Ordering::SeqCst);
            let chrome_min = self.chrome_minimized.load(Ordering::SeqCst);
            let mut running_apps = vec!["GNOME Terminal".to_string()];
            let mut windows = vec![DesktopWindowInfo {
                app_name: "GNOME Terminal".to_string(),
                title: "loterio@workstation: ~".to_string(),
                active: !chrome_running || chrome_min,
                minimized: false,
                showing: true,
                bounds: Some(WindowBounds {
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                }),
                on_captured_region: true,
            }];
            if chrome_running {
                running_apps.push("Google Chrome".to_string());
                windows.push(DesktopWindowInfo {
                    app_name: "Google Chrome".to_string(),
                    title: "New Tab - Google Chrome".to_string(),
                    active: !chrome_min,
                    minimized: chrome_min,
                    showing: !chrome_min,
                    bounds: Some(WindowBounds {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    }),
                    on_captured_region: !chrome_min,
                });
            }
            Some(DesktopStateSnapshot {
                running_apps,
                windows,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            match action {
                UiAction::Click { coord, .. } => {
                    if coord.v >= 950 {
                        // Clicking Chrome dock icon toggles minimized <-> active.
                        let was_min = self.chrome_minimized.load(Ordering::SeqCst);
                        self.chrome_minimized.store(!was_min, Ordering::SeqCst);
                    }
                }
                UiAction::KeyCombo { keys } => {
                    let is_ctrl_q = keys.len() == 2
                        && keys[0].eq_ignore_ascii_case("ctrl")
                        && keys[1].eq_ignore_ascii_case("q");
                    let is_alt_f4 = keys.len() == 2
                        && keys[0].eq_ignore_ascii_case("alt")
                        && keys[1].eq_ignore_ascii_case("f4");
                    if is_ctrl_q || is_alt_f4 {
                        if self.chrome_minimized.load(Ordering::SeqCst) {
                            self.terminal_killed.store(true, Ordering::SeqCst);
                        } else {
                            self.chrome_running.store(false, Ordering::SeqCst);
                        }
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    let os = Arc::new(MinimizedChromeTerminalActiveOs {
        chrome_running: AtomicBool::new(true),
        chrome_minimized: AtomicBool::new(true),
        terminal_killed: AtomicBool::new(false),
        seq: AtomicUsize::new(0),
        actions: Mutex::new(Vec::new()),
        kill_switch: KillSwitchFlag::new(),
    });
    // Step 0: unsafe planner tries Alt+F4 while Terminal is active and Chrome is minimized.
    // Step 1: after dock click restores Chrome, planner tries clicking dock again or done —
    // DiveSession must quit Chrome via Ctrl+Q / Alt+F4 instead of minimizing it back.
    let planner = Arc::new(ScriptedPlanner::new(vec![
        PlanStep {
            thought: "Try Alt+F4 immediately".into(),
            target_desc: "active window".into(),
            action: "key_press".into(),
            text: Some("Alt+F4".into()),
        },
        PlanStep {
            thought: "Click dock icon again".into(),
            target_desc: "Google Chrome icon on the taskbar/dock".into(),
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
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(379, 985).unwrap(),
        NormalizedCoord::new(379, 985).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    );
    let report = session.run_instruction("Close Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(
        !os.terminal_killed.load(Ordering::SeqCst),
        "Alt+F4 / Ctrl+Q must NEVER be sent while GNOME Terminal is active and Chrome is minimized"
    );
    assert!(
        !os.chrome_running.load(Ordering::SeqCst),
        "Google Chrome must be restored from dock and closed"
    );
}

#[test]
fn test_close_already_not_running_app_completes_in_zero_steps_without_sending_alt_f4() {
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo};

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    os.set_desktop_state(Some(DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".to_string()],
        windows: vec![DesktopWindowInfo {
            app_name: "GNOME Terminal".to_string(),
            title: "loterio@workstation: ~".to_string(),
            active: true,
            minimized: false,
            showing: true,
            bounds: None,
            on_captured_region: true,
        }],
    }));

    let planner = Arc::new(ScriptedPlanner::new(vec![PlanStep {
        thought: "Press Alt+F4".into(),
        target_desc: "window".into(),
        action: "key_press".into(),
        text: Some("Alt+F4".into()),
    }]));
    let grounder = Arc::new(ScriptedGrounder::new(vec![]));

    let session = DiveSession::new(os.clone(), planner, grounder, DiveSessionConfig::default());
    let report = session.run_instruction("Close Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert_eq!(
        report.steps_executed, 0,
        "closing an app already absent from desktop_state() must complete in 0 steps"
    );
    assert!(
        os.recorded_actions().is_empty(),
        "must not inject Alt+F4 or any action when target app is not running"
    );
}

#[test]
fn test_build_planner_request_with_state_injects_desktop_state_and_allows_minimized_dock_restore() {
    use palito_dive::agent::build_planner_request_with_state;
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo};

    let frame = sample_frame();
    let snap = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into(), "Google Chrome".into()],
        windows: vec![
            DesktopWindowInfo {
                app_name: "GNOME Terminal".into(),
                title: "bash".into(),
                active: true,
                minimized: false,
                showing: true,
                bounds: None,
                on_captured_region: true,
            },
            DesktopWindowInfo {
                app_name: "Google Chrome".into(),
                title: "New Tab - Google Chrome".into(),
                active: false,
                minimized: true,
                showing: false,
                bounds: None,
                on_captured_region: false,
            },
        ],
    };

    let req = build_planner_request_with_state(
        "Close Google Chrome.",
        &frame,
        &[],
        false,
        None,
        Some(&snap),
    )
    .expect("state-aware planner request");

    let screen_pos = req
        .prompt
        .find("Screen frame:")
        .expect("prompt must include Screen frame:");
    let state_pos = req
        .prompt
        .find("Desktop state:")
        .expect("prompt must include Desktop state:");
    let strategy_pos = req
        .prompt
        .find("STRATEGY:")
        .expect("prompt must include STRATEGY guidance");
    assert!(
        screen_pos < state_pos && state_pos < strategy_pos,
        "Desktop state and STRATEGY must appear right after Screen frame: {}",
        req.prompt
    );
    assert!(
        req.prompt.contains("EXCEPTION:") && req.prompt.contains("MINIMIZED"),
        "Rule 2 must allow clicking a minimized app's dock icon on CloseApp: {}",
        req.prompt
    );
}

#[test]
fn test_close_minimized_app_blocks_spaced_and_aliased_close_shortcuts() {
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, OsResult, WindowBounds};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    struct MinimizedChromeAliasOs {
        chrome_running: AtomicBool,
        chrome_minimized: AtomicBool,
        terminal_killed: AtomicBool,
        seq: AtomicUsize,
        actions: Mutex<Vec<UiAction>>,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for MinimizedChromeAliasOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let s = self.seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let chrome_visible = self.chrome_running.load(Ordering::SeqCst)
                && !self.chrome_minimized.load(Ordering::SeqCst);
            let fill = if chrome_visible { 220u8 } else { 30u8 };
            Ok(CapturedFrame {
                width: 40,
                height: 40,
                rgba: vec![fill; 40 * 40 * 4],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 40.0,
                    height: 40.0,
                    scale: 1.0,
                },
                sequence: s,
            })
        }

        fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
            let chrome_running = self.chrome_running.load(Ordering::SeqCst);
            let chrome_min = self.chrome_minimized.load(Ordering::SeqCst);
            let mut running_apps = vec!["GNOME Terminal".to_string()];
            let mut windows = vec![DesktopWindowInfo {
                app_name: "GNOME Terminal".to_string(),
                title: "loterio@workstation: ~".to_string(),
                active: !chrome_running || chrome_min,
                minimized: false,
                showing: true,
                bounds: Some(WindowBounds {
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                }),
                on_captured_region: true,
            }];
            if chrome_running {
                running_apps.push("Google Chrome".to_string());
                windows.push(DesktopWindowInfo {
                    app_name: "Google Chrome".to_string(),
                    title: "New Tab - Google Chrome".to_string(),
                    active: !chrome_min,
                    minimized: chrome_min,
                    showing: !chrome_min,
                    bounds: Some(WindowBounds {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    }),
                    on_captured_region: !chrome_min,
                });
            }
            Some(DesktopStateSnapshot {
                running_apps,
                windows,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            match action {
                UiAction::Click { coord, .. } => {
                    if coord.v >= 950 {
                        let was_min = self.chrome_minimized.load(Ordering::SeqCst);
                        self.chrome_minimized.store(!was_min, Ordering::SeqCst);
                    }
                }
                UiAction::KeyCombo { keys } => {
                    let is_ctrl_q = keys.len() == 2
                        && matches!(
                            keys[0].to_ascii_lowercase().as_str(),
                            "ctrl"
                                | "control"
                                | "ctrl_l"
                                | "control_l"
                                | "lctrl"
                                | "ctrl_r"
                                | "control_r"
                                | "rctrl"
                        )
                        && keys[1].eq_ignore_ascii_case("q");
                    let is_alt_f4 = keys.len() == 2
                        && matches!(
                            keys[0].to_ascii_lowercase().as_str(),
                            "alt" | "alt_l" | "lalt" | "alt_r" | "ralt"
                        )
                        && keys[1].eq_ignore_ascii_case("f4");
                    if is_ctrl_q || is_alt_f4 {
                        if self.chrome_minimized.load(Ordering::SeqCst) {
                            self.terminal_killed.store(true, Ordering::SeqCst);
                        } else {
                            self.chrome_running.store(false, Ordering::SeqCst);
                        }
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    for shortcut in ["Control + Q", "Alt + F4"] {
        let os = Arc::new(MinimizedChromeAliasOs {
            chrome_running: AtomicBool::new(true),
            chrome_minimized: AtomicBool::new(true),
            terminal_killed: AtomicBool::new(false),
            seq: AtomicUsize::new(0),
            actions: Mutex::new(Vec::new()),
            kill_switch: KillSwitchFlag::new(),
        });
        let planner = Arc::new(ScriptedPlanner::new(vec![
            PlanStep {
                thought: format!("Try {shortcut} while Terminal is active"),
                target_desc: "active window".into(),
                action: "key_press".into(),
                text: Some(shortcut.into()),
            },
            PlanStep {
                thought: "Click dock icon again".into(),
                target_desc: "Google Chrome icon on the taskbar/dock".into(),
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
        let grounder = Arc::new(ScriptedGrounder::new(vec![
            NormalizedCoord::new(379, 985).unwrap(),
            NormalizedCoord::new(379, 985).unwrap(),
        ]));

        let session = DiveSession::new(
            os.clone(),
            planner,
            grounder,
            DiveSessionConfig {
                max_steps: 6,
                record_dir: None,
            },
        );
        let report = session.run_instruction("Close Google Chrome.").unwrap();

        assert_eq!(report.stop_reason, SessionStopReason::Completed);
        assert!(
            !os.terminal_killed.load(Ordering::SeqCst),
            "shortcut '{shortcut}' must be blocked while GNOME Terminal is active and Chrome is minimized"
        );
        assert!(
            !os.chrome_running.load(Ordering::SeqCst),
            "Google Chrome must be restored from dock and closed after blocking '{shortcut}'"
        );
    }
}

#[test]
fn test_open_app_does_not_complete_prematurely_on_dock_preview_diff_or_done_when_desktop_state_present()
{
    use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, OsResult, WindowBounds};
    use std::sync::atomic::AtomicBool;

    struct DelayedOpenWithPreviewOs {
        dock_clicks: AtomicUsize,
        preview_shown: AtomicBool,
        state_polls: AtomicUsize,
        chrome_visible: AtomicBool,
        seq: AtomicUsize,
        kill_switch: KillSwitchFlag,
    }

    impl OsAdapter for DelayedOpenWithPreviewOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            let s = self.seq.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let mut rgba = vec![20u8; 100 * 10 * 4];
            if self.chrome_visible.load(Ordering::SeqCst) {
                rgba.fill(240u8);
            } else if self.preview_shown.load(Ordering::SeqCst) {
                // 20% pixel diff (200 / 1000 pixels) simulating a dock hover/preview popup
                // (>= 0.15 visual threshold) before Chrome actually opens.
                for px in rgba.iter_mut().take(200 * 4) {
                    *px = 220;
                }
            }
            Ok(CapturedFrame {
                width: 100,
                height: 10,
                rgba,
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 10.0,
                    scale: 1.0,
                },
                sequence: s,
            })
        }

        fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
            let poll = self.state_polls.fetch_add(1, Ordering::SeqCst);
            let mut running_apps = vec!["GNOME Terminal".to_string()];
            let mut windows = vec![DesktopWindowInfo {
                app_name: "GNOME Terminal".to_string(),
                title: "loterio@workstation: ~".to_string(),
                active: true,
                minimized: false,
                showing: true,
                bounds: Some(WindowBounds {
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                }),
                on_captured_region: true,
            }];
            // Polls 0, 1, 2: Chrome not open yet. Poll 3+: Chrome is running & visible.
            if poll >= 3 && self.dock_clicks.load(Ordering::SeqCst) >= 1 {
                self.chrome_visible.store(true, Ordering::SeqCst);
                windows[0].active = false;
                running_apps.push("Google Chrome".to_string());
                windows.push(DesktopWindowInfo {
                    app_name: "Google Chrome".to_string(),
                    title: "New Tab - Google Chrome".to_string(),
                    active: true,
                    minimized: false,
                    showing: true,
                    bounds: Some(WindowBounds {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    }),
                    on_captured_region: true,
                });
            }
            Some(DesktopStateSnapshot {
                running_apps,
                windows,
            })
        }

        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            if matches!(action, UiAction::Click { .. }) {
                self.dock_clicks.fetch_add(1, Ordering::SeqCst);
                self.preview_shown.store(true, Ordering::SeqCst);
            }
            Ok(())
        }

        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }

        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill_switch.clone()
        }
    }

    let os = Arc::new(DelayedOpenWithPreviewOs {
        dock_clicks: AtomicUsize::new(0),
        preview_shown: AtomicBool::new(false),
        state_polls: AtomicUsize::new(0),
        chrome_visible: AtomicBool::new(false),
        seq: AtomicUsize::new(0),
        kill_switch: KillSwitchFlag::new(),
    });
    let planner = Arc::new(ScriptedPlanner::new(vec![
        // Step 0: premature "done" before any dock click -> rewritten to dock click.
        PlanStep {
            thought: "Chrome looks open".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
        // Step 1: 20% preview diff triggers dock_opened_window; planner retries dock click ->
        // with desktop_state present, must convert to wait("250") instead of completing early.
        PlanStep {
            thought: "Click Chrome icon again".into(),
            target_desc: "Google Chrome application icon on the taskbar/dock".into(),
            action: "click".into(),
            text: None,
        },
        // Step 2: premature "done" while desktop_state still shows Chrome not open ->
        // must convert to wait("250") instead of completing early.
        PlanStep {
            thought: "Done".into(),
            target_desc: "none".into(),
            action: "done".into(),
            text: None,
        },
    ]));
    let grounder = Arc::new(ScriptedGrounder::new(vec![
        NormalizedCoord::new(379, 985).unwrap(),
    ]));

    let session = DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig {
            max_steps: 6,
            record_dir: None,
        },
    );
    let report = session.run_instruction("Open Google Chrome.").unwrap();

    assert_eq!(report.stop_reason, SessionStopReason::Completed);
    assert!(
        os.chrome_visible.load(Ordering::SeqCst),
        "OpenApp must not complete until desktop_state() shows Google Chrome running & visible"
    );
    assert_eq!(
        os.dock_clicks.load(Ordering::SeqCst),
        1,
        "must click Chrome dock icon exactly once without double-clicking or completing prematurely"
    );
    assert_eq!(
        report.steps_executed, 3,
        "expected step 0 dock click, step 1 wait (preview diff), step 2 wait (premature done), then step 3 state-verified completion"
    );
}
