use palito::engine::FinishReason;
use palito::manager::{
    CancelFlag, EvictableModel, HardwareProbe, LlmFinish, LlmRequest, LlmStreamSender,
    ManagedEngine, Manifest, ModelCapabilities, ModelId, ModelKind, ModelManager, VramArbiter,
};
use palito_dive::agent::{
    ActionSchema, AgentError, AgentResult, DiveSession, DiveSessionConfig, Grounder, PlanStep,
    Planner, SessionStopReason, TrajectoryEntry, UnifiedSingleModelAgent,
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
