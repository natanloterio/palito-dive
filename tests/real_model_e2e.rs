use palito::manager::{
    CancelFlag, HardwareProbe, LlmRequest, Manifest, ModelId, ModelManager, Priority, RoleId,
    Target,
};
use palito_dive::agent::{
    AgentError, DiveSession, DiveSessionConfig, SessionStopReason, TrajectoryEntry,
    UnifiedSingleModelAgent,
};
use palito_dive::os::{CapturedFrame, MockOsAdapter, RegionRect};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const REAL_MODEL_PATH: &str =
    "/media/loterio/workspace/workspace/gaia/local_inference_rust/palito/models/SmolLM2-135M-Instruct-Q4_K_M.gguf";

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

#[test]
fn test_palito_example_toml_parses_and_resolves_profiles() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("palito.example.toml");
    let content = fs::read_to_string(&example_path).expect("palito.example.toml must exist");
    let manifest = Manifest::from_toml_str(&content).expect("palito.example.toml must be valid");

    assert_eq!(manifest.manifest_version, 1);
    assert!(manifest.roles.contains_key(&RoleId::from("planner")));
    assert!(manifest.roles.contains_key(&RoleId::from("grounder")));
    assert!(manifest.roles.contains_key(&RoleId::from("stt")));
    assert!(manifest.roles.contains_key(&RoleId::from("tts")));
    assert!(manifest.profiles.contains_key("compact_8gb"));
    assert!(manifest.profiles.contains_key("dual_24gb"));

    let hw_8gb = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let compact = manifest
        .resolve_profile(&hw_8gb, None)
        .expect("compact_8gb profile must resolve");
    assert_eq!(compact.profile.as_deref(), Some("compact_8gb"));
    assert_eq!(
        compact.model_for_role(&RoleId::from("planner")),
        compact.model_for_role(&RoleId::from("grounder")),
        "compact_8gb should deduplicate planner and grounder onto a single model"
    );

    let hw_24gb = HardwareProbe {
        vram_mb: 24576,
        backend: "cuda".into(),
    };
    let dual = manifest
        .resolve_profile(&hw_24gb, None)
        .expect("dual_24gb profile must resolve");
    assert_eq!(dual.profile.as_deref(), Some("dual_24gb"));
    assert_ne!(
        dual.model_for_role(&RoleId::from("planner")),
        dual.model_for_role(&RoleId::from("grounder")),
        "dual_24gb should bind planner and grounder to distinct models"
    );
}

#[test]
fn test_real_model_manager_and_dive_session_e2e() {
    if !Path::new(REAL_MODEL_PATH).is_file() {
        eprintln!(
            "skipping real-model E2E test: model not found at {REAL_MODEL_PATH}"
        );
        return;
    }

    let manifest_toml = format!(
        r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.smollm2]
kind = "llm"
source = "file://{REAL_MODEL_PATH}"
residency = "cpu_only"
cpu_fallback = true

[models.smollm2.kv]
context_tokens = 1024

[roles]
planner = "smollm2"
grounder = "smollm2"
"#
    );

    let manifest = Manifest::from_toml_str(&manifest_toml).expect("valid real-model manifest");
    let hw = HardwareProbe::detect(Some("cpu"), 0);
    let resolved = manifest
        .resolve_profile(&hw, None)
        .expect("resolve real-model manifest");

    let manager =
        ModelManager::from_manifest(resolved).expect("build real ModelManager from manifest");

    // 1. Verify the real model generates tokens through ModelManager -> LlmClient.
    let client = manager
        .llm(Target::Role(RoleId::from("planner")))
        .expect("acquire planner LlmClient");
    let probe_req = LlmRequest::from_prompt("Reply with the word OK.")
        .with_priority(Priority::Interactive)
        .with_max_tokens(16);
    let (probe_text, probe_finish) = client
        .generate_stream(probe_req, CancelFlag::new())
        .expect("start probe generation stream")
        .collect_text()
        .expect("collect probe generation text");
    let probe_finish = probe_finish.expect("probe generation must return finish metadata");

    eprintln!(
        "real-model probe generated {} tokens ({:.1} tok/s): {:?}",
        probe_finish.generated_tokens, probe_finish.tokens_per_second, probe_text
    );
    assert!(
        probe_finish.generated_tokens > 0,
        "real model must generate at least one token"
    );
    assert!(
        !probe_text.trim().is_empty(),
        "real model must emit non-empty text"
    );
    assert_eq!(
        manager.physical_load_count(&ModelId::from("smollm2")),
        1,
        "planner and grounder must share a single physical model load"
    );

    // 2. Run a real UnifiedSingleModelAgent + DiveSession against MockOsAdapter with --record.
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let record_dir = std::env::temp_dir().join(format!(
        "palito-dive-real-e2e-{}-{unique}",
        std::process::id()
    ));

    let agent = Arc::new(UnifiedSingleModelAgent::new(Arc::clone(&manager)));
    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let session = DiveSession::new(
        os.clone(),
        agent.clone(),
        agent,
        DiveSessionConfig {
            max_steps: 2,
            record_dir: Some(record_dir.clone()),
        },
    );

    let outcome = session.run_instruction("click the save button");
    match outcome {
        Ok(report) => {
            eprintln!(
                "real-model DiveSession completed: stop_reason={:?}, steps_executed={}, actions={:?}",
                report.stop_reason,
                report.steps_executed,
                os.recorded_actions()
            );
            assert!(
                matches!(
                    report.stop_reason,
                    SessionStopReason::Completed | SessionStopReason::MaxStepsReached
                ),
                "unexpected stop reason: {:?}",
                report.stop_reason
            );
            assert_eq!(report.steps_executed, os.recorded_actions().len());
            if report.steps_executed > 0 {
                let trajectory_path = record_dir.join("trajectory.jsonl");
                assert_eq!(
                    report.trajectory_path.as_deref(),
                    Some(trajectory_path.as_path())
                );
                let contents = fs::read_to_string(&trajectory_path)
                    .expect("trajectory.jsonl must be written when steps are executed");
                let lines: Vec<&str> = contents.lines().collect();
                assert_eq!(lines.len(), report.steps_executed);
                for (idx, line) in lines.iter().enumerate() {
                    let entry: TrajectoryEntry =
                        serde_json::from_str(line).expect("trajectory line must be valid JSON");
                    assert_eq!(entry.step, idx);
                    assert!(entry.x <= 1000 && entry.y <= 1000);
                }
            }
        }
        Err(AgentError::InvalidAction(msg)) => {
            // A tiny 135M model may hit max_tokens mid-JSON; still verify no panic and single load.
            eprintln!(
                "real-model DiveSession returned AgentError::InvalidAction (acceptable for 135M): {msg}"
            );
        }
        Err(other) => {
            panic!("real-model DiveSession failed with unexpected error: {other}");
        }
    }

    assert_eq!(
        manager.physical_load_count(&ModelId::from("smollm2")),
        1,
        "physical model must remain deduplicated after planner + grounder turns"
    );

    let _ = fs::remove_dir_all(&record_dir);
}
