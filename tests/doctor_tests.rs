use palito_dive::doctor::{CheckStatus, run_doctor};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "palito_dive_doctor_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn doctor_valid_file_manifest_passes_model_cache_and_formats_checklist() {
    let dir = unique_temp_dir("valid");
    let model_file = dir.join("local-vlm.gguf");
    fs::write(&model_file, b"GGUF\0\0\0\0stub-model-bytes").expect("write stub model");

    let manifest_path = dir.join("palito.toml");
    let manifest_toml = format!(
        r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.vlm_local]
kind = "vlm"
source = "file://{}"
residency = "cpu_only"
cpu_fallback = true

[roles]
planner = "vlm_local"
grounder = "vlm_local"
"#,
        model_file.display()
    );
    fs::write(&manifest_path, manifest_toml).expect("write manifest");

    let report = run_doctor(Some(&manifest_path), None);
    let formatted = report.format_checklist();

    assert!(
        !report.has_failures(),
        "valid manifest should not produce FAIL checks:\n{formatted}"
    );
    assert!(report.preflight.is_some());
    assert!(report.hardware.is_some());

    let model_checks: Vec<_> = report
        .checks
        .iter()
        .filter(|c| c.category == "Model Cache")
        .collect();
    assert_eq!(model_checks.len(), 1);
    assert_eq!(model_checks[0].status, CheckStatus::Ok);
    assert!(model_checks[0].detail.contains("local artifact found"));
    assert!(model_checks[0].name.contains("planner"));
    assert!(model_checks[0].name.contains("grounder"));

    assert!(formatted.contains("== Session / OS =="));
    assert!(formatted.contains("== GPU / VRAM =="));
    assert!(formatted.contains("== Audio / Mic =="));
    assert!(formatted.contains("== Model Cache =="));
    assert!(formatted.contains("[OK]"));
    assert!(formatted.contains("Summary:"));
    assert_eq!(report.to_string(), formatted);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_missing_file_model_reports_fail_with_actionable_hint() {
    let dir = unique_temp_dir("missing_model");
    let missing_model = dir.join("does-not-exist-q4.gguf");
    let manifest_path = dir.join("palito.toml");

    let manifest_toml = format!(
        r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.vlm_missing]
kind = "vlm"
source = "file://{}"
residency = "cpu_only"
cpu_fallback = true

[roles]
planner = "vlm_missing"
grounder = "vlm_missing"
"#,
        missing_model.display()
    );
    fs::write(&manifest_path, manifest_toml).expect("write manifest");

    let report = run_doctor(Some(&manifest_path), None);
    let formatted = report.format_checklist();

    assert!(report.has_failures());
    assert_eq!(report.overall_status(), CheckStatus::Fail);

    let model_check = report
        .checks
        .iter()
        .find(|c| c.category == "Model Cache" && c.name.contains("vlm_missing"))
        .expect("expected Model Cache check for vlm_missing");
    assert_eq!(model_check.status, CheckStatus::Fail);
    assert!(
        model_check
            .detail
            .contains(&missing_model.display().to_string())
    );
    let hint = model_check
        .hint
        .as_deref()
        .expect("missing model must include an actionable hint");
    assert!(hint.contains("Download or place the model file"));
    assert!(hint.contains("[models.vlm_missing].source"));

    assert!(formatted.contains("[FAIL]"));
    assert!(formatted.contains("hint: Download or place the model file"));
    assert!(formatted.contains("Summary: [FAIL]"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_example_manifest_with_profile_resolves_and_checks_all_categories() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("palito.example.toml");
    let report = run_doctor(Some(&example_path), Some("compact_8gb"));
    let formatted = report.format_checklist();

    assert_eq!(report.profile.as_deref(), Some("compact_8gb"));
    assert!(report.preflight.is_some());
    assert!(formatted.contains("Profile  : compact_8gb"));
    assert!(formatted.contains("== Session / OS =="));
    assert!(formatted.contains("== GPU / VRAM =="));
    assert!(formatted.contains("== Audio / Mic =="));
    assert!(formatted.contains("== Model Cache =="));

    let model_checks: Vec<_> = report
        .checks
        .iter()
        .filter(|c| c.category == "Model Cache")
        .collect();
    assert!(
        !model_checks.is_empty(),
        "expected active model cache checks for palito.example.toml"
    );
    assert!(
        model_checks.iter().all(|c| c.status == CheckStatus::Ok),
        "registry models in palito.example.toml should report [OK]:\n{formatted}"
    );
}

#[test]
fn doctor_missing_manifest_file_reports_fail_cleanly() {
    let dir = unique_temp_dir("missing_manifest");
    let bogus = dir.join("nonexistent-palito.toml");

    let report = run_doctor(Some(&bogus), None);
    let formatted = report.format_checklist();

    assert!(report.has_failures());
    assert_eq!(report.overall_status(), CheckStatus::Fail);
    assert!(report.preflight.is_none());
    assert!(formatted.contains("[FAIL] Manifest loading"));
    assert!(formatted.contains("Verify the --manifest path exists"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_embedded_default_runs_without_manifest_argument() {
    let report = run_doctor(None, None);
    assert_eq!(report.manifest_source, "embedded default");
    assert!(report.hardware.is_some());
    assert!(report.preflight.is_some());
    assert!(report.checks.iter().any(|c| c.category == "Session / OS"));
    assert!(report.checks.iter().any(|c| c.category == "GPU / VRAM"));
    assert!(report.checks.iter().any(|c| c.category == "Audio / Mic"));
    assert!(report.checks.iter().any(|c| c.category == "Model Cache"));
}
