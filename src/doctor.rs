//! Environment, hardware, audio, and model cache diagnostics for `palito-dive doctor`.

use palito::manager::manifest::{
    DefaultMetadataResolver, HardwareProbe, Manifest, ModelId, PreflightReport, PreflightStatus,
    ResolvedManifest, RoleId, SourceUri, estimate_vram,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};

/// Diagnostic status badge for a single doctor check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

impl CheckStatus {
    pub fn badge(self) -> &'static str {
        match self {
            CheckStatus::Ok => "[OK]",
            CheckStatus::Warn => "[WARN]",
            CheckStatus::Fail => "[FAIL]",
        }
    }
}

impl fmt::Display for CheckStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.badge())
    }
}

/// A single diagnostic check entry in [`DoctorReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorCheck {
    pub category: String,
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub hint: Option<String>,
}

impl DoctorCheck {
    fn new(
        category: impl Into<String>,
        name: impl Into<String>,
        status: CheckStatus,
        detail: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self {
            category: category.into(),
            name: name.into(),
            status,
            detail: detail.into(),
            hint,
        }
    }
}

/// Full diagnostic report produced by [`run_doctor`].
#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub manifest_source: String,
    pub profile: Option<String>,
    pub hardware: Option<HardwareProbe>,
    pub preflight: Option<PreflightReport>,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    /// Returns the worst status across all recorded checks (`Fail` > `Warn` > `Ok`).
    pub fn overall_status(&self) -> CheckStatus {
        self.checks
            .iter()
            .map(|c| c.status)
            .max()
            .unwrap_or(CheckStatus::Ok)
    }

    /// Returns `true` if any check failed.
    pub fn has_failures(&self) -> bool {
        self.checks.iter().any(|c| c.status == CheckStatus::Fail)
    }

    /// Counts checks matching the given [`CheckStatus`].
    pub fn count_by_status(&self, status: CheckStatus) -> usize {
        self.checks.iter().filter(|c| c.status == status).count()
    }

    /// Renders a clean, human-readable diagnostic checklist with `[OK]`, `[WARN]`, and `[FAIL]` badges.
    pub fn format_checklist(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "palito-dive doctor — Environment & Manifest Diagnostics");
        let _ = writeln!(out, "=======================================================");
        let _ = writeln!(out, "Manifest : {}", self.manifest_source);
        if let Some(profile) = &self.profile {
            let _ = writeln!(out, "Profile  : {profile}");
        }
        if let Some(hw) = &self.hardware {
            let _ = writeln!(
                out,
                "Hardware : backend={} ({} MiB VRAM)",
                hw.backend, hw.vram_mb
            );
        }

        let mut current_category: Option<&str> = None;
        for check in &self.checks {
            if current_category != Some(check.category.as_str()) {
                let _ = writeln!(out);
                let _ = writeln!(out, "== {} ==", check.category);
                current_category = Some(check.category.as_str());
            }
            let _ = writeln!(
                out,
                "  {:<6} {}: {}",
                check.status.badge(),
                check.name,
                check.detail
            );
            if let Some(hint) = &check.hint {
                let _ = writeln!(out, "         hint: {hint}");
            }
        }

        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Summary: {} ({} ok, {} warn, {} fail)",
            self.overall_status().badge(),
            self.count_by_status(CheckStatus::Ok),
            self.count_by_status(CheckStatus::Warn),
            self.count_by_status(CheckStatus::Fail),
        );
        out
    }
}

impl fmt::Display for DoctorReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_checklist())
    }
}

/// Runs all environment, hardware, audio, and model cache diagnostics.
pub fn run_doctor(manifest_path: Option<&Path>, profile: Option<&str>) -> DoctorReport {
    let manifest_source = manifest_path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "embedded default".to_string());

    let mut checks = Vec::new();
    check_session_os(&mut checks);

    let mut resolved_profile: Option<String> = None;
    let mut hardware: Option<HardwareProbe> = None;
    let mut preflight: Option<PreflightReport> = None;
    let mut resolved_manifest: Option<ResolvedManifest> = None;

    match load_manifest(manifest_path) {
        Ok(manifest) => {
            let device = manifest.runtime.device.unwrap_or(0);
            let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
            hardware = Some(hw.clone());

            match manifest.resolve_profile(&hw, profile) {
                Ok(resolved) => {
                    resolved_profile = resolved.profile.clone();
                    let pf = estimate_vram(&resolved, &hw, &DefaultMetadataResolver);
                    check_gpu_vram(&hw, &pf, &mut checks);
                    preflight = Some(pf);
                    resolved_manifest = Some(resolved);
                }
                Err(err) => {
                    let available: Vec<&str> =
                        manifest.profiles.keys().map(String::as_str).collect();
                    let hint = if available.is_empty() {
                        Some("Remove --profile or define [profiles.<name>] in the manifest.".into())
                    } else {
                        Some(format!("Available profiles: {}", available.join(", ")))
                    };
                    checks.push(DoctorCheck::new(
                        "GPU / VRAM",
                        "Profile resolution",
                        CheckStatus::Fail,
                        format!("failed to resolve manifest profile: {err}"),
                        hint,
                    ));
                }
            }
        }
        Err(err) => {
            checks.push(DoctorCheck::new(
                "GPU / VRAM",
                "Manifest loading",
                CheckStatus::Fail,
                format!("failed to load manifest '{manifest_source}': {err}"),
                Some(
                    "Verify the --manifest path exists and contains valid palito.toml syntax."
                        .into(),
                ),
            ));
        }
    }

    check_audio_mic(&mut checks);

    if let Some(resolved) = &resolved_manifest {
        check_model_cache(resolved, &manifest_source, &mut checks);
    } else {
        checks.push(DoctorCheck::new(
            "Model Cache",
            "Active role models",
            CheckStatus::Fail,
            "skipped because manifest could not be resolved",
            Some("Fix the manifest error above and re-run `palito-dive doctor`.".into()),
        ));
    }

    DoctorReport {
        manifest_source,
        profile: resolved_profile,
        hardware,
        preflight,
        checks,
    }
}

fn load_manifest(manifest_path: Option<&Path>) -> Result<Manifest, String> {
    match manifest_path {
        Some(path) => {
            let content = fs::read_to_string(path).map_err(|e| e.to_string())?;
            Manifest::from_toml_str(&content).map_err(|e| e.to_string())
        }
        None => Ok(Manifest::embedded_default()),
    }
}

fn check_session_os(checks: &mut Vec<DoctorCheck>) {
    let wayland_display = env::var("WAYLAND_DISPLAY")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let xdg_session_type = env::var("XDG_SESSION_TYPE")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let x11_display = env::var("DISPLAY").ok().filter(|v| !v.trim().is_empty());

    match (&wayland_display, xdg_session_type.as_deref()) {
        (Some(wd), session) => {
            let session_label = session.unwrap_or("unset");
            if cfg!(feature = "wayland") {
                checks.push(DoctorCheck::new(
                    "Session / OS",
                    "Display session",
                    CheckStatus::Ok,
                    format!(
                        "Wayland active (WAYLAND_DISPLAY={wd}, XDG_SESSION_TYPE={session_label}, wayland feature enabled)"
                    ),
                    None,
                ));
            } else {
                checks.push(DoctorCheck::new(
                    "Session / OS",
                    "Display session",
                    CheckStatus::Warn,
                    format!(
                        "Wayland active (WAYLAND_DISPLAY={wd}, XDG_SESSION_TYPE={session_label}), but binary built without `--features wayland`"
                    ),
                    Some(
                        "Rebuild with `cargo build --release --features live` (or `--features wayland`) for live portal capture."
                            .into(),
                    ),
                ));
            }
        }
        (None, Some(session)) if session.eq_ignore_ascii_case("x11") => {
            checks.push(DoctorCheck::new(
                "Session / OS",
                "Display session",
                CheckStatus::Warn,
                format!("X11 session detected (XDG_SESSION_TYPE={session}, WAYLAND_DISPLAY unset)"),
                Some(
                    "Live Wayland portal capture requires a Wayland session; pass `--live-demo-dry-run` for headless inspection."
                        .into(),
                ),
            ));
        }
        (None, session) if x11_display.is_some() => {
            let session_label = session.unwrap_or("unset");
            checks.push(DoctorCheck::new(
                "Session / OS",
                "Display session",
                CheckStatus::Warn,
                format!(
                    "DISPLAY set without WAYLAND_DISPLAY (XDG_SESSION_TYPE={session_label})"
                ),
                Some(
                    "Run inside a Wayland compositor for xdg-desktop-portal capture, or pass `--live-demo-dry-run`."
                        .into(),
                ),
            ));
        }
        (None, session) => {
            let session_label = session.unwrap_or("unset");
            checks.push(DoctorCheck::new(
                "Session / OS",
                "Display session",
                CheckStatus::Warn,
                format!("No Wayland session detected (WAYLAND_DISPLAY unset, XDG_SESSION_TYPE={session_label})"),
                Some(
                    "Launch from a Wayland desktop session or use `--live-demo-dry-run` in headless environments."
                        .into(),
                ),
            ));
        }
    }

    let dbus_addr = env::var("DBUS_SESSION_BUS_ADDRESS")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let runtime_dir = env::var("XDG_RUNTIME_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from);
    let runtime_bus_exists = runtime_dir
        .as_ref()
        .map(|d| d.join("bus").exists())
        .unwrap_or(false);
    let portal_bin = find_xdg_desktop_portal_binary();

    if dbus_addr.is_some() || runtime_bus_exists {
        if let Some(bin_path) = portal_bin {
            checks.push(DoctorCheck::new(
                "Session / OS",
                "xdg-desktop-portal D-Bus",
                CheckStatus::Ok,
                format!(
                    "D-Bus user session available and portal binary found ({})",
                    bin_path.display()
                ),
                None,
            ));
        } else {
            checks.push(DoctorCheck::new(
                "Session / OS",
                "xdg-desktop-portal D-Bus",
                CheckStatus::Warn,
                "D-Bus user session available, but `xdg-desktop-portal` binary was not found in standard paths",
                Some(
                    "Install `xdg-desktop-portal` and a compositor backend (e.g. `xdg-desktop-portal-gnome`, `-kde`, or `-wlr`)."
                        .into(),
                ),
            ));
        }
    } else {
        checks.push(DoctorCheck::new(
            "Session / OS",
            "xdg-desktop-portal D-Bus",
            CheckStatus::Warn,
            "D-Bus user session not detected (DBUS_SESSION_BUS_ADDRESS unset and no $XDG_RUNTIME_DIR/bus)",
            Some(
                "Ensure a D-Bus user session is running (`systemctl --user status xdg-desktop-portal`) for ScreenCast/RemoteDesktop."
                    .into(),
            ),
        ));
    }
}

fn find_xdg_desktop_portal_binary() -> Option<PathBuf> {
    let candidates = [
        "/usr/libexec/xdg-desktop-portal",
        "/usr/lib/xdg-desktop-portal",
        "/usr/lib/xdg-desktop-portal/xdg-desktop-portal",
    ];
    for path in candidates {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("xdg-desktop-portal");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    None
}

fn check_gpu_vram(
    hw: &HardwareProbe,
    preflight: &PreflightReport,
    checks: &mut Vec<DoctorCheck>,
) {
    if hw.vram_mb > 0 {
        checks.push(DoctorCheck::new(
            "GPU / VRAM",
            "Accelerator probe",
            CheckStatus::Ok,
            format!("backend={}, total VRAM={} MiB", hw.backend, hw.vram_mb),
            None,
        ));
    } else {
        checks.push(DoctorCheck::new(
            "GPU / VRAM",
            "Accelerator probe",
            CheckStatus::Warn,
            format!(
                "backend={}, no GPU VRAM detected (0 MiB; CPU-only fallback)",
                hw.backend
            ),
            Some(
                "Install GPU drivers (e.g. `nvidia-smi` for CUDA) or use a CPU-only profile."
                    .into(),
            ),
        ));
    }

    let pf_status = match preflight.status {
        PreflightStatus::Pass => CheckStatus::Ok,
        PreflightStatus::Warn => CheckStatus::Warn,
        PreflightStatus::Fail => CheckStatus::Fail,
    };
    let profile_label = preflight.profile.as_deref().unwrap_or("default");
    let detail = format!(
        "profile={profile_label}, required={} MiB / usable={} MiB (headroom={:+} MiB, cpu_ram={} MiB)",
        preflight.required_vram_mb,
        preflight.usable_vram_mb,
        preflight.headroom_mb,
        preflight.cpu_ram_mb
    );
    let hint = if !preflight.hints.is_empty() {
        Some(preflight.hints.join(" "))
    } else if !preflight.warnings.is_empty() {
        Some(preflight.warnings.join(" "))
    } else {
        None
    };

    checks.push(DoctorCheck::new(
        "GPU / VRAM",
        "VRAM pre-flight budget",
        pf_status,
        detail,
        hint,
    ));
}

fn check_audio_mic(checks: &mut Vec<DoctorCheck>) {
    if cfg!(feature = "mic") {
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Microphone feature",
            CheckStatus::Ok,
            "compiled with `--features mic` (live `cpal` capture enabled)",
            None,
        ));
    } else {
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Microphone feature",
            CheckStatus::Warn,
            "compiled without `--features mic` (stdin 16 kHz f32le PCM fallback only)",
            Some(
                "Rebuild with `cargo build --release --features mic` (or `--features live`) for live microphone input."
                    .into(),
            ),
        ));
    }

    let runtime_dir = env::var("XDG_RUNTIME_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from);
    let pipewire_sock = runtime_dir
        .as_ref()
        .map(|d| d.join("pipewire-0"))
        .filter(|p| p.exists());
    let pulse_sock = runtime_dir
        .as_ref()
        .map(|d| d.join("pulse").join("native"))
        .filter(|p| p.exists());
    let alsa_ready = detect_alsa_devices();

    if let Some(sock) = pipewire_sock {
        let extra = if alsa_ready {
            " + ALSA devices present"
        } else {
            ""
        };
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Audio backend (PipeWire / ALSA)",
            CheckStatus::Ok,
            format!("PipeWire socket ready ({}){extra}", sock.display()),
            None,
        ));
    } else if let Some(sock) = pulse_sock {
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Audio backend (PipeWire / ALSA)",
            CheckStatus::Ok,
            format!("PulseAudio compatibility socket ready ({})", sock.display()),
            None,
        ));
    } else if alsa_ready {
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Audio backend (PipeWire / ALSA)",
            CheckStatus::Ok,
            "ALSA sound devices detected (/proc/asound/cards or /dev/snd)",
            None,
        ));
    } else {
        checks.push(DoctorCheck::new(
            "Audio / Mic",
            "Audio backend (PipeWire / ALSA)",
            CheckStatus::Warn,
            "no PipeWire socket, PulseAudio socket, or ALSA sound devices detected",
            Some(
                "Start PipeWire (`systemctl --user start pipewire pipewire-pulse`) or verify ALSA permissions before using `--voice`."
                    .into(),
            ),
        ));
    }
}

fn detect_alsa_devices() -> bool {
    if let Ok(cards) = fs::read_to_string("/proc/asound/cards") {
        let trimmed = cards.trim();
        if !trimmed.is_empty() && !trimmed.contains("no soundcards") {
            return true;
        }
    }
    if let Ok(entries) = fs::read_dir("/dev/snd") {
        return entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .map(|n| n.starts_with("pcm") || n.starts_with("control"))
                .unwrap_or(false)
        });
    }
    false
}

fn check_model_cache(
    resolved: &ResolvedManifest,
    manifest_source: &str,
    checks: &mut Vec<DoctorCheck>,
) {
    if resolved.roles.is_empty() {
        checks.push(DoctorCheck::new(
            "Model Cache",
            "Active role models",
            CheckStatus::Warn,
            "no roles configured in resolved manifest",
            Some(format!(
                "Configure [roles] (e.g. planner, grounder) in {manifest_source}."
            )),
        ));
        return;
    }

    let mut roles_by_model: BTreeMap<&ModelId, Vec<&RoleId>> = BTreeMap::new();
    for (role, model_id) in &resolved.roles {
        roles_by_model.entry(model_id).or_default().push(role);
    }

    for (model_id, roles) in roles_by_model {
        let role_list = roles
            .iter()
            .map(|r| r.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let check_name = format!("Model '{}' (roles: {})", model_id.as_str(), role_list);

        let Some(spec) = resolved.model_spec(model_id) else {
            checks.push(DoctorCheck::new(
                "Model Cache",
                check_name,
                CheckStatus::Fail,
                "referenced by active role but missing from [models] table",
                Some(format!(
                    "Add [models.{}] to {manifest_source} or point the role to an existing model.",
                    model_id.as_str()
                )),
            ));
            continue;
        };

        match spec.source_uri() {
            Ok(SourceUri::File { path, .. }) => {
                let artifact_path = Path::new(&path);
                if artifact_path.exists() {
                    let size_info = fs::metadata(artifact_path)
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| format!(" ({} MiB)", m.len() / (1024 * 1024)))
                        .unwrap_or_default();
                    checks.push(DoctorCheck::new(
                        "Model Cache",
                        check_name,
                        CheckStatus::Ok,
                        format!("local artifact found: {path}{size_info}"),
                        None,
                    ));
                } else {
                    checks.push(DoctorCheck::new(
                        "Model Cache",
                        check_name,
                        CheckStatus::Fail,
                        format!("local model file not found: {path}"),
                        Some(format!(
                            "Download or place the model file at '{path}', or update [models.{}].source in {manifest_source} to a valid `file://`, `hf:`, or `registry:` URI.",
                            model_id.as_str()
                        )),
                    ));
                }
            }
            Ok(SourceUri::Registry { name, .. }) => {
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Ok,
                    format!("registry artifact `registry:{name}` (resolved from local cache or fetched on demand)"),
                    None,
                ));
            }
            Ok(SourceUri::HuggingFace { repo, file, .. }) => {
                let suffix = file
                    .as_deref()
                    .map(|f| format!(":{f}"))
                    .unwrap_or_default();
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Ok,
                    format!("Hugging Face artifact `hf:{repo}{suffix}` (cached on demand)"),
                    None,
                ));
            }
            Ok(SourceUri::Gcs { bucket, object, .. }) => {
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Ok,
                    format!("GCS artifact `gcs://{bucket}/{object}`"),
                    None,
                ));
            }
            Ok(SourceUri::Azure {
                account,
                container,
                blob,
                ..
            }) => {
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Ok,
                    format!("Azure artifact `az://{account}/{container}/{blob}`"),
                    None,
                ));
            }
            Ok(SourceUri::Http { url, .. }) => {
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Ok,
                    format!("HTTP artifact `{url}`"),
                    None,
                ));
            }
            Err(err) => {
                checks.push(DoctorCheck::new(
                    "Model Cache",
                    check_name,
                    CheckStatus::Fail,
                    format!("invalid source URI '{}': {err}", spec.source),
                    Some(format!(
                        "Fix [models.{}].source in {manifest_source} (use `file://`, `registry:`, `hf:`, `gcs://`, `az://`, or `https://`).",
                        model_id.as_str()
                    )),
                ));
            }
        }
    }
}
