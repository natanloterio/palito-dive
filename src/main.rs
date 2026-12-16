use clap::{Parser, Subcommand};
use palito::manager::{HardwareProbe, Manifest, ModelManager, ResolvedManifest, RoleId, Target};
use palito_dive::agent::{DiveSession, DiveSessionConfig, UnifiedSingleModelAgent};
use palito_dive::doctor::run_doctor;
use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
use palito_dive::os::{OsAdapter, PlatformAdapterFactory};
use palito_dive::voice::{VoiceConfig, VoiceController, VoiceTurnEvent};
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

#[derive(Debug, Parser)]
#[command(
    name = "palito-dive",
    version,
    about = "Local text- and voice-driven desktop automation agent powered by Palito"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Path to a palito.toml model manifest (uses embedded default if omitted).
    #[arg(long, value_name = "PATH")]
    manifest: Option<PathBuf>,

    /// Explicit hardware profile name to resolve from the manifest.
    #[arg(long, value_name = "NAME")]
    profile: Option<String>,

    /// Opt-in directory for local JSONL trajectory recording (writes trajectory.jsonl).
    #[arg(long, value_name = "DIR")]
    record: Option<PathBuf>,

    /// Natural-language desktop instruction to execute.
    #[arg(long, value_name = "TEXT")]
    instruction: Option<String>,

    /// Maximum Planner + Grounder iterations before stopping.
    #[arg(long, default_value_t = 32)]
    max_steps: usize,

    /// Enable local voice pipeline (CPU VAD, STT transcription, barge-in, and optional TTS).
    #[arg(long, default_value_t = false)]
    voice: bool,

    /// Start with microphone muted when --voice is enabled.
    #[arg(long, default_value_t = false)]
    mic_muted: bool,

    /// Print the startup banner (active OsAdapter, ModelManager roles, Kill Switch info) and exit without connecting to live desktop portals or running an instruction.
    #[arg(long, default_value_t = false)]
    live_demo_dry_run: bool,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run environment, GPU/VRAM, audio, and model cache diagnostics.
    Doctor {
        /// Path to a palito.toml model manifest (uses embedded default if omitted).
        #[arg(long, value_name = "PATH")]
        manifest: Option<PathBuf>,

        /// Explicit hardware profile name to resolve from the manifest.
        #[arg(long, value_name = "NAME")]
        profile: Option<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Some(Commands::Doctor { manifest, profile }) = cli.command {
        let manifest_path = manifest.or(cli.manifest);
        let profile_name = profile.or(cli.profile);
        let report = run_doctor(manifest_path.as_deref(), profile_name.as_deref());
        print!("{}", report.format_checklist());
        return if report.has_failures() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        };
    }

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("palito-dive error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let manifest = match &cli.manifest {
        Some(path) => {
            let content = fs::read_to_string(path)?;
            Manifest::from_toml_str(&content)?
        }
        None => Manifest::embedded_default(),
    };

    let device = manifest.runtime.device.unwrap_or(0);
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
    let resolved = manifest.resolve_profile(&hw, cli.profile.as_deref())?;

    if cli.live_demo_dry_run {
        let detected = match PlatformAdapterFactory::detect() {
            Ok(kind) => format!("{kind:?}"),
            Err(err) => format!("unavailable ({err})"),
        };
        let adapter_desc = format!(
            "dry-run (detected platform: {detected}, wayland_feature={}, mic_feature={})",
            cfg!(feature = "wayland"),
            cfg!(feature = "mic")
        );
        print_startup_banner(&adapter_desc, &resolved, cli.voice, cli.mic_muted);
        println!("palito-dive: --live-demo-dry-run complete (no live portal or inference invoked).");
        return Ok(());
    }

    let manager = ModelManager::from_manifest(resolved.clone())?;
    let agent = Arc::new(UnifiedSingleModelAgent::new(Arc::clone(&manager)));

    let (os, adapter_desc) = connect_wayland_adapter(WaylandSessionConfig::default())?;
    print_startup_banner(&adapter_desc, &resolved, cli.voice, cli.mic_muted);

    let session = Arc::new(DiveSession::new(
        os,
        agent.clone(),
        agent,
        DiveSessionConfig {
            max_steps: cli.max_steps,
            record_dir: cli.record,
        },
    ));

    if cli.voice {
        let stt = manager.stt(Target::Role(RoleId::from("stt")))?;
        let tts = manager.tts(Target::Role(RoleId::from("tts"))).ok();
        let mut voice =
            VoiceController::new(Arc::clone(&session), stt, tts, VoiceConfig::default());
        if cli.mic_muted {
            voice.set_mic_muted(true);
        }

        if let Some(instruction) = cli.instruction.filter(|s| !s.trim().is_empty()) {
            let report = session.run_instruction(&instruction)?;
            println!(
                "palito-dive finished: {:?} ({} steps executed)",
                report.stop_reason, report.steps_executed
            );
            if let Some(path) = report.trajectory_path {
                println!("trajectory written to: {}", path.display());
            }
            if voice.speaker().is_available() {
                let summary = format!("Finished with {:?}", report.stop_reason);
                let _ = voice.speak_confirmation(&summary, |_frame| {});
            }
            return Ok(());
        }

        return run_voice_loop(voice, Arc::clone(&session));
    }

    let instruction = match cli.instruction {
        Some(text) if !text.trim().is_empty() => text,
        _ => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            let trimmed = buf.trim().to_string();
            if trimmed.is_empty() {
                return Err(
                    "no instruction provided (pass --instruction <text> or pipe via stdin)".into(),
                );
            }
            trimmed
        }
    };

    let report = session.run_instruction(&instruction)?;
    println!(
        "palito-dive finished: {:?} ({} steps executed)",
        report.stop_reason, report.steps_executed
    );
    if let Some(path) = report.trajectory_path {
        println!("trajectory written to: {}", path.display());
    }
    Ok(())
}

fn print_startup_banner(
    adapter_desc: &str,
    resolved: &ResolvedManifest,
    voice_enabled: bool,
    mic_muted: bool,
) {
    let profile_name = resolved.profile.as_deref().unwrap_or("default");
    println!("============================================================");
    println!(" palito-dive — Local Desktop Automation Agent");
    println!("============================================================");
    println!(" OsAdapter   : {adapter_desc}");
    println!(" Profile     : {profile_name}");
    println!(" Model Roles :");
    if resolved.roles.is_empty() {
        println!("   (none configured)");
    } else {
        for (role, model_id) in &resolved.roles {
            if let Some(spec) = resolved.models.get(model_id) {
                println!(
                    "   - {:<10} -> {} (kind={:?}, residency={:?})",
                    role.as_str(),
                    model_id.as_str(),
                    spec.kind,
                    spec.residency
                );
            } else {
                println!("   - {:<10} -> {}", role.as_str(), model_id.as_str());
            }
        }
    }
    let voice_mode = if !voice_enabled {
        "disabled (text instruction mode)"
    } else if cfg!(feature = "mic") {
        if mic_muted {
            "live cpal microphone (starts MUTED)"
        } else {
            "live cpal microphone (16 kHz mono VAD + barge-in)"
        }
    } else if mic_muted {
        "stdin 16 kHz f32le PCM (starts MUTED; rebuild with --features mic for live mic)"
    } else {
        "stdin 16 kHz f32le PCM (rebuild with --features mic or --features live for live mic)"
    };
    println!(" Voice Mode  : {voice_mode}");
    println!(" Kill Switch : Click the Floating Island 'Kill Switch' button or press Ctrl+C");
    println!("               to immediately abort active inference and flush pending OS input.");
    println!("============================================================");
}

#[cfg(feature = "mic")]
fn run_voice_loop(
    voice: VoiceController,
    session: Arc<DiveSession>,
) -> Result<(), Box<dyn std::error::Error>> {
    use palito::manager::CancelFlag;
    use palito_dive::voice::start_mic_capture;
    use std::sync::Mutex;

    let speaker = voice.speaker();
    let kill_switch = session.os().kill_switch_flag();
    let cancel = CancelFlag::new();
    let controller = Arc::new(Mutex::new(voice));

    let handle = start_mic_capture(
        Arc::clone(&controller),
        cancel,
        kill_switch,
        move |event| match event {
            VoiceTurnEvent::SpeechStarted { barged_in: true } => {
                println!("[palito-dive] voice barge-in detected; preempted active turn/TTS.");
            }
            VoiceTurnEvent::TurnCompleted { transcript, report } => {
                println!(
                    "palito-dive voice turn '{}': {:?} ({} steps executed)",
                    transcript.text, report.stop_reason, report.steps_executed
                );
                if speaker.is_available() {
                    let tts_speaker = speaker.clone();
                    let summary = format!("Done: {}", transcript.text);
                    std::thread::spawn(move || {
                        let _ = tts_speaker.speak(&summary, |_frame| {});
                    });
                }
            }
            _ => {}
        },
    )?;

    println!(
        "[palito-dive] listening on microphone '{}' ({} Hz, {} ch -> 16 kHz mono)...",
        handle.device_name(),
        handle.input_sample_rate(),
        handle.input_channels()
    );
    handle.wait()?;
    Ok(())
}

#[cfg(not(feature = "mic"))]
fn run_voice_loop(
    mut voice: VoiceController,
    _session: Arc<DiveSession>,
) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!(
        "[palito-dive] info: compiled without `--features mic`; reading 16 kHz mono f32le PCM from stdin (rebuild with `--features live` for live microphone capture)."
    );
    // Stream 20 ms mono f32 LE PCM frames (320 samples @ 16 kHz) from stdin until EOF.
    let mut stdin = io::stdin().lock();
    let mut raw_buf = [0u8; 320 * 4];
    loop {
        match stdin.read_exact(&mut raw_buf) {
            Ok(()) => {
                let frame: Vec<f32> = raw_buf
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                if let VoiceTurnEvent::TurnCompleted { transcript, report } =
                    voice.process_pcm_frame(&frame)?
                {
                    println!(
                        "palito-dive voice turn '{}': {:?} ({} steps executed)",
                        transcript.text, report.stop_reason, report.steps_executed
                    );
                    if voice.speaker().is_available() {
                        let summary = format!("Done: {}", transcript.text);
                        let _ = voice.speak_confirmation(&summary, |_frame| {});
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<(Arc<dyn OsAdapter>, String), Box<dyn std::error::Error>> {
    use palito_dive::os::{OsError, PlatformKind};

    match PlatformAdapterFactory::detect() {
        Ok(PlatformKind::Wayland) => {}
        Ok(other) => {
            return Err(format!(
                "Wayland session not detected (active platform: {other:?}); run inside a Wayland compositor or pass --live-demo-dry-run"
            )
            .into());
        }
        Err(err) => {
            return Err(format!(
                "Wayland session not detected ({err}); ensure WAYLAND_DISPLAY is set or pass --live-demo-dry-run"
            )
            .into());
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let adapter = rt.block_on(WaylandAdapter::connect(config)).map_err(|err| match err {
        OsError::PermissionDenied(msg) => format!(
            "xdg-desktop-portal ScreenCast/RemoteDesktop permission denied ({msg}); approve the portal dialog to grant desktop capture and libei input access"
        ),
        other => format!("failed to connect WaylandAdapter via xdg-desktop-portal: {other}"),
    })?;
    let region = adapter.active_region();
    let desc = format!(
        "WaylandAdapter (xdg-desktop-portal + PipeWire + libei, region={}x{} @ scale {:.2})",
        region.width as u32, region.height as u32, region.scale
    );
    Ok((Arc::new(adapter), desc))
}

#[cfg(not(all(feature = "wayland", target_os = "linux")))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<(Arc<dyn OsAdapter>, String), Box<dyn std::error::Error>> {
    let adapter = WaylandAdapter::connect(config).map_err(|err| {
        format!(
            "{err} — rebuild with `cargo run --release --features live -- --voice --manifest palito.toml` on Linux Wayland, or pass `--live-demo-dry-run` to inspect configuration headlessly"
        )
    })?;
    Ok((Arc::new(adapter), "WaylandAdapter".to_string()))
}
