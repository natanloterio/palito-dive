use clap::Parser;
use palito::manager::{HardwareProbe, Manifest, ModelManager, RoleId, Target};
use palito_dive::agent::{DiveSession, DiveSessionConfig, UnifiedSingleModelAgent};
use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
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
}

fn main() -> ExitCode {
    let cli = Cli::parse();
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
    let manager = ModelManager::from_manifest(resolved)?;

    let agent = Arc::new(UnifiedSingleModelAgent::new(Arc::clone(&manager)));

    let os = connect_wayland_adapter(WaylandSessionConfig::default())?;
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
        let mut voice = VoiceController::new(Arc::clone(&session), stt, tts, VoiceConfig::default());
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
        return Ok(());
    }

    let instruction = match cli.instruction {
        Some(text) if !text.trim().is_empty() => text,
        _ => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            let trimmed = buf.trim().to_string();
            if trimmed.is_empty() {
                return Err("no instruction provided (pass --instruction <text> or pipe via stdin)".into());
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

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<Arc<dyn palito_dive::os::OsAdapter>, Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let adapter = rt.block_on(WaylandAdapter::connect(config))?;
    Ok(Arc::new(adapter))
}

#[cfg(not(all(feature = "wayland", target_os = "linux")))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<Arc<dyn palito_dive::os::OsAdapter>, Box<dyn std::error::Error>> {
    let adapter = WaylandAdapter::connect(config)?;
    Ok(Arc::new(adapter))
}
