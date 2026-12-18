use clap::{Parser, Subcommand};
use palito::manager::{
    CancelFlag, HardwareProbe, Manifest, ModelManager, ResolvedManifest, RoleId, Target,
};
use palito_dive::agent::{
    ActionSpeed, DiveSession, DiveSessionConfig, Grounder, SessionStopReason,
    UnifiedSingleModelAgent, apply_default_dive_kv_caps,
};
use palito_dive::doctor::run_doctor;
use palito_dive::jepa::{JepaDecisionGrounder, SafetensorsVJepa2Encoder, VJepa2Config};
use palito_dive::os::bridge::BridgeControlEvent;
use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
use palito_dive::os::{BridgeOsAdapter, OsAdapter, PlatformAdapterFactory};
use palito_dive::ui::IslandSharedState;
use palito_dive::voice::{VoiceConfig, VoiceController, VoiceTurnEvent};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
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

    /// Disable the always-on-top Floating Island GUI window (useful for headless/CI runs).
    #[arg(long, default_value_t = false)]
    no_gui: bool,

    /// Connect to a TCP + /dev/shm evaluation bridge (HOST:PORT) instead of live desktop portals.
    #[arg(long, value_name = "ADDR")]
    eval_bridge: Option<String>,

    /// Print the startup banner (active OsAdapter, ModelManager roles, Kill Switch info) and exit without connecting to live desktop portals or running an instruction.
    #[arg(long, default_value_t = false)]
    live_demo_dry_run: bool,

    /// Path to a trained V-JEPA 2 DecisionHead .safetensors file for sub-10ms non-autoregressive click grounding.
    #[arg(long, value_name = "PATH")]
    vjepa_head: Option<PathBuf>,

    /// Optional path to a separate V-JEPA 2 backbone .safetensors file (required only if --vjepa-head does not bundle encoder patch projection weights).
    #[arg(long, value_name = "PATH")]
    vjepa_encoder: Option<PathBuf>,

    /// Opt-in path to a trained V-JEPA 2 DecisionHead .safetensors file for bounded local 256x256 click refinement around the VLM's coarse target.
    #[arg(long, value_name = "PATH")]
    vjepa_refine: Option<PathBuf>,

    /// Persistent custom instructions appended to every Planner prompt.
    #[arg(long, value_name = "TEXT")]
    custom_instructions: Option<String>,

    /// Action execution pacing speed (deliberate=400ms, balanced=150ms, fast=40ms).
    #[arg(long, value_enum, default_value_t = ActionSpeed::Balanced)]
    action_speed: ActionSpeed,

    /// Emit detailed per-step agent reasoning, grounding, and OS action logs.
    #[arg(long)]
    pub debug: bool,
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

fn load_vjepa_grounder(
    vjepa_head: Option<&Path>,
    vjepa_encoder: Option<&Path>,
) -> Result<Option<(Arc<dyn Grounder>, String)>, Box<dyn std::error::Error>> {
    load_vjepa_grounder_with_flag("--vjepa-head", vjepa_head, vjepa_encoder)
}

fn load_vjepa_grounder_with_flag(
    flag_name: &str,
    vjepa_head: Option<&Path>,
    vjepa_encoder: Option<&Path>,
) -> Result<Option<(Arc<dyn Grounder>, String)>, Box<dyn std::error::Error>> {
    let Some(head_path) = vjepa_head else {
        if let Some(enc_path) = vjepa_encoder {
            return Err(format!(
                "--vjepa-encoder '{}' requires {flag_name} <PATH>",
                enc_path.display()
            )
            .into());
        }
        return Ok(None);
    };

    if !head_path.is_file() {
        return Err(format!(
            "{flag_name} file not found or not a regular file: '{}'",
            head_path.display()
        )
        .into());
    }

    let (encoder, desc) = if let Some(enc_path) = vjepa_encoder {
        if !enc_path.is_file() {
            return Err(format!(
                "--vjepa-encoder file not found or not a regular file: '{}'",
                enc_path.display()
            )
            .into());
        }
        let enc = SafetensorsVJepa2Encoder::from_safetensors(enc_path, VJepa2Config::default())
            .map_err(|e| format!("failed to load --vjepa-encoder '{}': {e}", enc_path.display()))?
            .with_decision_head(head_path)
            .map_err(|e| format!("failed to load {flag_name} '{}': {e}", head_path.display()))?;
        (
            enc,
            format!(
                "V-JEPA 2 DecisionHead (encoder={}, head={}, soft-argmax)",
                enc_path.display(),
                head_path.display()
            ),
        )
    } else {
        let enc =
            SafetensorsVJepa2Encoder::from_bundled_safetensors(head_path, VJepa2Config::default())
                .map_err(|e| {
                    format!(
                        "failed to load bundled {flag_name} '{}': {e}",
                        head_path.display()
                    )
                })?;
        (
            enc,
            format!(
                "V-JEPA 2 DecisionHead (bundled={}, soft-argmax)",
                head_path.display()
            ),
        )
    };

    Ok(Some((Arc::new(JepaDecisionGrounder::new(encoder)), desc)))
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let explicit_vjepa_grounder = load_vjepa_grounder(
        cli.vjepa_head.as_deref(),
        cli.vjepa_encoder.as_deref(),
    )?;
    let vjepa_refiner = match cli.vjepa_refine.as_deref() {
        Some(path) => {
            if explicit_vjepa_grounder.is_some() {
                return Err(
                    "--vjepa-refine cannot be combined with standalone --vjepa-head".into(),
                );
            }
            load_vjepa_grounder_with_flag("--vjepa-refine", Some(path), None)?
                .map(|(g, _)| (g, path.to_path_buf()))
        }
        None => None,
    };

    let manifest = match &cli.manifest {
        Some(path) => {
            let content = fs::read_to_string(path)?;
            Manifest::from_toml_str(&content)?
        }
        None => Manifest::embedded_default(),
    };

    let device = manifest.runtime.device.unwrap_or(0);
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
    let mut resolved = manifest.resolve_profile(&hw, cli.profile.as_deref())?;
    apply_default_dive_kv_caps(&mut resolved);
    let grounder_is_uitars = resolved
        .roles
        .get(&RoleId::from("grounder"))
        .map(|m| {
            let s = m.as_str().to_ascii_lowercase();
            s.contains("uitars") || s.contains("ui-tars")
        })
        .unwrap_or(false);

    let grounder_banner_owned = if let Some((_, desc)) = &explicit_vjepa_grounder {
        Some(desc.clone())
    } else if let Some((_, path)) = &vjepa_refiner {
        Some(format!(
            "Hybrid VLM (1344x756) + V-JEPA 2 DecisionHead (<1ms 256x256 refine: {})",
            path.display()
        ))
    } else if grounder_is_uitars {
        Some("UI-TARS VLM (1344x756 pixel-exact single-pass)".to_string())
    } else {
        None
    };
    let grounder_desc = grounder_banner_owned.as_deref();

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
        print_startup_banner(
            &adapter_desc,
            &resolved,
            cli.voice,
            cli.mic_muted,
            grounder_desc,
        );
        println!(
            "[{}] [palito-dive] config: action_speed={}, custom_instructions={}",
            palito_dive::log_ts(),
            cli.action_speed.as_str(),
            cli.custom_instructions
                .as_ref()
                .is_some_and(|s| !s.trim().is_empty())
        );
        println!("palito-dive: --live-demo-dry-run complete (no live portal or inference invoked).");
        return Ok(());
    }

    let tts_configured = resolved.roles.contains_key(&RoleId::from("tts"));
    let manager = ModelManager::from_manifest(resolved.clone())?;
    let agent = Arc::new(
        UnifiedSingleModelAgent::new(Arc::clone(&manager))
            .with_custom_instructions(cli.custom_instructions.clone())
            .with_debug(cli.debug),
    );

    let (os, bridge_adapter, adapter_desc): (
        Arc<dyn OsAdapter>,
        Option<Arc<BridgeOsAdapter>>,
        String,
    ) = match cli.eval_bridge.as_deref() {
        Some(addr) => {
            let bridge = Arc::new(BridgeOsAdapter::connect(addr)?);
            let os_arc: Arc<dyn OsAdapter> = bridge.clone();
            (os_arc, Some(bridge), format!("eval-bridge ({addr})"))
        }
        None => {
            let (os_arc, desc) = connect_wayland_adapter(WaylandSessionConfig::default())?;
            (os_arc, None, desc)
        }
    };
    print_startup_banner(
        &adapter_desc,
        &resolved,
        cli.voice,
        cli.mic_muted,
        grounder_desc,
    );
    println!(
        "[{}] [palito-dive] config: action_speed={}, custom_instructions={}",
        palito_dive::log_ts(),
        cli.action_speed.as_str(),
        cli.custom_instructions
            .as_ref()
            .is_some_and(|s| !s.trim().is_empty())
    );

    let (grounder, use_two_pass_crop): (Arc<dyn Grounder>, bool) = match explicit_vjepa_grounder {
        Some((jepa_grounder, _)) => (jepa_grounder, false),
        None => (
            agent.clone(),
            vjepa_refiner.is_none() && !grounder_is_uitars,
        ),
    };

    let mut session = DiveSession::new(
        os,
        agent,
        grounder,
        DiveSessionConfig {
            max_steps: cli.max_steps,
            record_dir: cli.record,
        },
    )
    .with_post_action_settle(cli.action_speed.settle_duration())
    .with_debug(cli.debug);
    if let Some((refiner, _)) = vjepa_refiner {
        session = session.with_vjepa_refiner(refiner, 256, 10);
    } else if use_two_pass_crop {
        session = session.with_two_pass_crop(512);
    }
    let session = Arc::new(session);

    let cli_instruction = cli.instruction.filter(|s| !s.trim().is_empty());

    let interactive_mode = cli_instruction.is_none()
        && ((cfg!(feature = "gui") && !cli.no_gui) || cli.voice || cli.eval_bridge.is_some());
    if interactive_mode {
        return run_interactive_session(
            manager,
            session,
            bridge_adapter,
            cli.voice,
            cli.mic_muted,
            tts_configured,
            cli.no_gui || !cfg!(feature = "gui"),
        );
    }

    let instruction = if cli.voice {
        cli_instruction
    } else {
        match cli_instruction {
            Some(text) => Some(text),
            None => {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                let trimmed = buf.trim().to_string();
                if trimmed.is_empty() {
                    return Err(
                        "no instruction provided (pass --instruction <text> or pipe via stdin)"
                            .into(),
                    );
                }
                Some(trimmed)
            }
        }
    };

    let island = IslandSharedState::new(CancelFlag::new())
        .with_kill_switch(session.os().kill_switch_flag());
    island.set_mic_muted(cli.mic_muted);
    island.set_recording_screen(true);
    island.set_mic_active(cli.voice && !cli.mic_muted);
    island.set_busy(true);
    island.set_status(if cli.voice {
        "Listening..."
    } else {
        "Running..."
    });

    let voice_enabled = cli.voice;
    let mic_muted = cli.mic_muted;
    let _no_gui = cli.no_gui;

    #[cfg(feature = "gui")]
    if !_no_gui {
        let worker_island = island.clone();
        let worker = std::thread::Builder::new()
            .name("palito-dive-agent".to_string())
            .spawn(move || {
                let res = execute_agent_work(
                    manager,
                    session,
                    voice_enabled,
                    mic_muted,
                    tts_configured,
                    instruction,
                    worker_island.clone(),
                );
                worker_island.set_busy(false);
                worker_island.request_close();
                res
            })?;

        let ui_res = palito_dive::ui::run_floating_island_window(island.clone());
        if !island.should_close() {
            island.trigger_kill_switch();
        }
        let worker_res = worker
            .join()
            .map_err(|_| "palito-dive agent thread panicked".to_string())?;
        ui_res?;
        worker_res?;
        return Ok(());
    }

    execute_agent_work(
        manager,
        session,
        voice_enabled,
        mic_muted,
        tts_configured,
        instruction,
        island,
    )?;
    Ok(())
}

fn spoken_confirmation_for_stop_reason(reason: SessionStopReason) -> &'static str {
    match reason {
        SessionStopReason::Completed => "Done.",
        SessionStopReason::SafeguardPaused => "Paused for review.",
        SessionStopReason::Cancelled
        | SessionStopReason::MaxStepsReached
        | SessionStopReason::StuckDetected => "Stopped.",
    }
}

fn run_headless_interactive_wait(
    island: &IslandSharedState,
    kill_switch: &palito_dive::os::KillSwitchFlag,
) {
    println!(
        "[{}] [palito-dive] Headless interactive mode ready (close stdin or trigger kill switch to exit).",
        palito_dive::log_ts()
    );
    let eof_island = island.clone();
    let _ = std::thread::Builder::new()
        .name("palito-dive-stdin-eof".to_string())
        .spawn(move || {
            let mut stdin = io::stdin();
            let mut buf = [0u8; 1];
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => {
                        eof_island.request_close();
                        break;
                    }
                    Ok(_) => {}
                }
            }
        });

    while !island.should_close() && !kill_switch.is_cancelled() {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

fn run_interactive_session(
    manager: Arc<ModelManager>,
    session: Arc<DiveSession>,
    bridge_adapter: Option<Arc<BridgeOsAdapter>>,
    voice_enabled: bool,
    mic_muted: bool,
    tts_configured: bool,
    no_gui: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let kill_switch = session.os().kill_switch_flag();
    let island = IslandSharedState::new(CancelFlag::new()).with_kill_switch(kill_switch.clone());
    island.set_mic_muted(mic_muted);
    island.set_recording_screen(false);
    island.set_mic_active(false);
    island.set_busy(false);
    if voice_enabled && cfg!(feature = "mic") {
        island.set_status("Loading models...");
        island.set_download_progress("voice", 10.0, "Initializing...");
    } else {
        island.set_status("Ready");
    }

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    island.attach_command_sender(tx);

    let bridge_poll_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let bridge_poller = if let Some(bridge) = bridge_adapter {
        let poll_island = island.clone();
        let poll_kill = kill_switch.clone();
        let stop_flag = Arc::clone(&bridge_poll_stop);
        Some(
            std::thread::Builder::new()
                .name("palito-dive-bridge-events".to_string())
                .spawn(move || {
                    while !stop_flag.load(std::sync::atomic::Ordering::Acquire)
                        && !poll_island.should_close()
                        && !poll_kill.is_cancelled()
                    {
                        match bridge.poll_control_events() {
                            Ok(events) => {
                                for event in events {
                                    match event {
                                        BridgeControlEvent::SetMicMuted { muted } => {
                                            poll_island.set_mic_muted(muted);
                                            println!(
                                                "[{}] [palito-dive] mic mute changed: muted={muted}",
                                                palito_dive::log_ts()
                                            );
                                        }
                                        BridgeControlEvent::SubmitText { text } => {
                                            println!(
                                                "[{}] [palito-dive] text command submitted: '{text}'",
                                                palito_dive::log_ts()
                                            );
                                            poll_island.submit_command(text);
                                        }
                                        BridgeControlEvent::DoubleEscape => {
                                            println!(
                                                "[{}] [palito-dive] task stopped via double-Escape",
                                                palito_dive::log_ts()
                                            );
                                            poll_island.cancel_flag().cancel();
                                        }
                                        BridgeControlEvent::HumanActivity { .. } => {}
                                    }
                                }
                            }
                            Err(err) => {
                                if !stop_flag.load(std::sync::atomic::Ordering::Acquire)
                                    && !poll_island.should_close()
                                    && !poll_kill.is_cancelled()
                                {
                                    eprintln!(
                                        "[{}] [palito-dive] warning: bridge control event poller exited with error: {err}",
                                        palito_dive::log_ts()
                                    );
                                }
                                break;
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                })?,
        )
    } else {
        None
    };

    #[cfg(not(feature = "mic"))]
    {
        let _ = tts_configured;
        if voice_enabled {
            eprintln!(
                "[palito-dive] warning: --voice in Floating Island mode requires `--features mic` (or `--features live`)."
            );
        }
    }

    #[cfg(feature = "mic")]
    let mic_cancel = CancelFlag::new();
    #[cfg(feature = "mic")]
    let worker_mic_cancel = mic_cancel.clone();

    let worker_island = island.clone();
    let worker = std::thread::Builder::new()
        .name("palito-dive-interactive".to_string())
        .spawn(move || {
            #[cfg(feature = "mic")]
            let tts = if voice_enabled && tts_configured {
                worker_island.set_status("Loading models...");
                worker_island.set_download_progress("tts", 25.0, "Loading TTS...");
                match manager.tts(Target::Role(RoleId::from("tts"))) {
                    Ok(client) => Some(client),
                    Err(err) => {
                        eprintln!("[palito-dive] warning: failed to load TTS role 'tts': {err}");
                        None
                    }
                }
            } else {
                None
            };

            #[cfg(feature = "mic")]
            let tts_playing = Arc::new(std::sync::atomic::AtomicBool::new(false));
            #[cfg(feature = "mic")]
            let tts_playing_mic = Arc::clone(&tts_playing);
            let mut planner_loaded = false;

            #[cfg(feature = "mic")]
            let live_mic = if voice_enabled {
                use palito::audio::{VadConfig, VadDetector, VadEvent};
                use palito_dive::os::KillSwitchFlag;
                use palito_dive::voice::{compute_adaptive_vad_threshold, start_mic_capture_frames};
                use std::collections::VecDeque;
                use std::sync::atomic::Ordering;

                worker_island.set_status("Loading models...");
                worker_island.set_download_progress("stt", 50.0, "Loading STT...");
                let stt_client = match manager.stt(Target::Role(RoleId::from("stt"))) {
                    Ok(client) => {
                        let warmup_pcm =
                            palito_dive::voice::prepare_whisper_pcm(&[0.0f32; 16_000]);
                        let _ = client.transcribe(&warmup_pcm, CancelFlag::new());
                        Some(client)
                    }
                    Err(err) => {
                        eprintln!("[palito-dive] warning: failed to load STT role 'stt': {err}");
                        None
                    }
                };
                worker_island.set_download_progress("planner", 75.0, "Loading Planner...");
                if manager.llm(Target::Role(RoleId::from("planner"))).is_ok() {
                    planner_loaded = true;
                }
                worker_island.set_download_progress("grounder", 90.0, "Loading Grounder...");
                let _ = manager.llm(Target::Role(RoleId::from("grounder")));
                let default_vad_cfg = VadConfig::default();
                let pre_roll_cap = default_vad_cfg.min_speech_frames.saturating_sub(1);
                let mut vad: Option<VadDetector> = None;
                let mut warmup_frames: usize = 0;
                let mut calib_rms_sum: f32 = 0.0;
                let mut calib_frames: usize = 0;
                let mut tts_reverb_cooldown: usize = 0;
                const WARMUP_SKIP_FRAMES: usize = 65; // ~1.3s USB/analog ADC wakeup capacitor settling
                const CALIB_TARGET_FRAMES: usize = 20; // ~0.4s steady-state noise floor calibration
                const TTS_REVERB_TAIL_FRAMES: usize = 15; // ~0.3s speaker reverb guard after TTS finishes
                const MAX_UTTERANCE_SAMPLES: usize = 16_000 * 6; // 6s safety cap
                let mut pre_roll: VecDeque<Vec<f32>> = VecDeque::with_capacity(pre_roll_cap);
                let mut utterance_pcm: Vec<f32> = Vec::new();
                let voice_island = worker_island.clone();

                let mic_result = start_mic_capture_frames(
                    worker_mic_cancel.clone(),
                    KillSwitchFlag::new(),
                    Some(worker_island.mic_muted_atomic()),
                    Some(worker_island.mic_level_atomic()),
                    move |frame| {
                        // Allow ALSA/PipeWire/USB ADC wakeup transient to settle, then calibrate ambient noise floor.
                        if vad.is_none() {
                            if warmup_frames < WARMUP_SKIP_FRAMES {
                                warmup_frames += 1;
                                return;
                            }
                            let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
                            let rms = if frame.is_empty() {
                                0.0
                            } else {
                                (sum_sq / frame.len() as f32).sqrt()
                            };
                            calib_rms_sum += rms;
                            calib_frames += 1;
                            if calib_frames >= CALIB_TARGET_FRAMES {
                                let ambient_rms = calib_rms_sum / calib_frames as f32;
                                let mut cfg = VadConfig::default();
                                cfg.energy_threshold = compute_adaptive_vad_threshold(ambient_rms);
                                cfg.hangover_frames = 20; // ~400 ms pause tolerance between words
                                println!(
                                    "[{}] [palito-dive] mic noise floor calibrated: ambient_rms={ambient_rms:.4}, vad_threshold={:.4}",
                                    palito_dive::log_ts(),
                                    cfg.energy_threshold
                                );
                                vad = Some(VadDetector::new(cfg));
                            }
                            return;
                        }

                        // Half-duplex speaker echo guard: ignore open-air speaker output while TTS
                        // plays its short confirmation ("Done." / "Stopped.") plus room reverb tail.
                        if tts_playing_mic.load(Ordering::Acquire) {
                            tts_reverb_cooldown = TTS_REVERB_TAIL_FRAMES;
                            if let Some(v) = vad.as_mut() {
                                v.reset();
                            }
                            pre_roll.clear();
                            utterance_pcm.clear();
                            return;
                        }
                        if tts_reverb_cooldown > 0 {
                            tts_reverb_cooldown -= 1;
                            return;
                        }

                        let event = vad.as_mut().unwrap().process_frame(&frame);
                        let force_flush = matches!(event, VadEvent::SpeechContinue)
                            && utterance_pcm.len() >= MAX_UTTERANCE_SAMPLES;

                        match if force_flush {
                            VadEvent::SpeechEnd
                        } else {
                            event
                        } {
                            VadEvent::Silence => {
                                if pre_roll_cap > 0 {
                                    if pre_roll.len() == pre_roll_cap {
                                        pre_roll.pop_front();
                                    }
                                    pre_roll.push_back(frame);
                                }
                            }
                            VadEvent::SpeechStart => {
                                println!("[{}] [palito-dive] VAD: speech started", palito_dive::log_ts());
                                if stt_client.is_some() {
                                    utterance_pcm.clear();
                                    for pre in pre_roll.drain(..) {
                                        utterance_pcm.extend_from_slice(&pre);
                                    }
                                    utterance_pcm.extend_from_slice(&frame);
                                    if !voice_island.is_busy() {
                                        voice_island.set_status("Hearing speech...");
                                    }
                                } else if !voice_island.is_busy() {
                                    voice_island.set_status(
                                        "Voice detected (configure stt role to transcribe)",
                                    );
                                }
                            }
                            VadEvent::SpeechContinue => {
                                if stt_client.is_some() {
                                    utterance_pcm.extend_from_slice(&frame);
                                }
                            }
                            VadEvent::SpeechEnd => {
                                if let Some(stt) = &stt_client {
                                    utterance_pcm.extend_from_slice(&frame);
                                    let pcm = std::mem::take(&mut utterance_pcm);
                                    // Ignore sub-0.6s clicks/breaths that trigger Whisper hallucinations.
                                    if pcm.len() < 9_600 {
                                        if !voice_island.is_busy() {
                                            voice_island.set_status("Listening...");
                                        }
                                        return;
                                    }
                                    println!(
                                        "[{}] [palito-dive] VAD: speech ended ({:.2}s, {} samples)",
                                        palito_dive::log_ts(),
                                        pcm.len() as f32 / 16_000.0,
                                        pcm.len()
                                    );
                                    let whisper_pcm =
                                        palito_dive::voice::prepare_whisper_pcm(&pcm);
                                    let _stt_guard =
                                        voice_island.start_voice_transcription_guard();
                                    if !voice_island.is_busy() {
                                        voice_island.set_status("Transcribing...");
                                    }
                                    let t_stt = std::time::Instant::now();
                                    let stt_res = stt.transcribe(&whisper_pcm, CancelFlag::new());
                                    match stt_res {
                                        Ok(transcript) => {
                                            let stt_ms = t_stt.elapsed().as_secs_f64() * 1000.0;
                                            let text = transcript.text.trim().to_string();
                                            let alnum_len = text
                                                .chars()
                                                .filter(|c| c.is_alphanumeric())
                                                .count();
                                            println!(
                                                "[{}] [palito-dive] voice transcript ({stt_ms:.1}ms): '{text}'",
                                                palito_dive::log_ts()
                                            );
                                            if alnum_len >= 3 {
                                                voice_island.submit_command(text);
                                            } else if !voice_island.is_busy() {
                                                voice_island.set_status("Listening...");
                                            }
                                        }
                                        Err(err) => {
                                            eprintln!(
                                                "[{}] [palito-dive] STT transcription error: {err}",
                                                palito_dive::log_ts()
                                            );
                                            if !voice_island.is_busy() {
                                                voice_island.set_status("Listening...");
                                            }
                                        }
                                    }
                                    drop(_stt_guard);
                                } else if !voice_island.is_busy() {
                                    voice_island.set_status(
                                        "Voice detected (configure stt role to transcribe)",
                                    );
                                }
                            }
                        }
                    },
                );

                worker_island.clear_download_progress();
                match mic_result {
                    Ok(handle) => {
                        if !worker_island.is_mic_muted() {
                            worker_island.set_mic_active(true);
                            worker_island.set_status("Listening...");
                        } else {
                            worker_island.set_status("Ready (Mic muted)");
                        }
                        println!(
                            "[{}] [palito-dive] listening on microphone '{}' ({} Hz, {} ch -> 16 kHz mono)...",
                            palito_dive::log_ts(),
                            handle.device_name(),
                            handle.input_sample_rate(),
                            handle.input_channels()
                        );
                        Some(handle)
                    }
                    Err(err) => {
                        eprintln!(
                            "[{}] [palito-dive] warning: failed to start live microphone: {err}",
                            palito_dive::log_ts()
                        );
                        worker_island.set_status("Mic unavailable");
                        None
                    }
                }
            } else {
                None
            };

            #[cfg(feature = "mic")]
            let mut active_tts_cancel: Option<CancelFlag> = None;
            let mut pending_barge_in: Option<String> = None;

            while let Some(cmd) = pending_barge_in.take().or_else(|| rx.recv().ok()) {
                #[cfg(feature = "mic")]
                if let Some(prev_tts) = active_tts_cancel.take() {
                    prev_tts.cancel();
                }

                let cancel = worker_island.reset_cancel();
                worker_island.set_busy(true);
                worker_island.set_recording_screen(true);
                worker_island.set_step(0, "");

                if !planner_loaded {
                    worker_island.set_status("Loading models...");
                    worker_island.set_download_progress("planner", 50.0, "Loading model...");
                    if manager.llm(Target::Role(RoleId::from("planner"))).is_ok() {
                        planner_loaded = true;
                    }
                    worker_island.clear_download_progress();
                }

                worker_island.set_status("Running...");
                println!(
                    "[{}] [palito-dive] starting instruction: '{cmd}'",
                    palito_dive::log_ts()
                );
                let t_instr = std::time::Instant::now();

                let (spoken, cancelled) = match session.run_instruction_with_cancel(&cmd, cancel) {
                    Ok(report) => {
                        let instr_ms = t_instr.elapsed().as_secs_f64() * 1000.0;
                        let is_cancelled =
                            matches!(report.stop_reason, SessionStopReason::Cancelled);
                        worker_island
                            .set_step(report.steps_executed, format!("{:?}", report.stop_reason));
                        println!(
                            "[{}] palito-dive finished: {:?} ({} steps executed in {instr_ms:.1}ms)",
                            palito_dive::log_ts(),
                            report.stop_reason,
                            report.steps_executed
                        );
                        if let Some(path) = report.trajectory_path {
                            println!(
                                "[{}] trajectory written to: {}",
                                palito_dive::log_ts(),
                                path.display()
                            );
                        }
                        (
                            spoken_confirmation_for_stop_reason(report.stop_reason),
                            is_cancelled,
                        )
                    }
                    Err(err) => {
                        eprintln!(
                            "[{}] palito-dive error: {err}",
                            palito_dive::log_ts()
                        );
                        ("Stopped.", false)
                    }
                };

                // If a voice/text barge-in preempted this session, wait for any in-flight
                // Whisper STT pass to finish queueing the interrupting command, coalesce to the
                // latest queued instruction, and jump straight into it without speaking "Stopped.".
                if cancelled {
                    let wait_deadline =
                        std::time::Instant::now() + std::time::Duration::from_millis(3000);
                    loop {
                        while let Ok(newer) = rx.try_recv() {
                            pending_barge_in = Some(newer);
                        }
                        if pending_barge_in.is_some()
                            || !worker_island.is_voice_transcribing()
                            || std::time::Instant::now() >= wait_deadline
                        {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    while let Ok(newer) = rx.try_recv() {
                        pending_barge_in = Some(newer);
                    }
                    if let Some(ref next_instr) = pending_barge_in {
                        println!(
                            "[{}] [palito-dive] barge-in preempted previous task -> starting: '{next_instr}'",
                            palito_dive::log_ts()
                        );
                        continue;
                    }
                }

                let tts_cancel = worker_island.reset_cancel();
                worker_island.set_recording_screen(false);
                worker_island.set_busy(false);
                if voice_enabled && !worker_island.is_mic_muted() {
                    worker_island.set_mic_active(true);
                    worker_island.set_status("Listening...");
                } else {
                    worker_island.set_status("Ready");
                }

                #[cfg(feature = "mic")]
                if let Some(tts_client) = tts.clone() {
                    active_tts_cancel = Some(tts_cancel.clone());
                    let text = spoken.to_string();
                    let tts_flag = Arc::clone(&tts_playing);
                    tts_flag.store(true, std::sync::atomic::Ordering::Release);
                    std::thread::spawn(move || {
                        let t_tts = std::time::Instant::now();
                        let label = text.clone();
                        let request = palito::audio::TtsRequest {
                            text,
                            voice: None,
                            speed: 1.0,
                        };
                        let res =
                            palito_dive::voice::play_tts_stream(&tts_client, request, tts_cancel);
                        tts_flag.store(false, std::sync::atomic::Ordering::Release);
                        match res {
                            Ok(rep) => {
                                println!(
                                    "[{}] [palito-dive] TTS spoke {label:?} ({:.1}ms, aborted={})",
                                    palito_dive::log_ts(),
                                    t_tts.elapsed().as_secs_f64() * 1000.0,
                                    rep.aborted_by_barge_in
                                );
                            }
                            Err(err) => {
                                eprintln!(
                                    "[{}] [palito-dive] TTS playback error: {err}",
                                    palito_dive::log_ts()
                                );
                            }
                        }
                    });
                }
                #[cfg(not(feature = "mic"))]
                let _ = (spoken, tts_cancel);
            }

            #[cfg(feature = "mic")]
            {
                if let Some(prev_tts) = active_tts_cancel.take() {
                    prev_tts.cancel();
                }
                if let Some(handle) = live_mic {
                    worker_mic_cancel.cancel();
                    let _ = handle.stop();
                }
            }
        })?;

    #[cfg(feature = "gui")]
    let ui_res: Result<(), Box<dyn std::error::Error>> = if !no_gui {
        println!(
            "[{}] [palito-dive] Floating Island interactive mode ready. Type a command in the pill or click KILL SWITCH while idle to exit.",
            palito_dive::log_ts()
        );
        palito_dive::ui::run_floating_island_window(island.clone()).map_err(Into::into)
    } else {
        run_headless_interactive_wait(&island, &kill_switch);
        Ok(())
    };

    #[cfg(not(feature = "gui"))]
    let ui_res: Result<(), Box<dyn std::error::Error>> = {
        let _ = no_gui;
        run_headless_interactive_wait(&island, &kill_switch);
        Ok(())
    };

    #[cfg(feature = "mic")]
    mic_cancel.cancel();

    bridge_poll_stop.store(true, std::sync::atomic::Ordering::Release);
    if let Some(poller) = bridge_poller {
        let _ = poller.join();
    }

    // Close the command channel so the worker thread exits cleanly once idle.
    island.clear_command_sender();
    if island.is_busy() {
        island.trigger_kill_switch();
    }
    worker
        .join()
        .map_err(|_| "palito-dive interactive worker thread panicked".to_string())?;
    ui_res?;
    Ok(())
}

fn execute_agent_work(
    manager: Arc<ModelManager>,
    session: Arc<DiveSession>,
    voice_enabled: bool,
    mic_muted: bool,
    tts_configured: bool,
    instruction: Option<String>,
    island: IslandSharedState,
) -> Result<(), String> {
    if voice_enabled {
        let stt = manager
            .stt(Target::Role(RoleId::from("stt")))
            .map_err(|e| e.to_string())?;
        let tts = if tts_configured {
            match manager.tts(Target::Role(RoleId::from("tts"))) {
                Ok(client) => Some(client),
                Err(err) => {
                    eprintln!("[palito-dive] warning: failed to load TTS role 'tts': {err}");
                    None
                }
            }
        } else {
            None
        };
        let mut voice =
            VoiceController::new(Arc::clone(&session), stt, tts, VoiceConfig::default());
        if mic_muted {
            voice.set_mic_muted(true);
        }

        if let Some(instruction) = instruction {
            island.set_status("Executing instruction...");
            match session.run_instruction_with_cancel(&instruction, island.cancel_flag()) {
                Ok(report) => {
                    island.set_step(report.steps_executed, format!("{:?}", report.stop_reason));
                    island.set_status(format!("Finished: {:?}", report.stop_reason));
                    println!(
                        "palito-dive finished: {:?} ({} steps executed)",
                        report.stop_reason, report.steps_executed
                    );
                    if let Some(path) = report.trajectory_path {
                        println!("trajectory written to: {}", path.display());
                    }
                    if voice.speaker().is_available() {
                        let summary = spoken_confirmation_for_stop_reason(report.stop_reason);
                        #[cfg(feature = "mic")]
                        if let Err(err) = voice.speaker().speak_live(summary) {
                            eprintln!("[palito-dive] TTS playback error: {err}");
                        }
                        #[cfg(not(feature = "mic"))]
                        let _ = voice.speak_confirmation(summary, |_frame| {});
                    }
                    return Ok(());
                }
                Err(err) => {
                    if voice.speaker().is_available() {
                        #[cfg(feature = "mic")]
                        if let Err(tts_err) = voice.speaker().speak_live("Stopped.") {
                            eprintln!("[palito-dive] TTS playback error: {tts_err}");
                        }
                        #[cfg(not(feature = "mic"))]
                        let _ = voice.speak_confirmation("Stopped.", |_frame| {});
                    }
                    return Err(err.to_string());
                }
            }
        }

        return run_voice_loop(voice, Arc::clone(&session), island);
    }

    let instruction = instruction.ok_or_else(|| {
        "no instruction provided (pass --instruction <text> or pipe via stdin)".to_string()
    })?;
    island.set_status("Executing instruction...");
    let report = session
        .run_instruction_with_cancel(&instruction, island.cancel_flag())
        .map_err(|e| e.to_string())?;
    island.set_step(report.steps_executed, format!("{:?}", report.stop_reason));
    island.set_status(format!("Finished: {:?}", report.stop_reason));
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
    grounder_desc: Option<&str>,
) {
    let profile_name = resolved.profile.as_deref().unwrap_or("default");
    println!("============================================================");
    println!(" palito-dive — Local Desktop Automation Agent");
    println!("============================================================");
    println!(" OsAdapter   : {adapter_desc}");
    println!(" Profile     : {profile_name}");
    println!(
        " Grounder    : {}",
        grounder_desc.unwrap_or("VLM (two-pass 512x512 crop)")
    );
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
    island: IslandSharedState,
) -> Result<(), String> {
    use palito_dive::voice::start_mic_capture_with_meter;
    use std::sync::Mutex;

    let speaker = voice.speaker();
    let kill_switch = session.os().kill_switch_flag();
    let cancel = island.cancel_flag();
    let controller = Arc::new(Mutex::new(voice));
    let event_island = island.clone();

    let handle = start_mic_capture_with_meter(
        Arc::clone(&controller),
        cancel,
        kill_switch,
        Some(island.mic_muted_atomic()),
        Some(island.mic_level_atomic()),
        move |event| match event {
            VoiceTurnEvent::SpeechStarted { barged_in: true } => {
                event_island.set_status("Barge-in detected...");
                println!("[palito-dive] voice barge-in detected; preempted active turn/TTS.");
            }
            VoiceTurnEvent::SpeechStarted { barged_in: false } => {
                event_island.set_status("Hearing speech...");
            }
            VoiceTurnEvent::TurnCompleted { transcript, report } => {
                event_island.set_step(report.steps_executed, transcript.text.clone());
                event_island.set_status("Listening...");
                println!(
                    "palito-dive voice turn '{}': {:?} ({} steps executed)",
                    transcript.text, report.stop_reason, report.steps_executed
                );
                if speaker.is_available() {
                    let tts_speaker = speaker.clone();
                    let summary = spoken_confirmation_for_stop_reason(report.stop_reason);
                    std::thread::spawn(move || {
                        if let Err(err) = tts_speaker.speak_live(summary) {
                            eprintln!("[palito-dive] TTS playback error: {err}");
                        }
                    });
                }
            }
            _ => {}
        },
    )
    .map_err(|e| e.to_string())?;

    println!(
        "[palito-dive] listening on microphone '{}' ({} Hz, {} ch -> 16 kHz mono)...",
        handle.device_name(),
        handle.input_sample_rate(),
        handle.input_channels()
    );
    handle.wait().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(not(feature = "mic"))]
fn run_voice_loop(
    mut voice: VoiceController,
    _session: Arc<DiveSession>,
    island: IslandSharedState,
) -> Result<(), String> {
    eprintln!(
        "[palito-dive] info: compiled without `--features mic`; reading 16 kHz mono f32le PCM from stdin (rebuild with `--features live` for live microphone capture)."
    );
    // Stream 20 ms mono f32 LE PCM frames (320 samples @ 16 kHz) from stdin until EOF.
    let mut stdin = io::stdin().lock();
    let mut raw_buf = [0u8; 320 * 4];
    loop {
        if island.is_cancelled() {
            break;
        }
        voice.set_mic_muted(island.is_mic_muted());
        match stdin.read_exact(&mut raw_buf) {
            Ok(()) => {
                let frame: Vec<f32> = raw_buf
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                if let VoiceTurnEvent::TurnCompleted { transcript, report } = voice
                    .process_pcm_frame(&frame)
                    .map_err(|e| e.to_string())?
                {
                    island.set_step(report.steps_executed, transcript.text.clone());
                    island.set_status("Listening...");
                    println!(
                        "palito-dive voice turn '{}': {:?} ({} steps executed)",
                        transcript.text, report.stop_reason, report.steps_executed
                    );
                    if voice.speaker().is_available() {
                        let summary = spoken_confirmation_for_stop_reason(report.stop_reason);
                        let _ = voice.speak_confirmation(summary, |_frame| {});
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.to_string()),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_parses_vjepa_head_and_encoder_flags() {
        let cli = Cli::try_parse_from([
            "palito-dive",
            "--vjepa-head",
            "/tmp/head.safetensors",
            "--vjepa-encoder",
            "/tmp/encoder.safetensors",
        ])
        .expect("CLI must parse --vjepa-head and --vjepa-encoder");

        assert_eq!(
            cli.vjepa_head,
            Some(PathBuf::from("/tmp/head.safetensors"))
        );
        assert_eq!(
            cli.vjepa_encoder,
            Some(PathBuf::from("/tmp/encoder.safetensors"))
        );
    }

    #[test]
    fn test_load_vjepa_grounder_rejects_missing_head_file() {
        let err = match load_vjepa_grounder(
            Some(Path::new("/nonexistent/path/vjepa2_decision_head.safetensors")),
            None,
        ) {
            Ok(_) => panic!("missing --vjepa-head file must return a startup error"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("--vjepa-head") && msg.contains("vjepa2_decision_head.safetensors"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_load_vjepa_grounder_rejects_encoder_without_head() {
        let err = match load_vjepa_grounder(
            None,
            Some(Path::new("/tmp/vjepa2_encoder.safetensors")),
        ) {
            Ok(_) => panic!("--vjepa-encoder without --vjepa-head must return a startup error"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("--vjepa-head"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn test_cli_vjepa_refine_is_opt_in_and_parses_path() {
        let default_cli = Cli::try_parse_from(["palito-dive"])
            .expect("default CLI invocation must parse");
        assert_eq!(default_cli.vjepa_head, None);
        assert_eq!(default_cli.vjepa_refine, None);

        let cli = Cli::try_parse_from([
            "palito-dive",
            "--vjepa-refine",
            "/tmp/vjepa2_decision_head.safetensors",
        ])
        .expect("CLI must parse --vjepa-refine <PATH>");
        assert_eq!(
            cli.vjepa_refine,
            Some(PathBuf::from("/tmp/vjepa2_decision_head.safetensors"))
        );
    }

    #[test]
    fn test_load_vjepa_refine_rejects_missing_file() {
        let err = match load_vjepa_grounder_with_flag(
            "--vjepa-refine",
            Some(Path::new("/nonexistent/path/vjepa2_decision_head.safetensors")),
            None,
        ) {
            Ok(_) => panic!("missing --vjepa-refine file must return a startup error"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("--vjepa-refine") && msg.contains("vjepa2_decision_head.safetensors"),
            "unexpected error message: {msg}"
        );
    }
}
