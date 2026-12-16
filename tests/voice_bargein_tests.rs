use palito::audio::{AudioFrame, SttTranscript, TtsRequest, VadConfig};
use palito::manager::{
    AudioStreamSender, CancelFlag, EvictableModel, HardwareProbe, ManagedEngine, Manifest,
    ModelCapabilities, ModelId, ModelKind, ModelManager, RoleId, Target, VramArbiter,
};
use palito_dive::agent::{
    ActionSchema, AgentError, AgentResult, DiveSession, DiveSessionConfig, Grounder, PlanStep,
    Planner, SessionStopReason,
};
use palito_dive::os::{
    CapturedFrame, MockOsAdapter, MouseButton, NormalizedCoord, RegionRect, UiAction,
};
use palito_dive::voice::{
    PcmResampler, VOICE_FRAME_SAMPLES, VoiceConfig, VoiceController, VoiceTurnEvent,
};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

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

/// Generates a 20 ms 440 Hz sine wave at 16 kHz (RMS ~0.35, ZCR ~0.055) that reliably
/// triggers `VadDetector` speech activity.
fn speech_pcm_frame() -> Vec<f32> {
    let sample_rate = 16_000.0f32;
    let freq = 440.0f32;
    (0..320)
        .map(|i| 0.5 * (2.0 * PI * freq * (i as f32) / sample_rate).sin())
        .collect()
}

/// Generates a 20 ms silent PCM frame at 16 kHz.
fn silence_pcm_frame() -> Vec<f32> {
    vec![0.0f32; 320]
}

struct MockSttEngine {
    id: ModelId,
    caps: ModelCapabilities,
    transcript: String,
    calls: Arc<AtomicUsize>,
    last_pcm_len: Arc<AtomicUsize>,
}

impl EvictableModel for MockSttEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }

    fn reload_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for MockSttEngine {
    fn model_id(&self) -> &ModelId {
        &self.id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Stt
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.caps
    }

    fn transcribe_stt(
        &self,
        pcm: &[f32],
        _use_cpu: bool,
        cancel: CancelFlag,
    ) -> palito::Result<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(palito::Error::Cancelled);
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.last_pcm_len.store(pcm.len(), Ordering::SeqCst);
        Ok(SttTranscript {
            text: self.transcript.clone(),
            token_ids: vec![1, 2, 3],
            encoder_frames: 4,
        })
    }
}

struct MockTtsEngine {
    id: ModelId,
    caps: ModelCapabilities,
    total_chunks: usize,
    chunk_delay_ms: u64,
}

impl EvictableModel for MockTtsEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }

    fn reload_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for MockTtsEngine {
    fn model_id(&self) -> &ModelId {
        &self.id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Tts
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.caps
    }

    fn tts_sample_rate_hz(&self) -> u32 {
        24_000
    }

    fn synthesize_tts_stream(
        &self,
        _request: TtsRequest,
        _use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> palito::Result<()> {
        for idx in 0..self.total_chunks {
            if cancel.is_cancelled() {
                return Err(palito::Error::Cancelled);
            }
            let sample_val = ((idx as f32 + 1.0) / (self.total_chunks as f32 + 1.0)) * 0.5;
            let frame = AudioFrame::new(24_000, vec![sample_val; 240]);
            tx.send_frame(frame)?;
            if self.chunk_delay_ms > 0 {
                for _ in 0..self.chunk_delay_ms {
                    if cancel.is_cancelled() {
                        return Err(palito::Error::Cancelled);
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            }
        }
        Ok(())
    }
}

fn build_audio_manager(
    transcript: &str,
    stt_calls: Arc<AtomicUsize>,
    last_pcm_len: Arc<AtomicUsize>,
    tts_chunks: usize,
    tts_delay_ms: u64,
) -> Arc<ModelManager> {
    let manifest_toml = r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.stt_model]
kind = "stt"
source = "file:///tmp/mock-stt.gguf"
residency = "cpu_only"

[models.tts_model]
kind = "tts"
source = "file:///tmp/mock-tts.gguf"
residency = "cpu_only"

[roles]
stt = "stt_model"
tts = "tts_model"
"#;
    let manifest = Manifest::from_toml_str(manifest_toml).expect("valid audio manifest");
    let hw = HardwareProbe::detect(Some("cpu"), 0);
    let resolved = manifest.resolve_profile(&hw, None).expect("resolve profile");
    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 512 * 1024 * 1024));
    let transcript = transcript.to_string();
    let factory: palito::manager::EngineFactory = Arc::new(move |id, spec| match spec.kind {
        ModelKind::Stt => Ok(Arc::new(MockSttEngine {
            id: id.clone(),
            caps: spec.effective_capabilities(),
            transcript: transcript.clone(),
            calls: Arc::clone(&stt_calls),
            last_pcm_len: Arc::clone(&last_pcm_len),
        })),
        ModelKind::Tts => Ok(Arc::new(MockTtsEngine {
            id: id.clone(),
            caps: spec.effective_capabilities(),
            total_chunks: tts_chunks,
            chunk_delay_ms: tts_delay_ms,
        })),
        other => Err(palito::Error::Invalid(format!("unexpected kind {other:?}"))),
    });

    ModelManager::from_manifest_with_factory(resolved, arbiter, factory)
        .expect("build audio ModelManager")
}

struct BlockingPlanner {
    entered: Arc<(Mutex<bool>, Condvar)>,
}

impl Planner for BlockingPlanner {
    fn plan(
        &self,
        _instruction: &str,
        _frame: &CapturedFrame,
        _history: &[ActionSchema],
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        {
            let (lock, cvar) = &*self.entered;
            let mut started = lock.lock().unwrap();
            *started = true;
            cvar.notify_all();
        }
        while !cancel.is_cancelled() {
            thread::sleep(Duration::from_millis(2));
        }
        Err(AgentError::Cancelled)
    }
}

struct RecordingPlanner {
    instructions: Arc<Mutex<Vec<String>>>,
    step_count: AtomicUsize,
}

impl RecordingPlanner {
    fn new(instructions: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            instructions,
            step_count: AtomicUsize::new(0),
        }
    }
}

impl Planner for RecordingPlanner {
    fn plan(
        &self,
        instruction: &str,
        _frame: &CapturedFrame,
        _history: &[ActionSchema],
        _cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        let idx = self.step_count.fetch_add(1, Ordering::SeqCst);
        if idx == 0 {
            self.instructions
                .lock()
                .unwrap()
                .push(instruction.to_string());
            Ok(PlanStep {
                thought: "Click submit button".into(),
                target_desc: "Submit button".into(),
                action: "click".into(),
                text: None,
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

struct FixedGrounder(NormalizedCoord);

impl Grounder for FixedGrounder {
    fn ground(
        &self,
        _plan: &PlanStep,
        _frame: &CapturedFrame,
        _cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        Ok(self.0)
    }
}

#[test]
fn test_barge_in_cancels_active_action_and_flushes_input() {
    let stt_calls = Arc::new(AtomicUsize::new(0));
    let last_pcm_len = Arc::new(AtomicUsize::new(0));
    let manager = build_audio_manager(
        "Stop and open settings",
        Arc::clone(&stt_calls),
        Arc::clone(&last_pcm_len),
        4,
        0,
    );
    let stt = manager
        .stt(Target::Role(RoleId::from("stt")))
        .expect("resolve stt client");

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let planner = Arc::new(BlockingPlanner {
        entered: Arc::clone(&entered),
    });
    let grounder = Arc::new(FixedGrounder(NormalizedCoord::new(500, 500).unwrap()));
    let session = Arc::new(DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig::default(),
    ));

    let mut voice_cfg = VoiceConfig::default();
    voice_cfg.vad = VadConfig {
        min_speech_frames: 2,
        hangover_frames: 3,
        ..VadConfig::default()
    };
    let mut controller = VoiceController::new(session.clone(), stt, None, voice_cfg);

    let active_cancel = CancelFlag::new();
    controller.register_active_action(active_cancel.clone());

    let session_bg = Arc::clone(&session);
    let cancel_bg = active_cancel.clone();
    let handle = thread::spawn(move || {
        session_bg
            .run_instruction_with_cancel("Long running action", cancel_bg)
            .expect("cancelled session should return report")
    });

    // Wait until the planner is actively executing mid-turn.
    {
        let (lock, cvar) = &*entered;
        let mut started = lock.lock().unwrap();
        while !*started {
            started = cvar.wait(started).unwrap();
        }
    }

    assert!(!active_cancel.is_cancelled());
    assert_eq!(os.flush_count(), 0);

    // Feed speech frames until VadEvent::SpeechStart triggers barge-in.
    let speech = speech_pcm_frame();
    let first = controller
        .process_pcm_frame(&speech)
        .expect("first speech frame");
    assert_eq!(first, VoiceTurnEvent::Silence);

    let second = controller
        .process_pcm_frame(&speech)
        .expect("second speech frame triggers SpeechStart");
    assert_eq!(second, VoiceTurnEvent::SpeechStarted { barged_in: true });

    // Barge-in must immediately trigger CancelFlag and flush pending input.
    assert!(
        active_cancel.is_cancelled(),
        "barge-in must immediately trip the active CancelFlag"
    );
    assert!(
        os.flush_count() >= 1,
        "barge-in must call flush_pending_input() on OsAdapter"
    );

    let report = handle.join().expect("background session thread joined");
    assert_eq!(report.stop_reason, SessionStopReason::Cancelled);
    assert_eq!(report.steps_executed, 0);
    assert!(os.recorded_actions().is_empty());
}

#[test]
fn test_speech_end_transcribes_and_routes_to_dive_session() {
    let stt_calls = Arc::new(AtomicUsize::new(0));
    let last_pcm_len = Arc::new(AtomicUsize::new(0));
    let manager = build_audio_manager(
        "Click the submit button",
        Arc::clone(&stt_calls),
        Arc::clone(&last_pcm_len),
        4,
        0,
    );
    let stt = manager
        .stt(Target::Role(RoleId::from("stt")))
        .expect("resolve stt client");

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let seen_instructions = Arc::new(Mutex::new(Vec::new()));
    let planner = Arc::new(RecordingPlanner::new(Arc::clone(&seen_instructions)));
    let grounder = Arc::new(FixedGrounder(NormalizedCoord::new(420, 680).unwrap()));
    let session = Arc::new(DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig::default(),
    ));

    let mut voice_cfg = VoiceConfig::default();
    voice_cfg.vad = VadConfig {
        min_speech_frames: 2,
        hangover_frames: 3,
        ..VadConfig::default()
    };
    let mut controller = VoiceController::new(session, stt, None, voice_cfg);

    let speech = speech_pcm_frame();
    let silence = silence_pcm_frame();

    // Speech onset + continuation.
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::Silence
    );
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::SpeechStarted { barged_in: false }
    );
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::SpeechContinuing
    );

    // Hangover frames until SpeechEnd fires.
    assert_eq!(
        controller.process_pcm_frame(&silence).unwrap(),
        VoiceTurnEvent::SpeechContinuing
    );
    assert_eq!(
        controller.process_pcm_frame(&silence).unwrap(),
        VoiceTurnEvent::SpeechContinuing
    );

    let final_event = controller
        .process_pcm_frame(&silence)
        .expect("SpeechEnd should transcribe and execute DiveSession");

    match final_event {
        VoiceTurnEvent::TurnCompleted { transcript, report } => {
            assert_eq!(transcript.text, "Click the submit button");
            assert_eq!(report.stop_reason, SessionStopReason::Completed);
            assert_eq!(report.steps_executed, 1);
        }
        other => panic!("expected TurnCompleted, got {other:?}"),
    }

    assert_eq!(stt_calls.load(Ordering::SeqCst), 1);
    assert!(
        last_pcm_len.load(Ordering::SeqCst) >= speech.len() * 2,
        "buffered PCM should be forwarded to SttClient"
    );
    assert_eq!(
        *seen_instructions.lock().unwrap(),
        vec!["Click the submit button".to_string()]
    );
    assert_eq!(
        os.recorded_actions(),
        vec![UiAction::Click {
            coord: NormalizedCoord::new(420, 680).unwrap(),
            button: MouseButton::Left,
        }]
    );
}

#[test]
fn test_mic_mute_toggle_ignores_incoming_pcm_frames() {
    let stt_calls = Arc::new(AtomicUsize::new(0));
    let last_pcm_len = Arc::new(AtomicUsize::new(0));
    let manager = build_audio_manager(
        "Should not transcribe while muted",
        Arc::clone(&stt_calls),
        Arc::clone(&last_pcm_len),
        4,
        0,
    );
    let stt = manager
        .stt(Target::Role(RoleId::from("stt")))
        .expect("resolve stt client");

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let seen_instructions = Arc::new(Mutex::new(Vec::new()));
    let planner = Arc::new(RecordingPlanner::new(Arc::clone(&seen_instructions)));
    let grounder = Arc::new(FixedGrounder(NormalizedCoord::new(100, 100).unwrap()));
    let session = Arc::new(DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig::default(),
    ));

    let mut controller = VoiceController::new(session, stt, None, VoiceConfig::default());
    assert!(!controller.is_mic_muted());

    // Toggle mic mute ON.
    assert!(controller.toggle_mic_mute());
    assert!(controller.is_mic_muted());

    let active_cancel = CancelFlag::new();
    controller.register_active_action(active_cancel.clone());

    let speech = speech_pcm_frame();
    let silence = silence_pcm_frame();
    for _ in 0..5 {
        assert_eq!(
            controller.process_pcm_frame(&speech).unwrap(),
            VoiceTurnEvent::Muted
        );
    }
    for _ in 0..5 {
        assert_eq!(
            controller.process_pcm_frame(&silence).unwrap(),
            VoiceTurnEvent::Muted
        );
    }

    assert!(!active_cancel.is_cancelled());
    assert_eq!(os.flush_count(), 0);
    assert_eq!(stt_calls.load(Ordering::SeqCst), 0);
    assert!(seen_instructions.lock().unwrap().is_empty());

    // Toggle mic mute OFF -> speech frames should now be processed normally.
    assert!(!controller.toggle_mic_mute());
    assert!(!controller.is_mic_muted());

    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::Silence
    );
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::SpeechStarted { barged_in: true }
    );
    assert!(active_cancel.is_cancelled());
    assert!(os.flush_count() >= 1);
}

#[test]
fn test_tts_confirmation_streams_pcm_and_aborts_on_barge_in() {
    let stt_calls = Arc::new(AtomicUsize::new(0));
    let last_pcm_len = Arc::new(AtomicUsize::new(0));
    let manager = build_audio_manager(
        "Interrupt playback",
        Arc::clone(&stt_calls),
        Arc::clone(&last_pcm_len),
        20,
        10,
    );
    let stt = manager
        .stt(Target::Role(RoleId::from("stt")))
        .expect("resolve stt client");
    let tts = manager
        .tts(Target::Role(RoleId::from("tts")))
        .expect("resolve tts client");

    let os = Arc::new(MockOsAdapter::with_frame(sample_frame()));
    let seen_instructions = Arc::new(Mutex::new(Vec::new()));
    let planner = Arc::new(RecordingPlanner::new(Arc::clone(&seen_instructions)));
    let grounder = Arc::new(FixedGrounder(NormalizedCoord::new(250, 250).unwrap()));
    let session = Arc::new(DiveSession::new(
        os.clone(),
        planner,
        grounder,
        DiveSessionConfig::default(),
    ));

    let mut voice_cfg = VoiceConfig::default();
    voice_cfg.vad = VadConfig {
        min_speech_frames: 2,
        hangover_frames: 3,
        ..VadConfig::default()
    };
    let mut controller = VoiceController::new(session, stt, Some(tts), voice_cfg);

    // Part 1: Normal TTS confirmation streams all chunks cleanly.
    let mut played_frames = Vec::new();
    let normal_report = controller
        .speak_confirmation("Done", |frame| played_frames.push(frame))
        .expect("TTS confirmation should stream");
    assert!(!normal_report.aborted_by_barge_in);
    assert_eq!(normal_report.chunks_played, 20);
    assert_eq!(played_frames.len(), 20);
    for frame in &played_frames {
        assert_eq!(frame.sample_rate_hz, 24_000);
        assert!(frame.pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    // Part 2: Barge-in mid-TTS stream aborts playback promptly.
    let speaker = controller.speaker();
    let first_chunk_seen = Arc::new((Mutex::new(false), Condvar::new()));
    let first_chunk_bg = Arc::clone(&first_chunk_seen);
    let saw_any = Arc::new(AtomicBool::new(false));
    let saw_any_bg = Arc::clone(&saw_any);

    let tts_thread = thread::spawn(move || {
        speaker
            .speak("Speaking a long confirmation response", move |_frame| {
                saw_any_bg.store(true, Ordering::SeqCst);
                let (lock, cvar) = &*first_chunk_bg;
                let mut seen = lock.lock().unwrap();
                if !*seen {
                    *seen = true;
                    cvar.notify_all();
                }
            })
            .expect("TTS playback should return cleanly on barge-in")
    });

    // Wait until at least one PCM chunk has been received by the speaker sink.
    {
        let (lock, cvar) = &*first_chunk_seen;
        let mut seen = lock.lock().unwrap();
        while !*seen {
            seen = cvar.wait(seen).unwrap();
        }
    }
    assert!(saw_any.load(Ordering::SeqCst));

    // Trigger barge-in via speech onset.
    let speech = speech_pcm_frame();
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::Silence
    );
    assert_eq!(
        controller.process_pcm_frame(&speech).unwrap(),
        VoiceTurnEvent::SpeechStarted { barged_in: true }
    );

    let aborted_report = tts_thread.join().expect("TTS thread joined");
    assert!(
        aborted_report.aborted_by_barge_in,
        "TTS playback must abort cleanly on barge-in"
    );
    assert!(
        aborted_report.chunks_played < 20,
        "TTS playback must stop early on barge-in (played {})",
        aborted_report.chunks_played
    );
}

#[test]
fn test_pcm_resampler_downmixes_stereo_48k_to_mono_16k_frames() {
    let mut resampler = PcmResampler::to_voice_16k(48_000, 2);
    // 20 ms at 48 kHz = 960 stereo frames (1920 interleaved samples) -> 1 frame of 320 mono samples @ 16 kHz.
    let mut interleaved = Vec::with_capacity(960 * 2);
    for i in 0..960 {
        let t = i as f32 / 48_000.0;
        let sample = 0.5 * (2.0 * PI * 440.0 * t).sin();
        // Left = sample, Right = sample -> mono average == sample.
        interleaved.push(sample);
        interleaved.push(sample);
    }

    let mut frames = Vec::new();
    resampler.push_interleaved(&interleaved, |frame| frames.push(frame));

    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].len(), VOICE_FRAME_SAMPLES);
    // Verify 440 Hz sine wave amplitude is preserved after downmix + 3x decimation.
    let rms = (frames[0].iter().map(|s| s * s).sum::<f32>() / frames[0].len() as f32).sqrt();
    assert!(
        (rms - 0.3535).abs() < 0.02,
        "expected ~0.3535 RMS for 0.5-amp sine after 48k->16k resample, got {rms}"
    );
}

#[test]
fn test_pcm_resampler_streams_44_1k_across_chunk_boundaries() {
    let mut resampler = PcmResampler::to_voice_16k(44_100, 2);
    // 100 ms at 44.1 kHz = 4410 stereo frames, fed in 10 small uneven chunks -> ~5 frames of 20 ms @ 16 kHz.
    let mut frames = Vec::new();
    for chunk_idx in 0..10 {
        let mut interleaved = Vec::with_capacity(441 * 2);
        for j in 0..441 {
            let sample_idx = chunk_idx * 441 + j;
            let val = if sample_idx % 2 == 0 { 0.4 } else { -0.4 };
            // Asymmetric stereo channels (L=val, R=0.0) -> mono average == val / 2.
            interleaved.push(val);
            interleaved.push(0.0);
        }
        resampler.push_interleaved(&interleaved, |frame| frames.push(frame));
    }

    assert_eq!(frames.len(), 5);
    for frame in &frames {
        assert_eq!(frame.len(), VOICE_FRAME_SAMPLES);
        assert!(frame.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }
}
