//! Modular local voice pipeline: CPU VAD, mic mute/unmute toggle, barge-in preemption,
//! STT transcription routing into [`DiveSession`], and optional TTS spoken confirmation.

use crate::agent::{AgentError, DiveSession, SessionReport};
#[cfg(feature = "mic")]
use crate::os::KillSwitchFlag;
use crate::os::OsError;
use palito::audio::{AudioFrame, SttTranscript, TtsRequest, VadConfig, VadDetector, VadEvent};
use palito::manager::{CancelFlag, ManagerError, SttClient, TtsClient};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Target sample rate (16 kHz) for local CPU VAD and STT transcription.
pub const VOICE_SAMPLE_RATE_HZ: u32 = 16_000;
/// Samples per 20 ms mono frame at [`VOICE_SAMPLE_RATE_HZ`] (320 samples).
pub const VOICE_FRAME_SAMPLES: usize = 320;

/// Errors returned by [`VoiceController`], [`VoiceSpeaker`], or live microphone capture.
#[derive(Debug, Error)]
pub enum VoiceError {
    #[error("agent error: {0}")]
    Agent(#[from] AgentError),
    #[error("model manager error: {0}")]
    Manager(#[from] ManagerError),
    #[error("OS adapter error: {0}")]
    Os(#[from] OsError),
    #[error("audio error: {0}")]
    Audio(#[from] palito::Error),
    #[error("microphone capture error: {0}")]
    Microphone(String),
    #[error("TTS client is not configured")]
    TtsUnavailable,
}

pub type VoiceResult<T> = std::result::Result<T, VoiceError>;

/// Configuration for [`VoiceController`].
#[derive(Debug, Clone)]
pub struct VoiceConfig {
    pub vad: VadConfig,
    pub tts_voice: Option<String>,
    pub tts_speed: f32,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            vad: VadConfig::default(),
            tts_voice: None,
            tts_speed: 1.0,
        }
    }
}

/// Result of feeding a single mono PCM frame into [`VoiceController::process_pcm_frame`].
#[derive(Debug, Clone, PartialEq)]
pub enum VoiceTurnEvent {
    /// Microphone is muted; the PCM frame was ignored.
    Muted,
    /// Frame classified as silence (no active utterance).
    Silence,
    /// Speech onset detected; `barged_in` is `true` if an active agent action or TTS stream
    /// was preempted immediately.
    SpeechStarted { barged_in: bool },
    /// Utterance is in progress and PCM samples are being buffered.
    SpeechContinuing,
    /// Speech ended, but STT returned an empty/whitespace-only transcript.
    EmptyTranscript,
    /// Speech ended, buffered PCM was transcribed via [`SttClient`], and the resulting
    /// instruction was executed through [`DiveSession`].
    TurnCompleted {
        transcript: SttTranscript,
        report: SessionReport,
    },
}

/// Summary returned after streaming a TTS spoken confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtsPlaybackReport {
    pub chunks_played: usize,
    pub samples_played: usize,
    pub aborted_by_barge_in: bool,
}

/// Guard that clears a shared `Mutex<Option<CancelFlag>>` slot on drop.
struct ActiveCancelGuard {
    slot: Arc<Mutex<Option<CancelFlag>>>,
}

impl Drop for ActiveCancelGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            *guard = None;
        }
    }
}

/// Thread-safe playback handle for streaming optional [`TtsClient`] confirmations while
/// allowing [`VoiceController`] on the audio capture thread to abort playback on barge-in.
#[derive(Clone)]
pub struct VoiceSpeaker {
    tts: Option<TtsClient>,
    tts_voice: Option<String>,
    tts_speed: f32,
    active_tts_cancel: Arc<Mutex<Option<CancelFlag>>>,
}

impl VoiceSpeaker {
    pub fn is_available(&self) -> bool {
        self.tts.is_some()
    }

    /// Streams PCM [`AudioFrame`] chunks for `text` through `on_chunk`, aborting cleanly
    /// if a voice barge-in cancels the active TTS [`CancelFlag`].
    pub fn speak<F>(&self, text: &str, mut on_chunk: F) -> VoiceResult<TtsPlaybackReport>
    where
        F: FnMut(AudioFrame),
    {
        let tts = self.tts.as_ref().ok_or(VoiceError::TtsUnavailable)?;
        let cancel = CancelFlag::new();
        {
            let mut slot = self
                .active_tts_cancel
                .lock()
                .expect("active_tts_cancel lock poisoned");
            if let Some(prev) = slot.replace(cancel.clone()) {
                prev.cancel();
            }
        }
        let _guard = ActiveCancelGuard {
            slot: Arc::clone(&self.active_tts_cancel),
        };

        let request = TtsRequest {
            text: text.to_string(),
            voice: self.tts_voice.clone(),
            speed: self.tts_speed,
        };
        let mut stream = match tts.synthesize_stream(request, cancel.clone()) {
            Ok(stream) => stream,
            Err(ManagerError::Cancelled) => {
                return Ok(TtsPlaybackReport {
                    chunks_played: 0,
                    samples_played: 0,
                    aborted_by_barge_in: true,
                });
            }
            Err(err) => return Err(VoiceError::Manager(err)),
        };

        let mut chunks_played = 0usize;
        let mut samples_played = 0usize;
        while let Some(item) = stream.next_frame() {
            match item {
                Ok(frame) => {
                    if cancel.is_cancelled() {
                        stream.cancel();
                        return Ok(TtsPlaybackReport {
                            chunks_played,
                            samples_played,
                            aborted_by_barge_in: true,
                        });
                    }
                    samples_played += frame.pcm.len();
                    chunks_played += 1;
                    on_chunk(frame);
                }
                Err(palito::Error::Cancelled) => {
                    return Ok(TtsPlaybackReport {
                        chunks_played,
                        samples_played,
                        aborted_by_barge_in: true,
                    });
                }
                Err(err) => return Err(VoiceError::Audio(err)),
            }
        }

        Ok(TtsPlaybackReport {
            chunks_played,
            samples_played,
            aborted_by_barge_in: cancel.is_cancelled(),
        })
    }
}

/// Orchestrates local CPU VAD, microphone mute/unmute toggle, barge-in preemption,
/// [`SttClient`] transcription into [`DiveSession`], and optional [`TtsClient`] playback.
pub struct VoiceController {
    session: Arc<DiveSession>,
    vad: VadDetector,
    stt: SttClient,
    tts: Option<TtsClient>,
    config: VoiceConfig,
    mic_muted: Arc<AtomicBool>,
    pre_roll: VecDeque<Vec<f32>>,
    pre_roll_cap: usize,
    utterance_pcm: Vec<f32>,
    active_action_cancel: Arc<Mutex<Option<CancelFlag>>>,
    active_tts_cancel: Arc<Mutex<Option<CancelFlag>>>,
}

impl VoiceController {
    pub fn new(
        session: Arc<DiveSession>,
        stt: SttClient,
        tts: Option<TtsClient>,
        config: VoiceConfig,
    ) -> Self {
        let pre_roll_cap = config.vad.min_speech_frames.saturating_sub(1);
        let vad = VadDetector::new(config.vad.clone());
        Self {
            session,
            vad,
            stt,
            tts,
            config,
            mic_muted: Arc::new(AtomicBool::new(false)),
            pre_roll: VecDeque::with_capacity(pre_roll_cap),
            pre_roll_cap,
            utterance_pcm: Vec::new(),
            active_action_cancel: Arc::new(Mutex::new(None)),
            active_tts_cancel: Arc::new(Mutex::new(None)),
        }
    }

    /// Returns `true` when the microphone is muted.
    pub fn is_mic_muted(&self) -> bool {
        self.mic_muted.load(Ordering::SeqCst)
    }

    /// Returns a shared atomic handle to this controller's microphone mute flag.
    pub fn mic_muted_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.mic_muted)
    }

    /// Access the underlying [`DiveSession`].
    pub fn session(&self) -> &Arc<DiveSession> {
        &self.session
    }

    /// Explicitly sets the microphone mute state. Muting resets VAD and discards any
    /// partial buffered utterance.
    pub fn set_mic_muted(&mut self, muted: bool) {
        self.mic_muted.store(muted, Ordering::SeqCst);
        if muted {
            self.vad.reset();
            self.pre_roll.clear();
            self.utterance_pcm.clear();
        }
    }

    /// Toggles the microphone mute state and returns the new muted state (`true` = muted).
    pub fn toggle_mic_mute(&mut self) -> bool {
        let next = !self.is_mic_muted();
        self.set_mic_muted(next);
        next
    }

    /// Registers the [`CancelFlag`] of an externally running [`DiveSession`] action so
    /// incoming speech onset (`VadEvent::SpeechStart`) immediately preempts it and flushes
    /// pending OS input.
    pub fn register_active_action(&self, cancel: CancelFlag) {
        let mut slot = self
            .active_action_cancel
            .lock()
            .expect("active_action_cancel lock poisoned");
        *slot = Some(cancel);
    }

    /// Clears the registered active action [`CancelFlag`].
    pub fn clear_active_action(&self) {
        let mut slot = self
            .active_action_cancel
            .lock()
            .expect("active_action_cancel lock poisoned");
        *slot = None;
    }

    /// Returns a cloneable [`VoiceSpeaker`] handle bound to this controller's barge-in
    /// cancellation state.
    pub fn speaker(&self) -> VoiceSpeaker {
        VoiceSpeaker {
            tts: self.tts.clone(),
            tts_voice: self.config.tts_voice.clone(),
            tts_speed: self.config.tts_speed,
            active_tts_cancel: Arc::clone(&self.active_tts_cancel),
        }
    }

    /// Streams an optional TTS spoken confirmation via `on_chunk`.
    pub fn speak_confirmation<F>(
        &self,
        text: &str,
        on_chunk: F,
    ) -> VoiceResult<TtsPlaybackReport>
    where
        F: FnMut(AudioFrame),
    {
        self.speaker().speak(text, on_chunk)
    }

    /// Triggers barge-in immediately: cancels any active agent action [`CancelFlag`],
    /// flushes pending OS input when an action was active, and cancels any active TTS stream.
    /// Returns `true` if an active action or TTS stream was interrupted.
    pub fn trigger_barge_in(&self) -> VoiceResult<bool> {
        let mut interrupted_action = false;
        if let Some(action_cancel) = self
            .active_action_cancel
            .lock()
            .expect("active_action_cancel lock poisoned")
            .take()
        {
            action_cancel.cancel();
            interrupted_action = true;
        }

        let mut interrupted_tts = false;
        if let Some(tts_cancel) = self
            .active_tts_cancel
            .lock()
            .expect("active_tts_cancel lock poisoned")
            .take()
        {
            tts_cancel.cancel();
            interrupted_tts = true;
        }

        if interrupted_action {
            self.session.os().flush_pending_input()?;
        }

        Ok(interrupted_action || interrupted_tts)
    }

    /// Processes a single mono `f32` PCM microphone frame through local CPU VAD,
    /// handling mute toggle, barge-in preemption, utterance buffering, STT transcription,
    /// and routing into [`DiveSession::run_instruction_with_cancel`].
    pub fn process_pcm_frame(&mut self, frame: &[f32]) -> VoiceResult<VoiceTurnEvent> {
        if self.is_mic_muted() {
            return Ok(VoiceTurnEvent::Muted);
        }

        match self.vad.process_frame(frame) {
            VadEvent::Silence => {
                if self.pre_roll_cap > 0 {
                    if self.pre_roll.len() == self.pre_roll_cap {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back(frame.to_vec());
                }
                Ok(VoiceTurnEvent::Silence)
            }
            VadEvent::SpeechStart => {
                let barged_in = self.trigger_barge_in()?;
                self.utterance_pcm.clear();
                for pre in self.pre_roll.drain(..) {
                    self.utterance_pcm.extend_from_slice(&pre);
                }
                self.utterance_pcm.extend_from_slice(frame);
                Ok(VoiceTurnEvent::SpeechStarted { barged_in })
            }
            VadEvent::SpeechContinue => {
                self.utterance_pcm.extend_from_slice(frame);
                Ok(VoiceTurnEvent::SpeechContinuing)
            }
            VadEvent::SpeechEnd => {
                self.utterance_pcm.extend_from_slice(frame);
                let pcm = std::mem::take(&mut self.utterance_pcm);
                let transcript = self.stt.transcribe(&pcm, CancelFlag::new())?;
                let instruction = transcript.text.trim();
                if instruction.is_empty() {
                    return Ok(VoiceTurnEvent::EmptyTranscript);
                }

                let action_cancel = CancelFlag::new();
                self.register_active_action(action_cancel.clone());
                let _guard = ActiveCancelGuard {
                    slot: Arc::clone(&self.active_action_cancel),
                };
                let report = self
                    .session
                    .run_instruction_with_cancel(instruction, action_cancel)?;

                Ok(VoiceTurnEvent::TurnCompleted { transcript, report })
            }
        }
    }
}

/// Stateful streaming downmixer + linear resampler that converts arbitrary interleaved
/// multi-channel `f32` PCM audio into fixed-size mono 16 kHz frames for [`VoiceController`].
#[derive(Debug, Clone)]
pub struct PcmResampler {
    input_sample_rate: u32,
    input_channels: usize,
    target_sample_rate: u32,
    frame_samples: usize,
    ratio: f64,
    src_pos: f64,
    mono_buf: Vec<f32>,
    out_buf: Vec<f32>,
}

impl PcmResampler {
    /// Construct a resampler targeting [`VOICE_SAMPLE_RATE_HZ`] (16 kHz) and
    /// [`VOICE_FRAME_SAMPLES`] (320 samples / 20 ms per frame).
    pub fn to_voice_16k(input_sample_rate: u32, input_channels: usize) -> Self {
        Self::new(
            input_sample_rate,
            input_channels,
            VOICE_SAMPLE_RATE_HZ,
            VOICE_FRAME_SAMPLES,
        )
    }

    /// Construct a resampler with explicit input/target sample rates and output frame size.
    pub fn new(
        input_sample_rate: u32,
        input_channels: usize,
        target_sample_rate: u32,
        frame_samples: usize,
    ) -> Self {
        let in_rate = input_sample_rate.max(1);
        let out_rate = target_sample_rate.max(1);
        let channels = input_channels.max(1);
        let frame_len = frame_samples.max(1);
        Self {
            input_sample_rate: in_rate,
            input_channels: channels,
            target_sample_rate: out_rate,
            frame_samples: frame_len,
            ratio: in_rate as f64 / out_rate as f64,
            src_pos: 0.0,
            mono_buf: Vec::new(),
            out_buf: Vec::with_capacity(frame_len * 2),
        }
    }

    /// Push interleaved multi-channel `f32` samples and invoke `on_frame` for every complete
    /// mono resampled frame produced.
    pub fn push_interleaved<F>(&mut self, interleaved: &[f32], mut on_frame: F)
    where
        F: FnMut(Vec<f32>),
    {
        if interleaved.is_empty() {
            return;
        }

        let channels = self.input_channels;
        if channels == 1 {
            self.mono_buf.extend_from_slice(interleaved);
        } else {
            let inv_ch = 1.0 / (channels as f32);
            for chunk in interleaved.chunks_exact(channels) {
                let sum: f32 = chunk.iter().copied().sum();
                self.mono_buf.push(sum * inv_ch);
            }
        }

        if self.input_sample_rate == self.target_sample_rate {
            self.out_buf.append(&mut self.mono_buf);
        } else {
            let len = self.mono_buf.len() as f64;
            while self.src_pos + 1.0 < len {
                let idx = self.src_pos as usize;
                let frac = (self.src_pos - idx as f64) as f32;
                let s0 = self.mono_buf[idx];
                let s1 = self.mono_buf[idx + 1];
                self.out_buf.push(s0 + (s1 - s0) * frac);
                self.src_pos += self.ratio;
            }

            let consumed = (self.src_pos.floor() as usize).min(self.mono_buf.len());
            if consumed > 0 {
                self.mono_buf.drain(..consumed);
                self.src_pos -= consumed as f64;
            }
        }

        while self.out_buf.len() >= self.frame_samples {
            let frame: Vec<f32> = self.out_buf.drain(..self.frame_samples).collect();
            on_frame(frame);
        }
    }

    /// Clear all buffered samples and reset fractional phase state.
    pub fn reset(&mut self) {
        self.src_pos = 0.0;
        self.mono_buf.clear();
        self.out_buf.clear();
    }
}

/// Active `cpal` microphone capture handle returned by [`start_mic_capture`].
///
/// Holds the underlying `cpal::Stream` on the creating thread and joins the voice
/// processing worker cleanly when [`MicCaptureHandle::wait`] or [`MicCaptureHandle::stop`]
/// is called (or on drop).
#[cfg(feature = "mic")]
pub struct MicCaptureHandle {
    device_name: String,
    input_sample_rate: u32,
    input_channels: u16,
    stream: cpal::Stream,
    cancel: CancelFlag,
    worker: Option<std::thread::JoinHandle<VoiceResult<()>>>,
}

#[cfg(feature = "mic")]
impl MicCaptureHandle {
    /// Human-readable name of the opened input device.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Native sample rate (Hz) of the opened microphone stream before resampling to 16 kHz.
    pub fn input_sample_rate(&self) -> u32 {
        self.input_sample_rate
    }

    /// Native channel count of the opened microphone stream before mono downmixing.
    pub fn input_channels(&self) -> u16 {
        self.input_channels
    }

    /// Signal cancellation, stop the audio stream, and join the voice worker thread.
    pub fn stop(mut self) -> VoiceResult<()> {
        use cpal::traits::StreamTrait;

        self.cancel.cancel();
        let _ = self.stream.pause();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| VoiceError::Microphone("voice capture worker thread panicked".into()))?
        } else {
            Ok(())
        }
    }

    /// Block until `cancel` or the OS adapter's `KillSwitchFlag` terminates live capture.
    pub fn wait(mut self) -> VoiceResult<()> {
        use cpal::traits::StreamTrait;

        let result = if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| VoiceError::Microphone("voice capture worker thread panicked".into()))?
        } else {
            Ok(())
        };
        let _ = self.stream.pause();
        result
    }
}

#[cfg(feature = "mic")]
impl Drop for MicCaptureHandle {
    fn drop(&mut self) {
        use cpal::traits::StreamTrait;

        self.cancel.cancel();
        let _ = self.stream.pause();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Start live microphone capture via `cpal`, downmix and resample incoming audio to mono
/// 16 kHz `f32` PCM frames (320 samples / 20 ms), and feed them into [`VoiceController`].
///
/// Respects `cancel` ([`CancelFlag`]), `kill_switch` ([`KillSwitchFlag`]), and
/// [`VoiceController::is_mic_muted`]. Each resulting [`VoiceTurnEvent`] is delivered to
/// `on_event` on the voice worker thread so the real-time `cpal` audio callback never blocks.
#[cfg(feature = "mic")]
pub fn start_mic_capture<F>(
    controller: Arc<Mutex<VoiceController>>,
    cancel: CancelFlag,
    kill_switch: KillSwitchFlag,
    mut on_event: F,
) -> VoiceResult<MicCaptureHandle>
where
    F: FnMut(VoiceTurnEvent) + Send + 'static,
{
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    let host = cpal::default_host();
    let device = host.default_input_device().ok_or_else(|| {
        VoiceError::Microphone(
            "no default input microphone device found (check PulseAudio/PipeWire/ALSA input)".into(),
        )
    })?;
    let device_name = device.name().unwrap_or_else(|_| "default".to_string());
    let supported_config = device.default_input_config().map_err(|e| {
        VoiceError::Microphone(format!("failed to query default input config for '{device_name}': {e}"))
    })?;

    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let input_sample_rate = stream_config.sample_rate.0;
    let input_channels = stream_config.channels;

    let mic_muted = controller
        .lock()
        .expect("voice controller lock poisoned")
        .mic_muted_flag();

    // Bounded channel (~5 seconds of 20 ms frames) keeps the real-time audio callback non-blocking.
    let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(256);

    let err_device = device_name.clone();
    let err_fn = move |err: cpal::StreamError| {
        eprintln!("[palito-dive] microphone stream error on '{err_device}': {err}");
    };

    let cb_cancel = cancel.clone();
    let cb_kill = kill_switch.clone();
    let cb_muted = Arc::clone(&mic_muted);
    let mut resampler = PcmResampler::to_voice_16k(input_sample_rate, input_channels as usize);

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                if cb_cancel.is_cancelled() || cb_kill.is_cancelled() {
                    return;
                }
                if cb_muted.load(Ordering::SeqCst) {
                    resampler.reset();
                    return;
                }
                resampler.push_interleaved(data, |frame| {
                    let _ = tx.try_send(frame);
                });
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => {
            let mut scratch = Vec::new();
            device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if cb_cancel.is_cancelled() || cb_kill.is_cancelled() {
                        return;
                    }
                    if cb_muted.load(Ordering::SeqCst) {
                        resampler.reset();
                        return;
                    }
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| s as f32 / 32_768.0));
                    resampler.push_interleaved(&scratch, |frame| {
                        let _ = tx.try_send(frame);
                    });
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::U16 => {
            let mut scratch = Vec::new();
            device.build_input_stream(
                &stream_config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    if cb_cancel.is_cancelled() || cb_kill.is_cancelled() {
                        return;
                    }
                    if cb_muted.load(Ordering::SeqCst) {
                        resampler.reset();
                        return;
                    }
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| (s as f32 / 32_768.0) - 1.0));
                    resampler.push_interleaved(&scratch, |frame| {
                        let _ = tx.try_send(frame);
                    });
                },
                err_fn,
                None,
            )
        }
        other => {
            return Err(VoiceError::Microphone(format!(
                "unsupported microphone sample format {other:?} on '{device_name}'"
            )));
        }
    }
    .map_err(|e| {
        VoiceError::Microphone(format!(
            "failed to build microphone input stream on '{device_name}': {e}"
        ))
    })?;

    stream.play().map_err(|e| {
        VoiceError::Microphone(format!(
            "failed to start microphone input stream on '{device_name}': {e}"
        ))
    })?;

    let worker_cancel = cancel.clone();
    let worker_kill = kill_switch;
    let worker = std::thread::Builder::new()
        .name("palito-dive-voice".into())
        .spawn(move || -> VoiceResult<()> {
            while !worker_cancel.is_cancelled() && !worker_kill.is_cancelled() {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(frame) => {
                        if worker_cancel.is_cancelled() || worker_kill.is_cancelled() {
                            break;
                        }
                        let event = {
                            let mut ctrl = controller
                                .lock()
                                .expect("voice controller lock poisoned");
                            ctrl.process_pcm_frame(&frame)?
                        };
                        on_event(event);
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            Ok(())
        })
        .map_err(|e| VoiceError::Microphone(format!("failed to spawn voice worker thread: {e}")))?;

    Ok(MicCaptureHandle {
        device_name,
        input_sample_rate,
        input_channels,
        stream,
        cancel,
        worker: Some(worker),
    })
}
