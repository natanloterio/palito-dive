//! Modular local voice pipeline: CPU VAD, mic mute/unmute toggle, barge-in preemption,
//! STT transcription routing into [`DiveSession`], and optional TTS spoken confirmation.

use crate::agent::{AgentError, DiveSession, SessionReport};
#[cfg(feature = "mic")]
use crate::os::KillSwitchFlag;
use crate::os::OsError;
use palito::audio::{AudioFrame, SttTranscript, TtsRequest, VadConfig, VadDetector, VadEvent};
use palito::manager::{CancelFlag, ManagerError, SttClient, TtsClient};
use std::collections::VecDeque;
#[cfg(feature = "mic")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use thiserror::Error;

/// Target sample rate (16 kHz) for local CPU VAD and STT transcription.
pub const VOICE_SAMPLE_RATE_HZ: u32 = 16_000;
/// Samples per 20 ms mono frame at [`VOICE_SAMPLE_RATE_HZ`] (320 samples).
pub const VOICE_FRAME_SAMPLES: usize = 320;
/// Exact 30-second 16 kHz PCM window (`480,000` samples -> `3000` mel frames -> `1500` encoder frames)
/// required by OpenAI Whisper's positional embeddings so short utterances do not trigger `<|nospeech|>`.
pub const WHISPER_CHUNK_SAMPLES: usize = (VOICE_SAMPLE_RATE_HZ as usize) * 30;

/// Compute the adaptive VAD energy threshold from calibrated ambient room RMS.
///
/// Scales by `2.4x` above `ambient_rms` with a `0.015` quiet-room floor and `0.25` ceiling so
/// high-gain USB/webcam microphones (`ambient_rms ~ 0.03–0.06`) do not clamp too low and latch
/// VAD open on room fan noise.
pub fn compute_adaptive_vad_threshold(ambient_rms: f32) -> f32 {
    let clean = if ambient_rms.is_finite() && ambient_rms > 0.0 {
        ambient_rms
    } else {
        0.0
    };
    (clean * 2.4).clamp(0.015, 0.25)
}

/// Prepare a captured 16 kHz mono utterance for Whisper STT:
/// 1. Removes any residual DC offset across the utterance,
/// 2. Peak-normalizes quiet microphone captures (`peak > 0.005`, up to `12x` gain) to `0.85`,
/// 3. Pads (with trailing `0.0` silence) or trims to [`WHISPER_CHUNK_SAMPLES`] (`30.0s`).
pub fn prepare_whisper_pcm(raw_pcm: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; WHISPER_CHUNK_SAMPLES];
    let copy_len = raw_pcm.len().min(WHISPER_CHUNK_SAMPLES);
    if copy_len == 0 {
        return out;
    }

    let mut sum = 0.0f64;
    for (dst, &src) in out[..copy_len].iter_mut().zip(&raw_pcm[..copy_len]) {
        let s = sanitize_pcm_sample(src);
        *dst = s;
        sum += f64::from(s);
    }
    let mean = (sum / copy_len as f64) as f32;

    let mut peak = 0.0f32;
    for s in &mut out[..copy_len] {
        *s -= mean;
        peak = peak.max(s.abs());
    }

    if peak > 0.005 {
        let gain = (0.85 / peak).min(12.0);
        for s in &mut out[..copy_len] {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }

    out
}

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
    #[error("audio playback error: {0}")]
    Playback(String),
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

    /// Streams PCM [`AudioFrame`] chunks for `text` into an [`AudioOutputSink`], resampling
    /// and channel-adapting to the sink's native format and immediately aborting (`<10 ms`)
    /// if a voice barge-in cancels the active TTS [`CancelFlag`].
    pub fn speak_to_sink<S: AudioOutputSink + ?Sized>(
        &self,
        text: &str,
        sink: &mut S,
    ) -> VoiceResult<TtsPlaybackReport> {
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
        play_tts_stream_to_sink(tts, request, cancel, sink)
    }

    /// Streams PCM [`AudioFrame`] chunks for `text` directly to the system default `cpal`
    /// audio output device, aborting immediately (`<10 ms`) on barge-in.
    #[cfg(feature = "mic")]
    pub fn speak_live(&self, text: &str) -> VoiceResult<TtsPlaybackReport> {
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
        play_tts_stream(tts, request, cancel)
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
                let whisper_pcm = prepare_whisper_pcm(&pcm);
                let transcript = self.stt.transcribe(&whisper_pcm, CancelFlag::new())?;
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

/// Stateful streaming downmixer + linear resampler + 1st-order high-pass DC blocker that converts
/// arbitrary interleaved multi-channel `f32` PCM audio into fixed-size mono 16 kHz frames for
/// [`VoiceController`].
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
    dc_initialized: bool,
    dc_prev_x: f32,
    dc_prev_y: f32,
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
            dc_initialized: false,
            dc_prev_x: 0.0,
            dc_prev_y: 0.0,
        }
    }

    #[inline]
    fn filter_dc(&mut self, sample: f32) -> f32 {
        // 1st-order high-pass DC blocker: y[n] = x[n] - x[n-1] + R * y[n-1]
        // At 16 kHz with R = 0.995, fc ~= 12.7 Hz: removes ADC DC bias & power-on capacitor drift
        // while preserving 100% of human speech (85 Hz - 8 kHz) and zero-crossing rate.
        const DC_POLE_R: f32 = 0.995;
        let x = if sample.is_finite() { sample } else { 0.0 };
        if !self.dc_initialized {
            self.dc_initialized = true;
            self.dc_prev_x = x;
            self.dc_prev_y = 0.0;
            return 0.0;
        }
        let y = x - self.dc_prev_x + DC_POLE_R * self.dc_prev_y;
        self.dc_prev_x = x;
        self.dc_prev_y = y;
        y.clamp(-1.0, 1.0)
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

        let prev_out_len = self.out_buf.len();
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

        for i in prev_out_len..self.out_buf.len() {
            let s = self.out_buf[i];
            self.out_buf[i] = self.filter_dc(s);
        }

        while self.out_buf.len() >= self.frame_samples {
            let frame: Vec<f32> = self.out_buf.drain(..self.frame_samples).collect();
            on_frame(frame);
        }
    }

    /// Clear all buffered samples and reset fractional phase and DC-blocker state.
    pub fn reset(&mut self) {
        self.src_pos = 0.0;
        self.mono_buf.clear();
        self.out_buf.clear();
        self.dc_initialized = false;
        self.dc_prev_x = 0.0;
        self.dc_prev_y = 0.0;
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

/// Compute the normalized RMS audio level in `[0.0, 1.0]` for a mono PCM chunk.
///
/// Computes `(sum(x^2) / n).sqrt()`, applies gentle speech-friendly gain (`* 4.0`),
/// and clamps to `[0.0, 1.0]` for driving a live VU meter.
pub fn compute_rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples
        .iter()
        .map(|&s| {
            let x = sanitize_pcm_sample(s);
            x * x
        })
        .sum();
    let rms = (sum_sq / samples.len() as f32).sqrt();
    (rms * 4.0).clamp(0.0, 1.0)
}

/// Start live microphone capture via `cpal`, downmix and resample incoming audio to mono
/// 16 kHz `f32` PCM frames (320 samples / 20 ms), and deliver each frame to `on_frame` on a
/// background worker thread.
///
/// Each 16 kHz PCM chunk computes its RMS level (`(sum(x^2)/n).sqrt()`, scaled/clamped to
/// `[0.0, 1.0]`) and writes `f32::to_bits` to `mic_level` when provided. When `mic_muted`
/// is `Some` and set to `true`, `mic_level` is updated to `0.0` and samples are not fed to
/// `on_frame`.
#[cfg(feature = "mic")]
pub fn start_mic_capture_frames<F>(
    cancel: CancelFlag,
    kill_switch: KillSwitchFlag,
    mic_muted: Option<Arc<AtomicBool>>,
    mic_level: Option<Arc<AtomicU32>>,
    mut on_frame: F,
) -> VoiceResult<MicCaptureHandle>
where
    F: FnMut(Vec<f32>) + Send + 'static,
{
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::mpsc::{self, RecvTimeoutError};

    let host = cpal::default_host();
    let device = host.default_input_device().ok_or_else(|| {
        VoiceError::Microphone(
            "no default input microphone device found (check PulseAudio/PipeWire/ALSA input)".into(),
        )
    })?;
    let device_name = device.name().unwrap_or_else(|_| "default".to_string());
    let supported_config = device.default_input_config().map_err(|e| {
        VoiceError::Microphone(format!(
            "failed to query default input config for '{device_name}': {e}"
        ))
    })?;

    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let input_sample_rate = stream_config.sample_rate.0;
    let input_channels = stream_config.channels;

    // Bounded channel (~5 seconds of 20 ms frames) keeps the real-time audio callback non-blocking.
    let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(256);

    let err_device = device_name.clone();
    let err_fn = move |err: cpal::StreamError| {
        eprintln!(
            "[{}] [palito-dive] microphone stream error on '{err_device}': {err}",
            crate::log_ts()
        );
    };

    let cb_cancel = cancel.clone();
    let cb_kill = kill_switch.clone();
    let cb_muted = mic_muted.clone();
    let cb_level = mic_level.clone();
    let mut resampler = PcmResampler::to_voice_16k(input_sample_rate, input_channels as usize);

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                if cb_cancel.is_cancelled() || cb_kill.is_cancelled() {
                    if let Some(lvl) = &cb_level {
                        lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                    }
                    return;
                }
                if cb_muted.as_ref().is_some_and(|m| m.load(Ordering::SeqCst)) {
                    if let Some(lvl) = &cb_level {
                        lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                    }
                    resampler.reset();
                    return;
                }
                resampler.push_interleaved(data, |frame| {
                    if let Some(lvl) = &cb_level {
                        lvl.store(compute_rms_level(&frame).to_bits(), Ordering::Relaxed);
                    }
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
                        if let Some(lvl) = &cb_level {
                            lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                        }
                        return;
                    }
                    if cb_muted.as_ref().is_some_and(|m| m.load(Ordering::SeqCst)) {
                        if let Some(lvl) = &cb_level {
                            lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                        }
                        resampler.reset();
                        return;
                    }
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| s as f32 / 32_768.0));
                    resampler.push_interleaved(&scratch, |frame| {
                        if let Some(lvl) = &cb_level {
                            lvl.store(compute_rms_level(&frame).to_bits(), Ordering::Relaxed);
                        }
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
                        if let Some(lvl) = &cb_level {
                            lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                        }
                        return;
                    }
                    if cb_muted.as_ref().is_some_and(|m| m.load(Ordering::SeqCst)) {
                        if let Some(lvl) = &cb_level {
                            lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
                        }
                        resampler.reset();
                        return;
                    }
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| (s as f32 / 32_768.0) - 1.0));
                    resampler.push_interleaved(&scratch, |frame| {
                        if let Some(lvl) = &cb_level {
                            lvl.store(compute_rms_level(&frame).to_bits(), Ordering::Relaxed);
                        }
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
    let worker_muted = mic_muted;
    let worker_level = mic_level;
    let worker = std::thread::Builder::new()
        .name("palito-dive-voice".into())
        .spawn(move || -> VoiceResult<()> {
            while !worker_cancel.is_cancelled() && !worker_kill.is_cancelled() {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(frame) => {
                        if worker_cancel.is_cancelled() || worker_kill.is_cancelled() {
                            break;
                        }
                        if worker_muted
                            .as_ref()
                            .is_some_and(|m| m.load(Ordering::SeqCst))
                        {
                            continue;
                        }
                        on_frame(frame);
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            if let Some(lvl) = &worker_level {
                lvl.store(0.0f32.to_bits(), Ordering::Relaxed);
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

/// Start live microphone capture via `cpal`, downmix and resample incoming audio to mono
/// 16 kHz `f32` PCM frames (320 samples / 20 ms), report RMS levels to `mic_level`, and
/// feed frames into [`VoiceController`].
#[cfg(feature = "mic")]
pub fn start_mic_capture_with_meter<F>(
    controller: Arc<Mutex<VoiceController>>,
    cancel: CancelFlag,
    kill_switch: KillSwitchFlag,
    mic_muted: Option<Arc<AtomicBool>>,
    mic_level: Option<Arc<AtomicU32>>,
    mut on_event: F,
) -> VoiceResult<MicCaptureHandle>
where
    F: FnMut(VoiceTurnEvent) + Send + 'static,
{
    let effective_muted = mic_muted.unwrap_or_else(|| {
        controller
            .lock()
            .expect("voice controller lock poisoned")
            .mic_muted_flag()
    });
    let worker_muted = Arc::clone(&effective_muted);

    start_mic_capture_frames(
        cancel,
        kill_switch,
        Some(effective_muted),
        mic_level,
        move |frame| {
            let muted = worker_muted.load(Ordering::SeqCst);
            let event = {
                let mut ctrl = controller
                    .lock()
                    .expect("voice controller lock poisoned");
                if ctrl.is_mic_muted() != muted {
                    ctrl.set_mic_muted(muted);
                }
                match ctrl.process_pcm_frame(&frame) {
                    Ok(ev) => ev,
                    Err(err) => {
                        eprintln!("[palito-dive] voice frame processing error: {err}");
                        return;
                    }
                }
            };
            on_event(event);
        },
    )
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
    on_event: F,
) -> VoiceResult<MicCaptureHandle>
where
    F: FnMut(VoiceTurnEvent) + Send + 'static,
{
    start_mic_capture_with_meter(controller, cancel, kill_switch, None, None, on_event)
}

#[inline]
fn sanitize_pcm_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Stateful linear resampler and channel adapter that converts mono [`AudioFrame`] PCM
/// (`[-1.0, 1.0]`) into interleaved `f32` PCM matching an [`AudioOutputSink`]'s native
/// sample rate and channel count.
#[derive(Debug, Clone)]
pub struct OutputPcmAdapter {
    target_sample_rate: u32,
    target_channels: usize,
    last_src_rate: Option<u32>,
    ratio: f64,
    src_pos: f64,
    mono_buf: Vec<f32>,
}

impl OutputPcmAdapter {
    /// Create an adapter targeting `target_sample_rate` Hz and `target_channels` interleaved channels.
    pub fn new(target_sample_rate: u32, target_channels: u16) -> Self {
        Self {
            target_sample_rate: target_sample_rate.max(1),
            target_channels: (target_channels as usize).max(1),
            last_src_rate: None,
            ratio: 1.0,
            src_pos: 0.0,
            mono_buf: Vec::new(),
        }
    }

    /// Convert a mono [`AudioFrame`] into interleaved `f32` samples clamped to `[-1.0, 1.0]`.
    pub fn adapt_frame(&mut self, frame: &AudioFrame) -> Vec<f32> {
        if frame.pcm.is_empty() {
            return Vec::new();
        }

        let src_rate = frame.sample_rate_hz.max(1);
        if self.last_src_rate != Some(src_rate) {
            self.last_src_rate = Some(src_rate);
            self.ratio = src_rate as f64 / self.target_sample_rate as f64;
            self.src_pos = 0.0;
            self.mono_buf.clear();
        }

        let channels = self.target_channels;
        if src_rate == self.target_sample_rate {
            let mut out = Vec::with_capacity(frame.pcm.len() * channels);
            for &s in frame.pcm.iter() {
                let sample = sanitize_pcm_sample(s);
                for _ in 0..channels {
                    out.push(sample);
                }
            }
            return out;
        }

        self.mono_buf
            .extend(frame.pcm.iter().map(|&s| sanitize_pcm_sample(s)));
        let len = self.mono_buf.len() as f64;
        let est_mono = ((len / self.ratio).ceil() as usize).saturating_add(1);
        let mut out = Vec::with_capacity(est_mono * channels);

        while self.src_pos + 1.0 < len {
            let idx = self.src_pos as usize;
            let frac = (self.src_pos - idx as f64) as f32;
            let s0 = self.mono_buf[idx];
            let s1 = self.mono_buf[idx + 1];
            let sample = sanitize_pcm_sample(s0 + (s1 - s0) * frac);
            for _ in 0..channels {
                out.push(sample);
            }
            self.src_pos += self.ratio;
        }

        let consumed = (self.src_pos.floor() as usize).min(self.mono_buf.len());
        if consumed > 0 {
            self.mono_buf.drain(..consumed);
            self.src_pos -= consumed as f64;
        }

        out
    }

    /// Flush any remaining tail sample held for linear interpolation at end-of-stream.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.mono_buf.is_empty() {
            self.src_pos = 0.0;
            return Vec::new();
        }

        let channels = self.target_channels;
        let len = self.mono_buf.len() as f64;
        let last_idx = self.mono_buf.len() - 1;
        let mut out = Vec::new();

        while self.src_pos < len {
            let idx = (self.src_pos as usize).min(last_idx);
            let next_idx = (idx + 1).min(last_idx);
            let frac = (self.src_pos - idx as f64) as f32;
            let s0 = self.mono_buf[idx];
            let s1 = self.mono_buf[next_idx];
            let sample = sanitize_pcm_sample(s0 + (s1 - s0) * frac);
            for _ in 0..channels {
                out.push(sample);
            }
            self.src_pos += self.ratio;
        }

        self.mono_buf.clear();
        self.src_pos = 0.0;
        out
    }

    /// Reset internal resampling state.
    pub fn reset(&mut self) {
        self.last_src_rate = None;
        self.ratio = 1.0;
        self.src_pos = 0.0;
        self.mono_buf.clear();
    }
}

/// Headless abstraction over a PCM audio output sink for TTS playback.
///
/// Implementations receive interleaved `f32` PCM samples already adapted to
/// `sample_rate_hz()` and `channels()` in `[-1.0, 1.0]`, and must support immediate
/// non-blocking abort (`<10 ms`) when barge-in or cancellation occurs.
pub trait AudioOutputSink {
    /// Native output sample rate in Hz (e.g., 48_000).
    fn sample_rate_hz(&self) -> u32;

    /// Native output channel count (e.g., 1 for mono, 2 for stereo).
    fn channels(&self) -> u16;

    /// Enqueue interleaved `f32` PCM samples for playback, returning the number of
    /// interleaved samples accepted. Implementations must return promptly (`<10 ms`)
    /// and abort if `cancel` is triggered while waiting for buffer space.
    fn write_interleaved(&mut self, samples: &[f32], cancel: &CancelFlag) -> VoiceResult<usize>;

    /// Immediately stop playback and discard any queued/buffered audio (`<10 ms`).
    fn abort(&mut self);

    /// Wait for queued samples to finish playing, aborting immediately (`<10 ms`) if
    /// `cancel` is triggered.
    fn drain(&mut self, cancel: &CancelFlag) -> VoiceResult<()>;
}

#[derive(Debug)]
struct MockAudioOutputState {
    played_samples: Vec<f32>,
    chunks_written: usize,
    aborted: bool,
    abort_count: usize,
    drained: bool,
}

/// Headless, thread-safe mock [`AudioOutputSink`] for unit-testing TTS resampling,
/// channel adaptation, and `<10 ms` barge-in abort behavior without audio hardware.
#[derive(Clone, Debug)]
pub struct MockAudioOutputSink {
    sample_rate_hz: u32,
    channels: u16,
    per_write_delay: Duration,
    state: Arc<(Mutex<MockAudioOutputState>, Condvar)>,
}

impl MockAudioOutputSink {
    /// Create a zero-latency mock sink with the given sample rate and channel count.
    pub fn new(sample_rate_hz: u32, channels: u16) -> Self {
        Self::with_write_delay(sample_rate_hz, channels, Duration::ZERO)
    }

    /// Create a mock sink that paces each `write_interleaved` call by `per_write_delay`
    /// (checked at 1 ms granularity against `CancelFlag`) to simulate real-time playback.
    pub fn with_write_delay(
        sample_rate_hz: u32,
        channels: u16,
        per_write_delay: Duration,
    ) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.max(1),
            channels: channels.max(1),
            per_write_delay,
            state: Arc::new((
                Mutex::new(MockAudioOutputState {
                    played_samples: Vec::new(),
                    chunks_written: 0,
                    aborted: false,
                    abort_count: 0,
                    drained: false,
                }),
                Condvar::new(),
            )),
        }
    }

    /// Snapshot of all interleaved `f32` samples written to this sink.
    pub fn played_samples(&self) -> Vec<f32> {
        let (lock, _) = &*self.state;
        lock.lock()
            .expect("mock audio sink lock poisoned")
            .played_samples
            .clone()
    }

    /// Number of non-empty `write_interleaved` calls accepted by this sink.
    pub fn chunks_written(&self) -> usize {
        let (lock, _) = &*self.state;
        lock.lock()
            .expect("mock audio sink lock poisoned")
            .chunks_written
    }

    /// Returns `true` if `abort()` was called on this sink.
    pub fn is_aborted(&self) -> bool {
        let (lock, _) = &*self.state;
        lock.lock()
            .expect("mock audio sink lock poisoned")
            .aborted
    }

    /// Number of times `abort()` was invoked on this sink.
    pub fn abort_count(&self) -> usize {
        let (lock, _) = &*self.state;
        lock.lock()
            .expect("mock audio sink lock poisoned")
            .abort_count
    }

    /// Returns `true` if `drain()` completed without cancellation.
    pub fn is_drained(&self) -> bool {
        let (lock, _) = &*self.state;
        lock.lock()
            .expect("mock audio sink lock poisoned")
            .drained
    }

    /// Block until at least one chunk has been written to this sink or `timeout` elapses.
    pub fn wait_until_playing(&self, timeout: Duration) -> bool {
        let (lock, cvar) = &*self.state;
        let guard = lock.lock().expect("mock audio sink lock poisoned");
        let (guard, _) = cvar
            .wait_timeout_while(guard, timeout, |s| s.chunks_written == 0 && !s.aborted)
            .expect("mock audio sink condvar wait poisoned");
        guard.chunks_written > 0
    }
}

impl AudioOutputSink for MockAudioOutputSink {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn write_interleaved(&mut self, samples: &[f32], cancel: &CancelFlag) -> VoiceResult<usize> {
        if cancel.is_cancelled() {
            self.abort();
            return Ok(0);
        }
        if samples.is_empty() {
            return Ok(0);
        }

        {
            let (lock, cvar) = &*self.state;
            let mut st = lock.lock().expect("mock audio sink lock poisoned");
            st.played_samples.extend_from_slice(samples);
            st.chunks_written += 1;
            cvar.notify_all();
        }

        if !self.per_write_delay.is_zero() {
            let total_ms = self.per_write_delay.as_millis().max(1) as u64;
            for _ in 0..total_ms {
                if cancel.is_cancelled() {
                    self.abort();
                    return Ok(samples.len());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        Ok(samples.len())
    }

    fn abort(&mut self) {
        let (lock, cvar) = &*self.state;
        let mut st = lock.lock().expect("mock audio sink lock poisoned");
        st.aborted = true;
        st.abort_count += 1;
        cvar.notify_all();
    }

    fn drain(&mut self, cancel: &CancelFlag) -> VoiceResult<()> {
        if cancel.is_cancelled() {
            self.abort();
            return Ok(());
        }
        let (lock, _) = &*self.state;
        let mut st = lock.lock().expect("mock audio sink lock poisoned");
        st.drained = true;
        Ok(())
    }
}

/// Synthesizes `request` via `tts` and streams resampled, channel-adapted PCM into `sink`,
/// immediately aborting playback (`<10 ms`) if `cancel` is triggered.
pub fn play_tts_stream_to_sink<S: AudioOutputSink + ?Sized>(
    tts: &TtsClient,
    request: TtsRequest,
    cancel: CancelFlag,
    sink: &mut S,
) -> VoiceResult<TtsPlaybackReport> {
    if cancel.is_cancelled() {
        sink.abort();
        return Ok(TtsPlaybackReport {
            chunks_played: 0,
            samples_played: 0,
            aborted_by_barge_in: true,
        });
    }

    let mut stream = match tts.synthesize_stream(request, cancel.clone()) {
        Ok(stream) => stream,
        Err(ManagerError::Cancelled) => {
            sink.abort();
            return Ok(TtsPlaybackReport {
                chunks_played: 0,
                samples_played: 0,
                aborted_by_barge_in: true,
            });
        }
        Err(err) => return Err(VoiceError::Manager(err)),
    };

    let mut adapter = OutputPcmAdapter::new(sink.sample_rate_hz(), sink.channels());
    let mut chunks_played = 0usize;
    let mut samples_played = 0usize;

    while let Some(item) = stream.next_frame() {
        match item {
            Ok(frame) => {
                if cancel.is_cancelled() {
                    stream.cancel();
                    sink.abort();
                    return Ok(TtsPlaybackReport {
                        chunks_played,
                        samples_played,
                        aborted_by_barge_in: true,
                    });
                }

                let adapted = adapter.adapt_frame(&frame);
                if !adapted.is_empty() {
                    let written = sink.write_interleaved(&adapted, &cancel)?;
                    samples_played += written;
                }
                chunks_played += 1;

                if cancel.is_cancelled() {
                    stream.cancel();
                    sink.abort();
                    return Ok(TtsPlaybackReport {
                        chunks_played,
                        samples_played,
                        aborted_by_barge_in: true,
                    });
                }
            }
            Err(palito::Error::Cancelled) => {
                sink.abort();
                return Ok(TtsPlaybackReport {
                    chunks_played,
                    samples_played,
                    aborted_by_barge_in: true,
                });
            }
            Err(err) => {
                sink.abort();
                return Err(VoiceError::Audio(err));
            }
        }
    }

    if cancel.is_cancelled() {
        sink.abort();
        return Ok(TtsPlaybackReport {
            chunks_played,
            samples_played,
            aborted_by_barge_in: true,
        });
    }

    let tail = adapter.flush();
    if !tail.is_empty() {
        let written = sink.write_interleaved(&tail, &cancel)?;
        samples_played += written;
    }

    sink.drain(&cancel)?;
    let aborted = cancel.is_cancelled();
    if aborted {
        sink.abort();
    }

    Ok(TtsPlaybackReport {
        chunks_played,
        samples_played,
        aborted_by_barge_in: aborted,
    })
}

/// Real-time `cpal` audio output sink that opens the system default output device and
/// plays interleaved `f32` PCM with `<10 ms` barge-in abort latency.
#[cfg(feature = "mic")]
struct CpalAudioOutputSink {
    sample_rate_hz: u32,
    channels: u16,
    max_buffer_samples: usize,
    queue: Arc<Mutex<VecDeque<f32>>>,
    aborted: Arc<AtomicBool>,
    stream: cpal::Stream,
}

#[cfg(feature = "mic")]
impl CpalAudioOutputSink {
    fn open_default(cancel: CancelFlag) -> VoiceResult<Self> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        let host = cpal::default_host();
        let device = host.default_output_device().ok_or_else(|| {
            VoiceError::Playback(
                "no default audio output device found (check PulseAudio/PipeWire/ALSA output)"
                    .into(),
            )
        })?;
        let device_name = device.name().unwrap_or_else(|_| "default".to_string());
        let supported_config = device.default_output_config().map_err(|e| {
            VoiceError::Playback(format!(
                "failed to query default output config for '{device_name}': {e}"
            ))
        })?;

        let sample_format = supported_config.sample_format();
        let stream_config: cpal::StreamConfig = supported_config.into();
        let sample_rate_hz = stream_config.sample_rate.0.max(1);
        let channels = stream_config.channels.max(1);

        // ~200 ms bounded queue keeps memory small and drain/abort responsive.
        let max_buffer_samples =
            ((sample_rate_hz as usize) * (channels as usize) / 5).max(4096);
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(
            max_buffer_samples,
        )));
        let aborted = Arc::new(AtomicBool::new(false));

        let err_device = device_name.clone();
        let err_fn = move |err: cpal::StreamError| {
            eprintln!("[palito-dive] audio output stream error on '{err_device}': {err}");
        };

        let cb_queue = Arc::clone(&queue);
        let cb_aborted = Arc::clone(&aborted);
        let cb_cancel = cancel;

        let stream = match sample_format {
            cpal::SampleFormat::F32 => device.build_output_stream(
                &stream_config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    if cb_cancel.is_cancelled() || cb_aborted.load(Ordering::Acquire) {
                        data.fill(0.0);
                        if let Ok(mut q) = cb_queue.try_lock() {
                            q.clear();
                        }
                        return;
                    }
                    if let Ok(mut q) = cb_queue.try_lock() {
                        for slot in data.iter_mut() {
                            *slot = q.pop_front().unwrap_or(0.0);
                        }
                    } else {
                        data.fill(0.0);
                    }
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_output_stream(
                &stream_config,
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    if cb_cancel.is_cancelled() || cb_aborted.load(Ordering::Acquire) {
                        data.fill(0);
                        if let Ok(mut q) = cb_queue.try_lock() {
                            q.clear();
                        }
                        return;
                    }
                    if let Ok(mut q) = cb_queue.try_lock() {
                        for slot in data.iter_mut() {
                            let s = q.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
                            *slot = (s * 32_767.0) as i16;
                        }
                    } else {
                        data.fill(0);
                    }
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::U16 => device.build_output_stream(
                &stream_config,
                move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                    const SILENCE_U16: u16 = 32_768;
                    if cb_cancel.is_cancelled() || cb_aborted.load(Ordering::Acquire) {
                        data.fill(SILENCE_U16);
                        if let Ok(mut q) = cb_queue.try_lock() {
                            q.clear();
                        }
                        return;
                    }
                    if let Ok(mut q) = cb_queue.try_lock() {
                        for slot in data.iter_mut() {
                            let s = q.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
                            *slot = ((s * 0.5 + 0.5) * 65_535.0) as u16;
                        }
                    } else {
                        data.fill(SILENCE_U16);
                    }
                },
                err_fn,
                None,
            ),
            other => {
                return Err(VoiceError::Playback(format!(
                    "unsupported output sample format {other:?} on '{device_name}'"
                )));
            }
        }
        .map_err(|e| {
            VoiceError::Playback(format!(
                "failed to build audio output stream on '{device_name}': {e}"
            ))
        })?;

        stream.play().map_err(|e| {
            VoiceError::Playback(format!(
                "failed to start audio output stream on '{device_name}': {e}"
            ))
        })?;

        Ok(Self {
            sample_rate_hz,
            channels,
            max_buffer_samples,
            queue,
            aborted,
            stream,
        })
    }
}

#[cfg(feature = "mic")]
impl AudioOutputSink for CpalAudioOutputSink {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn write_interleaved(&mut self, samples: &[f32], cancel: &CancelFlag) -> VoiceResult<usize> {
        let mut written = 0usize;
        while written < samples.len() {
            if cancel.is_cancelled() || self.aborted.load(Ordering::Acquire) {
                self.abort();
                return Ok(written);
            }

            let pushed = {
                let mut q = self
                    .queue
                    .lock()
                    .expect("cpal audio output queue lock poisoned");
                let free = self.max_buffer_samples.saturating_sub(q.len());
                let to_push = free.min(samples.len() - written);
                q.extend(samples[written..written + to_push].iter().copied());
                to_push
            };

            if pushed > 0 {
                written += pushed;
            } else {
                // 2 ms poll keeps barge-in abort latency well under 10 ms.
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        Ok(written)
    }

    fn abort(&mut self) {
        use cpal::traits::StreamTrait;

        self.aborted.store(true, Ordering::Release);
        if let Ok(mut q) = self.queue.lock() {
            q.clear();
        }
        let _ = self.stream.pause();
    }

    fn drain(&mut self, cancel: &CancelFlag) -> VoiceResult<()> {
        loop {
            if cancel.is_cancelled() || self.aborted.load(Ordering::Acquire) {
                self.abort();
                return Ok(());
            }
            let is_empty = self
                .queue
                .lock()
                .expect("cpal audio output queue lock poisoned")
                .is_empty();
            if is_empty {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        // Allow the final audio hardware callback period (~10 ms) to finish cleanly
        // unless cancelled mid-tail.
        for _ in 0..5 {
            if cancel.is_cancelled() || self.aborted.load(Ordering::Acquire) {
                self.abort();
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }
}

#[cfg(feature = "mic")]
impl Drop for CpalAudioOutputSink {
    fn drop(&mut self) {
        use cpal::traits::StreamTrait;

        self.aborted.store(true, Ordering::Release);
        if let Ok(mut q) = self.queue.lock() {
            q.clear();
        }
        let _ = self.stream.pause();
    }
}

/// Opens the system default `cpal` audio output device, synthesizes `request` via `tts`,
/// resamples and channel-adapts incoming [`AudioFrame`] PCM (`[-1.0, 1.0]`), and plays it
/// in real time. Immediately stops playback (`<10 ms`) when `cancel` is triggered.
#[cfg(feature = "mic")]
pub fn play_tts_stream(
    tts: &TtsClient,
    request: TtsRequest,
    cancel: CancelFlag,
) -> VoiceResult<TtsPlaybackReport> {
    if cancel.is_cancelled() {
        return Ok(TtsPlaybackReport {
            chunks_played: 0,
            samples_played: 0,
            aborted_by_barge_in: true,
        });
    }

    let mut sink = CpalAudioOutputSink::open_default(cancel.clone())?;
    play_tts_stream_to_sink(tts, request, cancel, &mut sink)
}
