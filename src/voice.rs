//! Modular local voice pipeline: CPU VAD, mic mute/unmute toggle, barge-in preemption,
//! STT transcription routing into [`DiveSession`], and optional TTS spoken confirmation.

use crate::agent::{AgentError, DiveSession, SessionReport};
use crate::os::OsError;
use palito::audio::{AudioFrame, SttTranscript, TtsRequest, VadConfig, VadDetector, VadEvent};
use palito::manager::{CancelFlag, ManagerError, SttClient, TtsClient};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Errors returned by [`VoiceController`] or [`VoiceSpeaker`].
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
