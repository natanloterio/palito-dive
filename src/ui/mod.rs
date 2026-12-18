//! Always-on-top Floating Island GUI for `palito-dive`.
//!
//! Provides a thread-safe [`IslandSharedState`] unconditionally (so headless tests and
//! non-GUI builds can inspect and update island state) and a native pure-Rust
//! `eframe`/`egui` Floating Island pill window behind `#[cfg(feature = "gui")]`.

use crate::os::KillSwitchFlag;
use palito::manager::CancelFlag;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// Live model download / loading progress displayed inside the Floating Island pill.
#[derive(Clone, Debug, PartialEq)]
pub struct DownloadProgress {
    pub model_name: String,
    pub percent: f32,
    pub detail: String,
}

/// Immutable point-in-time snapshot rendered by the Floating Island pill.
#[derive(Debug, Clone, PartialEq)]
pub struct IslandSnapshot {
    pub status: String,
    pub recording_screen: bool,
    pub mic_active: bool,
    pub step_count: usize,
    pub last_action: String,
    pub download: Option<DownloadProgress>,
}

impl Default for IslandSnapshot {
    fn default() -> Self {
        Self {
            status: "Idle".to_string(),
            recording_screen: false,
            mic_active: false,
            step_count: 0,
            last_action: String::new(),
            download: None,
        }
    }
}

/// Thread-safe shared state between the `palito-dive` agent worker thread and
/// the main-thread Floating Island GUI window.
#[derive(Debug, Clone)]
pub struct IslandSharedState {
    snapshot: Arc<Mutex<IslandSnapshot>>,
    cancel: Arc<Mutex<CancelFlag>>,
    kill_switch: Option<KillSwitchFlag>,
    mic_muted: Arc<AtomicBool>,
    mic_level: Arc<AtomicU32>,
    should_close: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
    voice_transcribing: Arc<AtomicBool>,
    command_tx: Arc<Mutex<Option<Sender<String>>>>,
}

impl IslandSharedState {
    /// Create a new shared island state wired to `cancel`.
    pub fn new(cancel: CancelFlag) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(IslandSnapshot::default())),
            cancel: Arc::new(Mutex::new(cancel)),
            kill_switch: None,
            mic_muted: Arc::new(AtomicBool::new(false)),
            mic_level: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            should_close: Arc::new(AtomicBool::new(false)),
            busy: Arc::new(AtomicBool::new(false)),
            voice_transcribing: Arc::new(AtomicBool::new(false)),
            command_tx: Arc::new(Mutex::new(None)),
        }
    }

    /// Also trip an OS adapter [`KillSwitchFlag`] when the Kill Switch is pressed.
    pub fn with_kill_switch(mut self, kill_switch: KillSwitchFlag) -> Self {
        self.kill_switch = Some(kill_switch);
        self
    }

    /// Return a cloned snapshot of the current UI state.
    pub fn snapshot(&self) -> IslandSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Access the underlying [`CancelFlag`].
    pub fn cancel_flag(&self) -> CancelFlag {
        self.cancel
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| CancelFlag::new())
    }

    /// Replace the active [`CancelFlag`] with a fresh uncancelled flag and reset any
    /// attached [`KillSwitchFlag`]. Returns the fresh [`CancelFlag`].
    pub fn reset_cancel(&self) -> CancelFlag {
        let fresh = CancelFlag::new();
        if let Ok(mut guard) = self.cancel.lock() {
            *guard = fresh.clone();
        }
        if let Some(ks) = &self.kill_switch {
            ks.reset();
        }
        fresh
    }

    /// Attach a channel sender for interactive command submissions from the Floating Island.
    pub fn attach_command_sender(&self, tx: Sender<String>) {
        if let Ok(mut guard) = self.command_tx.lock() {
            *guard = Some(tx);
        }
    }

    /// Detach and drop the interactive command sender (closing the receiver channel).
    pub fn clear_command_sender(&self) {
        if let Ok(mut guard) = self.command_tx.lock() {
            *guard = None;
        }
    }

    /// Returns `true` when an interactive command sender is attached.
    pub fn has_command_sender(&self) -> bool {
        self.command_tx
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    /// Submit a non-empty command string to the attached interactive worker channel.
    /// If an instruction is currently executing (`is_busy() == true`), cancels the active
    /// session's [`CancelFlag`] immediately so voice/text barge-in preempts the running turn
    /// without tripping the permanent OS kill switch.
    /// Returns `true` if the command was delivered cleanly.
    pub fn submit_command(&self, cmd: String) -> bool {
        let trimmed = cmd.trim();
        if trimmed.is_empty() {
            return false;
        }
        // Snapshot the running turn's CancelFlag *before* sending on `tx` so that if the
        // worker immediately dequeues `cmd` and calls `reset_cancel()` for the new turn,
        // we only ever cancel the previous turn's flag — never the newly submitted turn's flag.
        let prev_cancel = self.is_busy().then(|| self.cancel_flag());
        if let Ok(guard) = self.command_tx.lock() {
            if let Some(tx) = guard.as_ref() {
                if tx.send(trimmed.to_string()).is_ok() {
                    if let Some(flag) = prev_cancel {
                        flag.cancel();
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` while an instruction or active session is executing.
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::SeqCst)
    }

    /// Mark whether an instruction is currently executing.
    pub fn set_busy(&self, busy: bool) {
        self.busy.store(busy, Ordering::SeqCst);
    }

    /// Mark the start of an STT voice transcription pass. If an agent turn is currently
    /// executing (`is_busy() == true`), immediately cancels the active turn's [`CancelFlag`]
    /// so any in-flight VLM request yields the GPU scheduler to Whisper right away without
    /// tripping the permanent OS kill switch. Returns `true` if a busy turn was preempted.
    pub fn begin_voice_transcription(&self) -> bool {
        self.voice_transcribing.store(true, Ordering::Release);
        if self.is_busy() {
            self.cancel_flag().cancel();
            return true;
        }
        false
    }

    /// Mark completion of an STT voice transcription pass.
    pub fn finish_voice_transcription(&self) {
        self.voice_transcribing.store(false, Ordering::Release);
    }

    /// Returns `true` while an STT voice transcription pass is actively running.
    pub fn is_voice_transcribing(&self) -> bool {
        self.voice_transcribing.load(Ordering::Acquire)
    }

    /// Update the live status line shown on the Floating Island.
    pub fn set_status(&self, status: impl Into<String>) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.status = status.into();
        }
    }

    /// Set the active model download/loading progress bar state, clamping `percent` to `[0.0, 100.0]`.
    pub fn set_download_progress(
        &self,
        model_name: impl Into<String>,
        percent: f32,
        detail: impl Into<String>,
    ) {
        let clamped = if percent.is_finite() {
            percent.clamp(0.0, 100.0)
        } else {
            0.0
        };
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.download = Some(DownloadProgress {
                model_name: model_name.into(),
                percent: clamped,
                detail: detail.into(),
            });
        }
    }

    /// Clear the active model download/loading progress bar.
    pub fn clear_download_progress(&self) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.download = None;
        }
    }

    /// Update the active step count and last executed action summary.
    pub fn set_step(&self, step_count: usize, last_action: impl Into<String>) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.step_count = step_count;
            guard.last_action = last_action.into();
        }
    }

    /// Update whether screen recording/capture is currently active.
    pub fn set_recording_screen(&self, active: bool) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.recording_screen = active;
        }
    }

    /// Update whether the microphone privacy indicator is active.
    pub fn set_mic_active(&self, active: bool) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.mic_active = active;
        }
    }

    /// Returns `true` when the microphone is muted via the Floating Island toggle.
    pub fn is_mic_muted(&self) -> bool {
        self.mic_muted.load(Ordering::SeqCst)
    }

    /// Returns a shared atomic handle to the microphone mute flag.
    pub fn mic_muted_atomic(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.mic_muted)
    }

    /// Explicitly set the microphone mute state.
    pub fn set_mic_muted(&self, muted: bool) {
        self.mic_muted.store(muted, Ordering::SeqCst);
        if muted {
            self.set_mic_level(0.0);
        }
        if let Ok(mut guard) = self.snapshot.lock() {
            if muted {
                guard.mic_active = false;
            }
        }
    }

    /// Toggle microphone mute and return the new mute state (`true` = muted).
    pub fn toggle_mic_muted(&self) -> bool {
        let prev = self.mic_muted.fetch_xor(true, Ordering::SeqCst);
        let now_muted = !prev;
        if now_muted {
            self.set_mic_level(0.0);
        }
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.mic_active = !now_muted;
        }
        now_muted
    }

    /// Update the live microphone VU/RMS level, clamped to `[0.0, 1.0]`.
    pub fn set_mic_level(&self, level: f32) {
        let clamped = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.mic_level.store(clamped.to_bits(), Ordering::Relaxed);
    }

    /// Read the current live microphone VU/RMS level in `[0.0, 1.0]`.
    pub fn mic_level(&self) -> f32 {
        let raw = f32::from_bits(self.mic_level.load(Ordering::Relaxed));
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Returns a shared atomic handle storing the live microphone VU/RMS level (`f32::to_bits`).
    pub fn mic_level_atomic(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.mic_level)
    }

    /// Trigger the emergency Kill Switch: cancels [`CancelFlag`] (and any attached
    /// [`KillSwitchFlag`]) immediately and updates the status label.
    pub fn trigger_kill_switch(&self) {
        self.cancel_flag().cancel();
        if let Some(ks) = &self.kill_switch {
            ks.cancel();
        }
        self.set_mic_level(0.0);
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.status = "STOPPED (Kill Switch)".to_string();
            guard.recording_screen = false;
            guard.mic_active = false;
        }
    }

    /// Returns `true` if cancellation has been triggered.
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag().is_cancelled()
            || self
                .kill_switch
                .as_ref()
                .is_some_and(KillSwitchFlag::is_cancelled)
    }

    /// Request the Floating Island window to close cleanly.
    pub fn request_close(&self) {
        self.should_close.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once [`Self::request_close`] has been called.
    pub fn should_close(&self) -> bool {
        self.should_close.load(Ordering::SeqCst)
    }

    /// Start a voice transcription pass and return an RAII [`VoiceTranscriptionGuard`]
    /// that guarantees `finish_voice_transcription()` is called even on unwind.
    pub fn start_voice_transcription_guard(&self) -> VoiceTranscriptionGuard {
        let _ = self.begin_voice_transcription();
        VoiceTranscriptionGuard {
            state: self.clone(),
        }
    }
}

/// RAII guard clearing [`IslandSharedState::is_voice_transcribing`] on drop.
pub struct VoiceTranscriptionGuard {
    state: IslandSharedState,
}

impl Drop for VoiceTranscriptionGuard {
    fn drop(&mut self) {
        self.state.finish_voice_transcription();
    }
}

/// Launch the compact, always-on-top, borderless Floating Island pill window on the
/// **main thread** (required by Wayland/winit event loops).
#[cfg(feature = "gui")]
pub fn run_floating_island_window(state: IslandSharedState) -> Result<(), String> {
    use eframe::egui;

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("palito-dive")
            .with_decorations(false)
            .with_transparent(true)
            .with_window_level(egui::WindowLevel::AlwaysOnTop)
            .with_inner_size([600.0, 64.0])
            .with_min_inner_size([540.0, 56.0])
            .with_resizable(false),
        ..Default::default()
    };

    eframe::run_native(
        "palito-dive",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(FloatingIslandApp {
                state,
                input_text: String::new(),
                escape_detector: crate::os::DoubleEscapeDetector::new(
                    std::time::Duration::from_secs(1),
                ),
            }))
        }),
    )
    .map_err(|err| format!("Floating Island window failed: {err}"))
}

#[cfg(feature = "gui")]
struct FloatingIslandApp {
    state: IslandSharedState,
    input_text: String,
    escape_detector: crate::os::DoubleEscapeDetector,
}

#[cfg(feature = "gui")]
impl eframe::App for FloatingIslandApp {
    fn clear_color(&self, _visuals: &eframe::egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn update(&mut self, ctx: &eframe::egui::Context, _frame: &mut eframe::Frame) {
        use eframe::egui::{self, Color32, RichText, Rounding, Sense, Stroke, Vec2};
        use std::time::Duration;

        if self.state.should_close() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        let snap = self.state.snapshot();
        let muted = self.state.is_mic_muted();
        let cancelled = self.state.is_cancelled();
        let busy = self.state.is_busy();
        let interactive = self.state.has_command_sender();

        // Poll shared state regularly (~30 fps when mic is active or a model download
        // is in progress so the VU meter / progress bar animate smoothly; 10 fps
        // otherwise to avoid unnecessary idle wakeups).
        let repaint_interval = if snap.mic_active || snap.download.is_some() {
            Duration::from_millis(33)
        } else {
            Duration::from_millis(100)
        };
        ctx.request_repaint_after(repaint_interval);

        let pill_frame = egui::Frame::none()
            .fill(Color32::from_rgba_unmultiplied(18, 20, 26, 242))
            .stroke(Stroke::new(
                1.0,
                if cancelled {
                    Color32::from_rgb(220, 53, 69)
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 36)
                },
            ))
            .rounding(Rounding::same(30.0))
            .inner_margin(egui::Margin::symmetric(12.0, 8.0));

        let mut input_focused = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::TRANSPARENT))
            .show(ctx, |ui| {
                let outer_rect = ui.available_rect_before_wrap();
                let drag_resp = ui.interact(
                    outer_rect,
                    ui.id().with("island_drag_surface"),
                    Sense::drag(),
                );
                if drag_resp.drag_started() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }

                pill_frame.show(ui, |ui| {
                    ui.set_min_size(Vec2::new(576.0, 44.0));
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;

                        // Privacy indicator dot (red when recording screen/mic, green when idle,
                        // pulsing subtly while active).
                        let dot_active = snap.recording_screen || (snap.mic_active && !muted);
                        let t = ctx.input(|i| i.time);
                        let pulse = if dot_active {
                            0.65 + 0.35 * ((t * 3.5).sin() as f32 * 0.5 + 0.5)
                        } else {
                            1.0
                        };
                        let dot_color = if cancelled {
                            Color32::from_rgb(130, 136, 148)
                        } else if dot_active {
                            Color32::from_rgba_unmultiplied(
                                239,
                                68,
                                68,
                                (pulse * 255.0) as u8,
                            )
                        } else {
                            Color32::from_rgb(34, 197, 94)
                        };
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_rect.center(), 4.5, dot_color);

                        // "palito-dive" badge
                        egui::Frame::none()
                            .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 18))
                            .rounding(Rounding::same(10.0))
                            .inner_margin(egui::Margin::symmetric(7.0, 2.0))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("palito-dive")
                                        .strong()
                                        .size(11.0)
                                        .color(Color32::from_rgb(235, 240, 248)),
                                );
                            });

                        // Compact single-line command input + "Go" button (hidden while a
                        // model download progress bar occupies the center of the pill).
                        if snap.download.is_none() {
                            let can_input = interactive && !busy;
                            let input_resp = ui.add_enabled(
                                can_input,
                                egui::TextEdit::singleline(&mut self.input_text)
                                    .hint_text("Type a command...")
                                    .desired_width(148.0),
                            );
                            input_focused = input_resp.has_focus() || input_resp.lost_focus();
                            let enter_pressed = can_input
                                && input_resp.lost_focus()
                                && ui.input(|i| i.key_pressed(egui::Key::Enter));

                            let go_btn = egui::Button::new(
                                RichText::new("Go")
                                    .strong()
                                    .size(11.0)
                                    .color(Color32::WHITE),
                            )
                            .fill(if can_input && !self.input_text.trim().is_empty() {
                                Color32::from_rgb(37, 99, 235)
                            } else {
                                Color32::from_rgba_unmultiplied(255, 255, 255, 24)
                            })
                            .rounding(Rounding::same(12.0))
                            .min_size(Vec2::new(32.0, 26.0));

                            let go_clicked = ui
                                .add_enabled(
                                    can_input && !self.input_text.trim().is_empty(),
                                    go_btn,
                                )
                                .clicked();

                            if (enter_pressed || go_clicked) && !self.input_text.trim().is_empty() {
                                let cmd = self.input_text.trim().to_string();
                                if self.state.submit_command(cmd) {
                                    self.input_text.clear();
                                }
                            }
                        }

                        // Right-aligned action buttons first so status text uses remaining width.
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            // Prominent red KILL SWITCH button:
                            // - when busy: cancels active instruction via CancelFlag
                            // - when idle: closes the Floating Island cleanly
                            let kill_btn = egui::Button::new(
                                RichText::new("KILL SWITCH")
                                    .strong()
                                    .size(10.5)
                                    .color(Color32::WHITE),
                            )
                            .fill(if cancelled {
                                Color32::from_rgb(127, 29, 29)
                            } else {
                                Color32::from_rgb(220, 38, 38)
                            })
                            .rounding(Rounding::same(14.0))
                            .min_size(Vec2::new(82.0, 26.0));

                            if ui.add(kill_btn).clicked() {
                                if busy {
                                    self.state.trigger_kill_switch();
                                } else {
                                    self.state.request_close();
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                }
                            }

                            // Clickable Mic Mute toggle button
                            let mic_label = if muted { "Mic: OFF" } else { "Mic: ON" };
                            let mic_btn = egui::Button::new(
                                RichText::new(mic_label)
                                    .size(10.5)
                                    .color(if muted {
                                        Color32::from_rgb(248, 113, 113)
                                    } else {
                                        Color32::from_rgb(226, 232, 240)
                                    }),
                            )
                            .fill(if muted {
                                Color32::from_rgba_unmultiplied(185, 28, 28, 70)
                            } else {
                                Color32::from_rgba_unmultiplied(255, 255, 255, 22)
                            })
                            .rounding(Rounding::same(14.0))
                            .min_size(Vec2::new(56.0, 26.0));

                            if ui.add(mic_btn).clicked() {
                                self.state.toggle_mic_muted();
                            }

                            // Compact live VU/RMS audio level bar next to the Mic Mute button
                            if snap.mic_active || muted {
                                let level = if muted { 0.0 } else { self.state.mic_level() };
                                let bar_size = Vec2::new(38.0, 10.0);
                                let (bar_rect, _) = ui.allocate_exact_size(bar_size, Sense::hover());
                                let bar_rounding = Rounding::same(5.0);
                                let track_color = if muted {
                                    Color32::from_rgba_unmultiplied(148, 163, 184, 32)
                                } else {
                                    Color32::from_rgba_unmultiplied(255, 255, 255, 24)
                                };
                                ui.painter()
                                    .rect_filled(bar_rect, bar_rounding, track_color);

                                if muted {
                                    ui.painter().rect_stroke(
                                        bar_rect,
                                        bar_rounding,
                                        Stroke::new(
                                            1.0,
                                            Color32::from_rgba_unmultiplied(148, 163, 184, 72),
                                        ),
                                    );
                                } else if level > 0.01 {
                                    let fill_w =
                                        (bar_rect.width() * level).clamp(4.0, bar_rect.width());
                                    let fill_rect = egui::Rect::from_min_size(
                                        bar_rect.min,
                                        Vec2::new(fill_w, bar_rect.height()),
                                    );
                                    let fill_color = if level > 0.65 {
                                        Color32::from_rgb(245, 158, 11)
                                    } else {
                                        Color32::from_rgb(34, 197, 94)
                                    };
                                    ui.painter()
                                        .rect_filled(fill_rect, bar_rounding, fill_color);
                                }
                            }

                            // Inline model download progress bar or live status text in remaining center space
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    if let Some(dl) = &snap.download {
                                        let progress = (dl.percent / 100.0).clamp(0.0, 1.0);
                                        let label = format!(
                                            "⬇ {} {:.0}% {}",
                                            dl.model_name, dl.percent, dl.detail
                                        );
                                        ui.add(
                                            egui::ProgressBar::new(progress)
                                                .text(
                                                    RichText::new(label)
                                                        .size(10.5)
                                                        .color(Color32::from_rgb(240, 249, 255)),
                                                )
                                                .fill(Color32::from_rgb(14, 165, 233))
                                                .desired_height(22.0)
                                                .rounding(Rounding::same(11.0))
                                                .animate(true),
                                        );
                                    } else {
                                        let status_text =
                                            if snap.step_count > 0 && snap.status != "Ready" {
                                                format!("Step {}: {}", snap.step_count, snap.status)
                                            } else {
                                                snap.status
                                            };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(status_text)
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(203, 213, 225)),
                                            )
                                            .truncate(),
                                        );
                                    }
                                },
                            );
                        });
                    });
                });
            });

        if !input_focused && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self
                .escape_detector
                .record_key("Escape", std::time::Instant::now())
            {
                self.state.cancel_flag().cancel();
                println!(
                    "[{}] [palito-dive] task stopped via double-Escape",
                    crate::log_ts()
                );
            }
        }
    }
}
