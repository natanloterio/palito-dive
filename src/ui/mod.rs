//! Always-on-top Floating Island GUI for `palito-dive`.
//!
//! Provides a thread-safe [`IslandSharedState`] unconditionally (so headless tests and
//! non-GUI builds can inspect and update island state) and a native pure-Rust
//! `eframe`/`egui` Floating Island pill window behind `#[cfg(feature = "gui")]`.

use crate::os::KillSwitchFlag;
use palito::manager::CancelFlag;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Immutable point-in-time snapshot rendered by the Floating Island pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IslandSnapshot {
    pub status: String,
    pub recording_screen: bool,
    pub mic_active: bool,
    pub step_count: usize,
    pub last_action: String,
}

impl Default for IslandSnapshot {
    fn default() -> Self {
        Self {
            status: "Idle".to_string(),
            recording_screen: false,
            mic_active: false,
            step_count: 0,
            last_action: String::new(),
        }
    }
}

/// Thread-safe shared state between the `palito-dive` agent worker thread and
/// the main-thread Floating Island GUI window.
#[derive(Debug, Clone)]
pub struct IslandSharedState {
    snapshot: Arc<Mutex<IslandSnapshot>>,
    cancel: CancelFlag,
    kill_switch: Option<KillSwitchFlag>,
    mic_muted: Arc<AtomicBool>,
    should_close: Arc<AtomicBool>,
}

impl IslandSharedState {
    /// Create a new shared island state wired to `cancel`.
    pub fn new(cancel: CancelFlag) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(IslandSnapshot::default())),
            cancel,
            kill_switch: None,
            mic_muted: Arc::new(AtomicBool::new(false)),
            should_close: Arc::new(AtomicBool::new(false)),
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
        self.cancel.clone()
    }

    /// Update the live status line shown on the Floating Island.
    pub fn set_status(&self, status: impl Into<String>) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.status = status.into();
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

    /// Explicitly set the microphone mute state.
    pub fn set_mic_muted(&self, muted: bool) {
        self.mic_muted.store(muted, Ordering::SeqCst);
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
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.mic_active = !now_muted;
        }
        now_muted
    }

    /// Trigger the emergency Kill Switch: cancels [`CancelFlag`] (and any attached
    /// [`KillSwitchFlag`]) immediately and updates the status label.
    pub fn trigger_kill_switch(&self) {
        self.cancel.cancel();
        if let Some(ks) = &self.kill_switch {
            ks.cancel();
        }
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.status = "STOPPED (Kill Switch)".to_string();
            guard.recording_screen = false;
            guard.mic_active = false;
        }
    }

    /// Returns `true` if cancellation has been triggered.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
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
            .with_inner_size([420.0, 56.0])
            .with_min_inner_size([360.0, 48.0])
            .with_resizable(false),
        ..Default::default()
    };

    eframe::run_native(
        "palito-dive",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(FloatingIslandApp { state }))
        }),
    )
    .map_err(|err| format!("Floating Island window failed: {err}"))
}

#[cfg(feature = "gui")]
struct FloatingIslandApp {
    state: IslandSharedState,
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

        // Poll shared state regularly so background worker updates and close requests
        // reflect promptly without requiring pointer activity.
        ctx.request_repaint_after(Duration::from_millis(100));

        let snap = self.state.snapshot();
        let muted = self.state.is_mic_muted();
        let cancelled = self.state.is_cancelled();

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
            .rounding(Rounding::same(28.0))
            .inner_margin(egui::Margin::symmetric(14.0, 8.0));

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
                    ui.set_min_size(Vec2::new(392.0, 38.0));
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;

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
                                        .size(11.5)
                                        .color(Color32::from_rgb(235, 240, 248)),
                                );
                            });

                        // Right-aligned action buttons first so status text uses remaining width.
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            // Prominent red KILL SWITCH button
                            let kill_btn = egui::Button::new(
                                RichText::new("KILL SWITCH")
                                    .strong()
                                    .size(11.0)
                                    .color(Color32::WHITE),
                            )
                            .fill(if cancelled {
                                Color32::from_rgb(127, 29, 29)
                            } else {
                                Color32::from_rgb(220, 38, 38)
                            })
                            .rounding(Rounding::same(14.0))
                            .min_size(Vec2::new(88.0, 28.0));

                            if ui.add(kill_btn).clicked() {
                                self.state.trigger_kill_switch();
                            }

                            // Clickable Mic Mute toggle button
                            let mic_label = if muted { "Mic: OFF" } else { "Mic: ON" };
                            let mic_btn = egui::Button::new(
                                RichText::new(mic_label)
                                    .size(11.0)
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
                            .min_size(Vec2::new(62.0, 28.0));

                            if ui.add(mic_btn).clicked() {
                                self.state.toggle_mic_muted();
                            }

                            // Live status text in remaining center space
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    let status_text = if snap.step_count > 0 {
                                        format!("#{} {}", snap.step_count, snap.status)
                                    } else {
                                        snap.status
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(status_text)
                                                .size(11.5)
                                                .color(Color32::from_rgb(203, 213, 225)),
                                        )
                                        .truncate(),
                                    );
                                },
                            );
                        });
                    });
                });
            });
    }
}
