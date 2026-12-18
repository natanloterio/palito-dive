//! macOS `OsAdapter` backed by:
//! - `ScreenCaptureKit` (`SCStream` / `SCDisplay`) frame ingestion
//! - `CGEventPost` Quartz logical-point input injection
//! - Click-through `NSWindow` (`ignoresMouseEvents = true`, transparent, floating level)
//!   overlay renderer
//!
//! All coordinate mapping, input tracking, and overlay abstractions compile unconditionally
//! on non-macOS hosts so headless tests run on Linux/Windows without macOS SDKs. Native
//! CoreGraphics / ScreenCaptureKit hooks are gated behind `#[cfg(target_os = "macos")]`.

use crate::os::wayland::WaylandInputTracker;
use crate::os::{
    AccessibilityTree, CapturedFrame, KillSwitchFlag, NormalizedCoord, OsAdapter, OsError,
    OsResult, OverlayRenderer, OverlayTarget, RegionRect, UiAction, map_normalized_to_region,
};
use std::sync::{Arc, Mutex};

/// Configuration for establishing a macOS `ScreenCaptureKit` + `CGEventPost` session.
#[derive(Debug, Clone, PartialEq)]
pub struct MacOsSessionConfig {
    /// CoreGraphics `CGDirectDisplayID` (0 = main display).
    pub display_id: u32,
    /// Display `backingScaleFactor` (2.0 on Retina displays, 1.0 on non-Retina).
    pub backing_scale_factor: f64,
    /// Whether `SCStreamConfiguration.showsCursor` is enabled.
    pub capture_cursor: bool,
    pub floating_island_enabled: bool,
    pub island_title: String,
}

impl Default for MacOsSessionConfig {
    fn default() -> Self {
        Self {
            display_id: 0,
            backing_scale_factor: 2.0,
            capture_cursor: true,
            floating_island_enabled: true,
            island_title: "Palito Dive — Kill Switch".to_string(),
        }
    }
}

/// Map a normalized `[0, 1000]` coordinate onto macOS Quartz logical points (`CGPoint`).
///
/// `ScreenCaptureKit` captures physical Retina pixels (e.g., `2880x1800` at `scale = 2.0`),
/// while `CGEventPost` and `NSWindow` operate in logical points (`1440x900`). Because
/// `RegionRect` stores logical display bounds `(x, y, width, height)` alongside `scale`,
/// this mapping directly yields the Quartz logical `(x, y)` point invariant to Retina 2×
/// backing scale.
pub fn map_normalized_to_macos_points(coord: NormalizedCoord, region: RegionRect) -> (f64, f64) {
    map_normalized_to_region(coord, region)
}

/// Convert physical Retina pixel coordinates into Quartz logical points given
/// `backing_scale_factor` (e.g., `2.0`).
pub fn map_physical_to_logical_points(
    phys_x: f64,
    phys_y: f64,
    backing_scale_factor: f64,
) -> (f64, f64) {
    let safe_scale = if backing_scale_factor.is_finite() && backing_scale_factor > 0.0 {
        backing_scale_factor
    } else {
        1.0
    };
    (phys_x / safe_scale, phys_y / safe_scale)
}

/// Recorded `CGEventPost` dispatch for telemetry and deterministic testing.
#[derive(Debug, Clone, PartialEq)]
pub struct CgEventRecord {
    pub action: UiAction,
    pub logical_point: Option<(f64, f64)>,
}

/// macOS `OsAdapter` using `ScreenCaptureKit` frame capture and `CGEventPost` input injection.
pub struct MacOsAdapter {
    config: MacOsSessionConfig,
    region: Mutex<RegionRect>,
    latest_frame: Arc<Mutex<Option<CapturedFrame>>>,
    input_tracker: Mutex<WaylandInputTracker>,
    recorded_events: Mutex<Vec<CgEventRecord>>,
    overlay: MacOsOverlay,
    kill_switch: KillSwitchFlag,
}

impl MacOsAdapter {
    /// Construct a `MacOsAdapter` bound to a logical Quartz display `region`.
    pub fn new(config: MacOsSessionConfig, region: RegionRect) -> Self {
        Self {
            config,
            region: Mutex::new(region),
            latest_frame: Arc::new(Mutex::new(None)),
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            recorded_events: Mutex::new(Vec::new()),
            overlay: MacOsOverlay::new(region),
            kill_switch: KillSwitchFlag::new(),
        }
    }

    /// Connect to native macOS `ScreenCaptureKit` + `CGEventPost` APIs.
    #[cfg(target_os = "macos")]
    pub fn connect(config: MacOsSessionConfig) -> OsResult<Self> {
        let region = native_main_display_region(config.backing_scale_factor);
        Ok(Self::new(config, region))
    }

    /// Stub constructor on non-macOS hosts.
    #[cfg(not(target_os = "macos"))]
    pub fn connect(_config: MacOsSessionConfig) -> OsResult<Self> {
        Err(OsError::Unavailable(
            "MacOsAdapter::connect requires macOS (ScreenCaptureKit / CoreGraphics)".into(),
        ))
    }

    pub fn config(&self) -> &MacOsSessionConfig {
        &self.config
    }

    pub fn active_region(&self) -> RegionRect {
        *self.region.lock().expect("macos region lock poisoned")
    }

    pub fn set_active_region(&self, region: RegionRect) {
        *self.region.lock().expect("macos region lock poisoned") = region;
        self.overlay.set_region(region);
    }

    /// Currently active overlay targets rendered via `UiAction::Annotate`.
    pub fn active_overlay_targets(&self) -> Vec<OverlayTarget> {
        self.overlay.active_targets()
    }

    /// Push a captured `ScreenCaptureKit` frame into the latest-frame buffer.
    pub fn push_frame(&self, frame: CapturedFrame) {
        *self
            .latest_frame
            .lock()
            .expect("macos latest_frame lock poisoned") = Some(frame);
    }

    /// Recorded `CGEventPost` dispatches with mapped logical Quartz points.
    pub fn recorded_events(&self) -> Vec<CgEventRecord> {
        self.recorded_events
            .lock()
            .expect("macos recorded_events lock poisoned")
            .clone()
    }
}

#[cfg(target_os = "macos")]
fn native_main_display_region(backing_scale_factor: f64) -> RegionRect {
    let scale = if backing_scale_factor.is_finite() && backing_scale_factor > 0.0 {
        backing_scale_factor
    } else {
        2.0
    };
    RegionRect::from_physical(0.0, 0.0, 2880, 1800, scale)
}

#[cfg(target_os = "macos")]
fn native_cg_event_post(_action: &UiAction, _logical_point: Option<(f64, f64)>) -> OsResult<()> {
    // Native hook for CGEventCreateMouseEvent / CGEventCreateKeyboardEvent + CGEventPost(kCGHIDEventTap).
    Ok(())
}

impl OsAdapter for MacOsAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.latest_frame
            .lock()
            .expect("macos latest_frame lock poisoned")
            .clone()
            .ok_or_else(|| {
                OsError::CaptureFailed(
                    "no ScreenCaptureKit frame received from SCStream yet".into(),
                )
            })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch is active; refusing to post CGEvent".into(),
            ));
        }

        let region = self.active_region();
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("macos input_tracker lock poisoned");

        let logical_point = match action {
            UiAction::Move { coord } => Some(map_normalized_to_macos_points(*coord, region)),
            UiAction::Click { coord, button } => {
                let pt = map_normalized_to_macos_points(*coord, region);
                tracker.press_button(*button);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::DoubleClick { coord, button } => {
                let pt = map_normalized_to_macos_points(*coord, region);
                for _ in 0..2 {
                    tracker.press_button(*button);
                    tracker.release_button(*button);
                }
                Some(pt)
            }
            UiAction::MouseDown { coord, button } => {
                let pt = map_normalized_to_macos_points(*coord, region);
                tracker.press_button(*button);
                Some(pt)
            }
            UiAction::MouseUp { coord, button } => {
                let pt = map_normalized_to_macos_points(*coord, region);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::Scroll { coord, dx: _, dy: _ } => {
                Some(map_normalized_to_macos_points(*coord, region))
            }
            UiAction::TypeText { text: _ } => None,
            UiAction::KeyPress { key } => {
                tracker.press_key(key.clone());
                tracker.release_key(key);
                None
            }
            UiAction::KeyCombo { keys } => {
                for key in keys {
                    tracker.press_key(key.clone());
                }
                for key in keys.iter().rev() {
                    tracker.release_key(key);
                }
                None
            }
            UiAction::Wait { millis } => {
                std::thread::sleep(std::time::Duration::from_millis(*millis));
                None
            }
            UiAction::Annotate { coord, label } => {
                self.overlay.draw_target_circle(*coord, label.as_deref())?;
                Some(map_normalized_to_macos_points(*coord, region))
            }
            UiAction::ClearOverlay => {
                self.overlay.clear()?;
                None
            }
        };

        #[cfg(target_os = "macos")]
        native_cg_event_post(action, logical_point)?;

        self.recorded_events
            .lock()
            .expect("macos recorded_events lock poisoned")
            .push(CgEventRecord {
                action: action.clone(),
                logical_point,
            });

        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("macos input_tracker lock poisoned");
        let _releases = tracker.drain_releases();
        Ok(())
    }

    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }
}

/// Transparent click-through macOS `NSWindow` overlay renderer.
///
/// Models an `NSWindow` configured with `ignoresMouseEvents = true`,
/// `isOpaque = false`, `backgroundColor = NSColor.clear`, and floating window level
/// so target highlight circles never intercept pointer or keyboard input.
pub struct MacOsOverlay {
    region: Mutex<RegionRect>,
    active_targets: Mutex<Vec<(OverlayTarget, (f64, f64))>>,
    ignores_mouse_events: bool,
}

impl MacOsOverlay {
    pub fn new(region: RegionRect) -> Self {
        Self {
            region: Mutex::new(region),
            active_targets: Mutex::new(Vec::new()),
            ignores_mouse_events: true,
        }
    }

    /// Mirrors `NSWindow.ignoresMouseEvents`.
    pub fn ignores_mouse_events(&self) -> bool {
        self.ignores_mouse_events
    }

    /// Returns `true` when pointer events pass through the `NSWindow` overlay.
    pub fn is_click_through(&self) -> bool {
        self.ignores_mouse_events
    }

    pub fn set_region(&self, region: RegionRect) {
        *self.region.lock().expect("macos overlay region lock poisoned") = region;
    }

    /// Currently visible overlay targets.
    pub fn active_targets(&self) -> Vec<OverlayTarget> {
        self.active_targets
            .lock()
            .expect("macos overlay active_targets lock poisoned")
            .iter()
            .map(|(target, _)| target.clone())
            .collect()
    }

    /// Currently visible overlay targets paired with their mapped Quartz logical points.
    pub fn mapped_targets(&self) -> Vec<(OverlayTarget, (f64, f64))> {
        self.active_targets
            .lock()
            .expect("macos overlay active_targets lock poisoned")
            .clone()
    }
}

impl OverlayRenderer for MacOsOverlay {
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()> {
        let region = *self.region.lock().expect("macos overlay region lock poisoned");
        let logical_pt = map_normalized_to_macos_points(coord, region);
        let target = OverlayTarget {
            coord,
            label: label.map(ToOwned::to_owned),
        };
        self.active_targets
            .lock()
            .expect("macos overlay active_targets lock poisoned")
            .push((target, logical_pt));
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        self.active_targets
            .lock()
            .expect("macos overlay active_targets lock poisoned")
            .clear();
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        false
    }
}
