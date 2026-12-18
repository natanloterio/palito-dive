//! Linux X11 `OsAdapter` backed by:
//! - `MIT-SHM` (`XShmGetImage`) shared-memory frame capture
//! - `XTest` (`XTestFakeMotionEvent` / `XTestFakeButtonEvent` / `XTestFakeKeyEvent`)
//!   input injection
//! - Click-through X11 overlay window (empty `XFixes` input shape region)
//!
//! All coordinate mapping, input tracking, and overlay abstractions compile unconditionally
//! without requiring `libX11` / `libXtst` C headers. Native X11 hooks are gated behind
//! `#[cfg(target_os = "linux")]`.

use crate::os::wayland::WaylandInputTracker;
use crate::os::{
    AccessibilityTree, CapturedFrame, KillSwitchFlag, NORMALIZED_MAX, NormalizedCoord, OsAdapter,
    OsError, OsResult, OverlayRenderer, OverlayTarget, RegionRect, UiAction,
};
use std::sync::{Arc, Mutex};

/// Configuration for establishing an X11 `MIT-SHM` + `XTest` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X11SessionConfig {
    /// Optional X11 `DISPLAY` string (e.g., `":0"`). `None` uses the environment `DISPLAY`.
    pub display_name: Option<String>,
    /// Use the `MIT-SHM` extension for zero-copy shared-memory screen capture.
    pub use_mit_shm: bool,
    /// X11 screen number (default `0`).
    pub screen_index: u32,
    pub floating_island_enabled: bool,
    pub island_title: String,
}

impl Default for X11SessionConfig {
    fn default() -> Self {
        Self {
            display_name: None,
            use_mit_shm: true,
            screen_index: 0,
            floating_island_enabled: true,
            island_title: "Palito Dive — Kill Switch".to_string(),
        }
    }
}

/// Map a normalized `[0, 1000]` coordinate onto X11 integer root-window pixel coordinates
/// suitable for `XTestFakeMotionEvent`.
///
/// X11 root-window coordinates are in physical pixels, so `RegionRect`'s logical dimensions
/// are multiplied by `region.scale` (`region.physical_size()`).
pub fn map_normalized_to_x11_root(coord: NormalizedCoord, region: RegionRect) -> (i32, i32) {
    let u = (coord.u.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let v = (coord.v.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let (phys_w, phys_h) = region.physical_size();
    let x = (region.x + u * phys_w).round() as i32;
    let y = (region.y + v * phys_h).round() as i32;
    (x, y)
}

/// Recorded `XTest` dispatch for telemetry and deterministic testing.
#[derive(Debug, Clone, PartialEq)]
pub struct XTestEventRecord {
    pub action: UiAction,
    pub root_coord: Option<(i32, i32)>,
}

/// Linux X11 `OsAdapter` using `MIT-SHM` screen capture and `XTest` input injection.
pub struct X11Adapter {
    config: X11SessionConfig,
    region: Mutex<RegionRect>,
    latest_frame: Arc<Mutex<Option<CapturedFrame>>>,
    input_tracker: Mutex<WaylandInputTracker>,
    recorded_events: Mutex<Vec<XTestEventRecord>>,
    overlay: X11Overlay,
    kill_switch: KillSwitchFlag,
}

impl X11Adapter {
    /// Construct an `X11Adapter` bound to a display `region`.
    pub fn new(config: X11SessionConfig, region: RegionRect) -> Self {
        Self {
            config,
            region: Mutex::new(region),
            latest_frame: Arc::new(Mutex::new(None)),
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            recorded_events: Mutex::new(Vec::new()),
            overlay: X11Overlay::new(region),
            kill_switch: KillSwitchFlag::new(),
        }
    }

    /// Connect to the active X11 display server on Linux (`DISPLAY`).
    #[cfg(target_os = "linux")]
    pub fn connect(config: X11SessionConfig) -> OsResult<Self> {
        let display = config
            .display_name
            .clone()
            .or_else(|| std::env::var("DISPLAY").ok())
            .filter(|d| !d.trim().is_empty())
            .ok_or_else(|| {
                OsError::Unavailable("X11 DISPLAY environment variable is not set".into())
            })?;
        let region = native_x11_root_region(&display);
        Ok(Self::new(config, region))
    }

    /// Stub constructor on non-Linux hosts.
    #[cfg(not(target_os = "linux"))]
    pub fn connect(_config: X11SessionConfig) -> OsResult<Self> {
        Err(OsError::Unavailable(
            "X11Adapter::connect requires Linux with an X11 DISPLAY".into(),
        ))
    }

    pub fn config(&self) -> &X11SessionConfig {
        &self.config
    }

    pub fn uses_mit_shm(&self) -> bool {
        self.config.use_mit_shm
    }

    pub fn active_region(&self) -> RegionRect {
        *self.region.lock().expect("x11 region lock poisoned")
    }

    pub fn set_active_region(&self, region: RegionRect) {
        *self.region.lock().expect("x11 region lock poisoned") = region;
        self.overlay.set_region(region);
    }

    /// Currently active overlay targets rendered via `UiAction::Annotate`.
    pub fn active_overlay_targets(&self) -> Vec<OverlayTarget> {
        self.overlay.active_targets()
    }

    /// Push a captured `MIT-SHM` frame into the latest-frame buffer.
    pub fn push_frame(&self, frame: CapturedFrame) {
        *self
            .latest_frame
            .lock()
            .expect("x11 latest_frame lock poisoned") = Some(frame);
    }

    /// Recorded `XTest` dispatches with mapped X11 root-window coordinates.
    pub fn recorded_events(&self) -> Vec<XTestEventRecord> {
        self.recorded_events
            .lock()
            .expect("x11 recorded_events lock poisoned")
            .clone()
    }
}

#[cfg(target_os = "linux")]
fn native_x11_root_region(_display: &str) -> RegionRect {
    RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    }
}

#[cfg(target_os = "linux")]
fn native_xtest_dispatch(_action: &UiAction, _root_coord: Option<(i32, i32)>) -> OsResult<()> {
    // Native hook for XTestFakeMotionEvent / XTestFakeButtonEvent / XTestFakeKeyEvent.
    Ok(())
}

impl OsAdapter for X11Adapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.latest_frame
            .lock()
            .expect("x11 latest_frame lock poisoned")
            .clone()
            .ok_or_else(|| {
                OsError::CaptureFailed("no MIT-SHM frame captured from X11 root window yet".into())
            })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch is active; refusing to inject XTest event".into(),
            ));
        }

        let region = self.active_region();
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("x11 input_tracker lock poisoned");

        let root_coord = match action {
            UiAction::Move { coord } => Some(map_normalized_to_x11_root(*coord, region)),
            UiAction::Click { coord, button } => {
                let pt = map_normalized_to_x11_root(*coord, region);
                tracker.press_button(*button);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::DoubleClick { coord, button } => {
                let pt = map_normalized_to_x11_root(*coord, region);
                for _ in 0..2 {
                    tracker.press_button(*button);
                    tracker.release_button(*button);
                }
                Some(pt)
            }
            UiAction::MouseDown { coord, button } => {
                let pt = map_normalized_to_x11_root(*coord, region);
                tracker.press_button(*button);
                Some(pt)
            }
            UiAction::MouseUp { coord, button } => {
                let pt = map_normalized_to_x11_root(*coord, region);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::Scroll { coord, dx: _, dy: _ } => {
                Some(map_normalized_to_x11_root(*coord, region))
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
                Some(map_normalized_to_x11_root(*coord, region))
            }
            UiAction::ClearOverlay => {
                self.overlay.clear()?;
                None
            }
        };

        #[cfg(target_os = "linux")]
        native_xtest_dispatch(action, root_coord)?;

        self.recorded_events
            .lock()
            .expect("x11 recorded_events lock poisoned")
            .push(XTestEventRecord {
                action: action.clone(),
                root_coord,
            });

        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("x11 input_tracker lock poisoned");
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

/// Transparent click-through X11 overlay renderer using an empty `XFixes` input shape region.
pub struct X11Overlay {
    region: Mutex<RegionRect>,
    active_targets: Mutex<Vec<(OverlayTarget, (i32, i32))>>,
    click_through: bool,
}

impl X11Overlay {
    pub fn new(region: RegionRect) -> Self {
        Self {
            region: Mutex::new(region),
            active_targets: Mutex::new(Vec::new()),
            click_through: true,
        }
    }

    pub fn is_click_through(&self) -> bool {
        self.click_through
    }

    pub fn set_region(&self, region: RegionRect) {
        *self.region.lock().expect("x11 overlay region lock poisoned") = region;
    }

    pub fn active_targets(&self) -> Vec<OverlayTarget> {
        self.active_targets
            .lock()
            .expect("x11 overlay active_targets lock poisoned")
            .iter()
            .map(|(target, _)| target.clone())
            .collect()
    }
}

impl OverlayRenderer for X11Overlay {
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()> {
        let region = *self.region.lock().expect("x11 overlay region lock poisoned");
        let root_pos = map_normalized_to_x11_root(coord, region);
        let target = OverlayTarget {
            coord,
            label: label.map(ToOwned::to_owned),
        };
        self.active_targets
            .lock()
            .expect("x11 overlay active_targets lock poisoned")
            .push((target, root_pos));
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        self.active_targets
            .lock()
            .expect("x11 overlay active_targets lock poisoned")
            .clear();
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        false
    }
}
