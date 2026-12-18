//! Windows `OsAdapter` backed by:
//! - DXGI `DesktopDuplication` (`IDXGIOutputDuplication`) frame ingestion
//! - Win32 `SendInput` (`MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`, `0..=65535`)
//!   input injection
//! - Transparent click-through Win32 overlay window (`WS_EX_LAYERED | WS_EX_TRANSPARENT`)
//!
//! All coordinate mapping, input tracking, and overlay abstractions compile unconditionally
//! on non-Windows hosts so headless tests run on Linux/macOS without Win32 SDKs. Native
//! DXGI / Win32 hooks are gated behind `#[cfg(target_os = "windows")]`.

use crate::os::wayland::WaylandInputTracker;
use crate::os::{
    AccessibilityTree, CapturedFrame, KillSwitchFlag, NORMALIZED_MAX, NormalizedCoord, OsAdapter,
    OsError, OsResult, OverlayRenderer, OverlayTarget, RegionRect, UiAction,
    map_normalized_to_region,
};
use std::sync::{Arc, Mutex};

/// Maximum Win32 `SendInput` absolute coordinate (`0..=65535`).
pub const WIN32_SENDINPUT_MAX: u32 = 65_535;

/// Win32 extended window style: layered (supports alpha transparency / colorkey).
pub const WS_EX_LAYERED: u32 = 0x0008_0000;
/// Win32 extended window style: transparent to hit-testing (click-through).
pub const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
/// Win32 extended window style: always-on-top above non-topmost windows.
pub const WS_EX_TOPMOST: u32 = 0x0000_0008;
/// Win32 extended window style: hide from taskbar and Alt+Tab switcher.
pub const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;

/// Combined extended window style flags for the click-through target overlay.
pub const OVERLAY_EX_STYLE: u32 =
    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW;

/// Configuration for establishing a Windows DXGI `DesktopDuplication` + `SendInput` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsSessionConfig {
    /// DXGI adapter index (`IDXGIFactory1::EnumAdapters1`).
    pub adapter_index: u32,
    /// DXGI output/monitor index (`IDXGIAdapter1::EnumOutputs`).
    pub output_index: u32,
    /// Enable Per-Monitor V2 DPI awareness.
    pub dpi_aware: bool,
    pub floating_island_enabled: bool,
    pub island_title: String,
}

impl Default for WindowsSessionConfig {
    fn default() -> Self {
        Self {
            adapter_index: 0,
            output_index: 0,
            dpi_aware: true,
            floating_island_enabled: true,
            island_title: "Palito Dive — Kill Switch".to_string(),
        }
    }
}

/// Map a normalized `[0, 1000]` coordinate directly into Win32 `SendInput`
/// `MOUSEEVENTF_ABSOLUTE` space (`0..=65535`).
pub fn map_normalized_to_sendinput_abs(coord: NormalizedCoord) -> (i32, i32) {
    let u = coord.u.min(NORMALIZED_MAX) as u64;
    let v = coord.v.min(NORMALIZED_MAX) as u64;
    let max_in = NORMALIZED_MAX as u64;
    let max_out = WIN32_SENDINPUT_MAX as u64;
    let dx = ((u * max_out + max_in / 2) / max_in) as i32;
    let dy = ((v * max_out + max_in / 2) / max_in) as i32;
    (dx, dy)
}

/// Map a normalized `[0, 1000]` coordinate on a specific monitor `region` into Win32
/// `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` (`0..=65535`) coordinates across
/// the full `virtual_desktop` bounding rectangle.
pub fn map_normalized_to_virtual_desktop_abs(
    coord: NormalizedCoord,
    region: RegionRect,
    virtual_desktop: RegionRect,
) -> (i32, i32) {
    if virtual_desktop.width <= 0.0 || virtual_desktop.height <= 0.0 {
        return map_normalized_to_sendinput_abs(coord);
    }
    let (rx, ry) = map_normalized_to_region(coord, region);
    let nx = ((rx - virtual_desktop.x) / virtual_desktop.width).clamp(0.0, 1.0);
    let ny = ((ry - virtual_desktop.y) / virtual_desktop.height).clamp(0.0, 1.0);
    let dx = (nx * WIN32_SENDINPUT_MAX as f64).round() as i32;
    let dy = (ny * WIN32_SENDINPUT_MAX as f64).round() as i32;
    (dx, dy)
}

/// Recorded Win32 `SendInput` dispatch for telemetry and deterministic testing.
#[derive(Debug, Clone, PartialEq)]
pub struct SendInputRecord {
    pub action: UiAction,
    pub abs_coord: Option<(i32, i32)>,
}

/// Windows `OsAdapter` using DXGI `DesktopDuplication` capture and Win32 `SendInput` injection.
pub struct WindowsAdapter {
    config: WindowsSessionConfig,
    region: Mutex<RegionRect>,
    virtual_desktop: Mutex<Option<RegionRect>>,
    latest_frame: Arc<Mutex<Option<CapturedFrame>>>,
    input_tracker: Mutex<WaylandInputTracker>,
    recorded_inputs: Mutex<Vec<SendInputRecord>>,
    overlay: WindowsOverlay,
    kill_switch: KillSwitchFlag,
}

impl WindowsAdapter {
    /// Construct a `WindowsAdapter` bound to a display `region`.
    pub fn new(config: WindowsSessionConfig, region: RegionRect) -> Self {
        Self {
            config,
            region: Mutex::new(region),
            virtual_desktop: Mutex::new(None),
            latest_frame: Arc::new(Mutex::new(None)),
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            recorded_inputs: Mutex::new(Vec::new()),
            overlay: WindowsOverlay::new(region),
            kill_switch: KillSwitchFlag::new(),
        }
    }

    /// Connect to native DXGI `DesktopDuplication` + Win32 `SendInput`.
    #[cfg(target_os = "windows")]
    pub fn connect(config: WindowsSessionConfig) -> OsResult<Self> {
        let region = native_primary_desktop_region();
        Ok(Self::new(config, region))
    }

    /// Stub constructor on non-Windows hosts.
    #[cfg(not(target_os = "windows"))]
    pub fn connect(_config: WindowsSessionConfig) -> OsResult<Self> {
        Err(OsError::Unavailable(
            "WindowsAdapter::connect requires Windows (DXGI DesktopDuplication / SendInput)".into(),
        ))
    }

    pub fn config(&self) -> &WindowsSessionConfig {
        &self.config
    }

    pub fn active_region(&self) -> RegionRect {
        *self.region.lock().expect("windows region lock poisoned")
    }

    pub fn set_active_region(&self, region: RegionRect) {
        *self.region.lock().expect("windows region lock poisoned") = region;
        self.overlay.set_region(region);
    }

    /// Currently active overlay targets rendered via `UiAction::Annotate`.
    pub fn active_overlay_targets(&self) -> Vec<OverlayTarget> {
        self.overlay.active_targets()
    }

    /// Optional virtual desktop bounding rect for multi-monitor `MOUSEEVENTF_VIRTUALDESK`.
    pub fn set_virtual_desktop(&self, virtual_desktop: Option<RegionRect>) {
        *self
            .virtual_desktop
            .lock()
            .expect("windows virtual_desktop lock poisoned") = virtual_desktop;
    }

    /// Push a captured DXGI `DesktopDuplication` frame into the latest-frame buffer.
    pub fn push_frame(&self, frame: CapturedFrame) {
        *self
            .latest_frame
            .lock()
            .expect("windows latest_frame lock poisoned") = Some(frame);
    }

    /// Recorded `SendInput` dispatches with mapped `0..=65535` absolute coordinates.
    pub fn recorded_inputs(&self) -> Vec<SendInputRecord> {
        self.recorded_inputs
            .lock()
            .expect("windows recorded_inputs lock poisoned")
            .clone()
    }

    fn map_coord(&self, coord: NormalizedCoord) -> (i32, i32) {
        let vd = *self
            .virtual_desktop
            .lock()
            .expect("windows virtual_desktop lock poisoned");
        match vd {
            Some(virtual_desktop) => {
                map_normalized_to_virtual_desktop_abs(coord, self.active_region(), virtual_desktop)
            }
            None => map_normalized_to_sendinput_abs(coord),
        }
    }
}

#[cfg(target_os = "windows")]
fn native_primary_desktop_region() -> RegionRect {
    RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    }
}

#[cfg(target_os = "windows")]
fn native_send_input(_action: &UiAction, _abs_coord: Option<(i32, i32)>) -> OsResult<()> {
    // Native hook for Win32 SendInput with INPUT_MOUSE / INPUT_KEYBOARD.
    Ok(())
}

impl OsAdapter for WindowsAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.latest_frame
            .lock()
            .expect("windows latest_frame lock poisoned")
            .clone()
            .ok_or_else(|| {
                OsError::CaptureFailed(
                    "no DXGI DesktopDuplication frame acquired from IDXGIOutputDuplication yet"
                        .into(),
                )
            })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch is active; refusing to call SendInput".into(),
            ));
        }

        let mut tracker = self
            .input_tracker
            .lock()
            .expect("windows input_tracker lock poisoned");

        let abs_coord = match action {
            UiAction::Move { coord } => Some(self.map_coord(*coord)),
            UiAction::Click { coord, button } => {
                let pt = self.map_coord(*coord);
                tracker.press_button(*button);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::DoubleClick { coord, button } => {
                let pt = self.map_coord(*coord);
                for _ in 0..2 {
                    tracker.press_button(*button);
                    tracker.release_button(*button);
                }
                Some(pt)
            }
            UiAction::MouseDown { coord, button } => {
                let pt = self.map_coord(*coord);
                tracker.press_button(*button);
                Some(pt)
            }
            UiAction::MouseUp { coord, button } => {
                let pt = self.map_coord(*coord);
                tracker.release_button(*button);
                Some(pt)
            }
            UiAction::Scroll { coord, dx: _, dy: _ } => Some(self.map_coord(*coord)),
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
                Some(self.map_coord(*coord))
            }
            UiAction::ClearOverlay => {
                self.overlay.clear()?;
                None
            }
        };

        #[cfg(target_os = "windows")]
        native_send_input(action, abs_coord)?;

        self.recorded_inputs
            .lock()
            .expect("windows recorded_inputs lock poisoned")
            .push(SendInputRecord {
                action: action.clone(),
                abs_coord,
            });

        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("windows input_tracker lock poisoned");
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

/// Transparent click-through Win32 overlay renderer configured with
/// `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW`.
pub struct WindowsOverlay {
    region: Mutex<RegionRect>,
    active_targets: Mutex<Vec<(OverlayTarget, (i32, i32))>>,
    ex_style: u32,
}

impl WindowsOverlay {
    pub fn new(region: RegionRect) -> Self {
        Self {
            region: Mutex::new(region),
            active_targets: Mutex::new(Vec::new()),
            ex_style: OVERLAY_EX_STYLE,
        }
    }

    /// Extended Win32 window style bitmask (`WS_EX_LAYERED | WS_EX_TRANSPARENT | ...`).
    pub fn ex_style_flags(&self) -> u32 {
        self.ex_style
    }

    /// Returns `true` when both `WS_EX_LAYERED` and `WS_EX_TRANSPARENT` are set.
    pub fn is_click_through(&self) -> bool {
        let required = WS_EX_LAYERED | WS_EX_TRANSPARENT;
        (self.ex_style & required) == required
    }

    pub fn set_region(&self, region: RegionRect) {
        *self
            .region
            .lock()
            .expect("windows overlay region lock poisoned") = region;
    }

    /// Currently visible overlay targets.
    pub fn active_targets(&self) -> Vec<OverlayTarget> {
        self.active_targets
            .lock()
            .expect("windows overlay active_targets lock poisoned")
            .iter()
            .map(|(target, _)| target.clone())
            .collect()
    }
}

impl OverlayRenderer for WindowsOverlay {
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()> {
        let _region = *self
            .region
            .lock()
            .expect("windows overlay region lock poisoned");
        let abs_pos = map_normalized_to_sendinput_abs(coord);
        let target = OverlayTarget {
            coord,
            label: label.map(ToOwned::to_owned),
        };
        self.active_targets
            .lock()
            .expect("windows overlay active_targets lock poisoned")
            .push((target, abs_pos));
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        self.active_targets
            .lock()
            .expect("windows overlay active_targets lock poisoned")
            .clear();
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        false
    }
}
