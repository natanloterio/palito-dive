pub mod bridge;
pub mod macos;
pub mod state;
pub mod wayland;
pub mod windows;
pub mod x11;

pub use bridge::{BridgeControlEvent, BridgeOsAdapter};
pub use macos::MacOsAdapter;
pub use state::{
    DesktopStateSnapshot, DesktopWindowInfo, WindowBounds, app_names_match,
    bounds_intersect_region, collect_linux_desktop_state, parse_atspi_state_bits,
    parse_proc_gui_app_name,
};
pub use wayland::WaylandAdapter;
pub use windows::WindowsAdapter;
pub use x11::X11Adapter;

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Upper bound (inclusive) for normalized screen coordinates (`0..=1000`).
pub const NORMALIZED_MAX: u16 = 1000;

/// Errors returned by OS desktop automation adapters.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OsError {
    #[error("desktop portal permission denied: {0}")]
    PermissionDenied(String),
    #[error("display server or portal unavailable: {0}")]
    Unavailable(String),
    #[error("adapter session not connected: {0}")]
    NotConnected(String),
    #[error("invalid coordinate or region: {0}")]
    InvalidInput(String),
    #[error("frame capture failed: {0}")]
    CaptureFailed(String),
    #[error("input injection failed: {0}")]
    InjectionFailed(String),
    #[error("floating island UI error: {0}")]
    UiError(String),
    #[error("OS adapter backend error: {0}")]
    Backend(String),
}

pub type OsResult<T> = std::result::Result<T, OsError>;

/// Lightweight, thread-safe kill-switch flag wired directly to the Floating Island
/// Kill Switch button. Uses `Arc<AtomicBool>` so callers (including future `CancelFlag`
/// integration in the dive loop) can share and observe cancellation lock-free.
#[derive(Clone, Debug, Default)]
pub struct KillSwitchFlag {
    cancelled: Arc<AtomicBool>,
}

impl KillSwitchFlag {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_arc(cancelled: Arc<AtomicBool>) -> Self {
        Self { cancelled }
    }

    pub fn as_arc(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    /// Trip the kill switch immediately.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once the kill switch has been triggered.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Reset the kill switch (primarily for tests or starting a new session).
    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }
}

/// Resolution-independent coordinate in `[0, 1000] x [0, 1000]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NormalizedCoord {
    pub u: u16,
    pub v: u16,
}

impl NormalizedCoord {
    /// Construct a validated normalized coordinate in `0..=1000`.
    pub fn new(u: u16, v: u16) -> OsResult<Self> {
        if u > NORMALIZED_MAX || v > NORMALIZED_MAX {
            return Err(OsError::InvalidInput(format!(
                "normalized coordinate ({u}, {v}) exceeds 0..={NORMALIZED_MAX}"
            )));
        }
        Ok(Self { u, v })
    }

    /// Construct a normalized coordinate, clamping out-of-range components to `0..=1000`.
    pub fn clamped(u: u16, v: u16) -> Self {
        Self {
            u: u.min(NORMALIZED_MAX),
            v: v.min(NORMALIZED_MAX),
        }
    }
}

/// Logical display/input region rectangle (mirroring `libei`'s `ei_region`).
///
/// In `libei`, `ei_region` exposes logical `(x, y, width, height)` in compositor space
/// alongside the physical HiDPI `scale` factor (e.g. `1.0`, `1.25`, `1.5`, `2.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale: f64,
}

impl RegionRect {
    /// Construct a logical `RegionRect` from physical pixel dimensions and a scale factor.
    pub fn from_physical(
        x: f64,
        y: f64,
        physical_width: u32,
        physical_height: u32,
        scale: f64,
    ) -> Self {
        let safe_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        Self {
            x,
            y,
            width: physical_width as f64 / safe_scale,
            height: physical_height as f64 / safe_scale,
            scale: safe_scale,
        }
    }

    /// Physical pixel dimensions `(width * scale, height * scale)`.
    pub fn physical_size(&self) -> (f64, f64) {
        (self.width * self.scale, self.height * self.scale)
    }
}

/// Map a normalized `[0, 1000]` coordinate onto an arbitrary `ei_region` rectangle.
///
/// Because `RegionRect` stores logical compositor coordinates (matching `libei`'s
/// `ei_region`), the mapped `(x, y)` is invariant to fractional HiDPI `scale` and
/// handles arbitrary positive or negative multi-monitor offsets.
pub fn map_normalized_to_region(coord: NormalizedCoord, region: RegionRect) -> (f64, f64) {
    let u = (coord.u.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let v = (coord.v.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let x = region.x + u * region.width;
    let y = region.y + v * region.height;
    (x, y)
}

/// A captured desktop or window frame in RGBA8 layout.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub region: RegionRect,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// High-level UI actions injected by the dive loop through `OsAdapter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum UiAction {
    Move {
        coord: NormalizedCoord,
    },
    Click {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    DoubleClick {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    MouseDown {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    MouseUp {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    Scroll {
        coord: NormalizedCoord,
        dx: f64,
        dy: f64,
    },
    TypeText {
        text: String,
    },
    KeyPress {
        key: String,
    },
    KeyCombo {
        keys: Vec<String>,
    },
    Wait {
        millis: u64,
    },
    Annotate {
        coord: NormalizedCoord,
        label: Option<String>,
    },
    ClearOverlay,
}

/// Thread-safe tracker for human pointer/keyboard takeover windows.
///
/// While active, the agent pauses before capturing frames or injecting actions
/// and resumes automatically once the hold duration elapses or `clear()` is called.
#[derive(Debug, Clone, Default)]
pub struct HumanTakeoverState {
    until: Arc<Mutex<Option<Instant>>>,
}

impl HumanTakeoverState {
    pub fn new() -> Self {
        Self {
            until: Arc::new(Mutex::new(None)),
        }
    }

    pub fn record_human_activity(&self, hold: Duration) {
        let new_until = Instant::now() + hold;
        let mut guard = self
            .until
            .lock()
            .expect("human takeover state lock poisoned");
        *guard = Some(match *guard {
            Some(prev) if prev > new_until => prev,
            _ => new_until,
        });
    }

    pub fn is_active(&self) -> bool {
        let mut guard = self
            .until
            .lock()
            .expect("human takeover state lock poisoned");
        match *guard {
            Some(deadline) if Instant::now() < deadline => true,
            Some(_) => {
                *guard = None;
                false
            }
            None => false,
        }
    }

    pub fn clear(&self) {
        *self
            .until
            .lock()
            .expect("human takeover state lock poisoned") = None;
    }
}

/// Detects two consecutive `Escape` keypresses within a configurable time window
/// (e.g., `< 1s`) to cancel only the active agent task without terminating the session.
#[derive(Debug, Clone)]
pub struct DoubleEscapeDetector {
    window: Duration,
    last_escape: Option<Instant>,
}

impl DoubleEscapeDetector {
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            last_escape: None,
        }
    }

    pub fn record_key(&mut self, key: &str, now: Instant) -> bool {
        let is_escape = matches!(key.trim().to_ascii_lowercase().as_str(), "esc" | "escape");
        if !is_escape {
            self.last_escape = None;
            return false;
        }
        if let Some(prev) = self.last_escape
            && now
                .checked_duration_since(prev)
                .is_some_and(|d| d <= self.window)
        {
            self.last_escape = None;
            return true;
        }
        self.last_escape = Some(now);
        false
    }
}

/// Placeholder accessibility tree snapshot for future OS adapters (AT-SPI / AXUIElement).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityTree {
    pub root_role: String,
    pub nodes: Vec<AccessibilityNode>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityNode {
    pub role: String,
    pub name: Option<String>,
}

/// Pluggable OS desktop adapter for screen capture, input injection, and kill-switch wiring.
pub trait OsAdapter: Send + Sync {
    /// Capture the latest desktop frame from the active screen/window stream.
    fn capture_frame(&self) -> OsResult<CapturedFrame>;

    /// Inject a single UI action onto the target desktop session.
    fn inject_action(&self, action: &UiAction) -> OsResult<()>;

    /// Flush any pending input events and release all held keys/buttons.
    fn flush_pending_input(&self) -> OsResult<()>;

    /// Optional OS accessibility tree snapshot (`None` for vision-first adapters).
    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    /// Optional real-time desktop state snapshot (running GUI apps and top-level windows).
    fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
        None
    }

    /// Shared kill-switch flag wired to the Floating Island Kill Switch button.
    fn kill_switch_flag(&self) -> KillSwitchFlag;

    /// Returns `true` while human pointer/keyboard takeover is active and the agent should pause.
    fn human_takeover_active(&self) -> bool {
        false
    }
}

/// Headless in-memory `OsAdapter` for deterministic unit and integration tests.
pub struct MockOsAdapter {
    frame: Mutex<OsResult<CapturedFrame>>,
    actions: Mutex<Vec<UiAction>>,
    inject_error: Mutex<Option<OsError>>,
    desktop_state: Mutex<Option<DesktopStateSnapshot>>,
    flush_count: AtomicUsize,
    kill_switch: KillSwitchFlag,
    takeover: HumanTakeoverState,
}

impl MockOsAdapter {
    pub fn with_frame(frame: CapturedFrame) -> Self {
        Self {
            frame: Mutex::new(Ok(frame)),
            actions: Mutex::new(Vec::new()),
            inject_error: Mutex::new(None),
            desktop_state: Mutex::new(None),
            flush_count: AtomicUsize::new(0),
            kill_switch: KillSwitchFlag::new(),
            takeover: HumanTakeoverState::new(),
        }
    }

    pub fn with_capture_error(err: OsError) -> Self {
        Self {
            frame: Mutex::new(Err(err)),
            actions: Mutex::new(Vec::new()),
            inject_error: Mutex::new(None),
            desktop_state: Mutex::new(None),
            flush_count: AtomicUsize::new(0),
            kill_switch: KillSwitchFlag::new(),
            takeover: HumanTakeoverState::new(),
        }
    }

    pub fn human_takeover_state(&self) -> HumanTakeoverState {
        self.takeover.clone()
    }

    pub fn set_frame(&self, frame: CapturedFrame) {
        *self.frame.lock().expect("mock frame lock poisoned") = Ok(frame);
    }

    pub fn set_desktop_state(&self, state: Option<DesktopStateSnapshot>) {
        *self
            .desktop_state
            .lock()
            .expect("mock desktop_state lock poisoned") = state;
    }

    pub fn set_inject_error(&self, err: Option<OsError>) {
        *self
            .inject_error
            .lock()
            .expect("mock inject_error lock poisoned") = err;
    }

    pub fn recorded_actions(&self) -> Vec<UiAction> {
        self.actions
            .lock()
            .expect("mock actions lock poisoned")
            .clone()
    }

    pub fn flush_count(&self) -> usize {
        self.flush_count.load(Ordering::SeqCst)
    }
}

impl OsAdapter for MockOsAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.frame.lock().expect("mock frame lock poisoned").clone()
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if let Some(err) = self
            .inject_error
            .lock()
            .expect("mock inject_error lock poisoned")
            .clone()
        {
            return Err(err);
        }
        self.actions
            .lock()
            .expect("mock actions lock poisoned")
            .push(action.clone());
        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        self.flush_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
        self.desktop_state
            .lock()
            .expect("mock desktop_state lock poisoned")
            .clone()
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }

    fn human_takeover_active(&self) -> bool {
        self.takeover.is_active()
    }
}

/// A target highlight marker rendered on the desktop overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayTarget {
    pub coord: NormalizedCoord,
    pub label: Option<String>,
}

/// Pluggable desktop overlay renderer for drawing transparent click-through visual
/// feedback (such as target highlight circles before clicking).
///
/// On compositors without `zwlr_layer_shell_v1` (such as GNOME Mutter), implementations
/// degrade gracefully to [`NoopOverlay`] (`is_degraded() == true`) rather than failing
/// session startup.
pub trait OverlayRenderer: Send + Sync {
    /// Draw a target highlight circle at the given normalized `[0, 1000]` screen coordinate
    /// with an optional short text label.
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()>;

    /// Clear all currently displayed overlay target highlights.
    fn clear(&self) -> OsResult<()>;

    /// Returns `true` when the overlay is running in degraded/no-op mode
    /// (e.g., on GNOME Mutter where `zwlr_layer_shell_v1` is unavailable).
    fn is_degraded(&self) -> bool {
        false
    }
}

/// Graceful fallback [`OverlayRenderer`] used on compositors that lack
/// `zwlr_layer_shell_v1` (such as GNOME Mutter) or in headless sessions.
#[derive(Debug, Default, Clone)]
pub struct NoopOverlay {
    reason: Option<String>,
}

impl NoopOverlay {
    pub fn new() -> Self {
        Self { reason: None }
    }

    pub fn with_reason(reason: impl Into<String>) -> Self {
        Self {
            reason: Some(reason.into()),
        }
    }

    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }
}

impl OverlayRenderer for NoopOverlay {
    fn draw_target_circle(&self, _coord: NormalizedCoord, _label: Option<&str>) -> OsResult<()> {
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        true
    }
}

/// Headless in-memory [`OverlayRenderer`] for deterministic unit and integration tests.
/// Records all drawn target circles and clear invocations.
#[derive(Debug, Default)]
pub struct MockOverlayRenderer {
    targets: Mutex<Vec<OverlayTarget>>,
    active_targets: Mutex<Vec<OverlayTarget>>,
    clear_count: AtomicUsize,
}

impl MockOverlayRenderer {
    pub fn new() -> Self {
        Self::default()
    }

    /// All target circles ever drawn (historical log preserved across `clear()`).
    pub fn recorded_targets(&self) -> Vec<OverlayTarget> {
        self.targets
            .lock()
            .expect("mock overlay targets lock poisoned")
            .clone()
    }

    /// Currently visible target circles (emptied by `clear()`).
    pub fn active_targets(&self) -> Vec<OverlayTarget> {
        self.active_targets
            .lock()
            .expect("mock overlay active_targets lock poisoned")
            .clone()
    }

    /// Number of times `clear()` has been called.
    pub fn clear_count(&self) -> usize {
        self.clear_count.load(Ordering::SeqCst)
    }
}

impl OverlayRenderer for MockOverlayRenderer {
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()> {
        let target = OverlayTarget {
            coord,
            label: label.map(ToOwned::to_owned),
        };
        self.targets
            .lock()
            .expect("mock overlay targets lock poisoned")
            .push(target.clone());
        self.active_targets
            .lock()
            .expect("mock overlay active_targets lock poisoned")
            .push(target);
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        self.active_targets
            .lock()
            .expect("mock overlay active_targets lock poisoned")
            .clear();
        self.clear_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        false
    }
}

/// Supported desktop platform adapter backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlatformKind {
    Wayland,
    X11,
    MacOs,
    Windows,
}

/// Environment snapshot used by [`PlatformAdapterFactory::detect_from_env`] to select
/// the active OS/display-server backend deterministically.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlatformEnv {
    pub target_os: String,
    pub xdg_session_type: Option<String>,
    pub wayland_display: Option<String>,
    pub display: Option<String>,
}

impl PlatformEnv {
    /// Capture the live target OS and display session environment variables.
    pub fn current() -> Self {
        Self {
            target_os: std::env::consts::OS.to_string(),
            xdg_session_type: std::env::var("XDG_SESSION_TYPE").ok(),
            wayland_display: std::env::var("WAYLAND_DISPLAY").ok(),
            display: std::env::var("DISPLAY").ok(),
        }
    }
}

/// Factory for detecting the active desktop platform and instantiating the matching
/// pluggable [`OsAdapter`] backend.
pub struct PlatformAdapterFactory;

impl PlatformAdapterFactory {
    /// Detect the appropriate [`PlatformKind`] for the current host OS and display session.
    pub fn detect() -> OsResult<PlatformKind> {
        Self::detect_from_env(&PlatformEnv::current())
    }

    /// Detect the appropriate [`PlatformKind`] from an explicit [`PlatformEnv`] snapshot.
    pub fn detect_from_env(env: &PlatformEnv) -> OsResult<PlatformKind> {
        match env.target_os.as_str() {
            "macos" => Ok(PlatformKind::MacOs),
            "windows" => Ok(PlatformKind::Windows),
            "linux" => {
                let xdg = env
                    .xdg_session_type
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase());
                let has_wayland = env
                    .wayland_display
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());
                let has_x11 = env
                    .display
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());

                if xdg.as_deref() == Some("wayland") || has_wayland {
                    Ok(PlatformKind::Wayland)
                } else if xdg.as_deref() == Some("x11") || has_x11 {
                    Ok(PlatformKind::X11)
                } else {
                    Err(OsError::Unavailable(
                        "no Wayland or X11 display session detected on Linux".into(),
                    ))
                }
            }
            other => Err(OsError::Unavailable(format!(
                "unsupported target OS for desktop automation: {other}"
            ))),
        }
    }

    /// Instantiate a pluggable [`OsAdapter`] backend for the requested [`PlatformKind`].
    pub fn create_for_platform(
        kind: PlatformKind,
        region: RegionRect,
    ) -> OsResult<Box<dyn OsAdapter>> {
        match kind {
            PlatformKind::MacOs => Ok(Box::new(macos::MacOsAdapter::new(
                macos::MacOsSessionConfig::default(),
                region,
            ))),
            PlatformKind::Windows => Ok(Box::new(windows::WindowsAdapter::new(
                windows::WindowsSessionConfig::default(),
                region,
            ))),
            PlatformKind::X11 => Ok(Box::new(x11::X11Adapter::new(
                x11::X11SessionConfig::default(),
                region,
            ))),
            PlatformKind::Wayland => {
                #[cfg(not(all(feature = "wayland", target_os = "linux")))]
                {
                    let _ = region;
                    wayland::WaylandAdapter::connect(wayland::WaylandSessionConfig::default())
                        .map(|adapter| Box::new(adapter) as Box<dyn OsAdapter>)
                }
                #[cfg(all(feature = "wayland", target_os = "linux"))]
                {
                    let _ = region;
                    Err(OsError::Unavailable(
                        "WaylandAdapter requires async portal handshake via WaylandAdapter::connect().await"
                            .into(),
                    ))
                }
            }
        }
    }
}
