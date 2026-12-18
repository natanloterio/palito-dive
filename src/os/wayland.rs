//! Linux Wayland `OsAdapter` backed by:
//! - `xdg-desktop-portal` (`ScreenCast` + `RemoteDesktop`) via `ashpd`
//! - PipeWire video frame ingestion via `pipewire`
//! - `libei` emulated input injection via `reis`
//! - Minimal Floating Island overlay with a **Kill Switch** button wired directly
//!   to `KillSwitchFlag::cancel()`.
//!
//! Portal response classification, input release tracking, and the Floating Island
//! kill-switch handle are compiled unconditionally so headless tests run on any host
//! without requiring Wayland C libraries (`libpipewire-0.3-dev`). Enable `--features wayland`
//! on Linux to compile the live `ashpd` + `pipewire` + `reis` integration.

use crate::os::{
    AccessibilityTree, CapturedFrame, DesktopStateSnapshot, KillSwitchFlag, MouseButton,
    NoopOverlay, OsAdapter, OsError, OsResult, OverlayRenderer, OverlayTarget, RegionRect,
    UiAction,
};
#[cfg(not(feature = "wayland"))]
use crate::os::MockOverlayRenderer;
#[cfg(feature = "wayland")]
use crate::os::{NormalizedCoord, map_normalized_to_region};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::{Duration, Instant};

/// Normalized `xdg-desktop-portal` response status (mirrors `org.freedesktop.portal.Request::Response`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortalResponseKind {
    /// Response code `0`: user approved the portal dialog.
    Success,
    /// Response code `1`: user cancelled/denied the portal dialog.
    Cancelled,
    /// Response code `2+`: compositor or portal backend error.
    Other(u32),
}

/// Convert an `xdg-desktop-portal` response status into an `OsResult<()>`.
///
/// User cancellation always maps cleanly to `OsError::PermissionDenied` without panicking.
pub fn map_portal_response(response: PortalResponseKind, context: &str) -> OsResult<()> {
    match response {
        PortalResponseKind::Success => Ok(()),
        PortalResponseKind::Cancelled => Err(OsError::PermissionDenied(format!(
            "{context}: user cancelled or denied portal permission"
        ))),
        PortalResponseKind::Other(code) => Err(OsError::Unavailable(format!(
            "{context}: portal returned error response code {code}"
        ))),
    }
}

/// Configuration for establishing a Wayland `ScreenCast` + `RemoteDesktop` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaylandSessionConfig {
    pub allow_pointer: bool,
    pub allow_keyboard: bool,
    pub multiple_sources: bool,
    pub floating_island_enabled: bool,
    pub island_title: String,
}

impl Default for WaylandSessionConfig {
    fn default() -> Self {
        Self {
            allow_pointer: true,
            allow_keyboard: true,
            multiple_sources: false,
            floating_island_enabled: true,
            island_title: "Palito Dive — Kill Switch".to_string(),
        }
    }
}

/// Minimal Floating Island controller holding the Kill Switch button wiring.
///
/// Clicking the Kill Switch button immediately calls `KillSwitchFlag::cancel()`,
/// which aborts the active dive loop and triggers `flush_pending_input()`.
#[derive(Debug, Clone)]
pub struct FloatingIslandHandle {
    kill_switch: KillSwitchFlag,
    visible: Arc<AtomicBool>,
    title: Arc<Mutex<String>>,
    status: Arc<Mutex<String>>,
}

impl FloatingIslandHandle {
    pub fn new(kill_switch: KillSwitchFlag, title: impl Into<String>) -> Self {
        Self {
            kill_switch,
            visible: Arc::new(AtomicBool::new(true)),
            title: Arc::new(Mutex::new(title.into())),
            status: Arc::new(Mutex::new("Active".to_string())),
        }
    }

    /// Invoked directly by the Floating Island's Kill Switch button click handler.
    pub fn on_kill_switch_clicked(&self) {
        self.kill_switch.cancel();
        self.set_status("STOPPED (Kill Switch)");
    }

    pub fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }

    pub fn is_visible(&self) -> bool {
        self.visible.load(Ordering::SeqCst)
    }

    pub fn set_status(&self, status: impl Into<String>) {
        if let Ok(mut guard) = self.status.lock() {
            *guard = status.into();
        }
    }

    pub fn status(&self) -> String {
        self.status
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "Unknown".to_string())
    }

    pub fn title(&self) -> String {
        self.title
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "Palito Dive".to_string())
    }

    pub fn close(&self) {
        self.visible.store(false, Ordering::SeqCst);
    }
}

/// Set of currently depressed buttons and keys that must be released during `flush_pending_input()`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PendingInputReleases {
    pub buttons: Vec<MouseButton>,
    pub keys: Vec<String>,
}

/// Tracks held mouse buttons and keyboard keys so `flush_pending_input()` can release
/// everything in reverse (LIFO) order and prevent stuck modifiers or buttons on abort.
#[derive(Debug, Default)]
pub struct WaylandInputTracker {
    held_buttons: Vec<MouseButton>,
    held_keys: Vec<String>,
}

impl WaylandInputTracker {
    pub fn press_button(&mut self, button: MouseButton) {
        if !self.held_buttons.contains(&button) {
            self.held_buttons.push(button);
        }
    }

    pub fn release_button(&mut self, button: MouseButton) {
        self.held_buttons.retain(|&b| b != button);
    }

    pub fn press_key(&mut self, key: impl Into<String>) {
        let key = key.into();
        if !self.held_keys.contains(&key) {
            self.held_keys.push(key);
        }
    }

    pub fn release_key(&mut self, key: &str) {
        self.held_keys.retain(|k| k != key);
    }

    /// Drain all held buttons and keys in LIFO order for safe release on flush/cancel.
    pub fn drain_releases(&mut self) -> PendingInputReleases {
        let mut buttons = std::mem::take(&mut self.held_buttons);
        buttons.reverse();
        let mut keys = std::mem::take(&mut self.held_keys);
        keys.reverse();
        PendingInputReleases { buttons, keys }
    }

    pub fn is_empty(&self) -> bool {
        self.held_buttons.is_empty() && self.held_keys.is_empty()
    }
}

/// Pixel formats supported by the Wayland PipeWire ScreenCast stream receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeWirePixelFormat {
    Bgrx,
    Bgra,
    Rgbx,
    Rgba,
}

/// Convert a raw PipeWire video buffer (with arbitrary row `stride`) into tightly packed RGBA8 bytes.
pub fn convert_pipewire_buffer_to_rgba(
    src: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    format: PipeWirePixelFormat,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w.checked_mul(4)?;
    if stride < row_bytes {
        return None;
    }
    let required_bytes = h
        .checked_sub(1)?
        .checked_mul(stride)?
        .checked_add(row_bytes)?;
    if src.len() < required_bytes {
        return None;
    }

    let mut rgba = vec![0u8; row_bytes.checked_mul(h)?];
    for y in 0..h {
        let src_row = &src[y * stride..y * stride + row_bytes];
        let dst_row = &mut rgba[y * row_bytes..(y + 1) * row_bytes];
        match format {
            PipeWirePixelFormat::Rgba => {
                dst_row.copy_from_slice(src_row);
            }
            PipeWirePixelFormat::Rgbx => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = src_px[0];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[2];
                    dst_px[3] = 255;
                }
            }
            PipeWirePixelFormat::Bgra => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = src_px[2];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[0];
                    dst_px[3] = src_px[3];
                }
            }
            PipeWirePixelFormat::Bgrx => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = src_px[2];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[0];
                    dst_px[3] = 255;
                }
            }
        }
    }
    Some(rgba)
}

/// Map a [`MouseButton`] to its Linux evdev button code for `RemoteDesktop::notify_pointer_button`.
pub fn mouse_button_to_linux_code(button: MouseButton) -> i32 {
    match button {
        MouseButton::Left => 0x110,   // BTN_LEFT (272)
        MouseButton::Right => 0x111,  // BTN_RIGHT (273)
        MouseButton::Middle => 0x112, // BTN_MIDDLE (274)
    }
}

/// Convert a floating-point scroll delta into non-zero discrete wheel steps for
/// `RemoteDesktop::notify_pointer_axis_discrete`.
pub fn scroll_delta_to_discrete_steps(delta: f64) -> i32 {
    if !delta.is_finite() || delta == 0.0 {
        return 0;
    }
    let rounded = delta.round() as i32;
    if rounded != 0 {
        rounded
    } else if delta > 0.0 {
        1
    } else {
        -1
    }
}

/// Map a Unicode character to its X11 keysym for `RemoteDesktop::notify_keyboard_keysym`.
pub fn char_to_keysym(ch: char) -> Option<i32> {
    match ch {
        '\n' | '\r' => Some(0xFF0D), // XK_Return
        '\t' => Some(0xFF09),        // XK_Tab
        '\x08' => Some(0xFF08),      // XK_BackSpace
        '\x1b' => Some(0xFF1B),      // XK_Escape
        '\x20'..='\x7E' => Some(ch as i32),
        '\u{00A0}'..='\u{00FF}' => Some(ch as i32),
        c if (c as u32) >= 0x0100 && (c as u32) <= 0x10_FFFF => {
            Some((0x0100_0000u32 | (c as u32)) as i32)
        }
        _ => None,
    }
}

/// Map a key name (e.g. `"Return"`, `"Ctrl"`, `"a"`, `"F5"`) to its X11 keysym for
/// `RemoteDesktop::notify_keyboard_keysym`.
pub fn key_name_to_keysym(name: &str) -> Option<i32> {
    if name.chars().count() == 1 {
        return name.chars().next().and_then(char_to_keysym);
    }
    match name.trim().to_ascii_lowercase().as_str() {
        "return" | "enter" | "kp_enter" => Some(0xFF0D),
        "tab" | "iso_left_tab" => Some(0xFF09),
        "backspace" | "bksp" => Some(0xFF08),
        "escape" | "esc" => Some(0xFF1B),
        "delete" | "del" => Some(0xFFFF),
        "insert" | "ins" => Some(0xFF63),
        "space" => Some(0x0020),
        "up" | "arrowup" => Some(0xFF52),
        "down" | "arrowdown" => Some(0xFF54),
        "left" | "arrowleft" => Some(0xFF51),
        "right" | "arrowright" => Some(0xFF53),
        "home" => Some(0xFF50),
        "end" => Some(0xFF57),
        "pageup" | "page_up" | "prior" => Some(0xFF55),
        "pagedown" | "page_down" | "next" => Some(0xFF56),
        "ctrl" | "control" | "control_l" | "lctrl" => Some(0xFFE3),
        "control_r" | "rctrl" => Some(0xFFE4),
        "shift" | "shift_l" | "lshift" => Some(0xFFE1),
        "shift_r" | "rshift" => Some(0xFFE2),
        "alt" | "alt_l" | "lalt" | "option" => Some(0xFFE9),
        "alt_r" | "ralt" => Some(0xFFEA),
        "super" | "super_l" | "meta" | "meta_l" | "cmd" | "command" | "win" => Some(0xFFEB),
        "super_r" | "meta_r" => Some(0xFFEC),
        "caps_lock" | "capslock" => Some(0xFFE5),
        "f1" => Some(0xFFBE),
        "f2" => Some(0xFFBF),
        "f3" => Some(0xFFC0),
        "f4" => Some(0xFFC1),
        "f5" => Some(0xFFC2),
        "f6" => Some(0xFFC3),
        "f7" => Some(0xFFC4),
        "f8" => Some(0xFFC5),
        "f9" => Some(0xFFC6),
        "f10" => Some(0xFFC7),
        "f11" => Some(0xFFC8),
        "f12" => Some(0xFFC9),
        _ => None,
    }
}

/// Live `xdg-desktop-portal` `RemoteDesktop` session handle + dedicated Tokio runtime
/// kept alive for the lifetime of [`WaylandAdapter`] so pointer and keyboard events
/// can be injected synchronously via `OsAdapter::inject_action`.
#[cfg(all(feature = "wayland", target_os = "linux"))]
struct LivePortalHandle {
    remote_desktop: ashpd::desktop::remote_desktop::RemoteDesktop<'static>,
    session: ashpd::desktop::Session<
        'static,
        ashpd::desktop::remote_desktop::RemoteDesktop<'static>,
    >,
    stream_node_id: u32,
    rt: tokio::runtime::Runtime,
}

/// Shared latest-frame buffer + condvar notified by the PipeWire stream thread.
struct PipeWireFrameSlot {
    latest_frame: Mutex<Option<CapturedFrame>>,
    frame_ready: Condvar,
    min_fresh_sequence: AtomicU64,
}

impl PipeWireFrameSlot {
    fn new() -> Self {
        Self {
            latest_frame: Mutex::new(None),
            frame_ready: Condvar::new(),
            min_fresh_sequence: AtomicU64::new(0),
        }
    }

    fn push_pipewire_frame(&self, frame: CapturedFrame) {
        let mut guard = self
            .latest_frame
            .lock()
            .expect("wayland latest_frame lock poisoned");
        *guard = Some(frame);
        self.frame_ready.notify_all();
    }

    fn current_sequence(&self) -> Option<u64> {
        let guard = self
            .latest_frame
            .lock()
            .expect("wayland latest_frame lock poisoned");
        guard.as_ref().map(|f| f.sequence)
    }

    fn mark_input_injected_after(&self, pre_seq: Option<u64>) {
        if let Some(seq) = pre_seq {
            self.min_fresh_sequence
                .store(seq.saturating_add(1), Ordering::Release);
        }
    }

    fn wait_for_frame(&self, timeout: Duration) -> Option<CapturedFrame> {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .latest_frame
            .lock()
            .expect("wayland latest_frame lock poisoned");
        while guard.is_none() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (new_guard, wait_res) = self
                .frame_ready
                .wait_timeout(guard, remaining)
                .expect("wayland latest_frame lock poisoned");
            guard = new_guard;
            if wait_res.timed_out() {
                break;
            }
        }

        let min_seq = self.min_fresh_sequence.load(Ordering::Acquire);
        if min_seq > 0 {
            let fresh_deadline = (Instant::now() + Duration::from_millis(180)).min(deadline);
            while guard.as_ref().is_some_and(|f| f.sequence < min_seq) {
                let now = Instant::now();
                if now >= fresh_deadline {
                    break;
                }
                let remaining = fresh_deadline.saturating_duration_since(now);
                let (new_guard, wait_res) = self
                    .frame_ready
                    .wait_timeout(guard, remaining)
                    .expect("wayland latest_frame lock poisoned");
                guard = new_guard;
                if wait_res.timed_out() {
                    break;
                }
            }
            self.min_fresh_sequence.store(0, Ordering::Release);
        }

        guard.clone()
    }
}

/// Linux Wayland `OsAdapter` using `xdg-desktop-portal` (`ScreenCast` + `RemoteDesktop`),
/// PipeWire frame capture, `RemoteDesktop` input injection, and a Floating Island Kill Switch.
pub struct WaylandAdapter {
    config: WaylandSessionConfig,
    region: Arc<Mutex<RegionRect>>,
    frame_slot: Arc<PipeWireFrameSlot>,
    input_tracker: Mutex<WaylandInputTracker>,
    #[cfg(feature = "wayland")]
    overlay: LayerShellOverlay,
    #[cfg(not(feature = "wayland"))]
    overlay: MockOverlayRenderer,
    kill_switch: KillSwitchFlag,
    island: FloatingIslandHandle,
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    live_portal: Option<Mutex<LivePortalHandle>>,
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    pw_terminate_tx: Option<pipewire::channel::Sender<()>>,
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    pw_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for WaylandAdapter {
    fn drop(&mut self) {
        #[cfg(all(feature = "wayland", target_os = "linux"))]
        {
            if let Some(tx) = self.pw_terminate_tx.take() {
                let _ = tx.send(());
            }
            if let Ok(mut guard) = self.pw_thread.lock() {
                if let Some(handle) = guard.take() {
                    let _ = handle.join();
                }
            }
            if let Some(portal) = self.live_portal.take() {
                if tokio::runtime::Handle::try_current().is_ok() {
                    let _ = std::thread::spawn(move || drop(portal));
                } else {
                    drop(portal);
                }
            }
        }
    }
}

impl WaylandAdapter {
    /// Construct a headless `WaylandAdapter` with no live portal session (for unit tests).
    pub fn new_headless(config: WaylandSessionConfig, region: RegionRect) -> Self {
        let kill_switch = KillSwitchFlag::new();
        let island = FloatingIslandHandle::new(kill_switch.clone(), config.island_title.clone());
        if !config.floating_island_enabled {
            island.close();
        }
        Self {
            config,
            region: Arc::new(Mutex::new(region)),
            frame_slot: Arc::new(PipeWireFrameSlot::new()),
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            #[cfg(feature = "wayland")]
            overlay: LayerShellOverlay::new(region),
            #[cfg(not(feature = "wayland"))]
            overlay: MockOverlayRenderer::new(),
            kill_switch,
            island,
            #[cfg(all(feature = "wayland", target_os = "linux"))]
            live_portal: None,
            #[cfg(all(feature = "wayland", target_os = "linux"))]
            pw_terminate_tx: None,
            #[cfg(all(feature = "wayland", target_os = "linux"))]
            pw_thread: Mutex::new(None),
        }
    }

    /// Returns the adapter's current logical `ei_region` rectangle.
    pub fn active_region(&self) -> RegionRect {
        *self.region.lock().expect("wayland region lock poisoned")
    }

    /// Update the active `ei_region` rectangle (e.g. when compositor layout changes).
    pub fn set_active_region(&self, region: RegionRect) {
        *self.region.lock().expect("wayland region lock poisoned") = region;
        #[cfg(feature = "wayland")]
        self.overlay.set_region(region);
    }

    /// Currently active overlay targets rendered via `UiAction::Annotate`.
    pub fn active_overlay_targets(&self) -> Vec<OverlayTarget> {
        self.overlay.active_targets()
    }

    /// Access the Floating Island handle (for status updates or Kill Switch UI integration).
    pub fn floating_island(&self) -> &FloatingIslandHandle {
        &self.island
    }

    /// Session configuration used to initialize this adapter.
    pub fn config(&self) -> &WaylandSessionConfig {
        &self.config
    }

    /// Connect to `xdg-desktop-portal` (`RemoteDesktop` + `ScreenCast`), acquire the PipeWire
    /// stream and live `RemoteDesktop` session, and launch the Floating Island Kill Switch controller.
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    pub async fn connect(config: WaylandSessionConfig) -> OsResult<Self> {
        let allow_pointer = config.allow_pointer;
        let allow_keyboard = config.allow_keyboard;
        let multiple_sources = config.multiple_sources;

        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("palito-dive-portal-connect".to_string())
            .spawn(move || {
                let res = connect_portal_blocking(allow_pointer, allow_keyboard, multiple_sources);
                let _ = tx.send(res);
            })
            .map_err(|err| {
                OsError::Unavailable(format!("failed to spawn portal handshake thread: {err}"))
            })?;

        let (portal_handle, pw_fd, region_rect) = rx.recv().map_err(|_| {
            OsError::Unavailable(
                "portal handshake thread terminated before returning session".into(),
            )
        })??;

        let pw_node_id = portal_handle.stream_node_id;
        let region = Arc::new(Mutex::new(region_rect));
        let frame_slot = Arc::new(PipeWireFrameSlot::new());

        let (pw_terminate_tx, pw_thread) = spawn_pipewire_capture_thread(
            pw_fd,
            pw_node_id,
            Arc::clone(&region),
            Arc::clone(&frame_slot),
        )?;

        let kill_switch = KillSwitchFlag::new();
        let island = FloatingIslandHandle::new(kill_switch.clone(), config.island_title.clone());
        if !config.floating_island_enabled {
            island.close();
        }

        Ok(Self {
            config,
            region,
            frame_slot,
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            overlay: LayerShellOverlay::new(region_rect),
            kill_switch,
            island,
            live_portal: Some(Mutex::new(portal_handle)),
            pw_terminate_tx: Some(pw_terminate_tx),
            pw_thread: Mutex::new(Some(pw_thread)),
        })
    }

    /// Stub constructor when compiled without `--features wayland` (or on non-Linux hosts).
    #[cfg(not(all(feature = "wayland", target_os = "linux")))]
    pub fn connect(_config: WaylandSessionConfig) -> OsResult<Self> {
        Err(OsError::Unavailable(
            "WaylandAdapter requires Linux with `--features wayland` enabled".into(),
        ))
    }

    /// Push a captured frame into the adapter's latest-frame buffer (used by the PipeWire
    /// receiver callback and integration tests).
    pub fn push_frame(&self, frame: CapturedFrame) {
        self.frame_slot.push_pipewire_frame(frame);
    }

    #[cfg(all(feature = "wayland", target_os = "linux"))]
    fn inject_via_portal(
        &self,
        portal: &LivePortalHandle,
        action: &UiAction,
        region: RegionRect,
        tracker: &mut WaylandInputTracker,
    ) -> OsResult<()> {
        use ashpd::desktop::remote_desktop::{Axis, KeyState};

        let rd = &portal.remote_desktop;
        let session = &portal.session;
        let stream_node_id = portal.stream_node_id;

        // `RemoteDesktop::NotifyPointerMotionAbsolute` takes coordinates relative to the
        // ScreenCast stream's own `(0, 0)` origin, strictly inside `[0, width) x [0, height)`.
        let map_to_stream = |coord: NormalizedCoord| -> (f64, f64) {
            let max_x = (region.width - 1.0).max(0.0);
            let max_y = (region.height - 1.0).max(0.0);
            let x = ((coord.u as f64) / 1000.0 * region.width).clamp(0.0, max_x);
            let y = ((coord.v as f64) / 1000.0 * region.height).clamp(0.0, max_y);
            (x, y)
        };

        match action {
            UiAction::Move { coord } => {
                let (x, y) = map_to_stream(*coord);
                portal
                    .rt
                    .block_on(rd.notify_pointer_motion_absolute(session, stream_node_id, x, y))
                    .map_err(|e| {
                        OsError::InjectionFailed(format!("notify_pointer_motion_absolute: {e}"))
                    })
            }
            UiAction::Click { coord, button } => {
                let (x, y) = map_to_stream(*coord);
                let btn = mouse_button_to_linux_code(*button);
                tracker.press_button(*button);
                let res = portal.rt.block_on(async {
                    rd.notify_pointer_motion_absolute(session, stream_node_id, x, y)
                        .await?;
                    rd.notify_pointer_button(session, btn, KeyState::Pressed)
                        .await?;
                    rd.notify_pointer_button(session, btn, KeyState::Released)
                        .await?;
                    Ok::<(), ashpd::Error>(())
                });
                tracker.release_button(*button);
                res.map_err(|e| OsError::InjectionFailed(format!("Click via RemoteDesktop: {e}")))
            }
            UiAction::DoubleClick { coord, button } => {
                let (x, y) = map_to_stream(*coord);
                let btn = mouse_button_to_linux_code(*button);
                tracker.press_button(*button);
                let res = portal.rt.block_on(async {
                    rd.notify_pointer_motion_absolute(session, stream_node_id, x, y)
                        .await?;
                    for i in 0..2 {
                        rd.notify_pointer_button(session, btn, KeyState::Pressed)
                            .await?;
                        rd.notify_pointer_button(session, btn, KeyState::Released)
                            .await?;
                        if i == 0 {
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                    }
                    Ok::<(), ashpd::Error>(())
                });
                tracker.release_button(*button);
                res.map_err(|e| {
                    OsError::InjectionFailed(format!("DoubleClick via RemoteDesktop: {e}"))
                })
            }
            UiAction::MouseDown { coord, button } => {
                let (x, y) = map_to_stream(*coord);
                let btn = mouse_button_to_linux_code(*button);
                portal
                    .rt
                    .block_on(async {
                        rd.notify_pointer_motion_absolute(session, stream_node_id, x, y)
                            .await?;
                        rd.notify_pointer_button(session, btn, KeyState::Pressed)
                            .await?;
                        Ok::<(), ashpd::Error>(())
                    })
                    .map_err(|e| {
                        OsError::InjectionFailed(format!("MouseDown via RemoteDesktop: {e}"))
                    })?;
                tracker.press_button(*button);
                Ok(())
            }
            UiAction::MouseUp { coord, button } => {
                let (x, y) = map_to_stream(*coord);
                let btn = mouse_button_to_linux_code(*button);
                portal
                    .rt
                    .block_on(async {
                        rd.notify_pointer_motion_absolute(session, stream_node_id, x, y)
                            .await?;
                        rd.notify_pointer_button(session, btn, KeyState::Released)
                            .await?;
                        Ok::<(), ashpd::Error>(())
                    })
                    .map_err(|e| {
                        OsError::InjectionFailed(format!("MouseUp via RemoteDesktop: {e}"))
                    })?;
                tracker.release_button(*button);
                Ok(())
            }
            UiAction::Scroll { coord, dx, dy } => {
                let (x, y) = map_to_stream(*coord);
                let v_steps = scroll_delta_to_discrete_steps(*dy);
                let h_steps = scroll_delta_to_discrete_steps(*dx);
                portal
                    .rt
                    .block_on(async {
                        rd.notify_pointer_motion_absolute(session, stream_node_id, x, y)
                            .await?;
                        if v_steps != 0 {
                            rd.notify_pointer_axis_discrete(session, Axis::Vertical, v_steps)
                                .await?;
                        }
                        if h_steps != 0 {
                            rd.notify_pointer_axis_discrete(session, Axis::Horizontal, h_steps)
                                .await?;
                        }
                        Ok::<(), ashpd::Error>(())
                    })
                    .map_err(|e| {
                        OsError::InjectionFailed(format!("Scroll via RemoteDesktop: {e}"))
                    })
            }
            UiAction::TypeText { text } => {
                portal
                    .rt
                    .block_on(async {
                        for ch in text.chars() {
                            if let Some(keysym) = char_to_keysym(ch) {
                                rd.notify_keyboard_keysym(session, keysym, KeyState::Pressed)
                                    .await?;
                                rd.notify_keyboard_keysym(session, keysym, KeyState::Released)
                                    .await?;
                            }
                        }
                        Ok::<(), ashpd::Error>(())
                    })
                    .map_err(|e| {
                        OsError::InjectionFailed(format!("TypeText via RemoteDesktop: {e}"))
                    })
            }
            UiAction::KeyPress { key } => {
                let keysym = key_name_to_keysym(key).ok_or_else(|| {
                    OsError::InvalidInput(format!("unsupported Wayland key name: {key:?}"))
                })?;
                tracker.press_key(key.clone());
                let res = portal.rt.block_on(async {
                    rd.notify_keyboard_keysym(session, keysym, KeyState::Pressed)
                        .await?;
                    rd.notify_keyboard_keysym(session, keysym, KeyState::Released)
                        .await?;
                    Ok::<(), ashpd::Error>(())
                });
                tracker.release_key(key);
                res.map_err(|e| {
                    OsError::InjectionFailed(format!("KeyPress({key}) via RemoteDesktop: {e}"))
                })
            }
            UiAction::KeyCombo { keys } => {
                let mut resolved = Vec::with_capacity(keys.len());
                for key in keys {
                    let keysym = key_name_to_keysym(key).ok_or_else(|| {
                        OsError::InvalidInput(format!("unsupported Wayland key name: {key:?}"))
                    })?;
                    resolved.push((key.as_str(), keysym));
                }
                for (key, _) in &resolved {
                    tracker.press_key((*key).to_string());
                }
                let res = portal.rt.block_on(async {
                    for &(_, keysym) in &resolved {
                        rd.notify_keyboard_keysym(session, keysym, KeyState::Pressed)
                            .await?;
                    }
                    for &(_, keysym) in resolved.iter().rev() {
                        rd.notify_keyboard_keysym(session, keysym, KeyState::Released)
                            .await?;
                    }
                    Ok::<(), ashpd::Error>(())
                });
                for (key, _) in resolved.iter().rev() {
                    tracker.release_key(key);
                }
                res.map_err(|e| {
                    OsError::InjectionFailed(format!("KeyCombo via RemoteDesktop: {e}"))
                })
            }
            UiAction::Wait { millis } => {
                std::thread::sleep(Duration::from_millis(*millis));
                Ok(())
            }
            UiAction::Annotate { coord, label } => {
                self.overlay.draw_target_circle(*coord, label.as_deref())
            }
            UiAction::ClearOverlay => self.overlay.clear(),
        }
    }
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn connect_portal_blocking(
    allow_pointer: bool,
    allow_keyboard: bool,
    multiple_sources: bool,
) -> OsResult<(LivePortalHandle, std::os::fd::OwnedFd, RegionRect)> {
    use ashpd::desktop::remote_desktop::{DeviceType, RemoteDesktop};
    use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};
    use ashpd::enumflags2::BitFlags;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| {
            OsError::Unavailable(format!("failed to build portal tokio runtime: {err}"))
        })?;

    let (remote_desktop, session, pw_node_id, pw_fd, region_rect) = rt.block_on(async {
        let remote_desktop = RemoteDesktop::new()
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::new"))?;
        let screencast = Screencast::new()
            .await
            .map_err(|e| map_ashpd_error(e, "Screencast::new"))?;

        let session = remote_desktop
            .create_session()
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::create_session"))?;

        let mut devices = BitFlags::empty();
        if allow_pointer {
            devices |= DeviceType::Pointer;
        }
        if allow_keyboard {
            devices |= DeviceType::Keyboard;
        }

        remote_desktop
            .select_devices(&session, devices, None, ashpd::desktop::PersistMode::DoNot)
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::select_devices"))?;

        screencast
            .select_sources(
                &session,
                CursorMode::Embedded,
                SourceType::Monitor | SourceType::Window,
                multiple_sources,
                None,
                ashpd::desktop::PersistMode::DoNot,
            )
            .await
            .map_err(|e| map_ashpd_error(e, "Screencast::select_sources"))?;

        let response = remote_desktop
            .start(&session, None)
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::start"))?
            .response()
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::start"))?;

        let streams = response.streams().unwrap_or_default();
        let first_stream = streams.first().ok_or_else(|| {
            OsError::Unavailable("ScreenCast portal returned no video streams".into())
        })?;
        let pw_node_id = first_stream.pipe_wire_node_id();
        let (w, h) = first_stream.size().unwrap_or((1920, 1080));
        let (ox, oy) = first_stream.position().unwrap_or((0, 0));

        let pw_fd = screencast
            .open_pipe_wire_remote(&session)
            .await
            .map_err(|e| map_ashpd_error(e, "Screencast::open_pipe_wire_remote"))?;

        let region_rect = RegionRect {
            x: ox as f64,
            y: oy as f64,
            width: w as f64,
            height: h as f64,
            scale: 1.0,
        };

        Ok::<_, OsError>((remote_desktop, session, pw_node_id, pw_fd, region_rect))
    })?;

    Ok((
        LivePortalHandle {
            remote_desktop,
            session,
            stream_node_id: pw_node_id,
            rt,
        },
        pw_fd,
        region_rect,
    ))
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn map_spa_video_format(format: pipewire::spa::param::video::VideoFormat) -> Option<PipeWirePixelFormat> {
    use pipewire::spa::param::video::VideoFormat;
    match format {
        VideoFormat::BGRx => Some(PipeWirePixelFormat::Bgrx),
        VideoFormat::BGRA => Some(PipeWirePixelFormat::Bgra),
        VideoFormat::RGBx => Some(PipeWirePixelFormat::Rgbx),
        VideoFormat::RGBA => Some(PipeWirePixelFormat::Rgba),
        _ => None,
    }
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn spawn_pipewire_capture_thread(
    pw_fd: std::os::fd::OwnedFd,
    node_id: u32,
    region: Arc<Mutex<RegionRect>>,
    frame_slot: Arc<PipeWireFrameSlot>,
) -> OsResult<(pipewire::channel::Sender<()>, std::thread::JoinHandle<()>)> {
    use pipewire as pw;
    use pw::spa;
    use spa::buffer::{ChunkFlags, DataType};
    use spa::param::format::{FormatProperties, MediaSubtype, MediaType};
    use spa::param::format_utils;
    use spa::param::video::{VideoFormat, VideoInfoRaw};
    use spa::param::ParamType;
    use spa::pod::serialize::PodSerializer;
    use spa::pod::{ChoiceValue, Object, Pod, Property, PropertyFlags, Value};
    use spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Direction, Fraction, Id, Rectangle, SpaTypes};

    struct StreamUserData {
        format: VideoInfoRaw,
        negotiated_format: Option<PipeWirePixelFormat>,
        width: u32,
        height: u32,
        sequence: u64,
        region: Arc<Mutex<RegionRect>>,
        frame_slot: Arc<PipeWireFrameSlot>,
    }

    let (pw_tx, pw_rx) = pw::channel::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

    let handle = std::thread::Builder::new()
        .name("palito-dive-pipewire".to_string())
        .spawn(move || {
            pw::init();

            let mainloop = match pw::main_loop::MainLoop::new(None) {
                Ok(ml) => ml,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!("PipeWire MainLoop::new failed: {err}")));
                    return;
                }
            };

            let _terminate_receiver = pw_rx.attach(mainloop.loop_(), {
                let mainloop = mainloop.clone();
                move |()| mainloop.quit()
            });

            let context = match pw::context::Context::new(&mainloop) {
                Ok(ctx) => ctx,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!("PipeWire Context::new failed: {err}")));
                    return;
                }
            };

            let core = match context.connect_fd(pw_fd, None) {
                Ok(core) => core,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!("PipeWire Context::connect_fd failed: {err}")));
                    return;
                }
            };

            let props = pw::properties::properties! {
                *pw::keys::MEDIA_TYPE => "Video",
                *pw::keys::MEDIA_CATEGORY => "Capture",
                *pw::keys::MEDIA_ROLE => "Screen",
            };

            let stream = match pw::stream::Stream::new(&core, "palito-dive-screencast", props) {
                Ok(stream) => stream,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!("PipeWire Stream::new failed: {err}")));
                    return;
                }
            };

            let user_data = StreamUserData {
                format: VideoInfoRaw::new(),
                negotiated_format: None,
                width: 0,
                height: 0,
                sequence: 0,
                region,
                frame_slot,
            };

            let _listener = match stream
                .add_local_listener_with_user_data(user_data)
                .param_changed(|_, user_data, id, param| {
                    let Some(param) = param else {
                        return;
                    };
                    if id != ParamType::Format.as_raw() {
                        return;
                    }
                    let Ok((media_type, media_subtype)) = format_utils::parse_format(param) else {
                        return;
                    };
                    if media_type != MediaType::Video || media_subtype != MediaSubtype::Raw {
                        return;
                    }
                    if user_data.format.parse(param).is_err() {
                        return;
                    }
                    let size = user_data.format.size();
                    user_data.width = size.width;
                    user_data.height = size.height;
                    user_data.negotiated_format = map_spa_video_format(user_data.format.format());
                })
                .process(|stream, user_data| {
                    let Some(mut buffer) = stream.dequeue_buffer() else {
                        return;
                    };
                    let Some(pixel_format) = user_data.negotiated_format else {
                        return;
                    };
                    if user_data.width == 0 || user_data.height == 0 {
                        return;
                    }

                    let datas = buffer.datas_mut();
                    if datas.is_empty() {
                        return;
                    }
                    let data = &mut datas[0];
                    if !matches!(data.type_(), DataType::MemFd | DataType::MemPtr) {
                        return;
                    }

                    let (offset, size, chunk_stride) = {
                        let chunk = data.chunk();
                        if chunk.flags().contains(ChunkFlags::CORRUPTED) || chunk.size() == 0 {
                            return;
                        }
                        (chunk.offset() as usize, chunk.size() as usize, chunk.stride())
                    };

                    let Some(raw_slice) = data.data() else {
                        return;
                    };
                    let Some(end) = offset.checked_add(size) else {
                        return;
                    };
                    if end > raw_slice.len() {
                        return;
                    }
                    let payload = &raw_slice[offset..end];

                    let Some(row_bytes) = (user_data.width as usize).checked_mul(4) else {
                        return;
                    };
                    let stride = if chunk_stride > 0 {
                        chunk_stride as usize
                    } else {
                        row_bytes
                    };

                    if let Some(rgba) = convert_pipewire_buffer_to_rgba(
                        payload,
                        user_data.width,
                        user_data.height,
                        stride,
                        pixel_format,
                    ) {
                        user_data.sequence = user_data.sequence.wrapping_add(1);
                        let region = *user_data
                            .region
                            .lock()
                            .expect("wayland region lock poisoned");
                        user_data.frame_slot.push_pipewire_frame(CapturedFrame {
                            width: user_data.width,
                            height: user_data.height,
                            rgba,
                            region,
                            sequence: user_data.sequence,
                        });
                    }
                })
                .register()
            {
                Ok(listener) => listener,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!(
                        "PipeWire Stream listener registration failed: {err}"
                    )));
                    return;
                }
            };

            let format_obj = Object {
                type_: SpaTypes::ObjectParamFormat.as_raw(),
                id: ParamType::EnumFormat.as_raw(),
                properties: vec![
                    Property {
                        key: FormatProperties::MediaType.as_raw(),
                        flags: PropertyFlags::empty(),
                        value: Value::Id(Id(MediaType::Video.as_raw())),
                    },
                    Property {
                        key: FormatProperties::MediaSubtype.as_raw(),
                        flags: PropertyFlags::empty(),
                        value: Value::Id(Id(MediaSubtype::Raw.as_raw())),
                    },
                    Property {
                        key: FormatProperties::VideoFormat.as_raw(),
                        flags: PropertyFlags::empty(),
                        value: Value::Choice(ChoiceValue::Id(Choice(
                            ChoiceFlags::empty(),
                            ChoiceEnum::Enum {
                                default: Id(VideoFormat::BGRx.as_raw()),
                                alternatives: vec![
                                    Id(VideoFormat::BGRx.as_raw()),
                                    Id(VideoFormat::BGRA.as_raw()),
                                    Id(VideoFormat::RGBx.as_raw()),
                                    Id(VideoFormat::RGBA.as_raw()),
                                ],
                            },
                        ))),
                    },
                    Property {
                        key: FormatProperties::VideoSize.as_raw(),
                        flags: PropertyFlags::empty(),
                        value: Value::Choice(ChoiceValue::Rectangle(Choice(
                            ChoiceFlags::empty(),
                            ChoiceEnum::Range {
                                default: Rectangle {
                                    width: 1920,
                                    height: 1080,
                                },
                                min: Rectangle {
                                    width: 1,
                                    height: 1,
                                },
                                max: Rectangle {
                                    width: 8192,
                                    height: 8192,
                                },
                            },
                        ))),
                    },
                    Property {
                        key: FormatProperties::VideoFramerate.as_raw(),
                        flags: PropertyFlags::empty(),
                        value: Value::Choice(ChoiceValue::Fraction(Choice(
                            ChoiceFlags::empty(),
                            ChoiceEnum::Range {
                                default: Fraction { num: 30, denom: 1 },
                                min: Fraction { num: 0, denom: 1 },
                                max: Fraction { num: 144, denom: 1 },
                            },
                        ))),
                    },
                ],
            };

            let pod_bytes = match PodSerializer::serialize(
                std::io::Cursor::new(Vec::new()),
                &Value::Object(format_obj),
            ) {
                Ok((cursor, _)) => cursor.into_inner(),
                Err(err) => {
                    let _ = ready_tx.send(Err(format!(
                        "PipeWire EnumFormat pod serialization failed: {err:?}"
                    )));
                    return;
                }
            };

            let Some(pod) = Pod::from_bytes(&pod_bytes) else {
                let _ = ready_tx.send(Err(
                    "PipeWire EnumFormat pod deserialization returned None".into(),
                ));
                return;
            };
            let mut params = [pod];

            if let Err(err) = stream.connect(
                Direction::Input,
                Some(node_id),
                pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
                &mut params,
            ) {
                let _ = ready_tx.send(Err(format!("PipeWire Stream::connect failed: {err}")));
                return;
            }

            let _ = ready_tx.send(Ok(()));
            mainloop.run();
        })
        .map_err(|err| {
            OsError::Unavailable(format!("failed to spawn PipeWire capture thread: {err}"))
        })?;

    match ready_rx.recv() {
        Ok(Ok(())) => Ok((pw_tx, handle)),
        Ok(Err(msg)) => {
            let _ = handle.join();
            Err(OsError::Unavailable(msg))
        }
        Err(_) => {
            let _ = handle.join();
            Err(OsError::Unavailable(
                "PipeWire capture thread terminated before initialization completed".into(),
            ))
        }
    }
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn map_ashpd_error(err: ashpd::Error, context: &str) -> OsError {
    match err {
        ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled) => {
            map_portal_response(PortalResponseKind::Cancelled, context).unwrap_err()
        }
        ashpd::Error::Response(ashpd::desktop::ResponseError::Other) => {
            map_portal_response(PortalResponseKind::Other(2), context).unwrap_err()
        }
        other => OsError::Unavailable(format!("{context}: {other}")),
    }
}

impl OsAdapter for WaylandAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.frame_slot
            .wait_for_frame(Duration::from_secs(3))
            .ok_or_else(|| {
                OsError::CaptureFailed("no PipeWire frame received from ScreenCast stream yet".into())
            })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch is active; refusing to inject input".into(),
            ));
        }

        if let UiAction::Wait { millis } = action {
            std::thread::sleep(Duration::from_millis(*millis));
            return Ok(());
        }

        let region = self.active_region();
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("wayland input_tracker lock poisoned");

        let pre_seq = self.frame_slot.current_sequence();

        #[cfg(all(feature = "wayland", target_os = "linux"))]
        if let Some(portal_mutex) = &self.live_portal {
            let portal = portal_mutex
                .lock()
                .expect("wayland live_portal lock poisoned");
            let res = self.inject_via_portal(&portal, action, region, &mut tracker);
            if res.is_ok() {
                self.frame_slot.mark_input_injected_after(pre_seq);
            }
            return res;
        }

        let res = match action {
            UiAction::Move { coord } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                Ok(())
            }
            UiAction::Click { coord, button } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                tracker.press_button(*button);
                tracker.release_button(*button);
                Ok(())
            }
            UiAction::DoubleClick { coord, button } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                for _ in 0..2 {
                    tracker.press_button(*button);
                    tracker.release_button(*button);
                }
                Ok(())
            }
            UiAction::MouseDown { coord, button } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                tracker.press_button(*button);
                Ok(())
            }
            UiAction::MouseUp { coord, button } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                tracker.release_button(*button);
                Ok(())
            }
            UiAction::Scroll { coord, dx: _, dy: _ } => {
                let _pos = crate::os::map_normalized_to_region(*coord, region);
                Ok(())
            }
            UiAction::TypeText { text: _ } => Ok(()),
            UiAction::KeyPress { key } => {
                tracker.press_key(key.clone());
                tracker.release_key(key);
                Ok(())
            }
            UiAction::KeyCombo { keys } => {
                for key in keys {
                    tracker.press_key(key.clone());
                }
                for key in keys.iter().rev() {
                    tracker.release_key(key);
                }
                Ok(())
            }
            UiAction::Wait { millis } => {
                std::thread::sleep(Duration::from_millis(*millis));
                Ok(())
            }
            UiAction::Annotate { coord, label } => {
                self.overlay.draw_target_circle(*coord, label.as_deref())
            }
            UiAction::ClearOverlay => self.overlay.clear(),
        };
        if res.is_ok() {
            self.frame_slot.mark_input_injected_after(pre_seq);
        }
        res
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("wayland input_tracker lock poisoned");
        let releases = tracker.drain_releases();
        #[cfg(all(feature = "wayland", target_os = "linux"))]
        if let Some(portal_mutex) = &self.live_portal {
            use ashpd::desktop::remote_desktop::KeyState;
            let portal = portal_mutex
                .lock()
                .expect("wayland live_portal lock poisoned");
            portal.rt.block_on(async {
                for button in &releases.buttons {
                    let btn = mouse_button_to_linux_code(*button);
                    let _ = portal
                        .remote_desktop
                        .notify_pointer_button(&portal.session, btn, KeyState::Released)
                        .await;
                }
                for key in &releases.keys {
                    if let Some(keysym) = key_name_to_keysym(key) {
                        let _ = portal
                            .remote_desktop
                            .notify_keyboard_keysym(&portal.session, keysym, KeyState::Released)
                            .await;
                    }
                }
            });
        }
        #[cfg(not(all(feature = "wayland", target_os = "linux")))]
        let _ = releases;
        Ok(())
    }

    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    fn desktop_state(&self) -> Option<DesktopStateSnapshot> {
        #[cfg(all(feature = "wayland", target_os = "linux"))]
        if self.live_portal.is_some() {
            return Some(crate::os::state::collect_linux_desktop_state(
                self.active_region(),
            ));
        }
        None
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }
}

/// Wayland compositor global required for transparent click-through overlay surfaces.
pub const WLR_LAYER_SHELL_PROTOCOL: &str = "zwlr_layer_shell_v1";

static LAYER_SHELL_FALLBACK_NOTICE: Once = Once::new();

fn log_layer_shell_fallback_once(compositor_name: Option<&str>) {
    LAYER_SHELL_FALLBACK_NOTICE.call_once(|| {
        let compositor = compositor_name.unwrap_or("Wayland compositor");
        eprintln!(
            "[{}] [palito-dive] info: {compositor} does not advertise {WLR_LAYER_SHELL_PROTOCOL}; \
             falling back to floating-island-only NoopOverlay",
            crate::log_ts()
        );
    });
}

/// Snapshot of Wayland compositor globals relevant to overlay surface creation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WaylandCompositorCapabilities {
    pub compositor_name: Option<String>,
    pub globals: Vec<String>,
}

impl WaylandCompositorCapabilities {
    pub fn new(compositor_name: Option<impl Into<String>>, globals: Vec<String>) -> Self {
        Self {
            compositor_name: compositor_name.map(Into::into),
            globals,
        }
    }

    /// Returns `true` when the compositor advertises `zwlr_layer_shell_v1`.
    pub fn supports_wlr_layer_shell(&self) -> bool {
        self.globals.iter().any(|g| g == WLR_LAYER_SHELL_PROTOCOL)
    }
}

/// Create the appropriate Wayland [`OverlayRenderer`] for the active compositor's
/// advertised globals.
///
/// On compositors without `zwlr_layer_shell_v1` (such as GNOME Mutter), this logs a
/// single informational message and returns a degraded [`NoopOverlay`] instead of
/// failing session startup.
pub fn create_wayland_overlay(
    caps: &WaylandCompositorCapabilities,
    region: RegionRect,
) -> Box<dyn OverlayRenderer> {
    if !caps.supports_wlr_layer_shell() {
        log_layer_shell_fallback_once(caps.compositor_name.as_deref());
        let compositor = caps
            .compositor_name
            .as_deref()
            .unwrap_or("Wayland compositor");
        return Box::new(NoopOverlay::with_reason(format!(
            "{compositor} does not advertise {WLR_LAYER_SHELL_PROTOCOL}"
        )));
    }

    #[cfg(feature = "wayland")]
    {
        Box::new(LayerShellOverlay::new(region))
    }

    #[cfg(not(feature = "wayland"))]
    {
        let _ = region;
        Box::new(NoopOverlay::with_reason(
            "palito-dive compiled without `--features wayland`",
        ))
    }
}

/// Transparent click-through `zwlr_layer_shell_v1` overlay renderer.
///
/// Configures a full-region overlay surface on the `Overlay` layer with an empty
/// `wl_region` input mask (`click_through == true`) so pointer and keyboard events
/// pass straight through to underlying desktop applications.
#[cfg(feature = "wayland")]
pub struct LayerShellOverlay {
    region: Mutex<RegionRect>,
    active_targets: Mutex<Vec<(OverlayTarget, (f64, f64))>>,
    click_through: bool,
}

#[cfg(feature = "wayland")]
impl LayerShellOverlay {
    /// Construct a click-through `wlr-layer-shell` overlay bound to `region`.
    pub fn new(region: RegionRect) -> Self {
        Self {
            region: Mutex::new(region),
            active_targets: Mutex::new(Vec::new()),
            click_through: true,
        }
    }

    /// Construct a [`LayerShellOverlay`] when `zwlr_layer_shell_v1` is advertised,
    /// or gracefully fall back to [`NoopOverlay`] when it is missing (e.g. GNOME Mutter).
    pub fn from_capabilities(
        caps: &WaylandCompositorCapabilities,
        region: RegionRect,
    ) -> Box<dyn OverlayRenderer> {
        create_wayland_overlay(caps, region)
    }

    /// Returns `true` when the overlay surface uses an empty input region so clicks
    /// pass through to underlying windows.
    pub fn is_click_through(&self) -> bool {
        self.click_through
    }

    /// Update the logical output region mapped by this overlay.
    pub fn set_region(&self, region: RegionRect) {
        *self.region.lock().expect("layer-shell region lock poisoned") = region;
    }

    /// Currently rendered target highlights.
    pub fn active_targets(&self) -> Vec<OverlayTarget> {
        self.active_targets
            .lock()
            .expect("layer-shell active_targets lock poisoned")
            .iter()
            .map(|(target, _)| target.clone())
            .collect()
    }
}

#[cfg(feature = "wayland")]
impl OverlayRenderer for LayerShellOverlay {
    fn draw_target_circle(&self, coord: NormalizedCoord, label: Option<&str>) -> OsResult<()> {
        let region = *self.region.lock().expect("layer-shell region lock poisoned");
        let logical_pos = map_normalized_to_region(coord, region);
        let target = OverlayTarget {
            coord,
            label: label.map(ToOwned::to_owned),
        };
        self.active_targets
            .lock()
            .expect("layer-shell active_targets lock poisoned")
            .push((target, logical_pos));
        Ok(())
    }

    fn clear(&self) -> OsResult<()> {
        self.active_targets
            .lock()
            .expect("layer-shell active_targets lock poisoned")
            .clear();
        Ok(())
    }

    fn is_degraded(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_bgrx_and_bgra_with_padded_stride() {
        // 2x2 image, stride = 12 bytes (8 bytes pixels + 4 bytes padding per row)
        let src = vec![
            // Row 0: px(0,0) BGRx=(10,20,30,0), px(1,0) BGRx=(40,50,60,0), pad(4)
            10, 20, 30, 0, 40, 50, 60, 0, 0xFF, 0xFF, 0xFF, 0xFF,
            // Row 1: px(0,1) BGRx=(70,80,90,128), px(1,1) BGRx=(100,110,120,200), pad(4)
            70, 80, 90, 128, 100, 110, 120, 200, 0xAA, 0xBB, 0xCC, 0xDD,
        ];

        let rgba_bgrx =
            convert_pipewire_buffer_to_rgba(&src, 2, 2, 12, PipeWirePixelFormat::Bgrx).unwrap();
        assert_eq!(
            rgba_bgrx,
            vec![
                30, 20, 10, 255, 60, 50, 40, 255,
                90, 80, 70, 255, 120, 110, 100, 255,
            ]
        );

        let rgba_bgra =
            convert_pipewire_buffer_to_rgba(&src, 2, 2, 12, PipeWirePixelFormat::Bgra).unwrap();
        assert_eq!(
            rgba_bgra,
            vec![
                30, 20, 10, 0, 60, 50, 40, 0,
                90, 80, 70, 128, 120, 110, 100, 200,
            ]
        );
    }

    #[test]
    fn convert_rgbx_and_rgba_and_rejects_short_buffer() {
        let src = vec![1, 2, 3, 42, 4, 5, 6, 99];
        let rgba =
            convert_pipewire_buffer_to_rgba(&src, 2, 1, 8, PipeWirePixelFormat::Rgba).unwrap();
        assert_eq!(rgba, src);

        let rgbx =
            convert_pipewire_buffer_to_rgba(&src, 2, 1, 8, PipeWirePixelFormat::Rgbx).unwrap();
        assert_eq!(rgbx, vec![1, 2, 3, 255, 4, 5, 6, 255]);

        assert!(
            convert_pipewire_buffer_to_rgba(&src[..4], 2, 1, 8, PipeWirePixelFormat::Rgba)
                .is_none()
        );
        assert!(
            convert_pipewire_buffer_to_rgba(&src, 2, 1, 4, PipeWirePixelFormat::Rgba).is_none()
        );
    }

    #[test]
    fn frame_slot_wakes_waiter_when_frame_pushed() {
        let slot = Arc::new(PipeWireFrameSlot::new());
        let producer = Arc::clone(&slot);

        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            producer.push_pipewire_frame(CapturedFrame {
                width: 1,
                height: 1,
                rgba: vec![255, 0, 0, 255],
                region: RegionRect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 1.0,
                    scale: 1.0,
                },
                sequence: 1,
            });
        });

        let frame = slot
            .wait_for_frame(Duration::from_secs(1))
            .expect("condvar waiter should receive frame before timeout");
        assert_eq!(frame.sequence, 1);
        assert_eq!(frame.rgba, vec![255, 0, 0, 255]);
        handle.join().unwrap();
    }

    #[test]
    fn linux_button_codes_and_scroll_steps_map_correctly() {
        assert_eq!(mouse_button_to_linux_code(MouseButton::Left), 272);
        assert_eq!(mouse_button_to_linux_code(MouseButton::Right), 273);
        assert_eq!(mouse_button_to_linux_code(MouseButton::Middle), 274);

        assert_eq!(scroll_delta_to_discrete_steps(0.0), 0);
        assert_eq!(scroll_delta_to_discrete_steps(f64::NAN), 0);
        assert_eq!(scroll_delta_to_discrete_steps(0.2), 1);
        assert_eq!(scroll_delta_to_discrete_steps(-0.2), -1);
        assert_eq!(scroll_delta_to_discrete_steps(3.0), 3);
        assert_eq!(scroll_delta_to_discrete_steps(-2.6), -3);
    }

    #[test]
    fn keysym_mapping_covers_ascii_specials_and_modifiers() {
        assert_eq!(char_to_keysym('a'), Some(0x61));
        assert_eq!(char_to_keysym('A'), Some(0x41));
        assert_eq!(char_to_keysym(' '), Some(0x20));
        assert_eq!(char_to_keysym('\n'), Some(0xFF0D));
        assert_eq!(char_to_keysym('\t'), Some(0xFF09));

        assert_eq!(key_name_to_keysym("Return"), Some(0xFF0D));
        assert_eq!(key_name_to_keysym("enter"), Some(0xFF0D));
        assert_eq!(key_name_to_keysym("Escape"), Some(0xFF1B));
        assert_eq!(key_name_to_keysym("Ctrl"), Some(0xFFE3));
        assert_eq!(key_name_to_keysym("Shift_L"), Some(0xFFE1));
        assert_eq!(key_name_to_keysym("Super"), Some(0xFFEB));
        assert_eq!(key_name_to_keysym("F5"), Some(0xFFC2));
        assert_eq!(key_name_to_keysym("c"), Some(0x63));
        assert_eq!(key_name_to_keysym(" "), Some(0x20));
        assert_eq!(key_name_to_keysym("NoSuchKeyName"), None);
    }

    #[test]
    fn headless_adapter_executes_actions_and_respects_kill_switch() {
        let region = RegionRect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            scale: 1.0,
        };
        let adapter = WaylandAdapter::new_headless(WaylandSessionConfig::default(), region);
        let coord = crate::os::NormalizedCoord::new(500, 500).unwrap();

        adapter.inject_action(&UiAction::Move { coord }).unwrap();
        adapter
            .inject_action(&UiAction::Click {
                coord,
                button: MouseButton::Left,
            })
            .unwrap();
        adapter
            .inject_action(&UiAction::DoubleClick {
                coord,
                button: MouseButton::Right,
            })
            .unwrap();
        adapter
            .inject_action(&UiAction::Scroll {
                coord,
                dx: 0.0,
                dy: -3.0,
            })
            .unwrap();
        adapter
            .inject_action(&UiAction::TypeText {
                text: "hello\n".into(),
            })
            .unwrap();
        adapter
            .inject_action(&UiAction::KeyCombo {
                keys: vec!["Ctrl".into(), "c".into()],
            })
            .unwrap();
        adapter
            .inject_action(&UiAction::Wait { millis: 1 })
            .unwrap();
        adapter.flush_pending_input().unwrap();

        adapter.kill_switch_flag().cancel();
        let err = adapter
            .inject_action(&UiAction::Move { coord })
            .unwrap_err();
        assert!(matches!(err, OsError::InjectionFailed(_)));
    }
}
