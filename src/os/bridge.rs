use crate::os::{
    CapturedFrame, HumanTakeoverState, KillSwitchFlag, MouseButton, NormalizedCoord, OsAdapter,
    OsError, OsResult, RegionRect, UiAction, map_normalized_to_region,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::Duration;

const BRIDGE_IO_TIMEOUT: Duration = Duration::from_secs(10);

struct BridgeConn {
    writer: TcpStream,
    reader: BufReader<TcpStream>,
    region: RegionRect,
}

impl BridgeConn {
    fn send_request(&mut self, req: &Value) -> Result<Value, String> {
        let mut payload =
            serde_json::to_string(req).map_err(|e| format!("failed to serialize request: {e}"))?;
        payload.push('\n');
        self.writer
            .write_all(payload.as_bytes())
            .map_err(|e| format!("bridge TCP write failed: {e}"))?;
        self.writer
            .flush()
            .map_err(|e| format!("bridge TCP flush failed: {e}"))?;

        let mut line = String::new();
        let bytes = self
            .reader
            .read_line(&mut line)
            .map_err(|e| format!("bridge TCP read failed: {e}"))?;
        if bytes == 0 {
            return Err("bridge closed TCP connection".to_string());
        }

        let resp: Value = serde_json::from_str(line.trim())
            .map_err(|e| format!("invalid JSON response from bridge: {e}"))?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let err_msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown bridge error");
            return Err(format!("bridge error: {err_msg}"));
        }
        Ok(resp)
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum BridgeWireAction {
    Move {
        x: f64,
        y: f64,
    },
    Click {
        x: f64,
        y: f64,
        button: MouseButton,
    },
    DoubleClick {
        x: f64,
        y: f64,
        button: MouseButton,
    },
    MouseDown {
        x: f64,
        y: f64,
        button: MouseButton,
    },
    MouseUp {
        x: f64,
        y: f64,
        button: MouseButton,
    },
    Scroll {
        x: f64,
        y: f64,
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
        x: f64,
        y: f64,
        label: Option<String>,
    },
    ClearOverlay,
}

/// Control events polled from the evaluation bridge via `{"op":"poll_events"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BridgeControlEvent {
    SetMicMuted { muted: bool },
    SubmitText { text: String },
    DoubleEscape,
    HumanActivity { duration_ms: u64 },
}

fn map_physical_pixel(coord: NormalizedCoord, region: RegionRect) -> (f64, f64) {
    let (lx, ly) = map_normalized_to_region(coord, region);
    (lx * region.scale, ly * region.scale)
}

fn to_wire_action(action: &UiAction, region: RegionRect) -> BridgeWireAction {
    match action {
        UiAction::Move { coord } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::Move { x, y }
        }
        UiAction::Click { coord, button } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::Click {
                x,
                y,
                button: *button,
            }
        }
        UiAction::DoubleClick { coord, button } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::DoubleClick {
                x,
                y,
                button: *button,
            }
        }
        UiAction::MouseDown { coord, button } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::MouseDown {
                x,
                y,
                button: *button,
            }
        }
        UiAction::MouseUp { coord, button } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::MouseUp {
                x,
                y,
                button: *button,
            }
        }
        UiAction::Scroll { coord, dx, dy } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::Scroll {
                x,
                y,
                dx: *dx,
                dy: *dy,
            }
        }
        UiAction::TypeText { text } => BridgeWireAction::TypeText { text: text.clone() },
        UiAction::KeyPress { key } => BridgeWireAction::KeyPress { key: key.clone() },
        UiAction::KeyCombo { keys } => BridgeWireAction::KeyCombo { keys: keys.clone() },
        UiAction::Wait { millis } => BridgeWireAction::Wait { millis: *millis },
        UiAction::Annotate { coord, label } => {
            let (x, y) = map_physical_pixel(*coord, region);
            BridgeWireAction::Annotate {
                x,
                y,
                label: label.clone(),
            }
        }
        UiAction::ClearOverlay => BridgeWireAction::ClearOverlay,
    }
}

fn parse_nonzero_u32_field(resp: &Value, field: &str) -> Result<u32, String> {
    let raw = resp
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("bridge response missing integer field '{field}'"))?;
    let val = u32::try_from(raw)
        .map_err(|_| format!("bridge response field '{field}' exceeds u32: {raw}"))?;
    if val == 0 {
        return Err(format!("bridge response field '{field}' must be > 0, got 0"));
    }
    Ok(val)
}

fn parse_f64_field(resp: &Value, field: &str) -> Result<f64, String> {
    let val = resp
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("bridge response missing numeric field '{field}'"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!(
            "bridge response field '{field}' must be finite and > 0, got {val}"
        ));
    }
    Ok(val)
}

/// Zero-dependency TCP + `/dev/shm` `OsAdapter` for automated desktop/browser evaluation.
pub struct BridgeOsAdapter {
    conn: Mutex<BridgeConn>,
    kill_switch: KillSwitchFlag,
    takeover: HumanTakeoverState,
}

impl BridgeOsAdapter {
    /// Connect to a newline-delimited JSON evaluation bridge at `addr` (`HOST:PORT`).
    pub fn connect(addr: &str) -> OsResult<Self> {
        let writer = TcpStream::connect(addr).map_err(|e| {
            OsError::Unavailable(format!("failed to connect to eval bridge at '{addr}': {e}"))
        })?;
        writer
            .set_read_timeout(Some(BRIDGE_IO_TIMEOUT))
            .map_err(|e| OsError::Unavailable(format!("failed to set read timeout: {e}")))?;
        writer
            .set_write_timeout(Some(BRIDGE_IO_TIMEOUT))
            .map_err(|e| OsError::Unavailable(format!("failed to set write timeout: {e}")))?;
        let _ = writer.set_nodelay(true);

        let reader_stream = writer
            .try_clone()
            .map_err(|e| OsError::Unavailable(format!("failed to clone bridge TCP stream: {e}")))?;

        let mut conn = BridgeConn {
            writer,
            reader: BufReader::new(reader_stream),
            region: RegionRect::from_physical(0.0, 0.0, 1, 1, 1.0),
        };

        let resp = conn
            .send_request(&json!({ "op": "hello" }))
            .map_err(OsError::Unavailable)?;
        let width = parse_nonzero_u32_field(&resp, "width").map_err(OsError::Unavailable)?;
        let height = parse_nonzero_u32_field(&resp, "height").map_err(OsError::Unavailable)?;
        let scale = parse_f64_field(&resp, "scale").map_err(OsError::Unavailable)?;
        conn.region = RegionRect::from_physical(0.0, 0.0, width, height, scale);

        Ok(Self {
            conn: Mutex::new(conn),
            kill_switch: KillSwitchFlag::new(),
            takeover: HumanTakeoverState::new(),
        })
    }

    /// Poll queued control events from the bridge (`{"op":"poll_events"}`).
    ///
    /// Tolerates legacy responses (`{"ok":true}` without `"events"`), returning `Ok(vec![])`.
    /// Any `HumanActivity` event is applied immediately to this adapter's `HumanTakeoverState`.
    pub fn poll_control_events(&self) -> OsResult<Vec<BridgeControlEvent>> {
        if self.kill_switch.is_cancelled() {
            return Ok(Vec::new());
        }
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| OsError::Backend("bridge connection mutex poisoned".to_string()))?;
        let resp = conn
            .send_request(&json!({ "op": "poll_events" }))
            .map_err(OsError::Backend)?;
        let Some(raw_events) = resp.get("events") else {
            return Ok(Vec::new());
        };
        if raw_events.is_null() {
            return Ok(Vec::new());
        }
        let events: Vec<BridgeControlEvent> =
            serde_json::from_value(raw_events.clone()).map_err(|e| {
                OsError::Backend(format!("invalid bridge control events payload: {e}"))
            })?;
        for ev in &events {
            if let BridgeControlEvent::HumanActivity { duration_ms } = ev {
                self.takeover
                    .record_human_activity(Duration::from_millis(*duration_ms));
            }
        }
        Ok(events)
    }
}

impl OsAdapter for BridgeOsAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::CaptureFailed("kill switch triggered".to_string()));
        }

        let mut conn = self
            .conn
            .lock()
            .map_err(|_| OsError::CaptureFailed("bridge connection mutex poisoned".to_string()))?;
        let resp = conn
            .send_request(&json!({ "op": "capture" }))
            .map_err(OsError::CaptureFailed)?;

        let width = parse_nonzero_u32_field(&resp, "width").map_err(OsError::CaptureFailed)?;
        let height = parse_nonzero_u32_field(&resp, "height").map_err(OsError::CaptureFailed)?;
        let scale = parse_f64_field(&resp, "scale").map_err(OsError::CaptureFailed)?;
        let sequence = resp
            .get("sequence")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                OsError::CaptureFailed("bridge capture response missing 'sequence'".to_string())
            })?;
        let rgba_path = resp
            .get("rgba_path")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                OsError::CaptureFailed("bridge capture response missing 'rgba_path'".to_string())
            })?;

        let expected_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                OsError::CaptureFailed(format!("capture dimensions overflow: {width}x{height}"))
            })?;

        let rgba = std::fs::read(rgba_path).map_err(|e| {
            OsError::CaptureFailed(format!("failed to read rgba frame '{rgba_path}': {e}"))
        })?;
        if rgba.len() != expected_bytes {
            return Err(OsError::CaptureFailed(format!(
                "invalid rgba frame size for '{rgba_path}': got {} bytes, expected {expected_bytes} ({width}x{height}x4)",
                rgba.len()
            )));
        }

        let region = RegionRect::from_physical(0.0, 0.0, width, height, scale);
        conn.region = region;

        Ok(CapturedFrame {
            width,
            height,
            rgba,
            region,
            sequence,
        })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch triggered".to_string(),
            ));
        }

        let mut conn = self.conn.lock().map_err(|_| {
            OsError::InjectionFailed("bridge connection mutex poisoned".to_string())
        })?;
        let wire_action = to_wire_action(action, conn.region);
        conn.send_request(&json!({
            "op": "inject",
            "action": wire_action
        }))
        .map_err(OsError::InjectionFailed)?;
        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut conn = self.conn.lock().map_err(|_| {
            OsError::InjectionFailed("bridge connection mutex poisoned".to_string())
        })?;
        conn.send_request(&json!({ "op": "flush" }))
            .map_err(OsError::InjectionFailed)?;
        Ok(())
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }

    fn human_takeover_active(&self) -> bool {
        self.takeover.is_active()
    }
}
