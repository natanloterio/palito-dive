use crate::os::{
    CapturedFrame, KillSwitchFlag, MouseButton, NORMALIZED_MAX, NormalizedCoord, OsAdapter,
    OsError, RegionRect, UiAction,
};
use palito::grammar::JsonSchema;
use palito::manager::client::ImageInput;
use palito::manager::{
    CancelFlag, LlmRequest, ManagerError, ModelManager, Priority, RoleId, Target,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by the desktop agent loop, schema validator, or trajectory logger.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("OS adapter error: {0}")]
    Os(#[from] OsError),
    #[error("model manager error: {0}")]
    Manager(#[from] ManagerError),
    #[error("invalid action payload: {0}")]
    InvalidAction(String),
    #[error("session cancelled by kill switch")]
    Cancelled,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type AgentResult<T> = std::result::Result<T, AgentError>;

const SUPPORTED_ACTIONS: &[&str] = &[
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "move",
    "scroll",
    "type_text",
    "key_press",
    "wait",
    "done",
];

/// Decomposed action payload produced by the Planner + Grounder loop.
///
/// Coordinates `(x, y)` are normalized to `0..=1000` (resolution- and HiDPI-independent).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionSchema {
    pub thought: String,
    pub target_desc: String,
    pub action: String,
    pub x: u16,
    pub y: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl ActionSchema {
    /// Parse a JSON action payload and validate both the action name and coordinate bounds (`0..=1000`).
    pub fn parse_and_validate(raw: &str) -> AgentResult<Self> {
        let trimmed = strip_code_fences(raw);
        let parsed: Self = serde_json::from_str(trimmed)
            .map_err(|e| AgentError::InvalidAction(format!("failed to parse action JSON: {e}")))?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validate that `action` is supported and `(x, y)` lie within `0..=1000`.
    pub fn validate(&self) -> AgentResult<()> {
        if self.x > NORMALIZED_MAX || self.y > NORMALIZED_MAX {
            return Err(AgentError::InvalidAction(format!(
                "coordinates ({}, {}) out of bounds 0..={NORMALIZED_MAX}",
                self.x, self.y
            )));
        }
        let normalized_action = self.action.trim().to_ascii_lowercase();
        if !SUPPORTED_ACTIONS.contains(&normalized_action.as_str()) {
            return Err(AgentError::InvalidAction(format!(
                "unsupported action '{}'",
                self.action
            )));
        }
        Ok(())
    }

    /// Convert this validated `ActionSchema` into an `OsAdapter` `UiAction`.
    /// Returns `Ok(None)` when `action == "done"`.
    pub fn to_ui_action(&self) -> AgentResult<Option<UiAction>> {
        self.validate()?;
        let coord = NormalizedCoord::new(self.x, self.y)
            .map_err(|e| AgentError::InvalidAction(e.to_string()))?;

        match self.action.trim().to_ascii_lowercase().as_str() {
            "done" => Ok(None),
            "click" => Ok(Some(UiAction::Click {
                coord,
                button: MouseButton::Left,
            })),
            "right_click" => Ok(Some(UiAction::Click {
                coord,
                button: MouseButton::Right,
            })),
            "middle_click" => Ok(Some(UiAction::Click {
                coord,
                button: MouseButton::Middle,
            })),
            "double_click" => Ok(Some(UiAction::DoubleClick {
                coord,
                button: MouseButton::Left,
            })),
            "move" => Ok(Some(UiAction::Move { coord })),
            "scroll" => Ok(Some(UiAction::Scroll {
                coord,
                dx: 0.0,
                dy: -120.0,
            })),
            "type_text" => Ok(Some(UiAction::TypeText {
                text: self
                    .text
                    .clone()
                    .unwrap_or_else(|| self.target_desc.clone()),
            })),
            "key_press" => Ok(Some(UiAction::KeyPress {
                key: self
                    .text
                    .clone()
                    .unwrap_or_else(|| self.target_desc.clone()),
            })),
            "wait" => Ok(Some(UiAction::Wait { millis: 250 })),
            other => Err(AgentError::InvalidAction(format!(
                "unsupported action '{other}'"
            ))),
        }
    }

    /// JSON Schema for grammar-constrained decoding of `{ thought, target_desc, action, x, y }`.
    pub fn json_schema() -> JsonSchema {
        JsonSchema::new(json!({
            "type": "object",
            "properties": {
                "thought": { "type": "string" },
                "target_desc": { "type": "string" },
                "action": {
                    "type": "string",
                    "enum": SUPPORTED_ACTIONS
                },
                "x": { "type": "integer", "minimum": 0, "maximum": NORMALIZED_MAX },
                "y": { "type": "integer", "minimum": 0, "maximum": NORMALIZED_MAX },
                "text": { "type": "string" }
            },
            "required": ["thought", "target_desc", "action", "x", "y"],
            "additionalProperties": false
        }))
        .expect("ActionSchema JSON schema must be valid")
    }
}

/// Semantic plan emitted by a [`Planner`] before coordinate grounding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub thought: String,
    pub target_desc: String,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// High-level reasoning trait that decides *what* UI target to interact with next.
pub trait Planner: Send + Sync {
    fn plan(
        &self,
        instruction: &str,
        frame: &CapturedFrame,
        history: &[ActionSchema],
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep>;
}

/// Visual localization trait that maps a semantic `target_desc` onto a normalized `0..=1000` coordinate.
pub trait Grounder: Send + Sync {
    fn ground(
        &self,
        plan: &PlanStep,
        frame: &CapturedFrame,
        cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord>;
}

/// Unified agent backed by Palito's [`ModelManager`], routing planning to
/// `Target::Role("planner")` and grounding to `Target::Role("grounder")`.
///
/// Under single-model profiles (such as `compact_8gb`), both roles resolve to the
/// same deduplicated physical model inside `ModelManager`.
pub struct UnifiedSingleModelAgent {
    manager: Arc<ModelManager>,
    planner_target: Target,
    grounder_target: Target,
}

impl UnifiedSingleModelAgent {
    pub fn new(manager: Arc<ModelManager>) -> Self {
        Self {
            manager,
            planner_target: Target::Role(RoleId::from("planner")),
            grounder_target: Target::Role(RoleId::from("grounder")),
        }
    }

    pub fn with_targets(
        manager: Arc<ModelManager>,
        planner_target: Target,
        grounder_target: Target,
    ) -> Self {
        Self {
            manager,
            planner_target,
            grounder_target,
        }
    }

    pub fn manager(&self) -> &Arc<ModelManager> {
        &self.manager
    }

    pub fn planner_target(&self) -> &Target {
        &self.planner_target
    }

    pub fn grounder_target(&self) -> &Target {
        &self.grounder_target
    }
}

#[derive(Deserialize)]
struct GroundedPoint {
    x: u16,
    y: u16,
}

fn plan_step_json_schema() -> JsonSchema {
    JsonSchema::new(json!({
        "type": "object",
        "properties": {
            "thought": { "type": "string" },
            "target_desc": { "type": "string" },
            "action": {
                "type": "string",
                "enum": SUPPORTED_ACTIONS
            },
            "text": { "type": "string" }
        },
        "required": ["thought", "target_desc", "action"],
        "additionalProperties": false
    }))
    .expect("PlanStep JSON schema must be valid")
}

fn coord_json_schema() -> JsonSchema {
    JsonSchema::new(json!({
        "type": "object",
        "properties": {
            "x": { "type": "integer", "minimum": 0, "maximum": NORMALIZED_MAX },
            "y": { "type": "integer", "minimum": 0, "maximum": NORMALIZED_MAX }
        },
        "required": ["x", "y"],
        "additionalProperties": false
    }))
    .expect("GroundedPoint JSON schema must be valid")
}

/// Default maximum width (`1280`, 720p) for VLM image inputs.
pub const DEFAULT_VLM_MAX_WIDTH: u32 = 1280;

/// Default maximum height (`720`, 720p) for VLM image inputs.
pub const DEFAULT_VLM_MAX_HEIGHT: u32 = 720;

fn maybe_attach_frame_image(
    mut request: LlmRequest,
    vision_capable: bool,
    frame: &CapturedFrame,
) -> LlmRequest {
    if vision_capable {
        let (width, height, data) =
            downscale_rgba_for_vlm(frame, DEFAULT_VLM_MAX_WIDTH, DEFAULT_VLM_MAX_HEIGHT);
        if width > 0 && height > 0 && !data.is_empty() {
            request = request.with_image(ImageInput::RawRgb {
                width,
                height,
                data: Arc::from(data),
            });
        }
    }
    request
}

impl Planner for UnifiedSingleModelAgent {
    fn plan(
        &self,
        instruction: &str,
        frame: &CapturedFrame,
        history: &[ActionSchema],
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        if cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }

        let client = self.manager.llm(self.planner_target.clone())?;
        let history_json = serde_json::to_string(history)?;
        let prompt = format!(
            "You are a desktop automation planner.\n\
             Instruction: {instruction}\n\
             Screen frame: {}x{} (sequence {}).\n\
             Previous steps: {history_json}\n\
             Respond with a JSON object containing keys: thought, target_desc, action (one of {:?}), and optional text.",
            frame.width, frame.height, frame.sequence, SUPPORTED_ACTIONS
        );

        let request = maybe_attach_frame_image(
            LlmRequest::from_prompt(prompt)
                .with_priority(Priority::Interactive)
                .with_json_schema(plan_step_json_schema()),
            client.capabilities().vision,
            frame,
        );

        let stream = client.generate_stream(request, cancel.clone())?;
        let (text, _finish) = stream.collect_text().map_err(|e| match e {
            ManagerError::Cancelled => AgentError::Cancelled,
            other => AgentError::Manager(other),
        })?;

        let trimmed = strip_code_fences(&text);
        let step: PlanStep = serde_json::from_str(trimmed).map_err(|e| {
            AgentError::InvalidAction(format!("planner produced invalid JSON: {e}"))
        })?;
        Ok(step)
    }
}

impl Grounder for UnifiedSingleModelAgent {
    fn ground(
        &self,
        plan: &PlanStep,
        frame: &CapturedFrame,
        cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        if cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }

        let client = self.manager.llm(self.grounder_target.clone())?;
        let is_uitars = client
            .model_id()
            .as_str()
            .to_ascii_lowercase()
            .contains("uitars")
            || client
                .model_id()
                .as_str()
                .to_ascii_lowercase()
                .contains("ui-tars");

        let (prompt, use_json_schema) = if is_uitars {
            (
                format!(
                    "You are a GUI agent. You are given a task and a screenshot.\n\
                     ## Output Format\n\
                     Thought: ...\n\
                     Action: click(start_box='(x,y)')\n\
                     Note: x and y are integers in 0..1000 normalized to the screenshot.\n\
                     ## User Instruction\n\
                     Locate and click: {}",
                    plan.target_desc
                ),
                false,
            )
        } else {
            (
                format!(
                    "You are a desktop UI grounder.\n\
                     Locate the target element on a {}x{} screen using normalized 0..=1000 coordinates.\n\
                     Thought: {}\n\
                     Action: {}\n\
                     Target description: {}\n\
                     Respond with JSON {{\"x\": <0..1000>, \"y\": <0..1000>}}.",
                    frame.width, frame.height, plan.thought, plan.action, plan.target_desc
                ),
                true,
            )
        };

        let mut req = LlmRequest::from_prompt(prompt).with_priority(Priority::Interactive);
        if use_json_schema {
            req = req.with_json_schema(coord_json_schema());
        }
        let request = maybe_attach_frame_image(req, client.capabilities().vision, frame);

        let stream = client.generate_stream(request, cancel.clone())?;
        let (text, _finish) = stream.collect_text().map_err(|e| match e {
            ManagerError::Cancelled => AgentError::Cancelled,
            other => AgentError::Manager(other),
        })?;

        parse_grounded_coord(&text)
    }
}

/// Parses either JSON `{"x": u, "y": v}` or native UI-TARS `start_box='(x,y)'` / `(x, y)` coordinates.
pub fn parse_grounded_coord(raw: &str) -> AgentResult<NormalizedCoord> {
    let trimmed = strip_code_fences(raw);
    if let Ok(point) = serde_json::from_str::<GroundedPoint>(trimmed) {
        return NormalizedCoord::new(point.x, point.y)
            .map_err(|e| AgentError::InvalidAction(e.to_string()));
    }
    // Parse native UI-TARS `start_box='(x,y)'` or `(x, y)` coordinate pair.
    let search = trimmed
        .find("start_box")
        .map(|idx| &trimmed[idx..])
        .unwrap_or(trimmed);
    if let Some(open) = search.find('(') {
        let rest = &search[open + 1..];
        if let Some(close) = rest.find(')') {
            let inner = &rest[..close];
            let nums: Vec<u16> = inner
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.trim_matches(|c: char| !c.is_ascii_digit()).parse::<u16>().ok())
                .collect();
            if nums.len() >= 2 {
                return Ok(NormalizedCoord::clamped(nums[0], nums[1]));
            }
        }
    }
    Err(AgentError::InvalidAction(format!(
        "grounder produced unparseable coordinates: {trimmed}"
    )))
}

/// One JSONL record written to `<record_dir>/trajectory.jsonl` when `--record` is enabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryEntry {
    pub step: usize,
    pub thought: String,
    pub target_desc: String,
    pub action: String,
    pub x: u16,
    pub y: u16,
}

/// Local opt-in JSONL trajectory logger for fine-tuning and replay debugging.
pub struct TrajectoryRecorder {
    path: PathBuf,
}

impl TrajectoryRecorder {
    pub fn new(dir: impl AsRef<Path>) -> AgentResult<Self> {
        fs::create_dir_all(dir.as_ref())?;
        let path = dir.as_ref().join("trajectory.jsonl");
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn record_step(&self, step: usize, schema: &ActionSchema) -> AgentResult<()> {
        let entry = TrajectoryEntry {
            step,
            thought: schema.thought.clone(),
            target_desc: schema.target_desc.clone(),
            action: schema.action.clone(),
            x: schema.x,
            y: schema.y,
        };
        let line = serde_json::to_string(&entry)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(file, "{line}")?;
        file.flush()?;
        Ok(())
    }
}

/// Runtime options for [`DiveSession`].
#[derive(Debug, Clone)]
pub struct DiveSessionConfig {
    pub max_steps: usize,
    pub record_dir: Option<PathBuf>,
}

impl Default for DiveSessionConfig {
    fn default() -> Self {
        Self {
            max_steps: 32,
            record_dir: None,
        }
    }
}

/// Why a [`DiveSession`] run terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStopReason {
    Completed,
    Cancelled,
    MaxStepsReached,
    StuckDetected,
}

/// Alias for [`SessionStopReason`].
pub type StopReason = SessionStopReason;

/// Default visual change ratio threshold below which two consecutive frames are
/// considered unchanged (`0.5%`).
pub const DEFAULT_STUCK_DIFF_THRESHOLD: f32 = 0.005;

/// Default number of consecutive unchanged actions before [`DiveSession`] stops
/// with [`SessionStopReason::StuckDetected`].
pub const DEFAULT_MAX_STUCK_STEPS: usize = 3;

/// Summary returned by [`DiveSession::run_instruction`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionReport {
    pub stop_reason: SessionStopReason,
    pub steps_executed: usize,
    pub history: Vec<ActionSchema>,
    pub trajectory_path: Option<PathBuf>,
}

/// Default pixel size (`512x512`) for the fine-pass sub-window in two-pass crop-to-click.
pub const DEFAULT_CROP_SIZE: u32 = 512;

/// Pixel-space crop rectangle within a captured frame (`frame_w x frame_h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Compute a pixel-space crop window of up to `crop_size x crop_size` centered on
/// `coarse` (`[0, 1000]`) and clamped to `[0, frame_w] x [0, frame_h]`.
pub fn compute_crop_window(
    coarse: NormalizedCoord,
    frame_w: u32,
    frame_h: u32,
    crop_size: u32,
) -> CropRect {
    let width = crop_size.min(frame_w);
    let height = crop_size.min(frame_h);
    if width == 0 || height == 0 {
        return CropRect {
            x: 0,
            y: 0,
            width,
            height,
        };
    }

    let u = (coarse.u.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let v = (coarse.v.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let center_x = (u * frame_w as f64).round() as i64;
    let center_y = (v * frame_h as f64).round() as i64;

    let max_x = (frame_w - width) as i64;
    let max_y = (frame_h - height) as i64;
    let x = (center_x - (width / 2) as i64).clamp(0, max_x) as u32;
    let y = (center_y - (height / 2) as i64).clamp(0, max_y) as u32;

    CropRect {
        x,
        y,
        width,
        height,
    }
}

/// Reproject a fine-pass `[0, 1000]` coordinate located inside `crop` back into
/// global `[0, 1000]` normalized frame coordinates without off-by-one drift.
pub fn reproject_crop_coord(
    fine: NormalizedCoord,
    crop: CropRect,
    frame_w: u32,
    frame_h: u32,
) -> NormalizedCoord {
    if frame_w == 0 || frame_h == 0 {
        return NormalizedCoord::clamped(fine.u, fine.v);
    }

    let fine_u = (fine.u.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let fine_v = (fine.v.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);

    let global_x = crop.x as f64 + fine_u * crop.width as f64;
    let global_y = crop.y as f64 + fine_v * crop.height as f64;

    let max_norm = NORMALIZED_MAX as f64;
    let u = ((global_x / frame_w as f64) * max_norm)
        .round()
        .clamp(0.0, max_norm) as u16;
    let v = ((global_y / frame_h as f64) * max_norm)
        .round()
        .clamp(0.0, max_norm) as u16;

    NormalizedCoord::clamped(u, v)
}

/// Extract a sub-window from `frame` matching `crop`, preserving pixel layout when a full
/// RGBA8 buffer is present and updating the logical `RegionRect` proportionally.
pub fn crop_captured_frame(frame: &CapturedFrame, crop: CropRect) -> CapturedFrame {
    let expected_len = (frame.width as usize)
        .saturating_mul(frame.height as usize)
        .saturating_mul(4);

    let rgba = if expected_len > 0
        && frame.rgba.len() >= expected_len
        && crop.width > 0
        && crop.height > 0
        && crop.x.saturating_add(crop.width) <= frame.width
        && crop.y.saturating_add(crop.height) <= frame.height
    {
        let src_stride = (frame.width as usize) * 4;
        let row_bytes = (crop.width as usize) * 4;
        let x_byte_offset = (crop.x as usize) * 4;
        let mut out = Vec::with_capacity((crop.height as usize) * row_bytes);
        for row in 0..crop.height as usize {
            let src_start = (crop.y as usize + row) * src_stride + x_byte_offset;
            out.extend_from_slice(&frame.rgba[src_start..src_start + row_bytes]);
        }
        out
    } else {
        Vec::new()
    };

    let region = if frame.width > 0 && frame.height > 0 {
        RegionRect {
            x: frame.region.x + (crop.x as f64 / frame.width as f64) * frame.region.width,
            y: frame.region.y + (crop.y as f64 / frame.height as f64) * frame.region.height,
            width: (crop.width as f64 / frame.width as f64) * frame.region.width,
            height: (crop.height as f64 / frame.height as f64) * frame.region.height,
            scale: frame.region.scale,
        }
    } else {
        frame.region
    };

    CapturedFrame {
        width: crop.width,
        height: crop.height,
        rgba,
        region,
        sequence: frame.sequence,
    }
}

/// Convert a full RGBA8 [`CapturedFrame`] into a tightly-packed RGB8 buffer (`Arc<[u8]>`)
/// suitable for zero-copy `ImageInput::RawRgb` vision encoding.
///
/// Returns `None` if the frame dimensions are zero or `frame.rgba` does not contain a full
/// `width * height * 4` RGBA8 payload.
pub fn frame_rgba_to_rgb(frame: &CapturedFrame) -> Option<Arc<[u8]>> {
    let pixel_count = (frame.width as usize).checked_mul(frame.height as usize)?;
    if pixel_count == 0 {
        return None;
    }
    let expected_rgba = pixel_count.checked_mul(4)?;
    if frame.rgba.len() < expected_rgba {
        return None;
    }
    let mut rgb = Vec::with_capacity(pixel_count.checked_mul(3)?);
    for px in frame.rgba[..expected_rgba].chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    Some(Arc::from(rgb))
}

/// Downscale `frame.rgba` into tightly-packed RGB8 (`3 bytes/pixel`) preserving aspect ratio
/// so `out_w <= max_w` and `out_h <= max_h`.
///
/// - If `frame.width <= max_w && frame.height <= max_h`, strips alpha to RGB without resizing
///   (so `512x512` fine crops pass through at native 1:1 resolution).
/// - If `frame` exceeds `max_w x max_h` (e.g. 4K `3840x2160` -> `1280x720`), performs bilinear
///   downscaling into tightly-packed RGB8.
/// - Returns `(0, 0, Vec::new())` if dimensions are zero or `frame.rgba` is truncated.
pub fn downscale_rgba_for_vlm(frame: &CapturedFrame, max_w: u32, max_h: u32) -> (u32, u32, Vec<u8>) {
    if frame.width == 0 || frame.height == 0 || max_w == 0 || max_h == 0 {
        return (0, 0, Vec::new());
    }
    let Some(pixel_count) = (frame.width as usize).checked_mul(frame.height as usize) else {
        return (0, 0, Vec::new());
    };
    let Some(expected_rgba) = pixel_count.checked_mul(4) else {
        return (0, 0, Vec::new());
    };
    if frame.rgba.len() < expected_rgba {
        return (0, 0, Vec::new());
    }

    let rgba = &frame.rgba[..expected_rgba];

    // Fast path: already within bounds — strip alpha without resizing.
    if frame.width <= max_w && frame.height <= max_h {
        let mut rgb = Vec::with_capacity(pixel_count * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        return (frame.width, frame.height, rgb);
    }

    let scale_w = max_w as f64 / frame.width as f64;
    let scale_h = max_h as f64 / frame.height as f64;
    let scale = scale_w.min(scale_h);
    let out_w = ((frame.width as f64 * scale).round() as u32).clamp(1, max_w);
    let out_h = ((frame.height as f64 * scale).round() as u32).clamp(1, max_h);

    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dst_w = out_w as usize;
    let dst_h = out_h as usize;
    let mut rgb = Vec::with_capacity(dst_w * dst_h * 3);

    let x_ratio = src_w as f32 / dst_w as f32;
    let y_ratio = src_h as f32 / dst_h as f32;
    let max_sx = src_w - 1;
    let max_sy = src_h - 1;

    let mut x_map = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx = ((dx as f32 + 0.5) * x_ratio - 0.5).clamp(0.0, max_sx as f32);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(max_sx);
        let wx = ((sx - x0 as f32) * 256.0).round() as u32;
        x_map.push((x0 * 4, x1 * 4, wx));
    }

    let row_stride = src_w * 4;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * y_ratio - 0.5).clamp(0.0, max_sy as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(max_sy);
        let wy = ((sy - y0 as f32) * 256.0).round() as u32;
        let inv_wy = 256 - wy;

        let row0 = &rgba[y0 * row_stride..(y0 + 1) * row_stride];
        let row1 = &rgba[y1 * row_stride..(y1 + 1) * row_stride];

        for &(x0, x1, wx) in &x_map {
            let inv_wx = 256 - wx;
            let w00 = inv_wx * inv_wy;
            let w10 = wx * inv_wy;
            let w01 = inv_wx * wy;
            let w11 = wx * wy;
            for c in 0..3 {
                let v = row0[x0 + c] as u32 * w00
                    + row0[x1 + c] as u32 * w10
                    + row1[x0 + c] as u32 * w01
                    + row1[x1 + c] as u32 * w11;
                rgb.push(((v + 32768) >> 16) as u8);
            }
        }
    }

    (out_w, out_h, rgb)
}

/// Compute the fraction of changed pixels in `[0.0, 1.0]` between two captured RGBA8 frames.
///
/// - Returns `0.0` when both frames have identical RGB pixel content (or both are empty).
/// - Returns `1.0` when frame dimensions or buffer lengths differ.
/// - Otherwise compares pixels in RGBA8 strides (RGB channels) and returns
///   `changed_pixels / total_pixels`.
pub fn frame_diff_ratio(prev: &CapturedFrame, curr: &CapturedFrame) -> f32 {
    if prev.width != curr.width || prev.height != curr.height {
        return 1.0;
    }
    if prev.rgba.len() != curr.rgba.len() {
        return 1.0;
    }
    if prev.rgba.is_empty() {
        return 0.0;
    }

    let total_pixels = prev.rgba.len() / 4;
    if total_pixels == 0 {
        let diff_bytes = prev
            .rgba
            .iter()
            .zip(&curr.rgba)
            .filter(|(a, b)| a != b)
            .count();
        return diff_bytes as f32 / prev.rgba.len() as f32;
    }

    let changed_pixels = prev
        .rgba
        .chunks_exact(4)
        .zip(curr.rgba.chunks_exact(4))
        .filter(|(a, b)| a[0] != b[0] || a[1] != b[1] || a[2] != b[2])
        .count();

    changed_pixels as f32 / total_pixels as f32
}

fn is_click_action(action: &str) -> bool {
    matches!(
        action.trim().to_ascii_lowercase().as_str(),
        "click" | "double_click" | "right_click" | "middle_click"
    )
}

/// Main desktop agent loop connecting `OsAdapter`, `Planner`, `Grounder`,
/// Kill Switch cancellation, and optional local trajectory recording.
pub struct DiveSession {
    os: Arc<dyn OsAdapter>,
    planner: Arc<dyn Planner>,
    grounder: Arc<dyn Grounder>,
    config: DiveSessionConfig,
    two_pass_crop_size: Option<u32>,
    max_stuck_steps: usize,
    stuck_diff_threshold: f32,
    debug: bool,
}

impl DiveSession {
    pub fn new(
        os: Arc<dyn OsAdapter>,
        planner: Arc<dyn Planner>,
        grounder: Arc<dyn Grounder>,
        config: DiveSessionConfig,
    ) -> Self {
        Self {
            os,
            planner,
            grounder,
            config,
            two_pass_crop_size: None,
            max_stuck_steps: DEFAULT_MAX_STUCK_STEPS,
            stuck_diff_threshold: DEFAULT_STUCK_DIFF_THRESHOLD,
            debug: false,
        }
    }

    /// Enable or disable per-step `[DEBUG]` agent reasoning, grounding, and OS action logs.
    pub fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Enable two-pass coarse-to-fine crop-to-click grounding with a `crop_size x crop_size`
    /// sub-window. Passing `0` disables two-pass cropping.
    pub fn with_two_pass_crop(mut self, crop_size: u32) -> Self {
        self.two_pass_crop_size = (crop_size > 0).then_some(crop_size);
        self
    }

    /// Configure an optional two-pass coarse-to-fine crop window size.
    pub fn with_crop_size(mut self, crop_size: Option<u32>) -> Self {
        self.two_pass_crop_size = crop_size.filter(|&s| s > 0);
        self
    }

    /// Configure how many consecutive actions producing `< stuck_diff_threshold` visual change
    /// trigger [`SessionStopReason::StuckDetected`] (default: `3`). Passing `0` disables stuck detection.
    pub fn with_max_stuck_steps(mut self, max_stuck_steps: usize) -> Self {
        self.max_stuck_steps = max_stuck_steps;
        self
    }

    /// Configure the frame-diff ratio threshold below which consecutive frames are considered
    /// visually unchanged (default: `0.005`, i.e. 0.5%).
    pub fn with_stuck_diff_threshold(mut self, threshold: f32) -> Self {
        self.stuck_diff_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Access the underlying [`OsAdapter`] (e.g., for immediate barge-in input flushing).
    pub fn os(&self) -> &Arc<dyn OsAdapter> {
        &self.os
    }

    /// Execute a natural-language desktop instruction until completion, max steps,
    /// or immediate Kill Switch cancellation.
    pub fn run_instruction(&self, instruction: &str) -> AgentResult<SessionReport> {
        self.run_instruction_with_cancel(instruction, CancelFlag::new())
    }

    /// Execute a natural-language desktop instruction until completion, max steps,
    /// Kill Switch cancellation, or external [`CancelFlag`] preemption (e.g., voice barge-in).
    pub fn run_instruction_with_cancel(
        &self,
        instruction: &str,
        cancel: CancelFlag,
    ) -> AgentResult<SessionReport> {
        let recorder = match &self.config.record_dir {
            Some(dir) => Some(TrajectoryRecorder::new(dir)?),
            None => None,
        };
        let trajectory_path = recorder.as_ref().map(|r| r.path().to_path_buf());

        let kill_switch = self.os.kill_switch_flag();
        let mut history = Vec::new();
        let mut prev_frame: Option<CapturedFrame> = None;
        let mut consecutive_stuck_steps: usize = 0;

        for step in 0..self.config.max_steps {
            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                ));
            }

            let frame = self.os.capture_frame()?;
            if self.debug {
                eprintln!(
                    "[DEBUG] [step {step}] capturing frame ({}x{}) ...",
                    frame.width, frame.height
                );
            }

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                ));
            }

            let frame_diff = prev_frame
                .as_ref()
                .map(|prev| frame_diff_ratio(prev, &frame))
                .unwrap_or(1.0);

            if self.max_stuck_steps > 0 && prev_frame.is_some() {
                if frame_diff < self.stuck_diff_threshold {
                    consecutive_stuck_steps += 1;
                    if consecutive_stuck_steps >= self.max_stuck_steps {
                        return Ok(self.finish_report(
                            SessionStopReason::StuckDetected,
                            history,
                            trajectory_path,
                        ));
                    }
                } else {
                    consecutive_stuck_steps = 0;
                }
            }

            let plan = match self.planner.plan(instruction, &frame, &history, &cancel) {
                Ok(plan) => plan,
                Err(AgentError::Cancelled)
                | Err(AgentError::Manager(ManagerError::Cancelled)) => {
                    cancel.cancel();
                    let _ = self.os.flush_pending_input();
                    return Ok(self.finish_report(
                        SessionStopReason::Cancelled,
                        history,
                        trajectory_path,
                    ));
                }
                Err(err) => return Err(err),
            };

            if self.debug {
                eprintln!(
                    "[DEBUG] [step {step}] planner reasoning: thought=\"{}\" target=\"{}\" action={:?}",
                    plan.thought, plan.target_desc, plan.action
                );
            }

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                ));
            }

            if plan.action.trim().eq_ignore_ascii_case("done") {
                return Ok(self.finish_report(
                    SessionStopReason::Completed,
                    history,
                    trajectory_path,
                ));
            }

            let coarse = match self.grounder.ground(&plan, &frame, &cancel) {
                Ok(coord) => coord,
                Err(AgentError::Cancelled)
                | Err(AgentError::Manager(ManagerError::Cancelled)) => {
                    cancel.cancel();
                    let _ = self.os.flush_pending_input();
                    return Ok(self.finish_report(
                        SessionStopReason::Cancelled,
                        history,
                        trajectory_path,
                    ));
                }
                Err(err) => return Err(err),
            };

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                ));
            }

            let coord = if let Some(crop_size) = self.two_pass_crop_size
                && is_click_action(&plan.action)
                && frame.width > 0
                && frame.height > 0
            {
                let crop = compute_crop_window(coarse, frame.width, frame.height, crop_size);
                let cropped_frame = crop_captured_frame(&frame, crop);
                let fine = match self.grounder.ground(&plan, &cropped_frame, &cancel) {
                    Ok(fine) => fine,
                    Err(AgentError::Cancelled)
                    | Err(AgentError::Manager(ManagerError::Cancelled)) => {
                        cancel.cancel();
                        let _ = self.os.flush_pending_input();
                        return Ok(self.finish_report(
                            SessionStopReason::Cancelled,
                            history,
                            trajectory_path,
                        ));
                    }
                    Err(err) => return Err(err),
                };

                if self.check_cancelled(&kill_switch, &cancel) {
                    return Ok(self.finish_report(
                        SessionStopReason::Cancelled,
                        history,
                        trajectory_path,
                    ));
                }

                reproject_crop_coord(fine, crop, frame.width, frame.height)
            } else {
                coarse
            };

            if self.debug {
                eprintln!(
                    "[DEBUG] [step {step}] grounder result: ({}, {}) | frame_diff={frame_diff:.4} | stuck_count={consecutive_stuck_steps}",
                    coord.u, coord.v
                );
            }

            let schema = ActionSchema {
                thought: plan.thought,
                target_desc: plan.target_desc,
                action: plan.action,
                x: coord.u,
                y: coord.v,
                text: plan.text,
            };
            let ui_action = schema.to_ui_action()?;

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                ));
            }

            if let Some(action) = ui_action {
                if self.debug {
                    eprintln!("[DEBUG] [step {step}] executing OS action: {action:?}");
                }
                self.os.inject_action(&action)?;
            }

            if let Some(rec) = &recorder {
                rec.record_step(step, &schema)?;
            }

            history.push(schema);
            prev_frame = Some(frame);
        }

        Ok(self.finish_report(
            SessionStopReason::MaxStepsReached,
            history,
            trajectory_path,
        ))
    }

    fn finish_report(
        &self,
        stop_reason: SessionStopReason,
        history: Vec<ActionSchema>,
        trajectory_path: Option<PathBuf>,
    ) -> SessionReport {
        let steps_executed = history.len();
        if self.debug {
            eprintln!("[DEBUG] session stopped: {stop_reason:?} after {steps_executed} steps");
        }
        SessionReport {
            stop_reason,
            steps_executed,
            history,
            trajectory_path,
        }
    }

    fn check_cancelled(&self, kill_switch: &KillSwitchFlag, cancel: &CancelFlag) -> bool {
        if kill_switch.is_cancelled() || cancel.is_cancelled() {
            cancel.cancel();
            let _ = self.os.flush_pending_input();
            return true;
        }
        false
    }
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(inner) = rest.trim_start().strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}
