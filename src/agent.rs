use crate::os::{
    CapturedFrame, DesktopStateSnapshot, KillSwitchFlag, MouseButton, NORMALIZED_MAX,
    NormalizedCoord, OsAdapter, OsError, RegionRect, UiAction,
};
use crate::strategy::{
    TargetAppStatus, TaskIntent, build_strategy_plan, is_goal_satisfied_by_state,
    is_safe_to_send_window_close_shortcut,
};
use palito::chat::Message;
use palito::grammar::JsonSchema;
use palito::manager::client::ImageInput;
use palito::manager::manifest::KvSpec;
use palito::manager::{
    CancelFlag, LlmClient, LlmRequest, ManagerError, ModelKind, ModelManager, Priority,
    ResolvedManifest, RoleId, Target,
};
use palito::sampling::Sampling;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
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
    "annotate",
    "clear_overlay",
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
            "key_press" => {
                let raw_key = self
                    .text
                    .clone()
                    .unwrap_or_else(|| self.target_desc.clone());
                let trimmed_key = raw_key.trim();
                if trimmed_key.len() > 1 && trimmed_key.contains('+') {
                    let parts: Vec<String> = trimmed_key
                        .split('+')
                        .map(|p| p.trim().to_string())
                        .collect();
                    if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) {
                        return Ok(Some(UiAction::KeyCombo { keys: parts }));
                    }
                }
                Ok(Some(UiAction::KeyPress { key: raw_key }))
            }
            "wait" => Ok(Some(UiAction::Wait { millis: 250 })),
            "annotate" => Ok(Some(UiAction::Annotate {
                coord,
                label: self
                    .text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| Some(self.target_desc.clone())),
            })),
            "clear_overlay" => Ok(Some(UiAction::ClearOverlay)),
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

    fn plan_with_state(
        &self,
        instruction: &str,
        frame: &CapturedFrame,
        history: &[ActionSchema],
        desktop_state: Option<&DesktopStateSnapshot>,
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        let _ = desktop_state;
        self.plan(instruction, frame, history, cancel)
    }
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
    custom_instructions: Option<String>,
    debug: bool,
}

impl UnifiedSingleModelAgent {
    pub fn new(manager: Arc<ModelManager>) -> Self {
        Self {
            manager,
            planner_target: Target::Role(RoleId::from("planner")),
            grounder_target: Target::Role(RoleId::from("grounder")),
            custom_instructions: None,
            debug: false,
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
            custom_instructions: None,
            debug: false,
        }
    }

    pub fn with_custom_instructions(mut self, custom_instructions: Option<String>) -> Self {
        self.custom_instructions = custom_instructions.filter(|s| !s.trim().is_empty());
        self
    }

    pub fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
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

/// Default maximum width (`1344 = 48 * 28`, 16:9 aligned to Qwen2.5-VL's 28px merge grid) for Grounder VLM image inputs.
pub const DEFAULT_VLM_MAX_WIDTH: u32 = 1344;

/// Default maximum height (`756 = 27 * 28`, 16:9 aligned to Qwen2.5-VL's 28px merge grid) for Grounder VLM image inputs.
pub const DEFAULT_VLM_MAX_HEIGHT: u32 = 756;

/// Default maximum width (`1024 = 32 * 32`, 16:9 aligned to Qwen3-VL's 32px merge grid) for Planner VLM image inputs.
pub const DEFAULT_PLANNER_MAX_WIDTH: u32 = 1024;

/// Default maximum height (`576 = 18 * 32`, 16:9 aligned to Qwen3-VL's 32px merge grid) for Planner VLM image inputs.
pub const DEFAULT_PLANNER_MAX_HEIGHT: u32 = 576;

/// Default KV context window (`4096` tokens) applied to single-turn Planner/Grounder VLM/LLM
/// specs when `palito.toml` omits `context_tokens`, preventing a first 128K/256K model from
/// reserving all GPU VRAM and pushing the second VLM onto CPU fallback.
pub const DEFAULT_DIVE_VLM_CONTEXT_TOKENS: u32 = 4096;

/// Ensure every `ModelKind::Llm` / `ModelKind::Vlm` in `resolved` has a bounded default
/// `context_tokens` (`4096`) unless explicitly configured in the user's manifest.
pub fn apply_default_dive_kv_caps(resolved: &mut ResolvedManifest) {
    for spec in resolved.models.values_mut() {
        if matches!(spec.kind, ModelKind::Llm | ModelKind::Vlm) {
            let kv = spec.kv.get_or_insert_with(KvSpec::default);
            if kv.context_tokens.is_none() {
                kv.context_tokens = Some(DEFAULT_DIVE_VLM_CONTEXT_TOKENS);
            }
        }
    }
}

/// Round `(width, height)` to the nearest multiple of `28` (minimum `28`), matching
/// Qwen2.5-VL / UI-TARS `smart_resize` (`factor = 28`) so pixel-space coordinate scaling
/// has zero drift even on non-28-aligned crops (e.g. `512x512 -> 504x504`, `1344x756 -> 1344x756`).
pub fn align_dims_to_qwen_vl_grid(width: u32, height: u32) -> (u32, u32) {
    let align = |v: u32| (v.saturating_add(14) / 28).max(1) * 28;
    (align(width), align(height))
}

fn should_focus_target_before_type(plan: &PlanStep, history: &[ActionSchema]) -> bool {
    if !plan.action.trim().eq_ignore_ascii_case("type_text") {
        return false;
    }
    let target = plan.target_desc.trim();
    if target.is_empty() || target.eq_ignore_ascii_case("none") {
        return false;
    }
    if let Some(text) = plan.text.as_deref().map(str::trim)
        && (text.is_empty() || text.eq_ignore_ascii_case(target))
    {
        return false;
    }
    for prev in history.iter().rev() {
        let act = prev.action.trim().to_ascii_lowercase();
        if act == "click" || act == "double_click" {
            return false;
        }
        if act == "key_press" {
            let key = prev
                .text
                .as_deref()
                .unwrap_or(&prev.target_desc)
                .trim()
                .to_ascii_lowercase();
            if key == "ctrl+l" || key == "control+l" {
                return false;
            }
            let is_in_field_edit_chord = matches!(
                key.as_str(),
                "ctrl+a"
                    | "control+a"
                    | "ctrl+c"
                    | "control+c"
                    | "ctrl+v"
                    | "control+v"
                    | "ctrl+x"
                    | "control+x"
                    | "ctrl+z"
                    | "control+z"
            );
            if is_in_field_edit_chord {
                continue;
            }
            if key == "enter" || key == "return" || key.contains('+') {
                return true;
            }
        }
    }
    true
}

/// Build the deterministic (`temperature = 0.0`) planner [`LlmRequest`] for a frame and action history.
pub fn build_planner_request(
    instruction: &str,
    frame: &CapturedFrame,
    history: &[ActionSchema],
    vision_capable: bool,
) -> AgentResult<LlmRequest> {
    build_planner_request_with_options(instruction, frame, history, vision_capable, None)
}

#[derive(Serialize)]
struct PlannerHistoryEntry<'a> {
    step: usize,
    thought: &'a str,
    action: &'a str,
    target_desc: &'a str,
    x: u16,
    y: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
}

fn is_close_instruction(instruction: &str) -> bool {
    instruction
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| {
            w.eq_ignore_ascii_case("close")
                || w.eq_ignore_ascii_case("quit")
                || w.eq_ignore_ascii_case("exit")
        })
}

/// Build the deterministic (`temperature = 0.0`) planner [`LlmRequest`] with optional persistent
/// `custom_instructions`.
pub fn build_planner_request_with_options(
    instruction: &str,
    frame: &CapturedFrame,
    history: &[ActionSchema],
    vision_capable: bool,
    custom_instructions: Option<&str>,
) -> AgentResult<LlmRequest> {
    build_planner_request_with_state(
        instruction,
        frame,
        history,
        vision_capable,
        custom_instructions,
        None,
    )
}

/// Build the deterministic (`temperature = 0.0`) planner [`LlmRequest`] with optional persistent
/// `custom_instructions` and live [`DesktopStateSnapshot`] state + strategy guidance.
pub fn build_planner_request_with_state(
    instruction: &str,
    frame: &CapturedFrame,
    history: &[ActionSchema],
    vision_capable: bool,
    custom_instructions: Option<&str>,
    desktop_state: Option<&DesktopStateSnapshot>,
) -> AgentResult<LlmRequest> {
    let history_entries: Vec<PlannerHistoryEntry<'_>> = history
        .iter()
        .enumerate()
        .map(|(step, item)| {
            let thought = if is_click_action(&item.action) && is_launcher_or_dock_target(&item.target_desc) {
                "Clicked taskbar/dock icon to launch application — do not click this dock icon again"
            } else {
                item.thought.as_str()
            };
            PlannerHistoryEntry {
                step,
                thought,
                action: &item.action,
                target_desc: &item.target_desc,
                x: item.x,
                y: item.y,
                text: item.text.as_deref(),
            }
        })
        .collect();
    let history_json = serde_json::to_string(&history_entries)?;
    let custom_block = custom_instructions
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|ci| format!("Custom instructions (always obey): {ci}\n"))
        .unwrap_or_default();
    let strategy = desktop_state.map(|snap| build_strategy_plan(instruction, Some(snap)));
    let desktop_state_block = match (desktop_state, strategy.as_ref()) {
        (Some(snap), Some(strat)) => {
            if strat.planner_guidance.is_empty() {
                format!("Desktop state: {}\n", snap.format_for_planner())
            } else {
                format!(
                    "Desktop state: {}\n{}\n",
                    snap.format_for_planner(),
                    strat.planner_guidance
                )
            }
        }
        _ => String::new(),
    };
    let rule_1 = if is_close_instruction(instruction) {
        if history.is_empty() {
            "1. Inspect the current screenshot FIRST: for this close/quit instruction, NEVER respond with action=\"done\" while any application window or tab is still visible on screen (even if its window title is small or phonetically transcribed) — click the visible window's top-right \"X\" close button (or use action=\"key_press\" with text=\"Alt+F4\" when that window is focused, or text=\"Ctrl+W\" to close a browser tab)."
        } else {
            "1. Inspect the current screenshot FIRST: for this close/quit instruction, if the target application window or tab is ALREADY closed and no longer visible on screen, respond immediately with action=\"done\"; otherwise NEVER respond with action=\"done\" while it is still visible on screen — click its top-right \"X\" close button (or use action=\"key_press\" with text=\"Alt+F4\" when that window is focused, or text=\"Ctrl+W\" to close a browser tab)."
        }
    } else {
        "1. Inspect the current screenshot FIRST: if the requested application window, website, new tab, or UI state is ALREADY open and visible on screen (or the instruction is already complete), respond immediately with action=\"done\"."
    };
    let allow_minimized_dock_restore = strategy.as_ref().is_some_and(|strat| {
        matches!(strat.intent, TaskIntent::CloseApp { .. })
            && strat.target_status == Some(TargetAppStatus::MinimizedOrOffScreen)
    });
    let rule_2 = if allow_minimized_dock_restore {
        "2. NEVER click a taskbar/dock application icon if that application's window is already open on screen, or if Previous steps already clicked that taskbar/dock icon — EXCEPTION: when the target app to close is currently MINIMIZED or off-screen, clicking its taskbar/dock icon ONCE to restore and focus it is explicitly allowed."
    } else {
        "2. NEVER click a taskbar/dock application icon if that application's window is already open on screen, or if Previous steps already clicked that taskbar/dock icon, because clicking an open app's taskbar icon minimizes and hides its window."
    };
    let prompt = format!(
        "You are a desktop automation planner.\n\
         Instruction: {instruction}\n\
         {custom_block}\
         Screen frame: {}x{} (sequence {}).\n\
         {desktop_state_block}\
         Previous steps: {history_json}\n\
         Rules:\n\
         {rule_1}\n\
         {rule_2}\n\
         3. action=\"type_text\" does NOT click target_desc — before typing into an unfocused address bar, search box, or text field, execute action=\"click\" on that input field first, then action=\"type_text\" with ONLY the literal characters or URL in \"text\" (e.g. \"wikipedia.org\"), then action=\"key_press\" with text=\"Enter\" to submit.\n\
         4. To open a new browser tab, use action=\"key_press\" with text=\"Ctrl+T\" or action=\"click\" on the \"+\" New Tab button in the tab bar — never click the address bar or type a URL when asked only to open a new tab; once the New Tab page is visible, respond with action=\"done\". Keep \"thought\" concise (under 20 words).\n\
         5. When asked to show, point out, highlight, or locate a UI element WITHOUT clicking it, use action=\"annotate\" with target_desc set to that element (and optional note in \"text\"); if Previous steps ALREADY executed action=\"annotate\" for this request, respond immediately with action=\"done\". When asked to clear or remove screen annotations/drawings, use action=\"clear_overlay\", and once Previous steps contains action=\"clear_overlay\", respond immediately with action=\"done\".\n\
         Respond with a JSON object containing keys: thought, target_desc, action (one of {:?}), and optional text.",
        frame.width, frame.height, frame.sequence, SUPPORTED_ACTIONS
    );

    let (request, _) = maybe_attach_frame_image_with_max_dims(
        LlmRequest::from_prompt(prompt)
            .with_priority(Priority::Interactive)
            .with_sampling(Sampling::GREEDY)
            .with_max_tokens(192)
            .with_json_schema(plan_step_json_schema()),
        vision_capable,
        frame,
        DEFAULT_PLANNER_MAX_WIDTH,
        DEFAULT_PLANNER_MAX_HEIGHT,
    );
    Ok(request)
}

/// Build the deterministic (`temperature = 0.0`) grounder [`LlmRequest`] and optional
/// Qwen2.5-VL `smart_resize`-aligned pixel dimensions (`Some((w, h))` for UI-TARS pixel-space scaling).
pub fn build_grounder_request(
    plan: &PlanStep,
    frame: &CapturedFrame,
    is_uitars: bool,
    vision_capable: bool,
) -> (LlmRequest, Option<(u32, u32)>) {
    let (prompt, use_json_schema) = if is_uitars {
        (
            format!(
                "You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.\n\n\
                 ## Output Format\n\
                 Thought: ...\n\
                 Action: ...\n\n\
                 ## Action Space\n\
                 click(start_box='(x1,y1)')\n\n\
                 ## User Instruction\n\
                 {}",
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

    let mut req = LlmRequest::from_prompt(prompt)
        .with_priority(Priority::Interactive)
        .with_sampling(Sampling::GREEDY)
        .with_max_tokens(256);
    if use_json_schema {
        req = req.with_json_schema(coord_json_schema());
    }
    let (request, attached_dims) = maybe_attach_frame_image(req, vision_capable, frame);
    let pixel_dims = if is_uitars {
        attached_dims.map(|(w, h)| align_dims_to_qwen_vl_grid(w, h))
    } else {
        None
    };
    (request, pixel_dims)
}

fn maybe_attach_frame_image(
    request: LlmRequest,
    vision_capable: bool,
    frame: &CapturedFrame,
) -> (LlmRequest, Option<(u32, u32)>) {
    maybe_attach_frame_image_with_max_dims(
        request,
        vision_capable,
        frame,
        DEFAULT_VLM_MAX_WIDTH,
        DEFAULT_VLM_MAX_HEIGHT,
    )
}

fn maybe_attach_frame_image_with_max_dims(
    mut request: LlmRequest,
    vision_capable: bool,
    frame: &CapturedFrame,
    max_width: u32,
    max_height: u32,
) -> (LlmRequest, Option<(u32, u32)>) {
    if vision_capable {
        let (width, height, data) = downscale_rgba_for_vlm(frame, max_width, max_height);
        if width > 0 && height > 0 && !data.is_empty() {
            request = request.with_image(ImageInput::RawRgb {
                width,
                height,
                data: Arc::from(data),
            });
            return (request, Some((width, height)));
        }
    }
    (request, None)
}

fn generate_chat_or_prompt(
    client: &LlmClient,
    mut request: LlmRequest,
    cancel: &CancelFlag,
) -> AgentResult<String> {
    if request.messages.is_empty() && !request.prompt.is_empty() {
        request.messages = vec![Message::user(request.prompt.clone())];
    }
    let fallback_req = {
        let mut r = request.clone();
        r.messages.clear();
        r
    };

    let run_once = |req: LlmRequest| -> Result<String, ManagerError> {
        let stream = client.generate_stream(req, cancel.clone())?;
        let (text, _finish) = stream.collect_text()?;
        Ok(text)
    };

    match run_once(request) {
        Ok(text) => Ok(text),
        Err(ManagerError::Core(ref err)) if err.to_string().contains("no chat template") => {
            run_once(fallback_req).map_err(|e| match e {
                ManagerError::Cancelled => AgentError::Cancelled,
                other => AgentError::Manager(other),
            })
        }
        Err(ManagerError::Cancelled) => Err(AgentError::Cancelled),
        Err(other) => Err(AgentError::Manager(other)),
    }
}

impl Planner for UnifiedSingleModelAgent {
    fn plan(
        &self,
        instruction: &str,
        frame: &CapturedFrame,
        history: &[ActionSchema],
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        self.plan_with_state(instruction, frame, history, None, cancel)
    }

    fn plan_with_state(
        &self,
        instruction: &str,
        frame: &CapturedFrame,
        history: &[ActionSchema],
        desktop_state: Option<&DesktopStateSnapshot>,
        cancel: &CancelFlag,
    ) -> AgentResult<PlanStep> {
        if cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }

        let client = self.manager.llm(self.planner_target.clone())?;
        let request = build_planner_request_with_state(
            instruction,
            frame,
            history,
            client.capabilities().vision,
            self.custom_instructions.as_deref(),
            desktop_state,
        )?;

        let text = generate_chat_or_prompt(&client, request, cancel)?;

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
        let model_id_lower = client.model_id().as_str().to_ascii_lowercase();
        let is_uitars = model_id_lower.contains("uitars") || model_id_lower.contains("ui-tars");

        let (request, pixel_dims) =
            build_grounder_request(plan, frame, is_uitars, client.capabilities().vision);

        let t_ground = Instant::now();
        let text = generate_chat_or_prompt(&client, request, cancel)?;
        if self.debug {
            eprintln!(
                "[{}] [DEBUG] grounder raw output ({:.2}ms, model={}, pixel_dims={:?}): {:?}",
                crate::log_ts(),
                t_ground.elapsed().as_secs_f64() * 1000.0,
                client.model_id(),
                pixel_dims,
                text.trim()
            );
        }

        parse_grounded_coord_scaled(&text, pixel_dims)
    }
}

/// Parses either JSON `{"x": u, "y": v}` or native UI-TARS `<point>x y</point>` / `start_box='(x,y)'` / `(x, y)` coordinates.
pub fn parse_grounded_coord(raw: &str) -> AgentResult<NormalizedCoord> {
    parse_grounded_coord_scaled(raw, None)
}

/// Parses grounded coordinates and optionally scales pixel-space coordinates `(x_px, y_px)`
/// from `(img_w, img_h)` (used by Qwen2.5-VL / UI-TARS-1.5) into normalized `[0, 1000]` coordinates.
pub fn parse_grounded_coord_scaled(
    raw: &str,
    pixel_image_dims: Option<(u32, u32)>,
) -> AgentResult<NormalizedCoord> {
    let trimmed = strip_code_fences(raw);
    let scale_pair = |x: f64, y: f64| -> NormalizedCoord {
        if let Some((img_w, img_h)) = pixel_image_dims
            && img_w > 0
            && img_h > 0
        {
            let max_norm = NORMALIZED_MAX as f64;
            let u = ((x / img_w as f64) * max_norm).round().clamp(0.0, max_norm) as u16;
            let v = ((y / img_h as f64) * max_norm).round().clamp(0.0, max_norm) as u16;
            NormalizedCoord::clamped(u, v)
        } else {
            NormalizedCoord::clamped(x.round().clamp(0.0, 1000.0) as u16, y.round().clamp(0.0, 1000.0) as u16)
        }
    };

    if let Ok(point) = serde_json::from_str::<GroundedPoint>(trimmed) {
        if pixel_image_dims.is_some() {
            return Ok(scale_pair(point.x as f64, point.y as f64));
        }
        return NormalizedCoord::new(point.x, point.y)
            .map_err(|e| AgentError::InvalidAction(e.to_string()));
    }

    // 1. Parse `<point>x y</point>` or `<box>x1 y1 x2 y2</box>` XML tags (UI-TARS-1.5 native format).
    for (open_tag, close_tag) in [("<point>", "</point>"), ("<box>", "</box>")] {
        if let Some(start) = trimmed.find(open_tag) {
            let after = &trimmed[start + open_tag.len()..];
            if let Some(end) = after.find(close_tag) {
                let nums: Vec<f64> = after[..end]
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
                if nums.len() >= 4 {
                    return Ok(scale_pair(
                        0.5 * (nums[0] + nums[2]),
                        0.5 * (nums[1] + nums[3]),
                    ));
                } else if nums.len() >= 2 {
                    return Ok(scale_pair(nums[0], nums[1]));
                }
            }
        }
    }

    // 2. Parse `start_box='(x,y)'`, `point='(x,y)'`, or `(x, y)` coordinate tuple.
    let search = trimmed
        .find("start_box")
        .or_else(|| trimmed.find("point="))
        .map(|idx| &trimmed[idx..])
        .unwrap_or(trimmed);
    if let Some(open) = search.find('(') {
        let rest = &search[open + 1..];
        if let Some(close) = rest.find(')') {
            let inner = &rest[..close];
            let nums: Vec<f64> = inner
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| {
                    s.trim_matches(|c: char| !c.is_ascii_digit() && c != '.')
                        .parse::<f64>()
                        .ok()
                })
                .collect();
            if nums.len() >= 4 {
                return Ok(scale_pair(
                    0.5 * (nums[0] + nums[2]),
                    0.5 * (nums[1] + nums[3]),
                ));
            } else if nums.len() >= 2 {
                if pixel_image_dims.is_none() {
                    return Ok(NormalizedCoord::clamped(
                        nums[0].round().clamp(0.0, 65535.0) as u16,
                        nums[1].round().clamp(0.0, 65535.0) as u16,
                    ));
                }
                return Ok(scale_pair(nums[0], nums[1]));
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
    SafeguardPaused,
}

/// Configurable post-action execution pacing speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ActionSpeed {
    Deliberate,
    Balanced,
    Fast,
}

impl ActionSpeed {
    pub fn settle_duration(self) -> std::time::Duration {
        match self {
            Self::Deliberate => std::time::Duration::from_millis(400),
            Self::Balanced => std::time::Duration::from_millis(150),
            Self::Fast => std::time::Duration::from_millis(40),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deliberate => "deliberate",
            Self::Balanced => "balanced",
            Self::Fast => "fast",
        }
    }
}

/// Alias for [`SessionStopReason`].
pub type StopReason = SessionStopReason;

/// Default visual change ratio threshold below which two consecutive frames are
/// considered unchanged (`0.01%`, so 4K text-input typing changes of `~0.03%` count as progress
/// while truly unchanged `0.00%` frames trigger stuck detection).
pub const DEFAULT_STUCK_DIFF_THRESHOLD: f32 = 0.0001;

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

/// Returns `true` when `action` requires `Grounder` screen coordinates (`click`, `double_click`,
/// `right_click`, `middle_click`, `move`, `scroll`, `annotate`), and `false` for keyboard/timing/overlay-clear
/// actions (`type_text`, `key_press`, `wait`, `clear_overlay`, `done`).
pub fn is_pointer_action(action: &str) -> bool {
    is_click_action(action)
        || matches!(
            action.trim().to_ascii_lowercase().as_str(),
            "move" | "scroll" | "annotate"
        )
}

/// Detects unconfirmed permanent deletion / destructive actions on `click`, `double_click`, or
/// submit `key_press` (`Enter`/`Return`) steps so [`DiveSession`] can annotate the target and
/// pause for human review without blocking intermediate navigation or non-submit keypresses.
pub fn is_sensitive_destructive_step(instruction: &str, plan: &PlanStep) -> Option<&'static str> {
    let action = plan.action.trim().to_ascii_lowercase();
    if !matches!(action.as_str(), "click" | "double_click" | "key_press") {
        return None;
    }
    let instr_lower = instruction.to_ascii_lowercase();
    if instr_lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == "confirm" || w == "confirmed")
    {
        return None;
    }

    let haystack = if action == "key_press" {
        let key = plan
            .text
            .as_deref()
            .unwrap_or(&plan.target_desc)
            .trim()
            .to_ascii_lowercase();
        if !matches!(key.as_str(), "enter" | "return" | "kp_enter") {
            return None;
        }
        format!("{} {}", plan.target_desc.to_ascii_lowercase(), instr_lower)
    } else {
        let target = plan.target_desc.trim();
        if !target.is_empty() && !target.eq_ignore_ascii_case("none") {
            target.to_ascii_lowercase()
        } else {
            instr_lower
        }
    };

    const SENSITIVE_PHRASES: &[&str] = &[
        "delete account",
        "permanently delete",
        "delete permanently",
        "erase disk",
        "erase all",
        "format disk",
        "wire transfer",
    ];
    SENSITIVE_PHRASES
        .iter()
        .copied()
        .find(|&phrase| haystack.contains(phrase))
}

/// Returns `true` when the user instruction asks only to show/point/highlight a UI element
/// without clicking it (Visual Guide Mode).
pub fn is_visual_guide_only_instruction(instruction: &str) -> bool {
    if is_clear_overlay_instruction(instruction) {
        return false;
    }
    let lower = instruction.trim().to_ascii_lowercase();
    lower.contains("without clicking")
        || lower.contains("don't click")
        || lower.contains("do not click")
        || lower.starts_with("show me where ")
        || lower.starts_with("point to ")
        || lower.starts_with("highlight where ")
}

/// Returns `true` when the user instruction asks to clear, remove, or hide screen
/// annotations, overlays, or drawings.
pub fn is_clear_overlay_instruction(instruction: &str) -> bool {
    let lower = instruction.trim().to_ascii_lowercase();
    let has_verb = lower.contains("clear") || lower.contains("remove") || lower.contains("hide");
    let has_noun = lower.contains("annotation")
        || lower.contains("annotations")
        || lower.contains("overlay")
        || lower.contains("drawing")
        || lower.contains("drawings");
    has_verb && has_noun
}

fn is_single_clause_instruction(instruction: &str) -> bool {
    let lower = instruction.trim().to_ascii_lowercase();
    !lower.contains(" and ") && !lower.contains(" then ")
}

fn is_launcher_or_dock_target(target_desc: &str) -> bool {
    let lower = target_desc.trim().to_ascii_lowercase();
    lower.contains("dock")
        || lower.contains("taskbar")
        || lower.contains("application icon")
        || lower.contains("app icon")
        || lower.contains("launcher")
}

fn is_pure_open_app_instruction(instruction: &str) -> bool {
    if !is_single_clause_instruction(instruction)
        || is_close_instruction(instruction)
        || is_visual_guide_only_instruction(instruction)
        || is_clear_overlay_instruction(instruction)
    {
        return false;
    }
    let lower = instruction.trim().to_ascii_lowercase();
    let starts_open = lower.starts_with("open ")
        || lower.starts_with("launch ")
        || lower.starts_with("start ");
    if !starts_open {
        return false;
    }
    let has_non_app_target = [
        "http",
        "www.",
        ".com",
        ".org",
        ".net",
        ".io",
        "new tab",
        " tab",
        "settings",
        "page",
        "menu",
        "file",
        "folder",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    !has_non_app_target
}

fn is_close_window_instruction(instruction: &str) -> bool {
    if !is_close_instruction(instruction)
        || is_visual_guide_only_instruction(instruction)
        || is_clear_overlay_instruction(instruction)
    {
        return false;
    }
    let lower = instruction.trim().to_ascii_lowercase();
    ![
        " tab",
        "tabs",
        "popup",
        "menu",
        "sidebar",
        "notification",
        "banner",
        "screen",
        "overview",
        "launcher",
        "grid",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn is_pure_close_app_instruction(instruction: &str) -> bool {
    is_single_clause_instruction(instruction) && is_close_window_instruction(instruction)
}

fn is_ctrl_q_shortcut(key_spec: &str) -> bool {
    let tokens: Vec<String> = key_spec
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect();
    tokens.len() == 2
        && matches!(
            tokens[0].as_str(),
            "ctrl"
                | "control"
                | "ctrl_l"
                | "control_l"
                | "lctrl"
                | "ctrl_r"
                | "control_r"
                | "rctrl"
        )
        && tokens[1] == "q"
}

fn is_alt_f4_shortcut(key_spec: &str) -> bool {
    let tokens: Vec<String> = key_spec
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect();
    tokens.len() == 2
        && matches!(
            tokens[0].as_str(),
            "alt" | "alt_l" | "lalt" | "alt_r" | "ralt"
        )
        && tokens[1] == "f4"
}

fn is_window_close_shortcut_plan(plan: &PlanStep) -> bool {
    if !plan.action.trim().eq_ignore_ascii_case("key_press") {
        return false;
    }
    let key = plan.text.as_deref().unwrap_or(&plan.target_desc);
    is_alt_f4_shortcut(key) || is_ctrl_q_shortcut(key)
}

fn is_contextual_followup_instruction(instruction: &str) -> bool {
    let lower = instruction.trim().to_ascii_lowercase();
    let has_backref_word = lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| matches!(w, "last" | "previous" | "prior"));
    if has_backref_word {
        return true;
    }
    [
        "close it",
        "quit it",
        "exit it",
        "reopen it",
        "minimize it",
        "this window",
        "this app",
        "this program",
        "that window",
        "that app",
        "that program",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
}

/// Main desktop agent loop connecting `OsAdapter`, `Planner`, `Grounder`,
/// Kill Switch cancellation, and optional local trajectory recording.
pub struct DiveSession {
    os: Arc<dyn OsAdapter>,
    planner: Arc<dyn Planner>,
    grounder: Arc<dyn Grounder>,
    vjepa_refiner: Option<(Arc<dyn Grounder>, u32, u16)>,
    config: DiveSessionConfig,
    two_pass_crop_size: Option<u32>,
    max_stuck_steps: usize,
    stuck_diff_threshold: f32,
    post_action_settle: std::time::Duration,
    debug: bool,
    last_completed_instruction: Mutex<Option<String>>,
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
            vjepa_refiner: None,
            config,
            two_pass_crop_size: None,
            max_stuck_steps: DEFAULT_MAX_STUCK_STEPS,
            stuck_diff_threshold: DEFAULT_STUCK_DIFF_THRESHOLD,
            post_action_settle: std::time::Duration::ZERO,
            debug: false,
            last_completed_instruction: Mutex::new(None),
        }
    }

    /// Configure a cancellation-aware post-action settle delay allowing browser/OS animations
    /// and page navigations to paint before the next `capture_frame()` call.
    pub fn with_post_action_settle(mut self, settle: std::time::Duration) -> Self {
        self.post_action_settle = settle;
        self
    }

    /// Enable or disable per-step `[DEBUG]` agent reasoning, grounding, and OS action logs.
    pub fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Attach a sub-millisecond V-JEPA 2 Decision Head local refiner over a `crop_size x crop_size`
    /// native-pixel window around the VLM's coarse target, bounded to `±max_delta` normalized units.
    pub fn with_vjepa_refiner(
        mut self,
        refiner: Arc<dyn Grounder>,
        crop_size: u32,
        max_delta: u16,
    ) -> Self {
        if crop_size > 0 {
            self.vjepa_refiner = Some((refiner, crop_size, max_delta));
        }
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
        let planner_instruction = if is_contextual_followup_instruction(instruction) {
            let prev = self
                .last_completed_instruction
                .lock()
                .expect("last_completed_instruction lock poisoned")
                .clone();
            match prev {
                Some(prev_instr) => {
                    format!("{instruction} (Previous completed instruction: \"{prev_instr}\")")
                }
                None => instruction.to_string(),
            }
        } else {
            instruction.to_string()
        };

        let report = self.run_instruction_inner(instruction, &planner_instruction, cancel)?;
        if report.stop_reason == SessionStopReason::Completed {
            *self
                .last_completed_instruction
                .lock()
                .expect("last_completed_instruction lock poisoned") = Some(instruction.to_string());
        }
        Ok(report)
    }

    fn run_instruction_inner(
        &self,
        instruction: &str,
        planner_instruction: &str,
        cancel: CancelFlag,
    ) -> AgentResult<SessionReport> {
        let session_start = Instant::now();
        let recorder = match &self.config.record_dir {
            Some(dir) => Some(TrajectoryRecorder::new(dir)?),
            None => None,
        };
        let trajectory_path = recorder.as_ref().map(|r| r.path().to_path_buf());

        let kill_switch = self.os.kill_switch_flag();
        let mut history = Vec::new();
        let mut prev_frame: Option<CapturedFrame> = None;
        let mut prev_prev_frame: Option<CapturedFrame> = None;
        let mut consecutive_stuck_steps: usize = 0;
        let mut oscillation_steps: usize = 0;
        let mut awaiting_dock_window_open = false;
        let mut dock_opened_window = false;
        let mut awaiting_window_close = false;
        let mut window_closed_transition_seen = false;

        for step in 0..self.config.max_steps {
            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            if self.wait_while_human_takeover(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            let desktop_state = self.os.desktop_state();
            let strategy = build_strategy_plan(planner_instruction, desktop_state.as_ref());
            if self.debug
                && let Some(ref snap) = desktop_state
            {
                eprintln!(
                    "[{}] [DEBUG] [step {step}] desktop state: {}",
                    crate::log_ts(),
                    snap.format_for_planner()
                );
            }

            if let Some(ref snap) = desktop_state
                && matches!(
                    strategy.intent,
                    TaskIntent::OpenApp { .. } | TaskIntent::CloseApp { .. }
                )
                && is_goal_satisfied_by_state(&strategy, snap)
            {
                if self.debug {
                    eprintln!(
                        "[{}] [DEBUG] [step {step}] state verified goal satisfied",
                        crate::log_ts()
                    );
                }
                return Ok(self.finish_report(
                    SessionStopReason::Completed,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            if is_single_clause_instruction(instruction)
                && is_visual_guide_only_instruction(instruction)
                && history
                    .iter()
                    .any(|h| h.action.trim().eq_ignore_ascii_case("annotate"))
            {
                return Ok(self.finish_report(
                    SessionStopReason::Completed,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            if is_single_clause_instruction(instruction)
                && is_clear_overlay_instruction(instruction)
                && history
                    .iter()
                    .any(|h| h.action.trim().eq_ignore_ascii_case("clear_overlay"))
            {
                return Ok(self.finish_report(
                    SessionStopReason::Completed,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            let t_cap = Instant::now();
            let frame = self.os.capture_frame()?;
            if self.debug {
                eprintln!(
                    "[{}] [DEBUG] [step {step}] captured frame ({}x{}, seq={}) in {:.2}ms",
                    crate::log_ts(),
                    frame.width,
                    frame.height,
                    frame.sequence,
                    t_cap.elapsed().as_secs_f64() * 1000.0
                );
            }

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            let frame_diff = prev_frame
                .as_ref()
                .map(|prev| frame_diff_ratio(prev, &frame))
                .unwrap_or(1.0);

            if awaiting_dock_window_open && frame_diff >= 0.15 {
                dock_opened_window = true;
                awaiting_dock_window_open = false;
            }
            if desktop_state.is_none() && awaiting_window_close && frame_diff >= 0.25 {
                window_closed_transition_seen = true;
                awaiting_window_close = false;
            }

            if self.max_stuck_steps > 0 && prev_frame.is_some() {
                if frame_diff < self.stuck_diff_threshold {
                    consecutive_stuck_steps += 1;
                    oscillation_steps = 0;
                    if consecutive_stuck_steps >= self.max_stuck_steps {
                        return Ok(self.finish_report(
                            SessionStopReason::StuckDetected,
                            history,
                            trajectory_path,
                            session_start,
                        ));
                    }
                } else {
                    consecutive_stuck_steps = 0;
                    if let Some(prev2) = &prev_prev_frame
                        && history.len() >= 2
                    {
                        let h1 = &history[history.len() - 1];
                        let h2 = &history[history.len() - 2];
                        let same_spot_click = is_click_action(&h1.action)
                            && is_click_action(&h2.action)
                            && h1.x.abs_diff(h2.x) <= 25
                            && h1.y.abs_diff(h2.y) <= 25;
                        if same_spot_click && frame_diff_ratio(prev2, &frame) < 0.02 {
                            oscillation_steps += 1;
                            if oscillation_steps >= 2 {
                                return Ok(self.finish_report(
                                    SessionStopReason::StuckDetected,
                                    history,
                                    trajectory_path,
                                    session_start,
                                ));
                            }
                        } else {
                            oscillation_steps = 0;
                        }
                    } else {
                        oscillation_steps = 0;
                    }
                }
            }

            let t_plan = Instant::now();
            let mut plan = if is_clear_overlay_instruction(instruction)
                && history.is_empty()
                && is_single_clause_instruction(instruction)
            {
                PlanStep {
                    thought: "Clear screen overlay annotations".to_string(),
                    target_desc: "overlay".to_string(),
                    action: "clear_overlay".to_string(),
                    text: None,
                }
            } else {
                match self.planner.plan_with_state(
                    planner_instruction,
                    &frame,
                    &history,
                    desktop_state.as_ref(),
                    &cancel,
                ) {
                    Ok(plan) => plan,
                    Err(AgentError::Cancelled)
                    | Err(AgentError::Manager(ManagerError::Cancelled)) => {
                        cancel.cancel();
                        let _ = self.os.flush_pending_input();
                        return Ok(self.finish_report(
                            SessionStopReason::Cancelled,
                            history,
                            trajectory_path,
                            session_start,
                        ));
                    }
                    Err(err) => return Err(err),
                }
            };
            let plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;

            if is_clear_overlay_instruction(instruction)
                && history.is_empty()
                && plan.action.trim().eq_ignore_ascii_case("done")
            {
                plan.thought = "Clear screen overlay annotations".to_string();
                plan.action = "clear_overlay".to_string();
                plan.text = None;
            }

            let has_annotated = history
                .iter()
                .any(|h| h.action.trim().eq_ignore_ascii_case("annotate"));
            if is_visual_guide_only_instruction(instruction)
                && (is_single_clause_instruction(instruction) || !has_annotated)
                && matches!(
                    plan.action.trim().to_ascii_lowercase().as_str(),
                    "click" | "double_click" | "move"
                )
            {
                plan.action = "annotate".to_string();
                if plan
                    .text
                    .as_deref()
                    .map(str::trim)
                    .is_none_or(str::is_empty)
                {
                    plan.text = Some(plan.target_desc.clone());
                }
            }

            if should_focus_target_before_type(&plan, &history) {
                plan.thought = format!("Focus {:?} before typing ({})", plan.target_desc, plan.thought);
                plan.action = "click".to_string();
                plan.text = None;
            }

            if plan.action.trim().eq_ignore_ascii_case("type_text") {
                let curr_text = plan
                    .text
                    .as_deref()
                    .unwrap_or(&plan.target_desc)
                    .trim()
                    .to_string();
                if !curr_text.is_empty()
                    && let Some(prev) = history.last()
                    && prev.action.trim().eq_ignore_ascii_case("type_text")
                {
                    let prev_text = prev
                        .text
                        .as_deref()
                        .unwrap_or(&prev.target_desc)
                        .trim();
                    if prev_text.eq_ignore_ascii_case(&curr_text) {
                        plan.thought =
                            format!("Submit previously typed {:?} with Enter", curr_text);
                        plan.action = "key_press".to_string();
                        plan.text = Some("Enter".to_string());
                    }
                }
            }

            let mut dismiss_popup_before_close = false;
            if let (Some(snap), TaskIntent::CloseApp { app_query }) =
                (desktop_state.as_ref(), &strategy.intent)
            {
                if !is_safe_to_send_window_close_shortcut(&strategy, Some(snap)) {
                    if plan.action.trim().eq_ignore_ascii_case("done")
                        || is_window_close_shortcut_plan(&plan)
                    {
                        if strategy.target_status == Some(TargetAppStatus::MinimizedOrOffScreen) {
                            plan.thought = format!(
                                "Restore and focus minimized '{app_query}' via taskbar/dock before closing"
                            );
                            plan.target_desc =
                                format!("{app_query} application icon on the taskbar/dock");
                            plan.action = "click".to_string();
                            plan.text = None;
                        } else {
                            plan.thought = format!("Focus '{app_query}' window before closing");
                            plan.target_desc = format!("{app_query} window");
                            plan.action = "click".to_string();
                            plan.text = None;
                        }
                    }
                } else {
                    let tried_ctrl_q = history.iter().any(|h| {
                        h.action.trim().eq_ignore_ascii_case("key_press")
                            && is_ctrl_q_shortcut(h.text.as_deref().unwrap_or(&h.target_desc))
                    });
                    let tried_alt_f4 = history.iter().any(|h| {
                        h.action.trim().eq_ignore_ascii_case("key_press")
                            && is_alt_f4_shortcut(h.text.as_deref().unwrap_or(&h.target_desc))
                    });
                    let prev_was_dock_click = history.last().is_some_and(|h| {
                        is_click_action(&h.action) && is_launcher_or_dock_target(&h.target_desc)
                    });
                    let should_escalate = plan.action.trim().eq_ignore_ascii_case("done")
                        || (!history.is_empty()
                            && (is_click_action(&plan.action)
                                || plan.action.trim().eq_ignore_ascii_case("key_press")));

                    if should_escalate {
                        if !tried_ctrl_q {
                            dismiss_popup_before_close =
                                !history.is_empty() && !prev_was_dock_click && frame_diff >= 0.001;
                            consecutive_stuck_steps = 0;
                            plan.thought =
                                "Escalate window close to Ctrl+Q while target app is active"
                                    .to_string();
                            plan.action = "key_press".to_string();
                            plan.text = Some("Ctrl+Q".to_string());
                        } else if !tried_alt_f4 {
                            dismiss_popup_before_close =
                                !history.is_empty() && !prev_was_dock_click && frame_diff >= 0.001;
                            consecutive_stuck_steps = 0;
                            plan.thought =
                                "Escalate window close to Alt+F4 after Ctrl+Q".to_string();
                            plan.action = "key_press".to_string();
                            plan.text = Some("Alt+F4".to_string());
                        }
                    }
                }
            } else if is_close_window_instruction(instruction) {
                if history.is_empty() && plan.action.trim().eq_ignore_ascii_case("done") {
                    plan.thought =
                        "Attempt Alt+F4 to close active window on step 0".to_string();
                    plan.action = "key_press".to_string();
                    plan.text = Some("Alt+F4".to_string());
                } else if window_closed_transition_seen
                    && is_pure_close_app_instruction(instruction)
                    && (is_click_action(&plan.action)
                        || plan.action.trim().eq_ignore_ascii_case("key_press"))
                {
                    if self.debug {
                        eprintln!(
                            "[{}] [DEBUG] [step {step}] close-window guard: target window already closed (diff >= 25%); completing instruction",
                            crate::log_ts()
                        );
                    }
                    return Ok(self.finish_report(
                        SessionStopReason::Completed,
                        history,
                        trajectory_path,
                        session_start,
                    ));
                }

                if !history.is_empty()
                    && frame_diff < 0.15
                    && (is_click_action(&plan.action)
                        || plan.action.trim().eq_ignore_ascii_case("key_press"))
                {
                    let tried_alt_f4 = history.iter().any(|h| {
                        h.action.trim().eq_ignore_ascii_case("key_press")
                            && is_alt_f4_shortcut(h.text.as_deref().unwrap_or(&h.target_desc))
                    });
                    let tried_ctrl_q = history.iter().any(|h| {
                        h.action.trim().eq_ignore_ascii_case("key_press")
                            && is_ctrl_q_shortcut(h.text.as_deref().unwrap_or(&h.target_desc))
                    });

                    if !tried_alt_f4 {
                        dismiss_popup_before_close = frame_diff >= 0.001;
                        consecutive_stuck_steps = 0;
                        plan.thought =
                            "Escalate window close to Alt+F4 after click focused window"
                                .to_string();
                        plan.action = "key_press".to_string();
                        plan.text = Some("Alt+F4".to_string());
                    } else if !tried_ctrl_q {
                        dismiss_popup_before_close = frame_diff >= 0.001;
                        consecutive_stuck_steps = 0;
                        plan.thought =
                            "Escalate window close to Ctrl+Q after Alt+F4".to_string();
                        plan.action = "key_press".to_string();
                        plan.text = Some("Ctrl+Q".to_string());
                    }
                }
            }

            if self.debug {
                eprintln!(
                    "[{}] [DEBUG] [step {step}] planner ({plan_ms:.2}ms): thought=\"{}\" target=\"{}\" action={:?}",
                    crate::log_ts(),
                    plan.thought,
                    plan.target_desc,
                    plan.action
                );
            }

            if self.check_cancelled(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            if plan.action.trim().eq_ignore_ascii_case("done") {
                if let Some(ref snap) = desktop_state
                    && !is_goal_satisfied_by_state(&strategy, snap)
                {
                    match strategy.intent {
                        TaskIntent::CloseApp { .. } => {
                            plan.thought =
                                "Target app is still running in desktop state; wait before re-checking"
                                    .to_string();
                            plan.action = "wait".to_string();
                            plan.text = Some("250".to_string());
                        }
                        TaskIntent::OpenApp { ref app_query } => {
                            if history.is_empty() {
                                plan.thought = format!(
                                    "Target app '{app_query}' is not open in desktop state; click its dock/taskbar icon"
                                );
                                plan.target_desc =
                                    format!("{app_query} application icon on the taskbar/dock");
                                plan.action = "click".to_string();
                                plan.text = None;
                            } else {
                                plan.thought = format!(
                                    "Target app '{app_query}' is not yet open and visible in desktop state; wait before re-checking"
                                );
                                plan.action = "wait".to_string();
                                plan.text = Some("250".to_string());
                            }
                        }
                        _ => {
                            return Ok(self.finish_report(
                                SessionStopReason::Completed,
                                history,
                                trajectory_path,
                                session_start,
                            ));
                        }
                    }
                } else {
                    return Ok(self.finish_report(
                        SessionStopReason::Completed,
                        history,
                        trajectory_path,
                        session_start,
                    ));
                }
            }

            let already_clicked_target_app_icon = match &strategy.intent {
                TaskIntent::OpenApp { app_query } => history.iter().any(|h| {
                    is_click_action(&h.action) && crate::os::app_names_match(&h.target_desc, app_query)
                }),
                _ => true,
            };

            if dock_opened_window
                && already_clicked_target_app_icon
                && is_click_action(&plan.action)
                && is_launcher_or_dock_target(&plan.target_desc)
            {
                if desktop_state.is_none() && is_pure_open_app_instruction(instruction) {
                    if self.debug {
                        eprintln!(
                            "[{}] [DEBUG] [step {step}] dock minimize guard: window already opened after dock click; completing instruction",
                            crate::log_ts()
                        );
                    }
                    return Ok(self.finish_report(
                        SessionStopReason::Completed,
                        history,
                        trajectory_path,
                        session_start,
                    ));
                }
                plan.thought = format!(
                    "Avoid re-clicking dock icon {:?} after window already opened",
                    plan.target_desc
                );
                plan.action = "wait".to_string();
                plan.text = Some("250".to_string());
            }

            let t_ground_step = Instant::now();
            let coord = if is_pointer_action(&plan.action) {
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
                            session_start,
                        ));
                    }
                    Err(err) => return Err(err),
                };

                if self.check_cancelled(&kill_switch, &cancel) {
                    return Ok(self.finish_report(
                        SessionStopReason::Cancelled,
                        history,
                        trajectory_path,
                        session_start,
                    ));
                }

                let resolved = if let Some((refiner, crop_size, max_delta)) = &self.vjepa_refiner
                    && is_click_action(&plan.action)
                    && frame.width > 0
                    && frame.height > 0
                {
                    let t0 = Instant::now();
                    let crop = compute_crop_window(coarse, frame.width, frame.height, *crop_size);
                    let cropped_frame = crop_captured_frame(&frame, crop);
                    match refiner.ground(&plan, &cropped_frame, &cancel) {
                        Ok(fine_local) => {
                            let jepa_global =
                                reproject_crop_coord(fine_local, crop, frame.width, frame.height);
                            let du = (jepa_global.u as i32 - coarse.u as i32) / 4;
                            let dv = (jepa_global.v as i32 - coarse.v as i32) / 4;
                            let cap = *max_delta as i32;
                            let u = (coarse.u as i32 + du.clamp(-cap, cap)).clamp(0, 1000) as u16;
                            let v = (coarse.v as i32 + dv.clamp(-cap, cap)).clamp(0, 1000) as u16;
                            let refined = NormalizedCoord::clamped(u, v);
                            if self.debug {
                                eprintln!(
                                    "[{}] [DEBUG] [step {step}] vjepa2 decision head ({:.2}ms): coarse=({}, {}) -> jepa_crop=({}, {}) -> refined=({}, {})",
                                    crate::log_ts(),
                                    t0.elapsed().as_secs_f64() * 1000.0,
                                    coarse.u,
                                    coarse.v,
                                    jepa_global.u,
                                    jepa_global.v,
                                    refined.u,
                                    refined.v
                                );
                            }
                            refined
                        }
                        Err(AgentError::Cancelled)
                        | Err(AgentError::Manager(ManagerError::Cancelled)) => {
                            cancel.cancel();
                            let _ = self.os.flush_pending_input();
                            return Ok(self.finish_report(
                                SessionStopReason::Cancelled,
                                history,
                                trajectory_path,
                                session_start,
                            ));
                        }
                        Err(_) => coarse,
                    }
                } else if let Some(crop_size) = self.two_pass_crop_size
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
                                session_start,
                            ));
                        }
                        Err(err) => return Err(err),
                    };

                    if self.check_cancelled(&kill_switch, &cancel) {
                        return Ok(self.finish_report(
                            SessionStopReason::Cancelled,
                            history,
                            trajectory_path,
                            session_start,
                        ));
                    }

                    reproject_crop_coord(fine, crop, frame.width, frame.height)
                } else {
                    coarse
                };

                if self.debug {
                    eprintln!(
                        "[{}] [DEBUG] [step {step}] grounder result ({:.2}ms): ({}, {}) | frame_diff={frame_diff:.4} | stuck_count={consecutive_stuck_steps}",
                        crate::log_ts(),
                        t_ground_step.elapsed().as_secs_f64() * 1000.0,
                        resolved.u,
                        resolved.v
                    );
                }
                resolved
            } else {
                if self.debug {
                    eprintln!(
                        "[{}] [DEBUG] [step {step}] skipping grounder for non-pointer action {:?} | frame_diff={frame_diff:.4} | stuck_count={consecutive_stuck_steps}",
                        crate::log_ts(),
                        plan.action
                    );
                }
                NormalizedCoord::clamped(500, 500)
            };

            if is_sensitive_destructive_step(instruction, &plan).is_some() {
                let _ = self.os.inject_action(&UiAction::Annotate {
                    coord,
                    label: Some("Safeguard: review required".to_string()),
                });
                println!(
                    "[{}] [palito-dive] safeguard: paused sensitive action on '{}'",
                    crate::log_ts(),
                    plan.target_desc
                );
                return Ok(self.finish_report(
                    SessionStopReason::SafeguardPaused,
                    history,
                    trajectory_path,
                    session_start,
                ));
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
                    session_start,
                ));
            }

            if self.wait_while_human_takeover(&kill_switch, &cancel) {
                return Ok(self.finish_report(
                    SessionStopReason::Cancelled,
                    history,
                    trajectory_path,
                    session_start,
                ));
            }

            let mut post_settle_needed = false;
            if let Some(action) = ui_action {
                let is_explicit_wait = matches!(action, UiAction::Wait { .. });
                if dismiss_popup_before_close {
                    let _ = self.os.inject_action(&UiAction::KeyPress {
                        key: "Escape".to_string(),
                    });
                    if !self.post_action_settle.is_zero()
                        && self.sleep_cancellable(
                            std::time::Duration::from_millis(50)
                                .min(self.post_action_settle),
                            &kill_switch,
                            &cancel,
                        )
                    {
                        return Ok(self.finish_report(
                            SessionStopReason::Cancelled,
                            history,
                            trajectory_path,
                            session_start,
                        ));
                    }
                }
                let t_act = Instant::now();
                self.os.inject_action(&action)?;
                if self.debug {
                    eprintln!(
                        "[{}] [DEBUG] [step {step}] executed OS action ({:.2}ms): {action:?}",
                        crate::log_ts(),
                        t_act.elapsed().as_secs_f64() * 1000.0
                    );
                }
                post_settle_needed = !is_explicit_wait && !self.post_action_settle.is_zero();
            }

            if let Some(rec) = &recorder {
                rec.record_step(step, &schema)?;
            }

            let clicked_dock_launcher =
                is_click_action(&schema.action) && is_launcher_or_dock_target(&schema.target_desc);
            if clicked_dock_launcher {
                awaiting_dock_window_open = true;
            }
            let attempted_window_close = is_close_window_instruction(instruction)
                && (is_click_action(&schema.action)
                    || schema.action.trim().eq_ignore_ascii_case("key_press"));
            if attempted_window_close {
                awaiting_window_close = true;
            }

            history.push(schema);

            if post_settle_needed {
                if self.sleep_cancellable(self.post_action_settle, &kill_switch, &cancel) {
                    return Ok(self.finish_report(
                        SessionStopReason::Cancelled,
                        history,
                        trajectory_path,
                        session_start,
                    ));
                }
                if clicked_dock_launcher || attempted_window_close {
                    let min_diff = if attempted_window_close { 0.10 } else { 0.05 };
                    let max_wait = if attempted_window_close {
                        if self.post_action_settle < std::time::Duration::from_millis(40) {
                            std::time::Duration::from_millis(200)
                        } else {
                            std::time::Duration::from_millis(900)
                        }
                    } else {
                        std::time::Duration::from_millis(1800)
                    };
                    let poll_step = self
                        .post_action_settle
                        .clamp(std::time::Duration::from_millis(15), std::time::Duration::from_millis(80));
                    let transition_deadline = Instant::now() + max_wait;
                    while Instant::now() < transition_deadline {
                        if self.check_cancelled(&kill_switch, &cancel) {
                            return Ok(self.finish_report(
                                SessionStopReason::Cancelled,
                                history,
                                trajectory_path,
                                session_start,
                            ));
                        }
                        if let Ok(polled) = self.os.capture_frame()
                            && frame_diff_ratio(&frame, &polled) >= min_diff
                        {
                            let extra_settle =
                                self.post_action_settle.min(std::time::Duration::from_millis(150));
                            if self.sleep_cancellable(extra_settle, &kill_switch, &cancel) {
                                return Ok(self.finish_report(
                                    SessionStopReason::Cancelled,
                                    history,
                                    trajectory_path,
                                    session_start,
                                ));
                            }
                            break;
                        }
                        let rem = transition_deadline.saturating_duration_since(Instant::now());
                        if self.sleep_cancellable(rem.min(poll_step), &kill_switch, &cancel) {
                            return Ok(self.finish_report(
                                SessionStopReason::Cancelled,
                                history,
                                trajectory_path,
                                session_start,
                            ));
                        }
                    }
                }
            }

            prev_prev_frame = prev_frame.replace(frame);
        }

        Ok(self.finish_report(
            SessionStopReason::MaxStepsReached,
            history,
            trajectory_path,
            session_start,
        ))
    }

    fn finish_report(
        &self,
        stop_reason: SessionStopReason,
        history: Vec<ActionSchema>,
        trajectory_path: Option<PathBuf>,
        session_start: Instant,
    ) -> SessionReport {
        let steps_executed = history.len();
        if self.debug {
            eprintln!(
                "[{}] [DEBUG] session stopped: {stop_reason:?} after {steps_executed} steps ({:.2}ms)",
                crate::log_ts(),
                session_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        SessionReport {
            stop_reason,
            steps_executed,
            history,
            trajectory_path,
        }
    }

    fn wait_while_human_takeover(
        &self,
        kill_switch: &KillSwitchFlag,
        cancel: &CancelFlag,
    ) -> bool {
        if !self.os.human_takeover_active() {
            return false;
        }
        println!("[{}] [palito-dive] human takeover: paused", crate::log_ts());
        while self.os.human_takeover_active() {
            if self.check_cancelled(kill_switch, cancel) {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        println!(
            "[{}] [palito-dive] human takeover: resumed",
            crate::log_ts()
        );
        false
    }

    fn sleep_cancellable(
        &self,
        duration: std::time::Duration,
        kill_switch: &KillSwitchFlag,
        cancel: &CancelFlag,
    ) -> bool {
        let deadline = Instant::now() + duration;
        while Instant::now() < deadline {
            if self.check_cancelled(kill_switch, cancel) {
                return true;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(rem.min(std::time::Duration::from_millis(15)));
        }
        self.check_cancelled(kill_switch, cancel)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::{CapturedFrame, MouseButton, OsResult, RegionRect, UiAction};
    use std::sync::Mutex;

    struct FixedGrounder(NormalizedCoord);
    impl Grounder for FixedGrounder {
        fn ground(
            &self,
            _plan: &PlanStep,
            _frame: &CapturedFrame,
            _cancel: &CancelFlag,
        ) -> AgentResult<NormalizedCoord> {
            Ok(self.0)
        }
    }

    struct DummyOs {
        frame: CapturedFrame,
        actions: Mutex<Vec<UiAction>>,
        kill: KillSwitchFlag,
    }

    impl OsAdapter for DummyOs {
        fn capture_frame(&self) -> OsResult<CapturedFrame> {
            Ok(self.frame.clone())
        }
        fn accessibility_tree(&self) -> Option<crate::os::AccessibilityTree> {
            None
        }
        fn inject_action(&self, action: &UiAction) -> OsResult<()> {
            self.actions.lock().unwrap().push(action.clone());
            Ok(())
        }
        fn flush_pending_input(&self) -> OsResult<()> {
            Ok(())
        }
        fn kill_switch_flag(&self) -> KillSwitchFlag {
            self.kill.clone()
        }
    }

    struct SingleClickPlanner;
    impl Planner for SingleClickPlanner {
        fn plan(
            &self,
            _instruction: &str,
            _frame: &CapturedFrame,
            history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            if history.is_empty() {
                Ok(PlanStep {
                    thought: "click chrome".into(),
                    target_desc: "Google Chrome icon in taskbar".into(),
                    action: "click".into(),
                    text: None,
                })
            } else {
                Ok(PlanStep {
                    thought: "done".into(),
                    target_desc: String::new(),
                    action: "done".into(),
                    text: None,
                })
            }
        }
    }

    #[test]
    fn test_parse_uitars_pixel_coord_scales_point_xml_and_start_box_from_image_dims() {
        // Bottom taskbar icon at (672, 738) inside a 1344x756 image -> normalized (500, 976).
        let xml_out = "Thought: Chrome is at the bottom taskbar.\nAction: click(point='<point>672 738</point>')";
        let coord = parse_grounded_coord_scaled(xml_out, Some((1344, 756)))
            .expect("must parse UI-TARS <point>x y</point>");
        assert_eq!(coord, NormalizedCoord::clamped(500, 976));

        let box_out = "Thought: ...\nAction: click(start_box='(672, 738)')";
        let coord2 = parse_grounded_coord_scaled(box_out, Some((1344, 756)))
            .expect("must parse UI-TARS start_box='(x, y)'");
        assert_eq!(coord2, NormalizedCoord::clamped(500, 976));
    }

    #[test]
    fn test_planner_and_grounder_requests_use_greedy_deterministic_sampling() {
        let frame = CapturedFrame {
            width: 1344,
            height: 756,
            rgba: vec![64u8; 1344 * 756 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 1344.0,
                height: 756.0,
                scale: 1.0,
            },
            sequence: 1,
        };
        let plan = PlanStep {
            thought: "click chrome".into(),
            target_desc: "Google Chrome icon in taskbar".into(),
            action: "click".into(),
            text: None,
        };

        let planner_req = build_planner_request("Open Google Chrome", &frame, &[], true)
            .expect("planner request must build");
        let planner_sampling = planner_req
            .sampling
            .as_ref()
            .expect("planner request must explicitly set greedy sampling");
        assert_eq!(planner_sampling.temperature, 0.0);

        let (uitars_req, _) = build_grounder_request(&plan, &frame, true, true);
        let uitars_sampling = uitars_req
            .sampling
            .as_ref()
            .expect("UI-TARS grounder request must explicitly set greedy sampling");
        assert_eq!(uitars_sampling.temperature, 0.0);
        assert_eq!(uitars_req.max_tokens, Some(256));

        let (generic_req, _) = build_grounder_request(&plan, &frame, false, true);
        let generic_sampling = generic_req
            .sampling
            .as_ref()
            .expect("generic grounder request must explicitly set greedy sampling");
        assert_eq!(generic_sampling.temperature, 0.0);
        assert_eq!(generic_req.max_tokens, Some(256));
    }

    #[test]
    fn test_uitars_grounder_prompt_uses_native_thought_and_start_box_format() {
        let frame = CapturedFrame {
            width: 1344,
            height: 756,
            rgba: vec![0u8; 1344 * 756 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 1344.0,
                height: 756.0,
                scale: 1.0,
            },
            sequence: 1,
        };
        let plan = PlanStep {
            thought: "open browser".into(),
            target_desc: "Google Chrome icon in bottom taskbar".into(),
            action: "click".into(),
            text: None,
        };

        let (req, _) = build_grounder_request(&plan, &frame, true, true);
        assert!(
            req.prompt.contains("Thought: ..."),
            "UI-TARS prompt must include `Thought: ...`, got:\n{}",
            req.prompt
        );
        assert!(
            req.prompt.contains("Action: ..."),
            "UI-TARS prompt must include `Action: ...`, got:\n{}",
            req.prompt
        );
        assert!(
            req.prompt.contains("click(start_box='(x1,y1)')"),
            "UI-TARS prompt must include `click(start_box='(x1,y1)')`, got:\n{}",
            req.prompt
        );
        assert!(req.prompt.contains("Google Chrome icon in bottom taskbar"));
        assert!(req.json_schema.is_none());
    }

    #[test]
    fn test_align_dims_to_qwen_vl_grid_and_crop_coord_scaling() {
        assert_eq!(align_dims_to_qwen_vl_grid(512, 512), (504, 504));
        assert_eq!(align_dims_to_qwen_vl_grid(1344, 756), (1344, 756));
        assert_eq!(align_dims_to_qwen_vl_grid(10, 10), (28, 28));

        // On a 512x512 crop, Qwen2.5-VL's 28px smart_resize aligns the image to 504x504.
        // Center pixel (252, 252) in the 504x504 grid must scale to exact normalized (500, 500).
        let crop_frame = CapturedFrame {
            width: 512,
            height: 512,
            rgba: vec![128u8; 512 * 512 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 512.0,
                height: 512.0,
                scale: 1.0,
            },
            sequence: 2,
        };
        let plan = PlanStep {
            thought: "refine click".into(),
            target_desc: "center icon".into(),
            action: "click".into(),
            text: None,
        };
        let (_req, pixel_dims) = build_grounder_request(&plan, &crop_frame, true, true);
        assert_eq!(pixel_dims, Some((504, 504)));

        let out = "Thought: The icon is dead center.\nAction: click(start_box='(252,252)')";
        let coord = parse_grounded_coord_scaled(out, pixel_dims)
            .expect("must parse and scale UI-TARS start_box coord");
        assert_eq!(coord, NormalizedCoord::clamped(500, 500));
    }

    #[test]
    fn test_vjepa_refiner_stage_bounds_delta_around_vlm_coarse_point() {
        let frame = CapturedFrame {
            width: 3840,
            height: 2160,
            rgba: vec![32u8; 3840 * 2160 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 3840.0,
                height: 2160.0,
                scale: 1.0,
            },
            sequence: 1,
        };
        let os = Arc::new(DummyOs {
            frame,
            actions: Mutex::new(Vec::new()),
            kill: KillSwitchFlag::new(),
        });
        // Coarse VLM hits (500, 976); refiner tries extreme corner (1000, 0) inside 256x256 crop,
        // but bounded refiner must never drift more than max_delta=12 normalized units from coarse!
        let session = DiveSession::new(
            os.clone(),
            Arc::new(SingleClickPlanner),
            Arc::new(FixedGrounder(NormalizedCoord::clamped(500, 976))),
            DiveSessionConfig {
                max_steps: 4,
                record_dir: None,
            },
        )
        .with_vjepa_refiner(Arc::new(FixedGrounder(NormalizedCoord::clamped(1000, 0))), 256, 12);

        let report = session.run_instruction("Open Google Chrome").unwrap();
        assert_eq!(report.stop_reason, SessionStopReason::Completed);
        let actions = os.actions.lock().unwrap();
        assert_eq!(actions.len(), 1);
        match &actions[0] {
            UiAction::Click { coord, button } => {
                assert_eq!(*button, MouseButton::Left);
                assert!(
                    (coord.u as i32 - 500).abs() <= 12 && (coord.v as i32 - 976).abs() <= 12,
                    "bounded V-JEPA refiner drifted too far from VLM coarse coord: {:?}",
                    coord
                );
            }
            other => panic!("expected Click, got {other:?}"),
        }
    }

    struct CountingGrounder {
        calls: std::sync::atomic::AtomicUsize,
        coord: NormalizedCoord,
    }

    impl Grounder for CountingGrounder {
        fn ground(
            &self,
            _plan: &PlanStep,
            _frame: &CapturedFrame,
            _cancel: &CancelFlag,
        ) -> AgentResult<NormalizedCoord> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.coord)
        }
    }

    struct SequencePlanner {
        steps: Vec<PlanStep>,
        idx: std::sync::atomic::AtomicUsize,
    }

    impl Planner for SequencePlanner {
        fn plan(
            &self,
            _instruction: &str,
            _frame: &CapturedFrame,
            _history: &[ActionSchema],
            _cancel: &CancelFlag,
        ) -> AgentResult<PlanStep> {
            let i = self.idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.steps.get(i).cloned().unwrap_or(PlanStep {
                thought: "done".into(),
                target_desc: "none".into(),
                action: "done".into(),
                text: None,
            }))
        }
    }

    #[test]
    fn test_planner_prompt_guards_already_open_and_dock_minimize_toggle() {
        let frame = CapturedFrame {
            width: 3840,
            height: 2160,
            rgba: vec![0u8; 3840 * 2160 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 3840.0,
                height: 2160.0,
                scale: 1.0,
            },
            sequence: 1,
        };
        let req = build_planner_request("Open Google Chrome.", &frame, &[], false).unwrap();
        let lower = req.prompt.to_ascii_lowercase();
        assert!(
            lower.contains("already open") && lower.contains("action=\"done\""),
            "planner prompt must instruct returning done when requested app/page is already open: {}",
            req.prompt
        );
        assert!(
            lower.contains("minimize"),
            "planner prompt must warn that clicking an open app's taskbar/dock icon minimizes it: {}",
            req.prompt
        );
    }

    #[test]
    fn test_non_pointer_actions_skip_grounder_inference() {
        let frame = CapturedFrame {
            width: 1920,
            height: 1080,
            rgba: vec![16u8; 1920 * 1080 * 4],
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
                scale: 1.0,
            },
            sequence: 1,
        };
        let os = Arc::new(DummyOs {
            frame,
            actions: Mutex::new(Vec::new()),
            kill: KillSwitchFlag::new(),
        });
        let planner = Arc::new(SequencePlanner {
            steps: vec![
                PlanStep {
                    thought: "Focus address bar".into(),
                    target_desc: "Address bar".into(),
                    action: "click".into(),
                    text: None,
                },
                PlanStep {
                    thought: "Type URL".into(),
                    target_desc: "Address bar".into(),
                    action: "type_text".into(),
                    text: Some("facebook.com".into()),
                },
                PlanStep {
                    thought: "Submit URL".into(),
                    target_desc: "Address bar".into(),
                    action: "key_press".into(),
                    text: Some("Enter".into()),
                },
                PlanStep {
                    thought: "Brief wait".into(),
                    target_desc: "page".into(),
                    action: "wait".into(),
                    text: None,
                },
                PlanStep {
                    thought: "Loaded".into(),
                    target_desc: "Facebook".into(),
                    action: "done".into(),
                    text: None,
                },
            ],
            idx: std::sync::atomic::AtomicUsize::new(0),
        });
        let grounder = Arc::new(CountingGrounder {
            calls: std::sync::atomic::AtomicUsize::new(0),
            coord: NormalizedCoord::clamped(297, 91),
        });

        let session = DiveSession::new(
            os.clone(),
            planner,
            grounder.clone(),
            DiveSessionConfig {
                max_steps: 8,
                record_dir: None,
            },
        )
        .with_max_stuck_steps(0);
        let report = session.run_instruction("Open facebook.com").unwrap();
        assert_eq!(report.stop_reason, SessionStopReason::Completed);
        assert_eq!(report.steps_executed, 4);
        assert_eq!(
            grounder.calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "grounder must only be invoked for pointer actions (click), skipping type_text/key_press/wait"
        );
    }
}
