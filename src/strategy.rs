//! Pure state-first strategy synthesizer for desktop app lifecycle tasks.
//!
//! Maps a natural-language instruction plus an optional [`DesktopStateSnapshot`] into a
//! [`StrategyPlan`] with structured [`TaskIntent`], [`TargetAppStatus`], explicit planner
//! guidance, window-close shortcut safety guards, and ground-truth post-condition checks.

use crate::os::{DesktopStateSnapshot, DesktopWindowInfo, app_names_match};

/// Observed visibility/focus status of the target application in [`DesktopStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetAppStatus {
    ActiveOnScreen,
    VisibleUnfocused,
    MinimizedOrOffScreen,
    NotRunning,
}

/// High-level application lifecycle intent extracted from a user instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskIntent {
    OpenApp { app_query: String },
    CloseApp { app_query: String },
    Other,
}

/// State-aware strategy synthesized before planning and checked during/after execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrategyPlan {
    pub intent: TaskIntent,
    pub target_status: Option<TargetAppStatus>,
    pub active_other_app: Option<String>,
    pub planner_guidance: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LifecycleVerb {
    Open,
    Close,
}

fn split_contextual_previous_instruction(instruction: &str) -> (&str, Option<&str>) {
    const MARKER: &str = "(previous completed instruction:";
    let lower = instruction.to_ascii_lowercase();
    let Some(idx) = lower.find(MARKER) else {
        return (instruction, None);
    };
    let main_part = instruction[..idx].trim();
    let after_marker = &instruction[idx + MARKER.len()..];
    let prev_part = after_marker
        .find('"')
        .and_then(|start| {
            let rest = &after_marker[start + 1..];
            rest.rfind('"').map(|end| rest[..end].trim())
        })
        .filter(|s| !s.is_empty());
    (main_part, prev_part)
}

fn trim_trailing_punctuation(s: &str) -> &str {
    s.trim()
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';' | ':' | '"' | '\''))
        .trim()
}

fn strip_leading_article(s: &str) -> &str {
    let trimmed = s.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("the ") {
        trimmed[4..].trim()
    } else {
        trimmed
    }
}

fn is_url_like(lower: &str) -> bool {
    const URL_MARKERS: &[&str] = &[
        "http://", "https://", "www.", ".com", ".org", ".net", ".io", ".dev", ".edu", ".gov",
    ];
    URL_MARKERS.iter().any(|m| lower.contains(m))
}

fn has_non_app_ui_object(lower: &str) -> bool {
    const NON_APP_TOKENS: &[&str] = &[
        "tab",
        "tabs",
        "overlay",
        "overlays",
        "annotation",
        "annotations",
        "menu",
        "menus",
        "popup",
        "popups",
        "dialog",
        "dialogs",
        "dropdown",
        "modal",
        "tooltip",
        "tooltips",
        "notification",
        "notifications",
        "screen",
        "screens",
        "overview",
        "launcher",
        "grid",
    ];
    lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .any(|tok| NON_APP_TOKENS.contains(&tok))
}

fn is_anaphoric_app_reference(lower: &str) -> bool {
    matches!(
        lower,
        "it" | "this"
            | "that"
            | "window"
            | "app"
            | "application"
            | "program"
            | "this window"
            | "that window"
            | "current window"
            | "active window"
            | "this app"
            | "that app"
            | "current app"
            | "active app"
            | "this application"
            | "that application"
            | "this program"
            | "that program"
            | "current program"
            | "active program"
            | "last app"
            | "last application"
            | "last program"
            | "last window"
            | "last one"
            | "previous app"
            | "previous application"
            | "previous program"
            | "previous window"
            | "previous one"
            | "prior app"
            | "prior application"
            | "prior program"
            | "prior window"
            | "prior one"
            | "that one"
            | "this one"
    )
}

fn window_matches_app(win: &DesktopWindowInfo, app_query: &str) -> bool {
    app_names_match(&win.app_name, app_query)
        || (!win.title.is_empty() && app_names_match(&win.title, app_query))
}

/// Extract a concrete application open/close [`TaskIntent`] from a user instruction.
///
/// Returns [`TaskIntent::Other`] for multi-clause tasks, URLs, browser tabs, overlays,
/// menus/popups, or unresolved relative pronouns (e.g. `"Close the last program."` without
/// contextual enrichment). When enriched by `DiveSession` with
/// `(Previous completed instruction: "Open <App>")`, resolves anaphoric targets to `<App>`.
pub fn extract_task_intent(instruction: &str) -> TaskIntent {
    let (main_raw, prev_instr) = split_contextual_previous_instruction(instruction);
    let main = trim_trailing_punctuation(main_raw);
    if main.is_empty() {
        return TaskIntent::Other;
    }

    let main_lower = main.to_ascii_lowercase();
    if main_lower.contains(" and ") || main_lower.contains(" then ") {
        return TaskIntent::Other;
    }

    let mut split_iter = main.splitn(2, char::is_whitespace);
    let first_word = split_iter.next().unwrap_or_default().to_ascii_lowercase();
    let rest_raw = split_iter.next().unwrap_or_default();

    let verb = match first_word.as_str() {
        "open" | "launch" | "start" | "reopen" => LifecycleVerb::Open,
        "close" | "quit" | "exit" => LifecycleVerb::Close,
        _ => return TaskIntent::Other,
    };

    let target = strip_leading_article(trim_trailing_punctuation(rest_raw));
    if target.is_empty() {
        return TaskIntent::Other;
    }

    let target_lower = target.to_ascii_lowercase();
    if is_url_like(&target_lower) || has_non_app_ui_object(&target_lower) {
        return TaskIntent::Other;
    }

    let resolved_query = if is_anaphoric_app_reference(&target_lower) {
        match prev_instr.map(extract_task_intent) {
            Some(TaskIntent::OpenApp { app_query }) | Some(TaskIntent::CloseApp { app_query }) => {
                app_query
            }
            _ => return TaskIntent::Other,
        }
    } else {
        target.to_string()
    };

    match verb {
        LifecycleVerb::Open => TaskIntent::OpenApp {
            app_query: resolved_query,
        },
        LifecycleVerb::Close => TaskIntent::CloseApp {
            app_query: resolved_query,
        },
    }
}

/// Synthesize a [`StrategyPlan`] from a user instruction and optional [`DesktopStateSnapshot`].
pub fn build_strategy_plan(
    instruction: &str,
    state: Option<&DesktopStateSnapshot>,
) -> StrategyPlan {
    let intent = extract_task_intent(instruction);
    let Some(snap) = state else {
        return StrategyPlan {
            intent,
            target_status: None,
            active_other_app: None,
            planner_guidance: String::new(),
        };
    };

    let app_query = match &intent {
        TaskIntent::OpenApp { app_query } | TaskIntent::CloseApp { app_query } => {
            app_query.as_str()
        }
        TaskIntent::Other => {
            return StrategyPlan {
                intent,
                target_status: None,
                active_other_app: None,
                planner_guidance: String::new(),
            };
        }
    };

    let target_status = if !snap.is_app_running(app_query) {
        TargetAppStatus::NotRunning
    } else {
        let matches = snap.matching_windows(app_query);
        if matches
            .iter()
            .any(|w| w.active && !w.minimized && w.on_captured_region)
        {
            TargetAppStatus::ActiveOnScreen
        } else if matches
            .iter()
            .any(|w| !w.minimized && w.showing && w.on_captured_region)
        {
            TargetAppStatus::VisibleUnfocused
        } else {
            TargetAppStatus::MinimizedOrOffScreen
        }
    };

    let active_other_app = snap.active_window().and_then(|win| {
        if window_matches_app(win, app_query) {
            None
        } else {
            Some(win.app_name.clone())
        }
    });

    let other_label = active_other_app.as_deref().unwrap_or("another window");
    let planner_guidance = match (&intent, &target_status) {
        (TaskIntent::CloseApp { app_query }, TargetAppStatus::MinimizedOrOffScreen) => format!(
            "STRATEGY: '{app_query}' is running but MINIMIZED or on another monitor (active window is '{other_label}'). Step 1: click '{app_query}' icon on the taskbar/dock to restore and focus it (do NOT click top-right X or press Alt+F4/Ctrl+Q yet). Step 2: once '{app_query}' is focused on screen, quit it with Ctrl+Q."
        ),
        (TaskIntent::CloseApp { app_query }, TargetAppStatus::VisibleUnfocused) => format!(
            "STRATEGY: '{app_query}' is visible on screen behind/beside '{other_label}' (unfocused). Click '{app_query}' window or its 'X' close button to focus/close it before using keyboard shortcuts."
        ),
        (TaskIntent::CloseApp { app_query }, TargetAppStatus::ActiveOnScreen) => format!(
            "STRATEGY: '{app_query}' is currently ACTIVE and focused on screen. Close/quit it via action=\"key_press\" text=\"Ctrl+Q\" (or click its window 'X' button)."
        ),
        (TaskIntent::CloseApp { app_query }, TargetAppStatus::NotRunning) => format!(
            "STRATEGY: '{app_query}' is not running. Task is already complete — do not press Alt+F4 or Ctrl+Q."
        ),
        (TaskIntent::OpenApp { app_query }, TargetAppStatus::NotRunning) => format!(
            "STRATEGY: '{app_query}' is not running. Click '{app_query} application icon on the taskbar/dock' directly if visible on the dock; otherwise use action=\"key_press\" text=\"Super\", type '{app_query}', and press Enter."
        ),
        (TaskIntent::OpenApp { app_query }, TargetAppStatus::MinimizedOrOffScreen) => format!(
            "STRATEGY: '{app_query}' is already running but MINIMIZED or off-screen (active window is '{other_label}'). Click '{app_query}' icon on the taskbar/dock to restore and bring it to the front."
        ),
        (TaskIntent::OpenApp { app_query }, TargetAppStatus::VisibleUnfocused) => format!(
            "STRATEGY: '{app_query}' is already running and visible on screen (unfocused; active window is '{other_label}'). Click its window or taskbar/dock icon if focus is needed."
        ),
        (TaskIntent::OpenApp { app_query }, TargetAppStatus::ActiveOnScreen) => format!(
            "STRATEGY: '{app_query}' is already running, visible, and active on screen."
        ),
        (TaskIntent::Other, _) => String::new(),
    };

    StrategyPlan {
        intent,
        target_status: Some(target_status),
        active_other_app,
        planner_guidance,
    }
}

/// Returns `true` when `state` satisfies the post-condition of `plan.intent`.
pub fn is_goal_satisfied_by_state(plan: &StrategyPlan, state: &DesktopStateSnapshot) -> bool {
    match &plan.intent {
        TaskIntent::OpenApp { app_query } => {
            let matches = state.matching_windows(app_query);
            if matches.is_empty() {
                state.is_app_running(app_query)
            } else {
                matches.into_iter().any(|w| !w.minimized && w.showing)
            }
        }
        TaskIntent::CloseApp { app_query } => {
            !state.is_app_running(app_query) && state.matching_windows(app_query).is_empty()
        }
        TaskIntent::Other => false,
    }
}

/// Guard against sending `Alt+F4` / `Ctrl+Q` to the wrong active window.
///
/// Returns `true` when `state` is `None` (legacy visual fallback), when the active window
/// matches the close target, or when AT-SPI reported no windows (`state.windows.is_empty()`)
/// while the target process is running (e.g. JVM/non-AT-SPI apps like `RustRover`).
pub fn is_safe_to_send_window_close_shortcut(
    plan: &StrategyPlan,
    state: Option<&DesktopStateSnapshot>,
) -> bool {
    let Some(snap) = state else {
        return true;
    };

    match &plan.intent {
        TaskIntent::CloseApp { app_query } => {
            if let Some(win) = snap.active_window() {
                window_matches_app(win, app_query)
            } else {
                snap.windows.is_empty() && snap.is_app_running(app_query)
            }
        }
        TaskIntent::OpenApp { .. } => false,
        TaskIntent::Other => true,
    }
}
