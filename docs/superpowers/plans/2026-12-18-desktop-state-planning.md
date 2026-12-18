# Desktop State Mapping & State-First Strategy Planning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `palito-dive` real-time desktop state awareness (`DesktopStateSnapshot` via Linux AT-SPI + `/proc`), state-driven multi-step strategy synthesis (handling active, unfocused, minimized, off-monitor, and already-closed apps), and ground-truth post-condition verification so app open/close tasks never report false `"Done."` on pixel diffs or close the wrong window.

**Architecture:** Introduce `src/os/state.rs` (`DesktopStateSnapshot`, `DesktopWindowInfo`, fuzzy/phonetic app matching, and Linux `/proc` + AT-SPI `gdbus` collector) wired into `OsAdapter::desktop_state()`. Add a pure strategy synthesizer (`src/agent/strategy.rs` or submodule) that maps `(instruction, Option<&DesktopStateSnapshot>)` into a `TargetAppDiagnosis` (`ActiveVisible`, `MinimizedOrHidden`, `UnfocusedOrOffMonitor`, `NotRunning`, or `NotApplicable`), injects concise state + strategy steps into `Planner` prompts, guards keyboard close shortcuts (`Ctrl+Q` / `Alt+F4`) against unfocused wrong-app windows, and verifies open/close completion against `DesktopStateSnapshot`.

**Tech Stack:** Rust 2024 (pure stdlib `std::fs` `/proc` + bounded `gdbus` AT-SPI introspection on Linux), `serde` / `serde_json`, zero new Cargo dependencies.

**Spec:** `docs/superpowers/specs/2026-12-18-desktop-state-planning-design.md`

## Global Constraints

- 100% pure Rust in-process runtime, `0` new Cargo dependencies, `0` compiler warnings (`BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include"` when building with `--features "live cuda"`).
- Never report `Completed` (`"Done."`) on `"Close <App>"` while `<App>` is still present in `DesktopStateSnapshot`.
- Never send `Alt+F4` or `Ctrl+Q` when a *different* application window is marked `active = true` in `DesktopStateSnapshot`.
- Offline `WaylandAdapter::new` / `X11Adapter::new` instances (without a live portal/display connection) must return `None` from `desktop_state()` so unit tests remain hermetic.
- Must preserve `100/100 [PASS]` on `scripts/run_live_eval.py --suite all --backend headless-cdp` (where `BridgeOsAdapter::desktop_state()` returns `None`).
- Never mutate OS default audio devices (`pactl`/`wpctl`) and never auto-start the live `palito-dive` daemon without explicit user authorization.

## Review Focus

- Popup pixel-diff false positive (`frame_diff >= 25%` from GNOME Quick Settings while target app is still running in `DesktopStateSnapshot`) must NOT complete `"Close <App>"` early.
- Closing a minimized or off-monitor app (`Google Chrome` minimized or on `DP-3` while `Terminal` is `active` on `DP-4`) must NOT send `Alt+F4`/`Ctrl+Q` to `Terminal`; it must focus/restore Chrome via the dock first (or right-click dock → Quit) and send `Ctrl+Q` only once Chrome is active.
- Closing an app already absent from `DesktopStateSnapshot` (`!snap.is_app_running("Google Chrome")`) must complete immediately in `0` steps without injecting stray `Alt+F4` keypresses.
- Phonetic Whisper STT transcripts (`"Close Rust Brover."` -> `rustrover`, `"Open Mozilla Thunderboard"` -> `thunderbird`) must match canonical running apps/windows via normalized token + edit-distance similarity.
- Headless / `desktop_state() == None` adapters (`BridgeOsAdapter`, default `MockOsAdapter`) must preserve existing visual behavior with zero regressions.

---

### Task 1: `DesktopStateSnapshot`, Fuzzy App Matcher, and Linux AT-SPI + `/proc` Collector

**Files:**
- Create: `src/os/state.rs`
- Modify: `src/os/mod.rs`, `src/os/wayland.rs`
- Test: `tests/os_state_tests.rs`

**Interfaces:**
- Consumes: `crate::os::RegionRect`
- Produces (in `crate::os::state`, re-exported by `crate::os`):
  - `pub struct WindowBounds { pub x: i32, pub y: i32, pub width: u32, pub height: u32 }`
  - `pub struct DesktopWindowInfo { pub app_name: String, pub title: String, pub active: bool, pub minimized: bool, pub showing: bool, pub bounds: Option<WindowBounds>, pub on_captured_region: bool }`
  - `pub struct DesktopStateSnapshot { pub running_apps: Vec<String>, pub windows: Vec<DesktopWindowInfo> }`
  - `impl DesktopStateSnapshot`:
    - `pub fn is_app_running(&self, query: &str) -> bool`
    - `pub fn matching_windows(&self, query: &str) -> Vec<&DesktopWindowInfo>`
    - `pub fn active_window(&self) -> Option<&DesktopWindowInfo>`
    - `pub fn format_for_planner(&self) -> String`
  - `pub fn app_names_match(candidate: &str, query: &str) -> bool`
  - `pub fn bounds_intersect_region(bounds: WindowBounds, region: RegionRect) -> bool`
  - `pub fn parse_proc_gui_app_name(comm: &str, cmdline: &str) -> Option<String>`
  - `pub fn parse_atspi_state_bits(low_bits: u32) -> (bool, bool, bool)` -> returns `(active, minimized, showing)` using AT-SPI bit positions (`ATSPI_STATE_ACTIVE = 1 << 1`, `ATSPI_STATE_ICONIFIED = 1 << 12`, `ATSPI_STATE_SHOWING = 1 << 25`)
  - `pub fn collect_linux_desktop_state(captured_region: RegionRect) -> DesktopStateSnapshot`
  - `OsAdapter::desktop_state(&self) -> Option<DesktopStateSnapshot>` (default `None`)
  - `MockOsAdapter::set_desktop_state(&self, state: Option<DesktopStateSnapshot>)`

- [ ] **Step 1: Write failing unit tests in `tests/os_state_tests.rs`**

```rust
use palito_dive::os::{
    CapturedFrame, DesktopStateSnapshot, DesktopWindowInfo, MockOsAdapter, OsAdapter, RegionRect,
    WindowBounds, app_names_match, bounds_intersect_region, parse_atspi_state_bits,
    parse_proc_gui_app_name,
};

#[test]
fn test_app_names_match_handles_aliases_and_whisper_phonetics() {
    assert!(app_names_match("Google Chrome", "chrome"));
    assert!(app_names_match("chrome", "Google Chrome"));
    assert!(app_names_match("rustrover", "Rust Rover"));
    assert!(app_names_match("rustrover", "Rust Brover"));
    assert!(app_names_match("thunderbird", "Mozilla Thunderboard"));
    assert!(app_names_match("code", "Visual Studio Code"));
    assert!(!app_names_match("Google Chrome", "Mozilla Firefox"));
    assert!(!app_names_match("chrome_crashpad_handler", "Google Chrome"));
}

#[test]
fn test_proc_gui_parser_filters_crashpad_and_extracts_canonical_apps() {
    assert_eq!(
        parse_proc_gui_app_name("chrome", "/opt/google/chrome/chrome"),
        Some("Google Chrome".to_string())
    );
    assert_eq!(
        parse_proc_gui_app_name("chrome", "/opt/google/chrome/chrome --type=renderer"),
        None
    );
    assert_eq!(
        parse_proc_gui_app_name("chrome_crashpad", "/usr/lib/code/chrome_crashpad_handler"),
        None
    );
    assert_eq!(
        parse_proc_gui_app_name("rustrover", "/home/user/.local/share/JetBrains/RustRover/bin/rustrover"),
        Some("RustRover".to_string())
    );
}

#[test]
fn test_atspi_bits_and_multi_monitor_region_intersection() {
    // 0x0200_0002 = SHOWING (1<<25) | ACTIVE (1<<1)
    assert_eq!(parse_atspi_state_bits((1 << 25) | (1 << 1)), (true, false, true));
    // 0x0000_1000 = ICONIFIED (1<<12), not showing
    assert_eq!(parse_atspi_state_bits(1 << 12), (false, true, false));

    let captured_dp4 = RegionRect { x: 1920.0, y: 314.0, width: 3840.0, height: 2160.0, scale: 1.0 };
    assert!(bounds_intersect_region(
        WindowBounds { x: 1920, y: 314, width: 3840, height: 2067 },
        captured_dp4
    ));
    assert!(!bounds_intersect_region(
        WindowBounds { x: 0, y: 674, width: 1920, height: 1080 }, // left monitor DP-3
        captured_dp4
    ));
}

#[test]
fn test_snapshot_query_and_mock_os_adapter_desktop_state() {
    let snap = DesktopStateSnapshot {
        running_apps: vec!["Google Chrome".into(), "RustRover".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "Google Chrome".into(),
            title: "YouTube - Google Chrome".into(),
            active: false,
            minimized: true,
            showing: false,
            bounds: None,
            on_captured_region: false,
        }],
    };
    assert!(snap.is_app_running("Google Chrome"));
    assert!(snap.is_app_running("Rust Brover"));
    assert!(!snap.is_app_running("Firefox"));
    assert_eq!(snap.matching_windows("chrome").len(), 1);
    assert!(snap.format_for_planner().contains("Google Chrome"));

    let mock = MockOsAdapter::with_frame(CapturedFrame {
        width: 16,
        height: 16,
        rgba: vec![0; 16 * 16 * 4],
        region: RegionRect { x: 0.0, y: 0.0, width: 16.0, height: 16.0, scale: 1.0 },
        sequence: 1,
    });
    assert!(mock.desktop_state().is_none());
    mock.set_desktop_state(Some(snap.clone()));
    assert_eq!(mock.desktop_state(), Some(snap));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test os_state_tests`
Expected: FAIL with unresolved imports from `palito_dive::os`.

- [ ] **Step 3: Implement `src/os/state.rs` and wire `OsAdapter::desktop_state` in `src/os/mod.rs` and `src/os/wayland.rs`**

Key implementation decisions:
- `parse_proc_gui_app_name`: ignore helper subprocesses (`--type=renderer`, `--type=gpu-process`, `--type=utility`, `--type=zygote`, `-contentproc`, `crashpad`, `crashhelper`, `palito-dive`); map main binaries (`chrome`/`google-chrome`, `firefox`, `thunderbird`, `rustrover`, `idea`, `pycharm`, `clion`, `code`, `vivaldi-bin`/`vivaldi`, `brave`, `slack`, `gnome-terminal-server`, `kgx`, `ptyxis`, `alacritty`, `kitty`, `wezterm-gui`, `nautilus`, `spotify`, `discord`, `obs`, `vlc`, `gimp`, `libreoffice`) to human-readable canonical names.
- `app_names_match`: lowercase alphanumeric tokenization, strip filler vendor prefixes (`mozilla`, `google`, `jetbrains`), check exact/substring token match or bounded Levenshtein distance `<= 2` on tokens of length `>= 5` (so `"brover"` matches `"rover"` and `"thunderboard"` matches `"thunderbird"`, while `"chrome_crashpad"` is explicitly excluded).
- `collect_linux_desktop_state(captured_region)`:
  1. Scan `/proc/<pid>/{status,comm,cmdline}` filtered to current `Uid:` (`/proc/self/status`) to populate `running_apps` in `< 2 ms`.
  2. Query AT-SPI via bounded `gdbus` calls (caching `org.a11y.Bus.GetAddress` in `OnceLock<Option<String>>`, running with a `250 ms` wall-clock budget, skipping `gnome-shell`/`xdg-desktop-portal*`/`gjs`/`palito-dive`) to populate `windows` (`Name`, `GetState`, `Component.GetExtents`) and merge any AT-SPI `app_name` into `running_apps`. If `RegionRect` is `(0, 0, w, h)` while `ScreenSize` has multi-monitor offsets, treat `showing && !minimized && bounds.width > 0 && bounds.height > 0` intersecting `captured_region` (or `captured_region.x == 0.0 && captured_region.y == 0.0 && bounds.x >= 0 && bounds.x < captured_region.width as i32`) as `on_captured_region`.
- `WaylandAdapter::desktop_state`: return `Some(collect_linux_desktop_state(self.current_region()))` **only** when `self.portal.is_some()` (live desktop session); return `None` in offline unit-test instances.

- [ ] **Step 4: Run test to verify it passes**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test os_state_tests`
Expected: PASS (`4 passed; 0 failed`).

- [ ] **Step 5: Commit**

```bash
git add src/os/state.rs src/os/mod.rs src/os/wayland.rs tests/os_state_tests.rs
git commit -m "Add DesktopStateSnapshot and Linux AT-SPI + /proc state collector"
```

---

### Task 2: Pure State-First Strategy Synthesizer (`src/strategy.rs`)

**Files:**
- Create: `src/strategy.rs`
- Modify: `src/lib.rs`
- Test: `tests/strategy_tests.rs`

**Interfaces:**
- Consumes: `crate::os::{DesktopStateSnapshot, DesktopWindowInfo}` (or standalone lightweight view traits/types once Task 1 lands; if implemented sequentially after Task 1, import `DesktopStateSnapshot` directly from `crate::os`).
- Produces (in `crate::strategy`):
  - `#[derive(Debug, Clone, PartialEq, Eq)] pub enum TargetAppStatus { ActiveOnScreen, VisibleUnfocused, MinimizedOrOffScreen, NotRunning }`
  - `#[derive(Debug, Clone, PartialEq, Eq)] pub enum TaskIntent { OpenApp { app_query: String }, CloseApp { app_query: String }, Other }`
  - `#[derive(Debug, Clone, PartialEq, Eq)] pub struct StrategyPlan { pub intent: TaskIntent, pub target_status: Option<TargetAppStatus>, pub active_other_app: Option<String>, pub planner_guidance: String }`
  - `pub fn extract_task_intent(instruction: &str) -> TaskIntent`
  - `pub fn build_strategy_plan(instruction: &str, state: Option<&DesktopStateSnapshot>) -> StrategyPlan`
  - `pub fn is_goal_satisfied_by_state(plan: &StrategyPlan, state: &DesktopStateSnapshot) -> bool`
  - `pub fn is_safe_to_send_window_close_shortcut(plan: &StrategyPlan, state: Option<&DesktopStateSnapshot>) -> bool`

- [ ] **Step 1: Write failing unit tests in `tests/strategy_tests.rs`**

```rust
use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, WindowBounds};
use palito_dive::strategy::{
    TargetAppStatus, TaskIntent, build_strategy_plan, extract_task_intent,
    is_goal_satisfied_by_state, is_safe_to_send_window_close_shortcut,
};

#[test]
fn test_extract_task_intent_distinguishes_app_lifecycle_from_urls_and_tabs() {
    assert_eq!(
        extract_task_intent("Open Google Chrome."),
        TaskIntent::OpenApp { app_query: "Google Chrome".into() }
    );
    assert_eq!(
        extract_task_intent("Close Rust Brover."),
        TaskIntent::CloseApp { app_query: "Rust Brover".into() }
    );
    assert_eq!(extract_task_intent("Open a new tab."), TaskIntent::Other);
    assert_eq!(
        extract_task_intent("Go to wikipedia.org and search for Rust."),
        TaskIntent::Other
    );
    assert_eq!(extract_task_intent("Close the current tab."), TaskIntent::Other);
}

#[test]
fn test_strategy_for_minimized_chrome_forbids_blind_close_shortcut_and_plans_unminimize_or_dock_quit() {
    let snap = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into(), "Google Chrome".into()],
        windows: vec![
            DesktopWindowInfo {
                app_name: "GNOME Terminal".into(),
                title: "loterio@workstation:~".into(),
                active: true,
                minimized: false,
                showing: true,
                bounds: Some(WindowBounds { x: 0, y: 0, width: 3840, height: 2160 }),
                on_captured_region: true,
            },
            DesktopWindowInfo {
                app_name: "Google Chrome".into(),
                title: "YouTube - Google Chrome".into(),
                active: false,
                minimized: true,
                showing: false,
                bounds: None,
                on_captured_region: false,
            },
        ],
    };

    let strat = build_strategy_plan("Close Google Chrome.", Some(&snap));
    assert_eq!(strat.target_status, Some(TargetAppStatus::MinimizedOrOffScreen));
    assert_eq!(strat.active_other_app.as_deref(), Some("GNOME Terminal"));
    assert!(
        !is_safe_to_send_window_close_shortcut(&strat, Some(&snap)),
        "must NEVER send Alt+F4/Ctrl+Q when GNOME Terminal is the active window!"
    );
    assert!(!is_goal_satisfied_by_state(&strat, &snap));
    let g = strat.planner_guidance.to_ascii_lowercase();
    assert!(g.contains("minimized") || g.contains("off-screen"));
    assert!(g.contains("dock") || g.contains("taskbar"));
}

#[test]
fn test_strategy_marks_close_satisfied_only_when_app_absent_from_snapshot() {
    let open_snap = DesktopStateSnapshot {
        running_apps: vec!["Google Chrome".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "Google Chrome".into(),
            title: "New Tab - Google Chrome".into(),
            active: true,
            minimized: false,
            showing: true,
            bounds: Some(WindowBounds { x: 0, y: 0, width: 3840, height: 2067 }),
            on_captured_region: true,
        }],
    };
    let closed_snap = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into()],
        windows: vec![],
    };

    let strat = build_strategy_plan("Close Google Chrome.", Some(&open_snap));
    assert_eq!(strat.target_status, Some(TargetAppStatus::ActiveOnScreen));
    assert!(is_safe_to_send_window_close_shortcut(&strat, Some(&open_snap)));
    assert!(!is_goal_satisfied_by_state(&strat, &open_snap));
    assert!(is_goal_satisfied_by_state(&strat, &closed_snap));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test strategy_tests`
Expected: FAIL with module `strategy` not found.

- [ ] **Step 3: Implement `src/strategy.rs` and export `pub mod strategy;` in `src/lib.rs`**

Key logic:
- `extract_task_intent`: strips leading verb (`open`/`launch`/`start` vs `close`/`quit`/`exit`) and trailing punctuation, strips optional leading article (`the`), returns `Other` for multi-clause (`" and "`, `" then "`), URLs (`.com`/`.org`/`http`), browser tabs (`tab`/`tabs`), overlays/annotations, menus/popups, or relative pronouns without concrete app name (`"the last program"` unless resolved after contextual expansion — parse contextual `(Previous completed instruction: "Open <App>")` so `"Close the last program. (Previous completed instruction: \"Open Mozilla Thunderbird\")"` resolves to `CloseApp { app_query: "Mozilla Thunderbird" }`!).
- `build_strategy_plan`:
  - Classifies `target_status`:
    - `!state.is_app_running(app)` -> `NotRunning`
    - Matching window has `active && !minimized && on_captured_region` -> `ActiveOnScreen`
    - Matching window has `!minimized && showing && on_captured_region` -> `VisibleUnfocused`
    - Otherwise (`minimized`, `!on_captured_region`, or running process with no visible window on captured monitor) -> `MinimizedOrOffScreen`
  - Emits explicit step-by-step `planner_guidance`:
    - `CloseApp` + `MinimizedOrOffScreen`: `"STRATEGY: '<app>' is running but MINIMIZED or on another monitor (active window is '<other>'). Step 1: click '<app>' icon on the taskbar/dock to restore and focus it (do NOT click top-right X or press Alt+F4/Ctrl+Q yet). Step 2: once '<app>' is focused on screen, quit it with Ctrl+Q."`
    - `CloseApp` + `VisibleUnfocused`: `"STRATEGY: '<app>' is visible on screen behind/beside '<other>' (unfocused). Click '<app>' window or its 'X' close button to focus/close it before using keyboard shortcuts."`
    - `CloseApp` + `ActiveOnScreen`: `"STRATEGY: '<app>' is currently ACTIVE and focused on screen. Close/quit it via action=\"key_press\" text=\"Ctrl+Q\" (or click its window 'X' button)."`
- `is_safe_to_send_window_close_shortcut`:
  - When `state` is `None`: `true` (preserves legacy visual fallback).
  - When `state` is `Some(snap)`:
    - If `snap.active_window()` is `Some(win)`: returns `app_names_match(&win.app_name, app_query) || app_names_match(&win.title, app_query)`.
    - If `snap.windows.is_empty()` and `snap.is_app_running(app_query)` (e.g. JVM/non-AT-SPI app like `RustRover` where AT-SPI saw no competing active window): returns `true`.
    - Otherwise returns `false`.

- [ ] **Step 4: Run test to verify it passes**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test strategy_tests`
Expected: PASS (`3 passed; 0 failed`).

- [ ] **Step 5: Commit**

```bash
git add src/strategy.rs src/lib.rs tests/strategy_tests.rs
git commit -m "Add state-first TaskIntent and StrategyPlan synthesizer"
```

---

### Task 3: Integrate State Mapping, Minimized-Close Strategy, and Ground-Truth Verification into `DiveSession`

**Files:**
- Modify: `src/agent.rs`
- Test: `tests/dive_loop_tests.rs`

**Interfaces:**
- Consumes: `OsAdapter::desktop_state`, `DesktopStateSnapshot`, `crate::strategy::{StrategyPlan, TargetAppStatus, TaskIntent, build_strategy_plan, is_goal_satisfied_by_state, is_safe_to_send_window_close_shortcut}`
- Produces:
  - `pub fn build_planner_request_with_state(instruction: &str, frame: &CapturedFrame, history: &[ActionSchema], vision_capable: bool, custom_instructions: Option<&str>, desktop_state: Option<&DesktopStateSnapshot>) -> AgentResult<LlmRequest>`
  - State-verified `DiveSession::run_instruction_with_cancel`

- [ ] **Step 1: Write failing integration tests in `tests/dive_loop_tests.rs` covering all Review Focus scenarios**

Add 3 end-to-end `DiveSession` tests in `tests/dive_loop_tests.rs`:
1. `test_close_app_ignores_large_popup_pixel_diff_while_desktop_state_shows_app_still_running`:
   - `Close Google Chrome.` where Step 0 clicks `(946, 8)` opening GNOME Quick Settings (`40%` of pixels change — `frame_diff = 0.40 >= 0.25`!), while `desktop_state()` STILL reports `Google Chrome` running and `active: true`.
   - Asserts `DiveSession` does **NOT** stop after Step 0 with a false `"Done."`; instead Step 1 escalates to `Ctrl+Q` / `Alt+F4`, closes Chrome in `desktop_state()`, and only THEN returns `SessionStopReason::Completed`!
2. `test_close_minimized_app_restores_from_dock_before_quitting_and_never_closes_active_terminal`:
   - `GNOME Terminal` is `active: true` on screen; `Google Chrome` is `minimized: true` (`on_captured_region: false`).
   - If `Alt+F4` or `Ctrl+Q` were injected while `GNOME Terminal` is active, the mock OS sets `terminal_killed = true`!
   - Step 0: Planner (guided by `StrategyPlan`) or `DiveSession` clicks `"Google Chrome icon on the taskbar/dock"` -> mock OS unminimizes Chrome and sets `Google Chrome` `active: true`.
   - Step 1: `DiveSession` quits Chrome via `Ctrl+Q` / `Alt+F4` -> mock OS removes `Google Chrome` from `running_apps` & `windows`.
   - Asserts `report.stop_reason == Completed`, `!terminal_killed`, and Chrome is closed!
3. `test_close_already_not_running_app_completes_in_zero_steps_without_sending_alt_f4`:
   - `desktop_state()` reports `running_apps = ["GNOME Terminal"]` (Chrome is NOT running).
   - Running `"Close Google Chrome."` returns `Completed` in `0` steps with `0` injected actions (`recorded_actions().is_empty()`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test dive_loop_tests`
Expected: FAIL on all 3 new state-aware `DiveSession` tests.

- [ ] **Step 3: Implement state-first loop & ground-truth verification in `src/agent.rs`**

Key wiring in `src/agent.rs`:
1. Query `let desktop_state = self.os.desktop_state();` at the start of every step in `DiveSession::run_instruction_inner` and log `[DEBUG] [step {step}] desktop state: ...` when `self.debug` is enabled.
2. Build `let strategy = build_strategy_plan(planner_instruction, desktop_state.as_ref());`.
3. **Ground-Truth State Completion Check (before calling Planner)**:
   - If `let Some(ref snap) = desktop_state` and `matches!(strategy.intent, TaskIntent::OpenApp { .. } | TaskIntent::CloseApp { .. })`:
     - If `is_goal_satisfied_by_state(&strategy, snap)`:
       Return `Ok(self.finish_report(SessionStopReason::Completed, history, trajectory_path, session_start))` immediately! (Handles both already-closed apps in `0` steps AND post-action verified completion without an extra `2s` Planner round-trip!)
4. **Inject State & Strategy into `Planner`**:
   - Pass `desktop_state.as_ref()` from `DiveSession` through a thread-safe slot on `Planner` (or optional `Planner::plan_with_state` default trait method delegating to `plan` so existing `Planner` mocks need zero boilerplate, implemented on `UnifiedSingleModelAgent` via `build_planner_request_with_state`!).
   - In `build_planner_request_with_state`, append `Desktop state: {}\n{}\n` (`snap.format_for_planner()` + `strategy.planner_guidance`) right after `Screen frame:`.
   - Also allow dock click on `CloseApp` when `strategy.target_status == Some(TargetAppStatus::MinimizedOrOffScreen)` (update Rule 2 so clicking a minimized app's dock icon to restore/focus it is explicitly permitted when `MinimizedOrOffScreen`).
5. **State-Guarded Close Escalation & Disable Blind `frame_diff >= 25%` Shortcut When State Exists**:
   - When `desktop_state.is_some()` and `matches!(strategy.intent, TaskIntent::CloseApp { .. })`:
     - **Disable** the blind `window_closed_transition_seen` (`frame_diff >= 0.25`) completion shortcut — completion is decided strictly by `is_goal_satisfied_by_state(&strategy, snap)`!
     - If `strategy.target_status == Some(TargetAppStatus::MinimizedOrOffScreen)` and `!is_safe_to_send_window_close_shortcut(&strategy, desktop_state.as_ref())`:
       - Never rewrite `done` or `click` to `Alt+F4` / `Ctrl+Q` while another app is active! If Planner tries `done` or `key_press` `Alt+F4`/`Ctrl+Q` while minimized/unfocused, rewrite to `action = "click"`, `target_desc = format!("{app_query} application icon on the taskbar/dock")` to restore and focus `<App>` first!
     - Once `is_safe_to_send_window_close_shortcut(&strategy, desktop_state.as_ref())` IS `true` on `CloseApp`:
       - When `desktop_state.is_some()`, prefer **`Ctrl+Q`** before `Alt+F4` on keyboard escalation (`Ctrl+Q` -> `Alt+F4`), because `Ctrl+Q` cleanly quits multi-window browsers/apps (Chrome, Firefox, Thunderbird, GTK apps) across all monitors, whereas `Alt+F4` only closes one window! When `desktop_state.is_none()`, keep the existing `Alt+F4` -> `Ctrl+Q` order so legacy visual-only tests remain unchanged.

- [ ] **Step 4: Run full unit tests, release build, and 7-phase Skydive benchmark**

Run:
```bash
python3 -m unittest discover -s tests/python -p "test_*.py" -v
BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test -q
BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo build --release --features "live cuda"
python3 scripts/run_live_eval.py \
  --suite all \
  --backend headless-cdp \
  --manifest /tmp/opencode/live-voice-cuda-palito.toml \
  --binary ./target/release/palito-dive \
  --out /tmp/opencode/skydive-pr14.json
```
Expected: `27/27` Python tests pass, all Rust tests pass with `0` warnings, and `/tmp/opencode/skydive-pr14.json` reports `"score": 100, "passed": true, "repeated_click_loops": 0`.

- [ ] **Step 5: Commit**

```bash
git add src/agent.rs tests/dive_loop_tests.rs
git commit -m "Integrate desktop state mapping, minimized-app close strategy, and state verification"
```
