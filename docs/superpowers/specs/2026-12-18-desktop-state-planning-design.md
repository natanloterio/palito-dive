# Desktop State Mapping & State-First Strategy Planning Design

## Intent & Why
`palito-dive` previously made single-step reactive decisions from one captured monitor screenshot (`capture_frame()`) and inferred window open/close completion from raw `frame_diff` pixel ratios (`>= 25%`). On multi-monitor (`6840x2474` across 3 displays) and multi-window desktops, this caused two critical failures:
1. Opening or closing a desktop popup (e.g. GNOME Quick Settings changing `>= 25%` of pixels) falsely triggered `"Done."` while the target application (`Google Chrome`) remained running.
2. Minimized, unfocused, or off-monitor applications had no explicit multi-step strategy (e.g. unminimizing/focusing or right-clicking the dock icon to Quit before closing), because the planner assumed the target window was maximized on the captured screen.

## Goals, Non-Goals, and Anti-Goals
- **Goals**:
  - Collect a real-time `DesktopStateSnapshot` (`running_apps`, `windows` with `{app_name, title, active, minimized, showing, bounds, on_captured_region}`) before step 0 and after every executed action.
  - Inject concise desktop state + explicit state-driven strategy rules into `Planner` requests so the agent adapts to `active`, `unfocused`, `minimized`, `off-monitor`, and `not_running` target states.
  - Replace blind pixel-diff (`frame_diff >= 25%`) completion shortcuts on app open/close instructions with **ground-truth `DesktopStateSnapshot` verification** whenever OS desktop state is available (`snapshot.is_authoritative()`).
- **Non-Goals**:
  - Adding new Cargo crate dependencies or Python runtime helpers.
- **Anti-Goals**:
  - Never report `Completed` (`"Done."`) on `"Close <App>"` while `<App>` is still present in `DesktopStateSnapshot`.
  - Never blindly send `Alt+F4` when a *different* application window is marked `active = true` in `DesktopStateSnapshot` (which would close the wrong user window).

## Constraints
- 100% pure Rust in-process runtime, `0` new Cargo dependencies, `0` compiler warnings.
- Must preserve `100/100 [PASS]` on the 7-phase Skydive parity benchmark (`headless-cdp`, where `BridgeOsAdapter` has no host desktop state and seamlessly falls back to visual mode).
- Never mutate OS default audio devices (`pactl`/`wpctl`) and never auto-start the live `palito-dive` daemon without explicit user authorization.

## Approaches Considered
1. **Option A — 100% Human GUI Actions + Real OS State Mapping & Verification (Selected)**:
   - Read real desktop state (`AT-SPI` + `/proc` on Linux Wayland/X11, `Bridge`/mock hooks for tests) to map windows/processes before planning and verify post-conditions after each action, while executing all actions strictly via human pointer/keyboard input (`right_click` dock → *Quit*, click dock to unminimize/focus → `Ctrl+Q` / `Alt+F4`, click `'X'`).
   - *Trade-off*: Slightly slower than `kill`/`SIGTERM`, but 100% faithful to human-like Skydive GUI automation (triggers normal app save/session-restore hooks and works uniformly with visual grounding).
2. **Option B — Hybrid Native OS Lifecycle Calls (`kill` / `gtk-launch` / WM DBus)**:
   - Bypass GUI interaction for app open/close via process signals or `.desktop` spawning.
   - *Trade-off*: Fast for open/close, but bypasses GUI dialogs (unsaved work prompts) and diverges from pure vision/input desktop control.
3. **Option C — Pure Vision Screenshot-Only Heuristics**:
   - Try to infer dock running-indicator dots from downscaled `1024x576` screenshots.
   - *Trade-off*: Impossible to reliably distinguish multi-monitor windows, background processes, or tiny 3-pixel dock dots at `1024x576`; rejected.

## Architecture & Key Rules
1. **`DesktopStateSnapshot` (`src/os/state.rs` + `OsAdapter::desktop_state(&self) -> Option<DesktopStateSnapshot>`)**:
   - **Linux Collector**: Combines `/proc/<pid>/comm` + `/proc/<pid>/cmdline` (fast `< 2 ms` pure-stdlib scan of user GUI processes like `chrome`, `firefox`, `thunderbird`, `rustrover`, `code`, `vivaldi`, `brave`, `slack`, `nautilus`, `gnome-terminal`, etc.) with `AT-SPI` (`gdbus` / `org.a11y.Bus` window enumeration bounded by a tight timeout) to capture window titles, `active`, `minimized` (`ATSPI_STATE_ICONIFIED` or `!showing`), `bounds`, and whether the window intersects the captured `RegionRect`.
2. **State-First Strategy Planner (`src/agent.rs`)**:
   - Before step 0 and on every step, `DiveSession` queries `os.desktop_state()` and formats a compact `Desktop state:` summary into the `Planner` prompt alongside a `Target app state` diagnosis when the instruction names an application:
     - **Close `<App>` when `not_running`**: Complete immediately (`Completed`, `0` wasted clicks).
     - **Close `<App>` when `active` & visible on captured monitor**: Close via `Ctrl+Q` (quits entire app cleanly, avoiding multi-window leftovers) or `'X'` / `Alt+F4`, then verify `<App>` disappears from `DesktopStateSnapshot`.
     - **Close `<App>` when `minimized`, `unfocused`, or `off-monitor`**: Strategy Step 1 brings `<App>` to focus (click `<App>`'s dock icon or right-click dock icon → *"Quit"*); once `<App>` becomes `active` in `DesktopStateSnapshot`, Strategy Step 2 sends `Ctrl+Q` / `Alt+F4` — **never** sending `Alt+F4`/`Ctrl+Q` while another app owns focus!
     - **Open `<App>`**: Only complete when `DesktopStateSnapshot` shows `<App>` running with a visible (`!minimized`) window (or visual fallback when `desktop_state()` is `None`).
3. **Ground-Truth Post-Condition Verifier (`src/agent.rs`)**:
   - When `DesktopStateSnapshot` is present (`Some(snap)`):
     - Disables the blind `frame_diff >= 25%` `close-window guard` when `<App>` is still running in `snap`! So opening/closing GNOME Quick Settings (`diff = 28%`) while Chrome is still running **never** triggers a false `"Done."`.
     - Conversely, as soon as `snap` confirms `<App>` has `0` windows and `0` running app processes after a close action, completes immediately with ground-truth certainty.
