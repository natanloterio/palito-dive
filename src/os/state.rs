//! Real-time desktop state snapshot (`DesktopStateSnapshot`), fuzzy/phonetic
//! application name matching, and Linux `/proc` + AT-SPI `gdbus` collector.

use crate::os::RegionRect;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
#[cfg(target_os = "linux")]
use std::process::{Command, Stdio};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

/// AT-SPI state bit for an active (focused) top-level window.
pub const ATSPI_STATE_ACTIVE: u32 = 1 << 1;
/// AT-SPI state bit for an iconified (minimized) window.
pub const ATSPI_STATE_ICONIFIED: u32 = 1 << 12;
/// AT-SPI state bit for a window currently showing on screen.
pub const ATSPI_STATE_SHOWING: u32 = 1 << 25;

/// Screen-space bounding rectangle for a desktop window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Metadata for a single top-level desktop window reported by the OS accessibility bus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopWindowInfo {
    pub app_name: String,
    pub title: String,
    pub active: bool,
    pub minimized: bool,
    pub showing: bool,
    pub bounds: Option<WindowBounds>,
    pub on_captured_region: bool,
}

/// Snapshot of currently running user GUI applications and top-level windows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopStateSnapshot {
    pub running_apps: Vec<String>,
    pub windows: Vec<DesktopWindowInfo>,
}

impl DesktopStateSnapshot {
    /// Returns `true` if any running application or top-level window matches `query`.
    pub fn is_app_running(&self, query: &str) -> bool {
        if self
            .running_apps
            .iter()
            .any(|app| app_names_match(app, query))
        {
            return true;
        }
        self.windows.iter().any(|w| {
            app_names_match(&w.app_name, query)
                || (!w.title.is_empty() && app_names_match(&w.title, query))
        })
    }

    /// Returns all top-level windows whose application name or title matches `query`.
    pub fn matching_windows(&self, query: &str) -> Vec<&DesktopWindowInfo> {
        self.windows
            .iter()
            .filter(|w| {
                app_names_match(&w.app_name, query)
                    || (!w.title.is_empty() && app_names_match(&w.title, query))
            })
            .collect()
    }

    /// Returns the currently active (focused) window, if one is reported.
    pub fn active_window(&self) -> Option<&DesktopWindowInfo> {
        self.windows.iter().find(|w| w.active)
    }

    /// Format a compact, planner-friendly summary of running apps and windows.
    pub fn format_for_planner(&self) -> String {
        let mut lines = Vec::new();
        if self.running_apps.is_empty() {
            lines.push("Running apps: (none)".to_string());
        } else {
            lines.push(format!("Running apps: {}", self.running_apps.join(", ")));
        }

        if let Some(active) = self.active_window() {
            let loc = if active.on_captured_region {
                "on-screen"
            } else {
                "off-monitor"
            };
            lines.push(format!(
                "Active window: {} — \"{}\" ({loc})",
                active.app_name, active.title
            ));
        }

        if !self.windows.is_empty() {
            lines.push("Windows:".to_string());
            for win in self.windows.iter().take(12) {
                let state = if win.active {
                    "active"
                } else if win.minimized {
                    "minimized"
                } else if !win.showing {
                    "hidden"
                } else {
                    "unfocused"
                };
                let loc = if win.on_captured_region {
                    "on-screen"
                } else {
                    "off-monitor"
                };
                lines.push(format!(
                    "- {}: \"{}\" [{state}, {loc}]",
                    win.app_name, win.title
                ));
            }
        }

        lines.join("\n")
    }
}

/// Decode the low 32 bits of an AT-SPI `GetState` bitset into `(active, minimized, showing)`.
pub fn parse_atspi_state_bits(low_bits: u32) -> (bool, bool, bool) {
    let active = (low_bits & ATSPI_STATE_ACTIVE) != 0;
    let minimized = (low_bits & ATSPI_STATE_ICONIFIED) != 0;
    let showing = (low_bits & ATSPI_STATE_SHOWING) != 0;
    (active, minimized, showing)
}

/// Returns `true` when `bounds` has non-zero area and overlaps `region`.
pub fn bounds_intersect_region(bounds: WindowBounds, region: RegionRect) -> bool {
    if bounds.width == 0 || bounds.height == 0 || region.width <= 0.0 || region.height <= 0.0 {
        return false;
    }
    let bx0 = bounds.x as f64;
    let by0 = bounds.y as f64;
    let bx1 = bx0 + bounds.width as f64;
    let by1 = by0 + bounds.height as f64;

    let rx0 = region.x;
    let ry0 = region.y;
    let rx1 = region.x + region.width;
    let ry1 = region.y + region.height;

    bx0 < rx1 && bx1 > rx0 && by0 < ry1 && by1 > ry0
}

/// Map a Linux `/proc/<pid>/comm` and `/proc/<pid>/cmdline` pair to a canonical human-readable
/// GUI application name, filtering out browser/Electron helper subprocesses and crash handlers.
pub fn parse_proc_gui_app_name(comm: &str, cmdline: &str) -> Option<String> {
    let comm_lc = comm.trim().to_ascii_lowercase();
    let cmd_clean = cmdline.replace('\0', " ");
    let cmd_lc = cmd_clean.trim().to_ascii_lowercase();

    if comm_lc.is_empty() && cmd_lc.is_empty() {
        return None;
    }

    const IGNORED_SUBSTRINGS: &[&str] = &[
        "--type=renderer",
        "--type=gpu-process",
        "--type=utility",
        "--type=zygote",
        "--type=broker",
        "--type=ppapi",
        "-contentproc",
        "crashpad",
        "crashhelper",
        "palito-dive",
    ];

    for marker in IGNORED_SUBSTRINGS {
        if comm_lc.contains(marker) || cmd_lc.contains(marker) {
            return None;
        }
    }

    let exe_basename = cmd_clean
        .split_whitespace()
        .next()
        .and_then(|first| first.rsplit('/').next())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if let Some(canonical) = canonical_gui_app_from_bin(&comm_lc)
        .or_else(|| canonical_gui_app_from_bin(&exe_basename))
    {
        return Some(canonical.to_string());
    }

    // JetBrains IDEs can appear under a `java` comm with the IDE name in the command line.
    if comm_lc == "java" || exe_basename == "java" {
        if cmd_lc.contains("rustrover") {
            return Some("RustRover".to_string());
        }
        if cmd_lc.contains("intellij") || cmd_lc.contains("idea") {
            return Some("IntelliJ IDEA".to_string());
        }
        if cmd_lc.contains("pycharm") {
            return Some("PyCharm".to_string());
        }
        if cmd_lc.contains("clion") {
            return Some("CLion".to_string());
        }
    }

    None
}

fn canonical_gui_app_from_bin(bin: &str) -> Option<&'static str> {
    match bin {
        "chrome"
        | "google-chrome"
        | "google-chrome-stable"
        | "google-chrome-beta"
        | "google-chrome-unstable"
        | "chromium"
        | "chromium-browser" => Some("Google Chrome"),
        "firefox" | "firefox-bin" | "firefox-esr" => Some("Mozilla Firefox"),
        "thunderbird" | "thunderbird-bin" => Some("Mozilla Thunderbird"),
        "rustrover" | "rustrover.sh" => Some("RustRover"),
        "idea" | "idea.sh" => Some("IntelliJ IDEA"),
        "pycharm" | "pycharm.sh" => Some("PyCharm"),
        "clion" | "clion.sh" => Some("CLion"),
        "code" | "code-insiders" => Some("Visual Studio Code"),
        "vivaldi-bin" | "vivaldi" => Some("Vivaldi"),
        "brave" | "brave-browser" => Some("Brave"),
        "slack" => Some("Slack"),
        "gnome-terminal-server" | "gnome-terminal" => Some("Terminal"),
        "kgx" => Some("Console"),
        "ptyxis" => Some("Ptyxis"),
        "alacritty" => Some("Alacritty"),
        "kitty" => Some("Kitty"),
        "wezterm-gui" => Some("WezTerm"),
        "nautilus" => Some("Files"),
        "spotify" => Some("Spotify"),
        "discord" => Some("Discord"),
        "obs" => Some("OBS Studio"),
        "vlc" => Some("VLC"),
        "gimp" => Some("GIMP"),
        "libreoffice" | "soffice.bin" => Some("LibreOffice"),
        other if other.starts_with("gimp-") => Some("GIMP"),
        _ => None,
    }
}

/// Fuzzy + phonetic application name matcher supporting vendor prefixes, aliases, and
/// Whisper STT transcription errors (e.g. `"Rust Brover"` -> `"rustrover"`,
/// `"Mozilla Thunderboard"` -> `"thunderbird"`).
pub fn app_names_match(candidate: &str, query: &str) -> bool {
    let cand_lc = candidate.trim().to_ascii_lowercase();
    let query_lc = query.trim().to_ascii_lowercase();
    if cand_lc.is_empty() || query_lc.is_empty() {
        return false;
    }

    // Explicitly exclude crashpad/crashhelper processes from matching real applications.
    if cand_lc.contains("crashpad")
        || cand_lc.contains("crashhelper")
        || query_lc.contains("crashpad")
        || query_lc.contains("crashhelper")
    {
        return false;
    }

    let cand_tokens = normalize_app_tokens(&cand_lc);
    let query_tokens = normalize_app_tokens(&query_lc);
    if cand_tokens.is_empty() || query_tokens.is_empty() {
        return false;
    }

    let cand_joined = cand_tokens.concat();
    let query_joined = query_tokens.concat();

    if cand_joined == query_joined {
        return true;
    }

    if cand_joined.len() >= 5
        && query_joined.len() >= 5
        && levenshtein_distance(&cand_joined, &query_joined) <= 2
    {
        return true;
    }

    // Check if every token of the shorter name matches a token in the longer name
    // (either exact or bounded Levenshtein distance <= 2 for tokens of length >= 5).
    let (shorter, longer) = if query_tokens.len() <= cand_tokens.len() {
        (&query_tokens, &cand_tokens)
    } else {
        (&cand_tokens, &query_tokens)
    };

    if shorter
        .iter()
        .all(|s| longer.iter().any(|l| tokens_similar(s, l)))
    {
        return true;
    }

    // Handle compound vs multi-token names like `"rustrover"` vs `"Rust Brover"` where
    // the joined form of one side is contained in or fuzzy-matches a token of the other.
    if query_joined.len() >= 5 && cand_tokens.iter().any(|t| tokens_similar(t, &query_joined)) {
        return true;
    }
    if cand_joined.len() >= 5 && query_tokens.iter().any(|t| tokens_similar(t, &cand_joined)) {
        return true;
    }

    false
}

fn normalize_app_tokens(input: &str) -> Vec<String> {
    const VENDOR_PREFIXES: &[&str] = &["mozilla", "google", "jetbrains"];

    let raw: Vec<String> = input
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    let stripped: Vec<String> = raw
        .iter()
        .filter(|t| !VENDOR_PREFIXES.contains(&t.as_str()))
        .cloned()
        .collect();

    if stripped.is_empty() { raw } else { stripped }
}

fn tokens_similar(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.len() >= 5 && b.len() >= 5 {
        if a.contains(b) || b.contains(a) {
            return true;
        }
        return levenshtein_distance(a, b) <= 2;
    }
    false
}

fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let m = a_bytes.len();
    let n = b_bytes.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ac) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_bytes.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

/// Collect a live desktop state snapshot on Linux by combining a fast `/proc` user GUI
/// process scan with a bounded (`250 ms` budget) AT-SPI `gdbus` window enumeration.
///
/// On non-Linux hosts, returns an empty `DesktopStateSnapshot`.
pub fn collect_linux_desktop_state(captured_region: RegionRect) -> DesktopStateSnapshot {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = captured_region;
        DesktopStateSnapshot::default()
    }

    #[cfg(target_os = "linux")]
    {
        let mut running_apps = scan_proc_running_gui_apps();
        let windows = collect_atspi_windows(captured_region, &mut running_apps);
        DesktopStateSnapshot {
            running_apps: running_apps.into_iter().collect(),
            windows,
        }
    }
}

#[cfg(target_os = "linux")]
fn current_uid_from_proc() -> Option<u32> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_uid_from_proc_status(&status)
}

#[cfg(target_os = "linux")]
fn parse_uid_from_proc_status(status: &str) -> Option<u32> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            return rest.split_whitespace().next()?.parse::<u32>().ok();
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn scan_proc_running_gui_apps() -> BTreeSet<String> {
    let mut apps = BTreeSet::new();
    let Some(my_uid) = current_uid_from_proc() else {
        return apps;
    };
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return apps;
    };

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let pid_dir = entry.path();
        let Ok(status) = std::fs::read_to_string(pid_dir.join("status")) else {
            continue;
        };
        if parse_uid_from_proc_status(&status) != Some(my_uid) {
            continue;
        }
        let Ok(comm) = std::fs::read_to_string(pid_dir.join("comm")) else {
            continue;
        };
        let cmdline_bytes = std::fs::read(pid_dir.join("cmdline")).unwrap_or_default();
        let cmdline = String::from_utf8_lossy(&cmdline_bytes);
        if let Some(app_name) = parse_proc_gui_app_name(&comm, &cmdline) {
            apps.insert(app_name);
        }
    }

    apps
}

#[cfg(target_os = "linux")]
static ATSPI_BUS_ADDRESS: OnceLock<Option<String>> = OnceLock::new();

#[cfg(target_os = "linux")]
fn cached_atspi_bus_address(deadline: Instant) -> Option<&'static str> {
    ATSPI_BUS_ADDRESS
        .get_or_init(|| {
            let output = run_gdbus_bounded(
                &[
                    "call",
                    "--session",
                    "--dest",
                    "org.a11y.Bus",
                    "--object-path",
                    "/org/a11y/bus",
                    "--method",
                    "org.a11y.Bus.GetAddress",
                ],
                deadline,
            )?;
            parse_gdbus_quoted_string(&output)
        })
        .as_deref()
}

#[cfg(target_os = "linux")]
fn run_gdbus_bounded(args: &[&str], deadline: Instant) -> Option<String> {
    if Instant::now() >= deadline {
        return None;
    }

    let mut child = Command::new("gdbus")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let output = child.wait_with_output().ok()?;
                return String::from_utf8(output.stdout).ok();
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn should_skip_atspi_app(app_name: &str) -> bool {
    let lc = app_name.trim().to_ascii_lowercase();
    lc.is_empty()
        || lc == "gnome-shell"
        || lc.starts_with("xdg-desktop-portal")
        || lc == "gjs"
        || lc == "palito-dive"
        || lc == "mutter-x11-frames"
}

#[cfg(target_os = "linux")]
fn collect_atspi_app_windows(
    bus_addr: &str,
    app_bus: &str,
    app_path: &str,
    captured_region: RegionRect,
    deadline: Instant,
) -> Option<(String, Vec<DesktopWindowInfo>)> {
    if Instant::now() >= deadline {
        return None;
    }
    let name_raw = run_gdbus_bounded(
        &[
            "call",
            "--address",
            bus_addr,
            "--dest",
            app_bus,
            "--object-path",
            app_path,
            "--method",
            "org.freedesktop.DBus.Properties.Get",
            "org.a11y.atspi.Accessible",
            "Name",
        ],
        deadline,
    )?;

    let app_name = parse_gdbus_quoted_string(&name_raw)?;
    if should_skip_atspi_app(&app_name) {
        return None;
    }

    let Some(win_children_raw) = run_gdbus_bounded(
        &[
            "call",
            "--address",
            bus_addr,
            "--dest",
            app_bus,
            "--object-path",
            app_path,
            "--method",
            "org.a11y.atspi.Accessible.GetChildren",
        ],
        deadline,
    ) else {
        return Some((app_name, Vec::new()));
    };

    let mut windows = Vec::new();
    for (win_bus, win_path) in parse_atspi_child_refs(&win_children_raw) {
        if Instant::now() >= deadline {
            break;
        }
        let title = run_gdbus_bounded(
            &[
                "call",
                "--address",
                bus_addr,
                "--dest",
                &win_bus,
                "--object-path",
                &win_path,
                "--method",
                "org.freedesktop.DBus.Properties.Get",
                "org.a11y.atspi.Accessible",
                "Name",
            ],
            deadline,
        )
        .and_then(|raw| parse_gdbus_quoted_string(&raw))
        .unwrap_or_default();

        let (active, minimized, showing) = run_gdbus_bounded(
            &[
                "call",
                "--address",
                bus_addr,
                "--dest",
                &win_bus,
                "--object-path",
                &win_path,
                "--method",
                "org.a11y.atspi.Accessible.GetState",
            ],
            deadline,
        )
        .and_then(|raw| parse_atspi_state_low_bits(&raw))
        .map(parse_atspi_state_bits)
        .unwrap_or((false, false, false));

        let bounds = run_gdbus_bounded(
            &[
                "call",
                "--address",
                bus_addr,
                "--dest",
                &win_bus,
                "--object-path",
                &win_path,
                "--method",
                "org.a11y.atspi.Component.GetExtents",
                "0",
            ],
            deadline,
        )
        .and_then(|raw| parse_atspi_extents(&raw));

        let on_captured_region = if showing && !minimized {
            match bounds {
                Some(b) if b.width > 0 && b.height > 0 => {
                    bounds_intersect_region(b, captured_region)
                        || (captured_region.x == 0.0
                            && captured_region.y == 0.0
                            && b.x >= 0
                            && b.x < captured_region.width as i32)
                }
                _ => false,
            }
        } else {
            false
        };

        windows.push(DesktopWindowInfo {
            app_name: app_name.clone(),
            title,
            active,
            minimized,
            showing,
            bounds,
            on_captured_region,
        });
    }

    Some((app_name, windows))
}

#[cfg(target_os = "linux")]
fn collect_atspi_windows(
    captured_region: RegionRect,
    running_apps: &mut BTreeSet<String>,
) -> Vec<DesktopWindowInfo> {
    let deadline = Instant::now() + Duration::from_millis(400);
    let Some(bus_addr) = cached_atspi_bus_address(deadline) else {
        return Vec::new();
    };

    let Some(root_children_raw) = run_gdbus_bounded(
        &[
            "call",
            "--address",
            bus_addr,
            "--dest",
            "org.a11y.atspi.Registry",
            "--object-path",
            "/org/a11y/atspi/accessible/root",
            "--method",
            "org.a11y.atspi.Accessible.GetChildren",
        ],
        deadline,
    ) else {
        return Vec::new();
    };

    let app_refs = parse_atspi_child_refs(&root_children_raw);
    let mut windows = Vec::new();

    for batch in app_refs.chunks(8) {
        if Instant::now() >= deadline {
            break;
        }
        let batch_results: Vec<Option<(String, Vec<DesktopWindowInfo>)>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|(app_bus, app_path)| {
                        scope.spawn(move || {
                            collect_atspi_app_windows(
                                bus_addr,
                                app_bus,
                                app_path,
                                captured_region,
                                deadline,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().ok().flatten())
                    .collect()
            });

        for (app_name, app_windows) in batch_results.into_iter().flatten() {
            running_apps.insert(app_name);
            windows.extend(app_windows);
        }
    }

    windows
}

/// Parse a GLib GVariant quoted string from `gdbus call` output, supporting both
/// single-quoted (`'...'`) and double-quoted (`"..."`, used by GLib when the string
/// contains an apostrophe) literals with backslash escapes.
pub fn parse_gdbus_quoted_string(output: &str) -> Option<String> {
    let (quote_idx, quote) = output
        .char_indices()
        .find(|&(_, ch)| ch == '\'' || ch == '"')?;
    let mut result = String::new();
    let mut chars = output[quote_idx + quote.len_utf8()..].chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(next) = chars.next() {
                    result.push(next);
                }
            }
            c if c == quote => return Some(result),
            other => result.push(other),
        }
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn parse_atspi_child_refs(output: &str) -> Vec<(String, String)> {
    let mut refs = Vec::new();
    let mut rest = output;
    while let Some(open) = rest.find("('") {
        let after_open = &rest[open + 1..];
        let Some(first) = parse_gdbus_quoted_string(after_open) else {
            break;
        };
        let Some(comma) = after_open.find(',') else {
            break;
        };
        let after_comma = &after_open[comma + 1..];
        if let Some(second) = parse_gdbus_quoted_string(after_comma)
            && !first.is_empty()
            && second.starts_with('/')
        {
            refs.push((first, second));
        }
        let Some(close) = after_comma.find(')') else {
            break;
        };
        rest = &after_comma[close + 1..];
    }
    refs
}

#[cfg(any(target_os = "linux", test))]
fn parse_atspi_state_low_bits(output: &str) -> Option<u32> {
    let start = output.find('[')? + 1;
    let end = output[start..].find(']')? + start;
    let inner = &output[start..end];
    let first = inner.split(',').next()?.trim();
    let num_str = first.strip_prefix("uint32").unwrap_or(first).trim();
    num_str.parse::<u32>().ok()
}

#[cfg(any(target_os = "linux", test))]
fn parse_atspi_extents(output: &str) -> Option<WindowBounds> {
    let start = output.find("((")? + 2;
    let end = output[start..].find(')')? + start;
    let parts: Vec<&str> = output[start..end].split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return None;
    }
    let parse_i32 = |s: &str| {
        s.strip_prefix("int32")
            .unwrap_or(s)
            .trim()
            .parse::<i32>()
            .ok()
    };
    let x = parse_i32(parts[0])?;
    let y = parse_i32(parts[1])?;
    let w = parse_i32(parts[2])?;
    let h = parse_i32(parts[3])?;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some(WindowBounds {
        x,
        y,
        width: w as u32,
        height: h as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdbus_parsers_decode_atspi_responses() {
        assert_eq!(
            parse_gdbus_quoted_string("('unix:path=/run/user/1000/at-spi/bus_0',)"),
            Some("unix:path=/run/user/1000/at-spi/bus_0".to_string())
        );
        assert_eq!(
            parse_gdbus_quoted_string("(<'Google Chrome'>,)"),
            Some("Google Chrome".to_string())
        );
        assert_eq!(
            parse_gdbus_quoted_string(r#"(<"What's New - Google Chrome">,)"#),
            Some("What's New - Google Chrome".to_string())
        );
        assert_eq!(
            parse_gdbus_quoted_string(r#"(<"Bob's & Alice's Tab">,)"#),
            Some("Bob's & Alice's Tab".to_string())
        );
        assert_eq!(
            parse_atspi_child_refs(
                "([(':1.42', '/org/a11y/atspi/accessible/root'), (':1.88', '/org/a11y/atspi/accessible/2147483649')],)"
            ),
            vec![
                (
                    ":1.42".to_string(),
                    "/org/a11y/atspi/accessible/root".to_string()
                ),
                (
                    ":1.88".to_string(),
                    "/org/a11y/atspi/accessible/2147483649".to_string()
                ),
            ]
        );
        assert_eq!(
            parse_atspi_state_low_bits("([uint32 33554434, 0],)"),
            Some((1 << 25) | (1 << 1))
        );
        assert_eq!(
            parse_atspi_extents("((1920, 314, 3840, 2067),)"),
            Some(WindowBounds {
                x: 1920,
                y: 314,
                width: 3840,
                height: 2067,
            })
        );
    }
}
