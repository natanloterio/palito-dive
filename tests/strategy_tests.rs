use palito_dive::os::{DesktopStateSnapshot, DesktopWindowInfo, WindowBounds};
use palito_dive::strategy::{
    TargetAppStatus, TaskIntent, build_strategy_plan, extract_task_intent,
    is_goal_satisfied_by_state, is_safe_to_send_window_close_shortcut,
};

#[test]
fn test_extract_task_intent_distinguishes_app_lifecycle_from_urls_and_tabs() {
    assert_eq!(
        extract_task_intent("Open Google Chrome."),
        TaskIntent::OpenApp {
            app_query: "Google Chrome".into()
        }
    );
    assert_eq!(
        extract_task_intent("Close Rust Brover."),
        TaskIntent::CloseApp {
            app_query: "Rust Brover".into()
        }
    );
    assert_eq!(extract_task_intent("Open a new tab."), TaskIntent::Other);
    assert_eq!(
        extract_task_intent("Go to wikipedia.org and search for Rust."),
        TaskIntent::Other
    );
    assert_eq!(
        extract_task_intent("Close the current tab."),
        TaskIntent::Other
    );
}

#[test]
fn test_extract_task_intent_handles_contextual_followups_and_rejects_unenriched_pronouns() {
    assert_eq!(
        extract_task_intent(
            "Close the last program. (Previous completed instruction: \"Open Mozilla Thunderbird\")"
        ),
        TaskIntent::CloseApp {
            app_query: "Mozilla Thunderbird".into()
        }
    );
    assert_eq!(
        extract_task_intent(
            "Quit it. (Previous completed instruction: \"Launch Google Chrome.\")"
        ),
        TaskIntent::CloseApp {
            app_query: "Google Chrome".into()
        }
    );
    assert_eq!(
        extract_task_intent("Close the last program."),
        TaskIntent::Other
    );
    assert_eq!(extract_task_intent("Close it."), TaskIntent::Other);
    assert_eq!(
        extract_task_intent(
            "Close the last program. (Previous completed instruction: \"Open a new tab.\")"
        ),
        TaskIntent::Other
    );
}

#[test]
fn test_strategy_for_minimized_chrome_forbids_blind_close_shortcut_and_plans_unminimize_or_dock_quit()
{
    let snap = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into(), "Google Chrome".into()],
        windows: vec![
            DesktopWindowInfo {
                app_name: "GNOME Terminal".into(),
                title: "loterio@workstation:~".into(),
                active: true,
                minimized: false,
                showing: true,
                bounds: Some(WindowBounds {
                    x: 0,
                    y: 0,
                    width: 3840,
                    height: 2160,
                }),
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
    assert_eq!(
        strat.target_status,
        Some(TargetAppStatus::MinimizedOrOffScreen)
    );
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
            bounds: Some(WindowBounds {
                x: 0,
                y: 0,
                width: 3840,
                height: 2067,
            }),
            on_captured_region: true,
        }],
    };
    let closed_snap = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into()],
        windows: vec![],
    };

    let strat = build_strategy_plan("Close Google Chrome.", Some(&open_snap));
    assert_eq!(strat.target_status, Some(TargetAppStatus::ActiveOnScreen));
    assert!(is_safe_to_send_window_close_shortcut(
        &strat,
        Some(&open_snap)
    ));
    assert!(!is_goal_satisfied_by_state(&strat, &open_snap));
    assert!(is_goal_satisfied_by_state(&strat, &closed_snap));
}

#[test]
fn test_open_app_goal_satisfaction_requires_visible_window_or_process_when_windows_empty() {
    let not_running = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "GNOME Terminal".into(),
            title: "loterio@workstation:~".into(),
            active: true,
            minimized: false,
            showing: true,
            bounds: Some(WindowBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }),
            on_captured_region: true,
        }],
    };
    let minimized = DesktopStateSnapshot {
        running_apps: vec!["Mozilla Thunderbird".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "Mozilla Thunderbird".into(),
            title: "Inbox - Mozilla Thunderbird".into(),
            active: false,
            minimized: true,
            showing: false,
            bounds: None,
            on_captured_region: false,
        }],
    };
    let visible = DesktopStateSnapshot {
        running_apps: vec!["Mozilla Thunderbird".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "Mozilla Thunderbird".into(),
            title: "Inbox - Mozilla Thunderbird".into(),
            active: true,
            minimized: false,
            showing: true,
            bounds: Some(WindowBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }),
            on_captured_region: true,
        }],
    };
    let non_atspi_running = DesktopStateSnapshot {
        running_apps: vec!["RustRover".into()],
        windows: vec![],
    };

    let open_tb = build_strategy_plan("Open Mozilla Thunderbird.", Some(&not_running));
    assert_eq!(open_tb.target_status, Some(TargetAppStatus::NotRunning));
    assert!(!is_goal_satisfied_by_state(&open_tb, &not_running));
    assert!(!is_goal_satisfied_by_state(&open_tb, &minimized));
    assert!(is_goal_satisfied_by_state(&open_tb, &visible));

    let open_rr = build_strategy_plan("Open RustRover.", Some(&non_atspi_running));
    assert!(is_goal_satisfied_by_state(&open_rr, &non_atspi_running));

    let other = build_strategy_plan("Open a new tab.", Some(&visible));
    assert!(!is_goal_satisfied_by_state(&other, &visible));
}

#[test]
fn test_close_shortcut_safety_fallback_for_none_and_non_atspi_jvm_apps() {
    let strat = build_strategy_plan("Close RustRover.", None);
    assert!(is_safe_to_send_window_close_shortcut(&strat, None));

    let non_atspi_running = DesktopStateSnapshot {
        running_apps: vec!["RustRover".into()],
        windows: vec![],
    };
    assert!(is_safe_to_send_window_close_shortcut(
        &strat,
        Some(&non_atspi_running)
    ));

    let non_atspi_absent = DesktopStateSnapshot {
        running_apps: vec!["GNOME Terminal".into()],
        windows: vec![],
    };
    assert!(!is_safe_to_send_window_close_shortcut(
        &strat,
        Some(&non_atspi_absent)
    ));
}

#[test]
fn test_close_screen_and_open_app_dock_first_guidance_and_mixed_atspi_snap_apps() {
    assert_eq!(extract_task_intent("close this screen."), TaskIntent::Other);
    assert_eq!(extract_task_intent("Close the screen."), TaskIntent::Other);
    assert_eq!(extract_task_intent("Close the overview."), TaskIntent::Other);

    let snap_without_chrome = DesktopStateSnapshot {
        running_apps: vec!["Brave Browser".into()],
        windows: vec![DesktopWindowInfo {
            app_name: "Brave Browser".into(),
            title: "YouTube Music - Brave".into(),
            active: true,
            minimized: false,
            showing: true,
            bounds: Some(WindowBounds {
                x: 0,
                y: 0,
                width: 3840,
                height: 2160,
            }),
            on_captured_region: true,
        }],
    };
    let open_chrome = build_strategy_plan("Open Google Chrome.", Some(&snap_without_chrome));
    let g = open_chrome.planner_guidance.to_ascii_lowercase();
    assert!(
        !g.contains("application launcher"),
        "must prefer direct dock/taskbar icon click instead of opening GNOME application launcher grid: {}",
        open_chrome.planner_guidance
    );
    assert!(g.contains("taskbar/dock"));

    // Snap Thunderbird / JVM RustRover: present in /proc running_apps, while OTHER apps
    // (Brave Browser) populate AT-SPI `windows`, so matching_windows("Thunderbird") is empty.
    let snap_with_thunderbird = DesktopStateSnapshot {
        running_apps: vec!["Brave Browser".into(), "Mozilla Thunderbird".into()],
        windows: snap_without_chrome.windows.clone(),
    };
    let open_tb = build_strategy_plan("Open Mozilla Thunderbird.", Some(&snap_without_chrome));
    assert!(
        is_goal_satisfied_by_state(&open_tb, &snap_with_thunderbird),
        "non-AT-SPI Snap/JVM apps must satisfy OpenApp once running in /proc when matching_windows is empty"
    );
}
