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
        parse_proc_gui_app_name(
            "rustrover",
            "/home/user/.local/share/JetBrains/RustRover/bin/rustrover"
        ),
        Some("RustRover".to_string())
    );
}

#[test]
fn test_atspi_bits_and_multi_monitor_region_intersection() {
    // 0x0200_0002 = SHOWING (1<<25) | ACTIVE (1<<1)
    assert_eq!(
        parse_atspi_state_bits((1 << 25) | (1 << 1)),
        (true, false, true)
    );
    // 0x0000_1000 = ICONIFIED (1<<12), not showing
    assert_eq!(parse_atspi_state_bits(1 << 12), (false, true, false));

    let captured_dp4 = RegionRect {
        x: 1920.0,
        y: 314.0,
        width: 3840.0,
        height: 2160.0,
        scale: 1.0,
    };
    assert!(bounds_intersect_region(
        WindowBounds {
            x: 1920,
            y: 314,
            width: 3840,
            height: 2067
        },
        captured_dp4
    ));
    assert!(!bounds_intersect_region(
        WindowBounds {
            x: 0,
            y: 674,
            width: 1920,
            height: 1080
        }, // left monitor DP-3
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
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            scale: 1.0,
        },
        sequence: 1,
    });
    assert!(mock.desktop_state().is_none());
    mock.set_desktop_state(Some(snap.clone()));
    assert_eq!(mock.desktop_state(), Some(snap));
}

#[test]
fn test_gdbus_quoted_string_handles_single_and_double_quoted_gvariant_titles() {
    use palito_dive::os::state::parse_gdbus_quoted_string;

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
        parse_gdbus_quoted_string(r#"(<"He said \"Hi\" & it's fine">,)"#),
        Some(r#"He said "Hi" & it's fine"#.to_string())
    );
}
