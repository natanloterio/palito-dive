use palito_dive::os::macos::{
    MacOsAdapter, MacOsOverlay, MacOsSessionConfig, map_normalized_to_macos_points,
};
use palito_dive::os::wayland::{
    FloatingIslandHandle, PortalResponseKind, WLR_LAYER_SHELL_PROTOCOL,
    WaylandCompositorCapabilities, WaylandInputTracker, create_wayland_overlay,
    map_portal_response,
};
use palito_dive::os::windows::{
    OVERLAY_EX_STYLE, WIN32_SENDINPUT_MAX, WS_EX_LAYERED, WS_EX_TRANSPARENT, WindowsAdapter,
    WindowsOverlay, WindowsSessionConfig, map_normalized_to_sendinput_abs,
    map_normalized_to_virtual_desktop_abs,
};
use palito_dive::os::x11::{
    X11Adapter, X11Overlay, X11SessionConfig, map_normalized_to_x11_root,
};
use palito_dive::os::{
    CapturedFrame, KillSwitchFlag, MockOsAdapter, MockOverlayRenderer, MouseButton, NoopOverlay,
    NormalizedCoord, OsAdapter, OsError, OverlayRenderer, OverlayTarget, PlatformAdapterFactory,
    PlatformEnv, PlatformKind, RegionRect, UiAction, map_normalized_to_region,
};

#[test]
fn test_normalized_coord_mapping_invariant_to_region_offset_and_scale() {
    // 1. Standard 1080p primary monitor at origin, scale 1.0
    let primary = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(0, 0).unwrap(), primary),
        (0.0, 0.0)
    );
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(500, 500).unwrap(), primary),
        (960.0, 540.0)
    );
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(1000, 1000).unwrap(), primary),
        (1920.0, 1080.0)
    );

    // 2. Secondary 4K monitor with negative/non-zero offset and 1.5x fractional scaling
    // Physical 3840x2160 at 1.5x => logical 2560x1440
    let secondary_frac = RegionRect::from_physical(1920.0, -360.0, 3840, 2160, 1.5);
    assert!((secondary_frac.width - 2560.0).abs() < 1e-9);
    assert!((secondary_frac.height - 1440.0).abs() < 1e-9);

    let (x0, y0) = map_normalized_to_region(NormalizedCoord::new(0, 0).unwrap(), secondary_frac);
    assert!((x0 - 1920.0).abs() < 1e-9);
    assert!((y0 - (-360.0)).abs() < 1e-9);

    let (xm, ym) = map_normalized_to_region(NormalizedCoord::new(500, 500).unwrap(), secondary_frac);
    assert!((xm - (1920.0 + 1280.0)).abs() < 1e-9);
    assert!((ym - (-360.0 + 720.0)).abs() < 1e-9);

    let (x1, y1) =
        map_normalized_to_region(NormalizedCoord::new(1000, 1000).unwrap(), secondary_frac);
    assert!((x1 - (1920.0 + 2560.0)).abs() < 1e-9);
    assert!((y1 - (-360.0 + 1440.0)).abs() < 1e-9);

    // 3. Invariance across fractional scale metadata for the same logical ei_region rect
    let same_logical_125 = RegionRect {
        x: 500.0,
        y: 250.0,
        width: 2048.0,
        height: 1152.0,
        scale: 1.25,
    };
    let same_logical_200 = RegionRect {
        scale: 2.0,
        ..same_logical_125
    };
    for coord in [
        NormalizedCoord::new(0, 0).unwrap(),
        NormalizedCoord::new(250, 750).unwrap(),
        NormalizedCoord::new(500, 500).unwrap(),
        NormalizedCoord::new(1000, 1000).unwrap(),
    ] {
        let p1 = map_normalized_to_region(coord, same_logical_125);
        let p2 = map_normalized_to_region(coord, same_logical_200);
        assert!((p1.0 - p2.0).abs() < 1e-9);
        assert!((p1.1 - p2.1).abs() < 1e-9);
    }

    // 4. Out-of-range coordinates rejected by `new`, clamped by `clamped` and `map_normalized_to_region`
    assert!(matches!(
        NormalizedCoord::new(1001, 0),
        Err(OsError::InvalidInput(_))
    ));
    assert!(matches!(
        NormalizedCoord::new(0, 1001),
        Err(OsError::InvalidInput(_))
    ));
    let clamped = NormalizedCoord::clamped(5000, 2000);
    assert_eq!(clamped, NormalizedCoord { u: 1000, v: 1000 });
}

#[test]
fn test_portal_denial_returns_permission_denied() {
    let denied = map_portal_response(PortalResponseKind::Cancelled, "ScreenCast::start");
    assert!(
        matches!(denied, Err(OsError::PermissionDenied(_))),
        "expected OsError::PermissionDenied, got {denied:?}"
    );

    let other = map_portal_response(PortalResponseKind::Other(2), "RemoteDesktop::start");
    assert!(
        matches!(other, Err(OsError::Unavailable(_))),
        "expected OsError::Unavailable, got {other:?}"
    );

    assert_eq!(
        map_portal_response(PortalResponseKind::Success, "ScreenCast::start"),
        Ok(())
    );
}

#[test]
fn test_mock_os_adapter_capture_inject_flush_and_kill_switch() {
    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        scale: 1.0,
    };
    let frame = CapturedFrame {
        width: 2,
        height: 2,
        rgba: vec![255; 2 * 2 * 4],
        region,
        sequence: 1,
    };
    let adapter = MockOsAdapter::with_frame(frame.clone());

    assert!(adapter.accessibility_tree().is_none());
    assert_eq!(adapter.capture_frame().unwrap(), frame);

    let click = UiAction::Click {
        coord: NormalizedCoord::new(500, 500).unwrap(),
        button: MouseButton::Left,
    };
    adapter.inject_action(&click).unwrap();
    adapter
        .inject_action(&UiAction::TypeText {
            text: "hello".into(),
        })
        .unwrap();
    assert_eq!(adapter.recorded_actions().len(), 2);
    assert_eq!(adapter.recorded_actions()[0], click);

    adapter.flush_pending_input().unwrap();
    assert_eq!(adapter.flush_count(), 1);

    let flag = adapter.kill_switch_flag();
    assert!(!flag.is_cancelled());
    flag.cancel();
    assert!(adapter.kill_switch_flag().is_cancelled());
}

#[test]
fn test_floating_island_kill_switch_cancels_shared_flag() {
    let flag = KillSwitchFlag::new();
    let island = FloatingIslandHandle::new(flag.clone(), "Palito Dive");
    assert!(island.is_visible());
    assert!(!flag.is_cancelled());

    island.on_kill_switch_clicked();
    assert!(flag.is_cancelled());
}

#[test]
fn test_wayland_input_tracker_flushes_held_buttons_and_keys() {
    let mut tracker = WaylandInputTracker::default();
    tracker.press_button(MouseButton::Left);
    tracker.press_key("Control_L");
    tracker.press_key("c");

    let releases = tracker.drain_releases();
    assert_eq!(releases.buttons, vec![MouseButton::Left]);
    assert_eq!(releases.keys, vec!["c".to_string(), "Control_L".to_string()]);
    assert!(tracker.is_empty());
}

#[test]
fn test_mock_overlay_renderer_records_target_circles_and_clears() {
    let overlay = MockOverlayRenderer::new();
    let renderer: &dyn OverlayRenderer = &overlay;

    assert!(!renderer.is_degraded());

    let c1 = NormalizedCoord::new(250, 750).unwrap();
    let c2 = NormalizedCoord::new(500, 500).unwrap();
    renderer.draw_target_circle(c1, Some("Submit")).unwrap();
    renderer.draw_target_circle(c2, None).unwrap();

    let expected = vec![
        OverlayTarget {
            coord: c1,
            label: Some("Submit".to_string()),
        },
        OverlayTarget {
            coord: c2,
            label: None,
        },
    ];
    assert_eq!(overlay.recorded_targets(), expected);
    assert_eq!(overlay.active_targets(), expected);
    assert_eq!(overlay.clear_count(), 0);

    renderer.clear().unwrap();
    assert_eq!(overlay.clear_count(), 1);
    assert!(overlay.active_targets().is_empty());
    // Historical log remains intact after clear()
    assert_eq!(overlay.recorded_targets(), expected);
}

#[test]
fn test_noop_overlay_is_degraded_and_succeeds_without_panicking() {
    let noop = NoopOverlay::with_reason("GNOME Mutter lacks zwlr_layer_shell_v1");
    let renderer: &dyn OverlayRenderer = &noop;

    assert!(renderer.is_degraded());
    assert_eq!(
        noop.reason(),
        Some("GNOME Mutter lacks zwlr_layer_shell_v1")
    );
    renderer
        .draw_target_circle(NormalizedCoord::new(500, 500).unwrap(), Some("Click"))
        .unwrap();
    renderer.clear().unwrap();
}

#[test]
fn test_wayland_overlay_falls_back_to_noop_on_gnome_mutter() {
    let gnome_mutter_caps = WaylandCompositorCapabilities::new(
        Some("GNOME Mutter"),
        vec![
            "wl_compositor".to_string(),
            "wl_shm".to_string(),
            "xdg_wm_base".to_string(),
        ],
    );
    assert!(!gnome_mutter_caps.supports_wlr_layer_shell());

    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };

    let overlay = create_wayland_overlay(&gnome_mutter_caps, region);
    assert!(
        overlay.is_degraded(),
        "GNOME Mutter without zwlr_layer_shell_v1 must gracefully degrade to NoopOverlay"
    );
    overlay
        .draw_target_circle(NormalizedCoord::new(400, 300).unwrap(), Some("Target"))
        .unwrap();
    overlay.clear().unwrap();
}

#[test]
fn test_wayland_compositor_capabilities_detects_wlr_layer_shell() {
    let wlroots_caps = WaylandCompositorCapabilities::new(
        Some("Hyprland"),
        vec![
            "wl_compositor".to_string(),
            WLR_LAYER_SHELL_PROTOCOL.to_string(),
        ],
    );
    assert!(wlroots_caps.supports_wlr_layer_shell());

    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    let overlay = create_wayland_overlay(&wlroots_caps, region);

    #[cfg(feature = "wayland")]
    assert!(
        !overlay.is_degraded(),
        "compositor advertising zwlr_layer_shell_v1 with wayland feature enabled should not be degraded"
    );
    #[cfg(not(feature = "wayland"))]
    assert!(
        overlay.is_degraded(),
        "without --features wayland, overlay gracefully falls back to NoopOverlay"
    );

    overlay
        .draw_target_circle(NormalizedCoord::new(100, 200).unwrap(), None)
        .unwrap();
    overlay.clear().unwrap();
}

#[cfg(feature = "wayland")]
#[test]
fn test_layer_shell_overlay_click_through_and_fallback() {
    use palito_dive::os::wayland::LayerShellOverlay;

    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };

    let overlay = LayerShellOverlay::new(region);
    assert!(overlay.is_click_through());
    assert!(!overlay.is_degraded());

    let coord = NormalizedCoord::new(500, 500).unwrap();
    overlay.draw_target_circle(coord, Some("OK")).unwrap();
    assert_eq!(overlay.active_targets().len(), 1);
    overlay.clear().unwrap();
    assert!(overlay.active_targets().is_empty());

    let gnome_caps = WaylandCompositorCapabilities::new(
        Some("GNOME Mutter"),
        vec!["wl_compositor".to_string(), "xdg_wm_base".to_string()],
    );
    let fallback = LayerShellOverlay::from_capabilities(&gnome_caps, region);
    assert!(fallback.is_degraded());
}

// ============================================================================
// Milestone 4: MacOsAdapter, WindowsAdapter, X11Adapter, PlatformAdapterFactory
// ============================================================================

#[test]
fn test_macos_adapter_retina_2x_logical_points_capture_inject_kill_switch_and_overlay() {
    // Retina 2x MacBook Pro display: 2880x1800 physical pixels -> 1440x900 logical points
    let retina_region = RegionRect::from_physical(0.0, 0.0, 2880, 1800, 2.0);
    assert!((retina_region.width - 1440.0).abs() < 1e-9);
    assert!((retina_region.height - 900.0).abs() < 1e-9);
    assert!((retina_region.scale - 2.0).abs() < 1e-9);

    // Retina logical-point mapping from NormalizedCoord 0..=1000
    assert_eq!(
        map_normalized_to_macos_points(NormalizedCoord::new(0, 0).unwrap(), retina_region),
        (0.0, 0.0)
    );
    assert_eq!(
        map_normalized_to_macos_points(NormalizedCoord::new(500, 500).unwrap(), retina_region),
        (720.0, 450.0)
    );
    assert_eq!(
        map_normalized_to_macos_points(NormalizedCoord::new(1000, 1000).unwrap(), retina_region),
        (1440.0, 900.0)
    );

    // Secondary Retina monitor with non-zero logical origin
    let external_retina = RegionRect::from_physical(1440.0, -200.0, 5120, 2880, 2.0);
    let (ex, ey) =
        map_normalized_to_macos_points(NormalizedCoord::new(500, 250).unwrap(), external_retina);
    assert!((ex - (1440.0 + 1280.0)).abs() < 1e-9);
    assert!((ey - (-200.0 + 360.0)).abs() < 1e-9);

    // Adapter lifecycle: ScreenCaptureKit frame buffer, CGEventPost injection, Kill Switch, accessibility_tree -> None
    let config = MacOsSessionConfig::default();
    assert!((config.backing_scale_factor - 2.0).abs() < 1e-9);
    let adapter = MacOsAdapter::new(config, retina_region);

    assert!(adapter.accessibility_tree().is_none());
    assert!(matches!(
        adapter.capture_frame(),
        Err(OsError::CaptureFailed(_))
    ));

    let frame = CapturedFrame {
        width: 2880,
        height: 1800,
        rgba: vec![0; 16],
        region: retina_region,
        sequence: 1,
    };
    adapter.push_frame(frame.clone());
    assert_eq!(adapter.capture_frame().unwrap(), frame);

    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(500, 500).unwrap(),
            button: MouseButton::Left,
        })
        .unwrap();
    adapter
        .inject_action(&UiAction::MouseDown {
            coord: NormalizedCoord::new(250, 750).unwrap(),
            button: MouseButton::Right,
        })
        .unwrap();
    let events = adapter.recorded_events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].logical_point, Some((720.0, 450.0)));
    assert_eq!(events[1].logical_point, Some((360.0, 675.0)));

    adapter.flush_pending_input().unwrap();

    // Kill Switch cancels input injection
    let flag = adapter.kill_switch_flag();
    assert!(!flag.is_cancelled());
    flag.cancel();
    assert!(adapter.kill_switch_flag().is_cancelled());
    let blocked = adapter.inject_action(&UiAction::Move {
        coord: NormalizedCoord::new(100, 100).unwrap(),
    });
    assert!(matches!(blocked, Err(OsError::InjectionFailed(_))));

    // NSWindow click-through overlay abstraction
    let overlay = MacOsOverlay::new(retina_region);
    assert!(overlay.ignores_mouse_events());
    assert!(overlay.is_click_through());
    assert!(!overlay.is_degraded());

    overlay
        .draw_target_circle(NormalizedCoord::new(500, 500).unwrap(), Some("Confirm"))
        .unwrap();
    assert_eq!(overlay.active_targets().len(), 1);
    assert_eq!(overlay.mapped_targets()[0].1, (720.0, 450.0));
    overlay.clear().unwrap();
    assert!(overlay.active_targets().is_empty());
}

#[test]
fn test_windows_adapter_sendinput_abs_mapping_capture_inject_kill_switch_and_overlay() {
    // Win32 SendInput 0..=65535 absolute coordinate mapping from NormalizedCoord 0..=1000
    assert_eq!(WIN32_SENDINPUT_MAX, 65535);
    assert_eq!(
        map_normalized_to_sendinput_abs(NormalizedCoord::new(0, 0).unwrap()),
        (0, 0)
    );
    assert_eq!(
        map_normalized_to_sendinput_abs(NormalizedCoord::new(500, 500).unwrap()),
        (32768, 32768)
    );
    assert_eq!(
        map_normalized_to_sendinput_abs(NormalizedCoord::new(1000, 1000).unwrap()),
        (65535, 65535)
    );

    // Multi-monitor virtual desktop mapping (2 monitors side-by-side: 3840x1080 total)
    let virtual_desktop = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 3840.0,
        height: 1080.0,
        scale: 1.0,
    };
    let right_monitor = RegionRect {
        x: 1920.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    // Left edge of right monitor is 50% across virtual desktop -> ~32768
    assert_eq!(
        map_normalized_to_virtual_desktop_abs(
            NormalizedCoord::new(0, 500).unwrap(),
            right_monitor,
            virtual_desktop,
        ),
        (32768, 32768)
    );
    // Right edge of right monitor is 100% across virtual desktop -> 65535
    assert_eq!(
        map_normalized_to_virtual_desktop_abs(
            NormalizedCoord::new(1000, 1000).unwrap(),
            right_monitor,
            virtual_desktop,
        ),
        (65535, 65535)
    );

    // Adapter lifecycle: DXGI DesktopDuplication frame buffer, SendInput injection, Kill Switch
    let primary = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    let adapter = WindowsAdapter::new(WindowsSessionConfig::default(), primary);
    assert!(adapter.accessibility_tree().is_none());
    assert!(matches!(
        adapter.capture_frame(),
        Err(OsError::CaptureFailed(_))
    ));

    let frame = CapturedFrame {
        width: 1920,
        height: 1080,
        rgba: vec![255; 16],
        region: primary,
        sequence: 7,
    };
    adapter.push_frame(frame.clone());
    assert_eq!(adapter.capture_frame().unwrap(), frame);

    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(500, 1000).unwrap(),
            button: MouseButton::Left,
        })
        .unwrap();
    let inputs = adapter.recorded_inputs();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].abs_coord, Some((32768, 65535)));

    adapter.flush_pending_input().unwrap();

    // Kill Switch blocks further input
    let flag = adapter.kill_switch_flag();
    assert!(!flag.is_cancelled());
    flag.cancel();
    assert!(adapter.kill_switch_flag().is_cancelled());
    let blocked = adapter.inject_action(&UiAction::KeyPress {
        key: "Return".into(),
    });
    assert!(matches!(blocked, Err(OsError::InjectionFailed(_))));

    // WS_EX_LAYERED | WS_EX_TRANSPARENT overlay abstraction
    let overlay = WindowsOverlay::new(primary);
    assert_eq!(
        overlay.ex_style_flags() & (WS_EX_LAYERED | WS_EX_TRANSPARENT),
        WS_EX_LAYERED | WS_EX_TRANSPARENT
    );
    assert_eq!(overlay.ex_style_flags(), OVERLAY_EX_STYLE);
    assert!(overlay.is_click_through());
    assert!(!overlay.is_degraded());

    overlay
        .draw_target_circle(NormalizedCoord::new(250, 500).unwrap(), Some("Save"))
        .unwrap();
    assert_eq!(overlay.active_targets().len(), 1);
    overlay.clear().unwrap();
    assert!(overlay.active_targets().is_empty());
}

#[test]
fn test_x11_adapter_mit_shm_xtest_coord_mapping_and_kill_switch() {
    let region = RegionRect::from_physical(1920.0, 0.0, 2560, 1440, 1.0);

    // XTest integer root-window pixel coordinate mapping from NormalizedCoord 0..=1000
    assert_eq!(
        map_normalized_to_x11_root(NormalizedCoord::new(0, 0).unwrap(), region),
        (1920, 0)
    );
    assert_eq!(
        map_normalized_to_x11_root(NormalizedCoord::new(500, 500).unwrap(), region),
        (1920 + 1280, 720)
    );
    assert_eq!(
        map_normalized_to_x11_root(NormalizedCoord::new(1000, 1000).unwrap(), region),
        (1920 + 2560, 1440)
    );

    // HiDPI X11 root physical pixel mapping (scale 2.0 => physical 3840x2160)
    let hidpi_x11 = RegionRect::from_physical(0.0, 0.0, 3840, 2160, 2.0);
    assert_eq!(
        map_normalized_to_x11_root(NormalizedCoord::new(500, 500).unwrap(), hidpi_x11),
        (1920, 1080)
    );

    let config = X11SessionConfig::default();
    assert!(config.use_mit_shm);
    let adapter = X11Adapter::new(config, region);
    assert!(adapter.uses_mit_shm());
    assert!(adapter.accessibility_tree().is_none());
    assert!(matches!(
        adapter.capture_frame(),
        Err(OsError::CaptureFailed(_))
    ));

    let frame = CapturedFrame {
        width: 2560,
        height: 1440,
        rgba: vec![128; 16],
        region,
        sequence: 3,
    };
    adapter.push_frame(frame.clone());
    assert_eq!(adapter.capture_frame().unwrap(), frame);

    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(500, 500).unwrap(),
            button: MouseButton::Middle,
        })
        .unwrap();
    let events = adapter.recorded_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].root_coord, Some((1920 + 1280, 720)));

    adapter.flush_pending_input().unwrap();

    // Kill Switch blocks further input
    let flag = adapter.kill_switch_flag();
    assert!(!flag.is_cancelled());
    flag.cancel();
    assert!(adapter.kill_switch_flag().is_cancelled());
    let blocked = adapter.inject_action(&UiAction::TypeText {
        text: "blocked".into(),
    });
    assert!(matches!(blocked, Err(OsError::InjectionFailed(_))));

    // X11 click-through overlay
    let overlay = X11Overlay::new(region);
    assert!(overlay.is_click_through());
    assert!(!overlay.is_degraded());
    overlay
        .draw_target_circle(NormalizedCoord::new(100, 900).unwrap(), Some("Menu"))
        .unwrap();
    assert_eq!(overlay.active_targets().len(), 1);
    overlay.clear().unwrap();
    assert!(overlay.active_targets().is_empty());
}

#[test]
fn test_platform_adapter_factory_detects_target_os_and_session() {
    // Linux + Wayland via XDG_SESSION_TYPE
    let linux_wayland_xdg = PlatformEnv {
        target_os: "linux".into(),
        xdg_session_type: Some("wayland".into()),
        wayland_display: None,
        display: Some(":0".into()),
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&linux_wayland_xdg).unwrap(),
        PlatformKind::Wayland
    );

    // Linux + Wayland via WAYLAND_DISPLAY
    let linux_wayland_display = PlatformEnv {
        target_os: "linux".into(),
        xdg_session_type: None,
        wayland_display: Some("wayland-0".into()),
        display: None,
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&linux_wayland_display).unwrap(),
        PlatformKind::Wayland
    );

    // Linux + X11 via XDG_SESSION_TYPE
    let linux_x11_xdg = PlatformEnv {
        target_os: "linux".into(),
        xdg_session_type: Some("x11".into()),
        wayland_display: None,
        display: Some(":0".into()),
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&linux_x11_xdg).unwrap(),
        PlatformKind::X11
    );

    // Linux + X11 via DISPLAY fallback
    let linux_x11_display = PlatformEnv {
        target_os: "linux".into(),
        xdg_session_type: None,
        wayland_display: None,
        display: Some(":1".into()),
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&linux_x11_display).unwrap(),
        PlatformKind::X11
    );

    // Linux headless (no Wayland or X11 display) -> Unavailable
    let linux_headless = PlatformEnv {
        target_os: "linux".into(),
        xdg_session_type: None,
        wayland_display: None,
        display: None,
    };
    assert!(matches!(
        PlatformAdapterFactory::detect_from_env(&linux_headless),
        Err(OsError::Unavailable(_))
    ));

    // macOS
    let macos_env = PlatformEnv {
        target_os: "macos".into(),
        ..PlatformEnv::default()
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&macos_env).unwrap(),
        PlatformKind::MacOs
    );

    // Windows
    let windows_env = PlatformEnv {
        target_os: "windows".into(),
        ..PlatformEnv::default()
    };
    assert_eq!(
        PlatformAdapterFactory::detect_from_env(&windows_env).unwrap(),
        PlatformKind::Windows
    );

    // Live detect() must return a valid PlatformKind or Unavailable without panicking
    let live = PlatformAdapterFactory::detect();
    #[cfg(target_os = "macos")]
    assert_eq!(live.unwrap(), PlatformKind::MacOs);
    #[cfg(target_os = "windows")]
    assert_eq!(live.unwrap(), PlatformKind::Windows);
    #[cfg(target_os = "linux")]
    match live {
        Ok(PlatformKind::Wayland | PlatformKind::X11) => {}
        Err(OsError::Unavailable(_)) => {}
        other => panic!("unexpected PlatformAdapterFactory::detect() result on Linux: {other:?}"),
    }

    // Factory can construct pluggable OsAdapter trait objects for each non-Wayland backend
    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    for kind in [PlatformKind::MacOs, PlatformKind::Windows, PlatformKind::X11] {
        let adapter = PlatformAdapterFactory::create_for_platform(kind, region).unwrap();
        assert!(adapter.accessibility_tree().is_none());
        assert!(!adapter.kill_switch_flag().is_cancelled());
    }
}

#[test]
fn test_wayland_adapter_waits_for_fresh_sequence_after_inject_action_and_falls_back_when_static() {
    use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
    use std::sync::Arc;
    use std::time::Duration;

    let region = RegionRect::from_physical(0.0, 0.0, 1920, 1080, 1.0);
    let adapter = Arc::new(WaylandAdapter::new_headless(
        WaylandSessionConfig::default(),
        region,
    ));

    adapter.push_frame(CapturedFrame {
        width: 1920,
        height: 1080,
        rgba: vec![10; 16],
        region,
        sequence: 1,
    });
    assert_eq!(adapter.capture_frame().unwrap().sequence, 1);

    // Injecting an action must mark seq=1 stale so the next capture_frame() waits for seq >= 2.
    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(500, 985).unwrap(),
            button: MouseButton::Left,
        })
        .unwrap();

    let producer = Arc::clone(&adapter);
    let bg = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(35));
        producer.push_frame(CapturedFrame {
            width: 1920,
            height: 1080,
            rgba: vec![200; 16],
            region,
            sequence: 2,
        });
    });

    let fresh = adapter.capture_frame().unwrap();
    bg.join().unwrap();
    assert_eq!(
        fresh.sequence, 2,
        "capture_frame after inject_action must wait for fresh PipeWire frame instead of returning pre-click seq=1"
    );

    // If compositor sends no damage frames (genuinely static screen), capture_frame falls back cleanly.
    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(100, 100).unwrap(),
            button: MouseButton::Left,
        })
        .unwrap();
    let static_fallback = adapter.capture_frame().unwrap();
    assert_eq!(static_fallback.sequence, 2);
}
