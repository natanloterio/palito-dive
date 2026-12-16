use palito_dive::os::wayland::{
    FloatingIslandHandle, PortalResponseKind, WLR_LAYER_SHELL_PROTOCOL,
    WaylandCompositorCapabilities, WaylandInputTracker, create_wayland_overlay,
    map_portal_response,
};
use palito_dive::os::{
    CapturedFrame, KillSwitchFlag, MockOsAdapter, MockOverlayRenderer, MouseButton, NoopOverlay,
    NormalizedCoord, OsAdapter, OsError, OverlayRenderer, OverlayTarget, RegionRect, UiAction,
    map_normalized_to_region,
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
