use palito::manager::CancelFlag;
use palito_dive::os::KillSwitchFlag;
use palito_dive::ui::IslandSharedState;

#[test]
fn island_status_and_step_updates_are_reflected_in_snapshot() {
    let cancel = CancelFlag::new();
    let state = IslandSharedState::new(cancel);

    let initial = state.snapshot();
    assert_eq!(initial.status, "Idle");
    assert_eq!(initial.step_count, 0);
    assert_eq!(initial.last_action, "");
    assert!(!initial.recording_screen);
    assert!(!initial.mic_active);

    state.set_status("Planning next click...");
    state.set_step(3, "click(512, 240)");
    state.set_recording_screen(true);
    state.set_mic_active(true);

    let updated = state.snapshot();
    assert_eq!(updated.status, "Planning next click...");
    assert_eq!(updated.step_count, 3);
    assert_eq!(updated.last_action, "click(512, 240)");
    assert!(updated.recording_screen);
    assert!(updated.mic_active);
}

#[test]
fn island_mic_mute_toggle_flips_state_and_updates_mic_indicator() {
    let state = IslandSharedState::new(CancelFlag::new());
    assert!(!state.is_mic_muted());

    let muted = state.toggle_mic_muted();
    assert!(muted);
    assert!(state.is_mic_muted());
    assert!(!state.snapshot().mic_active);

    let unmuted = state.toggle_mic_muted();
    assert!(!unmuted);
    assert!(!state.is_mic_muted());
    assert!(state.snapshot().mic_active);
}

#[test]
fn island_kill_switch_triggers_cancel_flag_and_os_kill_switch() {
    let cancel = CancelFlag::new();
    let os_kill_switch = KillSwitchFlag::new();
    let state = IslandSharedState::new(cancel.clone()).with_kill_switch(os_kill_switch.clone());

    state.set_recording_screen(true);
    state.set_mic_active(true);
    assert!(!cancel.is_cancelled());
    assert!(!os_kill_switch.is_cancelled());
    assert!(!state.is_cancelled());

    state.trigger_kill_switch();

    assert!(cancel.is_cancelled());
    assert!(os_kill_switch.is_cancelled());
    assert!(state.is_cancelled());

    let snap = state.snapshot();
    assert_eq!(snap.status, "STOPPED (Kill Switch)");
    assert!(!snap.recording_screen);
    assert!(!snap.mic_active);
}

#[test]
fn island_request_close_sets_should_close_flag() {
    let state = IslandSharedState::new(CancelFlag::new());
    assert!(!state.should_close());

    state.request_close();
    assert!(state.should_close());
}
