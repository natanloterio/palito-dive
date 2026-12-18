use palito::manager::CancelFlag;
use palito_dive::os::KillSwitchFlag;
use palito_dive::ui::{DownloadProgress, IslandSharedState};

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

#[test]
fn island_command_sender_delivers_commands_and_tracks_busy_state() {
    let cancel = CancelFlag::new();
    let os_kill_switch = KillSwitchFlag::new();
    let state = IslandSharedState::new(cancel).with_kill_switch(os_kill_switch.clone());

    assert!(!state.has_command_sender());
    assert!(!state.is_busy());
    assert!(!state.submit_command("open terminal".to_string()));

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    state.attach_command_sender(tx);
    assert!(state.has_command_sender());

    // Whitespace-only commands are ignored.
    assert!(!state.submit_command("   ".to_string()));

    // Non-empty commands are trimmed and delivered cleanly.
    assert!(state.submit_command("  open firefox  ".to_string()));
    assert!(state.submit_command("focus editor".to_string()));
    assert_eq!(rx.recv().unwrap(), "open firefox");
    assert_eq!(rx.recv().unwrap(), "focus editor");

    // Busy state and cancel reset cycle cleanly between instructions.
    state.set_busy(true);
    assert!(state.is_busy());
    state.trigger_kill_switch();
    assert!(state.is_cancelled());
    assert!(os_kill_switch.is_cancelled());

    let fresh_cancel = state.reset_cancel();
    assert!(!fresh_cancel.is_cancelled());
    assert!(!state.is_cancelled());
    assert!(!os_kill_switch.is_cancelled());

    state.set_busy(false);
    assert!(!state.is_busy());

    // Clearing the sender closes the channel cleanly.
    state.clear_command_sender();
    assert!(!state.has_command_sender());
    assert!(!state.submit_command("after close".to_string()));
    assert!(rx.recv().is_err());
}

#[test]
fn island_mic_level_clamps_to_unit_interval_and_resets_on_mute() {
    let state = IslandSharedState::new(CancelFlag::new());
    assert_eq!(state.mic_level(), 0.0);

    state.set_mic_level(0.42);
    assert!((state.mic_level() - 0.42).abs() < 1e-6);

    // Clamps below 0.0 and above 1.0.
    state.set_mic_level(-0.75);
    assert_eq!(state.mic_level(), 0.0);

    state.set_mic_level(2.5);
    assert_eq!(state.mic_level(), 1.0);

    // Non-finite values sanitize to 0.0.
    state.set_mic_level(f32::NAN);
    assert_eq!(state.mic_level(), 0.0);

    state.set_mic_level(f32::INFINITY);
    assert_eq!(state.mic_level(), 0.0);

    state.set_mic_level(f32::NEG_INFINITY);
    assert_eq!(state.mic_level(), 0.0);

    // Muting resets the displayed VU level to 0.0.
    state.set_mic_level(0.8);
    assert!((state.mic_level() - 0.8).abs() < 1e-6);
    state.set_mic_muted(true);
    assert_eq!(state.mic_level(), 0.0);

    // Atomic handle reflects updates made from another thread/callback.
    state.set_mic_muted(false);
    let atomic = state.mic_level_atomic();
    atomic.store(0.65f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
    assert!((state.mic_level() - 0.65).abs() < 1e-6);
}

#[test]
fn island_download_progress_clamps_percent_and_clears_cleanly() {
    let state = IslandSharedState::new(CancelFlag::new());
    assert_eq!(state.snapshot().download, None);

    state.set_download_progress("whisper-base", 42.5, "120 MB / 280 MB");
    assert_eq!(
        state.snapshot().download,
        Some(DownloadProgress {
            model_name: "whisper-base".to_string(),
            percent: 42.5,
            detail: "120 MB / 280 MB".to_string(),
        })
    );

    // Clamps below 0.0 and above 100.0.
    state.set_download_progress("planner", -15.0, "starting");
    assert_eq!(
        state.snapshot().download,
        Some(DownloadProgress {
            model_name: "planner".to_string(),
            percent: 0.0,
            detail: "starting".to_string(),
        })
    );

    state.set_download_progress("planner", 142.0, "done");
    assert_eq!(
        state.snapshot().download,
        Some(DownloadProgress {
            model_name: "planner".to_string(),
            percent: 100.0,
            detail: "done".to_string(),
        })
    );

    // Non-finite values sanitize to 0.0.
    state.set_download_progress("stt", f32::NAN, "loading");
    assert_eq!(state.snapshot().download.unwrap().percent, 0.0);

    state.set_download_progress("stt", f32::INFINITY, "loading");
    assert_eq!(state.snapshot().download.unwrap().percent, 0.0);

    // Clearing resets download state to None.
    state.clear_download_progress();
    assert_eq!(state.snapshot().download, None);
}

#[test]
fn island_submit_command_while_busy_cancels_active_session_for_barge_in() {
    let cancel = CancelFlag::new();
    let os_kill_switch = KillSwitchFlag::new();
    let state = IslandSharedState::new(cancel.clone()).with_kill_switch(os_kill_switch.clone());

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    state.attach_command_sender(tx);

    // While idle, submitting a command must NOT cancel the flag.
    assert!(state.submit_command("Open Google Chrome.".to_string()));
    assert!(!cancel.is_cancelled());
    assert_eq!(rx.recv().unwrap(), "Open Google Chrome.");

    // While busy executing an instruction, a new voice/text command (barge-in)
    // must immediately cancel the active instruction's CancelFlag without tripping the permanent OS kill switch.
    state.set_busy(true);
    assert!(state.submit_command("Go to facebook.com.".to_string()));
    assert!(
        cancel.is_cancelled(),
        "barge-in command while busy must cancel active session CancelFlag immediately"
    );
    assert!(
        !os_kill_switch.is_cancelled(),
        "barge-in must not trip permanent OS kill switch"
    );
    assert_eq!(rx.recv().unwrap(), "Go to facebook.com.");
}

#[test]
fn island_voice_transcription_does_not_cancel_busy_session_until_valid_command_submitted() {
    let cancel = CancelFlag::new();
    let os_kill_switch = KillSwitchFlag::new();
    let state = IslandSharedState::new(cancel.clone()).with_kill_switch(os_kill_switch.clone());
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    state.attach_command_sender(tx);

    assert!(!state.is_voice_transcribing());
    assert!(!state.begin_voice_transcription());
    assert!(state.is_voice_transcribing());
    assert!(!cancel.is_cancelled());
    state.finish_voice_transcription();
    assert!(!state.is_voice_transcribing());

    // While busy executing a VLM step, starting STT (e.g. triggered by keyboard/room noise
    // that Whisper will transcribe as empty '') must NOT prematurely cancel `active_cancel`.
    let active_cancel = state.reset_cancel();
    state.set_busy(true);
    assert!(!state.begin_voice_transcription());
    assert!(state.is_voice_transcribing());
    assert!(
        !active_cancel.is_cancelled(),
        "raw VAD before Whisper confirms non-empty words must not abort an active task"
    );
    state.finish_voice_transcription();
    assert!(!active_cancel.is_cancelled());

    // Once Whisper confirms real words and calls `submit_command`, `active_cancel` cancels immediately.
    assert!(state.submit_command("Open a new tab.".to_string()));
    assert_eq!(rx.recv().unwrap(), "Open a new tab.");
    assert!(active_cancel.is_cancelled());
    assert!(!os_kill_switch.is_cancelled());

    // RAII guard clears voice_transcribing automatically on drop without cancelling busy turn.
    let active_cancel2 = state.reset_cancel();
    {
        let _guard = state.start_voice_transcription_guard();
        assert!(state.is_voice_transcribing());
        assert!(!active_cancel2.is_cancelled());
    }
    assert!(!state.is_voice_transcribing());

    // Regression test for Critical #1: if a worker immediately dequeues `cmd` on `rx` and
    // calls `reset_cancel()` while `is_busy()` is true, `submit_command` must only cancel
    // the PREVIOUS turn's CancelFlag, never the newly installed turn's CancelFlag.
    for _ in 0..50 {
        let prev_flag = state.reset_cancel();
        state.set_busy(true);
        let worker_state = state.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let (rx_local_tx, rx_local) = std::sync::mpsc::channel::<String>();
        state.attach_command_sender(rx_local_tx);
        let worker = std::thread::spawn(move || {
            let msg = rx_local.recv().unwrap();
            let new_flag = worker_state.reset_cancel();
            done_tx.send((msg, new_flag)).unwrap();
        });
        assert!(state.submit_command("Open a new tab.".to_string()));
        let (msg, new_flag) = done_rx.recv().unwrap();
        worker.join().unwrap();
        assert_eq!(msg, "Open a new tab.");
        assert!(prev_flag.is_cancelled());
        assert!(
            !new_flag.is_cancelled(),
            "submit_command must never cancel the newly reset CancelFlag of the barge-in turn"
        );
    }
}
