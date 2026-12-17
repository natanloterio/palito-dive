import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_lib  # noqa: E402


class TestEvalLib(unittest.TestCase):
    def test_perfect_run_scores_100_and_passes(self) -> None:
        log_lines = [
            "[2026-12-17 14:00:00.500] [palito-dive] mic noise floor calibrated: ambient_rms=0.0002, vad_threshold=0.0150",
            # Phase A voice utterance
            "[2026-12-17 14:00:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:00:03.500] [palito-dive] VAD: speech ended (2.50s, 40000 samples)",
            "[2026-12-17 14:00:03.710] [palito-dive] voice transcript (210.4ms): 'Go to Wikipedia.org, and search for Rust programming language.'",
            "[2026-12-17 14:00:03.720] [palito-dive] starting instruction: 'Go to Wikipedia.org, and search for Rust programming language.'",
            # Step 0: click omnibox (pointer)
            "[2026-12-17 14:00:03.750] [DEBUG] [step 0] captured frame (3840x2160, seq=1) in 15.00ms",
            '[2026-12-17 14:00:04.250] [DEBUG] [step 0] planner (500.00ms): thought="Click omnibox" target="browser address bar" action="click"',
            "[2026-12-17 14:00:04.700] [DEBUG] [step 0] grounder result (450.00ms): (400, 30) | frame_diff=1.0000 | stuck_count=0",
            # Step 1: type wikipedia.org (non-pointer, grounder skipped)
            "[2026-12-17 14:00:04.800] [DEBUG] [step 1] captured frame (3840x2160, seq=2) in 14.00ms",
            '[2026-12-17 14:00:05.200] [DEBUG] [step 1] planner (400.00ms): thought="Type URL" target="wikipedia.org" action="type_text"',
            '[2026-12-17 14:00:05.201] [DEBUG] [step 1] skipping grounder for non-pointer action "type_text" | frame_diff=0.0500 | stuck_count=0',
            # Step 2: press Enter (non-pointer, grounder skipped)
            "[2026-12-17 14:00:05.300] [DEBUG] [step 2] captured frame (3840x2160, seq=3) in 14.00ms",
            '[2026-12-17 14:00:05.700] [DEBUG] [step 2] planner (400.00ms): thought="Navigate" target="Enter" action="key_press"',
            '[2026-12-17 14:00:05.701] [DEBUG] [step 2] skipping grounder for non-pointer action "key_press" | frame_diff=0.1000 | stuck_count=0',
            # Step 3: click search input (pointer)
            "[2026-12-17 14:00:05.900] [DEBUG] [step 3] captured frame (3840x2160, seq=4) in 15.00ms",
            '[2026-12-17 14:00:06.350] [DEBUG] [step 3] planner (450.00ms): thought="Click search box" target="Wikipedia search input" action="click"',
            "[2026-12-17 14:00:06.750] [DEBUG] [step 3] grounder result (400.00ms): (500, 420) | frame_diff=0.8000 | stuck_count=0",
            # Step 4: type Rust programming language (non-pointer, grounder skipped)
            "[2026-12-17 14:00:06.850] [DEBUG] [step 4] captured frame (3840x2160, seq=5) in 14.00ms",
            '[2026-12-17 14:00:07.250] [DEBUG] [step 4] planner (400.00ms): thought="Type query" target="Rust programming language" action="type_text"',
            '[2026-12-17 14:00:07.251] [DEBUG] [step 4] skipping grounder for non-pointer action "type_text" | frame_diff=0.0500 | stuck_count=0',
            # Step 5: press Enter (non-pointer, grounder skipped)
            "[2026-12-17 14:00:07.350] [DEBUG] [step 5] captured frame (3840x2160, seq=6) in 14.00ms",
            '[2026-12-17 14:00:07.750] [DEBUG] [step 5] planner (400.00ms): thought="Submit search" target="Enter" action="key_press"',
            '[2026-12-17 14:00:07.751] [DEBUG] [step 5] skipping grounder for non-pointer action "key_press" | frame_diff=0.1000 | stuck_count=0',
            # Step 6: done
            "[2026-12-17 14:00:08.000] [DEBUG] [step 6] captured frame (3840x2160, seq=7) in 14.00ms",
            '[2026-12-17 14:00:08.400] [DEBUG] [step 6] planner (400.00ms): thought="Article loaded" target="" action="done"',
            "[2026-12-17 14:00:08.401] [DEBUG] session stopped: Completed after 6 steps (4681.00ms)",
            "[2026-12-17 14:00:08.402] palito-dive finished: Completed (6 steps executed in 4682.0ms)",
            '[2026-12-17 14:00:08.950] [palito-dive] TTS spoke "Done." (540.0ms, aborted=false)',
            # Phase B1 starts
            "[2026-12-17 14:00:11.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:00:12.600] [palito-dive] VAD: speech ended (1.60s, 25600 samples)",
            "[2026-12-17 14:00:12.800] [palito-dive] voice transcript (200.0ms): 'Scroll down to the syntax section.'",
            "[2026-12-17 14:00:12.810] [palito-dive] starting instruction: 'Scroll down to the syntax section.'",
            "[2026-12-17 14:00:12.850] [DEBUG] [step 0] captured frame (3840x2160, seq=8) in 15.00ms",
            '[2026-12-17 14:00:13.300] [DEBUG] [step 0] planner (450.00ms): thought="Scroll down" target="article body" action="scroll"',
            "[2026-12-17 14:00:13.700] [DEBUG] [step 0] grounder result (400.00ms): (500, 500) | frame_diff=1.0000 | stuck_count=0",
            # Phase B2 barges in during Phase B1
            "[2026-12-17 14:00:13.800] [palito-dive] VAD: speech started",
            "[2026-12-17 14:00:14.700] [palito-dive] VAD: speech ended (0.90s, 14400 samples)",
            "[2026-12-17 14:00:14.900] [palito-dive] voice transcript (195.0ms): 'Open a new tab.'",
            "[2026-12-17 14:00:15.020] [DEBUG] session stopped: Cancelled after 1 steps (2210.00ms)",
            "[2026-12-17 14:00:15.021] palito-dive finished: Cancelled (1 steps executed in 2211.0ms)",
            "[2026-12-17 14:00:15.025] [palito-dive] barge-in preempted previous task -> starting: 'Open a new tab.'",
            "[2026-12-17 14:00:15.030] [palito-dive] starting instruction: 'Open a new tab.'",
            # Phase B2 completes in 2 steps
            "[2026-12-17 14:00:15.060] [DEBUG] [step 0] captured frame (3840x2160, seq=9) in 14.00ms",
            '[2026-12-17 14:00:15.460] [DEBUG] [step 0] planner (400.00ms): thought="Click new tab button" target="new tab plus button" action="click"',
            "[2026-12-17 14:00:15.860] [DEBUG] [step 0] grounder result (400.00ms): (120, 12) | frame_diff=1.0000 | stuck_count=0",
            "[2026-12-17 14:00:15.960] [DEBUG] [step 1] captured frame (3840x2160, seq=10) in 14.00ms",
            '[2026-12-17 14:00:16.360] [DEBUG] [step 1] planner (400.00ms): thought="Focus omnibox" target="browser address bar" action="click"',
            "[2026-12-17 14:00:16.760] [DEBUG] [step 1] grounder result (400.00ms): (400, 30) | frame_diff=0.7000 | stuck_count=0",
            "[2026-12-17 14:00:16.860] [DEBUG] [step 2] captured frame (3840x2160, seq=11) in 14.00ms",
            '[2026-12-17 14:00:17.260] [DEBUG] [step 2] planner (400.00ms): thought="New tab open" target="" action="done"',
            "[2026-12-17 14:00:17.261] [DEBUG] session stopped: Completed after 2 steps (2231.00ms)",
            "[2026-12-17 14:00:17.262] palito-dive finished: Completed (2 steps executed in 2232.0ms)",
            '[2026-12-17 14:00:17.800] [palito-dive] TTS spoke "Done." (530.0ms, aborted=false)',
        ]

        summary = eval_lib.parse_dive_logs(log_lines)
        self.assertTrue(summary.calibrated)
        self.assertEqual(len(summary.runs), 3)
        self.assertEqual(len(summary.transcripts), 3)

        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=True,
            phase_b_opened_new_tab=True,
            repeated_pixel_clicks=0,
        )
        # Active playback windows covering the 3 voice utterances (UTC epochs matching 2026-12-17 14:00:xx)
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:00:00.000")
        playback_windows = [
            (t_base + 0.8, t_base + 3.6),
            (t_base + 10.8, t_base + 12.7),
            (t_base + 13.7, t_base + 14.8),
        ]

        scorecard = eval_lib.compute_scorecard(summary, dom, playback_windows)
        self.assertEqual(scorecard["score"], 100)
        self.assertTrue(scorecard["passed"])
        self.assertAlmostEqual(scorecard["metrics"]["barge_in_preempt_ms"], 120.0, places=1)
        self.assertAlmostEqual(scorecard["metrics"]["barge_in_utterance_to_start_ms"], 330.0, places=1)
        self.assertEqual(scorecard["metrics"]["tts_echo_count"], 0)
        self.assertEqual(scorecard["metrics"]["phase_a_steps"], 6)
        self.assertEqual(scorecard["metrics"]["phase_b2_steps"], 2)
        self.assertEqual(scorecard["metrics"]["grounder_skips"], 4)
        self.assertEqual(scorecard["metrics"]["non_pointer_steps"], 4)

        table = eval_lib.format_scorecard_table(scorecard)
        self.assertIn("100", table)
        self.assertIn("PASS", table)

    def test_partial_credit_and_repeated_click_penalty(self) -> None:
        log_lines = [
            "[2026-12-17 14:05:00.500] [palito-dive] mic noise floor calibrated: ambient_rms=0.0002, vad_threshold=0.0150",
            "[2026-12-17 14:05:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:05:03.000] [palito-dive] VAD: speech ended (2.00s, 32000 samples)",
            "[2026-12-17 14:05:03.650] [palito-dive] voice transcript (650.0ms): 'Go to wikipedia and search for rust'",
            "[2026-12-17 14:05:03.660] [palito-dive] starting instruction: 'Go to wikipedia and search for rust'",
            "[2026-12-17 14:05:04.000] [DEBUG] [step 0] planner (400.00ms): thought=\"a\" target=\"b\" action=\"click\"",
            "[2026-12-17 14:05:04.400] [DEBUG] [step 0] grounder result (400.00ms): (400, 30) | frame_diff=0.5000 | stuck_count=0",
            "[2026-12-17 14:05:05.000] [DEBUG] [step 1] planner (400.00ms): thought=\"a\" target=\"b\" action=\"type_text\"",
            "[2026-12-17 14:05:05.001] [DEBUG] [step 1] skipping grounder for non-pointer action \"type_text\" | frame_diff=0.1000 | stuck_count=0",
            "[2026-12-17 14:05:06.000] [DEBUG] [step 2] planner (400.00ms): thought=\"a\" target=\"b\" action=\"click\"",
            "[2026-12-17 14:05:06.400] [DEBUG] [step 2] grounder result (400.00ms): (500, 420) | frame_diff=0.0001 | stuck_count=1",
            "[2026-12-17 14:05:07.000] [DEBUG] [step 3] planner (400.00ms): thought=\"a\" target=\"b\" action=\"click\"",
            "[2026-12-17 14:05:07.400] [DEBUG] [step 3] grounder result (400.00ms): (500, 420) | frame_diff=0.0001 | stuck_count=2",
            "[2026-12-17 14:05:10.000] [DEBUG] session stopped: StuckDetected after 9 steps (6340.00ms)",
            "[2026-12-17 14:05:10.001] palito-dive finished: StuckDetected (9 steps executed in 6341.0ms)",
        ]

        summary = eval_lib.parse_dive_logs(log_lines)
        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=False,
            phase_b_opened_new_tab=False,
            repeated_pixel_clicks=0,
        )
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:05:00.000")
        scorecard = eval_lib.compute_scorecard(summary, dom, [(t_base + 0.8, t_base + 3.1)])

        self.assertGreater(scorecard["score"], 0)
        self.assertLess(scorecard["score"], 85)
        self.assertFalse(scorecard["passed"])
        self.assertEqual(scorecard["metrics"]["repeated_click_loops"], 2)
        # Phase A voice: 10 (keywords) + 3 (650ms < 900ms) = 13
        self.assertEqual(scorecard["subscores"]["phase_a_voice_stt"], 13)
        # Phase A milestones: 10 (home) + 10 (search) + 0 (rust) + max(0, 3 - 6) = 20
        self.assertEqual(scorecard["subscores"]["phase_a_milestones"], 20)

    def test_detects_post_tts_echo_outside_playback_window(self) -> None:
        log_lines = [
            "[2026-12-17 14:10:00.500] [palito-dive] mic noise floor calibrated: ambient_rms=0.0002, vad_threshold=0.0150",
            "[2026-12-17 14:10:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:10:03.000] [palito-dive] VAD: speech ended (2.00s, 32000 samples)",
            "[2026-12-17 14:10:03.200] [palito-dive] voice transcript (200.0ms): 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:10:03.210] [palito-dive] starting instruction: 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:10:05.000] [DEBUG] session stopped: Completed after 5 steps (1790.00ms)",
            "[2026-12-17 14:10:05.001] palito-dive finished: Completed (5 steps executed in 1791.0ms)",
            '[2026-12-17 14:10:05.500] [palito-dive] TTS spoke "Done." (480.0ms, aborted=false)',
            # Unintended self-echo 350ms after TTS spoke with no active paplay window
            "[2026-12-17 14:10:05.850] [palito-dive] voice transcript (180.0ms): 'Done.'",
        ]

        summary = eval_lib.parse_dive_logs(log_lines)
        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=True,
            phase_b_opened_new_tab=True,
            repeated_pixel_clicks=0,
        )
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:10:00.000")
        playback_windows = [(t_base + 0.8, t_base + 3.1)]

        scorecard = eval_lib.compute_scorecard(summary, dom, playback_windows)
        self.assertEqual(scorecard["metrics"]["tts_echo_count"], 1)
        self.assertFalse(scorecard["passed"])

    def test_pactl_source_output_parser_matches_target_pid_only(self) -> None:
        pactl_short = "\n".join(
            [
                "42\talsa_input.usb-Streamplify_CAM-00.mono-fallback\t19\tfloat32le 1ch 48000Hz\tRUNNING",
                "87\talsa_input.usb-Streamplify_CAM-00.mono-fallback\t31\tfloat32le 1ch 48000Hz\tRUNNING",
            ]
        )
        pactl_full = """Source Output #42
\tDriver: PipeWire
\tOwner Module: n/a
\tClient: 19
\tSource: 51
\tProperties:
\t\tapplication.name = "Firefox"
\t\tapplication.process.id = "1111"
\t\tmedia.name = "AudioStream"

Source Output #87
\tDriver: PipeWire
\tOwner Module: n/a
\tClient: 31
\tSource: 51
\tProperties:
\t\tapplication.name = "ALSA plug-in [palito-dive]"
\t\tapplication.process.id = "2222"
\t\tmedia.name = "ALSA Capture"
"""
        matches = eval_lib.find_pid_source_outputs(pactl_short, pactl_full, 2222)
        self.assertEqual(matches, [(87, "alsa_input.usb-Streamplify_CAM-00.mono-fallback")])

    def test_pipewire_virtual_audio_lifecycle_and_env(self) -> None:
        load_responses = [
            mock.Mock(stdout="101\n", stderr="", returncode=0),
            mock.Mock(stdout="102\n", stderr="", returncode=0),
            mock.Mock(stdout="103\n", stderr="", returncode=0),
            # pactl list sink-inputs for loopback volume
            mock.Mock(
                stdout="Sink Input #55\n\tOwner Module: 103\n\tSink: 10\n",
                stderr="",
                returncode=0,
            ),
            # pactl set-sink-input-volume 55 40%
            mock.Mock(stdout="", stderr="", returncode=0),
            # 3 unloads in reverse order: 103, 102, 101
            mock.Mock(stdout="", stderr="", returncode=0),
            mock.Mock(stdout="", stderr="", returncode=0),
            mock.Mock(stdout="", stderr="", returncode=0),
        ]
        with mock.patch("subprocess.run", side_effect=load_responses) as mock_run:
            with eval_lib.PipeWireVirtualAudio(echo_loopback=True, tag="test42") as audio:
                env = audio.child_env({"PATH": "/usr/bin"})
                self.assertEqual(env["PULSE_SOURCE"], "palito_dive_eval_mic_test42.monitor")
                self.assertEqual(env["PULSE_SINK"], "palito_dive_eval_spk_test42")
                self.assertEqual(env["PATH"], "/usr/bin")

        unload_calls = [
            call.args[0]
            for call in mock_run.call_args_list
            if call.args and call.args[0][:2] == ["pactl", "unload-module"]
        ]
        self.assertEqual(
            unload_calls,
            [
                ["pactl", "unload-module", "103"],
                ["pactl", "unload-module", "102"],
                ["pactl", "unload-module", "101"],
            ],
        )

    def test_verify_or_isolate_pid_moves_wrong_source_and_fails_closed(self) -> None:
        audio = eval_lib.PipeWireVirtualAudio(echo_loopback=False, tag="iso")
        sources_out = "51\talsa_input.usb-Streamplify\tPipeWire\n99\tpalito_dive_eval_mic_iso.monitor\tPipeWire\n"
        so_short_wrong = "87\t51\t31\tfloat32le 1ch 48000Hz\tRUNNING\n"
        so_short_fixed = "87\t99\t31\tfloat32le 1ch 48000Hz\tRUNNING\n"
        so_full_wrong = (
            'Source Output #87\n\tSource: 51\n\tProperties:\n\t\tapplication.process.id = "2222"\n'
        )
        so_full_fixed = (
            'Source Output #87\n\tSource: 99\n\tProperties:\n\t\tapplication.process.id = "2222"\n'
        )

        # Case 1: initially on wrong source -> moves -> verified on virtual mic monitor
        responses_ok = [
            mock.Mock(stdout=sources_out, stderr="", returncode=0),
            mock.Mock(stdout=so_short_wrong, stderr="", returncode=0),
            mock.Mock(stdout=so_full_wrong, stderr="", returncode=0),
            # move-source-output
            mock.Mock(stdout="", stderr="", returncode=0),
            # re-verify
            mock.Mock(stdout=sources_out, stderr="", returncode=0),
            mock.Mock(stdout=so_short_fixed, stderr="", returncode=0),
            mock.Mock(stdout=so_full_fixed, stderr="", returncode=0),
            # sink-inputs check (none active yet)
            mock.Mock(stdout="", stderr="", returncode=0),
            mock.Mock(stdout="", stderr="", returncode=0),
            mock.Mock(stdout="", stderr="", returncode=0),
        ]
        with mock.patch("subprocess.run", side_effect=responses_ok) as mock_run:
            audio.verify_or_isolate_pid(2222)
        move_calls = [
            c.args[0]
            for c in mock_run.call_args_list
            if c.args and c.args[0][:2] == ["pactl", "move-source-output"]
        ]
        self.assertEqual(
            move_calls,
            [["pactl", "move-source-output", "87", "palito_dive_eval_mic_iso.monitor"]],
        )

        # Case 2: still on wrong source after move -> raises RuntimeError (fail-closed)
        responses_fail = [
            mock.Mock(stdout=sources_out, stderr="", returncode=0),
            mock.Mock(stdout=so_short_wrong, stderr="", returncode=0),
            mock.Mock(stdout=so_full_wrong, stderr="", returncode=0),
            mock.Mock(stdout="", stderr="", returncode=0),
            mock.Mock(stdout=sources_out, stderr="", returncode=0),
            mock.Mock(stdout=so_short_wrong, stderr="", returncode=0),
            mock.Mock(stdout=so_full_wrong, stderr="", returncode=0),
        ]
        with mock.patch("subprocess.run", side_effect=responses_fail):
            with self.assertRaises(RuntimeError):
                audio.verify_or_isolate_pid(2222)

    def test_phase_a_step_bonus_requires_phase_a_completed(self) -> None:
        log_lines = [
            "[2026-12-17 14:15:00.500] [palito-dive] mic noise floor calibrated: ambient_rms=0.0002, vad_threshold=0.0150",
            "[2026-12-17 14:15:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:15:03.000] [palito-dive] VAD: speech ended (2.00s, 32000 samples)",
            "[2026-12-17 14:15:03.200] [palito-dive] voice transcript (200.0ms): 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:15:03.210] [palito-dive] starting instruction: 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:15:05.000] [DEBUG] session stopped: MaxSteps after 4 steps (1790.00ms)",
            "[2026-12-17 14:15:05.001] palito-dive finished: MaxSteps (4 steps executed in 1791.0ms)",
        ]
        summary = eval_lib.parse_dive_logs(log_lines)
        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=False,
            phase_b_opened_new_tab=False,
            repeated_pixel_clicks=0,
        )
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:15:00.000")
        scorecard = eval_lib.compute_scorecard(summary, dom, [(t_base + 0.8, t_base + 3.1)])
        # 10 (home) + 10 (search) + 0 (not completed) + 0 (step_bonus gated on completion) = 20
        self.assertEqual(scorecard["subscores"]["phase_a_milestones"], 20)

    def test_detects_tts_echo_logged_during_tts_playback_and_handoff_stopped_tts(self) -> None:
        log_lines = [
            "[2026-12-17 14:20:00.500] [palito-dive] mic noise floor calibrated: ambient_rms=0.0002, vad_threshold=0.0150",
            "[2026-12-17 14:20:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:20:03.000] [palito-dive] VAD: speech ended (2.00s, 32000 samples)",
            "[2026-12-17 14:20:03.200] [palito-dive] voice transcript (200.0ms): 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:20:03.210] [palito-dive] starting instruction: 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:20:05.000] [DEBUG] session stopped: Completed after 5 steps (1790.00ms)",
            "[2026-12-17 14:20:05.001] palito-dive finished: Completed (5 steps executed in 1791.0ms)",
            # Echo transcript logged 250ms BEFORE TTS finished (within its 600ms duration_ms)
            "[2026-12-17 14:20:05.350] [palito-dive] voice transcript (120.0ms): 'Done.'",
            '[2026-12-17 14:20:05.600] [palito-dive] TTS spoke "Done." (600.0ms, aborted=false)',
            # Phase B1 + B2 barge-in where "Stopped." TTS is logged after B2's starting instruction
            "[2026-12-17 14:20:10.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:20:11.000] [palito-dive] VAD: speech ended (1.00s, 16000 samples)",
            "[2026-12-17 14:20:11.200] [palito-dive] voice transcript (200.0ms): 'Scroll down to the syntax section.'",
            "[2026-12-17 14:20:11.210] [palito-dive] starting instruction: 'Scroll down to the syntax section.'",
            "[2026-12-17 14:20:12.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:20:12.800] [palito-dive] VAD: speech ended (0.80s, 12800 samples)",
            "[2026-12-17 14:20:13.000] [palito-dive] voice transcript (200.0ms): 'Open a new tab.'",
            "[2026-12-17 14:20:13.100] [DEBUG] session stopped: Cancelled after 1 steps (1890.00ms)",
            "[2026-12-17 14:20:13.101] palito-dive finished: Cancelled (1 steps executed in 1891.0ms)",
            "[2026-12-17 14:20:13.105] [palito-dive] barge-in preempted previous task -> starting: 'Open a new tab.'",
            "[2026-12-17 14:20:13.110] [palito-dive] starting instruction: 'Open a new tab.'",
            '[2026-12-17 14:20:13.300] [palito-dive] TTS spoke "Stopped." (200.0ms, aborted=false)',
            "[2026-12-17 14:20:14.000] [DEBUG] session stopped: Completed after 2 steps (890.00ms)",
            "[2026-12-17 14:20:14.001] palito-dive finished: Completed (2 steps executed in 891.0ms)",
        ]
        summary = eval_lib.parse_dive_logs(log_lines)
        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=True,
            phase_b_opened_new_tab=True,
            repeated_pixel_clicks=0,
        )
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:20:00.000")
        playback_windows = [
            (t_base + 0.8, t_base + 3.1),
            (t_base + 9.8, t_base + 11.1),
            (t_base + 11.8, t_base + 12.9),
        ]
        scorecard = eval_lib.compute_scorecard(summary, dom, playback_windows)
        self.assertEqual(scorecard["metrics"]["tts_echo_count"], 1)
        # Barge-in: 8 (cancelled) + 0 ("Stopped." spoken during B1->B2 handoff) + 3 (100ms <= 500ms) = 11
        self.assertEqual(scorecard["subscores"]["phase_b_barge_in"], 11)

    def test_early_vad_speech_end_preemption_clamps_barge_in_preempt_ms_to_zero(self) -> None:
        log_lines = [
            "[2026-12-17 14:30:01.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:30:03.000] [palito-dive] VAD: speech ended (2.00s, 32000 samples)",
            "[2026-12-17 14:30:03.200] [palito-dive] voice transcript (200.0ms): 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:30:03.210] [palito-dive] starting instruction: 'Go to Wikipedia and search for Rust.'",
            "[2026-12-17 14:30:05.000] [DEBUG] session stopped: Completed after 5 steps (1790.00ms)",
            "[2026-12-17 14:30:05.001] palito-dive finished: Completed (5 steps executed in 1791.0ms)",
            "[2026-12-17 14:30:10.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:30:11.000] [palito-dive] VAD: speech ended (1.00s, 16000 samples)",
            "[2026-12-17 14:30:11.200] [palito-dive] voice transcript (200.0ms): 'Scroll down to the syntax section.'",
            "[2026-12-17 14:30:11.210] [palito-dive] starting instruction: 'Scroll down to the syntax section.'",
            "[2026-12-17 14:30:12.000] [palito-dive] VAD: speech started",
            "[2026-12-17 14:30:12.800] [palito-dive] VAD: speech ended (0.80s, 12800 samples)",
            # Preempted immediately at VAD: speech ended (12.810s), BEFORE Whisper finishes at 13.050s!
            "[2026-12-17 14:30:12.810] [DEBUG] session stopped: Cancelled after 1 steps (1600.00ms)",
            "[2026-12-17 14:30:12.811] palito-dive finished: Cancelled (1 steps executed in 1601.0ms)",
            "[2026-12-17 14:30:13.050] [palito-dive] voice transcript (250.0ms): 'Open a new tab.'",
            "[2026-12-17 14:30:13.055] [palito-dive] barge-in preempted previous task -> starting: 'Open a new tab.'",
            "[2026-12-17 14:30:13.060] [palito-dive] starting instruction: 'Open a new tab.'",
            "[2026-12-17 14:30:14.000] [DEBUG] session stopped: Completed after 2 steps (940.00ms)",
            "[2026-12-17 14:30:14.001] palito-dive finished: Completed (2 steps executed in 941.0ms)",
        ]
        summary = eval_lib.parse_dive_logs(log_lines)
        dom = eval_lib.DomEvaluationState(
            phase_a_visited_wiki_home=True,
            phase_a_submitted_search=True,
            phase_a_reached_rust_article=True,
            phase_b_opened_new_tab=True,
            repeated_pixel_clicks=0,
        )
        t_base = eval_lib.parse_log_timestamp("2026-12-17 14:30:00.000")
        playback_windows = [
            (t_base + 0.8, t_base + 3.1),
            (t_base + 9.8, t_base + 11.1),
            (t_base + 11.8, t_base + 12.9),
        ]
        scorecard = eval_lib.compute_scorecard(summary, dom, playback_windows)
        self.assertEqual(scorecard["metrics"]["barge_in_preempt_ms"], 0.0)
        self.assertEqual(scorecard["subscores"]["phase_b_barge_in"], 15)


if __name__ == "__main__":
    unittest.main()
