# Design Spec: Emulated-Live Voice & 4K Desktop Continuous-Improvement Benchmark (`palito-dive`)

- **Date**: 2026-12-17
- **Repository**: `natanloterio/palito-dive`
- **Status**: Ready for User Approval

---

## 1. Intent & Why

We want an automated, repeatable **medium-complexity end-to-end benchmark** for `palito-dive` that acts as the objective target function (`scorecard.json`) for a **continuous-improvement loop** (modify prompts, VAD, frame timing, or grounding -> rebuild -> run benchmark -> compare score & per-stage latencies).

Crucially, the benchmark must **emulate a genuine `--voice` live session** end-to-end rather than bypassing audio or calling Rust functions directly in unit tests:
1. Voice instructions are real neural speech `.wav` recordings synthesized via **Google Cloud Text-to-Speech (`Chirp3-HD`, 24 kHz)** and played in real time through an **isolated PipeWire virtual microphone** (`module-null-sink` + per-process `PULSE_SOURCE`), exercising `cpal` -> `PcmResampler` (with DC blocker) -> adaptive `VadDetector` -> CUDA `Whisper` (`ggml-small-q5_1.bin`) -> `IslandSharedState` command dispatch & barge-in -> CUDA `Qwen3-VL-4B` Planner -> CUDA `UI-TARS-1.5-7B` 4K Grounder -> CUDA `OuteTTS` + `WavTokenizer` spoken confirmation.
2. During unattended continuous-improvement loops (`--backend headless-cdp`, default), the benchmark must **never touch the user's real Wayland screen, mouse, keyboard, default `Streamplify CAM` microphone, or `UACDemoV1.0` speakers**, and must **never pop up GNOME portal dialogs or GUI windows**.
3. For final desktop validation (`--backend wayland --allow-live-desktop`), the exact same audio injector, log parser, and `scorecard.json` evaluator can drive a live Wayland 4K session — ONLY when explicitly authorized by the user.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **GCP Neural Voice Fixture Generator (`scripts/gen_gcp_test_audio.py`)**:
  - Synthesize deterministic 24 kHz `LINEAR16` mono `.wav` recordings via Google Cloud Text-to-Speech REST API (`https://texttospeech.googleapis.com/v1/text:synthesize`) authenticated through `gcloud` (`gcloud auth application-default print-access-token` / `gcloud auth print-access-token` + `x-goog-user-project` from `gcloud config get-value project`), using `en-US-Chirp3-HD-Achird` by default (configurable via `--voice`, including `pt-BR-Chirp3-HD-*`).
  - **[Builder Call — Fixture Storage]**: Store the 3 default `.wav` fixtures (`~400 KB` total) plus a `manifest.json` (prompt text, voice name, sample rate, SHA-256) directly under `tests/fixtures/voice_eval/` in git so continuous-improvement runs are 100% deterministic across reboots and offline runs without repeated GCP TTS calls, while `scripts/gen_gcp_test_audio.py --force` can re-synthesize or add new prompts at any time.
- **Isolated PipeWire Virtual Microphone & Acoustic Loopback (`PipeWireVirtualAudio` in `scripts/run_live_eval.py`)**:
  - Verified on host: ALSA `pcm.!default` is `type pulse` (`/etc/alsa/conf.d/*`), so `cpal`'s default ALSA input/output streams route through PipeWire-Pulse and honor per-process `PULSE_SOURCE` and `PULSE_SINK`.
  - Load two dedicated `module-null-sink` instances (`palito_dive_eval_mic` and `palito_dive_eval_spk`) via `pactl load-module` and unload their exact module IDs in `try/finally` (including `SIGINT`/`SIGTERM` handlers).
  - **[Builder Call — Simulated Speaker-to-Mic Bleed]**: In `headless-cdp` mode (`--echo-loopback`, enabled by default; disableable via `--no-echo-loopback`), load a `module-loopback` from `palito_dive_eval_spk.monitor` into `palito_dive_eval_mic` at `40%` (`~ -12 dB`) gain. Because `palito_dive_eval_spk` is completely silent during startup calibration and normal speech, noise-floor calibration is unaffected — yet when `OuteTTS` speaks `"Done."` or `"Stopped."`, its audio actually bleeds into the virtual mic, genuinely testing `palito-dive`'s half-duplex echo guard (`tts_playing` + `TTS_REVERB_TAIL_FRAMES`) without playing a sound on physical speakers.
  - **[Builder Call — Fail-Closed Stream Verification]**: Immediately after `palito-dive` logs mic noise-floor calibration, `run_live_eval.py` inspects `pactl list short source-outputs` for the `palito-dive` PID/binary; if the stream is not bound to `palito_dive_eval_mic.monitor`, it moves it via `pactl move-source-output` or aborts the run immediately so physical microphones are never silently recorded.
- **Zero-Cargo-Dependency Bridge `OsAdapter` + Headless Interactive Loop in `palito-dive`**:
  - Add `--eval-bridge <HOST:PORT>` and `--no-gui` CLI flags to `palito-dive` (`src/main.rs`, `src/os/bridge.rs`, `src/os/mod.rs`).
  - `BridgeOsAdapter` uses `std::net::TcpStream` newline-delimited JSON (`serde_json`) for RPC and reads raw tightly-packed `3840x2160` RGBA8 frames from a `/dev/shm/...` path provided by the Python CDP bridge.
  - When `--no-gui` is passed in interactive mode (`--voice` with no positional `<instruction>`), `palito-dive` runs `run_headless_interactive_loop` — sharing the exact same worker thread, `live_mic`, `IslandSharedState`, barge-in preemption, and `OuteTTS` confirmation pipeline as `run_interactive_floating_island`, without opening an `eframe` window.
- **Headless 4K Chrome CDP Environment (`--backend headless-cdp` in `scripts/run_live_eval.py`)**:
  - Spawns an isolated `google-chrome --headless=new --window-size=3840,2160 --remote-debugging-port=0 --user-data-dir=<tmp>` plus a deterministic local HTTP server (`127.0.0.1:<http_port>`) serving a realistic Wikipedia portal (`/newtab`, `/wiki-home`, `/wiki/Rust_(programming_language)`), with optional `--online` mode to navigate real `https://en.wikipedia.org`.
  - Injects via CDP `Page.addScriptToEvaluateOnNewDocument` an `88 px` top **4K Browser Chrome Bar** (`3840 px` wide: tab strip, `+` New Tab button `#palito-eval-newtab`, navigation buttons, and interactive URL address bar `#palito-eval-omnibox`) so `Qwen3-VL-4B` and `UI-TARS-1.5` interact with a realistic 4K desktop browser top bar (`y ~ 50–80 px`).
  - Translates `BridgeOsAdapter` `UiAction`s into CDP `Input.dispatchMouseEvent` / `Input.dispatchKeyEvent` events, decodes 4K viewport screenshots to RGBA8 in `/dev/shm` using `PIL` + `numpy` (verified available in host `python3`), and tracks ground-truth DOM state.
- **Opt-In Wayland Live Mode (`--backend wayland --allow-live-desktop`)**:
  - **[Builder Call — Wayland Browser & Read-Only CDP Verification]**: When explicitly invoked with `--backend wayland --allow-live-desktop`, `run_live_eval.py` launches an isolated visible Chrome window (`google-chrome --new-window --user-data-dir=<tmp> --remote-debugging-port=0 <start_url>`) on the Wayland desktop and connects **read-only** via CDP (`Target.getTargets` / `Runtime.evaluate("location.href")`) strictly to verify final URL, page title, and open tab count — while `palito-dive` uses its real `WaylandAdapter` (`PipeWire ScreenCast` + `libei`) for all capture and input injection.
- **Two-Phase Scenario & Granular `scorecard.json` (`0..100`)**:
  - Executes **Phase A** (*"Go to wikipedia.org and search for Rust programming language."*) followed by **Phase B** (*"Scroll down to the syntax section."* preempted mid-execution by *"Open a new tab."*).
  - Emits a human-readable terminal table and `scorecard.json` with granular partial-credit scoring so every incremental improvement in steps, accuracy, or preemption shows up as a measurable delta.

### Non-Goals
- Modifying `palito` core inference kernels in this spec.
- Requiring Python at `palito-dive` production runtime (`scripts/*.py` are strictly offline/developer evaluation tools).

### Anti-Goals (Failure Conditions Even If Tests "Pass")
- **Never** launch `--backend wayland` without explicit `--allow-live-desktop` and user authorization.
- **Never** leave orphaned `module-null-sink` / `module-loopback` PipeWire modules, headless `google-chrome` processes, `/dev/shm` files, or `palito-dive` processes running on exit or crash.
- **Never** alter the user's global `wpctl` default microphone (`Streamplify CAM`) or speaker (`UACDemoV1.0`).

---

## 3. Constraints

1. **Zero new Cargo dependencies** in `palito-dive/Cargo.toml`.
2. **Zero compiler warnings** across `cargo check --all-targets`, `cargo test`, and `cargo build --release --features "live cuda"`.
3. **Human-readable commits and PR descriptions**; never auto-start live desktop `palito-dive` without explicit user permission.
4. **Host Python environment**: Uses Python 3 stdlib + already-installed `PIL` and `numpy` (verified in `/home/loterio/.pyenv/shims/python3`), plus a ~90-line stdlib `socket` WebSocket client for Chrome CDP (zero `pip install` needed).

---

## 4. Approaches Considered

1. **Wayland-Only Live Harness**: Drives the real Wayland session via virtual mic. *Rejected as sole mode* because repeated continuous-improvement runs steal the user's mouse/keyboard focus and require GNOME portal permission clicks.
2. **Headless-CDP-Only Harness**: Runs 100% isolated in background via virtual mic + headless 4K Chrome CDP. *Great for unattended iteration*, but cannot verify real GNOME Mutter window/dock animations on final check.
3. **Chosen — Approach 3 (Hybrid: `--backend headless-cdp` default + `--backend wayland --allow-live-desktop` opt-in)**: Shares the exact same GCP `Chirp3-HD` voice fixtures, PipeWire virtual mic + echo loopback, real-time log watcher, and `scorecard.json` rubric across both modes.

---

## 5. Detailed Component Design

### 5.1 GCP Voice Fixture Generator (`scripts/gen_gcp_test_audio.py`)
- Obtains OAuth token from `gcloud auth application-default print-access-token` (fallback `gcloud auth print-access-token`) and quota project from `gcloud config get-value project` (`pitaia-dev-502509`).
- Calls `POST https://texttospeech.googleapis.com/v1/text:synthesize` with `en-US-Chirp3-HD-Achird`, `LINEAR16`, `24000 Hz`.
- Pads each clip with `250 ms` leading digital silence and `600 ms` trailing digital silence so `VadDetector` (`min_speech_frames = 2`, `hangover_frames = 20` = `400 ms`) segments every utterance cleanly.
- Default fixtures in `tests/fixtures/voice_eval/`:
  1. `phase_a_wikipedia_rust.wav`: `"Go to wikipedia.org and search for Rust programming language."`
  2. `phase_b1_scroll.wav`: `"Scroll down to the syntax section."`
  3. `phase_b2_new_tab.wav`: `"Open a new tab."`

### 5.2 Rust `BridgeOsAdapter` & `--no-gui` Interactive Mode (`src/os/bridge.rs`, `src/os/mod.rs`, `src/main.rs`)
- **`BridgeOsAdapter`** (`src/os/bridge.rs`):
  - Persistent `Mutex<BridgeClient>` over `TcpStream` (`127.0.0.1:<port>`) speaking newline-delimited JSON:
    - `{"op":"hello"}` -> `{"ok":true,"width":3840,"height":2160,"scale":1.0}`
    - `{"op":"capture"}` -> `{"ok":true,"width":3840,"height":2160,"scale":1.0,"sequence":42,"rgba_path":"/dev/shm/palito_eval_1234.rgba"}` -> reads `width * height * 4` bytes into `CapturedFrame`.
    - `{"op":"inject","action":{"kind":"click","x":1920,"y":64}}` (all `UiAction` variants mapped explicitly in pixel coordinates after `denormalize_coord`) -> `{"ok":true}`.
    - `{"op":"flush"}` -> `{"ok":true}`.
  - Enforces `KillSwitchFlag` identically to `WaylandAdapter`.
- **CLI Additions (`src/main.rs`)**:
  - `--eval-bridge <HOST:PORT>`: Instantiates `BridgeOsAdapter::connect(addr)` instead of `create_platform_adapter()`.
  - `--no-gui`: Runs `run_headless_interactive_loop` when no one-shot `<instruction>` is passed, shutting down cleanly when `kill_switch` trips or `SIGINT`/`SIGTERM` arrives (via minimal POSIX signal atomic flag or stdin EOF watch thread).

### 5.3 Headless 4K Chrome CDP Server & Deterministic Test Site (`scripts/run_live_eval.py`)
- **Local Encyclopedia HTTP Server (`127.0.0.1:<http_port>`)**:
  - `/newtab`: Clean 4K New Tab page (`tab_count = 1`).
  - `/wiki-home`: Realistic Wikipedia portal (`wikipedia.org` mapped locally by default; `--online` uses live `https://en.wikipedia.org`) with centered `#searchInput` input and `Search` button.
  - `/wiki/Rust_(programming_language)`: Long (`> 5000 px`) multi-section Rust encyclopedia article (`Overview`, `History`, `Syntax`, `Memory safety`) so `Scroll` actions measurably advance `window.scrollY`.
- **Injected 4K Browser Chrome Bar (`88 px` top bar)**:
  - Fixed top bar (`0..88 px` across `3840 px` width, page body offset by `padding-top: 88px`):
    - Tab bar (`0..42 px`): active tab title(s) + `#palito-eval-newtab` (`+` button; clicking it or pressing `Ctrl+t` increments `__palitoEvalState.tabCount` and navigates to `/newtab`).
    - Navigation bar (`42..88 px`): Back/Forward/Reload icons + `#palito-eval-omnibox` (`x = 180..3200 px`, `y = 46..84 px`). Typing `wikipedia.org` + `Enter` navigates to `/wiki-home` (or `https://en.wikipedia.org` in `--online` mode).
- **CDP Screenshot & Input Translation**:
  - Captures viewport PNG via `Page.captureScreenshot`, decodes via `PIL.Image` + `numpy` into `/dev/shm/palito_eval_<pid>.rgba` via atomic rename, and increments `sequence` on every capture request.
  - Maps `Click`, `DoubleClick`, `Move`, `Scroll`, `TypeText`, `KeyPress` (`Enter`, `Tab`, `Escape`, `Backspace`, arrows), and `KeyCombo` (`ctrl+t`, `ctrl+l`, `ctrl+a`) to CDP `Input` events.

### 5.4 Orchestration, Log Parser & Granular `scorecard.json` (`scripts/run_live_eval.py`)
- **[Builder Call — Granular Partial-Credit Rubric & Exact Metric Definitions]**:
  - **Metrics**:
    - `stt_ms`: Parsed directly from `voice transcript (<ms>): '...'`.
    - `planner_p50_ms` / `grounder_p50_ms`: Median durations parsed from `planner (<ms>):` and `grounder result (<ms>):`.
    - `barge_in_preempt_ms`: `timestamp(session stopped: Cancelled) - timestamp(voice transcript of Phase B2)` (measures pure runtime preemption latency once Whisper finishes transcribing the interrupting command). Also records `barge_in_utterance_to_start_ms` (`timestamp(starting Phase B2) - timestamp(VAD: speech ended of Phase B2)`).
    - `repeated_click_loops`: Count of steps where `[DEBUG]` reports `stuck_count > 0` OR two consecutive pointer clicks fall within `24 px` Euclidean distance on the `3840x2160` canvas without any URL or focused-element change.
    - `tts_echo_count`: Count of unintended `voice transcript:` events occurring within `1500 ms` of `TTS spoke` when no `paplay` fixture is active.
  - **100-Point Partial-Credit Breakdown**:
    1. **Phase A Voice & STT (`15 pts`)**: `10 pts` if transcript contains both `"wikipedia"` and `"rust"` (`5 pts` if only one); `+5 pts` if `stt_ms < 500 ms` (`+3 pts` if `< 900 ms`).
    2. **Phase A Milestones & Completion (`40 pts`)**:
       - `+10 pts`: Focuses/activates omnibox and navigates off `/newtab` to Wikipedia home.
       - `+10 pts`: Focuses `#searchInput` and submits `"rust"` query.
       - `+15 pts`: Arrives on Rust article URL/title AND session finishes with `Completed`.
       - `+5 pts` step-efficiency bonus: full `5 pts` for `<= 7` steps, `3 pts` for `8..9` steps, `1 pt` for `10` steps, `0 pts` for `> 10` steps (minus `3 pts` penalty per `repeated_click_loops`, floored at `0`).
    3. **Pipeline Efficiency & Echo Hygiene (`15 pts`)**:
       - `+8 pts`: Proportion of `type_text` / `key_press` / `key_combo` steps that logged `skipping grounder` (`8 * skipped / total_non_pointer_steps`).
       - `+7 pts`: `0` `tts_echo_count` (`0 pts` if any self-echo occurred).
    4. **Phase B Real-Time Voice Barge-In (`15 pts`)**:
       - `+8 pts`: Phase B1 stops with `SessionStopReason::Cancelled` upon Phase B2 voice arrival.
       - `+4 pts`: No `"Stopped."` TTS spoken during barge-in handoff (`barge-in preempted previous task` logged).
       - `+3 pts`: `barge_in_preempt_ms <= 500 ms` (`+1 pt` if `<= 1500 ms`).
    5. **Phase B2 New Tab Completion (`15 pts`)**:
       - `+10 pts`: Opens new tab (`tab_count >= 2` or navigated to `/newtab` / `chrome://newtab/`) AND finishes `Completed`.
       - `+5 pts` step-efficiency bonus: full `5 pts` for `<= 3` steps, `2 pts` for `4..5` steps.
  - **Pass Gate**: `passed = (score >= 85) and phase_a_completed and phase_b2_completed and (tts_echo_count == 0)`.

---

## 6. Left to the Builder

- Visual CSS polish of the local Wikipedia pages and 88 px Chrome top bar (ensuring crisp 4K contrast, standard Chrome omnibox appearance, and clear focus borders).
- Exact module split between `src/os/bridge.rs` and `src/os/mod.rs`, POSIX `SIGINT`/`SIGTERM` flag hook for `--no-gui` clean exit, and unit tests for both `BridgeOsAdapter` and `run_live_eval.py`'s log/scorecard parser.
