# Emulated-Live Voice & 4K Desktop Benchmark Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an automated, deterministic end-to-end voice + 4K browser evaluation harness (`scorecard.json`) for `palito-dive` using GCP `Chirp3-HD` neural speech fixtures, an isolated PipeWire virtual microphone with simulated speaker bleed, and a zero-dependency Rust `BridgeOsAdapter` driving headless 4K Chrome via CDP (plus opt-in Wayland validation).

**Architecture:** `palito-dive` gains a pure-stdlib `BridgeOsAdapter` (`src/os/bridge.rs`, `--eval-bridge <HOST:PORT>`) and headless interactive loop (`--no-gui` sharing the adaptive-VAD, barge-in, and TTS echo-guard worker in `src/main.rs`) communicating over newline-delimited TCP JSON and `/dev/shm` RGBA8 frames. Offline Python evaluation scripts synthesize/cache 24 kHz GCP `Chirp3-HD` `.wav` prompts (`scripts/gen_gcp_test_audio.py`), isolate audio via PipeWire `module-null-sink` + `module-loopback` (`scripts/eval_lib.py`), host a 4K headless Chrome CDP bridge with an injected 88 px browser omnibox/tab bar + local Wikipedia portal, execute Phase A (navigation + search) and Phase B (mid-step voice barge-in), and score timestamped telemetry into `scorecard.json` (`scripts/run_live_eval.py`).

**Tech Stack:** Rust 2024 (`std::net::TcpStream`, `serde_json`, `clap`, `cpal`, zero new Cargo crates), Python 3.11+ stdlib + host `PIL`/`numpy` (offline eval scripts only), PipeWire (`pactl`, `paplay`), Google Chrome Headless CDP, Google Cloud Text-to-Speech REST API (`Chirp3-HD`).

**Spec:** `docs/superpowers/specs/2026-12-17-live-voice-eval-harness-design.md`

## Global Constraints

- **Zero new Cargo dependencies** in `palito-dive/Cargo.toml` (`Cargo.lock` is gitignored — never stage it; leave untracked `dist/`, `memory/`, `palito.toml`, `racius-exploits-final.md`, `trojan-horse/` untouched).
- **Zero compiler warnings** across `cargo test` and `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo build --release --features "live cuda"`.
- **Never launch live Wayland `palito-dive`** (`--backend wayland`) without explicit `--allow-live-desktop` and direct user authorization; never use `pkill -f` with binary paths (use `pkill -x palito-dive` only if ever needed).
- **Never mutate global PipeWire defaults** (`wpctl` default source `Streamplify CAM` or sink `UACDemoV1.0`); route audio exclusively via per-process `PULSE_SOURCE` / `PULSE_SINK` and verify/move stream attachment fail-closed via `pactl`.
- **Zero orphaned processes or artifacts**: always clean up `google-chrome`, `palito-dive`, `/dev/shm/palito_eval_*.rgba`, and PipeWire `module-null-sink` / `module-loopback` module IDs in `finally`.
- **Human-readable git commit messages and PR descriptions**.

## Review Focus

1. **Truncated or missing `/dev/shm` RGBA8 frame file (`bytes != width * height * 4`)**: `BridgeOsAdapter::capture_frame()` must return `Err(OsError::CaptureFailed(...))` rather than panicking or returning a malformed `CapturedFrame` (pinned in Task 1).
2. **Bridge TCP error response (`{"ok":false,"error":"..."}`) or socket disconnect**: `BridgeOsAdapter` must surface `OsError::CaptureFailed` / `OsError::InjectionFailed` with bounded socket timeouts (`10s`) rather than hanging or panicking (pinned in Task 1).
3. **`palito-dive --no-gui` interactive mode clean exit on parent `stdin` EOF**: Closing the child's `stdin` pipe must shut down the interactive worker and exit with status `0` within `< 1s` without opening a GUI window or hanging on `rx.recv()` (pinned in Task 1).
4. **GCP TTS `LINEAR16` returning a RIFF/WAVE container inside `audioContent`**: `gen_gcp_test_audio.py` must parse the RIFF `WAVE` container via `wave` before adding `250 ms` leading / `600 ms` trailing silence so RIFF header bytes are never emitted as an audible impulse click or doubly wrapped (pinned in Task 2).
5. **Whisper transcript punctuation/casing variations and multi-session log boundaries**: `eval_lib.py` must normalize case/punctuation when scoring STT intent, attribute steps/cancels strictly to each `starting instruction:` block, and flag any post-TTS echo transcript within `1500 ms` (pinned in Task 3).

---

### Task 1: Rust `BridgeOsAdapter` and `--eval-bridge` + `--no-gui` Interactive Mode

**Files:**
- Create: `src/os/bridge.rs`
- Modify: `src/os/mod.rs`
- Modify: `src/main.rs`
- Test: `tests/bridge_adapter_tests.rs`

**Interfaces:**
- Produces in `palito_dive::os::bridge` (re-exported at `palito_dive::os::BridgeOsAdapter`):
  - `pub struct BridgeOsAdapter` implementing `OsAdapter`
  - `BridgeOsAdapter::connect(addr: &str) -> OsResult<Self>`: connects via `TcpStream` (read/write timeout `10s`), sends `{"op":"hello"}\n`, expects `{"ok":true,"width":u32,"height":u32,"scale":f64}` and initializes `RegionRect::from_physical(0.0, 0.0, width, height, scale)` and `KillSwitchFlag::new()`.
  - Wire JSON requests sent by `BridgeOsAdapter` (one compact JSON object + `\n` per request):
    - `{"op":"hello"}`
    - `{"op":"capture"}` -> expects `{"ok":true,"width":u32,"height":u32,"scale":f64,"sequence":u64,"rgba_path":"/dev/shm/..."}`
    - `{"op":"inject","action": <BridgeWireAction>}` -> expects `{"ok":true}` where `<BridgeWireAction>` maps normalized `0..=1000` coordinates to physical pixels `(px, py)` via `map_normalized_to_region(coord, region)` multiplied by `region.scale`:
      - `{"kind":"move","x":f64,"y":f64}`
      - `{"kind":"click","x":f64,"y":f64,"button":"left"|"right"|"middle"}`
      - `{"kind":"double_click","x":f64,"y":f64,"button":"left"|"right"|"middle"}`
      - `{"kind":"mouse_down","x":f64,"y":f64,"button":"left"|"right"|"middle"}`
      - `{"kind":"mouse_up","x":f64,"y":f64,"button":"left"|"right"|"middle"}`
      - `{"kind":"scroll","x":f64,"y":f64,"dx":f64,"dy":f64}`
      - `{"kind":"type_text","text":String}`
      - `{"kind":"key_press","key":String}`
      - `{"kind":"key_combo","keys":Vec<String>}`
      - `{"kind":"wait","millis":u64}`
    - `{"op":"flush"}` -> expects `{"ok":true}`
- Produces in `src/main.rs` CLI:
  - `--eval-bridge <ADDR>` (`Option<String>` on `Cli`): selects `Arc::new(BridgeOsAdapter::connect(&addr)?)` instead of `connect_wayland_adapter(...)` (works with or without `--features wayland`).
  - Interactive mode (`cli_instruction.is_none()`): when `--no-gui` is passed (with `--voice` or `--eval-bridge`), runs `run_interactive_session(manager, session, cli.voice, cli.mic_muted, tts_configured, cli.no_gui)` — reusing the exact interactive worker from `run_interactive_floating_island`, and when `no_gui` is `true` (or `not(feature = "gui")`), spawning a lightweight `stdin` EOF watcher thread (`io::stdin().read(&mut [0u8; 1])` until `Ok(0)` or `Err(_)`) that calls `island.request_close()` while the main thread polls `island.should_close() || session.os().kill_switch_flag().is_cancelled()` every `25 ms`. (Note: preserve existing `stdin` one-shot text piping when `!cli.voice && cli.eval_bridge.is_none() && cli.no_gui` so non-interactive piped CLI usage remains unchanged.)

- [ ] **Step 1: Write failing integration tests in `tests/bridge_adapter_tests.rs`**

Cover these 5 tests using an ephemeral `TcpListener::bind("127.0.0.1:0")` and a temp file in `std::env::temp_dir()`:
1. `bridge_connect_and_capture_reads_rgba_frame`: mock server replies to `hello` (`3840x2160`, `scale: 1.0`) and `capture` (`4x2` RGBA buffer on disk, `sequence: 7`); asserts `frame.width == 4`, `frame.height == 2`, `frame.sequence == 7`, `frame.rgba.len() == 32`.
2. `bridge_capture_rejects_truncated_shm_file`: mock server returns `width: 4, height: 4` (`64` expected bytes) pointing to a `10`-byte file; asserts `matches!(adapter.capture_frame(), Err(OsError::CaptureFailed(_)))`.
3. `bridge_surfaces_server_error_and_respects_kill_switch`: mock server replies `{"ok":false,"error":"cdpboom"}` on `inject` -> returns `Err(OsError::InjectionFailed(_))`; after `adapter.kill_switch_flag().cancel()`, `capture_frame()` and `inject_action()` immediately fail without hitting the socket.
4. `bridge_inject_maps_normalized_coords_to_4k_pixels`: with `3840x2160` (`scale: 1.0`), `UiAction::Click { coord: NormalizedCoord::new(500, 250).unwrap(), button: MouseButton::Left }` sends `{"op":"inject","action":{"kind":"click","x":1920.0,"y":540.0,"button":"left"}}` and `UiAction::KeyCombo` sends `keys: ["ctrl", "t"]`.
5. `cli_eval_bridge_no_gui_exits_cleanly_on_stdin_eof`: spawns `env!("CARGO_BIN_EXE_palito-dive")` with `--eval-bridge <mock_addr> --no-gui` and `Stdio::piped()` stdin, waits until stdout contains `Headless interactive mode ready`, drops `child.stdin`, and asserts `child.wait()` exits with `status.success()` in `< 2s`.

- [ ] **Step 2: Run test to verify it fails**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test --test bridge_adapter_tests`
Expected: FAIL to compile (`palito_dive::os::BridgeOsAdapter` does not exist).

- [ ] **Step 3: Implement `src/os/bridge.rs`, export in `src/os/mod.rs`, and wire `--eval-bridge` + `--no-gui` in `src/main.rs`**

Implement `BridgeOsAdapter` using `Mutex<BridgeConn>` (`TcpStream` + `BufReader<TcpStream>`), re-export `pub mod bridge; pub use bridge::BridgeOsAdapter;` in `src/os/mod.rs`, and refactor `run_interactive_floating_island` into `run_interactive_session(..., no_gui: bool)` in `src/main.rs` so `--eval-bridge` or `--voice --no-gui` runs the full interactive worker and exits cleanly on `stdin` EOF or kill switch.

- [ ] **Step 4: Run tests to verify everything passes with 0 warnings**

Run: `BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test`
Expected: PASS (all existing unit/integration suites + all 5 `bridge_adapter_tests` pass, 0 compiler warnings).

- [ ] **Step 5: Commit Task 1**

```bash
git add -- src/os/bridge.rs src/os/mod.rs src/main.rs tests/bridge_adapter_tests.rs
git commit -m "Add BridgeOsAdapter and headless --no-gui interactive loop for evaluation"
```

---

### Task 2: GCP `Chirp3-HD` Voice Fixture Generator & Evaluation Audio (`scripts/gen_gcp_test_audio.py`)

**Files:**
- Create: `scripts/gen_gcp_test_audio.py`
- Create: `tests/python/test_gen_gcp_audio.py`
- Create: `tests/fixtures/voice_eval/manifest.json`
- Create: `tests/fixtures/voice_eval/phase_a_wikipedia_rust.wav`
- Create: `tests/fixtures/voice_eval/phase_b1_scroll.wav`
- Create: `tests/fixtures/voice_eval/phase_b2_new_tab.wav`

**Interfaces:**
- Produces in `scripts/gen_gcp_test_audio.py`:
  - `DEFAULT_FIXTURES: dict[str, str]` = `{ "phase_a_wikipedia_rust": "Go to wikipedia.org and search for Rust programming language.", "phase_b1_scroll": "Scroll down to the syntax section.", "phase_b2_new_tab": "Open a new tab." }`
  - `extract_pcm16_mono(audio_bytes: bytes, expected_rate: int = 24000) -> tuple[bytes, int]`: if `audio_bytes[:4] == b"RIFF"`, parses via `wave.open(io.BytesIO(audio_bytes), "rb")`, validates `sampwidth == 2` and `nchannels == 1`, and returns `(frames, framerate)`; otherwise treats `audio_bytes` as raw little-endian `int16` mono at `expected_rate`.
  - `pad_wav_silence(pcm_bytes: bytes, sample_rate: int = 24000, lead_ms: int = 250, trail_ms: int = 600) -> bytes`: returns a complete RIFF `.wav` byte buffer containing `lead_ms` of `0` samples + `pcm_bytes` + `trail_ms` of `0` samples.
  - `ensure_fixtures(out_dir: Path, voice: str = "en-US-Chirp3-HD-Achird", project: str | None = None, force: bool = False) -> dict`: checks `manifest.json` + SHA-256 of each `.wav`; only calls GCP REST `https://texttospeech.googleapis.com/v1/text:synthesize` when missing or `force=True`.
  - CLI: `python3 scripts/gen_gcp_test_audio.py [--out-dir tests/fixtures/voice_eval] [--voice en-US-Chirp3-HD-Achird] [--project pitaia-dev-502509] [--force]`.

- [ ] **Step 1: Write failing unit tests in `tests/python/test_gen_gcp_audio.py`**

Test:
1. `test_extract_pcm16_strips_riff_header_without_click`: wraps synthetic sine/constant `int16` samples in a RIFF WAV via `wave`, passes bytes into `extract_pcm16_mono` + `pad_wav_silence(..., lead_ms=250, trail_ms=600)` at `24000 Hz`, and asserts the output WAV has `nchannels == 1`, `sampwidth == 2`, `framerate == 24000`, `nframes == 6000 + len(orig) + 14400`, and the first `6000` samples and last `14400` samples are exact `0` (proving `"RIFF"` ASCII bytes were never leaked into audio samples).
2. `test_ensure_fixtures_skips_network_when_manifest_hashes_match`: writes valid cached `.wav` files + `manifest.json` in a `tempfile.TemporaryDirectory`, patches `synthesize_gcp_tts` to raise `AssertionError("network should not be called")`, and asserts `ensure_fixtures(tmp_dir, force=False)` succeeds without calling network.

- [ ] **Step 2: Run unit tests to verify they fail**

Run: `python3 -m unittest discover -s tests/python -p "test_gen_gcp_audio.py" -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'gen_gcp_test_audio'`).

- [ ] **Step 3: Implement `scripts/gen_gcp_test_audio.py` and generate the 3 real GCP `Chirp3-HD` `.wav` fixtures**

Implement `scripts/gen_gcp_test_audio.py` using `gcloud auth application-default print-access-token` (fallback `gcloud auth print-access-token`) + `x-goog-user-project` header, run the unit tests, and execute `python3 scripts/gen_gcp_test_audio.py --out-dir tests/fixtures/voice_eval` to synthesize the 3 `24000 Hz` `Chirp3-HD` `.wav` files + `manifest.json`.

- [ ] **Step 4: Verify unit tests and generated `.wav` fixtures**

Run:
```bash
python3 -m unittest discover -s tests/python -p "test_gen_gcp_audio.py" -v
python3 -c "import json, wave, pathlib; d=pathlib.Path('tests/fixtures/voice_eval'); m=json.loads((d/'manifest.json').read_text()); assert len(m['fixtures'])==3; [print(k, wave.open(str(d/v['file'])).getparams()) for k,v in m['fixtures'].items()]"
```
Expected: PASS and all 3 `.wav` files report `nchannels=1, sampwidth=2, framerate=24000` with non-zero speech energy.

- [ ] **Step 5: Commit Task 2**

```bash
git add -- scripts/gen_gcp_test_audio.py tests/python/test_gen_gcp_audio.py tests/fixtures/voice_eval/
git commit -m "Add GCP Chirp3-HD voice fixture generator and cached evaluation audio"
```

---

### Task 3: Telemetry Log Parser, Granular `scorecard.json` Rubric, and PipeWire Virtual Audio Guard (`scripts/eval_lib.py`)

**Files:**
- Create: `scripts/eval_lib.py`
- Create: `tests/python/test_eval_lib.py`

**Interfaces:**
- Produces in `scripts/eval_lib.py`:
  - `parse_dive_logs(lines: list[str]) -> EvalLogSummary`: parses `[YYYY-MM-DD HH:MM:SS.mmm]` UTC timestamps, `mic noise floor calibrated`, `VAD: speech started`, `VAD: speech ended`, `voice transcript (<ms>): '<text>'`, `starting instruction: '<cmd>'`, `[step N] captured frame`, `planner (<ms>): thought=... target=... action="<act>"`, `grounder result (<ms>): (u, v) | frame_diff=... | stuck_count=<k>`, `skipping grounder for non-pointer action`, `palito-dive finished: <Reason> (<steps> steps executed in <ms>ms)`, `barge-in preempted previous task -> starting: '<cmd>'`, and `TTS spoke "<text>" (<ms>ms, aborted=<bool>)`.
  - `DomEvaluationState`: dataclass `{ phase_a_visited_wiki_home: bool, phase_a_submitted_search: bool, phase_a_reached_rust_article: bool, phase_b_opened_new_tab: bool, repeated_pixel_clicks: int }`.
  - `compute_scorecard(log_summary: EvalLogSummary, dom: DomEvaluationState, playback_windows: list[tuple[float, float]]) -> dict`: implements the exact 100-point partial-credit rubric from Spec §5.4 (`score`, `passed`, `subscores`, `metrics`: `stt_ms`, `planner_p50_ms`, `grounder_p50_ms`, `barge_in_preempt_ms`, `barge_in_utterance_to_start_ms`, `phase_a_steps`, `phase_b2_steps`, `grounder_skips`, `non_pointer_steps`, `repeated_click_loops`, `tts_echo_count`).
  - `find_pid_source_outputs(pactl_short_output: str, pactl_full_output: str, target_pid: int) -> list[tuple[int, str]]`: parses `pactl list source-outputs` to return `[(source_output_id, current_source_name)]` belonging to `application.process.id = "<target_pid>"`.
  - `class PipeWireVirtualAudio`: context manager creating `palito_dive_eval_mic_<pid>` (`module-null-sink`), `palito_dive_eval_spk_<pid>` (`module-null-sink`), and optional `module-loopback` (`source=...spk.monitor sink=...mic`, `40%` gain), exposing `.child_env() -> dict[str, str]`, `.verify_or_isolate_pid(pid: int) -> None` (moves via `pactl move-source-output` or raises `RuntimeError` if not isolated), `.play_wav(wav_path: Path) -> tuple[float, float]` (returns UTC epoch `(t_start, t_end)` for echo window exclusion), and deterministic ` pactl unload-module` teardown in `__exit__`.

- [ ] **Step 1: Write failing unit tests in `tests/python/test_eval_lib.py`**

Cover these 4 tests:
1. `test_perfect_run_scores_100_and_passes`: feeds realistic timestamped log lines for Phase A (6 steps, `"Go to Wikipedia.org, and search for Rust programming language."` in `210.4ms`, Grounder skipped on 4 keyboard steps, `"Done."` spoken) + Phase B1 (`Cancelled` `120ms` after Phase B2 transcript `"Open a new tab."`, no `"Stopped."` TTS) + Phase B2 (`2` steps, `Completed`), with full `DomEvaluationState`, asserting `score == 100`, `passed is True`, `barge_in_preempt_ms == 120.0`, and `tts_echo_count == 0`.
2. `test_partial_credit_and_repeated_click_penalty`: feeds a run that reaches Wikipedia home (`+10`) and submits search (`+10`) but fails to reach the Rust article (`+0`), takes `9` steps, and has `2` `stuck_count > 0` loops; asserts partial score gradient (`0 < score < 85`) and `passed is False`.
3. `test_detects_post_tts_echo_outside_playback_window`: feeds an extra `voice transcript (180.0ms): 'Done.'` `350 ms` after `TTS spoke "Done."` while `playback_windows` has no active `paplay`, asserting `tts_echo_count == 1` and `passed is False`.
4. `test_pactl_source_output_parser_matches_target_pid_only`: feeds sample `pactl list source-outputs` text with two apps (Firefox PID `1111` on `Streamplify` and `palito-dive` PID `2222` on wrong source) and asserts `find_pid_source_outputs` returns only `[(87, "alsa_input.usb-Streamplify...")]` for PID `2222`.

- [ ] **Step 2: Run unit tests to verify they fail**

Run: `python3 -m unittest discover -s tests/python -p "test_eval_lib.py" -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'eval_lib'`).

- [ ] **Step 3: Implement `scripts/eval_lib.py`**

Implement timestamp parsing (`datetime.strptime(..., "%Y-%m-%d %H:%M:%S.%f")`), instruction-scoped step segmentation, punctuation-insensitive STT keyword matching, the 100-point rubric from Spec §5.4, and `PipeWireVirtualAudio` with `atexit` + `__exit__` module cleanup.

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `python3 -m unittest discover -s tests/python -p "test_eval_lib.py" -v`
Expected: PASS (all 4 unit tests pass).

- [ ] **Step 5: Commit Task 3**

```bash
git add -- scripts/eval_lib.py tests/python/test_eval_lib.py
git commit -m "Add timestamped log parser, scorecard rubric, and PipeWire virtual audio guard"
```

---

### Task 4: Headless 4K Chrome CDP Bridge, Local Wikipedia Portal, and `scripts/run_live_eval.py`

**Files:**
- Create: `scripts/run_live_eval.py`
- Create: `tests/python/test_cdp_bridge.py`

**Interfaces:**
- Consumes:
  - `ensure_fixtures` from `scripts/gen_gcp_test_audio.py`
  - `PipeWireVirtualAudio`, `parse_dive_logs`, `DomEvaluationState`, `compute_scorecard` from `scripts/eval_lib.py`
  - `BridgeOsAdapter` JSON wire protocol & `--eval-bridge <HOST:PORT> --no-gui` from Task 1
- Produces in `scripts/run_live_eval.py`:
  - `LocalWikiServer`: threaded HTTP server on `127.0.0.1:0` serving `/newtab`, `/wiki-home` (prominent `#searchInput` + search button), and `/wiki/Rust_(programming_language)` (`min-height: 5600px`, `#Syntax` section positioned at `top >= 3600px` so scrolling requires `>= 3` scroll actions).
  - `CdpClient`: minimal Python stdlib `socket` + RFC 6455 WebSocket client connected to Chrome's `webSocketDebuggerUrl`, injecting the `88 px` 4K top browser bar (`#palito-eval-omnibox` at `x=180..3200, y=46..84` and `#palito-eval-newtab` `+` button at `y=6..38`) via `Page.addScriptToEvaluateOnNewDocument`, capturing `3840x2160` screenshots via `Page.captureScreenshot` -> `PIL.Image` + `numpy` -> atomic `/dev/shm/palito_eval_<pid>.rgba`, dispatching `Input.dispatchMouseEvent` / `Input.dispatchKeyEvent`, and reading `window.__palitoEvalState` + `location.href` + `document.title` for `DomEvaluationState`.
  - `EvalBridgeTcpServer`: threaded TCP JSON server implementing `hello`, `capture`, `inject` (recording pixel click history to detect `< 24 px` repeated clicks without DOM progress), and `flush`.
  - CLI:
    ```
    python3 scripts/run_live_eval.py \
      [--backend headless-cdp|wayland] \
      [--allow-live-desktop] \
      [--manifest /tmp/opencode/live-voice-cuda-palito.toml] \
      [--binary ./target/release/palito-dive] \
      [--out /tmp/opencode/scorecard.json] \
      [--online] [--no-echo-loopback]
    ```
    Enforces hard error (`SystemExit(2)`) if `--backend wayland` is passed without `--allow-live-desktop`.

- [ ] **Step 1: Write failing integration test in `tests/python/test_cdp_bridge.py`**

Write an end-to-end headless Chrome + TCP Bridge integration test (does **not** launch Wayland or live `palito-dive`):
1. Starts `LocalWikiServer`, headless `google-chrome --headless=new --window-size=3840,2160`, and `EvalBridgeTcpServer`.
2. Connects a raw TCP JSON client (speaking `BridgeOsAdapter`'s exact wire protocol):
   - Sends `{"op":"hello"}` -> asserts `width == 3840`, `height == 2160`.
   - Sends `{"op":"capture"}` -> asserts `/dev/shm/...` exists with exact `3840 * 2160 * 4` (`33,177,600`) bytes and `sequence == 1`.
   - Clicks `#palito-eval-omnibox` (`x: 600, y: 65`), sends `type_text: "wikipedia.org"`, sends `key_press: "Enter"` -> asserts bridge DOM tracker records `visited_wiki_home is True`.
   - Clicks `#searchInput` center, sends `type_text: "Rust programming language"`, sends `key_press: "Enter"` -> asserts `submitted_search is True` and `reached_rust_article is True`.
   - Sends `scroll` (`dy: 500`) -> asserts `scrollY > 0`.
   - Clicks `#palito-eval-newtab` (or `key_combo: ["ctrl", "t"]`) -> asserts `opened_new_tab is True`.
3. Exits context manager and asserts the Chrome PID is dead and the `/dev/shm/palito_eval_*.rgba` file is deleted.

- [ ] **Step 2: Run integration test to verify it fails**

Run: `python3 -m unittest discover -s tests/python -p "test_cdp_bridge.py" -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'run_live_eval'`).

- [ ] **Step 3: Implement `scripts/run_live_eval.py`**

Implement `LocalWikiServer`, `CdpClient`, `EvalBridgeTcpServer`, Wayland `--allow-live-desktop` guard + read-only CDP observer, real-time log line watcher (playing `phase_a_wikipedia_rust.wav` after `mic noise floor calibrated:`, then playing `phase_b1_scroll.wav` and firing `phase_b2_new_tab.wav` as soon as `starting instruction:` for Phase B1 appears), `scorecard.json` writer, and `try/finally` teardown.

- [ ] **Step 4: Run all Python and Rust tests plus release build verification**

Run:
```bash
python3 -m unittest discover -s tests/python -p "test_*.py" -v
BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo test
BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" cargo build --release --features "live cuda"
pgrep -a -x palito-dive || echo "Confirmed: palito-dive not running"
```
Expected: All Python tests PASS, all Rust tests PASS, release binary compiles with 0 warnings, and no `palito-dive` or orphaned headless Chrome / `/dev/shm` files remain.

- [ ] **Step 5: Commit Task 4**

```bash
git add -- scripts/run_live_eval.py tests/python/test_cdp_bridge.py
git commit -m "Add headless 4K Chrome CDP bridge and end-to-end live voice evaluation runner"
```
