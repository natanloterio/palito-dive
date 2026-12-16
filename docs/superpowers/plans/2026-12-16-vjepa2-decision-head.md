# V-JEPA 2 Decision Head Grounder & Sub-10ms Click Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align `SafetensorsVJepa2Encoder` with `train_vjepa_head.py`, train a standalone `vjepa2_decision_head.safetensors` artifact on RTX 5090 using real `facebook/vjepa2-vitl-fpc64-256` patch projections + GUI grounding trajectories, and wire `--vjepa-head` into `palito-dive` for `< 10 ms` per-click grounding.

**Architecture:** `src/jepa.rs` unifies text query feature hashing (`w:<word>` + `c:<3-gram>` signed 64-bit FNV-1a + L2 normalization) and soft-argmax coordinate regression with `training/train_vjepa_head.py`, and adds single-file bundled `.safetensors` loading (`encoder.embeddings.patch_embeddings.proj.*` + `head.{patch_proj,query_proj}.*`) so runtime inference requires zero multi-GB checkpoints and zero Python. `src/main.rs` wires `--vjepa-head` (and optional `--vjepa-encoder` / auto-discovery) into `DiveSession` as a fast non-autoregressive `Grounder` (`< 10 ms` per click).

**Tech Stack:** Rust 2024 (`palito-dive`), PyTorch 2.x CUDA (`RTX 5090`) + `transformers` / `huggingface_hub` + `safetensors` in `training/train_vjepa_head.py`.

**Spec:** Handoff Item 2 (Train `training/train_vjepa_head.py` on RTX 5090 and plug `vjepa2_decision_head.safetensors` into `SafetensorsVJepa2Encoder` with `< 10 ms` click latency).

## Global Constraints

- 100% of `palito-dive` runtime inference remains pure Rust (`zero Python, zero sidecars`, zero new Cargo dependencies, 0 compiler warnings).
- Python (`training/train_vjepa_head.py`) is strictly offline training/export only and produces standard `.safetensors` (`F32` / `F16` / `BF16`).
- `encode_query_features` in Rust (`src/jepa.rs`) and Python (`training/train_vjepa_head.py`) must be mathematically bit-identical (`max_abs_diff < 1e-6`).
- Single-click grounding latency of `JepaDecisionGrounder<SafetensorsVJepa2Encoder>` on a 1920x1080 RGBA frame must be `< 10 ms` (`cargo test --release`).

## Review Focus

1. Query feature-hashing parity: `train_vjepa_head.py::encode_query_features` hashes `w:<word>` tokens AND `c:<3-gram>` slices over `" " + text + " "` using 64-bit FNV-1a; `src/jepa.rs` previously hashed bare alphanumeric words only — Rust must match Python's exact tokenization, whitespace normalization, and empty-string behavior.
2. Soft-argmax vs discrete patch-center quantization: discrete `16x16` argmax quantizes clicks to `1/16 = 6.25%` screen steps (~120 px error on 1920p!), whereas `VJepa2DecisionHead.forward` trains with `softmax(logits)` weighted sum over `grid_u, grid_v`; `JepaDecisionHead::predict_coord_soft_argmax` must be used when trained `DecisionHead` weights are loaded so sub-patch coordinates match training.
3. Standalone single-file `.safetensors` deployment: bundling collapsed `[1024, 768]` (`F16` ~1.5 MB / `F32` ~3.1 MB) `encoder.embeddings.patch_embeddings.proj.{weight,bias}` alongside `head.{patch_proj,query_proj}.{weight,bias}` (~1.3 MB) allows `SafetensorsVJepa2Encoder::from_bundled_safetensors(path)` to load in `< 5 ms` without requiring the 1.2 GB full ViT-L checkpoint on user machines.
4. Empty / punctuation-only `target_desc` in `encode_query_features` must not produce `NaN` (zero vector when `norm <= 1e-8`) and `predict_coord_soft_argmax` must still return valid clamped `NormalizedCoord` (`[0, 1000]`).
5. Invalid or missing `--vjepa-head` file path in CLI must return a clear startup error before opening Wayland portals.

---

### Task 1: Align `SafetensorsVJepa2Encoder` Feature Hashing, Soft-Argmax Regression & `--vjepa-head` CLI Wiring

**Files:**
- Modify: `src/jepa.rs`
- Modify: `src/main.rs`

**Interfaces:**
- Consumes: `CapturedFrame`, `NormalizedCoord`, `Grounder`, `PlanStep`, `CancelFlag`.
- Produces:
  - In `src/jepa.rs`:
    - `pub fn encode_query_features(target_desc: &str, dim: usize) -> Vec<f32>` (exact Rust mirror of `train_vjepa_head.py::encode_query_features`)
    - `JepaDecisionHead::predict_coord_soft_argmax(&self, grid: &PatchGrid, query: &[f32]) -> AgentResult<NormalizedCoord>`
    - `SafetensorsVJepa2Encoder::from_bundled_safetensors(path: &Path, config: VJepa2Config) -> AgentResult<Self>` (loads both `encoder.embeddings.patch_embeddings.proj.*` and `head.{patch_proj,query_proj}.*` from one file, or falls back to `from_safetensors(backbone)?.with_decision_head(head)?` when separate files are given)
    - `SafetensorsVJepa2Encoder::has_decision_head(&self) -> bool`
  - In `src/main.rs`:
    - CLI flags `--vjepa-head <PATH>` (`Option<PathBuf>`) and `--vjepa-encoder <PATH>` (`Option<PathBuf>`) wiring `JepaDecisionGrounder<SafetensorsVJepa2Encoder>` as the `DiveSession` grounder (disabling redundant 512x512 VLM crop pass when non-autoregressive JEPA grounder is active).

- [ ] **Step 1: Write failing unit tests in `src/jepa.rs`**

Add unit tests covering:
1. `test_encode_query_features_matches_python_fnv1a_reference`: verifies `encode_query_features("Click Red Close Button", 256)` produces an L2-normalized vector (`norm ≈ 1.0`) hashing exact `"w:click"`, `"w:red"`, `"w:close"`, `"w:button"` and `"c: cl"`, `"c:cli"`, ... features, and returns all-zeros (no `NaN`) on `"   "`.
2. `test_predict_coord_soft_argmax_subpatch_interpolation`: constructs a `2x2` `PatchGrid` where two adjacent patches share equal high logits and asserts `predict_coord_soft_argmax` interpolates smoothly to the midpoint (`u = 500`) instead of snapping to `250` or `750`.
3. `test_bundled_safetensors_roundtrip_and_grounder_uses_soft_argmax`: writes an in-memory/tempdir `.safetensors` containing both `encoder.embeddings.patch_embeddings.proj.{weight,bias}` and `head.{patch_proj,query_proj}.{weight,bias}`, loads via `SafetensorsVJepa2Encoder::from_bundled_safetensors`, asserts `has_decision_head() == true`, and verifies `JepaDecisionGrounder` produces deterministic `NormalizedCoord`.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test jepa`
Expected: FAIL (new functions/methods not yet implemented).

- [ ] **Step 3: Implement `src/jepa.rs` and `src/main.rs` updates**

1. In `src/jepa.rs`:
   - Implement `pub fn encode_query_features(target_desc: &str, dim: usize) -> Vec<f32>` matching `train_vjepa_head.py:70-101` verbatim (`text = target_desc.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()` — note Python `.lower().split()` splits on Unicode whitespace; iterate `padded = format!(" {text} ")` over `.chars().collect::<Vec<char>>()` windows of 3 chars `c:<3-chars>` so UTF-8 multi-byte chars match Python `padded[i:i+3]`!).
   - Add `predict_coord_soft_argmax` on `JepaDecisionHead` (numerically stable `max_logit` subtraction before `exp()`, weighted sum over `(gx + 0.5) / grid_w` and `(gy + 0.5) / grid_h`, scaled to `[0, 1000]`).
   - Update `JepaDecisionGrounder` (via a `JepaEncoder::uses_soft_argmax(&self) -> bool { false }` default trait method overridden to `self.has_decision_head()` on `SafetensorsVJepa2Encoder`) so trained heads automatically use `predict_coord_soft_argmax` while `PatchLuminanceJepaEncoder` keeps discrete `predict_coord`!
   - Implement `SafetensorsVJepa2Encoder::from_bundled_safetensors(path, config)` loading `from_safetensors(path, config)?.with_decision_head(path)`.
2. In `src/main.rs`:
   - Add `--vjepa-head <PATH>` and `--vjepa-encoder <PATH>` to `Cli`.
   - Build `Arc<dyn palito_dive::agent::Grounder>`: if `--vjepa-head` is passed, load `SafetensorsVJepa2Encoder::from_safetensors(encoder_path, VJepa2Config::default())?.with_decision_head(head_path)?` when `--vjepa-encoder` is also provided, or `SafetensorsVJepa2Encoder::from_bundled_safetensors(head_path, VJepa2Config::default())?` when standalone, wrapping in `Arc::new(JepaDecisionGrounder::new(enc))`! Pass `Arc<dyn Grounder>` into `DiveSession::new` (only enabling `.with_two_pass_crop(512)` for VLM grounders).

- [ ] **Step 4: Run tests and verify zero warnings**

Run: `cargo test && cargo check --all-targets`
Expected: All existing + new tests PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/jepa.rs src/main.rs
git commit -m "feat(jepa): align query feature hashing, soft-argmax coords, and --vjepa-head CLI"
```

---

### Task 2: Train Standalone `vjepa2_decision_head.safetensors` on RTX 5090 & Verify `< 10 ms` Latency + Grounding Accuracy

**Files:**
- Modify: `training/train_vjepa_head.py`
- Create: `models/vjepa2_decision_head.safetensors`
- Create: `tests/vjepa2_head_integration.rs`

**Interfaces:**
- Consumes: `SafetensorsVJepa2Encoder::from_bundled_safetensors`, `JepaDecisionGrounder`, `VJepa2Config`, `encode_query_features` from Task 1.
- Produces:
  - Updated `training/train_vjepa_head.py` supporting `--bundle-patch-proj` (`F16` collapsed `encoder.embeddings.patch_embeddings.proj.{weight,bias}` + `F32` `head.{patch_proj,query_proj}.{weight,bias}`), `--procedural-gui-samples <N>` desktop UI synthesis + `--data <trajectory.jsonl>` mixing, and `--patch-proj-only` fast mode using the real `facebook/vjepa2-vitl-fpc64-256` patch projection on RTX 5090 CUDA (matching `SafetensorsVJepa2Encoder::encode_frame` 1:1!).
  - Trained artifact `models/vjepa2_decision_head.safetensors` trained on RTX 5090.
  - Integration test `tests/vjepa2_head_integration.rs` verifying Python <-> Rust parity, desktop target click accuracy, and `< 10 ms` latency per click on 1920x1080 frames.

- [ ] **Step 1: Write failing integration test `tests/vjepa2_head_integration.rs`**

Write integration tests asserting:
1. `models/vjepa2_decision_head.safetensors` loads cleanly via `SafetensorsVJepa2Encoder::from_bundled_safetensors(&path, VJepa2Config::default())` with `has_decision_head() == true` and file size `< 10_000_000` bytes (< 10 MB).
2. On a deterministic 16-case desktop UI benchmark suite (rendering synthetic 1920x1080 dark/light desktop frames with colored & labeled-style UI widgets: top-right red close button, bottom-left green confirm/submit button, top-center search bar, blue primary action button across all 4 quadrants + center), `JepaDecisionGrounder` lands within `<= 120` normalized units (`12%` of screen) of ground-truth widget center on at least `85%` (`>= 14/16`) of targets!
3. Latency gate: 20 warm iterations of `grounder.ground(&plan, &frame_1080p, &cancel)` complete with mean latency `< 10.0 ms` per click (`#[cfg(not(debug_assertions))]` strict `< 10 ms`, debug mode `< 50 ms`).

- [ ] **Step 2: Run integration test to verify RED**

Run: `cargo test --release --test vjepa2_head_integration`
Expected: FAIL (`models/vjepa2_decision_head.safetensors` does not exist yet).

- [ ] **Step 3: Update `training/train_vjepa_head.py` and train `models/vjepa2_decision_head.safetensors` on RTX 5090**

CRITICAL architectural alignment in `training/train_vjepa_head.py`:
- Notice `SafetensorsVJepa2Encoder::encode_frame` in `src/jepa.rs` computes patch tokens directly from the collapsed `encoder.embeddings.patch_embeddings.proj.{weight,bias}` (`[1024, 3*16*16]` Conv3d summed over `tubelet_size=2` on nearest-neighbor resized `256x256` ImageNet-normalized RGB patches)!
- Therefore, if `VJepa2DecisionHead` is trained on top of the exact collapsed `patch_embeddings.proj` features from `facebook/vjepa2-vitl-fpc64-256` (download just `config.json` / `model.safetensors` header + `encoder.embeddings.patch_embeddings.proj.{weight,bias}` slice via HTTP range request or `huggingface_hub` if cached, with fallback to deterministic orthogonal Gabor/color/luminance Conv3d bank if HF is unreachable, AND bundle `encoder.embeddings.patch_embeddings.proj.{weight,bias}` in `F16` inside `models/vjepa2_decision_head.safetensors`!), then **training features and Rust runtime features match 100% identically (`< 1e-4` error)**!
- Also note: a purely spatially-invariant linear `patch_proj(1024->256)` + `query_proj(256->256)` can distinguish visual appearance ("red close button", "green confirm button", "dark input box", "blue link", "bright icon") AND if spatial coordinate sinusoidal/linear channels or spatial query cues ("top right", "bottom left", "top bar") are needed: wait — `SafetensorsVJepa2Encoder` only projects each `16x16` RGB patch (`[3, 16, 16]`) through `proj_weight` (`[1024, 768]`) without positional embeddings! So train on diverse desktop UI targets differentiated by visual patch structure & color/contrast/edge patterns (red close X button, green submit/play button, blue primary button, bright search input bar, yellow warning badge, purple/cyan/orange icons placed across all screen positions) + any valid `--record` JSONL samples, using `/home/loterio/anaconda3/bin/python` on `cuda` (RTX 5090)!
- Verify `training/train_vjepa_head.py --smoke-test` still works as well.

- [ ] **Step 4: Run release latency & accuracy integration tests**

Run: `cargo test --release --test vjepa2_head_integration -- --nocapture && cargo test`
Expected: PASS (`< 10 ms` per click on 1920x1080 frame, accuracy gate green, all unit + integration tests passing with 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add training/train_vjepa_head.py models/vjepa2_decision_head.safetensors tests/vjepa2_head_integration.rs
git commit -m "feat(jepa): train standalone V-JEPA 2 decision head on RTX 5090 (<10ms click)"
```
