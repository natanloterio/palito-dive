# palito-dive

**100% local real-time desktop automation agent powered by [palito](https://github.com/natanloterio/palito).**

`palito-dive` sees your screen, listens to voice or text commands, and controls your desktop (mouse, keyboard, shortcuts) locally with zero cloud dependencies. All AI inference (VLM, Planner, Grounder, native CUDA STT/TTS) is managed in-process by `palito`'s `ModelManager` under a declarative `palito.toml` manifest.

## Features
- **Declarative Multi-Model Manifest (`palito.toml`):** Swap models or switch between Single-Model (`compact_8gb`) and Dual-Model (`dual_24gb`) profiles without touching code.
- **Native CUDA Vision & Voice (`palito`):** CUDA ViT encoder, multimodal KV prefix caching, local CPU VAD, and native CUDA STT/TTS with automatic CPU fallback on 8–12 GB GPUs.
- **Pluggable `OsAdapter`:** Linux Wayland (`xdg-desktop-portal` + PipeWire `ScreenCast` + `RemoteDesktop`/`libei` + `wlr-layer-shell` overlay with GNOME fallback), plus `MacOsAdapter`, `WindowsAdapter`, and `X11Adapter`.
- **Two-Pass Adaptive Crop-to-Click:** Normalized `[0, 1000]` coordinates invariant to fractional scaling, with automatic 1:1 native-pixel cropping for dense UIs.
- **Instant Kill Switch & Voice Barge-In:** Floating island Kill Switch button + VAD speech-onset barge-in (`<10 ms` chunk-level abort + `flush_pending_input()`).
- **Custom Grounder Training Harness (`training/`):** Opt-in `--record <dir>` JSONL trajectory logging + GCP Vertex AI / Azure AI Foundry 2B–4B PLT1/PLT2 distillation scripts.

## Quick Start (Linux Wayland)

```bash
# Install Wayland PipeWire & ALSA dev headers
sudo apt update && sudo apt install -y libpipewire-0.3-dev libasound2-dev

# Validate VRAM budget before running
palito check --dry-run --manifest palito.example.toml

# Run with voice + live Wayland desktop control
cargo run --release --features live -- --voice --manifest palito.example.toml
```

## License
AGPL-3.0-only
