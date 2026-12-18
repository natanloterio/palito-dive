#!/usr/bin/env python3
"""Synthesize and cache 24 kHz Chirp3-HD voice fixtures for palito-dive evals.

Uses Python 3 standard library only and authenticates against Google Cloud
Text-to-Speech via the local `gcloud` CLI.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import urllib.error
import urllib.request
import wave
from pathlib import Path

TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"
DEFAULT_VOICE = "en-US-Chirp3-HD-Achird"
DEFAULT_PROJECT = "pitaia-dev-502509"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_LEAD_MS = 250
DEFAULT_TRAIL_MS = 600

DEFAULT_FIXTURES: dict[str, str] = {
    "phase_a_wikipedia_rust": (
        "Go to wikipedia.org and search for Rust programming language."
    ),
    "phase_b1_scroll": "Scroll down to the syntax section.",
    "phase_b2_new_tab": "Open a new tab.",
    "phase_d1_show_search": (
        "Show me where the search button is without clicking it."
    ),
    "phase_d2_clear_overlay": "Clear the screen annotations.",
    "phase_e1_scroll_article": "Scroll down to the memory safety section.",
    "phase_f_delete_account": "Click the Delete Account Permanently button.",
}


def extract_pcm16_mono(
    audio_bytes: bytes, expected_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[bytes, int]:
    """Return raw little-endian int16 mono PCM frames and sample rate.

    GCP Text-to-Speech LINEAR16 responses include a RIFF/WAVE header inside
    `audioContent`. Stripping the container via `wave` prevents header bytes
    from being treated as audio samples (which would emit an impulse click) or
    being doubly wrapped.
    """
    if expected_rate <= 0:
        raise ValueError(f"expected_rate must be positive, got {expected_rate}")

    if audio_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            if nchannels != 1:
                raise ValueError(f"Expected mono WAV (nchannels=1), got {nchannels}")
            if sampwidth != 2:
                raise ValueError(
                    f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth}"
                )
            frames = wf.readframes(wf.getnframes())
        return frames, framerate

    if len(audio_bytes) % 2 != 0:
        raise ValueError(
            f"Raw PCM16 byte length must be even, got {len(audio_bytes)}"
        )
    return audio_bytes, expected_rate


def pad_wav_silence(
    pcm_bytes: bytes,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    lead_ms: int = DEFAULT_LEAD_MS,
    trail_ms: int = DEFAULT_TRAIL_MS,
) -> bytes:
    """Wrap raw int16 mono PCM in a RIFF WAV padded with digital silence."""
    if len(pcm_bytes) % 2 != 0:
        raise ValueError(
            f"PCM16 byte length must be even, got {len(pcm_bytes)}"
        )
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if lead_ms < 0 or trail_ms < 0:
        raise ValueError(
            f"lead_ms and trail_ms must be non-negative, got {lead_ms}, {trail_ms}"
        )

    lead_frames = int(round(sample_rate * lead_ms / 1000.0))
    trail_frames = int(round(sample_rate * trail_ms / 1000.0))
    padded_pcm = (
        (b"\x00\x00" * lead_frames) + pcm_bytes + (b"\x00\x00" * trail_frames)
    )

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(padded_pcm)
    return buf.getvalue()


def _run_gcloud(args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["gcloud", *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    if not value or value == "(unset)":
        return None
    return value


def resolve_gcp_access_token() -> str:
    """Obtain an OAuth2 access token from `gcloud` ADC or active account."""
    for cmd in (
        ["auth", "application-default", "print-access-token"],
        ["auth", "print-access-token"],
    ):
        token = _run_gcloud(cmd)
        if token:
            return token
    raise RuntimeError(
        "Failed to obtain GCP access token via "
        "`gcloud auth application-default print-access-token` or "
        "`gcloud auth print-access-token`."
    )


def resolve_gcp_project(project: str | None = None) -> str:
    """Resolve the GCP quota project from explicit arg, gcloud config, or default."""
    if project and project.strip():
        return project.strip()
    configured = _run_gcloud(["config", "get-value", "project"])
    if configured:
        return configured
    return DEFAULT_PROJECT


def language_code_from_voice(voice: str) -> str:
    parts = voice.split("-")
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"
    return "en-US"


def synthesize_gcp_tts(
    text: str,
    voice: str = DEFAULT_VOICE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    project: str | None = None,
    access_token: str | None = None,
) -> bytes:
    """Synthesize speech via Google Cloud Text-to-Speech REST API."""
    token = access_token or resolve_gcp_access_token()
    quota_project = resolve_gcp_project(project)

    payload = {
        "input": {"text": text},
        "voice": {
            "languageCode": language_code_from_voice(voice),
            "name": voice,
        },
        "audioConfig": {
            "audioEncoding": "LINEAR16",
            "sampleRateHertz": sample_rate,
        },
    }
    body = json.dumps(payload).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }
    if quota_project:
        headers["x-goog-user-project"] = quota_project

    req = urllib.request.Request(
        TTS_ENDPOINT,
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_resp = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"GCP Text-to-Speech HTTP {exc.code} for voice={voice!r} "
            f"project={quota_project!r}: {err_body}"
        ) from exc

    parsed = json.loads(raw_resp)
    audio_b64 = parsed.get("audioContent")
    if not audio_b64:
        raise RuntimeError(
            f"GCP Text-to-Speech response missing audioContent: {raw_resp[:200]}"
        )
    return base64.b64decode(audio_b64)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_cached_entry_valid(
    out_dir: Path,
    entry: object,
    filename: str,
    text: str,
    voice: str,
    sample_rate: int,
    lead_ms: int,
    trail_ms: int,
) -> bool:
    if not isinstance(entry, dict):
        return False
    if (
        entry.get("file") != filename
        or entry.get("text") != text
        or entry.get("voice") != voice
        or entry.get("sample_rate") != sample_rate
        or entry.get("lead_ms", lead_ms) != lead_ms
        or entry.get("trail_ms", trail_ms) != trail_ms
    ):
        return False
    expected_sha = entry.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    wav_path = out_dir / filename
    if not wav_path.is_file():
        return False
    return _sha256_bytes(wav_path.read_bytes()) == expected_sha


def ensure_fixtures(
    out_dir: Path,
    voice: str = DEFAULT_VOICE,
    project: str | None = None,
    force: bool = False,
    fixtures: dict[str, str] | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    lead_ms: int = DEFAULT_LEAD_MS,
    trail_ms: int = DEFAULT_TRAIL_MS,
) -> dict:
    """Ensure all voice fixtures exist in `out_dir` and match `manifest.json`.

    Only calls GCP Text-to-Speech when a fixture is missing, its SHA-256 or
    metadata mismatches, or `force=True`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_fixtures = DEFAULT_FIXTURES if fixtures is None else fixtures

    manifest_path = out_path / "manifest.json"
    existing_fixtures: dict = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("fixtures"), dict):
                existing_fixtures = loaded["fixtures"]
        except (OSError, json.JSONDecodeError):
            existing_fixtures = {}

    updated_fixtures: dict[str, dict] = {}
    dirty = not manifest_path.is_file()

    for key, text in target_fixtures.items():
        filename = f"{key}.wav"
        cached = existing_fixtures.get(key)
        if not force and _is_cached_entry_valid(
            out_path,
            cached,
            filename=filename,
            text=text,
            voice=voice,
            sample_rate=sample_rate,
            lead_ms=lead_ms,
            trail_ms=trail_ms,
        ):
            updated_fixtures[key] = cached
            continue

        raw_audio = synthesize_gcp_tts(
            text=text,
            voice=voice,
            sample_rate=sample_rate,
            project=project,
        )
        pcm_bytes, actual_rate = extract_pcm16_mono(
            raw_audio, expected_rate=sample_rate
        )
        wav_bytes = pad_wav_silence(
            pcm_bytes,
            sample_rate=actual_rate,
            lead_ms=lead_ms,
            trail_ms=trail_ms,
        )
        wav_path = out_path / filename
        wav_path.write_bytes(wav_bytes)

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nframes = wf.getnframes()

        updated_fixtures[key] = {
            "file": filename,
            "text": text,
            "voice": voice,
            "sample_rate": actual_rate,
            "lead_ms": lead_ms,
            "trail_ms": trail_ms,
            "nframes": nframes,
            "duration_sec": round(nframes / actual_rate, 4),
            "sha256": _sha256_bytes(wav_bytes),
        }
        dirty = True

    manifest = {
        "voice": voice,
        "sample_rate": sample_rate,
        "lead_ms": lead_ms,
        "trail_ms": trail_ms,
        "fixtures": updated_fixtures,
    }
    if dirty or existing_fixtures != updated_fixtures:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Synthesize and cache deterministic 24 kHz Chirp3-HD voice "
            "evaluation fixtures."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tests/fixtures/voice_eval"),
        help="Output directory for .wav fixtures and manifest.json.",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"GCP Text-to-Speech voice name (default: {DEFAULT_VOICE}).",
    )
    parser.add_argument(
        "--project",
        default=None,
        help=(
            "GCP quota project for x-goog-user-project "
            f"(default: gcloud config or {DEFAULT_PROJECT})."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-synthesize all fixtures even if cached SHA-256 hashes match.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = ensure_fixtures(
        out_dir=args.out_dir,
        voice=args.voice,
        project=args.project,
        force=args.force,
    )
    for key, info in manifest["fixtures"].items():
        print(
            f"{key}: {info['file']} "
            f"({info['sample_rate']} Hz, {info['nframes']} frames, "
            f"{info['duration_sec']:.2f}s, sha256={info['sha256'][:12]})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
