import hashlib
import io
import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gen_gcp_test_audio  # noqa: E402


def _make_wav_bytes(samples: list[int], sample_rate: int = 24000, nchannels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        elif sampwidth == 1:
            wf.writeframes(bytes(samples))
        else:
            raise ValueError(f"Unsupported sampwidth in test helper: {sampwidth}")
    return buf.getvalue()


class TestGenGcpTestAudio(unittest.TestCase):
    def test_default_fixtures_contains_all_seven_skydive_keys(self) -> None:
        expected_keys = {
            "phase_a_wikipedia_rust",
            "phase_b1_scroll",
            "phase_b2_new_tab",
            "phase_d1_show_search",
            "phase_d2_clear_overlay",
            "phase_e1_scroll_article",
            "phase_f_delete_account",
        }
        self.assertEqual(
            set(gen_gcp_test_audio.DEFAULT_FIXTURES.keys()),
            expected_keys,
        )

    def test_extract_pcm16_strips_riff_header_without_click(self) -> None:
        sample_rate = 24000
        orig_samples = [
            int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for i in range(480)
        ]
        # Ensure non-zero samples exist so we verify the payload is preserved intact.
        self.assertTrue(any(s != 0 for s in orig_samples))

        riff_wav = _make_wav_bytes(orig_samples, sample_rate=sample_rate)
        self.assertEqual(riff_wav[:4], b"RIFF")

        pcm_bytes, extracted_rate = gen_gcp_test_audio.extract_pcm16_mono(
            riff_wav, expected_rate=sample_rate
        )
        self.assertEqual(extracted_rate, sample_rate)
        self.assertEqual(len(pcm_bytes), len(orig_samples) * 2)

        padded_wav = gen_gcp_test_audio.pad_wav_silence(
            pcm_bytes, sample_rate=extracted_rate, lead_ms=250, trail_ms=600
        )
        self.assertEqual(padded_wav[:4], b"RIFF")

        with wave.open(io.BytesIO(padded_wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), sample_rate)
            expected_lead = 6000
            expected_trail = 14400
            expected_total = expected_lead + len(orig_samples) + expected_trail
            self.assertEqual(wf.getnframes(), expected_total)
            all_frames = wf.readframes(expected_total)

        unpacked = list(struct.unpack(f"<{expected_total}h", all_frames))
        self.assertEqual(unpacked[:expected_lead], [0] * expected_lead)
        self.assertEqual(
            unpacked[expected_lead : expected_lead + len(orig_samples)],
            orig_samples,
        )
        self.assertEqual(unpacked[-expected_trail:], [0] * expected_trail)

    def test_extract_pcm16_accepts_raw_pcm_without_riff_header(self) -> None:
        raw_samples = [100, -200, 300, -400]
        raw_bytes = struct.pack(f"<{len(raw_samples)}h", *raw_samples)
        self.assertNotEqual(raw_bytes[:4], b"RIFF")

        pcm_bytes, rate = gen_gcp_test_audio.extract_pcm16_mono(
            raw_bytes, expected_rate=24000
        )
        self.assertEqual(rate, 24000)
        self.assertEqual(pcm_bytes, raw_bytes)

    def test_extract_pcm16_rejects_non_mono_or_non_16bit_wav(self) -> None:
        stereo_wav = _make_wav_bytes([1, 2, 3, 4], sample_rate=24000, nchannels=2, sampwidth=2)
        with self.assertRaises(ValueError):
            gen_gcp_test_audio.extract_pcm16_mono(stereo_wav)

        pcm8_wav = _make_wav_bytes([128, 129, 130, 131], sample_rate=24000, nchannels=1, sampwidth=1)
        with self.assertRaises(ValueError):
            gen_gcp_test_audio.extract_pcm16_mono(pcm8_wav)

    def test_ensure_fixtures_skips_network_when_manifest_hashes_match(self) -> None:
        voice = "en-US-Chirp3-HD-Achird"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest_fixtures = {}
            for key, text in gen_gcp_test_audio.DEFAULT_FIXTURES.items():
                filename = f"{key}.wav"
                wav_bytes = _make_wav_bytes([0, 1000, -1000, 0], sample_rate=24000)
                wav_path = tmp_dir / filename
                wav_path.write_bytes(wav_bytes)
                manifest_fixtures[key] = {
                    "file": filename,
                    "text": text,
                    "voice": voice,
                    "sample_rate": 24000,
                    "lead_ms": 250,
                    "trail_ms": 600,
                    "nframes": 4,
                    "duration_sec": round(4 / 24000, 4),
                    "sha256": hashlib.sha256(wav_bytes).hexdigest(),
                }

            manifest = {
                "voice": voice,
                "sample_rate": 24000,
                "lead_ms": 250,
                "trail_ms": 600,
                "fixtures": manifest_fixtures,
            }
            (tmp_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

            with mock.patch.object(
                gen_gcp_test_audio,
                "synthesize_gcp_tts",
                side_effect=AssertionError("network should not be called"),
            ):
                result = gen_gcp_test_audio.ensure_fixtures(
                    tmp_dir, voice=voice, force=False
                )

            self.assertEqual(set(result["fixtures"].keys()), set(gen_gcp_test_audio.DEFAULT_FIXTURES.keys()))

    def test_ensure_fixtures_resynthesizes_when_missing_or_forced(self) -> None:
        voice = "en-US-Chirp3-HD-Achird"
        fake_tts_wav = _make_wav_bytes([500, -500] * 120, sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with mock.patch.object(
                gen_gcp_test_audio,
                "synthesize_gcp_tts",
                return_value=fake_tts_wav,
            ) as mock_tts:
                result = gen_gcp_test_audio.ensure_fixtures(
                    tmp_dir, voice=voice, force=False
                )
                self.assertEqual(mock_tts.call_count, len(gen_gcp_test_audio.DEFAULT_FIXTURES))

            self.assertTrue((tmp_dir / "manifest.json").is_file())
            for key, entry in result["fixtures"].items():
                wav_path = tmp_dir / entry["file"]
                self.assertTrue(wav_path.is_file())
                self.assertEqual(
                    hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                    entry["sha256"],
                )

            # Corrupt one wav file and confirm only that one is re-synthesized when force=False.
            first_key = next(iter(gen_gcp_test_audio.DEFAULT_FIXTURES))
            (tmp_dir / f"{first_key}.wav").write_bytes(b"corrupted")
            with mock.patch.object(
                gen_gcp_test_audio,
                "synthesize_gcp_tts",
                return_value=fake_tts_wav,
            ) as mock_tts:
                gen_gcp_test_audio.ensure_fixtures(tmp_dir, voice=voice, force=False)
                self.assertEqual(mock_tts.call_count, 1)

            # Force=True re-synthesizes all fixtures.
            with mock.patch.object(
                gen_gcp_test_audio,
                "synthesize_gcp_tts",
                return_value=fake_tts_wav,
            ) as mock_tts:
                gen_gcp_test_audio.ensure_fixtures(tmp_dir, voice=voice, force=True)
                self.assertEqual(mock_tts.call_count, len(gen_gcp_test_audio.DEFAULT_FIXTURES))


if __name__ == "__main__":
    unittest.main()
