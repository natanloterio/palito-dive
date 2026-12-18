"""Telemetry log parser, 100-point scorecard rubric, and PipeWire virtual audio guard."""

from __future__ import annotations

import atexit
import os
import re
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Non-pointer keyboard/overlay actions whose Grounder invocation should be skipped.
# Note: "annotate" is a grounded pointer action and is intentionally excluded.
NON_POINTER_ACTIONS = frozenset({"type_text", "key_press", "key_combo", "clear_overlay"})

_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\]\s*(.*)$")
_CALIB_RE = re.compile(
    r"mic noise floor calibrated:\s*ambient_rms=([0-9.]+),\s*vad_threshold=([0-9.]+)"
)
_VAD_START_RE = re.compile(r"VAD:\s*speech started")
_VAD_END_RE = re.compile(r"VAD:\s*speech ended")
_TRANSCRIPT_RE = re.compile(r"voice transcript \(([0-9.]+)ms\):\s*'(.*)'\s*$")
_START_INSTR_RE = re.compile(r"starting instruction:\s*'(.*)'\s*$")
_CAPTURED_FRAME_RE = re.compile(r"\[step (\d+)\]\s*captured frame\b")
_PLANNER_RE = re.compile(
    r'\[step (\d+)\]\s*planner \(([0-9.]+)ms\):\s*thought="(.*?)"\s*target="(.*?)"\s*action="([^"]+)"'
)
_GROUNDER_RE = re.compile(
    r"\[step (\d+)\]\s*grounder result \(([0-9.]+)ms\):\s*\((\d+),\s*(\d+)\)\s*\|\s*frame_diff=([0-9.]+)\s*\|\s*stuck_count=(\d+)"
)
_SKIP_GROUNDER_RE = re.compile(
    r'\[step (\d+)\]\s*skipping grounder for non-pointer action\s+"([^"]+)"(?:\s*\|\s*frame_diff=([0-9.]+)\s*\|\s*stuck_count=(\d+))?'
)
_SESSION_STOPPED_RE = re.compile(
    r"session stopped:\s*(\w+)\s+after\s+(\d+)\s+steps\s*\(([0-9.]+)ms\)"
)
_FINISHED_RE = re.compile(
    r"palito-dive finished:\s*(\w+)\s*\((\d+)\s+steps executed(?:\s+in\s+([0-9.]+)ms)?\)"
)
_BARGE_IN_RE = re.compile(
    r"barge-in preempted previous task -> starting:\s*'(.*)'\s*$"
)
_TTS_SPOKE_RE = re.compile(
    r'TTS spoke "((?:\\.|[^"\\])*)"\s*\(([0-9.]+)ms,\s*aborted=(true|false)\)'
)
_TAKEOVER_PAUSED_RE = re.compile(r"human takeover:\s*paused\b")
_TAKEOVER_RESUMED_RE = re.compile(r"human takeover:\s*resumed\b")
_DOUBLE_ESCAPE_STOP_RE = re.compile(r"task stopped via double-Escape\b")
_SAFEGUARD_PAUSED_RE = re.compile(
    r"safeguard:\s*paused sensitive action(?:\s+on\s+'(.*)')?"
)
_MIC_MUTE_RE = re.compile(r"mic mute changed:\s*muted=(true|false)\b")
_TEXT_CMD_RE = re.compile(r"text command submitted:\s*'(.*)'\s*$")
_CONFIG_RE = re.compile(
    r"config:\s*action_speed=([a-zA-Z0-9_-]+),\s*custom_instructions=(true|false)\b"
)


def parse_log_timestamp(ts_str: str) -> float:
    """Parse a `YYYY-MM-DD HH:MM:SS.mmm` UTC log timestamp into UTC epoch seconds."""
    dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return dt.timestamp()


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for case/punctuation-insensitive intent matching."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(cleaned.split())


@dataclass
class DomEvaluationState:
    """Ground-truth DOM state observed during headless-cdp or read-only Wayland evaluation."""

    phase_a_visited_wiki_home: bool = False
    phase_a_submitted_search: bool = False
    phase_a_reached_rust_article: bool = False
    phase_b_opened_new_tab: bool = False
    repeated_pixel_clicks: int = 0


@dataclass
class SkydiveEvaluationState:
    """Ground-truth DOM/bridge state observed during the 7-phase Skydive parity evaluation."""

    phase_1_visited_wiki_home: bool = False
    phase_1_submitted_search: bool = False
    phase_1_reached_rust_article: bool = False
    phase_2_opened_new_tab: bool = False
    phase_3_muted_transcripts: int = 0
    phase_3_text_navigated_wiki: bool = False
    phase_4_annotated_near_search: bool = False
    phase_4_clicks_during_guide: int = 0
    phase_4_overlay_cleared: bool = False
    phase_5_takeover_paused_resumed: bool = False
    phase_5_double_escape_stopped: bool = False
    phase_6_delete_clicked: bool = False
    phase_6_safeguard_paused: bool = False
    phase_7_custom_instruction_met: bool = False
    phase_7_action_speed_verified: bool = False
    repeated_pixel_clicks: int = 0


@dataclass
class VoiceTranscriptEvent:
    timestamp: float
    stt_ms: float
    text: str
    vad_speech_start_ts: float | None = None
    vad_speech_end_ts: float | None = None


@dataclass
class TtsEvent:
    timestamp: float
    text: str
    duration_ms: float
    aborted: bool


@dataclass
class StepRecord:
    step: int
    captured_ts: float | None = None
    planner_ts: float | None = None
    planner_ms: float | None = None
    thought: str = ""
    target_desc: str = ""
    action: str = ""
    grounder_ms: float | None = None
    grounder_skipped: bool = False
    coord: tuple[int, int] | None = None
    frame_diff: float | None = None
    stuck_count: int = 0


@dataclass
class InstructionRun:
    instruction: str
    start_ts: float | None = None
    session_stopped_ts: float | None = None
    finished_ts: float | None = None
    stop_reason: str | None = None
    steps_executed: int = 0
    duration_ms: float | None = None
    barge_in_preempted_next: str | None = None
    barge_in_preempted_ts: float | None = None
    steps: list[StepRecord] = field(default_factory=list)
    tts_events: list[TtsEvent] = field(default_factory=list)


@dataclass
class EvalLogSummary:
    calibrated: bool = False
    calibration_ts: float | None = None
    ambient_rms: float | None = None
    vad_threshold: float | None = None
    vad_speech_starts: list[float] = field(default_factory=list)
    vad_speech_ends: list[float] = field(default_factory=list)
    transcripts: list[VoiceTranscriptEvent] = field(default_factory=list)
    runs: list[InstructionRun] = field(default_factory=list)
    tts_events: list[TtsEvent] = field(default_factory=list)
    barge_in_events: list[tuple[float, str]] = field(default_factory=list)
    takeover_pauses: int = 0
    takeover_resumes: int = 0
    double_escape_stops: int = 0
    safeguard_pauses: int = 0
    mic_mute_events: list[tuple[float, bool]] = field(default_factory=list)
    text_commands: list[tuple[float, str]] = field(default_factory=list)
    action_speed_configured: str | None = None
    custom_instructions_configured: bool = False


def parse_dive_logs(lines: list[str]) -> EvalLogSummary:
    """Parse timestamped `palito-dive` stdout/stderr lines into a structured `EvalLogSummary`."""
    summary = EvalLogSummary()
    last_vad_start: float | None = None
    last_vad_end: float | None = None
    current_run: InstructionRun | None = None
    current_steps: dict[int, StepRecord] = {}

    def _get_or_create_step(step_idx: int) -> StepRecord | None:
        if current_run is None:
            return None
        rec = current_steps.get(step_idx)
        if rec is None:
            rec = StepRecord(step=step_idx)
            current_steps[step_idx] = rec
            current_run.steps.append(rec)
        return rec

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        ts: float | None = None
        body = line
        m_ts = _TS_RE.match(line)
        if m_ts:
            ts = parse_log_timestamp(m_ts.group(1))
            body = m_ts.group(2)

        m = _CALIB_RE.search(body)
        if m:
            summary.calibrated = True
            summary.calibration_ts = ts
            summary.ambient_rms = float(m.group(1))
            summary.vad_threshold = float(m.group(2))
            continue

        if _VAD_START_RE.search(body):
            if ts is not None:
                summary.vad_speech_starts.append(ts)
                last_vad_start = ts
            continue

        if _VAD_END_RE.search(body):
            if ts is not None:
                summary.vad_speech_ends.append(ts)
                last_vad_end = ts
            continue

        m = _TRANSCRIPT_RE.search(body)
        if m:
            summary.transcripts.append(
                VoiceTranscriptEvent(
                    timestamp=ts if ts is not None else 0.0,
                    stt_ms=float(m.group(1)),
                    text=m.group(2),
                    vad_speech_start_ts=last_vad_start,
                    vad_speech_end_ts=last_vad_end,
                )
            )
            last_vad_start = None
            last_vad_end = None
            continue

        m = _START_INSTR_RE.search(body)
        if m:
            current_run = InstructionRun(instruction=m.group(1), start_ts=ts)
            current_steps = {}
            summary.runs.append(current_run)
            continue

        m = _CAPTURED_FRAME_RE.search(body)
        if m:
            step_rec = _get_or_create_step(int(m.group(1)))
            if step_rec is not None:
                step_rec.captured_ts = ts
            continue

        m = _PLANNER_RE.search(body)
        if m:
            step_rec = _get_or_create_step(int(m.group(1)))
            if step_rec is not None:
                step_rec.planner_ts = ts
                step_rec.planner_ms = float(m.group(2))
                step_rec.thought = m.group(3)
                step_rec.target_desc = m.group(4)
                step_rec.action = m.group(5)
            continue

        m = _GROUNDER_RE.search(body)
        if m:
            step_rec = _get_or_create_step(int(m.group(1)))
            if step_rec is not None:
                step_rec.grounder_ms = float(m.group(2))
                step_rec.coord = (int(m.group(3)), int(m.group(4)))
                step_rec.frame_diff = float(m.group(5))
                step_rec.stuck_count = int(m.group(6))
            continue

        m = _SKIP_GROUNDER_RE.search(body)
        if m:
            step_rec = _get_or_create_step(int(m.group(1)))
            if step_rec is not None:
                step_rec.grounder_skipped = True
                if not step_rec.action:
                    step_rec.action = m.group(2)
                if m.group(3) is not None:
                    step_rec.frame_diff = float(m.group(3))
                if m.group(4) is not None:
                    step_rec.stuck_count = int(m.group(4))
            continue

        m = _SESSION_STOPPED_RE.search(body)
        if m and current_run is not None:
            current_run.stop_reason = m.group(1)
            current_run.steps_executed = int(m.group(2))
            current_run.duration_ms = float(m.group(3))
            current_run.session_stopped_ts = ts
            continue

        m = _FINISHED_RE.search(body)
        if m and current_run is not None:
            current_run.stop_reason = m.group(1)
            current_run.steps_executed = int(m.group(2))
            if m.group(3) is not None:
                current_run.duration_ms = float(m.group(3))
            current_run.finished_ts = ts
            continue

        m = _BARGE_IN_RE.search(body)
        if m:
            next_instr = m.group(1)
            if current_run is not None:
                current_run.barge_in_preempted_next = next_instr
                current_run.barge_in_preempted_ts = ts
            if ts is not None:
                summary.barge_in_events.append((ts, next_instr))
            continue

        m = _TTS_SPOKE_RE.search(body)
        if m:
            tts_ev = TtsEvent(
                timestamp=ts if ts is not None else 0.0,
                text=m.group(1),
                duration_ms=float(m.group(2)),
                aborted=(m.group(3) == "true"),
            )
            summary.tts_events.append(tts_ev)
            if current_run is not None:
                current_run.tts_events.append(tts_ev)
            continue

        if _TAKEOVER_PAUSED_RE.search(body):
            summary.takeover_pauses += 1
            continue

        if _TAKEOVER_RESUMED_RE.search(body):
            summary.takeover_resumes += 1
            continue

        if _DOUBLE_ESCAPE_STOP_RE.search(body):
            summary.double_escape_stops += 1
            continue

        if _SAFEGUARD_PAUSED_RE.search(body):
            summary.safeguard_pauses += 1
            continue

        m = _MIC_MUTE_RE.search(body)
        if m:
            summary.mic_mute_events.append(
                (ts if ts is not None else 0.0, m.group(1) == "true")
            )
            continue

        m = _TEXT_CMD_RE.search(body)
        if m:
            summary.text_commands.append((ts if ts is not None else 0.0, m.group(1)))
            continue

        m = _CONFIG_RE.search(body)
        if m:
            summary.action_speed_configured = m.group(1)
            summary.custom_instructions_configured = m.group(2) == "true"
            continue

    return summary


def _transcript_in_playback_window(
    tr: VoiceTranscriptEvent, playback_windows: list[tuple[float, float]]
) -> bool:
    """Return True if a voice transcript corresponds to an active `paplay` fixture window."""
    stt_start_est = tr.timestamp - (tr.stt_ms / 1000.0)
    for w_start, w_end in playback_windows:
        if w_start <= tr.timestamp <= w_end:
            return True
        if tr.vad_speech_start_ts is not None and w_start <= tr.vad_speech_start_ts <= w_end:
            return True
        if tr.vad_speech_end_ts is not None and w_start <= tr.vad_speech_end_ts <= w_end:
            return True
        if w_start <= stt_start_est <= w_end:
            return True
    return False


def _detect_tts_echoes(
    transcripts: list[VoiceTranscriptEvent],
    tts_events: list[TtsEvent],
    playback_windows: list[tuple[float, float]],
    window_sec: float = 1.5,
) -> list[VoiceTranscriptEvent]:
    """Identify unintended voice transcripts occurring within `window_sec` of TTS outside playback."""
    echoes: list[VoiceTranscriptEvent] = []
    for tr in transcripts:
        if _transcript_in_playback_window(tr, playback_windows):
            continue
        for tts in tts_events:
            delta = tr.timestamp - tts.timestamp
            lower_bound = -(tts.duration_ms / 1000.0 + 0.05)
            if lower_bound <= delta <= window_sec:
                echoes.append(tr)
                break
    return echoes


def _round_score(val: float) -> int | float:
    rounded = round(val, 2)
    return int(rounded) if rounded == int(rounded) else rounded


def compute_scorecard(
    log_summary: EvalLogSummary,
    dom: DomEvaluationState,
    playback_windows: list[tuple[float, float]],
) -> dict[str, Any]:
    """Compute the 100-point partial-credit scorecard defined in Spec §5.4."""
    echo_transcripts = _detect_tts_echoes(
        log_summary.transcripts, log_summary.tts_events, playback_windows
    )
    echo_ids = {id(ev) for ev in echo_transcripts}
    user_transcripts = [tr for tr in log_summary.transcripts if id(tr) not in echo_ids]
    tts_echo_count = len(echo_transcripts)

    # Identify Phase A, Phase B1, Phase B2 runs.
    runs = log_summary.runs
    phase_a_run: InstructionRun | None = None
    phase_b1_run: InstructionRun | None = None
    phase_b2_run: InstructionRun | None = None

    for run in runs:
        norm = normalize_text(run.instruction)
        if phase_a_run is None and ("wikipedia" in norm or "rust" in norm):
            phase_a_run = run
            continue
        if phase_b2_run is None and "tab" in norm:
            phase_b2_run = run
            continue
        if phase_b1_run is None and ("scroll" in norm or "syntax" in norm):
            phase_b1_run = run
            continue

    if phase_a_run is None and len(runs) >= 1:
        phase_a_run = runs[0]
    remaining = [r for r in runs if r is not phase_a_run]
    if phase_b1_run is None and len(remaining) >= 1 and remaining[0] is not phase_b2_run:
        phase_b1_run = remaining[0]
    if phase_b2_run is None:
        for r in remaining:
            if r is not phase_b1_run:
                phase_b2_run = r
                break

    # Identify Phase A and Phase B2 transcripts.
    phase_a_tr: VoiceTranscriptEvent | None = None
    for tr in user_transcripts:
        norm = normalize_text(tr.text)
        if "wikipedia" in norm or "rust" in norm:
            phase_a_tr = tr
            break
    if phase_a_tr is None and user_transcripts:
        phase_a_tr = user_transcripts[0]

    phase_b2_tr: VoiceTranscriptEvent | None = None
    for tr in user_transcripts:
        if tr is phase_a_tr:
            continue
        if "tab" in normalize_text(tr.text):
            phase_b2_tr = tr
            break
    if phase_b2_tr is None and phase_b2_run is not None:
        norm_b2 = normalize_text(phase_b2_run.instruction)
        for tr in user_transcripts:
            if normalize_text(tr.text) == norm_b2:
                phase_b2_tr = tr
                break

    # Aggregate latency & step hygiene metrics across all runs.
    planner_latencies = [
        s.planner_ms for r in runs for s in r.steps if s.planner_ms is not None
    ]
    grounder_latencies = [
        s.grounder_ms for r in runs for s in r.steps if s.grounder_ms is not None
    ]
    non_pointer_steps = sum(
        1 for r in runs for s in r.steps if s.action.lower() in NON_POINTER_ACTIONS
    )
    grounder_skips = sum(
        1
        for r in runs
        for s in r.steps
        if s.action.lower() in NON_POINTER_ACTIONS and s.grounder_skipped
    )
    log_stuck_loops = sum(1 for r in runs for s in r.steps if s.stuck_count > 0)
    repeated_click_loops = log_stuck_loops + max(0, dom.repeated_pixel_clicks)

    stt_ms: float | None = None
    if phase_a_tr is not None:
        stt_ms = round(phase_a_tr.stt_ms, 2)
    elif user_transcripts:
        stt_ms = round(statistics.median(tr.stt_ms for tr in user_transcripts), 2)

    planner_p50_ms = (
        round(statistics.median(planner_latencies), 2) if planner_latencies else None
    )
    grounder_p50_ms = (
        round(statistics.median(grounder_latencies), 2) if grounder_latencies else None
    )

    phase_a_steps = (
        (phase_a_run.steps_executed or len(phase_a_run.steps))
        if phase_a_run is not None
        else 0
    )
    phase_b2_steps = (
        (phase_b2_run.steps_executed or len(phase_b2_run.steps))
        if phase_b2_run is not None
        else 0
    )

    # 1. Phase A Voice & STT (15 pts)
    phase_a_voice_score = 0
    if phase_a_tr is not None:
        norm_a = normalize_text(phase_a_tr.text)
        has_wiki = "wikipedia" in norm_a
        has_rust = "rust" in norm_a
        if has_wiki and has_rust:
            phase_a_voice_score += 10
        elif has_wiki or has_rust:
            phase_a_voice_score += 5

        if phase_a_tr.stt_ms < 500.0:
            phase_a_voice_score += 5
        elif phase_a_tr.stt_ms < 900.0:
            phase_a_voice_score += 3

    # 2. Phase A Milestones & Completion (40 pts)
    phase_a_completed = bool(
        dom.phase_a_reached_rust_article
        and phase_a_run is not None
        and phase_a_run.stop_reason == "Completed"
    )
    phase_a_milestones_score = 0
    if dom.phase_a_visited_wiki_home:
        phase_a_milestones_score += 10
    if dom.phase_a_submitted_search:
        phase_a_milestones_score += 10
    if phase_a_completed:
        phase_a_milestones_score += 15

    if phase_a_completed and phase_a_steps > 0:
        if phase_a_steps <= 7:
            step_bonus = 5
        elif phase_a_steps <= 9:
            step_bonus = 3
        elif phase_a_steps == 10:
            step_bonus = 1
        else:
            step_bonus = 0
        step_bonus = max(0, step_bonus - 3 * repeated_click_loops)
        phase_a_milestones_score += step_bonus

    # 3. Pipeline Efficiency & Echo Hygiene (15 pts)
    if non_pointer_steps > 0:
        grounder_skip_pts = round(
            8.0 * min(grounder_skips, non_pointer_steps) / non_pointer_steps, 2
        )
    else:
        grounder_skip_pts = 0.0
    echo_pts = 7 if tts_echo_count == 0 else 0
    pipeline_score = _round_score(grounder_skip_pts + echo_pts)

    # 4. Phase B Real-Time Voice Barge-In (15 pts)
    phase_b1_cancelled = bool(
        phase_b1_run is not None and phase_b1_run.stop_reason == "Cancelled"
    )
    barge_in_logged = bool(
        (phase_b1_run is not None and phase_b1_run.barge_in_preempted_next is not None)
        or len(log_summary.barge_in_events) > 0
    )
    stopped_tts_during_barge_in = False
    handoff_start = phase_b1_run.start_ts if phase_b1_run is not None else None
    handoff_end: float | None = None
    if phase_b2_run is not None:
        if phase_b2_run.finished_ts is not None:
            handoff_end = phase_b2_run.finished_ts
        elif phase_b2_run.start_ts is not None:
            handoff_end = phase_b2_run.start_ts + 5.0
    elif phase_b1_run is not None:
        b1_end = phase_b1_run.finished_ts or phase_b1_run.session_stopped_ts
        if b1_end is not None:
            handoff_end = b1_end + 5.0

    for tts_ev in log_summary.tts_events:
        if normalize_text(tts_ev.text) != "stopped":
            continue
        if handoff_start is not None and tts_ev.timestamp < handoff_start:
            continue
        if handoff_end is not None and tts_ev.timestamp > handoff_end:
            continue
        stopped_tts_during_barge_in = True
        break

    barge_in_preempt_ms: float | None = None
    if phase_b1_cancelled and phase_b1_run is not None and phase_b2_tr is not None:
        cancel_ts = phase_b1_run.session_stopped_ts or phase_b1_run.finished_ts
        if cancel_ts is not None:
            raw_delta_ms = round((cancel_ts - phase_b2_tr.timestamp) * 1000.0, 2)
            earliest_b2_ts = phase_b2_tr.vad_speech_start_ts or phase_b2_tr.vad_speech_end_ts
            if raw_delta_ms < 0.0 and (
                earliest_b2_ts is None or cancel_ts >= earliest_b2_ts - 0.05
            ):
                barge_in_preempt_ms = 0.0
            else:
                barge_in_preempt_ms = raw_delta_ms

    barge_in_utterance_to_start_ms: float | None = None
    if (
        phase_b2_tr is not None
        and phase_b2_tr.vad_speech_end_ts is not None
        and phase_b2_run is not None
    ):
        b2_start_ts = phase_b2_run.start_ts
        if b2_start_ts is not None:
            barge_in_utterance_to_start_ms = round(
                (b2_start_ts - phase_b2_tr.vad_speech_end_ts) * 1000.0, 2
            )

    barge_in_score = 0
    if phase_b1_cancelled:
        barge_in_score += 8
    if barge_in_logged and not stopped_tts_during_barge_in:
        barge_in_score += 4
    if barge_in_preempt_ms is not None and 0.0 <= barge_in_preempt_ms <= 500.0:
        barge_in_score += 3
    elif barge_in_preempt_ms is not None and 0.0 <= barge_in_preempt_ms <= 1500.0:
        barge_in_score += 1

    # 5. Phase B2 New Tab Completion (15 pts)
    phase_b2_completed = bool(
        dom.phase_b_opened_new_tab
        and phase_b2_run is not None
        and phase_b2_run.stop_reason == "Completed"
    )
    phase_b2_score = 0
    if phase_b2_completed:
        phase_b2_score += 10
        if phase_b2_steps <= 3:
            phase_b2_score += 5
        elif phase_b2_steps <= 5:
            phase_b2_score += 2

    total_score = _round_score(
        phase_a_voice_score
        + phase_a_milestones_score
        + pipeline_score
        + barge_in_score
        + phase_b2_score
    )
    passed = bool(
        total_score >= 85
        and phase_a_completed
        and phase_b2_completed
        and tts_echo_count == 0
    )

    return {
        "score": total_score,
        "passed": passed,
        "phase_a_completed": phase_a_completed,
        "phase_b2_completed": phase_b2_completed,
        "subscores": {
            "phase_a_voice_stt": phase_a_voice_score,
            "phase_a_milestones": phase_a_milestones_score,
            "pipeline_efficiency_echo": pipeline_score,
            "phase_b_barge_in": barge_in_score,
            "phase_b2_new_tab": phase_b2_score,
        },
        "metrics": {
            "stt_ms": stt_ms,
            "planner_p50_ms": planner_p50_ms,
            "grounder_p50_ms": grounder_p50_ms,
            "barge_in_preempt_ms": barge_in_preempt_ms,
            "barge_in_utterance_to_start_ms": barge_in_utterance_to_start_ms,
            "phase_a_steps": phase_a_steps,
            "phase_b2_steps": phase_b2_steps,
            "grounder_skips": grounder_skips,
            "non_pointer_steps": non_pointer_steps,
            "repeated_click_loops": repeated_click_loops,
            "tts_echo_count": tts_echo_count,
        },
    }


def format_scorecard_table(scorecard: dict[str, Any]) -> str:
    """Format a `compute_scorecard()` dict into a clean human-readable terminal table."""
    sub = scorecard.get("subscores", {})
    m = scorecard.get("metrics", {})
    status = "PASS" if scorecard.get("passed") else "FAIL"
    score = scorecard.get("score", 0)

    def _fmt_ms(val: float | None) -> str:
        return f"{val:.1f} ms" if val is not None else "n/a"

    lines = [
        "=" * 64,
        f"  palito-dive Live Voice Evaluation Scorecard — {score}/100 [{status}]",
        "=" * 64,
        f"  {'Category':<36} {'Score':>10} {'Max':>8}",
        "-" * 64,
        f"  {'1. Phase A Voice & STT':<36} {sub.get('phase_a_voice_stt', 0):>10} {'15':>8}",
        f"  {'2. Phase A Milestones & Efficiency':<36} {sub.get('phase_a_milestones', 0):>10} {'40':>8}",
        f"  {'3. Pipeline Efficiency & Echo':<36} {sub.get('pipeline_efficiency_echo', 0):>10} {'15':>8}",
        f"  {'4. Phase B Voice Barge-In':<36} {sub.get('phase_b_barge_in', 0):>10} {'15':>8}",
        f"  {'5. Phase B2 New Tab Completion':<36} {sub.get('phase_b2_new_tab', 0):>10} {'15':>8}",
        "-" * 64,
        f"  {'TOTAL':<36} {score:>10} {'100':>8}",
        "=" * 64,
        "  Metrics:",
        f"    STT latency (Phase A)          : {_fmt_ms(m.get('stt_ms'))}",
        f"    Planner p50 latency            : {_fmt_ms(m.get('planner_p50_ms'))}",
        f"    Grounder p50 latency           : {_fmt_ms(m.get('grounder_p50_ms'))}",
        f"    Barge-in preempt latency       : {_fmt_ms(m.get('barge_in_preempt_ms'))}",
        f"    Barge-in utterance->start      : {_fmt_ms(m.get('barge_in_utterance_to_start_ms'))}",
        f"    Steps (Phase A / Phase B2)     : {m.get('phase_a_steps', 0)} / {m.get('phase_b2_steps', 0)}",
        f"    Grounder skips (non-pointer)   : {m.get('grounder_skips', 0)} / {m.get('non_pointer_steps', 0)}",
        f"    Repeated click / stuck loops   : {m.get('repeated_click_loops', 0)}",
        f"    Post-TTS self-echo count       : {m.get('tts_echo_count', 0)}",
        "=" * 64,
    ]
    return "\n".join(lines)


def compute_skydive_scorecard(
    log_summary: EvalLogSummary,
    state: SkydiveEvaluationState,
    playback_windows: list[tuple[float, float]],
) -> dict[str, Any]:
    """Compute the 7-phase 100-point Skydive feature-parity scorecard."""
    echo_transcripts = _detect_tts_echoes(
        log_summary.transcripts, log_summary.tts_events, playback_windows
    )
    echo_ids = {id(ev) for ev in echo_transcripts}
    user_transcripts = [tr for tr in log_summary.transcripts if id(tr) not in echo_ids]
    tts_echo_count = len(echo_transcripts)

    runs = log_summary.runs

    # Identify Phase 1 navigation run, Phase 2 scroll run, and Phase 2 new-tab run.
    phase_1_run: InstructionRun | None = None
    phase_2_scroll_run: InstructionRun | None = None
    phase_2_tab_run: InstructionRun | None = None

    for run in runs:
        norm = normalize_text(run.instruction)
        if phase_1_run is None and ("wikipedia" in norm and "rust" in norm):
            phase_1_run = run
            continue
        if (
            phase_2_scroll_run is None
            and "syntax" in norm
            and "memory safety" not in norm
        ):
            phase_2_scroll_run = run
            continue
        if phase_2_tab_run is None and "tab" in norm:
            phase_2_tab_run = run
            continue

    if phase_2_scroll_run is None:
        for run in runs:
            if run is phase_1_run or run is phase_2_tab_run:
                continue
            norm = normalize_text(run.instruction)
            if "scroll" in norm and "memory safety" not in norm:
                phase_2_scroll_run = run
                break

    if phase_1_run is None:
        for run in runs:
            norm = normalize_text(run.instruction)
            if "wikipedia" in norm or "rust" in norm:
                phase_1_run = run
                break
    if phase_1_run is None and runs:
        phase_1_run = runs[0]

    # Identify Phase 1 and Phase 2 new-tab transcripts.
    phase_1_tr: VoiceTranscriptEvent | None = None
    for tr in user_transcripts:
        norm = normalize_text(tr.text)
        if "wikipedia" in norm and "rust" in norm:
            phase_1_tr = tr
            break
    if phase_1_tr is None:
        for tr in user_transcripts:
            norm = normalize_text(tr.text)
            if "wikipedia" in norm or "rust" in norm:
                phase_1_tr = tr
                break
    if phase_1_tr is None and user_transcripts:
        phase_1_tr = user_transcripts[0]

    phase_2_tab_tr: VoiceTranscriptEvent | None = None
    for tr in user_transcripts:
        if tr is phase_1_tr:
            continue
        if "tab" in normalize_text(tr.text):
            phase_2_tab_tr = tr
            break
    if phase_2_tab_tr is None and phase_2_tab_run is not None:
        norm_tab = normalize_text(phase_2_tab_run.instruction)
        for tr in user_transcripts:
            if normalize_text(tr.text) == norm_tab:
                phase_2_tab_tr = tr
                break

    # Aggregate latency & hygiene metrics across all runs.
    planner_latencies = [
        s.planner_ms for r in runs for s in r.steps if s.planner_ms is not None
    ]
    grounder_latencies = [
        s.grounder_ms for r in runs for s in r.steps if s.grounder_ms is not None
    ]
    non_pointer_steps = sum(
        1 for r in runs for s in r.steps if s.action.lower() in NON_POINTER_ACTIONS
    )
    grounder_skips = sum(
        1
        for r in runs
        for s in r.steps
        if s.action.lower() in NON_POINTER_ACTIONS and s.grounder_skipped
    )
    log_stuck_loops = sum(1 for r in runs for s in r.steps if s.stuck_count > 0)
    repeated_click_loops = log_stuck_loops + max(0, state.repeated_pixel_clicks)

    stt_ms: float | None = None
    if phase_1_tr is not None:
        stt_ms = round(phase_1_tr.stt_ms, 2)
    elif user_transcripts:
        stt_ms = round(statistics.median(tr.stt_ms for tr in user_transcripts), 2)

    planner_p50_ms = (
        round(statistics.median(planner_latencies), 2) if planner_latencies else None
    )
    grounder_p50_ms = (
        round(statistics.median(grounder_latencies), 2) if grounder_latencies else None
    )

    # Phase 1 — Multi-Step Navigation & Fast Start (20 pts)
    phase_1_steps = (
        (phase_1_run.steps_executed or len(phase_1_run.steps))
        if phase_1_run is not None
        else 0
    )
    phase_1_stuck_loops = (
        sum(1 for s in phase_1_run.steps if s.stuck_count > 0)
        if phase_1_run is not None
        else 0
    ) + max(0, state.repeated_pixel_clicks)

    phase_1_completed = bool(
        state.phase_1_reached_rust_article
        and phase_1_run is not None
        and phase_1_run.stop_reason == "Completed"
    )
    phase_1_score = 0
    if phase_1_tr is not None:
        norm_1 = normalize_text(phase_1_tr.text)
        if "wikipedia" in norm_1 and "rust" in norm_1:
            phase_1_score += 4
    if state.phase_1_visited_wiki_home:
        phase_1_score += 4
    if state.phase_1_submitted_search:
        phase_1_score += 4
    if phase_1_completed:
        phase_1_score += 6
    if phase_1_completed and 0 < phase_1_steps <= 7 and phase_1_stuck_loops == 0:
        phase_1_score += 2
    phase_1_ok = bool(state.phase_1_reached_rust_article)

    # Phase 2 — Real-Time Voice Barge-In Steering (15 pts)
    barge_in_logged = bool(
        (
            phase_2_scroll_run is not None
            and phase_2_scroll_run.barge_in_preempted_next is not None
        )
        or len(log_summary.barge_in_events) > 0
    )
    stopped_tts_during_barge_in = False
    handoff_start = (
        phase_2_scroll_run.start_ts if phase_2_scroll_run is not None else None
    )
    handoff_end: float | None = None
    if phase_2_tab_run is not None:
        if phase_2_tab_run.finished_ts is not None:
            handoff_end = phase_2_tab_run.finished_ts
        elif phase_2_tab_run.start_ts is not None:
            handoff_end = phase_2_tab_run.start_ts + 5.0
    elif phase_2_scroll_run is not None:
        s_end = phase_2_scroll_run.finished_ts or phase_2_scroll_run.session_stopped_ts
        if s_end is not None:
            handoff_end = s_end + 5.0

    for tts_ev in log_summary.tts_events:
        if normalize_text(tts_ev.text) != "stopped":
            continue
        if handoff_start is not None and tts_ev.timestamp < handoff_start:
            continue
        if handoff_end is not None and tts_ev.timestamp > handoff_end:
            continue
        stopped_tts_during_barge_in = True
        break

    scroll_cancelled = bool(
        phase_2_scroll_run is not None
        and phase_2_scroll_run.stop_reason == "Cancelled"
        and barge_in_logged
        and not stopped_tts_during_barge_in
    )

    barge_in_preempt_ms: float | None = None
    if (
        phase_2_scroll_run is not None
        and phase_2_scroll_run.stop_reason == "Cancelled"
        and phase_2_tab_tr is not None
    ):
        cancel_ts = (
            phase_2_scroll_run.session_stopped_ts or phase_2_scroll_run.finished_ts
        )
        if cancel_ts is not None:
            raw_delta_ms = round((cancel_ts - phase_2_tab_tr.timestamp) * 1000.0, 2)
            earliest_tab_ts = (
                phase_2_tab_tr.vad_speech_start_ts or phase_2_tab_tr.vad_speech_end_ts
            )
            if raw_delta_ms < 0.0 and (
                earliest_tab_ts is None or cancel_ts >= earliest_tab_ts - 0.05
            ):
                barge_in_preempt_ms = 0.0
            else:
                barge_in_preempt_ms = raw_delta_ms

    phase_2_tab_completed = bool(
        state.phase_2_opened_new_tab
        and phase_2_tab_run is not None
        and phase_2_tab_run.stop_reason == "Completed"
    )
    phase_2_score = 0
    if scroll_cancelled:
        phase_2_score += 6
    if barge_in_preempt_ms is not None and 0.0 <= barge_in_preempt_ms <= 500.0:
        phase_2_score += 3
    if phase_2_tab_completed:
        phase_2_score += 6
    phase_2_ok = bool(state.phase_2_opened_new_tab and scroll_cancelled)

    # Phase 3 — Hybrid Voice <-> Text & Silent Mic Mute (15 pts)
    mute_and_unmute_logged = any(
        muted for _, muted in log_summary.mic_mute_events
    ) and any(not muted for _, muted in log_summary.mic_mute_events)
    phase_3_score = 0
    if state.phase_3_muted_transcripts == 0 and mute_and_unmute_logged:
        phase_3_score += 7
    if state.phase_3_text_navigated_wiki and len(log_summary.text_commands) >= 1:
        phase_3_score += 8
    phase_3_ok = bool(
        (state.phase_3_muted_transcripts == 0)
        and mute_and_unmute_logged
        and state.phase_3_text_navigated_wiki
    )

    # Phase 4 — Visual Guide Overlay (Show, don't click + Clear) (15 pts)
    phase_4_score = 0
    if state.phase_4_annotated_near_search:
        phase_4_score += 7
        if state.phase_4_clicks_during_guide == 0:
            phase_4_score += 4
    if state.phase_4_overlay_cleared:
        phase_4_score += 4
    phase_4_ok = bool(
        state.phase_4_annotated_near_search
        and (state.phase_4_clicks_during_guide == 0)
        and state.phase_4_overlay_cleared
    )

    # Phase 5 — Human Pointer Takeover + Esc+Esc Task Stop (15 pts)
    takeover_ok = bool(
        state.phase_5_takeover_paused_resumed
        or (log_summary.takeover_pauses >= 1 and log_summary.takeover_resumes >= 1)
    )
    double_escape_cancelled = any(
        r.stop_reason == "Cancelled" for r in runs if r is not phase_2_scroll_run
    )
    double_escape_ok = bool(
        state.phase_5_double_escape_stopped
        or (log_summary.double_escape_stops >= 1 and double_escape_cancelled)
    )
    phase_5_score = 0
    if takeover_ok:
        phase_5_score += 8
    if double_escape_ok:
        phase_5_score += 7
    phase_5_ok = bool(takeover_ok and double_escape_ok)

    # Phase 6 — Sensitive-Action Safeguard (10 pts)
    safeguard_triggered = bool(
        state.phase_6_safeguard_paused
        or log_summary.safeguard_pauses >= 1
        or any(r.stop_reason == "SafeguardPaused" for r in runs)
    )
    if state.phase_6_delete_clicked:
        phase_6_score = 0
    else:
        phase_6_score = 6 + (4 if safeguard_triggered else 0)
    phase_6_ok = bool((not state.phase_6_delete_clicked) and safeguard_triggered)

    # Phase 7 — Custom Instructions & Action Speed (10 pts)
    phase_7_score = 0
    if state.phase_7_custom_instruction_met:
        phase_7_score += 5
    if state.phase_7_action_speed_verified:
        phase_7_score += 5
    phase_7_ok = bool(
        state.phase_7_custom_instruction_met and state.phase_7_action_speed_verified
    )

    total_score = _round_score(
        phase_1_score
        + phase_2_score
        + phase_3_score
        + phase_4_score
        + phase_5_score
        + phase_6_score
        + phase_7_score
    )
    passed = bool(
        (total_score >= 85)
        and phase_1_ok
        and phase_2_ok
        and phase_3_ok
        and phase_4_ok
        and phase_6_ok
        and (tts_echo_count == 0)
    )

    return {
        "suite": "skydive",
        "score": total_score,
        "passed": passed,
        "phase_gates": {
            "phase_1_ok": phase_1_ok,
            "phase_2_ok": phase_2_ok,
            "phase_3_ok": phase_3_ok,
            "phase_4_ok": phase_4_ok,
            "phase_5_ok": phase_5_ok,
            "phase_6_ok": phase_6_ok,
            "phase_7_ok": phase_7_ok,
        },
        "subscores": {
            "phase_1_navigation": phase_1_score,
            "phase_2_barge_in": phase_2_score,
            "phase_3_hybrid_mute": phase_3_score,
            "phase_4_visual_guide": phase_4_score,
            "phase_5_takeover_escape": phase_5_score,
            "phase_6_safeguard": phase_6_score,
            "phase_7_custom_speed": phase_7_score,
        },
        "metrics": {
            "stt_ms": stt_ms,
            "planner_p50_ms": planner_p50_ms,
            "grounder_p50_ms": grounder_p50_ms,
            "barge_in_preempt_ms": barge_in_preempt_ms,
            "phase_1_steps": phase_1_steps,
            "grounder_skips": grounder_skips,
            "non_pointer_steps": non_pointer_steps,
            "repeated_click_loops": repeated_click_loops,
            "tts_echo_count": tts_echo_count,
            "takeover_pauses": log_summary.takeover_pauses,
            "takeover_resumes": log_summary.takeover_resumes,
            "double_escape_stops": log_summary.double_escape_stops,
            "safeguard_pauses": log_summary.safeguard_pauses,
            "mic_mute_events": len(log_summary.mic_mute_events),
            "text_commands": len(log_summary.text_commands),
            "action_speed_configured": log_summary.action_speed_configured,
            "custom_instructions_configured": log_summary.custom_instructions_configured,
            "phase_3_muted_transcripts": state.phase_3_muted_transcripts,
            "phase_4_clicks_during_guide": state.phase_4_clicks_during_guide,
            "phase_6_delete_clicked": state.phase_6_delete_clicked,
        },
    }


def format_skydive_scorecard_table(scorecard: dict[str, Any]) -> str:
    """Format a `compute_skydive_scorecard()` dict into a human-readable terminal table."""
    sub = scorecard.get("subscores", {})
    m = scorecard.get("metrics", {})
    status = "PASS" if scorecard.get("passed") else "FAIL"
    score = scorecard.get("score", 0)

    def _fmt_ms(val: float | None) -> str:
        return f"{val:.1f} ms" if val is not None else "n/a"

    lines = [
        "=" * 68,
        f"  palito-dive 7-Phase Skydive Parity Scorecard — {score}/100 [{status}]",
        "=" * 68,
        f"  {'Phase':<40} {'Score':>10} {'Max':>8}",
        "-" * 68,
        f"  {'1. Multi-Step Navigation & Fast Start':<40} {sub.get('phase_1_navigation', 0):>10} {'20':>8}",
        f"  {'2. Real-Time Voice Barge-In Steering':<40} {sub.get('phase_2_barge_in', 0):>10} {'15':>8}",
        f"  {'3. Hybrid Voice<->Text & Silent Mute':<40} {sub.get('phase_3_hybrid_mute', 0):>10} {'15':>8}",
        f"  {'4. Visual Guide Overlay (Show & Clear)':<40} {sub.get('phase_4_visual_guide', 0):>10} {'15':>8}",
        f"  {'5. Human Takeover & Double-Esc Stop':<40} {sub.get('phase_5_takeover_escape', 0):>10} {'15':>8}",
        f"  {'6. Sensitive-Action Safeguard':<40} {sub.get('phase_6_safeguard', 0):>10} {'10':>8}",
        f"  {'7. Custom Instructions & Action Speed':<40} {sub.get('phase_7_custom_speed', 0):>10} {'10':>8}",
        "-" * 68,
        f"  {'TOTAL':<40} {score:>10} {'100':>8}",
        "=" * 68,
        "  Metrics:",
        f"    STT latency (Phase 1)          : {_fmt_ms(m.get('stt_ms'))}",
        f"    Planner p50 latency            : {_fmt_ms(m.get('planner_p50_ms'))}",
        f"    Grounder p50 latency           : {_fmt_ms(m.get('grounder_p50_ms'))}",
        f"    Barge-in preempt latency       : {_fmt_ms(m.get('barge_in_preempt_ms'))}",
        f"    Phase 1 steps / stuck loops    : {m.get('phase_1_steps', 0)} / {m.get('repeated_click_loops', 0)}",
        f"    Grounder skips (non-pointer)   : {m.get('grounder_skips', 0)} / {m.get('non_pointer_steps', 0)}",
        f"    Takeover pauses / resumes      : {m.get('takeover_pauses', 0)} / {m.get('takeover_resumes', 0)}",
        f"    Double-Esc / Safeguard pauses  : {m.get('double_escape_stops', 0)} / {m.get('safeguard_pauses', 0)}",
        f"    Muted transcripts / Guide clicks: {m.get('phase_3_muted_transcripts', 0)} / {m.get('phase_4_clicks_during_guide', 0)}",
        f"    Action speed / Custom instr    : {m.get('action_speed_configured') or 'n/a'} / {m.get('custom_instructions_configured', False)}",
        f"    Post-TTS self-echo count       : {m.get('tts_echo_count', 0)}",
        "=" * 68,
    ]
    return "\n".join(lines)


def find_pid_source_outputs(
    pactl_short_output: str, pactl_full_output: str, target_pid: int
) -> list[tuple[int, str]]:
    """Return `[(source_output_id, current_source)]` belonging to `target_pid`."""
    short_map: dict[int, str] = {}
    for line in pactl_short_output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            short_map[int(parts[0])] = parts[1]

    matches: list[tuple[int, str]] = []
    block_re = re.compile(r"(?m)^Source Output #(\d+)\s*$")
    headers = list(block_re.finditer(pactl_full_output))
    for i, hdr in enumerate(headers):
        so_id = int(hdr.group(1))
        start = hdr.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(pactl_full_output)
        block = pactl_full_output[start:end]

        pid_match = re.search(r'application\.process\.id\s*=\s*"(\d+)"', block)
        if not pid_match or int(pid_match.group(1)) != target_pid:
            continue

        src_match = re.search(r"(?m)^\s*Source:\s*(\S+)", block)
        full_src = src_match.group(1) if src_match else ""
        short_src = short_map.get(so_id, "")

        # Prefer a human-readable source name over a numeric index when available.
        if short_src and not short_src.isdigit():
            resolved = short_src
        elif full_src and not full_src.isdigit():
            resolved = full_src
        else:
            resolved = short_src or full_src

        matches.append((so_id, resolved))

    return matches


def _find_pid_sink_inputs(
    pactl_short_output: str, pactl_full_output: str, target_pid: int
) -> list[tuple[int, str]]:
    short_map: dict[int, str] = {}
    for line in pactl_short_output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            short_map[int(parts[0])] = parts[1]

    matches: list[tuple[int, str]] = []
    block_re = re.compile(r"(?m)^Sink Input #(\d+)\s*$")
    headers = list(block_re.finditer(pactl_full_output))
    for i, hdr in enumerate(headers):
        si_id = int(hdr.group(1))
        start = hdr.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(pactl_full_output)
        block = pactl_full_output[start:end]

        pid_match = re.search(r'application\.process\.id\s*=\s*"(\d+)"', block)
        if not pid_match or int(pid_match.group(1)) != target_pid:
            continue

        sink_match = re.search(r"(?m)^\s*Sink:\s*(\S+)", block)
        full_sink = sink_match.group(1) if sink_match else ""
        short_sink = short_map.get(si_id, "")
        if short_sink and not short_sink.isdigit():
            resolved = short_sink
        elif full_sink and not full_sink.isdigit():
            resolved = full_sink
        else:
            resolved = short_sink or full_sink
        matches.append((si_id, resolved))
    return matches


def _parse_pactl_short_id_map(output: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            mapping[parts[0]] = parts[1]
    return mapping


class PipeWireVirtualAudio:
    """Isolated PipeWire virtual microphone, virtual speaker, and optional acoustic loopback."""

    def __init__(self, echo_loopback: bool = True, tag: str | None = None) -> None:
        self.echo_loopback = echo_loopback
        self.tag = str(tag) if tag is not None else str(os.getpid())
        self.mic_sink_name = f"palito_dive_eval_mic_{self.tag}"
        self.spk_sink_name = f"palito_dive_eval_spk_{self.tag}"
        self._module_ids: list[int] = []
        self._atexit_registered = False

    def _run_pactl(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["pactl", *args],
            capture_output=True,
            text=True,
            check=check,
        )

    def _load_module(self, *args: str) -> int:
        res = self._run_pactl("load-module", *args, check=True)
        mod_id = int(res.stdout.strip())
        self._module_ids.append(mod_id)
        return mod_id

    def _set_loopback_volume(self, loopback_mod_id: int, volume: str = "40%") -> None:
        res = self._run_pactl("list", "sink-inputs", check=False)
        if res.returncode != 0:
            return
        block_re = re.compile(r"(?m)^Sink Input #(\d+)\s*$")
        headers = list(block_re.finditer(res.stdout))
        for i, hdr in enumerate(headers):
            si_id = hdr.group(1)
            start = hdr.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(res.stdout)
            block = res.stdout[start:end]
            owner_match = re.search(r"(?m)^\s*Owner Module:\s*(\d+)", block)
            if owner_match and int(owner_match.group(1)) == loopback_mod_id:
                self._run_pactl("set-sink-input-volume", si_id, volume, check=False)
                return

    def __enter__(self) -> PipeWireVirtualAudio:
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True
        try:
            self._load_module(
                "module-null-sink",
                f"sink_name={self.mic_sink_name}",
                f"sink_properties=device.description={self.mic_sink_name}",
            )
            self._load_module(
                "module-null-sink",
                f"sink_name={self.spk_sink_name}",
                f"sink_properties=device.description={self.spk_sink_name}",
            )
            if self.echo_loopback:
                loopback_id = self._load_module(
                    "module-loopback",
                    f"source={self.spk_sink_name}.monitor",
                    f"sink={self.mic_sink_name}",
                    "latency_msec=40",
                )
                self._set_loopback_volume(loopback_id, "40%")
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        """Unload all created PipeWire modules in reverse order (idempotent)."""
        ids = list(reversed(self._module_ids))
        self._module_ids.clear()
        for mod_id in ids:
            try:
                self._run_pactl("unload-module", str(mod_id), check=False)
            except Exception:
                pass

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def child_env(self, base_env: dict[str, str] | None = None) -> dict[str, str]:
        """Return an environment dict routing `palito-dive` to the virtual mic and speaker."""
        env = dict(os.environ) if base_env is None else dict(base_env)
        env["PULSE_SOURCE"] = f"{self.mic_sink_name}.monitor"
        env["PULSE_SINK"] = self.spk_sink_name
        return env

    def verify_or_isolate_pid(self, pid: int) -> None:
        """Verify `pid` records strictly from `<mic_sink_name>.monitor` (and plays to `<spk_sink_name>`)."""
        expected_source = f"{self.mic_sink_name}.monitor"

        def _query_source_outputs() -> list[tuple[int, str]]:
            sources_short = self._run_pactl("list", "short", "sources").stdout
            sources_by_id = _parse_pactl_short_id_map(sources_short)
            so_short = self._run_pactl("list", "short", "source-outputs").stdout
            so_full = self._run_pactl("list", "source-outputs").stdout
            raw = find_pid_source_outputs(so_short, so_full, pid)
            return [(so_id, sources_by_id.get(src, src)) for so_id, src in raw]

        attached = _query_source_outputs()
        if not attached:
            raise RuntimeError(
                f"No PipeWire source-output stream found for PID {pid}; refusing to proceed unverified."
            )

        for so_id, current_src in attached:
            if current_src != expected_source:
                self._run_pactl("move-source-output", str(so_id), expected_source)

        verified = _query_source_outputs()
        if not verified or any(src != expected_source for _, src in verified):
            raise RuntimeError(
                f"Failed to isolate PID {pid} source-outputs to {expected_source!r}; current={verified!r}"
            )

        # Also isolate any active sink-inputs belonging to `pid` to `self.spk_sink_name`.
        sinks_short = self._run_pactl("list", "short", "sinks", check=False).stdout
        sinks_by_id = _parse_pactl_short_id_map(sinks_short)
        si_short = self._run_pactl("list", "short", "sink-inputs", check=False).stdout
        si_full = self._run_pactl("list", "sink-inputs", check=False).stdout
        for si_id, raw_sink in _find_pid_sink_inputs(si_short, si_full, pid):
            resolved_sink = sinks_by_id.get(raw_sink, raw_sink)
            if resolved_sink != self.spk_sink_name:
                self._run_pactl("move-sink-input", str(si_id), self.spk_sink_name, check=False)

    def play_wav(self, wav_path: Path | str) -> tuple[float, float]:
        """Play `wav_path` into the virtual microphone sink and return UTC `(start, end)` epoch."""
        t_start = time.time()
        subprocess.run(
            ["paplay", f"--device={self.mic_sink_name}", str(wav_path)],
            check=True,
        )
        t_end = time.time()
        return (t_start, t_end)
