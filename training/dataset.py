#!/usr/bin/env python3
"""Dataset preparation for Palito Dive 2B-4B GUI Grounder distillation & DPO/GRPO.

Converts:
  1. `palito-dive --record` `trajectory.jsonl` files (including Kill Switch aborts
     and user mouse overrides as DPO/GRPO hard negatives).
  2. ScreenSpot / ScreenSpot-v2 / ScreenSpot-Pro JSON/JSONL grounding datasets.
  3. OSWorld-G JSON/JSONL grounding datasets.

Outputs:
  - SFT JSONL with exact decomposed `{ "thought", "target_desc", "action", "x", "y" }`
    (`0..=1000`) assistant payloads matching `palito_dive::agent::ActionSchema`.
  - DPO/GRPO JSONL preference pairs (`prompt`, `chosen`, `rejected`, `image`, ...)
    mined from Kill Switch aborts, user mouse overrides, and optional off-target
    ScreenSpot/OSWorld-G hard negatives.
  - Optional plain-text calibration corpus (`--calibration-out`) for GUI-trajectory
    Hessian calibration during `palito convert` PLT1/PLT2 export.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Iterable

NORMALIZED_MAX = 1000

SUPPORTED_ACTIONS = (
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "move",
    "scroll",
    "type_text",
    "key_press",
    "wait",
    "done",
)

SUPPORTED_ACTIONS_SET = frozenset(SUPPORTED_ACTIONS)

SYSTEM_PROMPT = (
    "You are a desktop UI grounder and automation agent. "
    "Given a screen image and an instruction, respond with a single JSON object "
    "containing keys: thought, target_desc, action, x, y (and optional text). "
    "Coordinates (x, y) must be integers normalized to 0..=1000."
)


@dataclasses.dataclass(frozen=True)
class ActionPayload:
    """Exact Python mirror of `palito_dive::agent::ActionSchema`."""

    thought: str
    target_desc: str
    action: str
    x: int
    y: int
    text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "thought": self.thought,
            "target_desc": self.target_desc,
            "action": self.action,
            "x": self.x,
            "y": self.y,
        }
        if self.text is not None:
            payload["text"] = self.text
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))


@dataclasses.dataclass
class ConversionStats:
    sft_count: int = 0
    dpo_count: int = 0
    trajectory_files: int = 0
    kill_switch_negatives: int = 0
    user_override_negatives: int = 0
    screenspot_count: int = 0
    osworld_g_count: int = 0
    synthetic_negatives: int = 0
    skipped: int = 0


def clamp_norm(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError(f"non-finite coordinate value: {value}")
    return max(0, min(NORMALIZED_MAX, int(round(value))))


def normalize_action(raw: Any, default: str = "click") -> str:
    if not isinstance(raw, str) or not raw.strip():
        return default
    name = raw.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "left_click": "click",
        "tap": "click",
        "press": "key_press",
        "hotkey": "key_press",
        "type": "type_text",
        "write": "type_text",
        "input_text": "type_text",
        "hover": "move",
        "mouse_move": "move",
        "finish": "done",
        "complete": "done",
    }
    name = aliases.get(name, name)
    if name not in SUPPORTED_ACTIONS_SET:
        raise ValueError(f"unsupported action '{raw}' (normalized '{name}')")
    return name


def normalize_point(
    x: float,
    y: float,
    width: float | None = None,
    height: float | None = None,
) -> tuple[int, int]:
    """Normalize a coordinate pair into `0..=1000`.

    Handles:
      - `0.0..=1.0` fractional coordinates
      - pixel coordinates when `width` and `height` are provided (> 1)
      - already-normalized `0..=1000` coordinates
    """
    if width and height and width > 1 and height > 1:
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            return clamp_norm(x * NORMALIZED_MAX), clamp_norm(y * NORMALIZED_MAX)
        return (
            clamp_norm((x / width) * NORMALIZED_MAX),
            clamp_norm((y / height) * NORMALIZED_MAX),
        )
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return clamp_norm(x * NORMALIZED_MAX), clamp_norm(y * NORMALIZED_MAX)
    return clamp_norm(x), clamp_norm(y)


def bbox_to_center_norm(
    bbox: list[float],
    width: float | None = None,
    height: float | None = None,
    bbox_format: str = "auto",
) -> tuple[int, int, tuple[float, float, float, float]]:
    """Convert a 4-element bounding box to normalized `(cx, cy)` in `0..=1000`
    and normalized `(x1, y1, x2, y2)` in `0..=1000`.
    """
    if len(bbox) != 4:
        raise ValueError(f"expected 4-element bbox, got {len(bbox)}")
    a, b, c, d = (float(v) for v in bbox)

    fmt = bbox_format
    if fmt == "auto":
        # If c <= a or d <= b, it must be [x, y, w, h].
        # ScreenSpot uses [x, y, w, h] in pixels or normalized [x1, y1, x2, y2];
        # OSWorld-G commonly uses [x1, y1, x2, y2] or [x, y, w, h].
        if c <= a or d <= b:
            fmt = "xywh"
        else:
            fmt = "xyxy"

    if fmt == "xywh":
        x1, y1, x2, y2 = a, b, a + c, b + d
    elif fmt == "xyxy":
        x1, y1, x2, y2 = a, b, c, d
    else:
        raise ValueError(f"unknown bbox_format '{bbox_format}'")

    nx1, ny1 = normalize_point(x1, y1, width, height)
    nx2, ny2 = normalize_point(x2, y2, width, height)
    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1
    cx = clamp_norm(0.5 * (nx1 + nx2))
    cy = clamp_norm(0.5 * (ny1 + ny2))
    return cx, cy, (float(nx1), float(ny1), float(nx2), float(ny2))


def make_user_prompt(
    instruction: str,
    screen_width: int | None = None,
    screen_height: int | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    parts = [f"Instruction: {instruction.strip()}"]
    if screen_width and screen_height:
        parts.append(f"Screen frame: {screen_width}x{screen_height}")
    if history:
        compact = json.dumps(history[-4:], ensure_ascii=False, separators=(",", ":"))
        parts.append(f"Previous steps: {compact}")
    parts.append(
        'Respond with JSON {"thought": "...", "target_desc": "...", '
        '"action": "...", "x": <0..1000>, "y": <0..1000>}.'
    )
    return "\n".join(parts)


def make_sft_record(
    user_prompt: str,
    payload: ActionPayload,
    image_path: str | None,
    source: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": payload.to_json()},
        ],
        "action_payload": payload.to_dict(),
        "source": source,
    }
    if image_path:
        record["image"] = image_path
    if metadata:
        record["metadata"] = metadata
    return record


def make_dpo_record(
    user_prompt: str,
    chosen: ActionPayload,
    rejected: ActionPayload,
    image_path: str | None,
    source: str,
    negative_type: str,
    reward_chosen: float = 1.0,
    reward_rejected: float = -1.0,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "chosen": [{"role": "assistant", "content": chosen.to_json()}],
        "rejected": [{"role": "assistant", "content": rejected.to_json()}],
        "chosen_payload": chosen.to_dict(),
        "rejected_payload": rejected.to_dict(),
        "reward_chosen": reward_chosen,
        "reward_rejected": reward_rejected,
        "source": source,
        "negative_type": negative_type,
    }
    if image_path:
        record["image"] = image_path
    return record


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        items: list[dict[str, Any]] = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{idx}: expected JSON object")
            items.append(obj)
        return items
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        for key in ("data", "samples", "annotations", "examples", "items"):
            if isinstance(parsed.get(key), list):
                return [x for x in parsed[key] if isinstance(x, dict)]
        return [parsed]
    raise ValueError(f"{path}: unsupported JSON top-level type {type(parsed).__name__}")


def _resolve_image_path(
    raw_image: Any,
    base_dir: Path,
    image_root: Path | None,
) -> str | None:
    if not isinstance(raw_image, str) or not raw_image.strip():
        return None
    p = Path(raw_image.strip())
    if p.is_absolute():
        return str(p)
    if image_root is not None:
        return str((image_root / p).resolve())
    return str((base_dir / p).resolve())


def _extract_action_payload(
    entry: dict[str, Any],
    default_thought: str = "",
    default_target: str = "",
    width: float | None = None,
    height: float | None = None,
) -> ActionPayload:
    thought = str(entry.get("thought") or default_thought).strip()
    target_desc = str(entry.get("target_desc") or default_target).strip()
    action = normalize_action(entry.get("action"), default="click")
    x_raw = entry.get("x")
    y_raw = entry.get("y")
    if x_raw is None or y_raw is None:
        raise ValueError("missing required x/y coordinates")
    x, y = normalize_point(float(x_raw), float(y_raw), width, height)
    text_val = entry.get("text")
    text = str(text_val) if text_val is not None else None
    return ActionPayload(
        thought=thought,
        target_desc=target_desc,
        action=action,
        x=x,
        y=y,
        text=text,
    )


def convert_trajectory_jsonl(
    path: Path,
    image_root: Path | None,
    stats: ConversionStats,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert a `palito-dive --record` `trajectory.jsonl` file into SFT & DPO records.

    Recognizes Kill Switch aborts (`kill_switch`, `aborted`, `stop_reason == "Cancelled"`,
    `event == "kill_switch"`) and user mouse overrides (`user_override`, `correction`,
    `override_by_user`, `event == "user_override"`) as DPO/GRPO hard negatives.
    """
    entries = _load_json_or_jsonl(path)
    stats.trajectory_files += 1

    sft_records: list[dict[str, Any]] = []
    dpo_records: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    base_dir = path.parent

    # Optional sibling session metadata (e.g. session.json) if present.
    session_instruction = ""
    session_meta_path = base_dir / "session.json"
    if session_meta_path.is_file():
        try:
            meta = json.loads(session_meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                session_instruction = str(meta.get("instruction") or "")
        except Exception:
            pass

    for idx, entry in enumerate(entries):
        try:
            event = str(entry.get("event") or "").strip().lower()
            stop_reason = str(entry.get("stop_reason") or "").strip().lower()
            is_kill_switch = bool(
                entry.get("kill_switch")
                or entry.get("aborted")
                or event in ("kill_switch", "kill_switch_abort", "cancelled", "abort")
                or stop_reason == "cancelled"
            )
            override_obj = (
                entry.get("user_override")
                or entry.get("correction")
                or entry.get("chosen")
            )
            is_user_override = bool(
                override_obj
                or entry.get("override_by_user")
                or event in ("user_override", "mouse_override")
            )

            # Handle standalone trailing abort marker referencing the previous step.
            if (is_kill_switch or is_user_override) and (
                entry.get("x") is None or entry.get("y") is None
            ):
                if sft_records:
                    prev_sft = sft_records.pop()
                    prev_payload = _extract_action_payload(prev_sft["action_payload"])
                    prev_prompt = prev_sft["messages"][1]["content"]
                    prev_image = prev_sft.get("image")
                    if isinstance(override_obj, dict):
                        chosen = _extract_action_payload(
                            override_obj,
                            default_thought=f"User corrected target: {prev_payload.target_desc}",
                            default_target=prev_payload.target_desc,
                        )
                        neg_type = "user_override"
                        stats.user_override_negatives += 1
                        sft_records.append(
                            make_sft_record(
                                prev_prompt,
                                chosen,
                                prev_image,
                                source="palito_dive_user_override",
                                metadata={"trajectory": str(path), "step": idx},
                            )
                        )
                    else:
                        chosen = ActionPayload(
                            thought="Action was unsafe or off-target; pause and wait for user.",
                            target_desc="safe_pause",
                            action="wait",
                            x=prev_payload.x,
                            y=prev_payload.y,
                        )
                        neg_type = "kill_switch_abort"
                        stats.kill_switch_negatives += 1
                    dpo_records.append(
                        make_dpo_record(
                            prev_prompt,
                            chosen=chosen,
                            rejected=prev_payload,
                            image_path=prev_image,
                            source="palito_dive_trajectory",
                            negative_type=neg_type,
                        )
                    )
                    stats.sft_count = max(0, stats.sft_count - 1)
                    stats.dpo_count += 1
                continue

            width = entry.get("screen_width") or entry.get("width")
            height = entry.get("screen_height") or entry.get("height")
            payload = _extract_action_payload(
                entry,
                width=float(width) if width else None,
                height=float(height) if height else None,
            )

            instruction = str(
                entry.get("instruction")
                or session_instruction
                or payload.target_desc
                or payload.thought
            ).strip()
            image_path = _resolve_image_path(
                entry.get("image") or entry.get("frame_path") or entry.get("screenshot"),
                base_dir=base_dir,
                image_root=image_root,
            )
            user_prompt = make_user_prompt(
                instruction=instruction,
                screen_width=int(width) if width else None,
                screen_height=int(height) if height else None,
                history=history,
            )

            if is_kill_switch or is_user_override or entry.get("rejected") is True:
                if isinstance(override_obj, dict):
                    chosen = _extract_action_payload(
                        override_obj,
                        default_thought=f"User corrected target: {payload.target_desc}",
                        default_target=payload.target_desc,
                        width=float(width) if width else None,
                        height=float(height) if height else None,
                    )
                    neg_type = "user_override"
                    stats.user_override_negatives += 1
                    # Also include the human-corrected step as a positive SFT example.
                    sft_records.append(
                        make_sft_record(
                            user_prompt,
                            chosen,
                            image_path,
                            source="palito_dive_user_override",
                            metadata={
                                "trajectory": str(path),
                                "step": entry.get("step", idx),
                            },
                        )
                    )
                    stats.sft_count += 1
                else:
                    chosen = ActionPayload(
                        thought="Kill switch triggered; halt and wait before taking action.",
                        target_desc="safe_pause",
                        action="wait",
                        x=payload.x,
                        y=payload.y,
                    )
                    neg_type = "kill_switch_abort"
                    stats.kill_switch_negatives += 1

                dpo_records.append(
                    make_dpo_record(
                        user_prompt=user_prompt,
                        chosen=chosen,
                        rejected=payload,
                        image_path=image_path,
                        source="palito_dive_trajectory",
                        negative_type=neg_type,
                    )
                )
                stats.dpo_count += 1
                continue

            sft_records.append(
                make_sft_record(
                    user_prompt=user_prompt,
                    payload=payload,
                    image_path=image_path,
                    source="palito_dive_trajectory",
                    metadata={"trajectory": str(path), "step": entry.get("step", idx)},
                )
            )
            stats.sft_count += 1
            history.append(payload.to_dict())
        except Exception:
            stats.skipped += 1

    return sft_records, dpo_records


def _synthesize_hard_negative_point(
    cx: int,
    cy: int,
    norm_bbox: tuple[float, float, float, float] | None,
    rng: random.Random,
) -> tuple[int, int]:
    """Generate a plausible off-target coordinate outside the ground-truth bbox."""
    for _ in range(16):
        dx = rng.choice([-1, 1]) * rng.randint(60, 240)
        dy = rng.choice([-1, 1]) * rng.randint(60, 240)
        nx = clamp_norm(cx + dx)
        ny = clamp_norm(cy + dy)
        if norm_bbox is None:
            if abs(nx - cx) >= 50 or abs(ny - cy) >= 50:
                return nx, ny
        else:
            x1, y1, x2, y2 = norm_bbox
            if not (x1 <= nx <= x2 and y1 <= ny <= y2):
                return nx, ny
    return clamp_norm((cx + 300) % (NORMALIZED_MAX + 1)), clamp_norm(
        (cy + 300) % (NORMALIZED_MAX + 1)
    )


def convert_grounding_dataset(
    path: Path,
    dataset_kind: str,
    image_root: Path | None,
    bbox_format: str,
    synthesize_dpo_negatives: bool,
    rng: random.Random,
    stats: ConversionStats,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert ScreenSpot / ScreenSpot-v2 / ScreenSpot-Pro / OSWorld-G JSON/JSONL."""
    items = _load_json_or_jsonl(path)
    base_dir = path.parent
    sft_records: list[dict[str, Any]] = []
    dpo_records: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        try:
            instruction = str(
                item.get("instruction")
                or item.get("prompt")
                or item.get("query")
                or item.get("text")
                or ""
            ).strip()
            if not instruction:
                stats.skipped += 1
                continue

            # Extract image dimensions if provided.
            width: float | None = None
            height: float | None = None
            img_size = item.get("img_size") or item.get("image_size")
            if isinstance(img_size, (list, tuple)) and len(img_size) >= 2:
                width, height = float(img_size[0]), float(img_size[1])
            elif item.get("width") and item.get("height"):
                width, height = float(item["width"]), float(item["height"])

            norm_bbox: tuple[float, float, float, float] | None = None
            bbox = item.get("bbox") or item.get("box_coordinates") or item.get("box")
            point = item.get("point") or item.get("click_point")

            if isinstance(bbox, list) and len(bbox) == 4:
                cx, cy, norm_bbox = bbox_to_center_norm(
                    bbox, width=width, height=height, bbox_format=bbox_format
                )
            elif isinstance(point, (list, tuple)) and len(point) >= 2:
                cx, cy = normalize_point(float(point[0]), float(point[1]), width, height)
            elif item.get("x") is not None and item.get("y") is not None:
                cx, cy = normalize_point(
                    float(item["x"]), float(item["y"]), width, height
                )
            else:
                stats.skipped += 1
                continue

            action = normalize_action(
                item.get("action") or item.get("action_type"), default="click"
            )
            data_type = str(item.get("data_type") or item.get("box_type") or "element")
            thought = f"Locate the target UI {data_type} matching the instruction."
            payload = ActionPayload(
                thought=thought,
                target_desc=instruction,
                action=action,
                x=cx,
                y=cy,
            )

            image_path = _resolve_image_path(
                item.get("img_filename")
                or item.get("image_path")
                or item.get("image")
                or item.get("screenshot"),
                base_dir=base_dir,
                image_root=image_root,
            )
            user_prompt = make_user_prompt(
                instruction=instruction,
                screen_width=int(width) if width else None,
                screen_height=int(height) if height else None,
            )

            sft_records.append(
                make_sft_record(
                    user_prompt=user_prompt,
                    payload=payload,
                    image_path=image_path,
                    source=dataset_kind,
                    metadata={"file": str(path), "index": idx, "data_type": data_type},
                )
            )
            stats.sft_count += 1
            if dataset_kind == "screenspot":
                stats.screenspot_count += 1
            else:
                stats.osworld_g_count += 1

            if synthesize_dpo_negatives:
                rx, ry = _synthesize_hard_negative_point(cx, cy, norm_bbox, rng)
                rejected = ActionPayload(
                    thought=thought,
                    target_desc=instruction,
                    action=action,
                    x=rx,
                    y=ry,
                )
                dpo_records.append(
                    make_dpo_record(
                        user_prompt=user_prompt,
                        chosen=payload,
                        rejected=rejected,
                        image_path=image_path,
                        source=dataset_kind,
                        negative_type="off_target_bbox",
                    )
                )
                stats.dpo_count += 1
                stats.synthetic_negatives += 1
        except Exception:
            stats.skipped += 1

    return sft_records, dpo_records


def _expand_paths(inputs: Iterable[str], default_glob: str) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.rglob(default_glob)))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"input path does not exist: {raw}")
    return paths


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_calibration_text(path: Path, sft_records: list[dict[str, Any]], max_samples: int) -> None:
    """Write GUI prompt + decomposed JSON completion pairs for `palito convert --calibration-text`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in sft_records[:max_samples]:
            msgs = rec.get("messages", [])
            if len(msgs) >= 3:
                fh.write(f"{msgs[0]['content']}\n{msgs[1]['content']}\n{msgs[2]['content']}\n\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert palito-dive --record trajectory.jsonl files and ScreenSpot / "
            "OSWorld-G datasets into decomposed 0..=1000 SFT and DPO/GRPO JSONL."
        )
    )
    parser.add_argument(
        "--trajectories",
        nargs="*",
        default=[],
        help="Path(s) to trajectory.jsonl files or directories containing them.",
    )
    parser.add_argument(
        "--screenspot",
        nargs="*",
        default=[],
        help="Path(s) to ScreenSpot / ScreenSpot-v2 / ScreenSpot-Pro JSON/JSONL files or dirs.",
    )
    parser.add_argument(
        "--osworld-g",
        nargs="*",
        default=[],
        help="Path(s) to OSWorld-G JSON/JSONL files or dirs.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional root directory for resolving relative screenshot paths.",
    )
    parser.add_argument(
        "--bbox-format",
        choices=("auto", "xyxy", "xywh"),
        default="auto",
        help="Bounding box format for ScreenSpot/OSWorld-G datasets (default: auto).",
    )
    parser.add_argument(
        "--sft-out",
        type=Path,
        required=True,
        help="Destination JSONL path for SFT training examples.",
    )
    parser.add_argument(
        "--dpo-out",
        type=Path,
        default=None,
        help="Destination JSONL path for DPO/GRPO hard-negative preference pairs.",
    )
    parser.add_argument(
        "--calibration-out",
        type=Path,
        default=None,
        help="Optional plain-text GUI calibration file for `palito convert --calibration-text`.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=512,
        help="Maximum SFT samples to emit into --calibration-out (default: 512).",
    )
    parser.add_argument(
        "--synthesize-dpo-negatives",
        action="store_true",
        help="Also synthesize off-target DPO hard negatives from ScreenSpot/OSWorld-G bboxes.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle output records deterministically using --seed.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    stats = ConversionStats()
    all_sft: list[dict[str, Any]] = []
    all_dpo: list[dict[str, Any]] = []

    for traj_path in _expand_paths(args.trajectories, "trajectory.jsonl"):
        sft, dpo = convert_trajectory_jsonl(traj_path, args.image_root, stats)
        all_sft.extend(sft)
        all_dpo.extend(dpo)

    for ss_path in _expand_paths(args.screenspot, "*.json*"):
        sft, dpo = convert_grounding_dataset(
            ss_path,
            dataset_kind="screenspot",
            image_root=args.image_root,
            bbox_format=args.bbox_format,
            synthesize_dpo_negatives=args.synthesize_dpo_negatives,
            rng=rng,
            stats=stats,
        )
        all_sft.extend(sft)
        all_dpo.extend(dpo)

    for osw_path in _expand_paths(args.osworld_g, "*.json*"):
        sft, dpo = convert_grounding_dataset(
            osw_path,
            dataset_kind="osworld_g",
            image_root=args.image_root,
            bbox_format=args.bbox_format,
            synthesize_dpo_negatives=args.synthesize_dpo_negatives,
            rng=rng,
            stats=stats,
        )
        all_sft.extend(sft)
        all_dpo.extend(dpo)

    if args.shuffle:
        rng.shuffle(all_sft)
        rng.shuffle(all_dpo)

    write_jsonl(args.sft_out, all_sft)
    if args.dpo_out is not None:
        write_jsonl(args.dpo_out, all_dpo)
    if args.calibration_out is not None:
        write_calibration_text(args.calibration_out, all_sft, args.calibration_samples)

    print(
        json.dumps(
            {
                "sft_out": str(args.sft_out),
                "dpo_out": str(args.dpo_out) if args.dpo_out else None,
                "calibration_out": str(args.calibration_out) if args.calibration_out else None,
                "stats": dataclasses.asdict(stats),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
