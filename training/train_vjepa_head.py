#!/usr/bin/env python3
"""Train a lightweight V-JEPA 2 Decision Head (~0.33M–2M params) for `palito-dive`.

Extracts frozen 16x16 spatial patch embeddings from `facebook/vjepa2-vitl-fpc64-256`
(in `bfloat16` on CUDA), trains `VJepa2DecisionHead` with scaled dot-product spatial
attention and soft-argmax `(u, v)` SmoothL1 regression using AdamW + cosine LR schedule,
and exports the weights to `vjepa2_decision_head.safetensors` for `palito-dive`'s
`JepaDecisionGrounder`.

Supports:
  - `palito-dive --record` `trajectory.jsonl` files (automatically skipping aborted /
    kill-switch steps and adopting user mouse-override corrections when present).
  - ScreenSpot / OS-Atlas JSONL datasets with `{image_path, target_desc, x, y}` in
    `[0, 1000]` (as well as `bbox` / `point` / `instruction` aliases).
  - `--smoke-test` mode with synthetic patch-grid tensors so the full training and
    safetensors export pipeline can be verified without downloading models or datasets.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DEFAULT_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_OUTPUT_PATH = Path("vjepa2_decision_head.safetensors")

GRID_H = 16
GRID_W = 16
IMAGE_SIZE = 256
NUM_FRAMES = 2  # V-JEPA 2 uses tubelet_size=2; 2 frames -> 1 temporal tubelet of 16x16 patches.
PATCH_DIM = 1024
QUERY_DIM = 256
HIDDEN_DIM = 256
NORMALIZED_MAX = 1000.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclasses.dataclass(frozen=True)
class GroundingSample:
    """Single `(image, target_desc, u, v)` grounding sample with `(u, v)` in `[0, 1]`."""

    image_path: Path
    target_desc: str
    u: float
    v: float


def _fnv1a_64(data: bytes) -> int:
    """Deterministic 64-bit FNV-1a hash (easily mirrored in Rust `JepaEncoder`)."""
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def encode_query_features(target_desc: str, dim: int = QUERY_DIM) -> torch.Tensor:
    """Encode a target description into a deterministic L2-normalized `dim`-d vector.

    Uses signed feature hashing over lowercase word tokens and character 3-grams so
    the query representation requires zero external tokenizer/text-encoder weights and
    can be reproduced identically inside `palito-dive`'s Rust `JepaEncoder`.
    """
    vec = torch.zeros(dim, dtype=torch.float32)
    text = " ".join(target_desc.strip().lower().split())
    if not text or dim <= 0:
        return vec

    features: list[str] = []
    words = text.split(" ")
    for word in words:
        if word:
            features.append(f"w:{word}")
    padded = f" {text} "
    if len(padded) >= 3:
        for i in range(len(padded) - 2):
            features.append(f"c:{padded[i : i + 3]}")

    for feat in features:
        digest = _fnv1a_64(feat.encode("utf-8"))
        bucket = digest % dim
        sign = 1.0 if ((digest >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = torch.linalg.vector_norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return vec


class VJepa2DecisionHead(nn.Module):
    """Non-autoregressive spatial attention decision head over a 16x16 V-JEPA 2 patch grid.

    Projects patch embeddings (`1024 -> 256`) and query embeddings (`256 -> 256`),
    computes scaled dot-product attention across all `grid_h * grid_w` patches, and
    regresses normalized `(u, v)` coordinates in `[0, 1]` via differentiable soft-argmax.
    """

    def __init__(
        self,
        patch_dim: int = PATCH_DIM,
        query_dim: int = QUERY_DIM,
        hidden_dim: int = HIDDEN_DIM,
        grid_h: int = GRID_H,
        grid_w: int = GRID_W,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.query_dim = query_dim
        self.hidden_dim = hidden_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.inv_scale = 1.0 / math.sqrt(float(hidden_dim))

        self.patch_proj = nn.Linear(patch_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)

        # Row-major patch center coordinates matching `palito_dive::jepa::JepaDecisionHead`.
        xs = (torch.arange(grid_w, dtype=torch.float32) + 0.5) / float(grid_w)
        ys = (torch.arange(grid_h, dtype=torch.float32) + 0.5) / float(grid_h)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_u", grid_x.reshape(-1), persistent=False)
        self.register_buffer("grid_v", grid_y.reshape(-1), persistent=False)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        query_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute soft-argmax `(u, v)` coordinates in `[0, 1]` and attention weights.

        Args:
            patch_tokens: `(B, grid_h * grid_w, patch_dim)` float tensor.
            query_vec: `(B, query_dim)` float tensor.

        Returns:
            coords: `(B, 2)` predicted `(u, v)` in `[0, 1]`.
            attn: `(B, grid_h * grid_w)` spatial attention distribution.
        """
        expected_patches = self.grid_h * self.grid_w
        if patch_tokens.ndim != 3 or patch_tokens.shape[1] != expected_patches:
            raise ValueError(
                f"Expected patch_tokens shape (B, {expected_patches}, {self.patch_dim}), "
                f"got {tuple(patch_tokens.shape)}"
            )

        keys = self.patch_proj(patch_tokens)  # (B, N, D)
        query = self.query_proj(query_vec)  # (B, D)
        logits = torch.einsum("bnd,bd->bn", keys, query) * self.inv_scale
        attn = F.softmax(logits, dim=-1)

        u = torch.sum(attn * self.grid_u, dim=-1)
        v = torch.sum(attn * self.grid_v, dim=-1)
        coords = torch.stack((u, v), dim=-1)
        return coords, attn

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        """Return the exact `head.*` CPU float32 tensors expected by `palito-dive`."""
        return {
            "head.patch_proj.weight": self.patch_proj.weight.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous(),
            "head.patch_proj.bias": self.patch_proj.bias.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous(),
            "head.query_proj.weight": self.query_proj.weight.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous(),
            "head.query_proj.bias": self.query_proj.bias.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous(),
        }


def _resolve_image_path(
    raw_image: Any,
    base_dir: Path,
    image_root: Path | None,
) -> Path | None:
    if not isinstance(raw_image, str) or not raw_image.strip():
        return None
    p = Path(raw_image.strip())
    if p.is_absolute():
        return p
    if image_root is not None:
        return (image_root / p).resolve()
    return (base_dir / p).resolve()


def _normalize_coord_01(
    x: float,
    y: float,
    width: float | None = None,
    height: float | None = None,
) -> tuple[float, float]:
    """Normalize `(x, y)` from `[0, 1000]`, `[0, 1]`, or pixels into `[0.0, 1.0]`."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"non-finite coordinates: ({x}, {y})")

    if width and height and width > 1.0 and height > 1.0:
        if x > NORMALIZED_MAX or y > NORMALIZED_MAX:
            u, v = x / width, y / height
        elif 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and (0.0 < x < 1.0 or 0.0 < y < 1.0):
            u, v = x, y
        else:
            u, v = x / NORMALIZED_MAX, y / NORMALIZED_MAX
    elif 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and (0.0 < x < 1.0 or 0.0 < y < 1.0):
        u, v = x, y
    else:
        u, v = x / NORMALIZED_MAX, y / NORMALIZED_MAX

    return max(0.0, min(1.0, float(u))), max(0.0, min(1.0, float(v)))


def _extract_xy_from_entry(
    entry: dict[str, Any],
    width: float | None,
    height: float | None,
) -> tuple[float, float] | None:
    if entry.get("x") is not None and entry.get("y") is not None:
        return _normalize_coord_01(float(entry["x"]), float(entry["y"]), width, height)

    payload = entry.get("action_payload")
    if isinstance(payload, dict) and payload.get("x") is not None and payload.get("y") is not None:
        return _normalize_coord_01(float(payload["x"]), float(payload["y"]), width, height)

    point = entry.get("point") or entry.get("click_point")
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        return _normalize_coord_01(float(point[0]), float(point[1]), width, height)

    bbox = entry.get("bbox") or entry.get("box_coordinates") or entry.get("box")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        a, b, c, d = (float(v) for v in bbox)
        if c <= a or d <= b:
            x1, y1, x2, y2 = a, b, a + c, b + d
        else:
            x1, y1, x2, y2 = a, b, c, d
        u1, v1 = _normalize_coord_01(x1, y1, width, height)
        u2, v2 = _normalize_coord_01(x2, y2, width, height)
        return 0.5 * (u1 + u2), 0.5 * (v1 + v2)

    return None


def _iter_jsonl_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Data path does not exist: {p}")
    return files


def load_grounding_samples(
    data_paths: Iterable[Path],
    image_root: Path | None = None,
    max_samples: int | None = None,
) -> list[GroundingSample]:
    """Load grounding samples from `palito-dive --record` or ScreenSpot/OS-Atlas JSONL."""
    samples: list[GroundingSample] = []
    skipped = 0

    for jsonl_path in _iter_jsonl_files(data_paths):
        base_dir = jsonl_path.parent
        raw = jsonl_path.read_text(encoding="utf-8")
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    skipped += 1
                    continue

                # Skip kill-switch / aborted / rejected trajectory steps unless a user
                # override provides the corrected target.
                event = str(entry.get("event") or "").strip().lower()
                stop_reason = str(entry.get("stop_reason") or "").strip().lower()
                is_abort = bool(
                    entry.get("kill_switch")
                    or entry.get("aborted")
                    or entry.get("rejected") is True
                    or event in ("kill_switch", "kill_switch_abort", "cancelled", "abort")
                    or stop_reason == "cancelled"
                )
                override_obj = (
                    entry.get("user_override")
                    or entry.get("correction")
                    or entry.get("chosen")
                )
                source_entry = override_obj if isinstance(override_obj, dict) else entry
                if is_abort and not isinstance(override_obj, dict):
                    skipped += 1
                    continue

                width = entry.get("screen_width") or entry.get("width")
                height = entry.get("screen_height") or entry.get("height")
                img_size = entry.get("img_size") or entry.get("image_size")
                if (width is None or height is None) and isinstance(img_size, (list, tuple)) and len(img_size) >= 2:
                    width, height = img_size[0], img_size[1]
                w_f = float(width) if width else None
                h_f = float(height) if height else None

                uv = _extract_xy_from_entry(source_entry, w_f, h_f)
                if uv is None:
                    skipped += 1
                    continue

                payload = source_entry.get("action_payload")
                payload_target = payload.get("target_desc") if isinstance(payload, dict) else None
                target_desc = str(
                    source_entry.get("target_desc")
                    or payload_target
                    or entry.get("target_desc")
                    or entry.get("instruction")
                    or entry.get("prompt")
                    or entry.get("query")
                    or entry.get("text")
                    or source_entry.get("thought")
                    or ""
                ).strip()
                if not target_desc:
                    skipped += 1
                    continue

                img_path = _resolve_image_path(
                    entry.get("image_path")
                    or entry.get("image")
                    or entry.get("frame_path")
                    or entry.get("screenshot")
                    or entry.get("img_filename"),
                    base_dir=base_dir,
                    image_root=image_root,
                )
                if img_path is None or not img_path.is_file():
                    skipped += 1
                    continue

                samples.append(
                    GroundingSample(
                        image_path=img_path,
                        target_desc=target_desc,
                        u=uv[0],
                        v=uv[1],
                    )
                )
                if max_samples is not None and len(samples) >= max_samples:
                    return samples
            except Exception:
                skipped += 1

    if skipped:
        print(f"[vjepa-head] Loaded {len(samples)} samples (skipped {skipped} invalid/aborted rows).")
    else:
        print(f"[vjepa-head] Loaded {len(samples)} samples.")
    return samples


def _preprocess_image_to_video_tensor(
    image_path: Path,
    image_size: int = IMAGE_SIZE,
    num_frames: int = NUM_FRAMES,
) -> torch.Tensor:
    """Load an RGB screenshot and format it as a `(T, C, H, W)` normalized tensor."""
    from PIL import Image

    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
        raw_bytes = bytearray(rgb.tobytes())

    tensor = torch.frombuffer(raw_bytes, dtype=torch.uint8).reshape(image_size, image_size, 3)
    tensor = tensor.permute(2, 0, 1).to(dtype=torch.float32) / 255.0

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0).repeat(num_frames, 1, 1, 1)


class GroundingImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Dataset yielding `(video_frames, query_vec, target_uv)` for V-JEPA 2 head training."""

    def __init__(
        self,
        samples: list[GroundingSample],
        image_size: int = IMAGE_SIZE,
        num_frames: int = NUM_FRAMES,
        query_dim: int = QUERY_DIM,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.num_frames = num_frames
        self.query_dim = query_dim

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        video = _preprocess_image_to_video_tensor(
            sample.image_path,
            image_size=self.image_size,
            num_frames=self.num_frames,
        )
        query_vec = encode_query_features(sample.target_desc, dim=self.query_dim)
        target_uv = torch.tensor([sample.u, sample.v], dtype=torch.float32)
        return video, query_vec, target_uv


class SyntheticPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Synthetic patch-grid dataset for `--smoke-test` without model/dataset downloads.

    Generates `16x16` patch grids where the target patch carries a linear projection
    of the query vector plus noise, verifying end-to-end optimization and convergence.
    """

    def __init__(
        self,
        num_samples: int = 128,
        patch_dim: int = PATCH_DIM,
        query_dim: int = QUERY_DIM,
        grid_h: int = GRID_H,
        grid_w: int = GRID_W,
        seed: int = 42,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        num_patches = grid_h * grid_w

        # Fixed ground-truth linear map so the synthetic task is genuinely learnable.
        proj = torch.randn(query_dim, patch_dim, generator=gen) / math.sqrt(query_dim)
        self.patches = torch.randn(num_samples, num_patches, patch_dim, generator=gen) * 0.25
        self.queries = F.normalize(torch.randn(num_samples, query_dim, generator=gen), dim=-1)
        self.targets = torch.zeros(num_samples, 2, dtype=torch.float32)

        for i in range(num_samples):
            gx = int(torch.randint(0, grid_w, (1,), generator=gen).item())
            gy = int(torch.randint(0, grid_h, (1,), generator=gen).item())
            patch_idx = gy * grid_w + gx
            self.patches[i, patch_idx] += 3.0 * (self.queries[i] @ proj)
            self.targets[i, 0] = (gx + 0.5) / float(grid_w)
            self.targets[i, 1] = (gy + 0.5) / float(grid_h)

    def __len__(self) -> int:
        return self.patches.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.patches[index], self.queries[index], self.targets[index]


def load_frozen_vjepa2_backbone(
    model_id: str,
    device: torch.device,
) -> nn.Module:
    """Load frozen `facebook/vjepa2-vitl-fpc64-256` in `bfloat16` on `device`."""
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False
    backbone.to(device=device, dtype=torch.bfloat16)
    return backbone


@torch.no_grad()
def extract_vjepa2_patch_grid(
    backbone: nn.Module,
    videos: torch.Tensor,
    device: torch.device,
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
) -> torch.Tensor:
    """Run frozen V-JEPA 2 in `bfloat16` and return `(B, grid_h * grid_w, 1024)` FP32 patches."""
    videos_bf16 = videos.to(device=device, dtype=torch.bfloat16, non_blocking=True)
    try:
        outputs = backbone(pixel_values_videos=videos_bf16)
    except TypeError:
        # Fallback for image-only ViT models that expect `pixel_values` (B, C, H, W).
        outputs = backbone(pixel_values=videos_bf16[:, 0])

    tokens: torch.Tensor = outputs.last_hidden_state
    expected_spatial = grid_h * grid_w
    num_tokens = tokens.shape[1]

    if num_tokens == expected_spatial + 1:
        # Drop leading CLS token if present.
        tokens = tokens[:, 1:, :]
    elif num_tokens > expected_spatial and num_tokens % expected_spatial == 0:
        # Mean-pool across temporal tubelets to obtain a single 16x16 spatial grid.
        temporal_steps = num_tokens // expected_spatial
        tokens = tokens.reshape(tokens.shape[0], temporal_steps, expected_spatial, tokens.shape[-1])
        tokens = tokens.mean(dim=1)
    elif num_tokens != expected_spatial:
        raise RuntimeError(
            f"Unexpected V-JEPA 2 token count {num_tokens}; expected {expected_spatial} "
            f"(or a multiple / +1 CLS token) for a {grid_h}x{grid_w} grid."
        )

    return tokens.to(dtype=torch.float32)


def build_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to `min_lr_ratio * base_lr`."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_decision_head_safetensors(
    head: VJepa2DecisionHead,
    output_path: Path,
    model_id: str,
) -> None:
    """Export `head.patch_proj.*` and `head.query_proj.*` via `safetensors.torch.save_file`."""
    from safetensors.torch import save_file

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = head.export_state_dict()
    metadata = {
        "format": "palito-vjepa2-decision-head-v1",
        "backbone": model_id,
        "grid_h": str(head.grid_h),
        "grid_w": str(head.grid_w),
        "patch_dim": str(head.patch_dim),
        "query_dim": str(head.query_dim),
        "hidden_dim": str(head.hidden_dim),
    }
    save_file(tensors, str(output_path), metadata=metadata)


def resolve_device(requested: str, smoke_test: bool) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if smoke_test:
        return torch.device("cpu")
    raise RuntimeError(
        "CUDA is required to run V-JEPA 2 bfloat16 feature extraction. "
        "Pass --device cpu to force CPU or --smoke-test for synthetic verification."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a lightweight V-JEPA 2 DecisionHead on frozen "
            "facebook/vjepa2-vitl-fpc64-256 patch grids and export to safetensors."
        )
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"HuggingFace V-JEPA 2 model ID or local path (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "Path(s) to palito-dive --record trajectory.jsonl or ScreenSpot/OS-Atlas "
            "JSONL files (or directories containing them). Not required with --smoke-test."
        ),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional root directory for resolving relative image paths in --data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Destination safetensors path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast synthetic-tensor training & export smoke test without downloads.",
    )
    parser.add_argument(
        "--smoke-samples",
        type=int,
        default=128,
        help="Number of synthetic samples used in --smoke-test mode (default: 128).",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs (default: 10).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak AdamW learning rate (default: 1e-3).")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2).")
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
        help="Fraction of total steps used for linear LR warmup (default: 0.05).",
    )
    parser.add_argument(
        "--smooth-l1-beta",
        type=float,
        default=0.05,
        help="SmoothL1Loss beta on normalized [0, 1] coordinates (default: 0.05).",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (default: 2).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on loaded dataset samples.")
    parser.add_argument("--log-every", type=int, default=10, help="Log metrics every N steps (default: 10).")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device (default: auto -> CUDA when available).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.smoke_test and not args.data:
        raise SystemExit("error: --data is required unless --smoke-test is set.")

    set_seed(args.seed)
    device = resolve_device(args.device, smoke_test=args.smoke_test)

    backbone: nn.Module | None = None
    if args.smoke_test:
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = SyntheticPatchDataset(
            num_samples=args.smoke_samples,
            patch_dim=PATCH_DIM,
            query_dim=QUERY_DIM,
            grid_h=GRID_H,
            grid_w=GRID_W,
            seed=args.seed,
        )
        print(
            f"[vjepa-head] Running --smoke-test with {len(dataset)} synthetic "
            f"{GRID_H}x{GRID_W}x{PATCH_DIM} patch grids on {device}."
        )
    else:
        samples = load_grounding_samples(
            args.data,
            image_root=args.image_root,
            max_samples=args.max_samples,
        )
        if not samples:
            raise SystemExit("error: no valid grounding samples found in --data.")
        dataset = GroundingImageDataset(samples)
        print(f"[vjepa-head] Loading frozen {args.model_id} in bfloat16 on {device}...")
        backbone = load_frozen_vjepa2_backbone(args.model_id, device=device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    head = VJepa2DecisionHead(
        patch_dim=PATCH_DIM,
        query_dim=QUERY_DIM,
        hidden_dim=HIDDEN_DIM,
        grid_h=GRID_H,
        grid_w=GRID_W,
    ).to(device=device, dtype=torch.float32)

    trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"[vjepa-head] VJepa2DecisionHead initialized ({trainable_params:,} trainable params).")

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    scheduler = build_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )
    criterion = nn.SmoothL1Loss(beta=args.smooth_l1_beta)

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        epoch_loss = 0.0
        epoch_l1_1000 = 0.0
        num_batches = 0

        for batch_x, query_vec, target_uv in loader:
            query_vec = query_vec.to(device=device, dtype=torch.float32, non_blocking=True)
            target_uv = target_uv.to(device=device, dtype=torch.float32, non_blocking=True)

            if args.smoke_test:
                patch_tokens = batch_x.to(device=device, dtype=torch.float32, non_blocking=True)
            else:
                assert backbone is not None
                patch_tokens = extract_vjepa2_patch_grid(
                    backbone,
                    batch_x,
                    device=device,
                    grid_h=GRID_H,
                    grid_w=GRID_W,
                )

            pred_uv, _attn = head(patch_tokens, query_vec)
            loss = criterion(pred_uv, target_uv)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            num_batches += 1
            loss_val = float(loss.item())
            l1_1000 = float((pred_uv.detach() - target_uv).abs().mean().item() * NORMALIZED_MAX)
            epoch_loss += loss_val
            epoch_l1_1000 += l1_1000

            if args.log_every > 0 and global_step % args.log_every == 0:
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[vjepa-head] epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={loss_val:.5f} mae_1000={l1_1000:.1f} lr={lr_now:.2e}"
                )

        mean_loss = epoch_loss / max(1, num_batches)
        mean_l1 = epoch_l1_1000 / max(1, num_batches)
        print(
            f"[vjepa-head] Epoch {epoch}/{args.epochs} complete: "
            f"mean_loss={mean_loss:.5f} mean_mae_1000={mean_l1:.1f}"
        )

    save_decision_head_safetensors(head, args.output, model_id=args.model_id)
    print(f"[vjepa-head] Exported decision head weights -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
