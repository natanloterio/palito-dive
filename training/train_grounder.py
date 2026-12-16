#!/usr/bin/env python3
"""PyTorch + TRL training harness for Palito Dive 2B-4B GUI Grounders.

Supports:
  - Base VLMs: Qwen2.5-VL-3B-Instruct, Qwen3-VL-2B-Instruct, Qwen3-VL-4B-Instruct
  - Stages:
      * `sft`: Supervised Fine-Tuning / distillation on decomposed
        `{ "thought", "target_desc", "action", "x", "y" }` (0..=1000) JSONL.
      * `dpo`: Direct Preference Optimization on Kill Switch aborts & user
        mouse-override hard negatives.
  - Tuning modes: `lora` (PEFT LoRA on language decoder) or `full`.
  - Quantization-Aware Training (`--qat`):
      * Applies symmetric per-group Straight-Through Estimator (STE) fake
        quantization (2, 3, or 4 bits) to the **language decoder** linear layers
        to prepare weights for Palito PLT1 (HYB 2-3 bpw) / PLT2 (NVFP4).
      * Explicitly keeps the Vision Transformer (`visual` / `vision_tower` /
        `merger`) in BF16/FP16 so fine-grained UI element localization is never
        degraded by low-bit vision quantization.
  - Multi-GPU & Cloud Ready:
      * Compatible with `torchrun`, `accelerate launch`, DeepSpeed ZeRO-2/3,
        GCP Vertex AI (`AIP_MODEL_DIR`, `AIP_CHECKPOINT_DIR`), and Azure AI
        Foundry / Azure ML (`AZUREML_MODEL_DIR`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VISION_MODULE_PREFIXES = (
    "visual",
    "model.visual",
    "vision_tower",
    "model.vision_tower",
    "vision_model",
    "model.vision_model",
    "multi_modal_projector",
    "mm_projector",
)

DECODER_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def is_vision_module_name(name: str) -> bool:
    """Return True if a module path belongs to the ViT / vision projector."""
    lower = name.lower()
    return any(
        lower == prefix
        or lower.startswith(f"{prefix}.")
        or f".{prefix}." in lower
        or lower.endswith(f".{prefix}")
        for prefix in VISION_MODULE_PREFIXES
    )


def ste_group_fake_quantize(
    weight: torch.Tensor, bits: int = 3, group_size: int = 128
) -> torch.Tensor:
    """Symmetric per-group STE fake quantization for PLT1/PLT2-ready decoder QAT."""
    if bits not in (2, 3, 4):
        raise ValueError(f"QAT bits must be 2, 3, or 4, got {bits}")

    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.float()

    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax if bits > 2 else -(1 << (bits - 1))

    in_features = w.shape[-1]
    pad = (group_size - (in_features % group_size)) % group_size
    if pad:
        w_padded = F.pad(w, (0, pad))
    else:
        w_padded = w

    grouped = w_padded.reshape(-1, group_size)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / float(max(1, qmax))
    quantized = torch.clamp(torch.round(grouped / scale), qmin, qmax) * scale

    if pad:
        dequant = quantized.reshape(*orig_shape[:-1], in_features + pad)[..., :in_features]
    else:
        dequant = quantized.reshape(orig_shape)

    dequant = dequant.to(orig_dtype)
    # Straight-Through Estimator: forward uses fake-quantized weights, backward passes gradients.
    return weight + (dequant - weight).detach()


class QatFakeQuantLinear(nn.Module):
    """Wraps a decoder `nn.Linear` with STE fake quantization during QAT."""

    def __init__(self, linear: nn.Linear, bits: int = 3, group_size: int = 128) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = ste_group_fake_quantize(self.linear.weight, self.bits, self.group_size)
        return F.linear(x, w_q, self.linear.bias)


def attach_decoder_qat_wrappers(
    model: nn.Module,
    bits: int,
    group_size: int,
    include_lm_head: bool = False,
) -> int:
    """Wrap language-decoder `nn.Linear` modules with STE fake quantization,
    strictly skipping Vision Transformer / projector modules (kept in BF16/FP16).
    """
    wrapped = 0
    targets: list[tuple[nn.Module, str, nn.Linear]] = []

    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if is_vision_module_name(full_name):
            continue
        if not include_lm_head and (
            full_name == "lm_head" or full_name.endswith(".lm_head")
        ):
            continue
        if "." in full_name:
            parent_name, child_name = full_name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent, child_name = model, full_name
        targets.append((parent, child_name, module))

    for parent, child_name, linear in targets:
        setattr(parent, child_name, QatFakeQuantLinear(linear, bits=bits, group_size=group_size))
        wrapped += 1
    return wrapped


def strip_decoder_qat_wrappers(model: nn.Module) -> int:
    """Unwrap `QatFakeQuantLinear` back to plain `nn.Linear` before saving safetensors."""
    unwrapped = 0
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, module in model.named_modules():
        if isinstance(module, QatFakeQuantLinear):
            if "." in full_name:
                parent_name, child_name = full_name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent, child_name = model, full_name
            targets.append((parent, child_name, module.linear))
    for parent, child_name, linear in targets:
        setattr(parent, child_name, linear)
        unwrapped += 1
    return unwrapped


def freeze_vision_tower_bf16(model: nn.Module, dtype: torch.dtype) -> int:
    """Keep the Vision Transformer frozen in BF16/FP16 during decoder SFT/QAT."""
    frozen_params = 0
    for name, param in model.named_parameters():
        if is_vision_module_name(name):
            param.requires_grad = False
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(dtype)
            frozen_params += 1
    return frozen_params


def resolve_default_output_dir(cli_output: str | None) -> Path:
    if cli_output:
        return Path(cli_output)
    for env_var in ("AIP_MODEL_DIR", "AZUREML_MODEL_DIR", "AIP_CHECKPOINT_DIR"):
        val = os.environ.get(env_var)
        if val:
            return Path(val)
    return Path("outputs/grounder")


def load_vlm_and_processor(
    model_id: str,
    dtype: torch.dtype,
    attn_implementation: str | None,
) -> tuple[Any, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    return model, processor


def load_jsonl_dataset(path: Path) -> Any:
    from datasets import load_dataset

    return load_dataset("json", data_files=str(path), split="train")


def maybe_apply_lora(model: nn.Module, args: argparse.Namespace) -> nn.Module:
    if args.tuning_mode != "lora":
        return model

    from peft import LoraConfig, get_peft_model

    # Exclude all vision tower / projector modules so LoRA only adapts the decoder.
    exclude_modules = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and is_vision_module_name(name)
    ]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=DECODER_LORA_TARGETS,
        exclude_modules=exclude_modules or None,
    )
    return get_peft_model(model, lora_cfg)


def build_training_kwargs(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    use_bf16 = args.precision == "bf16"
    use_fp16 = args.precision == "fp16"
    report_to = ["tensorboard"] if os.environ.get("AIP_TENSORBOARD_LOG_DIR") else ["none"]
    logging_dir = os.environ.get("AIP_TENSORBOARD_LOG_DIR", str(output_dir / "logs"))

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": "cosine",
        "weight_decay": args.weight_decay,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": report_to,
        "logging_dir": logging_dir,
        "remove_unused_columns": False,
    }
    if args.deepspeed:
        kwargs["deepspeed"] = args.deepspeed
    return kwargs


def run_sft(
    model: nn.Module,
    processor: Any,
    dataset: Any,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    from trl import SFTConfig, SFTTrainer

    train_kwargs = build_training_kwargs(args, output_dir)
    train_kwargs["max_length"] = args.max_seq_len
    sft_config = SFTConfig(**train_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=processor,
    )
    trainer.train()
    save_trained_model(trainer.model, processor, args, output_dir)


def run_dpo(
    model: nn.Module,
    processor: Any,
    dataset: Any,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    from trl import DPOConfig, DPOTrainer

    train_kwargs = build_training_kwargs(args, output_dir)
    train_kwargs["beta"] = args.dpo_beta
    train_kwargs["max_length"] = args.max_seq_len
    dpo_config = DPOConfig(**train_kwargs)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=processor,
    )
    trainer.train()
    save_trained_model(trainer.model, processor, args, output_dir)


def save_trained_model(
    model: nn.Module,
    processor: Any,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.qat:
        strip_decoder_qat_wrappers(model)

    if args.tuning_mode == "lora" and args.merge_and_save:
        merged_dir = output_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
    else:
        model.save_pretrained(str(output_dir), safe_serialization=True)
        processor.save_pretrained(str(output_dir))

    manifest = {
        "base_model": args.model_id,
        "stage": args.stage,
        "tuning_mode": args.tuning_mode,
        "precision": args.precision,
        "qat": args.qat,
        "qat_bits": args.qat_bits if args.qat else None,
        "qat_group_size": args.qat_group_size if args.qat else None,
        "vision_tower_precision": args.precision,
        "merged": bool(args.tuning_mode == "lora" and args.merge_and_save),
    }
    (output_dir / "palito_training_meta.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a Qwen2.5-VL / Qwen3-VL 2B-4B GUI Grounder with SFT or DPO "
            "and optional decoder-only QAT (keeping ViT in BF16/FP16)."
        )
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="HuggingFace model ID or local checkpoint (Qwen2.5-VL / Qwen3-VL 2B-4B).",
    )
    parser.add_argument(
        "--stage",
        choices=("sft", "dpo"),
        default="sft",
        help="Training stage: sft (distillation) or dpo (Kill Switch / override negatives).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Input JSONL produced by training/dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to AIP_MODEL_DIR / AZUREML_MODEL_DIR / outputs/grounder).",
    )
    parser.add_argument(
        "--tuning-mode",
        choices=("lora", "full"),
        default="lora",
        help="Parameter-efficient LoRA or full decoder fine-tuning (default: lora).",
    )
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--merge-and-save",
        action="store_true",
        help="Merge LoRA adapters into base weights and save to <output-dir>/merged.",
    )
    parser.add_argument(
        "--qat",
        action="store_true",
        help="Enable decoder-only STE fake quantization (ViT stays BF16/FP16).",
    )
    parser.add_argument(
        "--qat-bits",
        type=int,
        choices=(2, 3, 4),
        default=3,
        help="Target decoder QAT bit-width for PLT1 (2-3) or PLT2 (4) (default: 3).",
    )
    parser.add_argument(
        "--qat-group-size",
        type=int,
        default=128,
        help="Per-group quantization block size for decoder QAT (default: 128).",
    )
    parser.add_argument(
        "--unfreeze-vision",
        action="store_true",
        help="Allow Vision Transformer weights to update (still kept in BF16/FP16, never QAT).",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16"),
        default="bf16",
        help="Compute and ViT storage precision (default: bf16).",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="sdpa",
        help="Attention backend (e.g. flash_attention_2, sdpa).",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--deepspeed", type=str, default=None, help="Path to DeepSpeed JSON config.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = resolve_default_output_dir(args.output_dir)
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    model, processor = load_vlm_and_processor(
        model_id=args.model_id,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
    )

    if not args.unfreeze_vision:
        frozen = freeze_vision_tower_bf16(model, dtype)
        print(f"[palito-train] Frozen {frozen} vision-tower tensors in {args.precision}.")

    model = maybe_apply_lora(model, args)

    if args.qat:
        wrapped = attach_decoder_qat_wrappers(
            model, bits=args.qat_bits, group_size=args.qat_group_size
        )
        print(
            f"[palito-train] Attached {args.qat_bits}-bit (g={args.qat_group_size}) "
            f"STE QAT wrappers to {wrapped} language-decoder linear layers "
            f"(ViT preserved in {args.precision})."
        )

    dataset = load_jsonl_dataset(args.dataset)
    if args.stage == "sft":
        run_sft(model, processor, dataset, args, output_dir)
    else:
        run_dpo(model, processor, dataset, args, output_dir)

    print(f"[palito-train] Finished {args.stage.upper()} training -> {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
