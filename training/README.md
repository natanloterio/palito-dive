# Palito Dive — 2B–4B GUI Grounder Distillation, QAT & PLT1 Export

This directory contains the cloud training and quantization harness for distilling a compact **2B–4B Vision-Language GUI Grounder** (Qwen2.5-VL-3B, Qwen3-VL-2B, or Qwen3-VL-4B) and exporting it to a SHA-256-pinned `.palito` (`PLT1` HYB 2–3 bpw or `PLT2` NVFP4) artifact for `palito-dive`.

## Decomposed Action Schema

Every SFT and DPO/GRPO sample emits the exact `palito_dive::agent::ActionSchema` JSON payload with resolution- and HiDPI-independent `0..=1000` coordinates:

```json
{"thought":"Locate the Save button in the toolbar.","target_desc":"Save icon","action":"click","x":142,"y":88}
```

## 1. Prepare Datasets (`dataset.py`)

Convert `palito-dive --record` `trajectory.jsonl` files (automatically mining Kill Switch aborts and user mouse overrides as DPO/GRPO hard negatives) together with ScreenSpot and OSWorld-G JSON datasets:

```bash
python3 training/dataset.py \
  --trajectories ./recordings/ \
  --screenspot ./raw_data/screenspot_desktop_v2.json \
  --osworld-g ./raw_data/osworld_g.json \
  --image-root ./raw_data/images \
  --sft-out data/grounder_sft.jsonl \
  --dpo-out data/grounder_dpo.jsonl \
  --calibration-out data/gui_calib.txt \
  --synthesize-dpo-negatives \
  --shuffle
```

## 2. Train on GCP Vertex AI

### Multi-GPU SFT + Decoder-Only QAT (ViT stays BF16)

```bash
# Stage datasets to GCS
gcloud storage cp data/grounder_sft.jsonl data/grounder_dpo.jsonl data/gui_calib.txt \
  gs://${GCP_BUCKET}/palito-dive/data/

# Submit Vertex AI Custom Job (4x A100 80GB or 4x L4)
gcloud ai custom-jobs create \
  --region="${GCP_REGION:-us-central1}" \
  --display-name="palito-grounder-4b-sft-qat" \
  --worker-pool-spec="machine-type=a2-highgpu-4g,accelerator-type=NVIDIA_TESLA_A100,accelerator-count=4,replica-count=1,container-image-uri=us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest" \
  --args="torchrun,--nproc_per_node=4,training/train_grounder.py,--model-id,Qwen/Qwen3-VL-4B-Instruct,--stage,sft,--dataset,/gcs/${GCP_BUCKET}/palito-dive/data/grounder_sft.jsonl,--tuning-mode,lora,--qat,--qat-bits,3,--qat-group-size,128,--precision,bf16,--gradient-checkpointing,--merge-and-save"
```

> `train_grounder.py` automatically writes checkpoints to `AIP_MODEL_DIR` on Vertex AI when `--output-dir` is omitted.

### Stage 2: DPO on Kill Switch & Mouse-Override Hard Negatives

```bash
torchrun --nproc_per_node=4 training/train_grounder.py \
  --model-id "${AIP_MODEL_DIR}/merged" \
  --stage dpo \
  --dataset "/gcs/${GCP_BUCKET}/palito-dive/data/grounder_dpo.jsonl" \
  --tuning-mode lora \
  --qat --qat-bits 3 \
  --dpo-beta 0.1 \
  --lr 5e-6 \
  --merge-and-save \
  --output-dir outputs/grounder-4b-dpo
```

## 3. Train on Azure AI Foundry (Azure ML)

```bash
# Upload prepared datasets to Azure Blob Storage (ambient Azure CLI login)
az storage blob upload-batch \
  --auth-mode login \
  --account-name "${AZ_STORAGE_ACCOUNT}" \
  --destination "${AZ_CONTAINER}" \
  --destination-path palito-dive/data \
  --source data/

# Launch multi-GPU training job on NC48ads_A100_v4 / ND96isr_H100_v5
az ml job create --file - <<EOF
\$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
display_name: palito-grounder-4b-sft-qat
compute: azureml:gpu-a100-cluster
environment: azureml:AzureML-ACPT-pytorch-2.4-cuda12.4@latest
code: .
distribution:
  type: pytorch
  process_count_per_instance: 4
inputs:
  sft_data:
    type: uri_file
    path: azureml://datastores/workspaceblobstore/paths/palito-dive/data/grounder_sft.jsonl
command: >-
  python3 training/train_grounder.py
  --model-id Qwen/Qwen3-VL-4B-Instruct
  --stage sft
  --dataset \${{inputs.sft_data}}
  --tuning-mode lora
  --qat --qat-bits 3 --qat-group-size 128
  --precision bf16
  --gradient-checkpointing
  --merge-and-save
EOF
```

> `train_grounder.py` automatically falls back to `AZUREML_MODEL_DIR` when `--output-dir` is omitted.

## 4. Export to `.palito` (PLT1/PLT2) with GUI Hessian Calibration

Convert the merged checkpoint (or an existing BF16/F16 GGUF) into a single-file `.palito` bundle using GUI-trajectory Hessian calibration and print the SHA-256-pinned `palito.toml` entry:

```bash
chmod +x training/export_plt1.sh

# Export + compute SHA-256 + upload to GCS (ambient GCP credentials)
./training/export_plt1.sh \
  --hf-dir outputs/grounder-4b-dpo/merged \
  --llama-cpp-dir /opt/llama.cpp \
  --output outputs/grounder-4b-plt1-3bpw.palito \
  --calibration-text data/gui_calib.txt \
  --bits 3 --codec hyb \
  --gcs-uri "gcs://${GCP_BUCKET}/palito/grounder-4b-plt1-3bpw.palito" \
  --upload
```

For Azure AI Foundry / Blob Storage, pass `--az-uri "az://${AZ_STORAGE_ACCOUNT}/${AZ_CONTAINER}/palito/grounder-4b-plt1-3bpw.palito" --upload`.

Validate the resulting `palito.toml` locally before running `palito-dive`:

```bash
palito check --dry-run --manifest palito.toml
```
