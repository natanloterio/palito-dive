#!/usr/bin/env bash
# Export a fine-tuned / QAT-trained 2B-4B GUI Grounder into a self-contained
# Palito `.palito` (PLT1 HYB or PLT2 NVFP4) bundle with GUI-trajectory Hessian
# calibration and SHA-256 pinning for `palito.toml` (`gcs://` / `az://`).
#
# Usage:
#   # From an existing F16/BF16 GGUF:
#   ./training/export_plt1.sh \
#     --input-gguf outputs/grounder-4b-f16.gguf \
#     --output outputs/grounder-4b-plt1-3bpw.palito \
#     --calibration-text data/gui_calib.txt \
#     --bits 3 --codec hyb
#
#   # End-to-end from a merged HuggingFace safetensors checkpoint:
#   ./training/export_plt1.sh \
#     --hf-dir outputs/grounder/merged \
#     --llama-cpp-dir /opt/llama.cpp \
#     --output outputs/grounder-4b-plt1-3bpw.palito \
#     --calibration-text data/gui_calib.txt \
#     --gcs-uri gcs://my-bucket/palito/grounder-4b-plt1-3bpw.palito \
#     --upload

set -euo pipefail

HF_DIR=""
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
INPUT_GGUF=""
OUTPUT_PALITO=""
CALIBRATION_TEXT=""
HESSIANS_DIR=""
NO_HESSIANS=0
BITS=3
CODEC="hyb"
CHUNKS=64
CONTEXT=512
THREADS=8
OUTTYPE="bf16"
PALITO_BIN="${PALITO_BIN:-palito}"
GCS_URI=""
AZ_URI=""
UPLOAD=0
MODEL_KEY="grounder_4b"

usage() {
  cat <<'EOF'
Usage: export_plt1.sh [OPTIONS]

Inputs (provide either --input-gguf or --hf-dir):
  --input-gguf <PATH>        Source F16/BF16/Q8_0 GGUF model.
  --hf-dir <DIR>             Merged HuggingFace safetensors directory (converted via llama.cpp).
  --llama-cpp-dir <DIR>      Path to llama.cpp checkout containing convert_hf_to_gguf.py.
  --outtype <bf16|f16>       GGUF conversion precision when using --hf-dir (default: bf16).

Output & Quantization:
  --output <PATH>            Destination `.palito` bundle path (required).
  --bits <2|3>               HYB bits-per-weight preset: 3 (recommended) or 2 (default: 3).
  --codec <hyb|nvfp4>        Target codec: hyb (PLT1) or nvfp4 (PLT2 Blackwell) (default: hyb).

GUI-Trajectory Hessian Calibration:
  --calibration-text <PATH>  Plain-text GUI trajectory corpus (from dataset.py --calibration-out).
  --hessians <DIR>           Pre-computed Hessians directory (skips calibration forward pass).
  --no-hessians              Skip Hessian calibration and use damped identity H=I (not recommended).
  --chunks <N>               Calibration chunks (default: 64).
  --context <N>              Tokens per calibration chunk (default: 512).
  --threads <N>              Host CPU threads for tokenization/math (default: 8).

Manifest Pinning & Optional Cloud Upload (ambient credentials only, no secrets in URIs):
  --model-key <NAME>         Key name in palito.toml [models.<key>] (default: grounder_4b).
  --gcs-uri <gcs://...>      Target GCS URI (gcs://<bucket>/<object>) for palito.toml snippet.
  --az-uri <az://...>        Target Azure URI (az://<account>/<container>/<blob>) for palito.toml.
  --upload                   Upload `.palito` (and mmproj if created) to --gcs-uri / --az-uri.
  --palito-bin <PATH>        Path to palito CLI binary (default: palito).
  -h, --help                 Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-dir) HF_DIR="$2"; shift 2 ;;
    --llama-cpp-dir) LLAMA_CPP_DIR="$2"; shift 2 ;;
    --outtype) OUTTYPE="$2"; shift 2 ;;
    --input-gguf) INPUT_GGUF="$2"; shift 2 ;;
    --output) OUTPUT_PALITO="$2"; shift 2 ;;
    --calibration-text) CALIBRATION_TEXT="$2"; shift 2 ;;
    --hessians) HESSIANS_DIR="$2"; shift 2 ;;
    --no-hessians) NO_HESSIANS=1; shift ;;
    --bits) BITS="$2"; shift 2 ;;
    --codec) CODEC="$2"; shift 2 ;;
    --chunks) CHUNKS="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --model-key) MODEL_KEY="$2"; shift 2 ;;
    --gcs-uri) GCS_URI="$2"; shift 2 ;;
    --az-uri) AZ_URI="$2"; shift 2 ;;
    --upload) UPLOAD=1; shift ;;
    --palito-bin) PALITO_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${OUTPUT_PALITO}" ]]; then
  echo "error: --output <path.palito> is required" >&2
  exit 2
fi

if [[ -z "${INPUT_GGUF}" && -z "${HF_DIR}" ]]; then
  echo "error: provide either --input-gguf or --hf-dir" >&2
  exit 2
fi

mkdir -p "$(dirname "${OUTPUT_PALITO}")"

MMPROJ_GGUF=""
if [[ -n "${HF_DIR}" ]]; then
  if [[ -z "${LLAMA_CPP_DIR}" || ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]]; then
    echo "error: --llama-cpp-dir must point to a llama.cpp checkout containing convert_hf_to_gguf.py" >&2
    exit 2
  fi
  WORK_GGUF="${INPUT_GGUF:-${OUTPUT_PALITO%.palito}-${OUTTYPE}.gguf}"
  MMPROJ_GGUF="${OUTPUT_PALITO%.palito}-mmproj-${OUTTYPE}.gguf"

  echo "[1/4] Exporting language decoder GGUF (${OUTTYPE}) -> ${WORK_GGUF}"
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
    "${HF_DIR}" \
    --outtype "${OUTTYPE}" \
    --outfile "${WORK_GGUF}"

  echo "[2/4] Exporting Vision Transformer mmproj (${OUTTYPE}, kept unquantized) -> ${MMPROJ_GGUF}"
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
    "${HF_DIR}" \
    --mmproj \
    --outtype "${OUTTYPE}" \
    --outfile "${MMPROJ_GGUF}"

  INPUT_GGUF="${WORK_GGUF}"
fi

if [[ ! -f "${INPUT_GGUF}" ]]; then
  echo "error: input GGUF not found: ${INPUT_GGUF}" >&2
  exit 1
fi

CONVERT_CMD=(
  "${PALITO_BIN}" convert
  --input "${INPUT_GGUF}"
  --output "${OUTPUT_PALITO}"
  --bits "${BITS}"
  --codec "${CODEC}"
  --chunks "${CHUNKS}"
  --context "${CONTEXT}"
  --threads "${THREADS}"
  --force
)

if [[ -n "${HESSIANS_DIR}" ]]; then
  CONVERT_CMD+=(--hessians "${HESSIANS_DIR}")
elif [[ "${NO_HESSIANS}" -eq 1 ]]; then
  CONVERT_CMD+=(--no-hessians)
elif [[ -n "${CALIBRATION_TEXT}" ]]; then
  if [[ ! -f "${CALIBRATION_TEXT}" ]]; then
    echo "error: calibration text not found: ${CALIBRATION_TEXT}" >&2
    exit 1
  fi
  CONVERT_CMD+=(--calibration-text "${CALIBRATION_TEXT}")
fi

echo "[3/4] Running Palito PLT1/PLT2 conversion with GUI Hessian calibration:"
printf '  %q' "${CONVERT_CMD[@]}"
echo
"${CONVERT_CMD[@]}"

compute_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"
  fi
}

PALITO_SHA256="$(compute_sha256 "${OUTPUT_PALITO}")"
echo "[4/4] Computed SHA-256 for ${OUTPUT_PALITO}: ${PALITO_SHA256}"

if [[ "${UPLOAD}" -eq 1 ]]; then
  if [[ -n "${GCS_URI}" ]]; then
    GS_TARGET="${GCS_URI/gcs:\/\//gs:\/\/}"
    echo "[upload] Uploading ${OUTPUT_PALITO} -> ${GS_TARGET} (ambient GCP credentials)"
    gcloud storage cp "${OUTPUT_PALITO}" "${GS_TARGET}"
  fi
  if [[ -n "${AZ_URI}" ]]; then
    # Parse az://<account>/<container>/<blob>
    AZ_REST="${AZ_URI#az://}"
    AZ_ACCOUNT="${AZ_REST%%/*}"
    AZ_AFTER_ACCT="${AZ_REST#*/}"
    AZ_CONTAINER="${AZ_AFTER_ACCT%%/*}"
    AZ_BLOB="${AZ_AFTER_ACCT#*/}"
    echo "[upload] Uploading ${OUTPUT_PALITO} -> ${AZ_URI} (ambient Azure CLI / Managed Identity)"
    az storage blob upload \
      --auth-mode login \
      --account-name "${AZ_ACCOUNT}" \
      --container-name "${AZ_CONTAINER}" \
      --name "${AZ_BLOB}" \
      --file "${OUTPUT_PALITO}" \
      --overwrite
  fi
fi

echo
echo "=== palito.toml snippet (SHA-256 pinned, ambient credentials only) ==="
if [[ -n "${GCS_URI}" ]]; then
  cat <<EOF
[models.${MODEL_KEY}]
kind = "vlm"
source = "${GCS_URI}#sha256=${PALITO_SHA256}"
EOF
elif [[ -n "${AZ_URI}" ]]; then
  cat <<EOF
[models.${MODEL_KEY}]
kind = "vlm"
source = "${AZ_URI}#sha256=${PALITO_SHA256}"
EOF
else
  cat <<EOF
# GCP Vertex AI / GCS example:
[models.${MODEL_KEY}]
kind = "vlm"
source = "gcs://<bucket>/palito/$(basename "${OUTPUT_PALITO}")#sha256=${PALITO_SHA256}"

# Azure AI Foundry / Blob Storage example:
# [models.${MODEL_KEY}]
# kind = "vlm"
# source = "az://<account>/<container>/palito/$(basename "${OUTPUT_PALITO}")#sha256=${PALITO_SHA256}"
EOF
fi

if [[ -n "${MMPROJ_GGUF}" && -f "${MMPROJ_GGUF}" ]]; then
  MMPROJ_SHA256="$(compute_sha256 "${MMPROJ_GGUF}")"
  echo "# Vision mmproj (${OUTTYPE}): ${MMPROJ_GGUF}  sha256=${MMPROJ_SHA256}"
fi
