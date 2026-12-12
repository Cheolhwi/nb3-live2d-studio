#!/usr/bin/env bash
set -euo pipefail

# Idempotent Apple Silicon (M5 Pro 64GB optimized) installer for local Kimodo MLX.
# Creates .kimodo/ layout, Python 3.12 venv (via uv when available), installs
# mlx>=0.30 + editable kimodo-mlx, and downloads Kimodo-MLX + Llama-3 text encoder weights.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KIMODO_ROOT="${KIMODO_ROOT:-${REPO_ROOT}/.kimodo}"
VENV_DIR="${KIMODO_ROOT}/venv"
KIMODO_MLX_DIR="${KIMODO_ROOT}/kimodo-mlx"
WEIGHTS_DIR="${KIMODO_ROOT}/weights"
CACHE_DIR="${KIMODO_ROOT}/cache/embeddings"
MOTIONS_DIR="${KIMODO_ROOT}/motions"

KIMODO_REPO_URL="${KIMODO_REPO_URL:-https://github.com/NomaDamas/kimodo-mlx.git}"
KIMODO_WEIGHTS_REPO="${KIMODO_WEIGHTS_REPO:-Fendercorp/Kimodo-MLX}"
TEXT_BUNDLE_REPO="${KIMODO_TEXT_BUNDLE_REPO:-LocalAI-io/Llama-3-Kimodo-GGML}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-2}"

# Disable hf_xet by default: Xet chunked CAS streams frequently stall at ~80-90%
# ("Reconstructing (incomplete total...): 0%") over proxies/unstable links.
# Standard HTTP Range downloads resume cleanly from byte offsets.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

QUANT=""
SKIP_WEIGHTS=0

usage() {
  cat <<'EOF'
Usage: bash scripts/install_kimodo_m5.sh [OPTIONS]

Options:
  --quant 4bit|q8|bf16  Text encoder precision (default: 4bit -> Q4_K_M ~5.06GB; q8 ~8.14GB; bf16 ~15.18GB)
  --skip-weights        Set up directories, venv, and kimodo-mlx without downloading weights
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant)
      if [[ $# -lt 2 ]]; then
        echo "Error: --quant requires a value (4bit or fp16)." >&2
        exit 1
      fi
      QUANT="$2"
      shift 2
      ;;
    --quant=*)
      QUANT="${1#*=}"
      shift
      ;;
    --skip-weights)
      SKIP_WEIGHTS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# 1. Detect Apple Silicon & unified memory via sysctl
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" || "${ARCH_NAME}" != "arm64" ]]; then
  echo "Warning: Kimodo MLX is tuned for Apple Silicon (Darwin arm64); detected ${OS_NAME} ${ARCH_NAME}." >&2
fi

MEM_BYTES=0
if command -v sysctl >/dev/null 2>&1; then
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
fi
MEM_GB=$(( MEM_BYTES / 1073741824 ))

if [[ -z "${QUANT}" ]]; then
  QUANT="4bit"
fi

if [[ -n "${KIMODO_TEXT_GGUF:-}" ]]; then
  TEXT_GGUF_FILE="${KIMODO_TEXT_GGUF}"
else
  case "${QUANT}" in
    4bit|q4|q4_k_m)
      TEXT_GGUF_FILE="Llama-3-Kimodo-Q4_K_M.gguf"
      ;;
    q4_k)
      TEXT_GGUF_FILE="Llama-3-Kimodo-Q4_K.gguf"
      ;;
    q8|8bit|q8_0)
      TEXT_GGUF_FILE="Llama-3-Kimodo-Q8_0.gguf"
      ;;
    fp16|bf16)
      TEXT_GGUF_FILE="Llama-3-Kimodo-BF16.gguf"
      ;;
    *)
      echo "Error: --quant must be 4bit, q4_k, q8, or bf16 (got '${QUANT}')." >&2
      exit 1
      ;;
  esac
fi

echo "==> Kimodo MLX M5 Installer"
echo "    Repo root  : ${REPO_ROOT}"
echo "    Kimodo root: ${KIMODO_ROOT}"
echo "    RAM        : ${MEM_GB} GB (activation profile: ${QUANT})"
echo "    Motion repo: ${KIMODO_WEIGHTS_REPO}"
echo "    Text bundle: ${TEXT_BUNDLE_REPO} (tokenizer.gguf + ${TEXT_GGUF_FILE})"
echo "    Download   : HTTP Range resumable (HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}, max_workers=${HF_MAX_WORKERS})"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "    HF endpoint: ${HF_ENDPOINT}"
fi

# 2. Create idempotent .kimodo/ directory layout
mkdir -p "${KIMODO_MLX_DIR}" "${WEIGHTS_DIR}" "${CACHE_DIR}" "${MOTIONS_DIR}"

# 3. Create or reuse Python 3.12 virtualenv (.kimodo/venv)
VENV_PYTHON="${VENV_DIR}/bin/python"
HAS_UV=0
if command -v uv >/dev/null 2>&1; then
  HAS_UV=1
fi

if [[ ! -x "${VENV_PYTHON}" ]]; then
  if (( HAS_UV == 1 )); then
    echo "==> Creating virtualenv via uv (Python 3.12) at ${VENV_DIR}"
    uv venv --python 3.12 "${VENV_DIR}"
  else
    PY_BIN=""
    for cand in python3.12 python3; do
      if command -v "${cand}" >/dev/null 2>&1; then
        PY_BIN="$(command -v "${cand}")"
        break
      fi
    done
    if [[ -z "${PY_BIN}" ]]; then
      echo "Error: Neither 'uv' nor 'python3' was found in PATH." >&2
      exit 1
    fi
    echo "==> Creating virtualenv via ${PY_BIN} at ${VENV_DIR}"
    "${PY_BIN}" -m venv "${VENV_DIR}"
  fi
else
  echo "==> Reusing existing virtualenv at ${VENV_DIR}"
fi

pip_install() {
  if (( HAS_UV == 1 )); then
    uv pip install --python "${VENV_PYTHON}" "$@"
  else
    "${VENV_PYTHON}" -m pip install --upgrade "$@"
  fi
}

# 4. Install core MLX runtime dependencies
echo "==> Installing MLX runtime dependencies (mlx>=0.30, numpy, safetensors, huggingface_hub, transformers)"
pip_install "mlx>=0.30" "numpy" "safetensors" "huggingface_hub" "transformers"

# 5. Clone or update kimodo-mlx into .kimodo/kimodo-mlx
if [[ -d "${KIMODO_MLX_DIR}/.git" ]]; then
  echo "==> Updating existing kimodo-mlx checkout in ${KIMODO_MLX_DIR}"
  git -C "${KIMODO_MLX_DIR}" fetch --tags --prune
  git -C "${KIMODO_MLX_DIR}" pull --ff-only || echo "Warning: git pull --ff-only skipped (local modifications or detached HEAD)." >&2
else
  # Handle empty placeholder directory created by mkdir -p
  if [[ -d "${KIMODO_MLX_DIR}" ]] && [[ -z "$(ls -A "${KIMODO_MLX_DIR}")" ]]; then
    rmdir "${KIMODO_MLX_DIR}"
  elif [[ -d "${KIMODO_MLX_DIR}" ]]; then
    echo "Warning: ${KIMODO_MLX_DIR} exists without .git; moving aside to ${KIMODO_MLX_DIR}.bak" >&2
    rm -rf "${KIMODO_MLX_DIR}.bak"
    mv "${KIMODO_MLX_DIR}" "${KIMODO_MLX_DIR}.bak"
  fi
  echo "==> Cloning ${KIMODO_REPO_URL} into ${KIMODO_MLX_DIR}"
  git clone --depth 1 "${KIMODO_REPO_URL}" "${KIMODO_MLX_DIR}"
fi

# 6. Editable install of kimodo-mlx
if [[ -f "${KIMODO_MLX_DIR}/pyproject.toml" || -f "${KIMODO_MLX_DIR}/setup.py" ]]; then
  echo "==> Installing editable kimodo-mlx into ${VENV_DIR}"
  if ! pip_install -e "${KIMODO_MLX_DIR}"; then
    echo "Warning: Editable install with upstream pins failed; retrying --no-deps to preserve mlx>=0.30." >&2
    pip_install --no-deps -e "${KIMODO_MLX_DIR}"
  fi
else
  echo "Warning: No pyproject.toml/setup.py in ${KIMODO_MLX_DIR}; server will load via sys.path." >&2
fi

# 7. Hugging Face auth check & weight downloads
check_hf_auth() {
  if [[ -n "${HF_TOKEN:-}" ]]; then
    return 0
  fi
  if [[ -x "${VENV_DIR}/bin/hf" ]] && "${VENV_DIR}/bin/hf" auth whoami >/dev/null 2>&1; then
    return 0
  fi
  if command -v hf >/dev/null 2>&1 && hf auth whoami >/dev/null 2>&1; then
    return 0
  fi
  if [[ -x "${VENV_DIR}/bin/huggingface-cli" ]] && "${VENV_DIR}/bin/huggingface-cli" whoami >/dev/null 2>&1; then
    return 0
  fi
  if command -v huggingface-cli >/dev/null 2>&1 && huggingface-cli whoami >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

print_download_guidance() {
  cat >&2 <<EOF

[Action Required] Weight download was interrupted or rejected.
1. Resume cleanly (HTTP Range resume is enabled, HF_HUB_DISABLE_XET=1):
     bash scripts/install_kimodo_m5.sh
2. If Hugging Face direct connections stall on your network, retry via mirror or lower concurrency:
     HF_ENDPOINT=https://hf-mirror.com HF_MAX_WORKERS=1 bash scripts/install_kimodo_m5.sh
3. If your proxy requires auth or Hugging Face rate-limits anonymous downloads, authenticate once:
     ${VENV_DIR}/bin/hf auth login
   (or export HF_TOKEN=hf_...)

Note: You can still verify M5 Metal bf16 execution immediately without weights:
     ${VENV_PYTHON} scripts/kimodo_server.py --self-test
EOF
}

if (( SKIP_WEIGHTS == 1 )); then
  echo "==> Skipping weight download (--skip-weights set)."
else
  KIMODO_WEIGHTS_DST="${WEIGHTS_DIR}/Kimodo-MLX"
  TEXT_BUNDLE_DST="${WEIGHTS_DIR}/llm2vec-text-bundle"
  mkdir -p "${KIMODO_WEIGHTS_DST}" "${TEXT_BUNDLE_DST}"

  if [[ -f "${KIMODO_WEIGHTS_DST}/soma-rp-v1.1/model.safetensors" ]] && (( $(stat -f%z "${KIMODO_WEIGHTS_DST}/soma-rp-v1.1/model.safetensors" 2>/dev/null || echo 0) > 1000000000 )); then
    echo "==> Motion weights already complete at ${KIMODO_WEIGHTS_DST}/soma-rp-v1.1/model.safetensors; skipping."
  else
    echo "==> Downloading motion weights ${KIMODO_WEIGHTS_REPO} -> ${KIMODO_WEIGHTS_DST}"
    if ! "${VENV_PYTHON}" - "${KIMODO_WEIGHTS_REPO}" "${KIMODO_WEIGHTS_DST}" "${HF_MAX_WORKERS}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, local_dir, max_workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
print(f"    [hf] HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')} max_workers={max_workers}", flush=True)
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    max_workers=max_workers,
)
print(f"Downloaded {repo_id} to {local_dir}", flush=True)
PY
    then
      echo "Error: Failed to download ${KIMODO_WEIGHTS_REPO}." >&2
      print_download_guidance
      exit 1
    fi
  fi

  if [[ -f "${TEXT_BUNDLE_DST}/tokenizer.gguf" && -f "${TEXT_BUNDLE_DST}/${TEXT_GGUF_FILE}" ]] && (( $(stat -f%z "${TEXT_BUNDLE_DST}/${TEXT_GGUF_FILE}" 2>/dev/null || echo 0) > 1000000000 )); then
    echo "==> Text encoder bundle already complete at ${TEXT_BUNDLE_DST}/${TEXT_GGUF_FILE}; skipping."
  else
    echo "==> Downloading LLM2Vec text bundle ${TEXT_BUNDLE_REPO} (tokenizer.gguf + ${TEXT_GGUF_FILE}) -> ${TEXT_BUNDLE_DST}"
    if ! "${VENV_PYTHON}" - "${TEXT_BUNDLE_REPO}" "${TEXT_BUNDLE_DST}" "${TEXT_GGUF_FILE}" "${HF_MAX_WORKERS}" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, local_dir, gguf_file, _workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
print(f"    [hf] HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}", flush=True)
for fname in ("tokenizer.gguf", "MANIFEST.json", gguf_file):
    print(f"    [hf] Downloading {fname} ...", flush=True)
    out = hf_hub_download(
        repo_id=repo_id,
        filename=fname,
        local_dir=local_dir,
    )
    size_mb = Path(out).stat().st_size / (1024 * 1024)
    print(f"    [hf] Ready: {fname} ({size_mb:.1f} MB)", flush=True)
PY
    then
      echo "Error: Failed to download text bundle ${TEXT_BUNDLE_REPO}." >&2
      print_download_guidance
      exit 1
    fi
  fi
fi

cat <<EOF

==> Kimodo MLX M5 installation complete.
    Layout:
      venv       : ${VENV_DIR}
      kimodo-mlx : ${KIMODO_MLX_DIR}
      weights    : ${WEIGHTS_DIR}
      cache      : ${CACHE_DIR}
      motions    : ${MOTIONS_DIR}

    Verify M5 MLX runtime & cache:
      npm run kimodo:verify
      (or: ${VENV_PYTHON} scripts/kimodo_server.py --self-test)

    Start local Kimodo MLX daemon:
      npm run kimodo:server
      (or: ${VENV_PYTHON} scripts/kimodo_server.py --port 8788)
EOF
