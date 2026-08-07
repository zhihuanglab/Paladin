#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

if [ "$#" -lt 1 ]; then
  echo "Usage: bash ${ROOT}/run_paladin_infer.sh WSI [OUTPUT_H5] [extra infer.py options]" >&2
  echo "Example: GPU=3 bash ${ROOT}/run_paladin_infer.sh /path/slide.svs" >&2
  exit 2
fi

if [ -n "${GPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi

WSI="$1"
shift
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
  OUTPUT="$1"
  shift
  exec "${PYTHON}" "${ROOT}/infer.py" "${WSI}" --output "${OUTPUT}" "$@"
fi
exec "${PYTHON}" "${ROOT}/infer.py" "${WSI}" "$@"
