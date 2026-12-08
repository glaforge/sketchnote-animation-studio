#!/usr/bin/env bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Generate a blank paper canvas matching a sketchnote's exact dimensions and
# sampled background paper color (with optional subtle natural paper grain),
# or pad a non-16:9 / non-1:1 / non-9:16 sketchnote cleanly to 16:9, 1:1, or 9:16 using its sampled paper color.
#
# Usage:
#   make_blank_canvas.sh <input_sketchnote> <output_blank.jpg> [--flat] [--grain <strength>] [--seed <int>]
#   make_blank_canvas.sh --pad-16x9 <input_sketchnote> <output_16x9.jpg>
#   make_blank_canvas.sh --pad-1x1 <input_sketchnote> <output_1x1.jpg>
#   make_blank_canvas.sh --pad-9x16 <input_sketchnote> <output_9x16.jpg>

usage() {
  cat <<'EOF'
Usage:
  make_blank_canvas.sh <input_sketchnote> <output_blank.jpg> [--flat] [--grain <strength>] [--seed <int>]
  make_blank_canvas.sh --pad-16x9 <input_sketchnote> <output_16x9.jpg>
  make_blank_canvas.sh --pad-1x1 <input_sketchnote> <output_1x1.jpg>
  make_blank_canvas.sh --pad-9x16 <input_sketchnote> <output_9x16.jpg>

Options:
  --flat             Generate completely flat paper color (no paper grain).
  --grain <strength> Luma grain strength for ffmpeg noise filter (default: 8).
  --seed <int>       Random seed for noise filter (default: 42).
  --pad-16x9         Pad <input_sketchnote> horizontally (or vertically) to 16:9
                     using its sampled clean-margin paper color.
  --pad-1x1          Pad <input_sketchnote> horizontally or vertically to 1:1
                     using its sampled clean-margin paper color.
  --pad-9x16         Pad <input_sketchnote> vertically (or horizontally) to 9:16
                     using its sampled clean-margin paper color.
EOF
  exit 2
}

MODE="blank"
FLAT=0
GRAIN="8"
SEED="42"
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pad-16x9)
      MODE="pad16x9"
      shift
      ;;
    --pad-1x1)
      MODE="pad1x1"
      shift
      ;;
    --pad-9x16)
      MODE="pad9x16"
      shift
      ;;
    --flat)
      FLAT=1
      shift
      ;;
    --grain)
      [[ $# -lt 2 ]] && usage
      GRAIN="$2"
      shift 2
      ;;
    --seed)
      [[ $# -lt 2 ]] && usage
      SEED="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
  usage
fi

INPUT_IMG="${POSITIONAL[0]}"
OUTPUT_IMG="${POSITIONAL[1]}"

if [[ ! -f "$INPUT_IMG" ]]; then
  echo "Input file not found: $INPUT_IMG" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_IMG")"

# Use external python3 helper (ffprobe + ffmpeg) to measure dimensions and clean margin RGB.
PROBE_ASPECT="16:9"
if [[ "$MODE" == "pad9x16" ]]; then
  PROBE_ASPECT="9:16"
elif [[ "$MODE" == "pad1x1" ]]; then
  PROBE_ASPECT="1:1"
fi
PROBE_OUT=$(python3 "$SCRIPT_DIR/make_blank_canvas.py" probe "$INPUT_IMG" --aspect "$PROBE_ASPECT")
read -r WIDTH HEIGHT R_MED G_MED B_MED HEX_RGB TARGET_W TARGET_H <<< "$PROBE_OUT"

if [[ "$MODE" == "pad16x9" || "$MODE" == "pad1x1" || "$MODE" == "pad9x16" ]]; then
  # Pad cleanly to target aspect ratio using sampled paper RGB (no resampling of original pixels).
  ffmpeg -y -v error -i "$INPUT_IMG" \
    -vf "pad=${TARGET_W}:${TARGET_H}:(ow-iw)/2:(oh-ih)/2:color=0x${HEX_RGB}" \
    -pix_fmt yuvj420p -frames:v 1 -q:v 2 "$OUTPUT_IMG"
  echo "Padded ${INPUT_IMG} (${WIDTH}x${HEIGHT}) -> ${OUTPUT_IMG} (${TARGET_W}x${TARGET_H}, bg=#${HEX_RGB})"
else
  if [[ "$FLAT" -eq 1 ]] || [[ "$GRAIN" == "0" ]]; then
    python3 "$SCRIPT_DIR/make_blank_canvas.py" raw-rgb "$WIDTH" "$HEIGHT" "$R_MED" "$G_MED" "$B_MED" | \
      ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s "${WIDTH}x${HEIGHT}" -i - \
        -pix_fmt yuvj420p -frames:v 1 -q:v 2 "$OUTPUT_IMG"
    echo "Generated flat blank canvas ${OUTPUT_IMG} (${WIDTH}x${HEIGHT}, bg=#${HEX_RGB})"
  else
    # Pipe exact full-range RGB background and add subtle luma-only paper grain.
    python3 "$SCRIPT_DIR/make_blank_canvas.py" raw-rgb "$WIDTH" "$HEIGHT" "$R_MED" "$G_MED" "$B_MED" | \
      ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s "${WIDTH}x${HEIGHT}" -i - \
        -vf "format=yuvj420p,noise=c0_seed=${SEED}:c0s=${GRAIN}:c0f=t+u:c1s=0:c2s=0" \
        -pix_fmt yuvj420p -frames:v 1 -q:v 2 "$OUTPUT_IMG"
    echo "Generated textured blank canvas ${OUTPUT_IMG} (${WIDTH}x${HEIGHT}, bg=#${HEX_RGB}, grain=${GRAIN})"
  fi
fi
