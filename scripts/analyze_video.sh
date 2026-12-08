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
GEMINI_MODEL="${GEMINI_MODEL:-gemini-4-neon}"

usage() {
  cat <<'EOF'
Usage: scripts/analyze_video.sh <video.mp4> <ref_sketchnote.jpg> <report_dir> [--skip-gemini] [--stage2-from-bw]

Extracts ffprobe metadata, first/last frames, 10 evenly spaced frames (t_00..t_09),
a 5x2 contact sheet (~1636px wide), FFmpeg SSIM/PSNR metrics vs ref_sketchnote,
and runs native multimodal video inspection with gemini-api analyze -m gemini-4-neon.

Options:
  --skip-gemini      Skip gemini-api analyze (metrics and frames only)
  --stage2-from-bw   Evaluate a Stage-2 (B&W ink -> Full Color) clip where t=0 starts on uncolored B&W ink
EOF
}

if [[ $# -lt 3 ]]; then
  usage >&2
  exit 2
fi

VIDEO="$1"
REF_IMG="$2"
REPORT_DIR="$3"
shift 3
SKIP_GEMINI=0
STAGE2_FROM_BW=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-gemini)
      SKIP_GEMINI=1
      ;;
    --stage2-from-bw)
      STAGE2_FROM_BW=1
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ ! -f "$VIDEO" ]]; then
  echo "Error: video not found: $VIDEO" >&2
  exit 1
fi

if [[ ! -f "$REF_IMG" ]]; then
  echo "Error: reference image not found: $REF_IMG" >&2
  exit 1
fi

for bin in ffmpeg ffprobe python3; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Error: required binary not found: $bin" >&2
    exit 1
  fi
done

if [[ "$SKIP_GEMINI" -eq 0 ]] && ! command -v gemini-api >/dev/null 2>&1; then
  echo "Error: gemini-api binary not found" >&2
  exit 1
fi

mkdir -p "$REPORT_DIR/frames"

# 1. Probe video and reference image
ffprobe -v error -print_format json -show_format -show_streams "$VIDEO" > "$REPORT_DIR/probe.json"
ffprobe -v error -print_format json -show_streams "$REF_IMG" > "$REPORT_DIR/ref_probe.json"

# 2. Extract exact first frame (t=0) and exact final frame
ffmpeg -y -v error -i "$VIDEO" -frames:v 1 "$REPORT_DIR/frame_first.png"
ffmpeg -y -v error -sseof -0.1 -i "$VIDEO" -update 1 -q:v 2 "$REPORT_DIR/frame_last.png"

# 3. Extract 10 evenly spaced frames (t_00..t_09), compute FFmpeg SSIM/PSNR metrics
python3 "$SCRIPT_DIR/analyze_video.py" "$VIDEO" "$REF_IMG" "$REPORT_DIR"

# 4. Run native multimodal video inspection with gemini-4-neon
if [[ "$SKIP_GEMINI" -eq 0 ]]; then
  VIDEO_INPUT="$VIDEO"
  REF_INPUT="$REF_IMG"
  TOTAL_BYTES=$(( $(wc -c < "$VIDEO") + $(wc -c < "$REF_IMG") ))
  # Inline cap is ~14MB raw; upload video via Files API if combined media exceeds 12MB
  if [[ "$TOTAL_BYTES" -gt 12582912 ]]; then
    echo "Media size ${TOTAL_BYTES} bytes > 12MB; uploading video via Files API..."
    VIDEO_INPUT=$(gemini-api files upload "$VIDEO" --wait --no-interactive)
  fi

  if [[ "$STAGE2_FROM_BW" -eq 1 ]]; then
    CRIT1_LINE="1. Start State (Stage 2 B&W-to-Color): At t=0.0s, the paper MUST start on the complete uncolored monochrome black-and-white line-art sketchnote with ZERO pre-drawn color fills or colored shading. Flag PRE_DRAWN_START ONLY if color fills are already present at t=0.0s."
  else
    CRIT1_LINE="1. Start Blank: At t=0.0s, is the paper completely empty/blank (zero lines, text, doodles, or shadows)? Note: distinguish genuine t=0.0s pre-drawn ink (PRE_DRAWN_START) from fast drawing that legitimately starts around t=0.3s-0.5s after a clean blank opening."
  fi

  RUBRIC_PROMPT=$(cat <<PROMPT
You are a strict, calibrated video quality verifier evaluating a generated hand-drawn sketchnote speed-drawing timelapse.
Input 1 is the generated video. Input 2 is the ground-truth reference sketchnote image.

Watch the ENTIRE video continuously from 0.0s to the final frame and also evaluate its audio track.
Cite specific timestamps (in seconds) and exact text/visual regions for every issue you observe.
Use the FULL 0-10 scoring scale honestly (score 9-10 for clean/excellent dimensions — NEVER artificially cap clean dimensions at 7/10!).

Evaluate against these criteria:
$CRIT1_LINE
2. Hand-Drawn Realism (25x-40x Speed-Drawing Timelapse Calibration):
   - A dense full-page sketchnote compressed into 6-10s naturally moves at 25x-40x overhead timelapse speed. Score **8.0-9.5** when the hand darts swiftly across sections so ink/color emerges tightly where the fast-moving pen tip works, marker colors match the hues being applied, unvisited areas stay blank (or uncolored in Stage 2), and the hand exits promptly upon finishing.
   - Heavily penalize (score <= 5 + Hard Fail) ONLY genuine breaks in the illusion: ink or color appearing in remote untouched quadrants away from the pen/marker tip, global opacity/alpha fades across wide regions, a single marker barrel filling unrelated hues simultaneously across distant shapes, prolonged miming/hovering over already-finished art, or hand/pen glitches (L->R hand switches, extra fingers, mid-air pen morphing).
3. Text Fidelity & Temporal Stability: Compare EVERY title, banner, label, and bullet in the video (both while being drawn and in the final frame) against Input 2. List any NEW typos, garbled/alien letters, misspelled words, missing words, or text that shimmers/morphs after being drawn. IMPORTANT: Do NOT penalize typos that ALREADY exist literally in Input 2 (e.g., "Nutrtious" in 03_engaging_builder.jpg or clipped edge words in 01_dss_okrs.jpg) — only report NEW errors or omissions compared to Input 2.
4. Color & Style Fidelity: Do marker fill colors, line weights, shading, and paper tone match Input 2? Watch for flickering hues, hue drift, color bleed, or one marker painting unrelated hues remotely.
5. Element Permanence: Once a word, doodle, icon, arrow, or border is drawn, does it remain locked in place for the rest of the video? List anything that vanishes, moves, drifts, or re-morphs later.
6. Camera & Continuity: Is the entire video a single continuous, unbroken, locked-off static top-down overhead shot? Flag ANY camera cut, hand/marker swap jump cut, zoom in/out, pan, tilt, perspective shift, or paper shifting.
7. Final Frame Accuracy & Hand Exit: Compare the final frame against Input 2. Is 100% of Input 2 complete and sharp? Does the hand cleanly exit the frame before or by the final frame?
8. Audio Track: What is heard on the audio track? Realistic crisp marker-on-paper scratching synced to strokes, silence after exit, unwanted music, spoken words/gibberish, or artifacts?
9. Hard Fail Check: Explicitly state YES/NO for each hard fail (apply strictly to genuine breaks):
   - PRE_DRAWN_START
   - CAMERA_CUT_OR_ZOOM (includes abrupt jump cuts on hand/marker swaps)
   - FADE_OR_POP_IN_INSTEAD_OF_DRAWING (remote/global fades or pop-ins away from pen tip, 1 marker painting unrelated hues, or prolonged miming over finished art)
   - SEVERE_TEXT_CORRUPTION (new garbled/misspelled text vs Input 2)
   - VANISHING_ELEMENTS
   - SEVERE_HAND_GLITCH (L->R hand switch, extra/distorted fingers, mid-air pen morphing)
   - INCOMPLETE_FINAL_OR_HAND_STUCK

Provide:
- Timeline breakdown (approx every 1-2s describing what the hand and canvas do)
- Detailed findings per criterion (1-8)
- Hard Fail flags (9)
- Suggested scores across the FULL 0-10 scale (0=broken, 5=flawed, 8=strong, 9-10=near-flawless/clean) for each of the 7 visual dimensions
- Concrete prompt-engineering fixes for any failure modes observed.
PROMPT
)

  echo "Running gemini-api analyze -m $GEMINI_MODEL..."
  gemini-api analyze -m "$GEMINI_MODEL" --no-interactive --timeout 5m \
    -i "$VIDEO_INPUT" -i "$REF_INPUT" "$RUBRIC_PROMPT" \
    > "$REPORT_DIR/gemini_analysis.md"
  echo "Saved Gemini analysis: $REPORT_DIR/gemini_analysis.md"
fi

echo "Done. Artifacts written to: $REPORT_DIR"
ls -la "$REPORT_DIR"
