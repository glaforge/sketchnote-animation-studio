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
Usage: scripts/analyze_zoom_video.sh <video.mp4> <ref_sketchnote.jpg> <sections_plan.json> <report_dir> [--skip-gemini]

Extracts ffprobe metadata, first/last frames, 16 evenly spaced frames (t_00..t_15),
a 4x4 contact sheet (~1920px wide), FFmpeg SSIM/PSNR metrics vs ref_sketchnote,
and runs native multimodal video inspection with gemini-api analyze -m gemini-4-neon
against the 8 Phase-2 zoom & logical-order dimensions.

Options:
  --skip-gemini      Skip gemini-api analyze (metrics and frames only)
EOF
}

if [[ $# -lt 4 ]]; then
  usage >&2
  exit 2
fi

VIDEO="$1"
REF_IMG="$2"
SECTIONS_PLAN="$3"
REPORT_DIR="$4"
shift 4
SKIP_GEMINI=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-gemini)
      SKIP_GEMINI=1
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

if [[ ! -f "$SECTIONS_PLAN" ]]; then
  echo "Error: sections_plan.json not found: $SECTIONS_PLAN" >&2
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

# 3. Extract 16 evenly spaced frames (t_00..t_15), build 4x4 contact sheet (~1920px wide),
#    compute SSIM/PSNR metrics, and format expected section order summary.
python3 "$SCRIPT_DIR/analyze_zoom_video.py" "$VIDEO" "$REF_IMG" "$SECTIONS_PLAN" "$REPORT_DIR"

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

  EXPECTED_SECTIONS=$(cat "$REPORT_DIR/expected_sections.txt")

  RUBRIC_PROMPT=$(cat <<PROMPT
You are a strict, calibrated video quality verifier evaluating a Phase-2 semantic-zoom, logically-ordered hand-drawn sketchnote animation.
Input 1 is the generated video. Input 2 is the ground-truth reference sketchnote image.

Expected Logical Section Order (1..N) from sections_plan.json:
$EXPECTED_SECTIONS

Watch the ENTIRE video continuously from 0.0s to the final frame and also evaluate its audio track.
Cite specific timestamps (in seconds) and exact text/visual regions for every issue you observe.
Use the FULL 0-10 scoring scale honestly (score 9-10 for clean/excellent dimensions — NEVER artificially cap clean dimensions at 7/10!).

Evaluate against these 8 strict dimensions (0-10 each):
1. Logical Section Order:
   - Does the drawing sequence start with the main title / central root node (Section 1) first, and then follow the exact numbered/narrative order 1..N above?
   - Flag ANY out-of-order leaks (e.g., elements from Section k+1..N appearing before Section k completes, or wrong section sequence).
2. Zoom Cinematography:
   - Is there smooth, purposeful zoom-in to focus on each active section and smooth zoom-out to the full-page overview after each section?
   - Penalize camera jitter, stair-stepping motion, abrupt cuts, seam brightness flashes/pops at transition boundaries, clipped text/doodles during close-up framing, or awkward cropping.
   - Note: If the video is a locked static camera with zero zoom, score <= 3.0 on Zoom Cinematography and explain clearly.
3. Blank Start & Cumulative State:
   - Does t=0.0s open on completely blank untouched paper (no pre-drawn ink/doodles/shadows)?
   - In every intermediate overview between sections, do completed sections 1..k remain intact and sharp while unvisited sections k+1..N stay 100% blank?
4. Close-Up Hand Realism (25x-40x Speed-Drawing Timelapse Calibration):
   - Inside each zoomed view, does a real human hand + pen/markers physically draw strokes directly beneath the moving tip (black ink then color fills, or cohesive stroke-by-stroke drawing)?
   - Heavily penalize remote pop-ins away from the pen tip, global opacity/alpha fades, ghost watermarks, 1 marker painting distant unrelated hues simultaneously, prolonged miming over already-finished art, or hand/pen glitches (L->R hand switches, extra fingers, mid-air pen morphing).
5. Text Fidelity:
   - Compare EVERY title, banner, label, and bullet in both close-ups and overviews against Input 2.
   - List any NEW typos, garbled/alien letters, misspelled words, missing words, or text that shimmers/morphs after being drawn.
   - IMPORTANT: Do NOT penalize source quirks/typos already literally present in Input 2 (e.g., clipped edge words in 01_dss_okrs or "Nutrtious" in 03_engaging_builder).
6. Color & Style Fidelity:
   - Consistent paper tone across zoomed & overview views, accurate marker hues and line weights matching Input 2, zero post-paint color shifts, hue drift, or seam brightness shifts between segments.
7. Element Permanence:
   - Zero vanishing, shifting, or drifting doodles/icons/arrows, and zero details popping in after the hand exits a section.
8. Final Overview Accuracy:
   - Clean final zoom-out hold with hand cleanly exited, matching 100% of Input 2 sharp and complete.

Audio Evaluation (report clearly):
- Describe what is heard across zoomed drawing phases vs zoom/overview holds (crisp marker scratching synced to motion, clean silence during zoom/overview holds, or any abrupt audio cuts, pops, music, speech, or artifacts).

Hard Fail Check (explicitly state YES or NO for each of these 6 flags):
- WRONG_SECTION_ORDER (does not start with Section 1 or draws sections out of 1..N order)
- JITTERY_OR_SEAM_POP_ZOOM (camera jitter, stair-stepping, seam brightness/color flashes, abrupt jump cuts, or missing zoom cinematography)
- FUTURE_SECTION_LEAK (elements from k+1..N appear prematurely before their turn, or t=0 is pre-drawn)
- FADE_OR_POP_IN_INSTEAD_OF_DRAWING (remote pop-ins, ghost fades, 1 marker multi-hue pops, prolonged miming, or severe hand glitch)
- SEVERE_TEXT_CORRUPTION (new garbled/misspelled text vs Input 2)
- VANISHING_ELEMENTS (elements vanish, drift, or morph away later)

Provide:
- Timeline breakdown (every section's zoom-in, drawing phase, zoom-out, and overview hold with exact timestamps in seconds)
- Detailed findings per dimension (1-8) + Audio findings
- Hard Fail flags (YES/NO for all 6 flags with justification)
- Suggested scores (0-10) for each of the 8 dimensions and their arithmetic average
- Concrete, actionable fixes for any failure modes observed.
PROMPT
)

  echo "Running gemini-api analyze -m $GEMINI_MODEL..."
  gemini-api analyze -m "$GEMINI_MODEL" --no-interactive --timeout 8m \
    -i "$VIDEO_INPUT" -i "$REF_INPUT" "$RUBRIC_PROMPT" \
    > "$REPORT_DIR/gemini_analysis.md"
  echo "Saved Gemini analysis: $REPORT_DIR/gemini_analysis.md"
fi

echo "Done. Artifacts written to: $REPORT_DIR"
ls -la "$REPORT_DIR"
