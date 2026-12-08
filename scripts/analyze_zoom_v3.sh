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
Usage: scripts/analyze_zoom_v3.sh <video.mp4> <ref_sketchnote.jpg> <sections_dir_or_plan.json> <report_dir> [options]

Phase-3 strict audit gate:
  - Extracts 36-frame dense 6x6 contact sheet + first/last frames + transition seam strips
    (zoom_in_end, stage_seam, zoom_out_start, overview_hold)
  - Computes zoom ratio, ink-margin containment, CFR/SAR/audio, SSIM/PSNR, and paper-tone seam deltas
  - Runs full-video gemini-api analyze -m gemini-4-neon against reference sketchnote,
    blank canvas, and sections_overlay.jpg with the 6 strict Phase-3 Hard Fails.

Options:
  --meta <meta.json>       Path to composite meta.json (auto-detected beside video if omitted)
  --blank <blank.jpg>      Path to blank paper canvas (auto-detected from sections_dir/state_00.jpg)
  --overlay <overlay.jpg>  Path to sections_overlay.jpg (auto-detected from sections_dir)
  --skip-gemini            Skip gemini-api analyze (metrics, contact sheet, and seam strips only)
EOF
}

if [[ $# -lt 4 ]]; then
  usage >&2
  exit 2
fi

VIDEO="$1"
REF_IMG="$2"
SECTIONS_ARG="$3"
REPORT_DIR="$4"
shift 4

META_JSON=""
BLANK_IMG=""
OVERLAY_IMG=""
SKIP_GEMINI=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --meta)
      META_JSON="${2:-}"
      shift 2
      ;;
    --blank)
      BLANK_IMG="${2:-}"
      shift 2
      ;;
    --overlay)
      OVERLAY_IMG="${2:-}"
      shift 2
      ;;
    --skip-gemini)
      SKIP_GEMINI=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$VIDEO" ]]; then
  echo "Error: video not found: $VIDEO" >&2
  exit 1
fi
if [[ ! -f "$REF_IMG" ]]; then
  echo "Error: reference image not found: $REF_IMG" >&2
  exit 1
fi

if [[ -d "$SECTIONS_ARG" ]]; then
  SECTIONS_DIR="$SECTIONS_ARG"
  SECTIONS_PLAN="$SECTIONS_ARG/sections_plan.json"
else
  SECTIONS_PLAN="$SECTIONS_ARG"
  SECTIONS_DIR="$(dirname "$SECTIONS_ARG")"
fi

if [[ ! -f "$SECTIONS_PLAN" ]]; then
  echo "Error: sections_plan.json not found: $SECTIONS_PLAN" >&2
  exit 1
fi

if [[ -z "$META_JSON" ]]; then
  CAND_META="$(dirname "$VIDEO")/meta.json"
  [[ -f "$CAND_META" ]] && META_JSON="$CAND_META"
fi
if [[ -z "$BLANK_IMG" ]] && [[ -f "$SECTIONS_DIR/state_00.jpg" ]]; then
  BLANK_IMG="$SECTIONS_DIR/state_00.jpg"
fi
if [[ -z "$OVERLAY_IMG" ]] && [[ -f "$SECTIONS_DIR/sections_overlay.jpg" ]]; then
  OVERLAY_IMG="$SECTIONS_DIR/sections_overlay.jpg"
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

mkdir -p "$REPORT_DIR/frames" "$REPORT_DIR/seams"

# 1. Probe video and reference image
ffprobe -v error -print_format json -show_format -show_streams "$VIDEO" > "$REPORT_DIR/probe.json"
ffprobe -v error -print_format json -show_streams "$REF_IMG" > "$REPORT_DIR/ref_probe.json"

# 2. Extract exact first frame (t=0) and exact final frame
ffmpeg -y -v error -i "$VIDEO" -frames:v 1 "$REPORT_DIR/frame_first.png"
ffmpeg -y -v error -sseof -0.1 -i "$VIDEO" -update 1 -q:v 2 "$REPORT_DIR/frame_last.png"

# 3. Run Python dense frame extraction, zoom/margin audit, seam strips, and paper-tone delta check
PY_ARGS=(
  "$VIDEO" "$REF_IMG" "$SECTIONS_PLAN" "$REPORT_DIR"
  --sections-dir "$SECTIONS_DIR"
)
[[ -n "$META_JSON" ]] && PY_ARGS+=(--meta "$META_JSON")
[[ -n "$BLANK_IMG" ]] && PY_ARGS+=(--blank "$BLANK_IMG")

python3 "$SCRIPT_DIR/analyze_zoom_v3.py" "${PY_ARGS[@]}"

# 4. Run full-video gemini-4-neon multimodal audit
if [[ "$SKIP_GEMINI" -eq 0 ]]; then
  VIDEO_INPUT="$VIDEO"
  TOTAL_BYTES=$(( $(wc -c < "$VIDEO") + $(wc -c < "$REF_IMG") ))
  [[ -n "$BLANK_IMG" ]] && TOTAL_BYTES=$(( TOTAL_BYTES + $(wc -c < "$BLANK_IMG") ))
  [[ -n "$OVERLAY_IMG" ]] && TOTAL_BYTES=$(( TOTAL_BYTES + $(wc -c < "$OVERLAY_IMG") ))

  if [[ "$TOTAL_BYTES" -gt 12582912 ]]; then
    echo "Media size ${TOTAL_BYTES} bytes > 12MB; uploading video via Files API..."
    VIDEO_INPUT=$(gemini-api files upload "$VIDEO" --wait --no-interactive)
  fi

  EXPECTED_SECTIONS=$(cat "$REPORT_DIR/expected_sections.txt")
  MEDIA_ARGS=(-i "$VIDEO_INPUT" -i "$REF_IMG")
  INPUT_DESC="Input 1 is the generated animation video. Input 2 is the ground-truth reference sketchnote image."
  NEXT_IDX=3
  if [[ -n "$BLANK_IMG" && -f "$BLANK_IMG" ]]; then
    MEDIA_ARGS+=(-i "$BLANK_IMG")
    INPUT_DESC="$INPUT_DESC Input $NEXT_IDX is the exact blank paper canvas (t=0 reference)."
    NEXT_IDX=$((NEXT_IDX + 1))
  fi
  if [[ -n "$OVERLAY_IMG" && -f "$OVERLAY_IMG" ]]; then
    MEDIA_ARGS+=(-i "$OVERLAY_IMG")
    INPUT_DESC="$INPUT_DESC Input $NEXT_IDX is sections_overlay.jpg showing semantic section boundaries and order."
  fi

  RUBRIC_PROMPT=$(cat <<PROMPT
You are a strict, high-density Phase-3 video quality verifier auditing a composited 1080p semantic-zoom sketchnote animation.
$INPUT_DESC

Expected Logical Section Order (1..N) from sections_plan.json:
$EXPECTED_SECTIONS

Watch the ENTIRE video continuously from 0.0s to the final frame and also inspect its audio track.
Cite exact timestamps [start_s, end_s] and exact section IDs / text / visual regions for every defect you observe.
Be brutally honest and precise—do NOT overlook subtle no-op coloring, within-section out-of-order drawing, color snaps, seam paper-tone shifts, or clipped margins. At the same time, score genuinely clean dimensions 9-10 honestly without artificial caps.

Check EVERY one of these 6 strict Phase-3 Hard Fails + 3 Core Integrity Hard Fails (state YES or NO for ALL 9 with exact timestamps/justification):
1. WRONG_SECTION_ORDER:
   - Did drawing violate the expected 1..N section order across sections, OR violate logical within-section order (e.g., drawing bottom icons/bullets/arrows BEFORE the section's title/header banner)?
2. WEAK_OR_MISSING_ZOOM:
   - Does EVERY section clearly zoom in (>= 1.6x, or >= 1.45x only for a single-piece wide title banner) and smoothly zoom out to the updated overview, with ZERO clipped letters, words, icons, or borders?
3. NO_OP_DRAWING_OR_COLORING:
   - Is there ANY >= 0.4s interval (leading, mid-clip, or trailing) where the hand/pen/marker moves or mimes drawing/coloring while underlying canvas ink or color does not visibly change?
4. POST_HAND_COLOR_SNAP:
   - Is ANY region colored in one wrong/different hue while the hand paints, and then abruptly snaps/changes to the target hue when the hand exits, at the Stage A/B seam, or at the zoom-out seam?
5. SEAM_BRIGHTNESS_OR_TONE_SHIFT:
   - Is there ANY visible paper brightness flash, vignette pop, or tone shift (e.g., warm cream paper shifting to pure white or gray, or brightness pulse) at ANY zoom-in end, Stage A->B seam, zoom-out start, or overview hold boundary?
6. HAND_NOT_EXITED_AT_SEAM:
   - Is the hand/pen still visible, partially clipped, or dissolving/popping away at ANY Stage A->B seam or zoom-out seam?
7. FUTURE_SECTION_LEAK:
   - Does any element from future sections k+1..N appear prematurely, or is t=0.0s pre-drawn vs the blank canvas?
8. SEVERE_TEXT_CORRUPTION:
   - Any NEW garbled/alien/misspelled letters vs Input 2? (Do NOT penalize source quirks/typos already literally present in Input 2.)
9. VANISHING_ELEMENTS:
   - Any drawn line, icon, arrow, or text that vanishes, drifts, or morphs later?

Also score the 8 quality dimensions (0-10 each) and their arithmetic average:
1. Logical Section Order (macro 1..N + title-first within-section order)
2. Zoom Cinematography (clear >=1.6x framing, smooth easing, zero clipping, zero seam flashes)
3. Blank Start & Cumulative State (matches blank canvas at t=0, accurate cumulative overviews)
4. Close-Up Hand Realism (real stroke-by-stroke drawing/coloring under nib/marker tip, zero >=0.4s no-op miming, clean off-edge swaps, clean exit)
5. Text Fidelity (vs Input 2)
6. Color & Style Fidelity (accurate hues, zero wrong-color snaps, consistent cream/white paper tone across all zoomed & overview segments)
7. Element Permanence (zero vanishing/shifting elements)
8. Final Overview Accuracy (matches 100% of Input 2 sharp and complete)

Audio Evaluation:
- Crisp marker/pen scratching strictly synced to active strokes, clean silence during zoom transitions and overview holds, no abrupt cuts/pops/music/speech.

Output Format:
- Timeline Breakdown (section-by-section timestamps for zoom-in, Stage A ink, Stage B color, zoom-out, overview hold)
- Hard Fail Checklist (all 9 flags explicitly YES/NO with timestamps & evidence)
- Detailed Findings per Dimension (1-8) + Audio
- Dimension Scores (1-8) & Arithmetic Average
- Actionable Surgical Fixes (if any defect found: exact section_id, [start_s, end_s], defect_type, and whether @clip-surgeon or @zoom-reframer should fix it).
PROMPT
  )

  echo "Running gemini-api analyze -m $GEMINI_MODEL..."
  gemini-api analyze -m "$GEMINI_MODEL" --no-interactive --timeout 10m \
    "${MEDIA_ARGS[@]}" "$RUBRIC_PROMPT" \
    > "$REPORT_DIR/gemini_analysis.md"
  echo "Saved Gemini analysis: $REPORT_DIR/gemini_analysis.md"
fi

echo "Done. Artifacts written to: $REPORT_DIR"
ls -la "$REPORT_DIR"