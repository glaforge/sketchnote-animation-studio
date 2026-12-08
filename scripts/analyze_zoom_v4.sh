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
Usage: scripts/analyze_zoom_v4.sh <video.mp4> <ref_sketchnote.jpg> <sections_dir_or_plan.json> <report_dir> [options]

Phase-4 strict audit gate (12 Hard Fails: 9 Phase-3 + BLURRY_ZOOMED_TEXT + SEAM_OR_NEIGHBOR_JITTER + MARKER_COLOR_MISMATCH):
  - Extracts 36-frame dense 6x6 contact sheet + first/last frames + 4 transition seam strips
  - Computes zoom ratio, ink-margin containment, CFR/SAR/audio, SSIM/PSNR, paper-tone seam deltas
  - Measures zoomed Laplacian/Sobel sharpness vs results_v3 baseline and renders 1:1 native-pixel
    side-by-side sharpness_compare_v3_vs_v4.png
  - Audits seam pixel shift, static neighbor stability, jitter_audit.json, and 4K B&W vs upscaled_4K alignment
  - Runs full-video gemini-api analyze -m gemini-4-neon against reference sketchnote, blank canvas,
    sections_overlay.jpg, and sharpness_compare_v3_vs_v4.png across all 12 Phase-4 Hard Fails.

Options:
  --meta <meta.json>             Path to composite meta.json (auto-detected beside video if omitted)
  --blank <blank.jpg>            Path to blank paper canvas (auto-detected from sections_dir/state_00.jpg)
  --overlay <overlay.jpg>        Path to sections_overlay.jpg (auto-detected from sections_dir)
  --jitter-audit <audit.json>    Path to jitter_audit.json (auto-detected beside video if omitted)
  --v3-video <v3.mp4>            Optional Phase-3 baseline video (auto-detected from results_v3/)
  --v3-meta <v3_meta.json>       Optional Phase-3 composite meta.json (auto-detected from experiments_v3/)
  --v3-sections-plan <plan.json> Optional Phase-3 sections_plan.json (auto-detected from sections_v3/)
  --bw-4k <bw_4k.jpg>            Optional inputs_4k/bw_4k_<slug>.jpg
  --upscaled-4k <up_4k.jpg>      Optional inputs_4k/upscaled_4k_<slug>.jpg
  --skip-gemini                  Skip gemini-api analyze (metrics, contact sheet, seam strips, and compare PNG only)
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
JITTER_AUDIT=""
V3_VIDEO=""
V3_META=""
V3_PLAN=""
BW_4K=""
UPSCALED_4K=""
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
    --jitter-audit)
      JITTER_AUDIT="${2:-}"
      shift 2
      ;;
    --v3-video)
      V3_VIDEO="${2:-}"
      shift 2
      ;;
    --v3-meta)
      V3_META="${2:-}"
      shift 2
      ;;
    --v3-sections-plan)
      V3_PLAN="${2:-}"
      shift 2
      ;;
    --bw-4k)
      BW_4K="${2:-}"
      shift 2
      ;;
    --upscaled-4k)
      UPSCALED_4K="${2:-}"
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
if [[ -z "$JITTER_AUDIT" ]]; then
  CAND_JA="$(dirname "$VIDEO")/jitter_audit.json"
  [[ -f "$CAND_JA" ]] && JITTER_AUDIT="$CAND_JA"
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

mkdir -p "$REPORT_DIR/frames" "$REPORT_DIR/seams" "$REPORT_DIR/sharpness_frames"

# 1. Probe video and reference image
ffprobe -v error -print_format json -show_format -show_streams "$VIDEO" > "$REPORT_DIR/probe.json"
ffprobe -v error -print_format json -show_streams "$REF_IMG" > "$REPORT_DIR/ref_probe.json"

# 2. Extract exact first frame (t=0) and exact final frame
ffmpeg -y -v error -i "$VIDEO" -frames:v 1 "$REPORT_DIR/frame_first.png"
ffmpeg -y -v error -sseof -0.1 -i "$VIDEO" -update 1 -q:v 2 "$REPORT_DIR/frame_last.png"

# 3. Run Python dense frame extraction, zoom/margin, sharpness compare, jitter, and seam audit
PY_ARGS=(
  "$VIDEO" "$REF_IMG" "$SECTIONS_PLAN" "$REPORT_DIR"
  --sections-dir "$SECTIONS_DIR"
)
[[ -n "$META_JSON" ]] && PY_ARGS+=(--meta "$META_JSON")
[[ -n "$BLANK_IMG" ]] && PY_ARGS+=(--blank "$BLANK_IMG")
[[ -n "$JITTER_AUDIT" ]] && PY_ARGS+=(--jitter-audit "$JITTER_AUDIT")
[[ -n "$V3_VIDEO" ]] && PY_ARGS+=(--v3-video "$V3_VIDEO")
[[ -n "$V3_META" ]] && PY_ARGS+=(--v3-meta "$V3_META")
[[ -n "$V3_PLAN" ]] && PY_ARGS+=(--v3-sections-plan "$V3_PLAN")
[[ -n "$BW_4K" ]] && PY_ARGS+=(--bw-4k "$BW_4K")
[[ -n "$UPSCALED_4K" ]] && PY_ARGS+=(--upscaled-4k "$UPSCALED_4K")

python3 "$SCRIPT_DIR/analyze_zoom_v4.py" "${PY_ARGS[@]}"

# 4. Run full-video gemini-4-neon multimodal audit across all 12 Phase-4 Hard Fails
if [[ "$SKIP_GEMINI" -eq 0 ]]; then
  VIDEO_INPUT="$VIDEO"
  SHARP_IMG="$REPORT_DIR/sharpness_compare_v3_vs_v4.png"
  TOTAL_BYTES=$(( $(wc -c < "$VIDEO") + $(wc -c < "$REF_IMG") ))
  [[ -n "$BLANK_IMG" && -f "$BLANK_IMG" ]] && TOTAL_BYTES=$(( TOTAL_BYTES + $(wc -c < "$BLANK_IMG") ))
  [[ -n "$OVERLAY_IMG" && -f "$OVERLAY_IMG" ]] && TOTAL_BYTES=$(( TOTAL_BYTES + $(wc -c < "$OVERLAY_IMG") ))
  [[ -f "$SHARP_IMG" ]] && TOTAL_BYTES=$(( TOTAL_BYTES + $(wc -c < "$SHARP_IMG") ))

  if [[ "$TOTAL_BYTES" -gt 12582912 ]]; then
    echo "Media size ${TOTAL_BYTES} bytes > 12MB; uploading video via Files API..."
    VIDEO_INPUT=$(gemini-api files upload "$VIDEO" --wait --no-interactive)
  fi

  EXPECTED_SECTIONS=$(cat "$REPORT_DIR/expected_sections.txt")
  MEDIA_ARGS=(-i "$VIDEO_INPUT" -i "$REF_IMG")
  INPUT_DESC="Input 1 is the Phase-4 generated animation video. Input 2 is the original ground-truth reference sketchnote image."
  NEXT_IDX=3
  if [[ -n "$BLANK_IMG" && -f "$BLANK_IMG" ]]; then
    MEDIA_ARGS+=(-i "$BLANK_IMG")
    INPUT_DESC="$INPUT_DESC Input $NEXT_IDX is the exact blank paper canvas (t=0 reference)."
    NEXT_IDX=$((NEXT_IDX + 1))
  fi
  if [[ -n "$OVERLAY_IMG" && -f "$OVERLAY_IMG" ]]; then
    MEDIA_ARGS+=(-i "$OVERLAY_IMG")
    INPUT_DESC="$INPUT_DESC Input $NEXT_IDX is sections_overlay.jpg showing semantic section boundaries and order."
    NEXT_IDX=$((NEXT_IDX + 1))
  fi
  if [[ -f "$SHARP_IMG" ]]; then
    MEDIA_ARGS+=(-i "$SHARP_IMG")
    INPUT_DESC="$INPUT_DESC Input $NEXT_IDX is sharpness_compare_v3_vs_v4.png showing 1:1 native-pixel zoomed text comparisons (v3 baseline on the left vs Phase-4 v4 on the right)."
  fi

  RUBRIC_PROMPT=$(cat <<PROMPT
You are a strict, high-density Phase-4 video quality verifier auditing a composited 1080p semantic-zoom sketchnote animation generated from 4K Nano-Banana-upscaled masters with pixel-locked B&W line art and static-neighbor locking.
$INPUT_DESC

Expected Logical Section Order (1..N) from sections_plan.json:
$EXPECTED_SECTIONS

Watch the ENTIRE video continuously from 0.0s to the final frame and also inspect its audio track and the 1:1 sharpness comparison image.
Cite exact timestamps [start_s, end_s] and exact section IDs / text / visual regions for every defect you observe.
Be brutally honest and precise—do NOT overlook blurry zoomed text, upscaling typos/distortions, seam jitter/wobble, neighbor-mask halos/hand clipping, subtle no-op coloring, color snaps, or seam tone shifts.

Check EVERY one of these 12 strict Phase-4 Hard Fails (state YES or NO for ALL 12 with exact timestamps/evidence):
1. WRONG_SECTION_ORDER:
   - Did drawing violate the expected 1..N section order across sections, OR violate logical within-section order (e.g., drawing bottom icons/bullets/arrows BEFORE the section's title/header banner)?
2. WEAK_OR_MISSING_ZOOM:
   - Does EVERY section clearly zoom in (>= 1.6x, or >= 1.45x only for a single-piece wide title banner) and smoothly zoom out to the updated overview, with ZERO clipped letters, words, icons, or borders?
3. NO_OP_DRAWING_OR_COLORING:
   - Is there ANY >= 0.4s interval (leading, mid-clip, or trailing) where the hand/pen/marker moves or mimes drawing/coloring while underlying canvas ink or color does not visibly change?
4. POST_HAND_COLOR_SNAP:
   - Is ANY region colored in one wrong/different hue while the hand paints, and then abruptly snaps/changes to the target hue when the hand exits, at the Stage A/B seam, or at the zoom-out seam?
5. SEAM_BRIGHTNESS_OR_TONE_SHIFT:
   - Is there ANY visible paper brightness flash, vignette pop, OR temporal mid-clip/cross-clip background paper color drift over time (localized natural hand shadows are acceptable, global ambient paper color or brightness drift is a Hard Fail)?
6. HAND_NOT_EXITED_AT_SEAM:
   - Is the hand/pen still visible, partially clipped, or dissolving/popping away at ANY Stage A->B seam or zoom-out seam?
7. FUTURE_SECTION_LEAK:
   - Does any element from future sections k+1..N appear prematurely, or is t=0.0s pre-drawn vs the blank canvas?
8. SEVERE_TEXT_CORRUPTION:
   - Any NEW garbled/alien/misspelled letters or upscaling typos/distortions vs Input 2 (original reference sketchnote)? (Do NOT penalize source quirks/typos already literally present in Input 2.)
9. VANISHING_ELEMENTS:
   - Any drawn line, icon, arrow, or text that vanishes, drifts, or morphs later?
10. BLURRY_ZOOMED_TEXT:
    - Inspect the zoomed sec_0k_draw segments AND the 1:1 native-pixel v3-vs-v4 comparison image: is ANY zoomed text, small subtitle, label, or number visibly blurry, soft, low-res, muddy, or less sharp than Input 2 / v3, OR distorted by upscaling?
11. SEAM_OR_NEIGHBOR_JITTER:
    - Is there ANY visible pixel jump, snap, wobble, or tremor at zoom_in->StageA, StageA->StageB (B&W to color shift), StageB->zoom_out, OR any wobbling/jittering or accidental edge-hiding/clipping of already-drawn neighbor sections where the hand or polygon mask meets them during sec_0k_draw?
12. MARKER_COLOR_MISMATCH:
    - During ANY Stage-B coloring pass, does the visible plastic barrel/cap/nib color of the marker held in the hand noticeably mismatch the actual pigment color being laid down on paper (e.g. holding a black/grey/blue pen while painting yellow/green/red)?

Also score the 8 quality dimensions (0-10 each) and their arithmetic average:
1. Logical Section Order (macro 1..N + title-first within-section order)
2. Zoom Cinematography & Seam Stability (clear >=1.6x framing, smooth easing, zero clipping, zero seam flashes or pixel jumps)
3. Blank Start & Cumulative State (matches blank canvas at t=0, rock-solid neighbor locking with zero wobble or hidden neighbor edges)
4. Close-Up Hand Realism (real stroke-by-stroke drawing/coloring under nib/marker tip with matching physical marker barrel color, zero >=0.4s no-op miming, clean off-edge swaps, clean exit)
5. Upscaled Text Crispness & Fidelity (razor-sharp zoomed text, zero blurriness, zero upscaling typos vs Input 2)
6. Color & Style Fidelity (accurate hues, zero wrong-color snaps, consistent ambient paper color across the full timeline with natural hand shadow only)
7. Element Permanence (zero vanishing/shifting elements between B&W and Color or across seams)
8. Final Overview Accuracy (matches 100% of Input 2 sharp and complete)

Audio Evaluation:
- Crisp dry marker/pen scratching strictly synced to active strokes ONLY, pure digital silence during pauses, marker swaps, hand exits, zoom transitions, and overview holds—zero white noise, zero ambient room hiss, zero hum, no music/speech.
- Explicitly report AUDIO_BACKGROUND_NOISE: YES|NO (flag YES with timestamps if audible white noise, hiss, hum, or ambient noise appears when not drawing/coloring or over marker strokes).

Output Format:
- Timeline Breakdown (section-by-section timestamps)
- Hard Fail Checklist (ALL 12 flags explicitly YES/NO + AUDIO_BACKGROUND_NOISE YES/NO with timestamps & evidence)
- Detailed Findings per Dimension (1-8) + Audio
- Dimension Scores (1-8) & Arithmetic Average
- Actionable Surgical Fixes (if ANY defect found: exact section_id, [start_s, end_s], defect_type, and owner @hd-upscaler / @jitter-fixer / @builder-renderer).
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
