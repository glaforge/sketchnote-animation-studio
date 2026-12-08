# Sketchnote Animation Studio (`4K Generation` + `SVG Vector` + `Nano Banana / Gemini Omni` + `Lyria Music`)

Generate hand-drawn `4K` sketchnotes from articles/topics (`16:9`, `1:1`, and zoom-ready `9:16`) and animate any static sketchnote into `1080p` / square / vertical MP4 videos, standalone SMIL SVGs, and interactive HTML Studio players using **Nano Banana (`gemini-nano-banana-2.1`)**, **Gemini 4 Neon (`gemini-4-neon`)**, **Gemini Omni (`gemini-omni-1.2-flash`)**, **Lyria (`lyria-3.5`)**, **OpenCV / `resvg-py`**, and **FFmpeg**.

## Generate a New `4K` Sketchnote (Optional Upstream Step)

Starting from an article, URL, talk, or topic brief rather than an existing image? Follow [.agents/skills/generate-sketchnote/SKILL.md](.agents/skills/generate-sketchnote/SKILL.md) and [.agents/skills/generate-sketchnote/references/prompt_templates.md](.agents/skills/generate-sketchnote/references/prompt_templates.md) to produce pure `#FFFFFF` edge-to-edge `4K` sketchnotes with **zero typos** and zoom-ready layouts across:

- **Aspect Ratios:** `16:9` landscape (`2x2` / `3+2` / hub), `1:1` square (`2x2` / hub + 4 corners), and `9:16` vertical **2-column staggered zig-zag** (`<= 46%` card width, unlocking `1.58x–2.43x` tight zoom instead of `1.05x` stacked rows).
- **Pen & Highlight Presets:** `fineliner` or `gel-pen` `#111111` ink paired with `pastel-marker`, `fluo-marker`, or anti-flood `watercolor` washes (`>= 65%` pure `#FFFFFF` card interiors).
- **Attribution by Default:** Generated sketchnotes include **author** (in the header subtitle) and **source** URL/reference (in a compact footer pill) whenever available from the source material.
- **Customizing Content, Layout & Motifs:** You can steer every aspect of the generated sketchnote directly in your prompt or request:
  - **Content focus:** *"Focus on aspects X and Y"* or *"skip implementation history"* (the brief weights panels accordingly while keeping `75–125` crisp words).
  - **Custom panel topology:** *"Put the main topic header in the middle surrounded by 4 panels A, B, C, D"* (`LAYOUT_CENTER_HUB` keeps the central title hub `<= 36–40%` wide and each surrounding panel `<= 42–44%` wide so tight zoom still works cleanly).
  - **Visual motifs & mascots:** *"Include cats in your drawing"* or custom color accents (tucked cleanly inside panels and title flankers so `#FFFFFF` gutters stay empty).

```bash
gemini-api image "<PROMPT_V2>" \
  -m gemini-nano-banana-2.1 \
  --aspect-ratio 16:9 \
  --image-size 4K \
  --output-mime-type image/jpeg \
  -o json \
  --out inputs/my_note.jpg
uv run research/sketchnote_prompt_eval/check_sketchnote.py inputs/my_note.jpg
```

## Choose Your Animation Pipeline

1. **Approach A — SVG Vector Animation (`svg_anim/` → `results_svg/`):**
   - **What it produces:** `24fps` MP4 (`1920x1080` `16:9`, `1080x1080` `1:1`, or `1080x1920` `9:16`; `~27 MB` w/ `libx264`, `~65 MB` w/ `h264_videotoolbox`), standalone SMIL `*_animated.svg`, interactive `*_player.html` (Web Audio synth, speed/zoom/ink-only controls, live background color/image/multiply), and `results_svg/gallery.html`.
   - **Why choose it:** 100% deterministic vector strokes & cel fills over pure `#ffffff` paper (`SSIM 0.971–0.987`), sealed closed letter loops (`>= 99.9%` coverage), strict character-level LTR ordering, dual-stage badges (`1..6`), synchronized vector drawing hand with color-matched marker swaps, `-240.0 dBFS` silent audio gaps with irregular pen/marker foley, cached fast rendering (`--render-mode fast`, `--encoder auto` for macOS `h264_videotoolbox` / Linux+Windows `libx264`), **`~2.0–2.5 min`** end-to-end (`7–11` API calls, **`~$0.17–$0.27`** est. per sketchnote), and **`0` failed gates** across Gates 1–4.
2. **Approach B — Omni Phase-4 4K-Upscaled Tight Zoom (`scripts/` → `results_omni/`):**
   - **What it produces:** Live-action AI hand-drawn `1080p` `24fps` MP4 (`60–100 MB`) with natural hand shadows and textured paper grain.
   - **Why choose it:** Photorealistic overhead live-action hand and organic marker strokes, `0.0px` seam alignment (`--lock-neighbors` + `16-bit` temporal paper normalization), video-gated audio cleanup, and `0 / 12` Hard Fails in `analyze_zoom_v4.sh` (at higher Gemini Omni API time/cost).
3. **Approach C — Omni Fast Static (`scripts/` → `results/`):**
   - Full-canvas two-clip Omni baseline (`~19s`, no zoom).

## Prerequisites

- [`gemini-api`](https://aistudio.google.com/docs/cli.md) authenticated (`gemini-api whoami`)
- `ffmpeg` and `ffprobe`
- **For Approach A (`svg_anim/`):** [`uv`](https://docs.astral.sh/uv/) (`uv run` automatically provisions Python `>=3.12` + `pyproject.toml`/`uv.lock` with `cv2`, `numpy`, `scipy`, `skimage`, and `resvg_py`)
- **For Approach B / C (`scripts/`):** system `python3` (standard library only—no `pip` packages required)

## Shared `4K` Preparation (Steps 1–2)

1. **Prepare the unified `4K` master (`3840x2160` `16:9`, `2160x2160` `1:1`, or `2160x3840` `9:16`) and blank canvas:**
   - **Native `4K` Nano Banana generations (skip redundant re-upscale):** If `inputs/my_note.jpg` was generated directly via `gemini-nano-banana-2.1 --image-size 4K` (`5504x3072`, `4096x4096`, or `3072x5504`), normalize straight to `upscaled_4k_my_note.jpg` via `Lanczos` without a second Nano Banana call:
     ```bash
     # 16:9 -> 3840:2160 | 1:1 -> 2160:2160 | 9:16 -> 2160:3840
     ffmpeg -y -v error -i inputs/my_note.jpg \
       -vf "scale=3840:2160:flags=lanczos" -q:v 2 inputs_4k/upscaled_4k_my_note.jpg
     ./scripts/make_blank_canvas.sh inputs_4k/upscaled_4k_my_note.jpg inputs_4k/blank_4k_my_note.jpg
     ```
   - **Lower-resolution or non-standard inputs:** Pad to exact `16:9`, `1:1`, or `9:16`, upscale once via `gemini-nano-banana-2.1`, then scale cleanly via `Lanczos`:
     ```bash
     # Landscape 16:9 (1920x1080 output):
     ./scripts/make_blank_canvas.sh --pad-16x9 inputs/my_note.jpg inputs_4k/my_note_16x9.jpg
     # Square 1:1 (1080x1080 output):
     ./scripts/make_blank_canvas.sh --pad-1x1 inputs/my_note.jpg inputs_4k/my_note_1x1.jpg
     # Or Vertical 9:16 (1080x1920 output):
     ./scripts/make_blank_canvas.sh --pad-9x16 inputs/my_note.jpg inputs_4k/my_note_9x16.jpg

     gemini-api image \
       "Upscale and sharpen this exact hand-drawn sketchnote infographic to crystal-clear 4K resolution with razor-sharp black ink outlines, crisp legible handwritten letters, smooth anti-aliased strokes, and clean marker colors on the exact same uniform paper background. Preserve 100% of original words, spelling, punctuation, numbers, symbols, icons, colors, positions, and layout identically—do NOT change, rephrase, fix, add, or remove any text, letter, number, or doodle." \
       -m gemini-nano-banana-2.1 \
       -i inputs_4k/my_note_16x9.jpg \
       --aspect-ratio 16:9 --image-size 4K --output-mime-type image/jpeg \
       --out inputs_4k/upscaled_raw_my_note.jpg   # use --aspect-ratio 1:1 or 9:16 as needed
     ffmpeg -y -v error -i inputs_4k/upscaled_raw_my_note.jpg \
       -vf "scale=3840:2160:flags=lanczos" -q:v 2 inputs_4k/upscaled_4k_my_note.jpg   # 2160:2160 for 1:1, 2160:3840 for 9:16
     ./scripts/make_blank_canvas.sh inputs_4k/upscaled_4k_my_note.jpg inputs_4k/blank_4k_my_note.jpg
     ```
2. **Create `0.00px`-drift pixel-locked B&W `4K` master:**
   ```bash
   python3 scripts/make_pixel_locked_bw.py \
     --target inputs_4k/upscaled_4k_my_note.jpg \
     --blank inputs_4k/blank_4k_my_note.jpg \
     --out inputs_4k/bw_4k_my_note.jpg \
     --json-out inputs_4k/bw_verify_my_note.json
   ```

---

## Quickstart — Approach A: SVG Vector Animation (`svg_anim/`)

```bash
SLUG="my_note"
OUT="results_svg/$SLUG"

# 1. Plan semantic macro sections + LTR sub-items via gemini-4-neon (auto-detects 16:9, 1:1, 9:16)
uv run svg_anim/analyze_structure.py \
  --color "inputs_4k/upscaled_4k_${SLUG}.jpg" \
  --bw "inputs_4k/bw_4k_${SLUG}.jpg" \
  --blank "inputs_4k/blank_4k_${SLUG}.jpg" \
  --out-dir "$OUT" --slug "$SLUG" --model gemini-4-neon --aspect-ratio auto --workers 4

# 2. Vectorize ink, cool-slate ink, dual-stage badges, tucked fills, closed loops & LTR masks
uv run svg_anim/vectorize_sketchnote.py --slug "$SLUG"

# 3. Generate SMIL animation + synchronized vector hand/marker track
uv run svg_anim/animate_svg.py \
  --svg "$OUT/${SLUG}_structured.svg" \
  --structure-plan "$OUT/structure_plan.json" \
  --manifest "$OUT/elements_manifest.json" \
  --output-svg "$OUT/${SLUG}_animated.svg" \
  --output-timeline "$OUT/timeline.json" --fps 24

# 4. Synthesize procedural pen/marker audio + render 1080p MP4 (use --encoder libx264 for smaller files; --render-mode legacy --workers 8 for fallback) + build HTML player & gallery
uv run svg_anim/synth_audio.py \
  --timeline "$OUT/timeline.json" --manifest "$OUT/elements_manifest.json" \
  --output "$OUT/${SLUG}_audio.wav" --events-out "$OUT/audio_events.json"

uv run svg_anim/render_svg_video.py \
  --svg "$OUT/${SLUG}_structured.svg" --timeline "$OUT/timeline.json" \
  --manifest "$OUT/elements_manifest.json" --output "$OUT/${SLUG}_anim.mp4" --fps 24

uv run svg_anim/build_player.py \
  --svg "$OUT/${SLUG}_structured.svg" --timeline "$OUT/timeline.json" \
  --manifest "$OUT/elements_manifest.json" --audio-events "$OUT/audio_events.json" \
  --output "$OUT/${SLUG}_player.html"

uv run svg_anim/build_player.py --gallery --results-dir results_svg \
  --slugs 01_dss_okrs 02_ax_imperative 03_engaging_builder "$SLUG" \
  --output results_svg/gallery.html

# 5. Run all 4 automated + visual audit gates
uv run svg_anim/audit_svg_anim.py --slug "$SLUG" --gate all
```

### Retargeting Any Sketchnote to `9:16` Vertical or `1:1` Square

After running Steps 1–2 (`structure_plan.json` + `<SLUG>_structured.svg`), export a vertical `1080x1920` (`--aspect-ratio 9:16`, `--suffix _9x16`) or square `1080x1080` (`--aspect-ratio 1:1`, `--suffix _1x1`) animation, player, and MP4 without re-vectorizing:

```bash
SLUG="my_note"
OUT="results_svg/$SLUG"

uv run svg_anim/animate_svg.py \
  --svg "$OUT/${SLUG}_structured.svg" \
  --structure-plan "$OUT/structure_plan.json" \
  --manifest "$OUT/elements_manifest.json" \
  --output-svg "$OUT/${SLUG}_animated_9x16.svg" \
  --output-timeline "$OUT/timeline_9x16.json" \
  --aspect-ratio 9:16 --fps 24

uv run svg_anim/synth_audio.py \
  --timeline "$OUT/timeline_9x16.json" --manifest "$OUT/elements_manifest.json" \
  --output "$OUT/${SLUG}_audio_9x16.wav" --events-out "$OUT/audio_events_9x16.json" --sr 48000

uv run svg_anim/render_svg_video.py \
  --svg "$OUT/${SLUG}_structured.svg" --timeline "$OUT/timeline_9x16.json" \
  --manifest "$OUT/elements_manifest.json" --output "$OUT/${SLUG}_anim_9x16.mp4" --fps 24

uv run svg_anim/build_player.py \
  --svg "$OUT/${SLUG}_structured.svg" --timeline "$OUT/timeline_9x16.json" \
  --manifest "$OUT/elements_manifest.json" --audio-events "$OUT/audio_events_9x16.json" \
  --output "$OUT/${SLUG}_player_9x16.html"

uv run svg_anim/audit_svg_anim.py --slug "$SLUG" --gate anim --suffix _9x16
```

---

## Quickstart — Approach B: Omni Phase-4 Tight Zoom (`scripts/`)

```bash
# 1. Plan tight sections & 1080p crops
python3 scripts/plan_sections.py \
  --target inputs_4k/upscaled_4k_my_note.jpg \
  --blank inputs_4k/blank_4k_my_note.jpg \
  --bw inputs_4k/bw_4k_my_note.jpg \
  --max-w-frac 0.62 \
  --out-dir sections/my_note

# 2. Author sections/my_note/prompts.json and run Omni generation + clean_subclip + --lock-neighbors compositing
python3 scripts/run_phase3_pipeline.py \
  --sections-dir sections/my_note \
  --out-dir experiments_v4/final_my_note \
  --max-workers 3 --max-retries 2

# 3. Run the strict 12-gate Phase-4 sharpness & zero-jitter audit
./scripts/analyze_zoom_v4.sh \
  experiments_v4/final_my_note/output.mp4 \
  inputs_4k/my_note_16x9.jpg \
  sections/my_note \
  experiments_v4/reports/final_my_note
```

See full prompts, custom background flags (`--bg-color`, `--bg-image`, `--bg-multiply`), manual re-roll commands, and visual verification checklists in [.agents/skills/animate-sketchnote/SKILL.md](.agents/skills/animate-sketchnote/SKILL.md).

## Background Music with Lyria (`scripts/generate_music.py`)

Both pipelines support optional AI-generated instrumental background music via Google's Lyria models (`lyria-3.5` default, or `lyria-3-clip-preview` / `lyria-3-pro-preview`), either **mixed underneath** pen/brush foley (`--audio-mode mix`, `-26.0 dBFS`, default when `--music` or `--music-prompt` is passed) or **replacing** brush sounds (`--audio-mode music`, `-18.0 dBFS`). You can steer mood, tempo (BPM), genre, and instruments via `--music-prompt`:

- **Default soft background music + foley mix (no full re-render needed):**
  ```bash
  uv run svg_anim/render_svg_video.py --remux-audio-only \
    --input-video results_svg/my_note/my_note_anim.mp4 \
    --timeline results_svg/my_note/timeline.json \
    --output results_svg/my_note/my_note_anim_music_mix.mp4 \
    --music
  ```
- **Custom mood/instruments & replace brush sounds (`--audio-mode music`):**
  ```bash
  # Calm acoustic example:
  uv run svg_anim/render_svg_video.py --remux-audio-only \
    --input-video results_svg/my_note/my_note_anim.mp4 \
    --timeline results_svg/my_note/timeline.json \
    --output results_svg/my_note/my_note_anim_calm.mp4 \
    --audio-mode music \
    --music-prompt "calm felt piano, warm cello harmonics, and soft Rhodes at 74 BPM"

  # Or upbeat energetic example (during full render):
  uv run svg_anim/render_svg_video.py \
    --svg results_svg/my_note/my_note_structured.svg \
    --timeline results_svg/my_note/timeline.json \
    --manifest results_svg/my_note/elements_manifest.json \
    --output results_svg/my_note/my_note_anim_upbeat.mp4 \
    --audio-mode mix \
    --music-prompt "upbeat acoustic guitar, bright marimba, and light percussion at 115 BPM"
  ```
- **Interactive HTML Studio Player, Omni & Standalone MP4s:** Pass `--music-file <track.mp3>` (`--audio-mode mix|music`, plus optional `--embed-music` for single-file HTML) to `build_player.py` for live Foley/Music toggles, volume sliders, and local audio loading. The same `--music` / `--audio-mode` / `--music-prompt` / `--music-model` / `--music-file` / `--music-db` flags work on `synth_audio.py`, `run_phase3_pipeline.py`, `composite_zoom_video.py`, and standalone `python3 scripts/generate_music.py --video <in.mp4> --output <out.mp4>`.
- **Automatic duration fit & looping:** Tracks shorter than the video automatically trim dead boundary silence and loop with smooth equal-power `qsin` crossfades (`--music-crossfade`, default `3.0s`), plus `0.35s` fade-in and `2.5s` fade-out (`--music-fade-out`). Verify music-enabled Approach A renders with `uv run svg_anim/audit_svg_anim.py --slug my_note --gate audio --audio-mode auto`.

## Voiceover, Human Narrator Video & Captions (`svg_anim/voiceover.py`, `camera_pip.py`, `captions.py`)

- **Script Drafting with Closing CTA:** `voiceover.py draft-script` always suggests and weaves a clear **call to action (CTA)** into the final section (also surfaced as `cta_suggestion` in `vo_script.json` / `vo_script.md`).
- **0.5s Non-Voice Lead-In (Music Starts Immediately):** `animate_svg.py` (`--vo-lead-in 0.50`) and `voiceover.py assemble` (`--min-lead-in 0.50`) guarantee at least **0.50s of non-voice at the start** of TTS/voiceover videos, while Lyria background music (if enabled) begins immediately at `t = 0.0`.
- **Human Narrator Video (Intro/Outro Split + Middle Medallion, Zero Drawing Overlap):** When a real human narrator video is provided via `camera_pip.py build`, the speaker is shown prominently in a **`>= 50%` viewport split panel ONLY at the beginning (intro) and end (closing CTA)**, and as a **medallion incrustation** across middle sections (`dynamic` / `always_speaking`; `hook_outro` shows intro + CTA only; `medallion` uses medallions throughout). Zero overlap over what is being drawn in the sketchnote is strictly enforced (middle medallions skip crowded cards rather than overlapping ink, and intro/outro panels use open-half placement + automatic reframing if needed).
- **Face-Safe Captions (`--caption-preset classic` default):** `camera_pip.py` tracks exact screen-space `face_box_frac` and adjusts `captions.json` so captions **never overlap the speaker's face**, reinforced at render time in `captions.py`, `render_svg_video.py`, and `build_player.py`.

## Repository Structure

- `.agents/skills/` — Agent skills for [generate-sketchnote](.agents/skills/generate-sketchnote/SKILL.md) (4K sketchnote creation) and [animate-sketchnote](.agents/skills/animate-sketchnote/SKILL.md) (SVG & Omni animation runbook).
- `svg_anim/` — Approach A SVG vector pipeline (`analyze_structure.py`, `vectorize_sketchnote.py`, `stroke_tracer.py`, `animate_svg.py`, `hand_rig.py`, `build_hand_assets.py`, `synth_audio.py`, `build_player.py`, `render_svg_video.py`, `audit_svg_anim.py`, `assets/`).
- `results_svg/` — SVG vector outputs (`*_structured.svg`, `*_animated.svg`, `*_player.html`, `*_anim.mp4`, `audit/`), [gallery.html](results_svg/gallery.html), and [svg_exploration_report.md](results_svg/svg_exploration_report.md).
- `scripts/` — Approach B/C Omni pipeline tooling (`make_blank_canvas.sh`, `make_blank_canvas.py`, `make_pixel_locked_bw.py`, `plan_sections.py`, `clean_subclip.py`, `run_phase3_pipeline.py`, `composite_zoom_video.py`, `generate_music.py`, `analyze_zoom_v4.sh`, `analyze_zoom_v3.sh`, `analyze_zoom_video.sh`, `analyze_video.sh`).
- `inputs_4k/` & `sections/` — Unified `4K` masters (`16:9` / `1:1` / `9:16`), `0px`-drift B&W intermediates, tight section plans, overlays, cumulative states, cropped triplets, and tailored Omni `prompts.json`.
- `results_omni/` — Phase-4 Omni deliverables, `1:1` `v3 vs v4` sharpness comparisons, `6x6` contact sheets, and `phase4_report.md`.
- `inputs/` & `research/sketchnote_prompt_eval/` — Original and generated `4K` sketchnotes, Prompt Framework v2 evaluation (`prompt_spec.md`, `eval_report.md`), and `check_sketchnote.py`.

## Assets & Attribution

- **Marker Foley Sample (`svg_anim/assets/audio/freesound_757215_marker_loop.wav`):** Derived from [Freesound #757215 ("Marker on Paper")](https://freesound.org/s/757215/) by `HenKonen` (licensed under **CC0 1.0 Public Domain**), trimmed and high-pass filtered (>220 Hz) into a seamless stroke loop for `svg_anim/synth_audio.py`. Fineliner pen and paintbrush foley are synthesized purely via DSP (no external audio samples).

## License

This project is licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) file for details.

## Disclaimer

This is not an officially supported Google product. This project is not eligible for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security).
