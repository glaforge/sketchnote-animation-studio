---
name: animate-sketchnote
description: >-
  End-to-end runbook for turning any static sketchnote image into a live
  hand-drawn 1080p animation (9:16 vertical 1080x1920 by default; 16:9 and 1:1
  also supported) using deterministic SVG vector animation by default
  (svg_anim/: structured SVG, SMIL animation, interactive HTML player, and MP4
  using gemini-nano-banana-2.1, gemini-4-neon, resvg-py, and ffmpeg) with
  markers instead of watercolor, optional voiceover with classic white-on-black
  captions, and optional Lyria (lyria-3.5) instrumental background music.
  Generative Omni live-action video (scripts/: gemini-omni-1.2-flash) is
  available opt-in when explicitly requested. Use when asked to animate a
  sketchnote, create zoomed/ordered sketchnote animations, add voiceover/captions
  or background music, build interactive SVG players, or audit animation outputs.
---

# Animate Sketchnote Workflow

Follow this procedure whenever animating a sketchnote image (`<INPUT_IMG>`) under a short lowercase slug (`<SLUG>`, e.g. `04_my_notes`).

> **Starting from an article, URL, or topic instead of an existing image?** Use [generate-sketchnote](../generate-sketchnote/SKILL.md) first to generate a zoom-ready `4K` sketchnote (**2-column staggered `9:16` vertical** with **markers** by default; `16:9` or `1:1` when requested), then continue at **Step P1** below (skipping redundant Nano Banana re-upscaling).

> **Workspace Defaults (unless explicitly overridden by the user):**
> - **Animation Engine:** **SVG Vector Animation (Approach A — `svg_anim/`)**, **not Omni**. Always run Approach A by default; only use Gemini Omni (`Approach B` or `Approach C`) when the user explicitly requests Omni generative video.
> - **Aspect Ratio:** **`9:16` vertical** (`2160x3840` `4K` master → `1080x1920` video) by default; use `16:9` (`1920x1080`) or `1:1` (`1080x1080`) when requested or matching an existing landscape/square input image.
> - **Coloring Medium:** **Markers instead of watercolor** (`--fill-style marker` in Approach A for flat barrel-marker fills, marker hand rig, and dry chisel-marker foley; felt-tip markers in Approach B/C). Do **not** use `--fill-style watercolor` or watercolor brushes unless the user explicitly asks for watercolor.
> - **Captions:** **`classic` white text on black background (`--caption-preset classic`)** — `#FFFFFF` bold text on a `#090B10` (92% opacity) rounded black box with `#FFE047` active-word highlight — whenever voiceover/captions are rendered or shown in the Studio player. When a human narrator video is provided, captions MUST **never overlap the speaker's face**.
> - **Narration Script CTA & `0.5s` Non-Voice Lead-In:** Always suggest/include a **closing call to action (CTA)** when drafting a narration script (`voiceover.py draft-script` or manual scripts), and enforce at least **`0.50s` of non-voice at the beginning** of TTS/voiceover videos (`--vo-lead-in 0.50` / `--min-lead-in 0.50`) while **Lyria background music (if any) starts immediately at `t = 0.0`**.
> - **Human Narrator Video (`camera_pip.py`):** When a video with a real human narrator is provided, display the speaker in a **prominent split panel (`>= 50%` of the viewport surface) ONLY at the beginning (intro/hook) and end (closing CTA)** of the video, and use the **medallion incrustation** across middle sections. The incrustation MUST **never overlap what is being drawn in the sketchnote** (skip middle medallions on crowded cards rather than overlapping ink), the **narrator must stay clearly visible during the closing CTA**, and **captions must stay strictly off the speaker's face**.

## Prerequisites Check

Verify CLI tools and auth (and `uv` environment for Approach A SVG Vector Animation; `uv sync` or `uv run` automatically provisions Python `>=3.12` + `uv.lock` packages):

```bash
gemini-api whoami && command -v ffmpeg ffprobe python3 uv
uv run python -c "import cv2, numpy, scipy, skimage, resvg_py; print('svg_anim uv ok')"
```

## Animation Engine (Default: Approach A — SVG) & Audio / Music Options

**Default directly to Approach A — SVG Vector Animation (`svg_anim/`)** whenever the user does not explicitly ask for Gemini Omni. Do **not** switch to or prompt for Omni unless the user specifically requests live-action Omni generative video (`Approach B` or `Approach C`):

| Approach | Engine & Outputs | Typical Time & Cost | Strengths & Trade-offs |
|---|---|---|---|
| **Approach A (Default) — SVG Vector Animation** (`svg_anim/` → `results_svg/`) | `gemini-nano-banana-2.1` (`4K`) + `gemini-4-neon` + `uv run` (`cv2`, `resvg-py`, `ffmpeg`) → `1080p` MP4 (`~27 MB` w/ `libx264`, `~65 MB` w/ `h264_videotoolbox`), standalone SMIL `*_animated.svg`, & interactive `*_player.html` / `gallery.html` | **`~2.0–2.5 min`**, **`7–11` API calls**, **`~$0.17–$0.27`** est. | **Default pipeline.** 100% deterministic; zero AI hallucinations/color snaps; strict LTR character order; closed loops (`>= 99.9%`); pure `#ffffff` default or custom `--bg-color` / `--bg-image` / `--bg-multiply`; synchronized vector hand + barrel marker swaps (`--fill-style marker`); `-240 dBFS` silent gaps; voiceover + `classic` white-on-black captions; cached fast renderer + macOS `h264_videotoolbox` / Linux+Windows `libx264`. |
| **Approach B (Opt-In — Omni Only) — Omni Phase-4 4K Tight Zoom** (`scripts/` → `results_omni/`) | `gemini-nano-banana-2.1` (`4K`) + `gemini-omni-1.2-flash` (`1080p` sub-clips) + `gemini-4-neon` micro-audits + `ffmpeg` → `1080p` MP4 (`60–100 MB`) | Longer multi-clip generation + audit/reroll cycle; higher Omni API cost | Use only when user explicitly asks for Omni. Photorealistic live-action human hand, natural soft hand shadows, real textured paper grain, organic marker audio; passes `0 / 12` Hard Fails with `--lock-neighbors` & `0.0px` seams. |
| **Approach C (Opt-In — Omni Only) — Omni Fast Full-Canvas Static** (`scripts/` → `results/`) | `gemini-nano-banana-2.1` + 2× `10s` `gemini-omni-1.2-flash` (`blank -> bw -> color`) → `1080p` MP4 (`~19s`) | Lowest Omni cost (`2` video + `1–2` image calls) | Use only when user explicitly asks for fast static Omni. Locked overhead framing with no section zooming. |

### Audio & Lyria Background Music Options

Both Approach A and Approach B/C support AI-generated instrumental background music via [generate_music.py](../../../scripts/generate_music.py) (`lyria-3.5` by default; also `lyria-3-clip-preview` / `lyria-3-pro-preview`), automatically fitted to exact video duration (silences trimmed + equal-power `qsin` crossfade looping when shorter than the video, plus smooth `0.35s` fade-in and `2.5s` fade-out):

| Mode (`--audio-mode`) | What You Hear | Default Loudness | When to Use |
| :--- | :--- | :--- | :--- |
| **`foley`** (default) | Dry fineliner & chisel-marker brush foley only (`-240 dBFS` pauses) | Procedural foley | Pure tactile ASMR drawing sound without music. |
| **`mix`** (auto-selected when `--music` / `--music-prompt` / `--music-file` is passed) | Lyria instrumental track blended cleanly underneath pen/brush foley | `-26.0 dBFS` music + foley | Best default when user wants background music while keeping drawing strokes audible. |
| **`music`** | Lyria instrumental track only (replaces pen/brush foley) | `-18.0 dBFS` music | Clean musical showcase for social clips, slides, or silent-brush exports. |

- **Customizing music style:** Users can pass any mood, tempo, genre, or instrumentation via `--music-prompt "..."` (e.g., *"upbeat acoustic guitar and marimba at 115 BPM"*, *"calm felt piano and soft cello, minimalist ambient"*), or omit `--music-prompt` to use Lyria's soft, warm studio instrumental default (Section 5 of [references/prompts.md](./references/prompts.md)).

All verbatim Omni prompts, `prompts.json` schemas, and Lyria music prompt recipes live in [references/prompts.md](./references/prompts.md).

---

## Shared `4K` Preparation (Required for Both Approach A & Approach B)

### Step P1 — Normalize to Exact `9:16` (Default), `16:9`, or `1:1`, Prepare Unified `4K` Master, & Synthesize Blank Canvas

1. **Choose path based on whether `<INPUT_IMG>` is already a native `4K` Nano Banana generation** (e.g., `3072x5504` `9:16` default, `5504x3072` `16:9`, or `4096x4096` `1:1` created via [generate-sketchnote](../generate-sketchnote/SKILL.md)):
   - **Shortcut for native `4K` Nano Banana outputs (skip redundant re-upscaling):** Scale directly via deterministic `Lanczos` to the unified `4K` master (`2160x3840` for `9:16` default, `3840x2160` for `16:9`, or `2160x2160` for `1:1`), then skip to sub-step 3:
     ```bash
     # 9:16 (default) -> 2160:3840 | 16:9 -> 3840:2160 | 1:1 -> 2160:2160
     ffmpeg -y -v error -i "<INPUT_IMG>" \
       -vf "scale=2160:3840:flags=lanczos" -q:v 2 "inputs_4k/upscaled_4k_<SLUG>.jpg"
     ```
   - **Standard path for lower-resolution or non-standard inputs:** Pad `<INPUT_IMG>` cleanly to exact `9:16` (`0.5625`, default), `16:9` (`1.777778`), or `1:1` (`1.0`) so zoom seams have zero aspect stretch, then upscale ONCE with `gemini-nano-banana-2.1`:
     ```bash
     # 9:16 vertical portrait (default):
     ./scripts/make_blank_canvas.sh --pad-9x16 "<INPUT_IMG>" "inputs_4k/<SLUG>_9x16.jpg"
     # Or 16:9 landscape:
     ./scripts/make_blank_canvas.sh --pad-16x9 "<INPUT_IMG>" "inputs_4k/<SLUG>_16x9.jpg"
     # Or 1:1 square:
     ./scripts/make_blank_canvas.sh --pad-1x1 "<INPUT_IMG>" "inputs_4k/<SLUG>_1x1.jpg"
     ```
2. *(Standard path only)* Upscale ONCE to a unified `4K` master using `gemini-nano-banana-2.1` (`--image-size 4K`) with the faithful upscale prompt from [references/prompts.md](./references/prompts.md), then scale cleanly to exact `2160x3840` (`9:16` default), `3840x2160` (`16:9`), or `2160x2160` (`1:1`) via `Lanczos`:
   ```bash
   UPSCALE_PROMPT="..." # Copy Section 1 prompt from references/prompts.md
   gemini-api image "$UPSCALE_PROMPT" \
     -m gemini-nano-banana-2.1 \
     -i "inputs_4k/<SLUG>_9x16.jpg" \
     --aspect-ratio 9:16 \
     --image-size 4K \
     --output-mime-type image/jpeg \
     --out "inputs_4k/upscaled_raw_<SLUG>.jpg"   # use --aspect-ratio 16:9 or 1:1 as needed
   ffmpeg -y -v error -i "inputs_4k/upscaled_raw_<SLUG>.jpg" \
     -vf "scale=2160:3840:flags=lanczos" -q:v 2 "inputs_4k/upscaled_4k_<SLUG>.jpg"   # 3840:2160 for 16:9, 2160:2160 for 1:1
   ```
   *(Never upscale `start`, `bw`, and `end` crops independently—all downstream steps MUST share this unified `4K` coordinate system.)*
3. **Visual gate:** Inspect `inputs_4k/upscaled_4k_<SLUG>.jpg` against `<INPUT_IMG>` with `read_file` to verify crisp ink and **zero** altered letters, numbers, or invented text.
4. Generate the matching `4K` blank paper canvas (`seed=42`, luma grain `8`; matching `2160x3840`, `3840x2160`, or `2160x2160`):
   ```bash
   ./scripts/make_blank_canvas.sh "inputs_4k/upscaled_4k_<SLUG>.jpg" "inputs_4k/blank_4k_<SLUG>.jpg"
   ```

### Step P2 — Generate & Verify `0.00px`-Drift Pixel-Locked B&W `4K` Master

Generate `inputs_4k/bw_4k_<SLUG>.jpg` deterministically from `upscaled_4k_<SLUG>.jpg` using [make_pixel_locked_bw.py](../../../scripts/make_pixel_locked_bw.py) (`best_shift == [0, 0]`, `ink_MAE <= 12.0`):

```bash
python3 scripts/make_pixel_locked_bw.py \
  --target "inputs_4k/upscaled_4k_<SLUG>.jpg" \
  --blank "inputs_4k/blank_4k_<SLUG>.jpg" \
  --out "inputs_4k/bw_4k_<SLUG>.jpg" \
  --json-out "inputs_4k/bw_verify_<SLUG>.json"
```

Inspect `inputs_4k/bw_4k_<SLUG>.jpg` via `read_file` and verify `best_shift == [0, 0]` in `bw_verify_<SLUG>.json`. *(Optional for Approach A if you already have `sections/<SLUG>/sections_plan.json` from Step B1—otherwise Step A1 creates `structure_plan.json` directly.)*

---

## Approach A (Default): SVG Vector Animation Pipeline (`svg_anim/` → `results_svg/`)

All commands in Approach A MUST use `uv run` (automatically using Python `>=3.12` + `uv.lock` with OpenCV, NumPy, SciPy, scikit-image, `resvg-py`). Default outputs land in `results_svg/<SLUG>/`.

### Step A1 — Semantic Macro & Sub-Item Planning (`analyze_structure.py`)

Run [analyze_structure.py](../../../svg_anim/analyze_structure.py) using `gemini-4-neon` (pass `--sections-plan "sections/<SLUG>/sections_plan.json"` if macro sections already exist, or omit it to plan macro sections + sub-items from scratch; `--aspect-ratio auto|9:16|16:9|1:1` defaults to `auto`, mapping `9:16 -> 1080x1920` by default on vertical inputs, `16:9 -> 1920x1080`, and `1:1 -> 1080x1080` when `0.85 <= w/h <= 1.15`):

```bash
OUT_SVG="results_svg/<SLUG>"
uv run svg_anim/analyze_structure.py \
  --color "inputs_4k/upscaled_4k_<SLUG>.jpg" \
  --bw "inputs_4k/bw_4k_<SLUG>.jpg" \
  --blank "inputs_4k/blank_4k_<SLUG>.jpg" \
  --out-dir "$OUT_SVG" \
  --slug "<SLUG>" \
  --model gemini-4-neon \
  --aspect-ratio auto \
  --workers 4
```

- Run Gate 1 structure check and inspect `$OUT_SVG/structure_overlay.png` via `read_file`:
  ```bash
  uv run svg_anim/audit_svg_anim.py --slug "<SLUG>" --gate structure
  ```
- **Aspect & zoom criteria (`issues == []`):**
  - Confirm section `1` is the title/central hub and sub-items follow title-first / LTR order.
  - **`9:16` Portrait (Default):** Left and right columns in 2-column staggered layouts MUST stay separated into distinct macro sections (never merged across the vertical gutter). When a narrow column card has `bw <= 0.54 * canvas_w`, `compute_zoom_box_1920` lowers `effective_min_w_frac` from `0.52` to `0.40`, unlocking **`1.58x–2.43x` tight zoom** and diagonal horizontal+vertical camera pans (versus `~1.05x` on full-width stacked layouts).
  - **`16:9` & `1:1`:** Body sections satisfy `cw/W <= 0.62` (`>= 1.61x` zoom; `1:1` body sections also fit within `<= 62%` height). Wide unsplit banners (`order == 1`) allow `<= 0.68` or `min(1.0, (ink_bw + 24)/W)` when `ink_bw > 0.64 * W`.

### Step A2 — Direct-4K Vectorization, Closed-Loop Sealing & LTR Reveal Masks (`vectorize_sketchnote.py`)

Run [vectorize_sketchnote.py](../../../svg_anim/vectorize_sketchnote.py) (which invokes [stroke_tracer.py](../../../svg_anim/stroke_tracer.py)) directly on `upscaled_4k_<SLUG>.jpg`. It auto-detects `9:16` (`1080x1920`, default), `16:9` (`1920x1080`), and `1:1` (`1080x1080`, recording `"aspect_ratio": "1:1"` in `elements_manifest.json`) from `structure_plan.json` or image dimensions. Default background is pure white (`#ffffff`); override optionally with `--bg-color "#f5efe6"`, `--bg-image <path>`, and `--bg-multiply`:

```bash
uv run svg_anim/vectorize_sketchnote.py --slug "<SLUG>"
```

- Run Gate 2 vector fidelity audit and visually inspect `$OUT_SVG/audit/rendered_vs_orig.png`, `diff_5x.png`, `detail_crop_1.png`, `detail_crop_2.png`, and `closed_loops_crop.png` via `read_file`:
  ```bash
  uv run svg_anim/audit_svg_anim.py --slug "<SLUG>" --gate vector
  ```
- Verify: `SSIM_white_norm >= 0.96`, `ink_reveal_coverage_pct >= 99.8%`, closed glyphs (`'e'`, `'P'`, `'D'`, `'o'`, `'p'`) seal cleanly, cool-slate chromatic ink (`(AX)`, `PROPENSITY`, `EFFICACY`, etc.) renders solidly in `_ink`, and enclosed white-on-dark badges render solid Stage A digits in `_ink` with `_white_overlays` separated cleanly for Stage B.

### Step A3 — Choreography, Live Drawing Hand (Markers Default) & Standalone SMIL SVG (`animate_svg.py`)

Build `timeline.json` and the standalone interactive SMIL SVG `<SLUG>_animated.svg` via [animate_svg.py](../../../svg_anim/animate_svg.py) + [hand_rig.py](../../../svg_anim/hand_rig.py) (hand assets live under `svg_anim/assets/hand_opt3`, generated by [build_hand_assets.py](../../../svg_anim/build_hand_assets.py); `_hand_screen_scale` automatically adapts across aspect ratios: `0.62` for `9:16`, `0.90` for `16:9`, `0.72` for `1:1`). **Always default to `--fill-style marker` (barrel markers instead of watercolor)**—only pass `--fill-style watercolor` if explicitly requested by the user. Pass `--no-hand` to omit the drawing hand, `--voiceover-sections "$OUT_SVG/vo_sections.json"` to pace sections to voiceover narration, or `--aspect-ratio 9:16` / `--aspect-ratio 1:1` to retarget an existing structured SVG (using `--suffix _9x16` / `--suffix _1x1` on `audit_svg_anim.py`; `1:1` retargeting uses `min_w = 620.0`):

```bash
uv run svg_anim/animate_svg.py \
  --svg "$OUT_SVG/<SLUG>_structured.svg" \
  --structure-plan "$OUT_SVG/structure_plan.json" \
  --manifest "$OUT_SVG/elements_manifest.json" \
  --output-svg "$OUT_SVG/<SLUG>_animated.svg" \
  --output-timeline "$OUT_SVG/timeline.json" \
  --fill-style marker \
  --fps 24
```

### Step A4 — Procedural Dry Pen & Chisel Marker Audio (`synth_audio.py`), Optional Voiceover/Captions (`voiceover.py`, `captions.py`) & Lyria Music (`scripts/generate_music.py`)

Synthesize the `48kHz` geometry-driven pen & chisel-marker foley track (`audio_events.json` + `.wav`) via [synth_audio.py](../../../svg_anim/synth_audio.py) (always using `--fill-style marker` by default—markers instead of watercolor; optionally pass `--ink-sample` / `--fill-sample` to substitute real recorded marker WAVs; only pass `--fill-style watercolor` if explicitly requested):

```bash
uv run svg_anim/synth_audio.py \
  --timeline "$OUT_SVG/timeline.json" \
  --manifest "$OUT_SVG/elements_manifest.json" \
  --output "$OUT_SVG/<SLUG>_audio.wav" \
  --events-out "$OUT_SVG/audio_events.json" \
  --fill-style marker \
  --sr 48000
```

- **Adding Voiceover, Human Narrator Video & Burned-In / Live Captions (`svg_anim/voiceover.py`, `svg_anim/camera_pip.py`, `svg_anim/captions.py`):**
  1. **Draft script with closing CTA:** Run `voiceover.py draft-script` (or draft directly for the narrator) and **always suggest/include a clear call to action (CTA) at the end** (`cta_suggestion` + final section).
  2. **Synthesize TTS or edit human recording & pace with `0.50s` lead-in:** Run `voiceover.py tts` (or `edit-recording`), re-run Step A3 (`animate_svg.py`) with `--voiceover-sections "$OUT_SVG/vo_sections.json"` (which enforces `--vo-lead-in 0.50` so there is at least **half a second of non-voice at the start** while Lyria music starts right at `t = 0.0`), then run `voiceover.py assemble` (which also enforces `--min-lead-in 0.50`) to produce `$OUT_SVG/vo_track.wav`, `$OUT_SVG/captions.json`, `captions.srt`, and `captions.vtt`.
  3. **Human narrator video (`camera_pip.py build`):** When a real human narrator video is provided, run `uv run svg_anim/camera_pip.py build --video <speaker.mp4> --timeline "$OUT_SVG/timeline.json" --vo-sections "$OUT_SVG/vo_sections.json" --captions "$OUT_SVG/captions.json" --cam-mode dynamic` (default `dynamic`, or `always_speaking` / `hook_outro`). By default this displays the speaker in a **prominent split panel (`>= 50%` viewport surface) ONLY at the beginning (intro) and end (closing CTA)**, uses the **non-overlapping medallion incrustation** in the middle sections (strictly never overlapping what is being drawn in the sketchnote — skipped cleanly on crowded cards and never popping in mid-pan; intro/outro panels use open-half placement + automatic reframing if needed), keeps the **speaker clearly visible through the closing CTA**, tracks exact screen-space `face_box_frac`, and automatically shifts `captions.json` `anchor_y_frac` so **captions never overlap the speaker's face** (pass `--camera-pip "$OUT_SVG/camera_pip.json"` to `render_svg_video.py` and `build_player.py` for render-time face-avoidance as well).
  4. **Default Caption Style — `classic` (White Text on Black Background):** Always pass `--caption-preset classic` (bold `#FFFFFF` text on a `#090B10` 92% opacity rounded black background box with `#FFE047` active-word highlight) to `render_svg_video.py` and `build_player.py` (and `studio_server.py`) unless the user explicitly asks for `sketchnote`, `shorts_pop`, or `none`.
- **Adding Lyria Background Music (here or directly in Step A5):** Pass `--music` (uses default soft instrumental prompt in `mix` mode) or customize with:
  - `--audio-mode {foley,mix,music}` (`mix` blends music at `-26.0 dBFS` under foley; `music` replaces foley at `-18.0 dBFS`)
  - `--music-prompt "<mood, tempo, instruments>"` (wrapped automatically with strictly-instrumental + duration/loop guidance; pass `--music-prompt-raw` to send verbatim)
  - `--music-model {lyria-3.5,lyria-3-pro-preview,lyria-3-clip-preview}` (default `lyria-3.5`)
  - `--music-file <path>` (reuse an existing MP3/WAV/OGG/M4A track without calling Lyria)
  - `--music-db <dBFS>`, `--music-crossfade <sec>` (default `3.0s` equal-power `qsin` loop after trimming dead boundary silence), `--music-fade-out <sec>` (default `2.5s`, paired with `0.35s` fade-in)
  - Persists `<SLUG>_music_raw.mp3`, `<SLUG>_music_fitted.{wav,mp3}`, and `music_meta*.json` alongside the output.

### Step A5 — Render `1080p` MP4, Interactive Studio Player & Gallery (`render_svg_video.py`, `build_player.py`)

1. Render the deterministic `24fps` CFR MP4 (`1080x1920` for `9:16` default, `1920x1080` for `16:9`, `1080x1080` for `1:1`, read automatically from `timeline.json`) with cached static backdrops, `5K` pan/zoom canvas, dirty-rect incremental masks, hold-frame deduplication, synchronized hand/marker tracking (`--fill-style marker` default), `rgb24` piping, optional burned-in **`classic` white-on-black captions (`--caption-preset classic`)**, and `48kHz` `aac` audio via [render_svg_video.py](../../../svg_anim/render_svg_video.py):
   ```bash
   # Standard marker foley render (append --voiceover "$OUT_SVG/vo_track.wav" --captions "$OUT_SVG/captions.json" --caption-preset classic when VO/captions exist, and/or --music / --audio-mode mix|music --music-prompt "..."):
   uv run svg_anim/render_svg_video.py \
     --svg "$OUT_SVG/<SLUG>_structured.svg" \
     --timeline "$OUT_SVG/timeline.json" \
     --manifest "$OUT_SVG/elements_manifest.json" \
     --output "$OUT_SVG/<SLUG>_anim.mp4" \
     --fill-style marker \
     --fps 24

   # Fast audio-only music swap / mood iteration without re-rendering video frames:
   uv run svg_anim/render_svg_video.py --remux-audio-only \
     --input-video "$OUT_SVG/<SLUG>_anim.mp4" \
     --timeline "$OUT_SVG/timeline.json" \
     --output "$OUT_SVG/<SLUG>_anim_music.mp4" \
     --audio-mode mix \
     --music-prompt "calm felt piano and gentle plucked acoustic guitar, cozy studio mood"
   ```
   - `--render-mode {fast,legacy}` (default `fast`): uses single-process cached backdrops + dirty-rect masks (~`30–48s` per sketchnote). Pass `--render-mode legacy --workers 8` for full per-frame `resvg_py` rendering.
   - `--encoder {auto,videotoolbox,libx264}` (default `auto`): selects Apple Silicon `h264_videotoolbox` on macOS when available (low CPU thermal load, `~65 MB`) and `libx264` on Linux/Windows; pass `--encoder libx264` on macOS as well when smaller `~27 MB` files are preferred.
2. Build the self-contained interactive HTML Studio player (`*_player.html` with viewport bound via `aspect-ratio: __OUT_W__ / __OUT_H__` for `9:16`, `16:9`, and `1:1`; defaulting to `--fill-style marker` and `--caption-preset classic` when captions exist) and update `results_svg/gallery.html` via [build_player.py](../../../svg_anim/build_player.py) (`--gallery` auto-detects `9:16`, `16:9`, and `1:1` badges plus `_player_9x16.html` / `_anim_9x16.mp4` and `_player_1x1.html` / `_anim_1x1.mp4` variant buttons; pass `--slugs` whenever including new slugs):
   ```bash
   # Optional: pass --voiceover "$OUT_SVG/vo_track.wav" --captions "$OUT_SVG/captions.json" --caption-preset classic and/or --music-file "$OUT_SVG/<SLUG>_music_fitted.mp3" --audio-mode mix (plus --embed-music for single-file self-contained HTML):
   uv run svg_anim/build_player.py \
     --svg "$OUT_SVG/<SLUG>_structured.svg" \
     --timeline "$OUT_SVG/timeline.json" \
     --manifest "$OUT_SVG/elements_manifest.json" \
     --audio-events "$OUT_SVG/audio_events.json" \
     --fill-style marker \
     --output "$OUT_SVG/<SLUG>_player.html"

   uv run svg_anim/build_player.py \
     --gallery \
     --results-dir results_svg \
     --slugs 01_dss_okrs 02_ax_imperative 03_engaging_builder "<SLUG>" \
     --output results_svg/gallery.html
   ```

### Step A6 — Full 4-Gate Automated & Visual Verification (`audit_svg_anim.py`)

Run all four gates (`structure`, `vector`, `anim`, `audio`) via [audit_svg_anim.py](../../../svg_anim/audit_svg_anim.py) (pass `--audio-mode auto` when checking music-enabled renders, or `--suffix _music` if auditing a music variant):

```bash
uv run svg_anim/audit_svg_anim.py --slug "<SLUG>" --gate all --audio-mode auto
```

- **Mandatory visual gate:** Inspect `$OUT_SVG/audit/contact_sheet.png`, `frame_first.png`, `frame_last.png`, `section_progression.png`, `ltr_progression.png`, `custom_bg_check.png`, `audio_audit.png`, and any slug-specific grids (e.g., `ax_and_badges_check.png`) directly via `read_file`.
- **Pass criteria (`issues == []` across all 4 gates):**
  - Gate 1 (Structure): `0` clipped ink, valid tight zoom ratios.
  - Gate 2 (Vector): `SSIM_white_norm` crisp, `ink_reveal_coverage_pct >= 99.8%`, sealed closed loops.
  - Gate 3 (Animation & Video): `first_vs_white == 1.0`, `last_vs_svg >= 0.99`, `ltr_violation_count == 0`, custom `#f5efe6` + multiply paper check passing, clean hand tracking & exit (`contact_sheet.png` uses `(360, 360)` tiles for `1:1`, `(480, 270)` for `16:9`, and `(270, 480)` for `9:16`).
  - Gate 4 (Audio): in `foley` mode, silent pauses `silent_rms_dbfs <= -200` (`-240.0 dBFS`), irregular ink transients (`>3kHz` brightness), `fill_mod_peak_ratio_gt2hz < 8.0` (no steam-train periodicity); in `mix`/`music` modes (`--audio-mode auto|mix|music`), stereo 48kHz AAC, `-36 <= overall_rms_dbfs <= -10`, `peak_dbfs <= -0.3`, `fade_out_drop_db >= 6.0`, and audible foley lift in `mix` mode.

---

## Approach B (Opt-In — Omni Only): Omni Phase-4 4K Tight Zoom & Zero-Jitter Pipeline (`scripts/` → `results_omni/`)

> Only run Approach B if the user explicitly asks for Gemini Omni generative video (otherwise use **Approach A — SVG Vector Animation** above).

Start from Steps **P1–P2** (`inputs_4k/upscaled_4k_<SLUG>.jpg`, `inputs_4k/blank_4k_<SLUG>.jpg`, `inputs_4k/bw_4k_<SLUG>.jpg`), using system `python3` (stdlib-only).

### Step B1 — Plan Tight Semantic Sections & Export `1080x1920` (`9:16` Default) or `1920x1080` (`16:9`) Crops

1. Run [plan_sections.py](../../../scripts/plan_sections.py) with `--aspect-ratio auto` (auto-resolves `9:16 -> 1080x1920` on vertical `9:16` masters, or `16:9 -> 1920x1080` on landscape) and `--max-w-frac 0.62` (passing `--hint` to split mega-wide headers or tall multi-block columns into logical sub-sections; note `composite_layer` preserves existing completed ink strokes across feathered polygon borders):
   ```bash
   python3 scripts/plan_sections.py \
     --target "inputs_4k/upscaled_4k_<SLUG>.jpg" \
     --blank "inputs_4k/blank_4k_<SLUG>.jpg" \
     --bw "inputs_4k/bw_4k_<SLUG>.jpg" \
     --aspect-ratio auto \
     --max-w-frac 0.62 \
     --out-dir "sections/<SLUG>"
   ```
2. Re-verify per-section B&W alignment across every crop:
   ```bash
   python3 scripts/make_pixel_locked_bw.py \
     --target "inputs_4k/upscaled_4k_<SLUG>.jpg" \
     --blank "inputs_4k/blank_4k_<SLUG>.jpg" \
     --out "inputs_4k/bw_4k_<SLUG>.jpg" \
     --plan "sections/<SLUG>/sections_plan.json" \
     --verify-only \
     --json-out "inputs_4k/bw_verify_<SLUG>.json"
   ```
3. **Zoom & Visual gate:** Inspect `sections/<SLUG>/sections_overlay.jpg`, `state_01..0N.jpg`, and every `sec_0k_end.jpg` via `read_file`.
   - Confirm section `1` is the main title banner or central mindmap hub, followed by logical/numbered flow (`1..N`).
   - Confirm `cw/W <= 0.62` (`>= 1.61x` zoom; `<= 0.68` / `>= 1.47x` allowed ONLY for an unsplit wide single-piece title banner) with `>= 15px` ink margins and zero clipped letters/icons.
   - If adjusting `polygon_1000` vertices in `sections/<SLUG>/sections_plan.json`, re-render deterministically with `--render-only`.

### Step B2 — Author Per-Section `prompts.json` & Run Surgical Sub-Clip Pipeline

1. Write `sections/<SLUG>/prompts.json` following the schema in [references/prompts.md](./references/prompts.md) so every section (`1..N`) specifies:
   - Exact **within-section title-first order** (banner/header first, then numbered/top-to-bottom items).
   - Exact **locked hues** AND **matching physical felt-tip marker barrel/cap/nib color** for every stroke (always felt-tip markers instead of watercolor brushes, so a blue marker never lays down yellow ink, nor a black marker green ink).
   - **Constant ambient paper background tone** throughout (allowing natural localized hand shadows without global paper darkening or warm/white shift).
   - Already-colored neighbor fragments locked completely untouched, and one consistent right hand entering/exiting cleanly off bottom-right (`"5s"`–`"6s"` default; `"7s"`–`"8s"` allowed for dense 4–5 color Stage-B passes, verifying `0.0px` `stageA->stageB` seam registration and sharpness).
2. Run [run_phase3_pipeline.py](../../../scripts/run_phase3_pipeline.py) (`--lock-neighbors` enabled by default), which generates `-m gemini-omni-1.2-flash` `1080p` clips, runs [clean_subclip.py](../../../scripts/clean_subclip.py) + `gemini-4-neon` micro-audits (`no_op_air_coloring`, `wrong_color_then_snap`, `marker_barrel_hue_mismatch`, `logical_title_first_order`, `hand_exited_cleanly`), cleanly cuts `>= 0.40s` no-op intervals, re-rolls failing stages, stitches, and composites:
   ```bash
   RUN_DIR="experiments_v4/final_<SLUG>"
   python3 scripts/run_phase3_pipeline.py \
     --sections-dir "sections/<SLUG>" \
     --out-dir "$RUN_DIR" \
     --max-workers 3 \
     --max-retries 2
   ```
3. **Inspection & manual re-roll (`clean_subclip.py` / `--reroll`):**
   - Inspect every `CLEANED_BY_CUT` sub-clip's `stage*_strip.png` via `read_file` to verify zero hand teleports.
   - To manually clean a sub-clip or force re-roll a failing stage with tighter negative color/marker-barrel locks:
     ```bash
     python3 scripts/clean_subclip.py "$RUN_DIR/sec_0k/stageB.mp4" \
       --start-img "sections/<SLUG>/sec_0k_bw.jpg" \
       --target-img "sections/<SLUG>/sec_0k_end.jpg" \
       --stage B \
       --cut-out "$RUN_DIR/sec_0k/stageB_cleaned.mp4" \
       --json-out "$RUN_DIR/sec_0k/stageB_clean.json" \
       --strip-out "$RUN_DIR/sec_0k/stageB_strip.png"

     python3 scripts/run_phase3_pipeline.py \
       --sections-dir "sections/<SLUG>" \
       --out-dir "$RUN_DIR" \
       --prompts-json "$RUN_DIR/prompts_reroll.json" \
       --max-workers 2 --max-retries 2 \
       --reroll sec_02:B sec_04:B
     ```

### Step B3 — Composite Master Video (Exact Alignment + Ink-Safe Neighbor Lock + Temporal Paper Norm)

If re-compositing manually from cleaned `sec_*/stitched.mp4` clips, run [composite_zoom_video.py](../../../scripts/composite_zoom_video.py):

```bash
# 9:16 (default): --width 1080 --height 1920 | 16:9: --width 1920 --height 1080
python3 scripts/composite_zoom_video.py \
  --sections-dir "sections/<SLUG>" \
  --width 1080 --height 1920 \
  --clips "$RUN_DIR"/sec_*/stitched.mp4 \
  --output "$RUN_DIR/output.mp4" \
  --summary-json "$RUN_DIR/meta.json" \
  --seam-audit "$RUN_DIR/seam_audit.json" \
  --jitter-audit "$RUN_DIR/jitter_audit.json" \
  --lock-neighbors
```

- Uses exact `u=1` `round(...)` + `crop_ref` seam locking (`0.0 px` shift), existing-ink-protected `--lock-neighbors` dilation, `2 fps` temporal + `16-bit` `rgb48be`/`gbrp16le` **`flags=bilinear` + `clip(...,0,65535)`** paper normalization, and video-synchronized audio denoising + activity gating (`highpass` + adaptive `afftdn` + `amultiply`, opt out via `--no-audio-clean`). Pass `--music` (or `--audio-mode mix|music`, `--music-prompt "..."`, `--music-file <path>`) to mix or replace foley with Lyria background music (also supported on `run_phase3_pipeline.py` and standalone `python3 scripts/generate_music.py --video <in.mp4> --output <out.mp4>` for Approach C). When burning voiceover captions onto Omni videos, default to **`classic` white text on black background (`--caption-preset classic`)**.

### Step B4 — Strict 12-Gate Sharpness & Zero-Jitter Audit (`analyze_zoom_v4.sh`)

1. Run [analyze_zoom_v4.sh](../../../scripts/analyze_zoom_v4.sh) ([analyze_zoom_v3.sh](../../../scripts/analyze_zoom_v3.sh) and [analyze_zoom_video.sh](../../../scripts/analyze_zoom_video.sh) remain available for legacy comparisons):
   ```bash
   ./scripts/analyze_zoom_v4.sh \
     "$RUN_DIR/output.mp4" \
     "inputs_4k/upscaled_4k_<SLUG>.jpg" \
     "sections/<SLUG>" \
     "$RUN_DIR/report"
   ```
2. **Mandatory visual gate:** Inspect `$RUN_DIR/report/contact_sheet.png` (`6x6`), `frame_first.png`, `frame_last.png`, all 4 transition seam strip grids (`seam_strip_zoom_in_end.png`, `seam_strip_stage_seam.png`, `seam_strip_zoom_out_start.png`, `seam_strip_overview_hold.png`), `sharpness_compare_v3_vs_v4.png` (`1:1` crop), and `gemini_analysis.md` directly via `read_file`.
3. **Pass criteria:** **0 / 12 Hard Fails** (`WRONG_SECTION_ORDER`, `WEAK_OR_MISSING_ZOOM`, `NO_OP_DRAWING_OR_COLORING`, `POST_HAND_COLOR_SNAP`, `SEAM_BRIGHTNESS_OR_TONE_SHIFT`, `HAND_NOT_EXITED_AT_SEAM`, `FUTURE_SECTION_LEAK`, `SEVERE_TEXT_CORRUPTION`, `VANISHING_ELEMENTS`, `BLURRY_ZOOMED_TEXT`, `SEAM_OR_NEIGHBOR_JITTER`, `MARKER_COLOR_MISMATCH`), `AUDIO_BACKGROUND_NOISE = NO`, `max_seam_shift_mag_px == 0.0`, `max_seam_dRGB <= 3`, `midclip_max_paper_rgb_delta <= 4`, and `clipped_ink = NONE`.
4. If any section triggers a Hard Fail or visible defect, surgically `--reroll sec_0k:A|B` and re-run Step B4.

---

## Approach C (Opt-In — Omni Only): Omni Fast Full-Canvas Static Pipeline (`1080p`, ~19s)

Use only when the user explicitly requests fast static Gemini Omni video instead of Approach A (SVG):

1. Pad to `9:16` (default; or `16:9` for landscape inputs), synthesize `inputs/blank_<SLUG>.jpg`, and strip color fills with `gemini-nano-banana-2.1` using the Mode 2 B&W fallback prompt in [references/prompts.md](./references/prompts.md).
2. Run full-canvas Stage 1 (`10s`: `blank -> bw`) and Stage 2 (`10s`: `bw -> final`, felt-tip markers) using the Mode 2 prompts from [references/prompts.md](./references/prompts.md).
3. Trim Stage 1 cleanly after hand exit (e.g., `end=9.50`, `offset=9.375`) and stitch with a 3-frame `0.125s` `xfade` (prompts in [references/prompts.md](./references/prompts.md)).
4. *(Optional Lyria music)* Mix or replace audio on the stitched MP4 without re-encoding video:
   ```bash
   python3 scripts/generate_music.py \
     --video "<output.mp4>" \
     --output "<output_music.mp4>" \
     --audio-mode mix \
     --music-prompt "upbeat acoustic guitar and marimba, cheerful explainer mood"
   ```
5. Verify with `./scripts/analyze_video.sh <output.mp4> inputs_4k/<SLUG>_9x16.jpg <report_dir>` (or `inputs/<SLUG>_16x9.jpg` for landscape) and `read_file` on `contact_sheet.png`, `frame_first.png`, `frame_last.png`.
