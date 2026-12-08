---
name: generate-sketchnote
description: >-
  Generate hand-drawn 4K sketchnote infographics from articles, URLs, or topic
  briefs using gemini-nano-banana-2.1, defaulting to zoom-friendly 2-column
  staggered 9:16 vertical layouts (16:9 landscape and 1:1 square also supported)
  with fineliner or gel pen linework and marker highlight presets (pastel-marker
  default, fluo-marker alternative; markers instead of watercolor), ready for
  animate-sketchnote.
---

# Generate Sketchnote Workflow

Follow this procedure whenever creating a new `4K` hand-drawn sketchnote image from an article, URL, talk, or topic brief—optimized for crisp legibility, pure `#FFFFFF` digital canvas purity, and seamless animation via [animate-sketchnote](../animate-sketchnote/SKILL.md).

All reusable Prompt Framework v2 blocks and worked templates live in [references/prompt_templates.md](./references/prompt_templates.md).

## Prerequisites Check

```bash
gemini-api whoami && command -v ffmpeg ffprobe uv
```

---

## Step 1 — Distill Source Content into a Structured Brief

Read the source article/URL/notes carefully and distill it into a sketchnote-ready brief before writing any image prompt (incorporating any user overrides from **User Customization & Creative Overrides** below):

1. **Metadata & Mandatory Attribution (When Available):** Extract the exact title (without decorative quotation marks), **author name/handle** (plus publication + date when known), and **source attribution** (clean display URL, talk/book title, or site name). **Always include both the author and source on the sketchnote whenever available** (author in the header subtitle line, source in the compact footer pill—omit only if unavailable or explicitly opted out by the user).
2. **Section Count:** Choose **4 to 6 logical sections**:
   - `9:16` Vertical **(Default)**: **4 to 6** compact cards arranged in **2 alternating columns** (never full-width stacked rows).
   - `16:9` Landscape: **4** (`2x2`), **5** (`3+2` or hub + 4), or **6** (`3x2`) sections.
   - `1:1` Square: **4** quadrant/corner sections (or **5** with a central hub + 4 corner clusters).
3. **Concise Sketchnote Density (`75–125` total words):**
   - `2–4` words per section heading.
   - `2–3` short punchy bullets or micro-diagram labels per section (`3–8` words per line).
   - Avoid dense multi-sentence prose—cramped text causes glyph collisions and reduces SVG readability.
4. **Concrete Visual Metaphor per Section:** Pair each section with an unmistakable hand-drawn doodle or micro-diagram (icons, mini-charts, `3 -> 1` box flows, brackets, timelines, directional arrows). If the user requests a recurring motif or mascot (e.g., `"include cats in your drawing"`), weave it natively into these section doodles and title flankers.
5. **Verbatim Spelling Lock List:** Collect every exact proper noun, author name/handle, source URL, metric, date, code token, and technical term that must appear word-for-word with zero invented facts or altered capitalization.

---

## User Customization & Creative Overrides

Users can steer **content, layout, drawing style/motifs, and downstream animation music** directly in their request. Apply user preferences explicitly while keeping all `#FFFFFF` purity, `0`-typo, and tight-zoom SVG invariants intact:

| Customization Axis | Example User Requests | How to Apply Safely in Prompt v2 / v2.1 |
| :--- | :--- | :--- |
| **Content Focus & Framing** | *"Focus on aspects X and Y"*, *"Skip the history section"*, *"Target executives vs engineers"* | Weight 60–80% of panels toward X and Y, omit off-focus sections, and keep total density at `75–125` words so lettering remains crisp. |
| **Custom Layout Topology** | *"Put the main topic header in the middle surrounded by 4 panels A, B, C, D"*, *"Make it a timeline / comparison / mindmap"* | Use `LAYOUT_CENTER_HUB` (central title emblem `<= 36–40%` width surrounded by 4 corner/radial panels `01`..`04` `<= 42–44%` width each) or map panels explicitly while preserving `>= 6%` `#FFFFFF` gutters and `>= 4%` outer margins. In `animate-sketchnote`, `analyze_structure.py` still detects the central title hub as Section `1` and zooms `>= 1.6x` into each surrounding panel. |
| **Visual Motifs & Mascots** | *"Be sure to include cats in your drawing"*, *"Use space/rocket metaphors"*, *"Hand-drawn flowchart icons"* | Incorporate the requested motif as expressive `#111111` ink characters/props **inside** card doodles and flanking the title banner—never scattered loose in `#FFFFFF` gutters (which would bloat section bounding boxes). |
| **Pen, Medium & Color Palette** | *"Gel pen + fluo markers"*, *"Use teal and amber accents"* | **Default to markers instead of watercolor**: `fineliner` + `pastel-marker` (or `fluo-marker` / `gel-pen`), or substitute custom light/high-luminance hex accents (`>= 78%` lightness behind `#111111` text) keeping `>= 65%` untouched `#FFFFFF` card interiors. Only use `watercolor` washes if the user explicitly asks for watercolor. |
| **Animation, Captions & Lyria Music** | *"Animate with calm acoustic guitar music"* or *"Add voiceover narration"* | Forward the user's audio preference (`foley`, `mix`, or `music`), style/mood/instrument cues (`--music-prompt`), marker fill default (`--fill-style marker`), and default **`classic` white text on black background captions (`--caption-preset classic`)** directly to Step 7 / [animate-sketchnote](../animate-sketchnote/SKILL.md). |

---

## Step 2 — Choose Aspect Ratio & Zoom-Ready Layout Blueprint

Default to **`9:16` vertical** (2-column staggered zig-zag) whenever the user has not specified an aspect ratio; use `16:9` or `1:1` only when explicitly requested:

| Aspect Ratio | Best Use Case | 4K Master Target | Layout Blueprint |
| :--- | :--- | :--- | :--- |
| **`9:16`** (Vertical — **Default**) | YouTube Shorts, Reels, TikTok, mobile-first explainers | `2160x3840` (`1080x1920` video) | **2-column staggered zig-zag S-curve path** (compact top title emblem `<= 62%` width, then `4–6` compact cards `<= 44–46%` width alternating left/right with a continuous `>= 8%` center `#FFFFFF` gutter and curved cross-gutter arrows `01 -> 02 -> 03 -> 04 -> 05 -> 06`). |
| **`16:9`** (Landscape) | Presentations, YouTube, widescreen docs | `3840x2160` (`1920x1080` video) | Compact centered header (`<= 65%` width, flanked by corner doodles + 1-line subtitle) + `2x2`, `3+2`, `3x2`, or central-hub + radial clusters with `>= 6%` pure `#FFFFFF` gutters + compact source pill. |
| **`1:1`** (Square) | LinkedIn, X, Instagram feeds | `2160x2160` (`1080x1080` video) | Compact top title banner (`<= 62%` width) + `2x2` quadrant cards or central hub + 4 corner clusters (each `<= 44–45%` width, `<= 40–42%` height) with `>= 6%` `#FFFFFF` cross-gutters + compact footer pill. |
| **Custom `CENTER_HUB`** | Any AR (`9:16` default, `16:9`, `1:1`) when user requests centered title + 4 surrounding panels | Matches target AR (`2160x3840`, `3840x2160`, `2160x2160`) | Prominent **central topic header hub** (`<= 36–40%` width) flanked by small doodles, surrounded by **4 corner/radial panels** (`01` top-left, `02` top-right, `03` bottom-left, `04` bottom-right; each `<= 42–44%` width) separated by `>= 6%` pure `#FFFFFF` cross-gutters + outward/clockwise arrows (`LAYOUT_CENTER_HUB`). |

### Critical `9:16` Anti-Stacking Rule

**NEVER** stack full-width horizontal cards (`w > 50%`) vertically one below another on `9:16`! Full-width stacked cards lock camera framing to `cw/W ~ 0.95` (`1.05x` zoom—almost static). Using the **2-column staggered zig-zag layout** keeps body cards at `<= 44–46%` width (`max_w <= 0.52`), unlocking **`1.58x–2.43x` tight zoom** and smooth horizontal + vertical diagonal camera pans in `animate-sketchnote`.

---

## Step 3 — Choose Pen & Highlight Medium Preset

**Always use markers instead of watercolor by default** (`fineliner` + `pastel-marker` is the clean default):

- **Ink Pen (`#111111`):**
  - **`fineliner` (Default):** Crisp, uniform `0.5mm` Micron architectural linework with closed outlines. Best overall precision and SVG stroke tracing.
  - **`gel-pen`:** Smooth, slightly richer/bolder jet-black stroke. Pairs especially well with `fluo-marker` on bold graphics.
- **Highlight Medium (Use Markers — Not Watercolor):**
  - **`pastel-marker` (Default):** Stabilo-style flat pastel chisel-tip swipes (`#BAE6FD`, `#BBF7D0`, `#FEF08A`, `#FECACA`, `#E9D5FF`) behind banners, badges, subheadings, and icons.
  - **`fluo-marker`:** Vibrant fluorescent chisel-tip accents (`#FEF04A`, `#67E8F9`, `#A3E635`, `#FDA4AF`) for energetic underlines, pills, and icon pops without obscuring `#111111` text.
  - **`watercolor` *(Opt-in only — do NOT use by default)*:** Only use if the user explicitly requests watercolor; when overridden, use soft translucent pastel washes (`#C7E8FA`, `#CCF5DC`, `#FEF4B8`, `#FDD5D5`, `#EBD9FC`) strictly obeying the **Anti-Flood Rule** below.

---

## Step 4 — Assemble Prompt Framework v2

Combine the modular blocks from [references/prompt_templates.md](./references/prompt_templates.md) while enforcing these proven v2/v2.1 anti-defect rules:

1. **Pure `#FFFFFF` Edge-to-Edge Canvas + `>= 4%` Outer Margins:** Zero paper grain, zero cream/beige tint, zero shadows, zero vignette, zero 3D tilt, and zero physical desk/pens/hands. Keep an uninterrupted `>= 4%` empty `#FFFFFF` margin along all four frame edges (no card borders, arrows, doodles, or pills in that outer `4%` band).
2. **Marker Highlight Discipline (& Anti-Flood Rule):** Default to clean flat chisel-tip marker swipes (`pastel-marker` or `fluo-marker` — never watercolor unless explicitly requested). Keep card interiors pure `#FFFFFF` (`>= 65%` untouched `#FFFFFF` inside every card) with highlights localized behind badges, titles, underlines, and icons so `#111111` text keeps `~21:1` contrast and SVG vectorizes cleanly. *(If the user explicitly requests watercolor, apply translucent washes ONLY as `< 25%`-of-card, `<= 18%`-of-canvas, `L >= 78%` localized puddles—never flood entire cards.)*
3. **No Banner Quotes & No Micro-HTML Inside Icons:**
   - Never draw decorative quotation marks (`"..."`) around the main title banner text.
   - Never ask for tiny multi-line HTML/code snippets inside decorative monitor/screen icons; specify clean `{}` braces, simple progress bars, or abstract lines so zero micro-typos occur inside illustrations.
4. **Explicit Diagram Geometry & Inner Padding:**
   - For aggregation or split diagrams (`3 -> 1`, `N -> 1`, `1 -> N`), describe exact box counts and flow direction (e.g., `"THREE stacked small input squares on the left with arrows converging into ONE unified square on the right"`).
   - Keep `>= 15px` (at `4K`) internal whitespace inside card borders around right-aligned labels, route cross-row arrows cleanly inside `#FFFFFF` gutters, and tuck decorative stars/sparkles inside or beside cards (never scattered across gutters).
   - **Delimiter hygiene (v2.1):** Separate prompt bullet items using **newlines or semicolons** instead of `|` characters so the model never echoes trailing `|` glyphs into card text.
5. **Attribution Placement:** Place the **author** (and publication/date if known) in the header subtitle line, and the **source** URL/reference in a compact footer pill above the `4%` bottom margin whenever available. Include both verbatim in `VERBATIM SPELLING LOCK`.

---

## Step 5 — Generate the 4K Sketchnote

Run `gemini-nano-banana-2.1` at `4K` and capture JSON output so you retain `response_id` for optional surgical repair:

```bash
gemini-api image "<PROMPT>" \
  -m gemini-nano-banana-2.1 \
  --aspect-ratio "9:16" \
  --image-size 4K \
  --output-mime-type image/jpeg \
  -o json \
  --out "inputs/<NN>_<slug>.jpg"
# Use --aspect-ratio "16:9" or "1:1" only when explicitly requested.
```

*(Typical native `4K` outputs from `gemini-nano-banana-2.1` are `3072x5504` for `9:16` default, `5504x3072` for `16:9`, and `4096x4096` for `1:1`.)*

---

## Step 6 — Visual + Quantitative QA Gate & Conversational Repair

1. **Visual Inspection (`read_file`):** Inspect `inputs/<NN>_<slug>.jpg` directly via `read_file`:
   - Verify **0 typos, 0 garbled words, 0 clipped labels, and 0 unintended quotes or `|` artifacts** against your `VERBATIM SPELLING LOCK` list.
   - Verify **author and source attribution** are visibly present and spelled accurately whenever available from the input material.
   - Verify crisp `#111111` ink, accurate icon/diagram flow directions (`3 -> 1`, etc.), and clean `>= 4%` white outer margins.
2. **Quantitative Purity & Layout Check (`check_sketchnote.py`):**
   ```bash
   uv run research/sketchnote_prompt_eval/check_sketchnote.py "inputs/<NN>_<slug>.jpg"
   ```
   Confirm:
   - Border median RGB `>= 252` and border `>= 250` `>= 90%` (pure `#FFFFFF` outer margins).
   - Global `>= 250` `>= 65%` (cards are not flooded with background tint/watercolor).
   - High ink contrast (`~20:1–21:1`).
   - On `9:16`: body `max_w <= 0.52` and `wide>52% == 0` (confirms genuine 2-column separation with a clear center `#FFFFFF` gutter).
3. **Repair Strategy:**
   - **Layout & aesthetics already excel, only 1–3 small text/icon glitches:** Use conversational surgical repair with `--previous-interaction-id <RESPONSE_ID>` from Step 5 (see template in [references/prompt_templates.md](./references/prompt_templates.md)):
     ```bash
     gemini-api image "<SURGICAL_FIX_PROMPT>" \
       -m gemini-nano-banana-2.1 \
       --previous-interaction-id "<RESPONSE_ID>" \
       --aspect-ratio "9:16" \
       --image-size 4K \
       --output-mime-type image/jpeg \
       -o json \
       --out "inputs/<NN>_<slug>.jpg"
     ```
   - **Structural issue (flooded card fills, stacked `9:16` rows, tight `< 4%` margins):** Tighten the Prompt v2 constraints and re-run a fresh one-shot generation.

---

## Step 7 — Handoff to `animate-sketchnote`

Once `inputs/<NN>_<slug>.jpg` passes Step 6, animate it using [animate-sketchnote](../animate-sketchnote/SKILL.md):

1. **Skip Redundant Nano Banana Re-Upscaling:** Because `gemini-nano-banana-2.1 --image-size 4K` already produced a native `4K` image (`3072x5504` for `9:16` default, `5504x3072` for `16:9`, or `4096x4096` for `1:1`), **do NOT run Nano Banana upscaling a second time**. Normalize deterministically with `ffmpeg` Lanczos straight to the unified `4K` master resolution:
   ```bash
   SLUG="<NN>_<slug>"
   # 9:16 (default) -> 2160:3840 | 16:9 -> 3840:2160 | 1:1 -> 2160:2160
   ffmpeg -y -v error -i "inputs/${SLUG}.jpg" \
     -vf "scale=2160:3840:flags=lanczos" -q:v 2 "inputs_4k/upscaled_4k_${SLUG}.jpg"
   ./scripts/make_blank_canvas.sh "inputs_4k/upscaled_4k_${SLUG}.jpg" "inputs_4k/blank_4k_${SLUG}.jpg"
   python3 scripts/make_pixel_locked_bw.py \
     --target "inputs_4k/upscaled_4k_${SLUG}.jpg" \
     --blank "inputs_4k/blank_4k_${SLUG}.jpg" \
     --out "inputs_4k/bw_4k_${SLUG}.jpg" \
     --json-out "inputs_4k/bw_verify_${SLUG}.json"
   ```
2. Proceed directly to **Approach A (Default — SVG Vector Animation, `svg_anim/`)** (`analyze_structure.py` auto-detects `9:16`, `16:9`, and `1:1` -> `vectorize_sketchnote.py` -> `animate_svg.py` with `--fill-style marker` default -> `synth_audio.py` -> `render_svg_video.py` -> `build_player.py` -> `audit_svg_anim.py --gate all`). Use **Approach B (`scripts/`, Omni Phase-4 tight zoom)** only if the user explicitly asks for Omni generative video.
3. **Optional Voiceover, Captions & Lyria Background Music:** When adding voiceover and captions via `svg_anim/voiceover.py`, **always default to `--caption-preset classic`** (white text on black background). If the user asked for background music (or specified a mood, tempo, or instruments), pass `--audio-mode mix|music` and `--music-prompt "<mood, tempo, instruments>"` to `render_svg_video.py` (or `--remux-audio-only` on an existing MP4), `composite_zoom_video.py` / `run_phase3_pipeline.py`, or `scripts/generate_music.py --video`. See [animate-sketchnote](../animate-sketchnote/SKILL.md) for all audio and caption options.
