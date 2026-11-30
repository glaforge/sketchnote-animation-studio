# Sketchnote Live-Drawing Animation: Prompt Research & Round-1 Candidates

**Target model:** `gemini-omni-1.2-flash`
**Goal:** Produce 100% universal, sketchnote-agnostic prompts that animate static hand-drawn sketchnotes as if drawn live by a real human hand—starting from a completely blank page and ending on an exact, legible, full-color match of the target sketchnote with zero text morphing, zero fade-ins/pop-ins, zero color drift, and zero camera movement.

---

## 1. Gemini Omni 1.2 Flash Technical Constraints & Schema Findings

Verified against `gemini-api video --schema` and current Veo/Omni prompting practice:

1. **No deprecated XML/bracket role tags:** Never use `<FIRST_FRAME>`, `<LAST_FRAME>`, or `<IMAGE_REF_0>`. Always refer to attached images in plain natural language (e.g., *"the provided reference image"*, *"the first input image showing the blank paper starting frame"*, *"the second input image showing the completed sketchnote ending frame"*).
2. **Task semantics in `generation_config.video_config.task`:**
   - `image_to_video`: *"Generates video from one or two source images. The first image defines the starting frame, and the optional second image defines the ending frame."*
   - `reference_to_video`: *"Generates video using reference media (such as images or video)."*
   - **Critical Track A implication:** When passing only ONE image (`-i sketchnote.jpg`), default auto-task or `image_to_video` biases the model to treat that single image as **t=0 (the starting frame)**—causing `first_vs_ref_ssim > 0.7` failures! Track A must therefore combine strong natural-language end-frame anchoring with explicit testing of `generation_config.video_config.task = "reference_to_video"` vs auto-task.
3. **Duration limits:**
   - Single-Image mode (`Track A`): **3s–15s** (default `10s`; `15s` provides extra stroke budget for dense sketchnotes like `02_ax_imperative.jpg`).
   - First+Last Frame Interpolation (`Track B`): **3s–10s hard max** (`>10s` fails validation). Always use `"duration": "10s"` for complex sketchnotes to maximize stroke budget.
4. **Aspect ratio (`16:9` / `9:16` only):** `VideoResponseFormat` supports only `16:9` and `9:16` (not `4:3`). See Section 3 for handling `01_dss_okrs.jpg` (`4:3`).
5. **Timing, negative constraints, and audio:**
   - Supports both natural-language pacing and bracketed timecodes (e.g., `[0-1s]`, `[1-5s]`).
   - Supports inline hard-rule negative constraints (avoid vague keyword dumps; pair positive physical action with explicit prohibitions like *"zero crossfading, zero opacity fades, zero camera cuts"*).
   - Supports explicit diegetic audio cues (e.g., *"soft marker scratching on paper, strictly no music, no dialogue"*), which prevents the model from hallucinating corporate background music or voiceover.

---

## 2. Web Research Synthesis & Failure-Mitigation Patterns

Cross-model literature for I2V whiteboard/sketchnote timelapses (Google Veo 3/3.1, Gemini Omni, Kling, Runway Gen-3/Gen-4) converges on seven high-leverage prompting patterns:

| Failure Mode | Root Cause in Diffusion Video Models | Prompt Mitigation Pattern |
|---|---|---|
| **Fade-ins / Dissolves / Pop-ins** | When start=blank and end=full, pixel-interpolation takes the shortest mathematical path: linear opacity blending or sudden block reveals. | **Physical causation rule:** Demand that *every* mark enters strictly beneath the moving tip of the pen/marker; forbid opacity fades, cross-dissolves, digital wipes, and ink appearing ahead of the pen tip. |
| **Text Morphing & "Alien Glyphs"** | Models treat small text as high-frequency texture and continuously warp pixels between frames; re-describing text in the prompt worsens hallucinations. | **Never describe content; lock typography:** Explicitly command literal, crisp, stroke-by-stroke lettering matching the target sketchnote's exact wording, spelling, and placement, plus an **ink-drying permanence rule** (once drawn, letters stay frozen and never shimmer or mutate). |
| **Color Drift & Paper Bleaching** | Unanchored paper tone drifts toward pure `#FFFFFF` or shifts hue; marker fills bleed over outlines when drawn simultaneously with text. | **Two-pass ink-then-color choreography + canvas lock:** Specify matching paper tone/grain throughout, black fineliner outlines and lettering first, followed by colored marker fills strictly inside existing borders. |
| **Disappearing Doodles / Ghosting** | Attention shifts to a new quadrant and drops earlier drawn elements unless reminded of persistence. | **Explicit permanence constraint:** *"Ink dries immediately upon contact and remains 100% opaque, fixed, and untouched for the remainder of the video."* |
| **Camera Cuts, Pans, or Zoom Drift** | Cinematic training priors inject slow push-ins or cutaways during multi-phase actions. | **Front-loaded camera lock:** Open the very first sentence with *"Single continuous, unbroken static overhead top-down shot from a locked tripod"* and reinforce *"zero camera movement, zero zooming, zero panning, zero scene cuts"*. |
| **Hand Teleportation / Bad Anatomy / Blocking Final Frame** | Rapid jumping across quadrants breaks wrist continuity; ending too late leaves the hand covering the finished sketch. | **Single continuous hand + spatial sweep + clean exit:** Specify one realistic right hand entering from the side/bottom edge, sweeping systematically across the page, switching pens naturally, and lifting cleanly off-frame in the final ~0.8s. |
| **Unwanted Music or Voiceover** | Video-with-audio models default to upbeat explainer music or narration unless given a concrete sonic target. | **Diegetic isolation trick:** Specify *"Diegetic audio only: crisp, soft physical pen and marker scratching against paper"* followed by *"Strictly no background music, no soundtrack, no voiceover, no dialogue."* |

---

## 3. Visual Profile of the 3 Target Sketchnotes & Stress Points

Direct inspection of all three uploaded sketchnotes reveals sharp structural differences that any universal prompt must survive:

### `01_dss_okrs.jpg` (`1024x764`, ~4:3)
- **Layout:** Radial mind-map centered on a rainbow-outlined cloud (`"DSS OKRs"`) with three curved color-coded branches leading to ribbon banners (`O1 · ACTIVATE AGENTS & DEVELOPERS`, `O2 · RETAIN AGENTS & DEVELOPERS`, `O3 · HUMAN + AI ACCELERATED OPERATIONS`), callout clouds/boxes, and numbered `KR 1.1`–`KR 3.4` items with small colorful icons.
- **Background & Colors:** Pure bright white paper (`~#FFFFFF`), vibrant primary/secondary marker palette (cyan/blue, teal/green, warm amber/orange, rainbow title letters, subtle colored halo borders around clouds).
- **Specific Stress Points:**
  1. **4:3 Aspect Ratio vs 16:9 Output:** Passing raw 4:3 directly into a `16:9` request risks top/bottom cropping (which would slice `O1` or `KR 3.1`/`KR 3.4`). Track B cleanly solves this via `01_dss_okrs_16x9.jpg` horizontal white-margin padding; Track A should test how `01` behaves under `16:9` and flag any edge clipping.
  2. **Edge-hugging text & placeholders:** Right-edge text reaches the margin; bracketed tokens (`[XX]%`, `P0/P1`, `10+`, `#1`) easily deform under motion interpolation.
  3. **Original image quirks (do not blame prompt):** Slight edge cropping near `"operating pro"`, `"while imprc"`, `"via alw"`, and duplicate `"KR 3.3"` label already exist in the source JPEG.

### `02_ax_imperative.jpg` (`1024x571`, ~16:9) — *Hardest Stress Test*
- **Layout:** Dense **3-column editorial sketchnote grid** separated by thin straight divider lines, topped by a wide header banner (`"THE AGENT EXPERIENCE (AX) IMPERATIVE"` + `"UX -> DX -> AX"`) and anchored at the bottom by a yellow/orange takeaway bar. Packed with pie charts (`90%`, `80%`, `50%+`), 5-stage lifecycle diagram, 2x3 `"6 RULES OF AgX DESIGN"` grid, 2x2 `"CONCRETE ROADMAP"` icon cards, `"DevAx Continuous Evaluation Loop"`, speech bubbles, and robot cartoons.
- **Background & Colors:** Warm cream textured paper (`~#FAF6EC`), navy-blue/black crisp ink, muted steel-blue banners, warm amber/orange highlights.
- **Specific Stress Points:**
  1. **Extreme micro-text density:** Over 150 small words and technical tokens (`text/markdown`, `/llms.txt`, `SKILL.md`, `AGENTS.md`, `ISO-8601`, `snake_case`, `1-3 page goldilocks sweet spot`) at ~8–12px height. At `720p`, any crossfade, hand smear, or pixel morph turns small labels into illegible glyphs. Requires fast, crisp, decisive timelapse stroke pacing and zero post-draw shimmer.
  2. **Warm cream paper consistency:** Must NOT bleach to pure white mid-video; Track B's sampled cream canvas prevents global brightness flicker.

### `03_engaging_builder.jpg` (`1024x571`, ~16:9) — *Round-1 Primary Benchmark*
- **Layout:** **Central hub + 4-quadrant grid** separated by thin cross-dividers. Center card reads `"ENGAGING THE 'BUILDER'"` in bold 3D-shaded block letters with a builder+robot mascot pair; surrounded by `THE BUILDER PERSONA` (top-left), `THE "BUILDER-FRIENDLY" CLOUD` (top-right, plus bridge crossing the divider), `THE HURDLES TO GRADUATION` (bottom-left), and `THE DevReL STRATEGY` (bottom-right).
- **Background & Colors:** Warm off-white/cream paper (`~#FDF9F0`), rich comic-style marker fills (sky blue, golden orange, kelly green, coral/pink donut, skin tones, yellow hardhat).
- **Specific Stress Points:**
  1. **Rich color shading & outlined block titles:** Multi-tone block letters (`ENGAGING` blue, `"BUILDER"` orange-gold) and colored character illustrations require strict **ink-outline first, color-fill second** sequencing to avoid mid-clip color drift or watercolor bleeding.
  2. **4-quadrant topology:** Needs a clear spatial flow (e.g., center anchor/header or top-left to bottom-right sweep) so one single hand covers all quadrants continuously without teleporting.
  3. **Original source typo (do not alter/penalize):** Bottom-right reads `"Nutrtious Content"` in the source image; prompts must insist on *literal* reproduction without "fixing" or mutating source text.

---

## 4. Track A (Single-Image Mode) — Round-1 Universal Prompt Candidates

Usage: Pass **ONLY** `-i <sketchnote.jpg>` (zero preprocessing). Copy the exact prompt text inside the code block into `prompt.txt`.

### Candidate S1: Natural-Language End-Frame Lock + Physical Stroke Choreography
*Design rationale:* Maximizes natural-language clarity for default auto-task (or `10s`/`15s` tests) by unambiguously overriding the single-image start-frame bias right in sentences 1–2, enforcing an ink-then-color physical build, strict permanence, and a clean hand exit.

```text
Single continuous, unbroken static overhead top-down shot looking straight down at a flat sheet of drawing paper on a table, captured from a locked tripod with even soft studio lighting and zero camera movement, zero zooming, and zero scene cuts. The provided reference image shows the exact completed hand-drawn sketchnote that must appear at the very end of the video. At the opening frame, the paper is completely blank and empty, matching the exact paper color, grain, framing, and proportions of the reference image. Immediately, a single realistic human right hand holding a fine-tip black drawing pen enters smoothly from the lower edge and rapidly draws the entire sketchnote in a brisk, continuous speed-sketching timelapse. Moving systematically across the page, the black pen draws all borders, divider lines, banner outlines, icons, arrows, and handwritten words stroke by stroke directly beneath the moving pen tip, reproducing every word, letter, spelling, number, and doodle from the reference image faithfully without inventing, altering, or omitting anything. Once every black ink line and label is drawn onto the paper, the ink dries instantaneously and stays 100% crisp, opaque, stationary, and locked in place with zero shimmering, drifting, disappearing, or text morphing. The hand then switches to colored felt-tip markers and smoothly fills in the exact colored banners, shapes, icons, and highlights from the reference image using rapid marker strokes, preserving all original hues cleanly inside the black outlines. Ink and color never fade in, dissolve, wipe, or pop in ahead of the pen tip—every detail appears strictly where the physical marker touches the paper. In the final moment, the hand lifts smoothly away and exits the frame completely, leaving the motionless, exact completed sketchnote matching the reference image. Audio: Diegetic sound only—soft, crisp physical pen and marker scratching smoothly on paper in sync with each stroke; strictly no background music, no voiceover, and no dialogue.
```

### Candidate S2: Structured Timecoded Ink-Then-Color Build (`reference_to_video` Optimized)
*Design rationale:* Designed explicitly to test `generation_config.video_config.task = "reference_to_video"` (as well as auto-task A/B comparison) using Veo/Omni `[start-end]` timecode pacing to prevent rushed endings, mid-clip stalls, or simultaneous fade-ins across multiple regions. *(Note: For `15s` single-image experiments, scale the four time windows proportionally to `[0-1s]`, `[1-8.5s]`, `[8.5-13.5s]`, `[13.5-15s]`.)*

```text
Locked-off, single continuous static top-down overhead shot of a flat sheet of paper under even, shadow-free studio lighting. No camera pan, no zoom, no shake, and no cuts. The attached image is the exact final sketchnote target—use its layout, exact typography, spelling, line weights, paper tone, and color palette with zero alterations or added embellishments.

[0-0.8s] The video opens on completely blank, unmarked paper matching the exact paper tone and framing of the attached image, with no pre-drawn marks or shadows.
[0.8-5.8s] A single realistic human hand holding a black fineliner enters from the bottom-right and works in a fast, continuous timelapse, drawing the primary title banner, structural dividers, containers, icons, arrows, and all handwritten text stroke by stroke in a natural left-to-right, top-to-bottom progression. Every letter and line appears strictly under the moving pen tip; zero fade-ins, zero dissolves, zero magic pop-ins. All completed ink stays 100% opaque, sharp, and permanently fixed on the paper.
[5.8-9.2s] Holding colored markers matching the attached image, the same hand rapidly colors and shades inside the drawn banners, icons, and accents with realistic directional marker strokes. All black outlines and small text remain razor-sharp, legible, and completely unchanged without color bleed or text morphing.
[9.2-10.0s] The hand finishes the final highlight stroke, lifts cleanly off the page, and exits the frame entirely, leaving the finished sketchnote 100% complete, crisp, and identical to the attached image.

Audio: Diegetic sound only—crisp, realistic dry marker and fineliner scratching on paper matching the rapid drawing rhythm. Strictly no music, no soundtrack, no speech, and no dialogue.
```

---

## 5. Track B (First+Last Frame Interpolation) — Round-1 Universal Prompt Candidates

Usage: Pass `-i <blank_canvas.jpg> -i <sketchnote.jpg>` with `"duration": "10s"` (10s max limit for 2-image interpolation).

### Candidate I1: Physical Anti-Dissolve Hand-Drawing Choreography
*Design rationale:* Since Track B anchors both Frame 0 and Frame N, Omni's biggest failure mode is taking a ghostly crossfade/morph shortcut between them. Candidate I1 attacks crossfading directly with hard physical causality rules, strict ink-first/color-second layering, and literal spelling preservation.

```text
Single continuous, unbroken static overhead top-down camera shot, locked firmly on a tripod with constant soft lighting, zero camera movement, zero zooming, and zero scene cuts. The first input image shows the completely blank paper starting frame, and the second input image shows the exact completed hand-drawn sketchnote ending frame. Animate a crisp, realistic speed-drawing timelapse bridging from the blank first image to the exact finished sketchnote in the second image through genuine physical drawing—never by crossfading, dissolving, wiping, or morphing pixels into view. Immediately after the opening moment, a single realistic human right hand with natural anatomy holding a black fineliner pen enters smoothly from the bottom edge and rapidly sketches the entire black-ink structure stroke by stroke: first the central or top title and main structural dividers, then moving systematically section by section across the canvas to draw every box, banner outline, arrow, icon, and handwritten word. Every single line and letter appears strictly where the moving pen tip physically contacts the paper, matching the exact spelling, letter shapes, proportions, and coordinates of the second image without warping or hallucinating characters. Once drawn, every stroke dries instantly and remains 100% opaque, sharp, and fixed on the page—nothing fades, flickers, shifts, or disappears. In the final third of the sequence, the hand switches smoothly to colored markers and applies the exact vibrant colors, shading, and highlights from the second image cleanly within the existing black outlines. Before the clip ends, the hand lifts and exits completely out of frame so the closing moment holds cleanly on the exact completed second image. Audio: Diegetic sound only—soft, crisp pen and marker strokes scratching gently across paper; strictly no music, no ambient score, no voiceover, and no dialogue.
```

### Candidate I2: Timecoded Section-by-Section Build + Marker Audio
*Design rationale:* Breaks the 10-second interpolation budget into explicit `[start-end]` stages so the model allocates enough time for dense handwriting before starting color fills, prevents premature dissolves in `[0-1s]`, and forces an early hand exit at `[9.2-10s]` for a clean final frame (`last_vs_ref_ssim`).

```text
Single continuous, locked-off overhead top-down shot with zero camera motion, zero cuts, and uniform lighting throughout. The first image is the empty blank paper at the start of the video, and the second image is the finished, full-color sketchnote at the end of the video. Transition from the first image to the second image exclusively via realistic live hand-drawn marker strokes in a fast timelapse—strictly no cross-dissolves, no opacity fade-ins, no wipes, and no spontaneous ink appearance without the drawing hand.

[0-0.5s] The blank paper from the first image sits completely empty and motionless for a brief beat as a realistic human hand holding a black fineliner pen enters from the lower-right edge.
[0.5-3.5s] Working briskly, the hand draws the main title, primary structural divider lines, and major banner/box outlines in black ink directly onto the paper, stroke by stroke, matching the exact layout of the second image.
[3.5-7.2s] Moving cleanly from section to section without teleporting, the hand rapidly writes all handwritten headings, labels, numbers, and small text while sketching every icon, character, and connecting arrow in crisp black ink. Every word matches the exact spelling and position of the second image; all previously drawn ink stays 100% solid, sharp, and motionless with zero morphing or disappearing elements.
[7.2-9.2s] Switching quickly between colored markers, the hand fills in the exact banner colors, icon fills, and highlights from the second image with quick, clean marker strokes inside the black outlines, keeping all text crisp and unsmudged.
[9.2-10.0s] The hand completes the final stroke, lifts cleanly off the sheet, and exits the frame completely, revealing the exact, crisp completed sketchnote matching the second image.

Audio: Diegetic sound only—crisp, gentle dry marker and fineliner friction scratching on paper synchronized to the rapid strokes. Strictly no background music, no singing, no voiceover, and no dialogue.
```

---

## 6. Recommended Round-1 & Round-2 Testing Matrix for Track Leads

1. **Primary Round-1 Benchmark (`03_engaging_builder.jpg`, 10s, 720p):**
   - `@track-single`: Run `S1` (auto-task) and `S2` (both auto-task and `"task": "reference_to_video"` to isolate whether `reference_to_video` solves start-frame bias).
   - `@track-interp`: Run `I1` and `I2` on `blank_03_engaging_builder.jpg` + `03_engaging_builder.jpg` (`10s`). Also compare subtle paper grain vs flat blank canvas if any background shimmer appears.
2. **Hardest Stress Test (`02_ax_imperative.jpg`):**
   - Test winning Round-1 patterns against `02` micro-text density. For Track A, test `15s` duration (scaling timecodes if using S2) to see if extra frame budget sharply reduces tiny-text garbling; note Track B is capped at `10s`.
3. **4:3 Aspect Ratio Verification (`01_dss_okrs.jpg` / `01_dss_okrs_16x9.jpg`):**
   - Verify Track B on padded `01_dss_okrs_16x9.jpg` and check whether Track A crops top/bottom edges on native 4:3 `01_dss_okrs.jpg`.
