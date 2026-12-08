# Sketchnote Generation Prompt Templates (Framework v2)

All modular blocks and worked prompts below are verified on `gemini-nano-banana-2.1` (`--image-size 4K --output-mime-type image/jpeg -o json`) and validated for pure `#FFFFFF` backgrounds, `0` typos, tight-zoom layout separation, and clean Approach A (`svg_anim/`) vectorization.

---

## 1. Core Modular Blocks (v2)

### `COMMON_CANVAS_V2`

```text
Create a flat 2D top-down hand-drawn digital sketchnote infographic at 4K resolution on an edge-to-edge PURE SOLID WHITE (#FFFFFF) background.

CANVAS & STYLE INVARIANTS:
- Background MUST be pure solid #FFFFFF everywhere — zero paper texture, zero cream or beige tint, zero shadows, zero vignette, zero 3D perspective tilt, zero desk, pens, markers, or hands in frame.
- MANDATORY OUTER MARGIN: Leave an uninterrupted, completely empty >= 4% pure #FFFFFF safety margin along ALL FOUR outer edges (top, bottom, left, right) — no card borders, curved arrows, corner doodles, or footer pills may enter that outer 4% border band.
- Typography: neat, crisp, highly legible hand-printed uppercase sans-serif headers and clean hand-printed title/sentence-case body text with generous letter and line spacing; zero overlapping strokes; do NOT wrap the main title banner text in literal quotation marks.
- Attribution: when an author and/or source URL or reference is available, ALWAYS display the author cleanly in the header subtitle line and the source in a compact footer pill (never omit them unless unavailable or explicitly opted out).
- Vectorization cleanliness: solid closed black outlines, zero halftone stippling or scattered gutter dots; keep >= 15px internal whitespace inside rounded card borders; keep wide pure #FFFFFF gutters (>= 6% gap) between every card so no borders, arrows, or colors collide; route connecting arrows cleanly through white gutters.
```

### Pen Style Presets

- **`PEN_FINELINER`:**
  ```text
  Crisp uniform #111111 black fineliner ink (0.5mm Micron pen style) with clean closed organic outlines, expressive micro-diagrams, numbered circular badges, and directional curved arrows.
  ```
- **`PEN_GEL`:**
  ```text
  Smooth rich #111111 black gel pen ink with confident, slightly bolder hand-drawn outlines, expressive micro-diagrams, numbered circular badges, and directional curved arrows.
  ```

### Highlight Medium Presets (Default: Markers — Not Watercolor)

- **`MEDIUM_PASTEL` (Default):**
  ```text
  Stabilo-style pastel marker highlighters ONLY in soft Sky Blue (#BAE6FD), Mint Green (#BBF7D0), Butter Yellow (#FEF08A), Coral Pink (#FECACA), and Lavender (#E9D5FF). Apply smooth flat chisel-tip highlight swipes neatly underneath #111111 text, behind numbered badges, and inside small icon accents. Keep pastel fills strictly inside cards and headers—never flooding full card backgrounds and never bleeding into white gutters.
  ```
- **`MEDIUM_FLUO` (Vibrant Marker Option):**
  ```text
  Vibrant fluorescent chisel-tip highlighter accents ONLY in Neon Yellow (#FEF04A), Bright Cyan (#67E8F9), Electric Lime (#A3E635), and Hot Coral (#FDA4AF). Apply crisp bright underline bars, pill highlights, and small icon accents that stay airy and high-contrast underneath razor-sharp #111111 black text (never dark or muddy). Keep all highlights strictly inside cards—never bleeding into white gutters.
  ```
- **`MEDIUM_WATERCOLOR_V2` *(Opt-In Only — use ONLY if explicitly requested by the user; default to markers)*:**
  ```text
  Soft translucent watercolor wash highlights ONLY in light pastel tints: pale Cerulean (#C7E8FA), Mint Sage (#CCF5DC), warm Lemon (#FEF4B8), Blush Rose (#FDD5D5), and Soft Lilac (#EBD9FC). STRICT ANTI-FLOOD RULE: Card interiors MUST remain pure #FFFFFF white (>= 65% of every card interior is untouched #FFFFFF)! Apply watercolor ONLY as small localized translucent brush clouds/puddles (each covering < 25% of a card, <= 18% of total canvas, >= 78% lightness) strictly behind numbered badges, section title lines, and small icon accents — NEVER flood entire cards with solid color, NEVER tint the pure #FFFFFF canvas, and NEVER bleed across white gutters between cards.
  ```

---

## 2. Aspect-Ratio Layout Blueprints (Default: `9:16` Vertical)

### `LAYOUT_9x16_STAGGERED` (Default — Vertical `2160x3840`, Critical Anti-Stacking Rule)

```text
ASPECT & LAYOUT BLUEPRINT (9:16 Vertical — MANDATORY 2-COLUMN STAGGERED ZIG-ZAG):
- CRITICAL RULE: NEVER stack full-width horizontal cards (width > 50%) vertically one below another!
- HEADER ZONE (top 11-14%, staying below the 4% top margin): Compact centered title emblem/banner strictly <= 60-62% of canvas width (NO full-width outer box), flanked by small corner doodles and a concise 1-line subtitle/author line.
- BODY ZONE (middle 78-82%): Arrange 4 to 6 distinct compact rounded cards in 2 alternating left/right columns:
  - Every card MUST be strictly <= 44% (never exceeding 46%) of total canvas width: Left column cards sit inside x=4%..46%; Right column cards sit inside x=54%..96%.
  - Leave a continuous, wide, completely empty vertical pure #FFFFFF center gutter (>= 8% width) down the middle separating left and right columns.
  - Stagger vertical positions slightly so cards form an S-curve zig-zag winding path: 01 (upper-left) -> 02 (upper-right, staggered slightly lower) -> 03 (mid-left) -> 04 (mid-right) -> 05 (lower-left) -> 06 (bottom-right).
  - Route playful curved arrows across the center #FFFFFF gutter from card to card.
- FOOTER ZONE (bottom 4-5%, staying above the 4% bottom margin): Compact centered source URL pill (<= 55% width).
```

### `LAYOUT_16x9` (Landscape `3840x2160` — Optional)

```text
ASPECT & LAYOUT BLUEPRINT (16:9 Landscape):
- HEADER ZONE (top 16-20%, staying below the 4% top margin): Compact centered hand-drawn title ribbon/banner strictly <= 62-65% of canvas width, flanked on the left and right corners by small expressive topic doodles, with a crisp 1-line subtitle + author/date line directly beneath.
- BODY ZONE (middle 72-76%): Symmetrical 2x2 grid (cards <= 44% width) OR 3+2 grid (top row 3 cards <= 29% width, bottom row 2 cards <= 42% width) OR compact central hub (<= 26% width) + 4-5 radial clusters (<= 34% width). Separate every card/cluster with wide pure #FFFFFF vertical and horizontal gutters (>= 6%). Draw curved flow arrows cleanly through the gutters in reading order (01 -> 02 -> ... -> 0N).
- FOOTER ZONE (bottom 5-7%, staying above the 4% bottom margin): Compact source URL pill at bottom-right or centered below body (never spanning full width).
```

### `LAYOUT_1x1` (Square `2160x2160` — Optional)

```text
ASPECT & LAYOUT BLUEPRINT (1:1 Square):
- HEADER ZONE (top 15-18%, staying below the 4% top margin): Compact centered title banner strictly <= 62% of canvas width, flanked by small corner doodles, plus 1-line subtitle/author line.
- BODY ZONE (middle 74-78%): Either 2x2 quadrant cards OR a compact central hub (<= 34% wide x 24% tall) surrounded by 4 corner clusters (each strictly <= 44% width and <= 40% height). Maintain unmistakable pure #FFFFFF cross-gutters (>= 6% vertical center channel and >= 6% horizontal middle channel) and route curved directional arrows cleanly through gutters.
- FOOTER ZONE (bottom 5-6%, staying above the 4% bottom margin): Compact centered or bottom-right source pill (<= 55% width).
```

### `LAYOUT_CENTER_HUB` (Custom Central Topic Header + 4 Surrounding Panels — Any Aspect Ratio)

Use whenever the user asks to place the main topic header in the middle surrounded by 4 panels (`A, B, C, D`):

```text
ASPECT & LAYOUT BLUEPRINT (CENTER-HUB + 4 PANELS — <ASPECT_RATIO>):
- CENTER TOPIC HUB (middle of canvas, strictly <= 36-40% of canvas width and <= 26-30% height): Bold hand-drawn rounded cloud, ribbon, or emblem in the center containing the main topic title (NO literal quotes) + concise 1-line subtitle/author + a central theme doodle.
- FOUR SURROUNDING PANELS (strictly separated from the central hub and from each other by >= 6% pure #FFFFFF gutters, staying inside the >= 4% outer white margins):
  - 01 (TOP-LEFT panel, <= 42-44% width): Panel A
  - 02 (TOP-RIGHT panel, <= 42-44% width): Panel B
  - 03 (BOTTOM-LEFT panel, <= 42-44% width): Panel C
  - 04 (BOTTOM-RIGHT panel, <= 42-44% width): Panel D
- ARROWS & FLOW: Draw clean curved arrows radiating from the central hub to panels 01 -> 02 -> 03 -> 04 (or clockwise around the hub) strictly through the #FFFFFF gutters.
- FOOTER: Compact source pill tucked neatly near the bottom edge (<= 50% width, above the 4% bottom margin).
```

---

## 3. Master One-Shot Assembly Template (v2.1)

Replace `<...>` placeholders (use **newlines or semicolons** inside bullet descriptions—avoid `|` delimiters so no stray `|` characters appear in text). Omit the optional `USER CUSTOMIZATION` lines when using defaults:

```text
<COMMON_CANVAS_V2>

LINEWORK & MEDIUM:
- Linework: <PEN_FINELINER (default) or PEN_GEL>
- Highlight Medium: <MEDIUM_PASTEL (default) or MEDIUM_FLUO>  (use markers instead of watercolor by default)

<LAYOUT_9x16_STAGGERED (default), LAYOUT_16x9, LAYOUT_1x1, or LAYOUT_CENTER_HUB>

USER CUSTOMIZATION (optional — omit lines not requested):
- Content Focus: <EXACT_FOCUS_ASPECTS_AND_OMISSIONS>
- Custom Panel Mapping: <e.g., Center hub = Main Topic; Panels 01-04 = A, B, C, D>
- Recurring Visual Motifs / Mascots: <e.g., weave cute #111111 hand-drawn cats interacting with props INSIDE each panel and flanking the title — keep white gutters 100% empty>
- Custom Palette Override (if any): <LIGHT_HIGH_CONTRAST_HEX_ACCENTS >= 78% lightness under #111111 ink>

CONTENT & SECTION-BY-SECTION VISUALS:
- HEADER (or CENTER HUB if using LAYOUT_CENTER_HUB):
  - Title banner (NO literal quotation marks): <EXACT_TITLE>
  - Subtitle line (include author whenever available): <AUTHOR> — <PUBLICATION_OR_SITE>, <DATE>
  - Flanking doodles: <LEFT_DOODLE> on left; <RIGHT_DOODLE> on right
- SECTIONS (strictly following numbered order):
  - 01 (<POSITION>): Badge "01", heading "<TITLE_01>"; highlight "<COLOR>"; visual doodle "<CONCRETE_DOODLE_01>"; concise bullets: <BULLET_1>; <BULLET_2>
  - 02 (<POSITION>): Badge "02", heading "<TITLE_02>"; highlight "<COLOR>"; visual doodle "<CONCRETE_DOODLE_02>"; concise bullets: <BULLET_1>; <BULLET_2>
  ...
- FOOTER (include source whenever available; omit only if unavailable): Compact rounded source pill reading "<SHORT_DISPLAY_URL_OR_SOURCE>"

VERBATIM SPELLING LOCK (every quoted token—including author and source—must appear spelled 100% identically with zero typos, zero extra punctuation, and zero invented words):
"<TOKEN_1>", "<TOKEN_2>", ...
```

---

## 4. Worked Examples

### Example A (Default) — `9:16` Vertical (`fineliner` + `pastel-marker`, 2-Column Staggered Zig-Zag)

Recommended default pattern (`9:16` vertical, `2160x3840`, 2-column staggered zig-zag, flat Stabilo-style chisel-tip pastel markers instead of watercolor):

```text
<COMMON_CANVAS_V2>
Linework: <PEN_FINELINER>
Highlight Medium: <MEDIUM_PASTEL> (card interiors >= 65% pure untouched #FFFFFF; crisp flat pastel chisel-tip marker swipes ONLY behind badges/titles/icons)
Layout: 9:16 vertical, compact centered top title emblem (<= 60% width, NO full-width outer box, NO literal quotes) reading NOW I CAN DO ANYTHING — SO WHAT'S WORTH DOING? with subtitle "Tom Greenaway · 26 Nov, 2026". Below header, 2-column staggered zig-zag S-curve of 5 cards + 1 bottom-right mantra card (each strictly <= 44% width) separated by a continuous >= 8% center #FFFFFF gutter:
- 01 (upper-left, x=4..45%, Sky Blue #BAE6FD marker): WHEN CODE IS FREE; overflowing {} wand/laptop doodle; "Bill Gates: taste not to max out tech"; "Gemini Neon, Gemini Argon, Antigravity, Claude Code"; "Free code -> automatic feature creep"
- 02 (upper-right, staggered lower, x=55..96%, Coral Pink #FECACA marker): PARIS 3D SPIRAL; Eiffel Tower + Metro + NO sign; "Started: Paris in 3D + Metro"; "Ballooned: les grandes lignes, Race Condition, Sydney, Rio, SF, NY, Zurich, Warsaw"
- 03 (mid-left, x=4..45%, Mint Green #BBF7D0 marker): CONSTRAINTS HELPED; brake pedal + Duet (2019) circle; "Effort used to brake bloat"; "Duet (2019): grasped from 5 feet away"
- 04 (mid-right, staggered lower, x=55..96%, Butter Yellow #FEF08A marker): POWER OF SAYING NO; scissors pruning 10-min prototype branch beside North Star; "Steve Jobs / Tim Cook: say no to 100 good ideas"; "Delete working 10-minute prototypes"
- 05 (lower-left, x=4..45%, Lavender #E9D5FF marker): FIVE FOCUS FILTERS; funnel with 1-line & 5s eye icons; "One sentence & Over the shoulder (5 seconds)"; "'not now' folder; prototype to throw away"
- 06 (bottom-right, x=55..96%, Sky Blue #BAE6FD + Butter Yellow #FEF08A marker): CORE MANTRA & SOURCE; bold hand-lettered "Focus is everything." + compact pill "tomgreenaway.com/blog/whats-worth-doing"
Route curved zig-zag arrows across center white gutter: 01 -> 02 -> 03 -> 04 -> 05 -> 06.
VERBATIM SPELLING LOCK: "NOW I CAN DO ANYTHING", "SO WHAT'S WORTH DOING?", "Tom Greenaway", "26 Nov, 2026", "Bill Gates", "Gemini Neon", "Gemini Argon", "Antigravity", "Claude Code", "feature creep", "Paris in 3D", "les grandes lignes", "Race Condition", "Sydney", "Rio", "Zurich", "Warsaw", "Duet", "2019", "5 feet", "Steve Jobs", "Tim Cook", "100", "10-minute", "5 seconds", "not now", "prototype to throw away", "Focus is everything.", "tomgreenaway.com/blog/whats-worth-doing".
```

### Example B — `16:9` Landscape (`fineliner` + `pastel-marker`, `3+2` Grid)

Used for `08_quanta_ai_math_16x9.jpg` (`96.81%` border purity, `0` typos, `1.70x–2.32x` body zoom):

```text
<COMMON_CANVAS_V2>
Linework: <PEN_FINELINER>
Highlight Medium: <MEDIUM_PASTEL>
Layout: 16:9 landscape, compact centered pastel-highlighted ribbon banner (<= 62% width, NO literal quotation marks around title) reading THE AI REVOLUTION IN MATH HAS ARRIVED with subtitle "Konstantin Kakaes — Quanta Magazine · April 13, 2026", flanked by 4D hypercube & mountain doodles.
Body 3+2 grid with >= 6% #FFFFFF gutters and >= 15px inner card padding:
- 01 (top-left): 2025-2026 INFLECTION POINT (Sky Blue #BAE6FD); Olympiad medal -> milestone chart; "July 2025: AI solved 5/6 IMO"; "Feb 2026 First Proof: >5/10 in 1 wk"; "Terence Tao & Daniel Litt: 1 -> 1000s at scale"
- 02 (top-mid): ALPHAEVOLVE: SCALE & SERENDIPITY (Mint Green #BBF7D0); DNA loop -> Python {} -> 4D hypercube; "AlphaEvolve: Gemini + Python"; "67 problems: 23 improved, 36 matched"; "Bruhat intervals: hidden hypercubes (50 yrs) at n = 2^4"
- 03 (top-right): LLM SPARRING & NESTEROV PROOF (Butter Yellow #FEF08A); ping-pong speech bubbles + valley curve; "Johannes Schmitt: creative partner"; "Ernest Ryu (verifier) + ChatGPT: Nesterov 1983 (12 hours)"; "Ravi Vakil + DeepThink & FullProof"
- 04 (bottom-left): SLOP, FORMAL PROOF & PEDAGOGY (Coral Pink #FECACA); verification shield + brain dumbbell; "Risk: 'ocean of slop' (Joel David Hamkins)"; "Shield: autoformalization (Terence Tao)"; "Pedagogy: protect 'mental muscles' (Ken Ono)"
- 05 (bottom-right): SCIENCE, ART & MATH'S EVERESTS (Lavender #E9D5FF); tiny spring robot leaping 6-foot wall beside tall Everest peak; "Tao: 'jumping robots' (6-foot) vs Mount Everest"; "Igor Pak: is pi + e a fraction?"; "Akshay Venkatesh: math is science & art"
Route curved gutter arrow 03 -> 04 cleanly through the horizontal center #FFFFFF gutter. Compact bottom-right source pill: "quantamagazine.org/the-ai-revolution-in-math-has-arrived-20260413".
VERBATIM SPELLING LOCK: "THE AI REVOLUTION IN MATH HAS ARRIVED", "Konstantin Kakaes", "Quanta Magazine", "April 13, 2026", "5/6", "IMO", "First Proof", ">5/10", "Terence Tao", "Daniel Litt", "AlphaEvolve", "Gemini", "Python", "67", "23", "36", "Bruhat", "hypercubes", "n = 2^4", "Johannes Schmitt", "Ernest Ryu", "ChatGPT", "verifier", "Nesterov", "1983", "12 hours", "Ravi Vakil", "DeepThink", "FullProof", "ocean of slop", "Joel David Hamkins", "autoformalization", "mental muscles", "Ken Ono", "jumping robots", "6-foot", "Mount Everest", "Igor Pak", "pi + e", "Akshay Venkatesh".
```

### Example C — `1:1` Square (`gel-pen` + `fluo-marker`, Hub + 4 Corners)

Used for `09_knowledge_repr_1x1.jpg` (`93.79%` border purity, `0` typos, `1.61x–1.91x` body zoom):

```text
<COMMON_CANVAS_V2>
Linework: <PEN_GEL>
Highlight Medium: <MEDIUM_FLUO>
Layout: 1:1 square, compact header banner (<= 62% width, NO literal quotes) reading WHEN AI BECOMES A DOCUMENTATION CONSUMER with subtitle "Florence Venisse — CoffeeCup.tech · Oct 19, 2026", plus central hex hub + 4 corner cards (each <= 44% width, <= 34% height) separated by >= 6% #FFFFFF cross-gutters.
- 01 (top-left, Neon Yellow #FEF04A): NEW MACHINE AUDIENCE; doodle of floating doc page with human eye + gear/robot parsing metadata tags (use clean {} + horizontal lines inside screens, NO micro-HTML); "AI = documentation consumer (RAG, agents)"; "Needs provenance & lifecycle status"; "Same knowledge. Different consumers."
- 02 (top-right, Hot Coral #FDA4AF): THE TWIN TRAP & LLMS.TXT; forking paths Human Docs vs AI Twin -> DRIFT (!=); "Markdown Twin + llms.txt (Jeremy Howard, 2024; Aug 2026)"; "Confluence, reStructuredText, AsciiDoc"; "Manual twins DRIFT & duplicate flaws"
- 03 (center hex hub, Bright Cyan #67E8F9): DERIVE, DON'T DUPLICATE; 4-layer stack (Knowledge, Representation, Presentation, Consumption); "1 authoritative source -> JSON-LD, Schema.org, Mermaid, MCP"
- 04 (bottom-left, Electric Lime #A3E635): THREE DERIVATION PATTERNS; three explicit mini-flowcharts: 1) Single-Source Derivation [1] -> [1]; 2) Knowledge Aggregation: THREE stacked small squares on left with arrows converging into ONE unified square on right (3 -> 1); 3) Multi-Representation Publishing [1] -> THREE stacked small squares (1 -> 3)
- 05 (bottom-right, Neon Yellow #FEF04A + Bright Cyan #67E8F9): GOVERNANCE & STANDARDS; compass/ruler + YAML card stamped OKF v0.2; "Governed schemas & lifecycle rules"; "Open Knowledge Format (OKF v0.2, June 2026)"; "LangChain OpenWiki CLI"
Compact centered footer pill: "coffeecup.tech/docs/tw_withAI/knowledge_representations".
VERBATIM SPELLING LOCK: "WHEN AI BECOMES A DOCUMENTATION CONSUMER", "Florence Venisse", "CoffeeCup.tech", "Oct 19, 2026", "documentation consumer", "RAG", "provenance", "lifecycle status", "Same knowledge. Different consumers.", "Markdown Twin", "llms.txt", "Jeremy Howard", "2024", "Aug 2026", "Confluence", "reStructuredText", "AsciiDoc", "DRIFT", "Derive, don't duplicate", "Knowledge", "Representation", "Presentation", "Consumption", "JSON-LD", "Schema.org", "Mermaid", "MCP", "Single-Source Derivation", "Knowledge Aggregation", "Multi-Representation Publishing", "Open Knowledge Format (OKF)", "OKF v0.2", "June 2026", "LangChain", "OpenWiki".
```

### Example D — Custom Overrides Pattern (`LAYOUT_CENTER_HUB` + Focus + Mascot Motif)

Illustrates combining a user's **content focus** (*"focus on quantization and Transformers.js"*), **center-hub + 4-panel layout**, and **recurring mascot** (*"include cats in the drawing"*):

```text
<COMMON_CANVAS_V2>
Linework: <PEN_FINELINER>
Highlight Medium: <MEDIUM_PASTEL>
<LAYOUT_CENTER_HUB (16:9 Landscape)>
USER CUSTOMIZATION:
- Content Focus: focus primarily on on-device quantization (q4 / MRL) and Transformers.js browser inference; omit CI/CD bundling details.
- Custom Panel Mapping: Center hub = Main Topic Header; 4 surrounding panels = 01 Privacy & Zero Cost, 02 EmbeddingGemma q4 + MRL, 03 Transformers.js Pipeline, 04 128-Dim Fingerprints.
- Recurring Visual Motifs / Mascots: include a cute #111111 hand-drawn cat mascot in each section interacting with the tech doodles (curious cat peeking over browser lock, nesting-doll cat, cat tapping keyboard, cat inspecting barcode strip) — keep all cats tucked cleanly inside cards/hub and never scattered in #FFFFFF gutters.
CONTENT & SECTION-BY-SECTION VISUALS:
- CENTER HUB (middle, <= 38% width): Cloud emblem reading IN-BROWSER SEMANTIC SEARCH WITH EMBEDDINGGEMMA (NO literal quotes) with subtitle "Guillaume Laforge · Sept 8, 2025" and a small cat holding a magnifying glass.
- 01 (top-left, Sky Blue #BAE6FD): PRIVACY & ZERO COST; ...
- 02 (top-right, Mint Green #BBF7D0): QUANTIZATION & MRL; ...
- 03 (bottom-left, Butter Yellow #FEF08A): TRANSFORMERS.JS PIPELINE; ...
- 04 (bottom-right, Lavender #E9D5FF): 128-DIM FINGERPRINTS; ...
- FOOTER: Compact bottom-right source pill "glaforge.dev/posts/2025/09/08/in-browser-semantic-search-with-embeddinggemma".
```

---

## 5. Conversational Surgical Repair (`--previous-interaction-id`)

When a generated `4K` image already nails the layout, pure `#FFFFFF` background, and highlight aesthetics, fix isolated text/icon defects without risking layout drift:

```bash
gemini-api image \
  "Keep the entire layout, pure #FFFFFF background, colors, compact header, and all other cards 100% identical. Fix ONLY these exact details in Section 04: (1) change 'FINGERPRIITS' to '128-DIM FINGERPRINTS'; (2) separate 'Doc 128d' cleanly below its barcode strip with zero overlapping lines; (3) fix 'Google AI Stiaio' to 'Google AI Studio'." \
  -m gemini-nano-banana-2.1 \
  --previous-interaction-id "<RESPONSE_ID>" \
  --aspect-ratio 9:16 \
  --image-size 4K \
  --output-mime-type image/jpeg \
  -o json \
  --out "inputs/<NN>_<slug>.jpg"
```
