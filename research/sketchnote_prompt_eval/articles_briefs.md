# Sketchnote Prompt Evaluation — Article Briefs & Reference Audit

This document provides factual, sketchnote-ready briefs for the 4 test articles plus a visual and quantitative audit of the 4 reference sketchnotes in `inputs/` (`05`, `06`, `01`, `07`) to guide prompt design (`prompt_spec.md`) and verbatim spell-checking (`eval_report.md`).

---

## Part 1: Reference Sketchnote Aesthetic & Layout Audit

### Summary Metrics (Directly Observed)

| Slug | Input Size (AR) | Border Med RGB (`>=250` px %) | Layout Topology | Body `cw/W` & Zoom Ratio | SVG Vector Metrics (`results_svg/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `05_agent_skills_in_practice` | `5504x3072` (`1.792`, ~16:9) | `(254, 254, 254)` (`72.4%`) | Top ribbon banner + 2 corner doodles + 2x2 rounded card grid + footer pill | Banner `0.663` (`1.508x`), body `0.483–0.517` (`1.935x–2.071x`), corners/footer `2.382x` | `4,207` paths (`1210.2 KB`), `313 ms` resvg, `99.98%` ink reveal, `0.9843` white-bg SSIM |
| `06_mcp_apps_antigravity` | `1024x571` (`1.793`, ~16:9) | `(255, 255, 255)` (`72.4%`; `4K` master `orig_paper_hex: #f9f4f0`) | Centered title + split subtitle + 2x2 rounded card grid | Banner `0.596` (`1.678x`), subtitles `2.233x–2.400x`, body `0.543–0.547` (`1.827x–1.843x`) | `4,238` paths (`1134.6 KB`), `285 ms` resvg, `99.97%` ink reveal, `0.9867` white-bg SSIM |
| `01_dss_okrs` | `1024x764` (`1.340`, ~4:3) | `(255, 255, 255)` (`60.5%`) | Central cloud hub + 3 radial branches (`O1`, `O2`, `O3`) | Hub `0.420` (`2.382x`), `O1`/`O2` `0.425–0.468` (`2.138x–2.356x`), `O3` `0.602–0.620` (`1.613x–1.662x`) | `22,752` paths (`6460.5 KB`), `657 ms` resvg, `99.92%` ink reveal, `0.9783` white-bg SSIM |
| `07_sketchnote_studio_9x16` | `1536x2752` (`0.558`, 9:16) | `(255, 255, 253)` (`67.8%`; `orig_paper_hex: #faf7f2`) | 4 full-width stacked horizontal rounded cards + full-width header & footer | All 6 sections `0.920–0.953` (`1.050x–1.087x` zoom!) | `4,989` paths (`1352.6 KB`), `315 ms` resvg, `99.97%` ink reveal, `0.9829` white-bg SSIM |

### Why `05` and `06` Excel for Nano Banana + SVG Vector Animation
1. **Clean Spatial Separation & Generous Gutters:** Both `05` and `06` place a compact header (`<= 66%` width) above a symmetric `2x2` card grid with wide, uninterrupted white gutters. Every body card fits inside `0.48–0.55W` (`1.83x–2.07x` tight zoom) with `>= 46–99px` horizontal ink margins and zero neighboring-card ink leaks.
2. **Sparse, High-Contrast Ink + Uncluttered Fills (`~4,200` paths vs `22,752` in `01`):** `05` and `06` keep `72.4%` of pixels near-white (`>= 250`), use consistent `#111111` fineliner strokes without cross-hatching or dense micro-prose, and tuck pastel marker washes cleanly behind headers, pills, and icons. This yields `~1.1–1.2 MB` structured SVGs, `< 315 ms` `resvg` renders, and `0.984–0.987` white-background SSIM.
3. **Typography & Spelling Headroom:** Because cards are roomy and bullet text is concise (`3–8` words per line), `05` and `06` avoid the dense text crowding seen in `01_dss_okrs` (which suffered right-edge clipping on `KR 2.3` and minor AI text garbles like `while imprc`, `via alw`, `DK api`, and duplicate `KR 3.3`).
4. **Pure White Paper Invariant:** `05` (`#fdfdfd`) and `06` raw (`255,255,255`) have crisp white backgrounds, whereas the `4K`-upscaled `06` master warmed slightly to `#f9f4f0` and `07` has `#faf7f2` cream paper—requiring explicit pure `#FFFFFF` paper enforcement in generation prompts.

### Why `07_sketchnote_studio_9x16` Fails Tight Zooming (`cw/W ~ 1.0`)
- **Full-Width Horizontal Stacking:** `07` stacks 4 full-width rounded cards vertically across a `9:16` canvas, with `ink_margins_1920` of only `8px` on both left and right edges (`sec_02` through `sec_05`).
- **Aspect-Locked Camera Constraint:** Because a `9:16` animation camera zoom box must stay `9:16` (`ch = cw * 16/9`) without clipping horizontal card borders, every body section's `zoom_box` is forced to `cw_frac = 0.9519–0.9528`, resulting in **`zoom_factor = 1.050x–1.051x`** (and `1.087x` on the banner)—essentially a full-canvas static view with slight vertical panning instead of macro zooming.
- **Small Text/Glyph Detail:** `07` also rendered `"0px"` as `"Opx"` (`Opx-Drift`, `Opx seams`).
- **Fix for `9:16` Prompt Blueprint:** Replace full-width stacked cards with a **2-column staggered bento / zig-zag S-curve winding layout** where each card occupies `<= 46%` of canvas width (`<= 52%` max with gutter padding), separated by a clear vertical center `#FFFFFF` gutter, allowing `9:16` zoom boxes of `cw/W <= 0.55–0.62` (`>= 1.6x–2.0x` zoom).

---

## Part 2: Article Briefs (4 Target Articles)

### 1. `quanta_ai_math`
- **Exact Title:** The AI Revolution in Math Has Arrived
- **Author:** Konstantin Kakaes
- **Publication / Date:** Quanta Magazine — April 13, 2026
- **Source URL:** `https://www.quantamagazine.org/the-ai-revolution-in-math-has-arrived-20260413/`
- **Short Display URL:** `quantamagazine.org/the-ai-revolution-in-math-has-arrived-20260413`
- **Core Thesis:** Following 2025 Olympiad breakthroughs and accelerating into 2026, AI systems such as LLMs and AlphaEvolve have become active research collaborators that uncover hidden mathematical structures and publishable proofs, even as mathematicians debate formal verification, student training, and math's artistic essence.

#### Sections (5)
1. **2025–2026 Inflection Point**
   - **Bullets / Micro-Diagram:**
     - July 2025: AI models solved `5/6` problems at the International Mathematical Olympiad (IMO).
     - Feb 2026 `First Proof` challenge: AI solved `>50%` of `10` fresh research problems in 1 week.
     - Terence Tao & Daniel Litt: math shifts from 1 problem at a time to thousands at scale.
   - **Icon / Doodle Metaphor:** Olympiad medal morphing into an upward milestone timeline (`2025 IMO 5/6` -> `2026 First Proof >5/10`).
   - **Exact Verbatim Tokens:** `July 2025`, `5/6`, `International Mathematical Olympiad`, `Feb 2026`, `First Proof`, `10`, `Terence Tao`, `Daniel Litt`, `OpenAI`, `Google`, `Harmonic`, `Axiom Math`

2. **AlphaEvolve: Scale & Serendipity**
   - **Bullets / Micro-Diagram:**
     - `AlphaEvolve` uses `Gemini` + genetic algorithms to evolve `Python` code (`~50–100s` lines).
     - Tested `67` math problems: `23` improved best-known bounds, `36` matched (`arXiv:2511.02864`).
     - `Bruhat` intervals in permutation groups revealed hidden `hypercubes` (`50 years` unnoticed) at `n = 2^k` (`16 = 2^4`).
   - **Icon / Doodle Metaphor:** DNA evolutionary loop turning `{}` Python code into a 4D hypercube wireframe (`n = 2^4`).
   - **Exact Verbatim Tokens:** `AlphaEvolve`, `Gemini`, `Python`, `67`, `23`, `36`, `Javier Gómez-Serrano`, `Adam Wagner`, `Bogdan Georgiev`, `Bruhat`, `hypercubes`, `50 years`, `Geordie Williamson`, `Jordan Ellenberg`, `Nicolás Libedinsky`, `José Simental`, `David Plaza`

3. **LLM Sparring & Nesterov Proof**
   - **Bullets / Micro-Diagram:**
     - LLMs act as creative conversation partners despite weird mistakes (Johannes Schmitt).
     - Ernest Ryu played `verifier` with `ChatGPT` to solve `Yurii Nesterov`'s `1983` conjecture (`42 years` open) in `12 hours` + follow-up (`arXiv:2510.23513`).
     - Ravi Vakil + `DeepThink` & `FullProof` proved sphere-to-flag-variety embeddings (`arXiv:2601.07222`).
   - **Icon / Doodle Metaphor:** Ping-pong speech bubbles between a human with magnifying glass (`verifier`) and LLM beside a gradient-descent valley curve.
   - **Exact Verbatim Tokens:** `Johannes Schmitt`, `Ernest Ryu`, `ChatGPT`, `verifier`, `1983`, `Yurii Nesterov`, `42 years`, `12 hours`, `Ravi Vakil`, `DeepThink`, `FullProof`

4. **Slop, Formal Proof & Pedagogy**
   - **Bullets / Micro-Diagram:**
     - Risk: an `"ocean of slop"` overwhelming journals (Joel David Hamkins, Daniel Litt).
     - Shield: `autoformalization`—AI converts proofs to computer-checked formal logic (Terence Tao).
     - Pedagogy: AI solves homework instantly, risking students' `"mental muscles"` (Ken Ono, Hamkins).
   - **Icon / Doodle Metaphor:** Checkmark verification shield blocking waves of sloppy papers, paired with a brain/dumbbell icon.
   - **Exact Verbatim Tokens:** `"ocean of slop"`, `Joel David Hamkins`, `autoformalization`, `Ken Ono`, `Axiom`, `"mental muscles"`, `LaTeX`

5. **Science, Art & Math's Everests**
   - **Bullets / Micro-Diagram:**
     - Tao: AIs are `"jumping robots"` clearing `6-foot` walls, not planning routes up `Mount Everest`.
     - Igor Pak: classic mysteries like whether `π + e` is a fraction may stay open for centuries.
     - Akshay Venkatesh: math is both science and art—human values & beauty must endure.
   - **Icon / Doodle Metaphor:** Tiny spring-legged robot leaping a short wall beside a towering `Mount Everest` peak (`π + e`) and a paintbrush/compass.
   - **Exact Verbatim Tokens:** `"jumping robots"`, `6-foot`, `Mount Everest`, `Igor Pak`, `π + e`, `Akshay Venkatesh`, `Fields Medal`

---

### 2. `knowledge_repr`
- **Exact Title:** When AI Becomes a Documentation Consumer
- **Author:** Florence Venisse
- **Publication / Date:** CoffeeCup.tech (Docs & AI) — Updated October 19, 2026
- **Source URL:** `https://www.coffeecup.tech/docs/tw_withAI/knowledge_representations/`
- **Short Display URL:** `coffeecup.tech/docs/tw_withAI/knowledge_representations`
- **Core Thesis:** Rather than manually maintaining duplicate "Markdown Twin" documentation corpora that inevitably drift, teams should derive AI-oriented knowledge representations automatically from governed authoritative sources with explicit metadata and relationships.

#### Sections (5)
1. **New Machine Audience**
   - **Bullets / Micro-Diagram:**
     - AI is now a `documentation consumer` (RAG, chatbots, coding agents), not just a writing tool.
     - Humans rely on visual chrome; machines need provenance, dates, versions, lifecycle & concept links.
     - Representation is an architecture choice—keep full context rather than stripping tokens blindly.
   - **Icon / Doodle Metaphor:** Split reader diagram: human eye viewing a styled doc page vs. robot/gear parsing structured metadata tags.
   - **Exact Verbatim Tokens:** `documentation consumer`, `RAG`, `Same knowledge. Different consumers.`, `provenance`, `lifecycle status`

2. **The Twin Trap & `llms.txt`**
   - **Bullets / Micro-Diagram:**
     - `Markdown Twin` strips HTML noise; `llms.txt` (Jeremy Howard, `2024`; v2 `August 2026`) guides agents (neutral for Google Search).
     - Problem 1: extracting & converting across `Confluence`, `reStructuredText`, `AsciiDoc`, Markdown.
     - Problems 2 & 3: manual Twins duplicate flaws, `drift` independently, and create ownership gaps.
   - **Icon / Doodle Metaphor:** Forking paths where `Human Docs` updates upward and `AI Twin` veers off to `DRIFT` with a `!=` warning badge.
   - **Exact Verbatim Tokens:** `Markdown Twin`, `llms.txt`, `2024`, `August 2026`, `Jeremy Howard`, `drift`, `Confluence`, `reStructuredText`, `AsciiDoc`

3. **Derive, Don't Duplicate**
   - **Bullets / Micro-Diagram:**
     - Principle: keep 1 authoritative source and derive machine representations via controlled pipelines.
     - 4 layers: `Knowledge`, `Presentation`, `Representation`, `Consumption`.
     - Reuse existing metadata + enrich via YAML (`Schema.org`), visible blocks, or `MCP`; prefer `Mermaid` over `PNG`.
   - **Icon / Doodle Metaphor:** 4-layer stack (`Knowledge`, `Representation`, `Presentation`, `Consumption`) fed by a gear-driven `Derive` pipeline arrow.
   - **Exact Verbatim Tokens:** `Derive, don't duplicate`, `Knowledge layer`, `Presentation layer`, `Representation layer`, `Consumption layer`, `JSON-LD`, `Schema.org`, `Mermaid`, `MCP`, `Docusaurus`

4. **Three Derivation Patterns**
   - **Bullets / Micro-Diagram:**
     - `Single-Source Derivation`: 1 authoritative source -> transform spec -> 1 AI representation.
     - `Knowledge Aggregation`: Confluence + Git repo + shared metadata -> unified AI layer.
     - `Multi-Representation Publishing`: governed foundation -> Human docs + AI output + Search.
   - **Icon / Doodle Metaphor:** Three compact micro-flowcharts side by side (`1 → 1`, `N → 1`, `1 → N`).
   - **Exact Verbatim Tokens:** `Single-Source Derivation`, `Knowledge Aggregation`, `Multi-Representation Publishing`, `docs-as-data`, `docs-as-code`

5. **Governance & Emerging Standards**
   - **Bullets / Micro-Diagram:**
     - Govern metadata with controlled vocabularies, schemas, validation, ownership & retirement rules.
     - Technical writers act as knowledge architects qualifying sources and validating pipelines.
     - Emerging specs: Google's `Open Knowledge Format (OKF)` (`v0.2`, `June 2026`) & LangChain's `OpenWiki` CLI.
   - **Icon / Doodle Metaphor:** Architect compass/ruler beside a YAML card stamped `OKF v0.2` linked to an `OpenWiki` node graph.
   - **Exact Verbatim Tokens:** `Open Knowledge Format (OKF)`, `OKF v0.2`, `June 2026`, `OpenWiki`, `LangChain`, `Florence Venisse`, `CoffeeCup.tech`

---

### 3. `whats_worth_doing`
- **Exact Title:** Now I Can Do Anything – So What's Worth Doing?
- **Author:** Tom Greenaway
- **Publication / Date:** tomgreenaway.com — 26 Nov, 2026
- **Source URL:** `https://tomgreenaway.com/blog/whats-worth-doing`
- **Short Display URL:** `tomgreenaway.com/blog/whats-worth-doing`
- **Core Thesis:** Because AI coding agents make building software nearly effortless and remove time scarcity as a natural filter, creators must consciously practice minimalism and learn to say "no" to feature creep to protect product clarity and user attention.

#### Sections (5)
1. **When Code Is Free**
   - **Bullets / Micro-Diagram:**
     - Bill Gates: `"We may need to develop the taste to actually not use technology to its maximum."`
     - `Gemini Neon`, `Gemini Argon`, `Antigravity`, and `Claude Code` let creators will software into existence.
     - Reality check: `"when code is free, feature creep is automatic."`
   - **Icon / Doodle Metaphor:** Magic wand / laptop overflowing with `{}` code blocks and `+ feature` bubbles spilling over a cup.
   - **Exact Verbatim Tokens:** `Bill Gates`, `Gemini Neon`, `Gemini Argon`, `Antigravity`, `Claude Code`, `feature creep`

2. **The Paris 3D Demo Spiral**
   - **Bullets / Micro-Diagram:**
     - Started simple: `Paris in 3D` buildings, monuments & Metro in `Gemini Argon`.
     - Ballooned into walking tours, nationality quiz, `les grandes lignes`, weather, marathons (`Race Condition`), plus requests for `Sydney`, `Rio`, `San Francisco`, `New York`, `Zurich`, `Warsaw`.
     - Lesson: had to say `'no'` to colleagues—and to himself.
   - **Icon / Doodle Metaphor:** Eiffel Tower + Metro icon surrounded by spiraling feature tags (`+ Weather`, `+ Trains`, `+ 6 Cities`) halted by a bold `NO` sign.
   - **Exact Verbatim Tokens:** `Paris in 3D`, `les grandes lignes`, `Sydney`, `Rio`, `San Francisco`, `New York`, `Zurich`, `Warsaw`, `Race Condition`

3. **Why Constraints Helped Products**
   - **Bullets / Micro-Diagram:**
     - Effort and time used to be the natural brake pedal on bad or distracting ideas.
     - Every bolted-on setting dilutes a product's soul; users genuinely appreciate clarity (`less is more`).
     - Minimalism in `Duet` (`2019` *10 Lessons*): two spinning vessels on a ring, grasped from `5 feet` away.
   - **Icon / Doodle Metaphor:** Car brake pedal beside a crisp circle with two small spinning dots (`Duet`) contrasting against a cluttered gear-filled box.
   - **Exact Verbatim Tokens:** `Duet`, `2019`, `10 Lessons from Duet`, `less is more`, `5 feet`

4. **The Power of Saying "No"**
   - **Bullets / Micro-Diagram:**
     - Time scarcity used to enforce focus for free; now the discipline must come from us.
     - Steve Jobs / Tim Cook: focus means saying `no` to `100` other good ideas.
     - Hardest skill today: hitting delete on a working `10-minute` AI prototype that muddies the core.
   - **Icon / Doodle Metaphor:** Scissors / trash bin cutting away a shiny `10-min prototype` branch while safeguarding a central North Star diamond.
   - **Exact Verbatim Tokens:** `Steve Jobs`, `Tim Cook`, `Apple`, `10 minutes`, `Say 'No'`

5. **Five Filters for Focus**
   - **Bullets / Micro-Diagram:**
     - `One sentence` test (cut `"…and it also…"`) & `Over the shoulder` test (`5 seconds` clarity).
     - Count `maintenance & attention cost`, not build cost—user attention is finite.
     - Keep a `"not now"` folder & `prototype to throw away` on disposable branches.
   - **Icon / Doodle Metaphor:** Funnel filtering 5 mini doodles: `1-line` card, `5s` stopwatch/eye, `"not now"` folder, and pruned branch.
   - **Exact Verbatim Tokens:** `"one sentence" test`, `"over the shoulder" test`, `5 seconds`, `"not now" folder`, `Prototype to throw away`, `focus is everything`

---

### 4. `embeddinggemma_search`
- **Exact Title:** In-browser semantic search with EmbeddingGemma
- **Author:** Guillaume Laforge
- **Publication / Date:** glaforge.dev — September 8, 2025
- **Source URL:** `https://glaforge.dev/posts/2025/09/08/in-browser-semantic-search-with-embeddinggemma/`
- **Short Display URL:** `glaforge.dev/posts/2025/09/08/in-browser-semantic-search-with-embeddinggemma`
- **Core Thesis:** Combining Google's compact `EmbeddingGemma` model (`308M` parameters) with HuggingFace `Transformers.js` and a `GitHub Actions` weight-bundling build enables a private, offline-capable, zero-server-cost semantic search app running entirely in the browser.

#### Sections (5)
1. **Why Client-Side AI Search?**
   - **Bullets / Micro-Diagram:**
     - `Privacy`: queries and documents never leave the user's device.
     - `Zero server costs`: no GPU backend—static files hosted on `Firebase Hosting` (or `GitHub Pages`).
     - `Low latency & Offline-first`: instant local ranking once cached in browser.
   - **Icon / Doodle Metaphor:** Browser window with padlock (`Privacy`), crossed-out cloud server (`$0`), and offline lightning bolt.
   - **Exact Verbatim Tokens:** `Privacy`, `Zero server costs`, `Low latency`, `Offline-first`, `Firebase Hosting`, `GitHub Pages`

2. **`EmbeddingGemma` + `Transformers.js` Engine**
   - **Bullets / Micro-Diagram:**
     - `EmbeddingGemma` (`308M` params, `Gemma 3` base): SOTA `<500M` on `MTEB`, `100+` languages, `<200MB` quantized (`q4`).
     - `Matryoshka Representation Learning (MRL)`: `768` dims truncatable to `512 / 256 / 128`.
     - `Transformers.js` (`@huggingface/transformers`) handles tokenizer, cache & browser execution.
   - **Icon / Doodle Metaphor:** Nested Matryoshka dolls (`768 → 128`) beside a `<200MB q4` chip and HuggingFace/JS gear icon.
   - **Exact Verbatim Tokens:** `EmbeddingGemma`, `308M`, `Gemma 3`, `MTEB`, `100+`, `<200MB`, `q4`, `Matryoshka Representation Learning (MRL)`, `768`, `512`, `256`, `128`, `Transformers.js`, `HuggingFace`

3. **Core Pipeline in `embeddingService.ts`**
   - **Bullets / Micro-Diagram:**
     - Singleton `init()`: `AutoTokenizer.from_pretrained("/model/")` & `AutoModel.from_pretrained(..., { dtype: "q4" })`.
     - Required prefixes: `"task: search result | query: "` & `"title: none | text: "`.
     - `embed()`: tokenize -> `sentence_embedding` -> `matmul` with transpose to rank docs.
   - **Icon / Doodle Metaphor:** 3-stage flowchart (`Prefix + Tokenize` -> `Model (q4)` -> `matmul Similarity Matrix`).
   - **Exact Verbatim Tokens:** `embeddingService.ts`, `AutoTokenizer.from_pretrained`, `AutoModel.from_pretrained`, `dtype: "q4"`, `task: search result | query: `, `title: none | text: `, `sentence_embedding`, `matmul`, `Vite`, `React`, `Tailwind CSS`

4. **Visualizing 128-Dim Fingerprints**
   - **Bullets / Micro-Diagram:**
     - Displays a colored cell strip of the first `128` dimensions (`MRL`) for each query and document.
     - Color intensity shows vector values so matching semantic patterns stand out visually.
     - UI vibe-coded with `Google AI Studio` and `Gemini CLI`.
   - **Icon / Doodle Metaphor:** Two aligned color-heatmap barcode strips (`Query 128d` vs `Doc 128d`) linked by matching column highlights (`≈`).
   - **Exact Verbatim Tokens:** `128`, `768`, `MRL`, `Google AI Studio`, `Gemini CLI`

5. **CI/CD Model-Bundling & Demo**
   - **Bullets / Micro-Diagram:**
     - Weights are too large for Git; `GitHub Actions` runs `git-lfs` to clone `onnx-community/embeddinggemma-300m-ONNX` into `public/model`.
     - `npm ci && npm run build` packages weights into `dist` -> deploys to `Firebase Hosting`.
     - Live Demo: `embedding-gemma.web.app` | Repo: `github.com/glaforge/embedding-gemma-semantic-search`.
   - **Icon / Doodle Metaphor:** CI/CD conveyor (`git-lfs clone` -> `Vite build dist` -> Firebase flame rocket).
   - **Exact Verbatim Tokens:** `GitHub Actions`, `git-lfs`, `onnx-community/embeddinggemma-300m-ONNX`, `public/model`, `npm ci && npm run build`, `https://embedding-gemma.web.app/`, `https://github.com/glaforge/embedding-gemma-semantic-search`, `Guillaume Laforge`, `September 8, 2025`
