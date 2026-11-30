# Sketchnote Prompt Framework & SVG Animation Evaluation Report

> **Owner:** `@evaluator`  
> **Scope:** Phase 1 `1:1` / `9:16` Code Review, Round 1 & Round 2 `gemini-nano-banana-2.1` Prompt Evaluation, and Phase 2 Approach A (`svg_anim/`) 4-Gate Verification across `16:9`, `1:1`, and `9:16`.  
> **Audit Tooling:** [`research/sketchnote_prompt_eval/check_sketchnote.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/research/sketchnote_prompt_eval/check_sketchnote.py), [`svg_anim/audit_svg_anim.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/audit_svg_anim.py).

---

## 1. Executive Summary

- **Phase 1 Code Review (`1:1` & `9:16` Tightening):** **APPROVED** with zero regressions to `16:9` or `9:16`. Added first-class `1:1` support (`1080x1080` SVG/video canvas, `2160x2160` 4K master, `_hand_screen_scale = 0.72`, `360x360` audit tiles, player + gallery integration) and lowered portrait `9:16` `effective_min_w_frac` from `0.52` to `0.40` when `bw <= 0.54 * canvas_w`.
- **Prompt Framework v1 → v2 (`gemini-nano-banana-2.1` @ `4K`):**
  - Round 1 exposed 4 concrete failure modes: (1) full-card flat fills on the `watercolor` preset (`24.68%` global white), (2) tight `< 2.5%` outer margins (`85.62%` border purity on `embeddinggemma_16x9_fluo`), (3) 3 text typos/overlaps in `embeddinggemma_9x16_pastel` cluster `04`, and (4) minor icon/diagram flaws (`N -> 1` drawn as `1 -> 1`, micro-HTML inside a monitor, literal quotes on a title ribbon).
  - Prompt Framework v2 (`>= 4%` outer `#FFFFFF` margin, watercolor anti-flood rule, no banner quotes/micro-HTML, explicit `3 -> 1` aggregation boxes) + `--previous-interaction-id` surgical repair resolved **every single defect**. All 4 winning `4K` sketchnotes (`08..11`) scored **0 typos**, `#FFFFFF` pure white backgrounds (`93.79%–100.0%` border `>=250`, `70.16%–73.11%` global `>=250`), and `20.92:1–21.0:1` ink contrast.
- **9:16 Tight-Zoom Breakthrough:** Switching `9:16` from stacked horizontal cards ([`07_sketchnote_studio_9x16.jpg`](file:///Users/glaforge/Projects/sketchnote-omni-animation/inputs/07_sketchnote_studio_9x16.jpg), body `cw/W = 0.945–0.953`, **`1.050x–1.058x` zoom**) to a **2-column staggered zig-zag layout** (`10_whats_worth_doing_9x16`, `11_embeddinggemma_9x16`) unlocked **`1.581x–2.427x` body zoom** (`cw/W = 0.412–0.632`) with diagonal horizontal+vertical camera pans.
- **Phase 2 SVG Animation 4-Gate Audit (`08..11`):** All 4 promoted slugs passed `uv run svg_anim/audit_svg_anim.py --slug <SLUG> --gate all` with **`issues == []`**, `0` LTR violations, `99.95%–99.98%` ink reveal coverage, `0.9812–0.9838` white-normalized SVG SSIM, `-240.0 dBFS` digital pause silence, and unified [`results_svg/gallery.html`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/gallery.html) (`01..11`).

---

## 2. Phase 1 Code Review Summary (`1:1` Support & `9:16` Portrait Tightening)

Verified directly across all modified files:
- [`scripts/make_blank_canvas.sh`](file:///Users/glaforge/Projects/sketchnote-omni-animation/scripts/make_blank_canvas.sh) & [`scripts/make_blank_canvas.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/scripts/make_blank_canvas.py): Added `--pad-1x1` / `--aspect 1:1` using `_even_target_dims(w, h, 1, 1)`.
- [`svg_anim/analyze_structure.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/analyze_structure.py): Added `"1:1"` to `--aspect-ratio` (`0.85 <= src_w/src_h <= 1.15` → `1080x1080`), updated `plan_macro_sections_from_scratch` prompts to keep `9:16` left/right columns separate and `1:1` body sections `<= 62%` W & H, and updated `compute_zoom_box_1920` so portrait `effective_min_w_frac` drops to `0.40` when `bw <= 0.54 * canvas_w`.
- [`svg_anim/vectorize_sketchnote.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/vectorize_sketchnote.py): Auto-detects `1:1` (`1080x1080`) when `plan["canvas"]` is absent and emits `"aspect_ratio": "1:1"` in `elements_manifest.json`.
- [`svg_anim/animate_svg.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/animate_svg.py): Added `"1:1"` (`1080x1080`) to `--aspect-ratio` and `build_timeline` (with `min_w = 620.0` for `1:1` retargeting).
- [`svg_anim/hand_rig.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/hand_rig.py): `_hand_screen_scale` returns `0.72` for `1:1` (`0.62` for `9:16`, `0.90` for `16:9`).
- [`svg_anim/build_player.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/build_player.py): `build_gallery` detects `"1:1"` `ar_label` and `_player_1x1.html` / `_anim_1x1.mp4` links; player CSS binds `aspect-ratio: __OUT_W__ / __OUT_H__`.
- [`svg_anim/audit_svg_anim.py`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/audit_svg_anim.py): Gate 1 allows `max_w_frac = min(1.0, (ink_bw + 24.0) / canvas_w)` strictly when `is_banner` (`order == 1`) and `ink_bw > 0.64 * canvas_w` (for unsplit continuous title ribbons/boxes), while keeping strict `<= 0.62` on all `16:9` / `1:1` body sections; Gate 3 uses `(360, 360)` tiles for `1:1` contact sheets and allows `yuv420p` non-mod-16 paper rounding `>= 252`.

*(Non-blocking note: [`svg_anim/build_player.py#L760`](file:///Users/glaforge/Projects/sketchnote-omni-animation/svg_anim/build_player.py#L760) JS fallback for `HAND_SCR_SCALE` only checks `OUT_H > OUT_W ? 0.62 : 0.90` when `hand_track.hand_screen_scale` is omitted, which does not trigger when `hand_rig.py` runs.)*

---

## 3. Quantitative Baseline vs Round 1 vs Round 2 (`check_sketchnote.py`)

Thresholds: Border median RGB `>= 252`, Border `>=250` `>= 90%`, Global `>=250` `>= 65%` (pure `#FFFFFF` canvas without full-card tint flood), `9:16` body card widths `<= 52%` (`0.52W`), and `0` typos against [`articles_briefs.md`](file:///Users/glaforge/Projects/sketchnote-omni-animation/research/sketchnote_prompt_eval/articles_briefs.md).

| Stage & Image | Resolution (AR) | Border Med RGB | Border `>=250` | Global `>=250` | Ink Contrast | Highlights Area (`L_med`) | Body `max_w` / `center_ink` | Typos | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ref** `05_agent_skills_in_practice.jpg` | `5504x3072` (`16:9`) | `[254,255,254]` | `94.66%` | `72.40%` | `20.92:1` | `14.08%` (`224`) | `2x2`, `max_w=0.482` | `0` | Ref Baseline |
| **Ref** `07_sketchnote_studio_9x16.jpg` | `1536x2752` (`9:16`) | `[255,255,253]` | `99.75%` | `67.83%` | `20.84:1` | `12.91%` (`225`) | Stacked, **`max_w=0.938`**, `wide>52%=6`, `center_ink=14.35%` | `2` (`Opx`) | Anti-Pattern (`1.05x` zoom) |
| **R1** `quanta_ai_math_16x9_pastel.jpg` | `5504x3072` (`16:9`) | `[255,255,255]` | `96.48%` | `68.01%` | `20.92:1` | `15.59%` (`224`) | `3+2` grid (`<=46%`) | `0` (quotes on banner) | Near-Pass → v2 |
| **R1** `knowledge_repr_1x1_fluo.jpg` | `4096x4096` (`1:1`) | `[255,255,255]` | `93.78%` | `70.44%` | `20.92:1` | `13.03%` (`202`) | Hub+4 corners (`<=45%`) | `1` (`<analyzing'>` + hand + `N->1`) | Needs v2 |
| **R1** `whats_worth_doing_9x16_watercolor.jpg` | `3072x5504` (`9:16`) | `[255,255,255]` | `100.0%` | **`24.68%` (FAIL)** | `21.00:1` | **`62.57%`** (`222`) | 2-col (`<=44%`), `center_ink=4.12%` | `0` | **Fail (flooded cards)** |
| **R1** `embeddinggemma_9x16_pastel.jpg` | `3072x5504` (`9:16`) | `[255,255,255]` | `99.58%` | `72.30%` | `20.92:1` | `11.51%` (`220`) | 2-col `max_w=0.438`, `center_ink=2.35%` | **`3`** (`04` garbles) | **Fail (typos)** |
| **R1** `embeddinggemma_16x9_fluo.jpg` | `5504x3072` (`16:9`) | `[255,255,255]` | **`85.62%` (FAIL)** | `64.27%` | `20.92:1` | `12.72%` (`199`) | `3+2` grid, tight outer edge | `0` | **Fail (margins)** |
| **R2** `quanta_ai_math_16x9_pastel.jpg` | `5504x3072` (`16:9`) | `[255,255,255]` | **`96.81%`** | **`70.16%`** | `21.00:1` | `14.43%` (`224`) | `3+2` grid, `>=4%` margin | **`0`** | **PROMOTED → `08`** |
| **R2** `knowledge_repr_1x1_fluo.jpg` | `4096x4096` (`1:1`) | `[255,255,255]` | **`93.79%`** | **`71.28%`** | `20.92:1` | `8.95%` (`205`) | Hub+4 corners (`<=45%`) | **`0`** | **PROMOTED → `09`** |
| **R2** `whats_worth_doing_9x16_watercolor.jpg` | `3072x5504` (`9:16`) | `[255,255,255]` | **`100.0%`** | **`73.11%`** | `21.00:1` | `11.63%` (`231`) | 2-col **`max_w=0.502`**, `wide>52%=0`, `center_ink=2.75%` | **`0`** | **PROMOTED → `10`** |
| **R2** `embeddinggemma_9x16_pastel.jpg` (`4a` v2) | `3072x5504` (`9:16`) | `[255,255,255]` | `98.12%` | `69.30%` | `21.00:1` | `12.53%` (`219`) | 2-col (`title_span=0.952` wide) | `0` (`2` `\|` leaks) | Superseded by `4b` |
| **R2** `embeddinggemma_9x16_pastel_conv_repair.jpg` (`4b`) | `3072x5504` (`9:16`) | `[255,255,255]` | **`99.60%`** | **`72.53%`** | `20.92:1` | `11.68%` (`219`) | 2-col **`max_w=0.438`**, `wide>52%=0`, `center_ink=2.24%` | **`0`** | **PROMOTED → `11`** |
| **R2** `embeddinggemma_16x9_fluo.jpg` | `5504x3072` (`16:9`) | `[254,255,255]` | **`95.81%`** | **`72.97%`** | `20.92:1` | `10.81%` (`197`) | `3+2` grid, `>=4%` margin | **`0`** | **PASS (Comparison)** |

---

## 4. Rubric Scores & Verbatim Content Audit (Round 1 vs Round 2)

Scored on 6 criteria (`1–10`): **Bg** (Background Purity), **Ink** (Ink & Typography Fidelity), **Hi** (Highlight Aesthetics), **Lay** (Zoom-Friendly Spatial Layout), **SVG** (SVG-Vectorization Readiness), **Faith** (Article Faithfulness).

| Run | Bg | Ink | Hi | Lay | SVG | Faith | Avg | Specific Findings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **R1** `quanta_ai_math_16x9_pastel` | 9.5 | 9.5 | 9.5 | 9.5 | 9.5 | 10.0 | **9.58** | 0 typos; unintended quotes `"..."` on banner; `(12 hours)` close to right edge of `03`. |
| **R2** `quanta_ai_math_16x9_pastel` (`08`) | **9.5** | **10.0** | **9.5** | **9.5** | **9.5** | **10.0** | **9.67** | Quotes removed; all verbatim tokens exact (`Konstantin Kakaes`, `April 13, 2026`, `5/6`, `>5/10`, `AlphaEvolve`, `67`, `23`, `36`, `Bruhat`, `n = 2^4`, `Nesterov 1983 (12h)`, `DeepThink`, `FullProof`, `Joel David Hamkins`, `Ken Ono`, `Igor Pak`, `π + e`, `Akshay Venkatesh`, full URL). |
| **R1** `knowledge_repr_1x1_fluo` | 9.0 | 8.0 | 9.0 | 9.0 | 9.0 | 8.5 | **8.75** | Main text clean, but `01` monitor contained `<analyzing'>` + hand holding paper, and `04` `N -> 1` drew `1 -> 1`. |
| **R2** `knowledge_repr_1x1_fluo` (`09`) | **9.5** | **10.0** | **9.5** | **9.5** | **9.5** | **10.0** | **9.67** | Removed hand & micro-HTML (`{}` + clean bars); fixed `2) [3 stacked boxes] -> [1]` in `04`; all tokens exact (`Florence Venisse`, `CoffeeCup.tech`, `Oct 19, 2026`, `RAG`, `llms.txt`, `Jeremy Howard`, `2024`, `Aug 2026`, `Confluence`, `reStructuredText`, `AsciiDoc`, `JSON-LD`, `Schema.org`, `Mermaid`, `MCP`, `OKF v0.2`, `June 2026`, `LangChain OpenWiki CLI`, full URL). |
| **R1** `whats_worth_doing_9x16_watercolor` | 4.5 | 9.5 | 4.0 | 9.5 | 6.5 | 9.5 | **7.25** | 0 typos and great 2-col staggered layout, but cards flooded edge-to-edge with flat pastel fills (`62.57%` area, `24.68%` white). |
| **R2** `whats_worth_doing_9x16_watercolor` (`10`) | **10.0** | **9.5** | **9.5** | **9.5** | **9.5** | **10.0** | **9.67** | Card interiors pure `#FFFFFF` (`73.11%` global white); localized translucent watercolor clouds (`11.63%`, `L_med=231`); all tokens exact (`Tom Greenaway`, `26 Nov, 2026`, `Bill Gates`, `Gemini Neon`, `Gemini Argon`, `Antigravity`, `Claude Code`, `Paris in 3D`, `les grandes lignes`, `Race Condition`, `Sydney`, `Rio`, `SF`, `NY`, `Zurich`, `Warsaw`, `Duet (2019)`, `5 feet`, `Steve Jobs / Tim Cook`, `10-minute`, `100`, `Focus is everything.`, full URL). |
| **R1** `embeddinggemma_9x16_pastel` | 9.5 | 5.5 | 9.0 | 9.5 | 9.0 | 9.0 | **8.58** | Clean 2-col layout (`max_w=0.438`), but cluster `04` had `FINGERPRIITS`, overlapping `Doc 128d`, `Google AI Stiaio`. |
| **R2a** `embeddinggemma_9x16_pastel` (v2 1-shot) | 9.5 | 8.5 | 9.0 | 8.5 | 9.0 | 9.5 | **9.00** | Fixed all 3 typos, but full-width browser header (`95.2%`) and 2 trailing `\|` prompt-delimiter leaks in `01`/`02`. |
| **R2b** `embeddinggemma_9x16_pastel_conv_repair` (`11`) | **10.0** | **10.0** | **9.0** | **9.5** | **9.5** | **10.0** | **9.67** | `--previous-interaction-id` surgical repair kept R1's compact header & 2-col layout (`max_w=0.438`) and cleanly fixed `128-DIM FINGERPRINTS`, `Doc 128d`, and `Google AI Studio`. All tokens exact (`Guillaume Laforge`, `Sept 8, 2025`, `308M`, `Gemma 3`, `100+`, `MTEB`, `<200MB`, `q4`, `MRL`, `768 -> 512 / 256 / 128`, `Transformers.js`, `embeddingService.ts`, `AutoTokenizer`, `AutoModel`, `task: search result \| query:`, `title: none \| text:`, `sentence_embedding`, `matmul`, `onnx-community/embeddinggemma-300m-ONNX`, `npm ci && npm run build`, `embedding-gemma.web.app`, full repo & post URLs). |
| **R1** `embeddinggemma_16x9_fluo` | 7.5 | 9.5 | 9.0 | 8.5 | 8.5 | 10.0 | **8.83** | 0 typos, but cards touched outer `<2.5%` edges (`85.62%` border purity) and long `03 -> 04` arrow hugged bottom card borders. |
| **R2** `embeddinggemma_16x9_fluo` | **9.5** | **9.5** | **9.0** | **9.5** | **9.0** | **10.0** | **9.42** | `>=4%` outer margin lifted border purity to `95.81%`, `03 -> 04` arrow cleanly routed through center horizontal gutter, 0 typos. |

---

## 5. Phase 2 SVG Animation 4-Gate Verification (`08..11`)

All 4 primary deliverables were verified directly by running `uv run svg_anim/audit_svg_anim.py --slug <SLUG> --gate all` (all exited `0` with `issues == []`) and visually inspecting `structure_overlay.png`, `rendered_vs_orig.png`, `diff_5x.png`, `contact_sheet.png`, `section_progression.png`, `ltr_progression.png`, `frame_first.png`, and `frame_last.png` via `read_file`.

### 5.1 Quantitative Audit Matrix

| Metric | `08_quanta_ai_math_16x9` (`16:9`) | `09_knowledge_repr_1x1` (`1:1`) | `10_whats_worth_doing_9x16` (`9:16`) | `11_embeddinggemma_9x16` (`9:16`) | `07_sketchnote_studio_9x16` (Ref `9:16`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Output Resolution / MP4** | `1920x1080` · `53.65s` · `42.75 MB` | `1080x1080` · `66.63s` · `43.65 MB` | `1080x1920` · `68.21s` · `51.82 MB` | `1080x1920` · `65.89s` · `48.59 MB` | `1080x1920` |
| **Sections / Sub-items** | `6` / `66` | `7` / `65` | `7` / `74` | `7` / `71` | `6` / `60` |
| **Banner `S1` Zoom (`cw/W`)** | `1.226x` (`0.8156`) | `1.056x` (`0.9472`) | `1.390x` (`0.7194`) | `1.083x` (`0.9231`) | `1.087x` (`0.9204`) |
| **Body Zoom Range (`cw/W`)** | **`1.701x–2.322x`** (`0.431–0.588`) | **`1.614x–1.905x`** (`0.525–0.619`) | **`1.728x–2.374x`** (`0.421–0.579`) | **`1.581x–2.427x`** (`0.412–0.632`) | `1.050x–1.058x` (`0.945–0.953`) |
| **SVG Paths / Size (`gzip`)** | `6,329` / `1743.8 KB` (`209.9 KB`) | `6,834` / `1864.9 KB` (`191.5 KB`) | `8,369` / `2430.9 KB` (`257.5 KB`) | `5,750` / `1567.1 KB` (`196.2 KB`) | `4,989` / `1352.6 KB` (`180.1 KB`) |
| **`resvg` Render Time** | `401.04 ms` | `273.76 ms` | `359.59 ms` | `354.98 ms` | `314.75 ms` |
| **Ink Reveal Coverage** | `99.9683%` (`79` px diff) | `99.9492%` (`100` px diff) | `99.9811%` (`41` px diff) | `99.9788%` (`43` px diff) | `99.9727%` (`66` px diff) |
| **White-Norm SVG SSIM (`MAE_w`)** | **`0.98122`** (`2.875`) | **`0.98208`** (`3.059`) | **`0.98355`** (`2.669`) | **`0.98377`** (`2.514`) | `0.98290` (`3.274`) |
| **Last Frame vs Ref_w / SVG SSIM** | `0.97935` / `0.99330` | `0.97774` / `0.99074` | `0.97855` / `0.99209` | `0.98171` / `0.99413` | — |
| **LTR Blocks / Violations** | `22` / **`0`** | `19` / **`0`** | `22` / **`0`** | `28` / **`0`** | — |
| **Audio Pause / Ink / Fill RMS** | `-240.0` / `-22.86` / `-24.77 dBFS` | `-240.0` / `-22.51` / `-25.34 dBFS` | `-240.0` / `-22.20` / `-25.24 dBFS` | `-240.0` / `-22.35` / `-25.26 dBFS` | — |
| **Custom `--bg-color` / `--bg-image`** | `pass` | `pass` | `pass` | `pass` | — |
| **All-Gates `issues`** | **`[]` (PASS)** | **`[]` (PASS)** | **`[]` (PASS)** | **`[]` (PASS)** | `[]` |

### 5.2 Visual & Medium-Specific Observations
1. **`9:16` Tight Zoom Verification (`10` & `11` vs `07`):**
   - Inspecting `contact_sheet.png` and `section_progression.png` on [`10_whats_worth_doing_9x16`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/10_whats_worth_doing_9x16/audit/contact_sheet.png) and [`11_embeddinggemma_9x16`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/11_embeddinggemma_9x16/audit/contact_sheet.png) confirms smooth diagonal zig-zag camera pans across the 2 columns (`S2` left → `S3` right → `S4` left → `S5` right → `S6` left → `S7` right), zooming `1.581x–2.427x` into individual cards—a dramatic upgrade over [`07_sketchnote_studio_9x16`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/07_sketchnote_studio_9x16/audit/structure_report.json) (`1.050x–1.058x`).
2. **`1:1` End-to-End Verification (`09_knowledge_repr_1x1`):**
   - `1080x1080` MP4, interactive HTML player, SMIL SVG, `360x360` audit tiles, `diff_5x.png`, `ltr_progression.png`, and [`results_svg/gallery.html`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/gallery.html) (`01..11` present) all render cleanly with pure `#FFFFFF` first frames (`SSIM_vs_white >= 0.9999`), tight `1.614x–1.905x` zoom on `S2..S7`, and vivid `fluo-marker` fills preserved beneath `#111111` gel-pen ink (`SSIM_w = 0.98208`).
3. **Watercolor Highlights (`10_whats_worth_doing_9x16` standard vs `--fill-style watercolor`):**
   - **Standard vectorization (recommended primary deliverable):** Preserves Nano Banana's localized translucent watercolor washes (`SSIM_w = 0.98355`, `last_vs_svg = 0.99209`, `0` issues across all 4 gates).
   - **Procedural `--fill-style watercolor` (`10_whats_worth_doing_9x16_anim_wc.mp4`):** Verified via [`audit_wc.json`](file:///Users/glaforge/Projects/sketchnote-omni-animation/results_svg/10_whats_worth_doing_9x16/audit_wc.json) (`last_vs_ref_white_bg SSIM = 0.95668`, `last_vs_svg = 0.96518`; soft wet-edge SVG filter triggers 1 minor audio warning `AUDIO_WC_FILL_PERIODIC_MOD: mod_peak_ratio_gt4hz = 11.575 >= 10.0`). Because the v2 prompt already produces organic translucent watercolor washes natively, standard vectorization delivers higher fidelity (`0.9836` vs `0.9567` SSIM) with zero audio warnings.

---

## 6. Key Prompt Engineering & Pipeline Recommendations (v2.1+)

1. **Keep the 4 Prompt Framework v2 invariants mandatory** in [`prompt_spec.md`](file:///Users/glaforge/Projects/sketchnote-omni-animation/research/sketchnote_prompt_eval/prompt_spec.md): `>= 4%` pure `#FFFFFF` outer frame margins, watercolor anti-flood (`>= 65%` untouched `#FFFFFF` inside cards), no banner quotation marks or micro-HTML inside icons, and explicit input-box counts (`3 -> 1`) for aggregation diagrams.
2. **Avoid `|` as a prompt bullet delimiter** (v2.1 tweak): Use newlines or semicolons when specifying bullet items in prompts so Gemini never echoes trailing `|` characters (as observed in Round 2a `embeddinggemma_9x16_pastel`).
3. **Prefer compact `<= 62%`-wide headers without full-width outer frames** on `16:9`, `1:1`, and `9:16` (matching `05_agent_skills_in_practice` / `10_whats_worth_doing_9x16`) when `>= 1.5x` banner zoom is desired, and reserve `min(1.0, (ink_bw + 24)/W)` strictly for single unsplit title ribbons/boxes.
4. **Use `--previous-interaction-id` for surgical Round-2 typo repair** whenever layout and aesthetics already excel (verified cleanly on `11_embeddinggemma_9x16`), while keeping the one-shot v2 template rock-solid for fresh generations.
