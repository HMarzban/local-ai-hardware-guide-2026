# AGENTS.md — Local AI Hardware Guide (Late 2026)

Project memory and engineering invariants for humans and AI agents working on this repository.

## 1. Repository Map & Live Deployment

- **GitHub Repo:** `https://github.com/HMarzban/local-ai-hardware-guide-2026` (`main` branch)
- **GitHub Pages (root `/`, `.nojekyll`):**
  - English (LTR): `https://hmarzban.github.io/local-ai-hardware-guide-2026/`
  - Persian / فارسی (RTL): `https://hmarzban.github.io/local-ai-hardware-guide-2026/#l=fa`
- **Files:**
  - `index.html` — Self-contained interactive bilingual advisor (zero build step, zero frameworks, zero external CDN dependencies).
  - `compact_local_ai_hardware_comparison_2026.md` — Audited 14-section source-of-truth reference report (Dec 6, 2026).
  - `scripts/reconcile_all_metrics.py` — Canonical Python verification model for single-node, cluster, power/TCO, cold-load, and OMB F&A math.
  - `assets/fonts/` — Self-hosted `Vazirmatn` font files (`Regular`, `Medium`, `SemiBold`, `Bold`, SIL OFL 1.1) + `LICENSE.txt`.
  - `README.md` — User-facing overview and usage guide.
  - `CHANGELOG.md` — Chronological record of shipped features, UX improvements, and fixes.

## 2. Data & Math Invariants (Non-Negotiable)

1. **Zero fabricated benchmarks:** Unmeasured speeds MUST stay `null`, memory-exceeding entries MUST stay `'oom'`, and estimated values MUST be explicitly flagged (`est: true` / `*`). Never invent synthetic decode speeds or TTFT fallbacks (e.g., `+ 32K TTFT` in Lens 2 is strictly hidden unless `model.ttfat32k` exists).
2. **Three-way parity:** `scripts/reconcile_all_metrics.py`, `compact_local_ai_hardware_comparison_2026.md`, and `DATA` inside `index.html` must stay mathematically identical.
   - Dataset size: **37 hardware configurations** (20 `single` + 17 `cluster`/4U) and **12 verified open-weight models**.
   - Canonical OMB 2 CFR 200.313 (`$10,000` cap, `55%` F&A) checkpoints:
     - QuietBox 2 (`$9,999`): grant cost **`$15,498`** (`+$5,499` F&A; `$1` cliff).
     - `2× M5 Ultra 256 GB (64c)` (`$19,548` all-in): grant cost **`$30,299`** (per-unit trap; `$9,499/unit < $10k`).
     - `2× M5 Ultra 256 GB (80c EDU)` (`$22,148` all-in): grant cost **`$22,451`** (exempt compute units, `$550` BOM taxed → saves **`$7,848`** all-in / **`$7,849`** bare vs. 64c).
   - Canonical 6 preset `#1` winners (`SCORER.scoreSystem`):
     - `acad_15k` → `Dell T2 PRO 6000`
     - `quiet_6k` → `Mac Studio M5 Max`
     - `budget_35k` → `Strix Halo 128G`
     - `hybrid_25k` → `Hybrid 3-Node Rack`
     - `front_45k` → `4× M5U 256G (64c)`
     - `mri_120k` → `4× PRO 6000 Max-Q 4U`
3. **Calm academic/engineering copy:** No exclamation marks (`!`), no hype superlatives, no ALL-CAPS shouting, and no leaked internal `(Section X.Y)` / `(بخش X.Y)` citations in UI strings.

## 3. Frontend Architecture & Safety Invariants

- **Safe DOM only:** Never use `innerHTML`, `outerHTML`, `eval`, or `document.write`. Build all DOM via `el()` and `svgEl()`.
- **Zero external requests:** Self-hosted `Vazirmatn` in `./assets/fonts/` and inline SVG favicon (`data:image/svg+xml`). Keep `@layer tokens, base, components, motion, responsive, print;` as the first statement inside `<style>`, followed by `@font-face`.
- **Persistent control shells:** Never wipe `#panel-tco` 4-control console or `#panel-matrix` search toolbar on `oninput` (causes slider drag interruption / search focus loss). Gate shell rebuilds on `panel.dataset.lang !== s.lang` and invalidate via `UI.invalidateLocalizedCaches()` on language switches.
- **Auto-sync with manual override tracking:** `STORE._manual` (`circuit`, `tco`, `rack`, `rackCircuit`) lets Finder results auto-seed Lens 3 (`tcoSysA/B`), Lens 4 (`rackCircuit`, top cluster `rackId`), and stacked TCO bars until the user manually changes a lens picker.
- **URL Hash schema & `Number(null)` trap:**
  - Supported hash params: `l` (`en|fa`), `t` (tab), `m` (mission), `b` (budget), `c` (circuit), `tm` (targetModel), `q` (quiet), `ms` (multiStudent), `po` (poRequired), `fc` (faCap), `fr` (faRate), `h` (hrsPerDay), `k` (kwhRate `0.01..0.60`), `mod` (selectedModelId), `rk` (rackId), `cmp` (compareIds).
  - **Critical invariant in `hydrateFromHash()`:** `num()` MUST guard `if (!p.has(k)) return null;` before `Number(p.get(k))`. Without it, `Number(null) === 0` clamps missing params to their lower bounds (`$2,500`, `0.5h/d`, `$0.01/kWh`).
  - Always call `STORE.flushHash()` synchronously before copying `location.href` (`Share` and `Copy Quote Brief`).
- **True non-linear budget slider ticks:** `.ticks-row` uses `position: relative` inside a `dir="ltr"` `.budget-track-wrap`, positioning each `.tick-btn` at `left: calc(9px + (100% - 18px) * budgetToSlider(val) / 1000)`. Default HTML slider `value="393"` matches `budgetToSlider(15000)`.
- **Keyboard shortcuts:** Guard global shortcuts with `if (ev.metaKey || ev.ctrlKey || ev.altKey) return;` (protects `Cmd+1..5`), bind Glossary to physical `ev.code === 'KeyG'` (works on Persian keyboard layout), and flip tab `ArrowRight`/`ArrowLeft` step sign when `isFa()`.

## 4. Persian (`فارسی`) & RTL Invariants

- **Typography & shaping:**
  - `html[lang="fa"], html[dir="rtl"]` sets `--font-display` and `--font-sans` to `"Vazirmatn", Tahoma, system-ui, sans-serif`, AND includes `"Vazirmatn"` as fallback inside `--font-mono` so Persian words inside `.num` cells keep connected cursive shaping.
  - Keep `letter-spacing: 0 !important; text-transform: none;` on Persian headings, labels, pills, and table headers (tracking breaks Persian letter joining).
  - Follow strict Persian orthography: ZWNJ (`نیم‌فاصله`, `\u200c`), Persian `ی`/`ک` (zero Arabic `ي`/`ك`/`ة`), zero em dashes (`—`), zero bureaucratic filler (`می‌باشد`, `لازم به ذکر است`).
- **Logical CSS & RTL geometry:**
  - Use logical CSS properties (`inset-inline-*`, `border-inline-*`, `padding-inline-*`, `text-align: start/end`). Desktop `.inspector-drawer` slides from the left under `html[dir="rtl"]`; mobile stays a bottom sheet.
  - Keep `.chart-frame svg`, `.gauge-card svg`, `svg.fit-ring`, `.thermal-track`, `.budget-track-wrap`, and `.cli-block` LTR (`direction: ltr`).
  - `.tab-slider` uses sibling `getBoundingClientRect()` delta (`activeRect.right - firstRect.right` in RTL, `activeRect.left - firstRect.left` in LTR) + `ResizeObserver` on `#lens-tablist` + `document.fonts.ready` re-sync (immune to browser RTL `scrollLeft` differences and font-swap width shifts).
- **Automatic BiDi isolation:** `fixFaBidi()` merges leading signs (`+`, `-`, `~`, `−`) before LRI isolates and wraps `$` amounts, signed `%`, and `≤`/`≥` units in `\u2066...\u2069`, which `appendBidiText()` inside `el()` emits as real `<bdi dir="ltr">` elements on non-raw tags.
- **International / Iranian defaults:**
  - `eu_230v` represents `220–230V / 16A (EU / Iran · 2,760 W)`. Switching to `fa` without a manual circuit choice defaults `circuit` and `rackCircuit` to `eu_230v`.
  - In `fa`, `دانشگاه و پژوهشگاه` (`mode-uni`) enables `multiStudent: true, poRequired: true` while leaving U.S. OMB `faCap` opt-in (`0`).
  - Lens 3 electricity slider starts at `$0.01/kWh` and includes an `Iran $0.02` (`ایران $0.02`) preset.
- **i18n coverage:** Every `tr(enStr, 'faPath')` key must resolve inside `I18N_FA` (293 static/table keys + all 37 systems + all 12 models).

## 5. Verification Checklist Before Committing

Run all checks after any edit to `index.html`, `scripts/reconcile_all_metrics.py`, or `compact_local_ai_hardware_comparison_2026.md`:

```bash
# 1. Reconcile canonical math model
python3 scripts/reconcile_all_metrics.py > /dev/null

# 2. Extract <script> and check JS syntax + zero unsafe DOM sinks
python3 -c '
import re, subprocess, pathlib
html = pathlib.Path("index.html").read_text(encoding="utf-8")
assert "innerHTML" not in html and "outerHTML" not in html and "document.write" not in html
js = re.search(r"<script>([\s\S]*)</script>", html).group(1)
p = pathlib.Path("/tmp/check_index.js"); p.write_text(js, encoding="utf-8")
subprocess.run(["node", "--check", str(p)], check=True)
print("JS SYNTAX & SAFE DOM: PASS")
'

# 3. Verify locally in browser (EN LTR & #l=fa RTL, 1440x900 & 375x812):
#    - 0 console errors, 0 404s, 0px horizontal overflow
#    - 4/4 Vazirmatn weights loaded from ./assets/fonts/
#    - #tab-slider aligned (<=1px delta) and budget thumb aligned with $15k tick
python3 -m http.server 8000
```

## 6. Release & Sync Hygiene

- Keep `AGENTS.md` concise and under 24 KB.
- Whenever shipping meaningful UI, data, or localization changes, update `CHANGELOG.md`, `README.md`, and `AGENTS.md` in the same flow.
- Keep commits local unless explicitly asked to push to `origin main` (pushing to `main` automatically triggers a GitHub Pages rebuild).
