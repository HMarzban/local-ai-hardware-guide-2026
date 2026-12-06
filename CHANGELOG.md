# Changelog

All notable changes to the **Local AI Hardware Guide (Late 2026)** repository are documented in this file.

## [2026-12-06] — Documentation, Project Memory & Changelog Sync

### Added
- Added [`AGENTS.md`](./AGENTS.md) capturing repository architecture, data/math parity invariants, Persian/RTL engineering rules, solved bugs, and verification commands for human contributors and future AI sessions.
- Added [`CHANGELOG.md`](./CHANGELOG.md) summarizing all shipped milestones and fixes.

### Changed
- Updated [`README.md`](./README.md) with direct links to `CHANGELOG.md`, `AGENTS.md`, URL hash parameters, and verification commands.

---

## [2026-12-06] — 4-Pillar UX, Practicality & International Upgrade (`4ff998f`)

### Added
- **Actionable Podium & 1-Click Compare:** Added a live verdict header above the Podium (`Top 3 for [Mission] · [N] of 37 fit`) with a single **`Compare Top 3 →`** action.
- **Verified Model Fit Everywhere:** Added an optional **Must-Run Model** selector in Step 3 (`tm=<modelId>` hash param) that gates out OOM/incompatible boxes, clickable verified model-speed chips directly on each Podium card (jumping straight into Lens 2), and a full **12-model compatibility matrix** (`Fast / Fits / OOM`) inside the `Inspect` drawer.
- **Score Transparency & Runner-Up Deltas:** Upgraded the 0–100 Fit Ring into an interactive button with weighted score-breakdown tooltips, added a 6-bar mission-weighted breakdown inside the `Inspect` drawer, added a `#1` **"Leads #2 on…"** callout, and added relative delta chips (`$5.4k cheaper`, `2.6× RAM`, `−14 dBA`) on `#2` and `#3`.
- **Procurement & TCO Shortcuts:** Added 1-click **`Copy Quote Brief`** (ready-to-email EN/FA hardware & IT specification) and **`Model in TCO →`** inside the `Inspect` drawer.
- **Explicit Wall-Outlet & International Lab Support:** Replaced the ambiguous `15A` toggle with an explicit circuit selector (`120V/15A`, `120V/20A`, `220–230V/16A EU/Iran`, `240V/30A`), defaulted Persian sessions (`#l=fa`) to `220–230V / 16A (2,760 W)` when no `#c=` is set, kept U.S. OMB `F&A` opt-in in Persian university mode, and lowered Lens 3 electricity rate floor to `$0.01/kWh` with an `Iran $0.02` preset.
- **Finder-to-Explorer Auto-Sync & Matrix Polish:** Auto-synced Lens 3 (`Local A / B` + stacked bars) and Lens 4 (`rackCircuit` + top cluster) to Finder picks until manually overridden, added hover cross-highlight between Podium cards and Scatter/Matrix rows, added a `Fits constraints only` toggle + empty-search recovery row in Lens 5, expanded Matrix search to Persian vendor aliases (`اپل`, `انویدیا`, `ای‌ام‌دی`, `اینتل`) and tech terms (`MIG`, `ECC`, `ROCm`, `TB5`, `Slurm`), and made `.gloss` terms tap- and keyboard-accessible.

### Fixed
- Fixed `hydrateFromHash()` coercing omitted numeric query parameters via `Number(null) === 0`, which previously reset `#l=fa` links to `$2,500`, `0.5h/d`, and `$0.01/kWh`.
- Fixed non-linear budget slider tick positioning (`$15k` tick now aligns directly under the thumb at `value="393"`) inside an LTR track so `$` signs never flip in RTL.
- Fixed `#tab-slider` initial sizing and font-swap drift with synchronous startup placement + `ResizeObserver`.
- Fixed Lens 2 simulator `+ 32K TTFT` checkbox to only appear for models with verified `ttfat32k` data (removed unmeasured fallback times).
- Fixed Lens 3 `Net (Less Salvage)` mode so stacked bar widths and KPI wells accurately reflect net cost after resale.
- Fixed `Tech Buyer` mode toggle leaving `MIG` enabled after switching back from `University / Grant`.
- Fixed `Share` and `Copy Quote Brief` potentially copying a stale URL during the 120ms hash debounce by flushing the URL hash synchronously first.
- Fixed EN `F&A` glossary typo (`capand...rentalsincur`), mobile `.bar-row` track clipping on `≤720px`, RTL `.delta-chip` word order, and `/favicon.ico` 404 console error via an inline SVG favicon.

---

## [2026-12-06] — Self-Hosted Vazirmatn Font (`fdd3268`)

### Added
- Bundled 4 SIL OFL 1.1 `Vazirmatn` font weights (`Regular` 400, `Medium` 500, `SemiBold` 600, `Bold` 700) and `LICENSE.txt` in [`assets/fonts/`](./assets/fonts/).

### Changed
- Replaced external Google Fonts `<link>` requests in `index.html` with local `@font-face` rules so Persian typography renders identically online, offline, and in restricted networks with zero third-party font calls.

---

## [2026-12-06] — Initial Release: Desloped Bilingual EN/FA Advisor, Report & GitHub Pages (`c4f3f5d`)

### Added
- Published [`index.html`](./index.html) to GitHub Pages (`main` root `/` + `.nojekyll`) with full **English (LTR)** and **Persian / فارسی (RTL)** localization (`I18N_FA` covering UI chrome, 6 presets, 6 missions, 5 explorer lenses, 12 glossary terms, 5-step PO checklist, 12 models, and all 37 hardware configurations).
- Included the audited 14-section reference document [`compact_local_ai_hardware_comparison_2026.md`](./compact_local_ai_hardware_comparison_2026.md) and canonical arithmetic verification script [`scripts/reconcile_all_metrics.py`](./scripts/reconcile_all_metrics.py).
- Built safe zero-`innerHTML` DOM/SVG renderers, automatic `<bdi dir="ltr">` BiDi isolation for inline prices/deltas in Persian prose, logical RTL CSS, RTL-safe sliding tab indicator, compact 2-row mobile topbar, persistent TCO control console and Matrix search toolbar, and modifier-guarded/layout-independent keyboard shortcuts.
- Removed AI-slop copy (exclamations, hype superlatives, ALL-CAPS badge shouting, leaked section citations, redundant mission micro-labels, and default-open compare tray).
