# Local AI Hardware Guide (Late 2026)

Interactive buying advisor, audited hardware reference report, and arithmetic verification model for compact local AI workstations, multi-node clusters, and 4U departmental servers (December 2026).

**Live Interactive Advisor (English & فارسی / RTL):**  
https://hmarzban.github.io/local-ai-hardware-guide-2026/

## What Is Included

- [`index.html`](./index.html) — Self-contained interactive web advisor (zero build step, zero external JS frameworks) with full **English (LTR)** and **Persian / فارسی (RTL)** support:
  - **Hardware Finder & Top-3 Podium:** Filter 37 verified configurations (20 single-chassis systems and 17 multi-node / 4U racks) across 6 workload missions, true-position non-linear budget slider, explicit wall-outlet circuit selector (`120V/15A`, `120V/20A`, `220–230V/16A EU/Iran`, `240V/30A`), optional **Must-Run Model** filter, acoustic limits (`≤42 dBA`), multi-student MIG/Slurm isolation, and U.S. OMB 2 CFR 200.313 grant F&A rules.
  - **Actionable Podium & Spec Drawer:** 1-click **Compare Top 3**, interactive weighted match-score breakdown, `#1` advantage summary & runner-up delta chips, clickable verified model-speed badges on every card, full 12-model compatibility matrix, **Model in TCO** shortcut, and 1-click **Copy Quote / PO Brief** (in EN or فارسی).
  - **5 Deep-Dive Explorer Lenses:**
    1. **Trade-Offs:** Interactive Roofline scatter plot with dynamic Pareto frontier and vendor/scope filters.
    2. **Models & Speed:** 12 verified late-2026 open-weight models (`Qwen4`, `Qwen3.8`, `Gemma 4`, `gpt-oss-120b`, `Qwen3.5`, `Llama 70B`, `DeepSeek-V4.1-Flash`, `DeepSeek-V3.2`, `FLUX.2`, `Wan 2.2`, `Isaac GR00T N1.7`) with a live 3-lane speed simulator.
    3. **TCO & Grant F&A:** 3-year local-vs-cloud algebraic break-even chart, US/EU electricity modeling, resale salvage, and live OMB `$5k` / `$10k` F&A cliff modeling.
    4. **Rack & Power:** 180° NEC 80% circuit breaker gauge, room thermal output (`BTU/hr`), wiring topology schematic, checkpoint cold-load latency, and cost per pooled `TB/s`.
    5. **Full Matrix:** Searchable, sortable 37-row comparison table with pinned side-by-side diff modal, slide-over spec drawer, glossary, 5-step university PO checklist, and print-ready brief.
- [`compact_local_ai_hardware_comparison_2026.md`](./compact_local_ai_hardware_comparison_2026.md) — Complete 14-section audited reference document covering hardware physics, late-2026 memory market shifts, model benchmarks, training ceilings, multi-node RDMA/TB5 networking, and academic procurement rules.
- [`scripts/reconcile_all_metrics.py`](./scripts/reconcile_all_metrics.py) — Canonical Python verification script reconciling single-node, cluster, power/TCO, storage cold-load, and OMB F&A numbers.
- [`assets/fonts/`](./assets/fonts/) — Self-hosted `Vazirmatn` font files (`Regular`, `Medium`, `SemiBold`, `Bold`, SIL OFL 1.1) so Persian typography renders identically online and offline with zero external font dependencies.
- [`CHANGELOG.md`](./CHANGELOG.md) — Chronological log of all shipped features, UX upgrades, and fixes.
- [`AGENTS.md`](./AGENTS.md) — Project memory, data/math/RTL invariants, and verification commands for contributors and AI agents.

## Local Usage

Open `index.html` directly in any modern browser, or serve locally:

```bash
python3 -m http.server 8000
```

Run the arithmetic reconciliation model:

```bash
python3 scripts/reconcile_all_metrics.py
```

Direct links (state persists in the URL hash — e.g. `l=fa`, `t=tco`, `b=15000`, `c=eu_230v`, `tm=gpt_oss_120b`):
- English (LTR): `https://hmarzban.github.io/local-ai-hardware-guide-2026/`
- Persian / فارسی (RTL): `https://hmarzban.github.io/local-ai-hardware-guide-2026/#l=fa`
