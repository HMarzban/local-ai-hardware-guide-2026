# Compact Local AI & Model-Training Hardware: Late-2026 Technical & Economic Comparison

**Edition:** December 6, 2026 | **Scope:** Single-box and multi-node racks (2×–8×) of compact AI hardware vs. multi-GPU 4U servers across open-weight LLM/reasoning inference, multimodal generation (image/video diffusion, VLMs, audio, RAG, robotics VLA), and local fine-tuning / RLVR post-training.  
**Platforms Audited:** NVIDIA (DGX Spark GB10 1×–8×, Jetson AGX Thor, DGX Station GB300 1×–2×) · Apple Silicon (Mac Studio M5 Max/Ultra 1×–4× TB5 RDMA, M3 Ultra, Mac mini M5 Pro) · AMD (Strix Halo 395 1×–4×, Gorgon Halo 495 192 GB, Radeon AI PRO R9700 1×–6×) · Discrete Baselines & 4U Servers (RTX 5090 SFF, RTX PRO 6000 Blackwell 1×–4×, Used Dual RTX 3090 + NVLink, Intel Arc Pro B60 1×–8×) · Open Appliances (Tenstorrent QuietBox 2, TinyBox Red Flash / Red Kimi).

> [!NOTE]
> **Reader Routing for University Faculty & Grant Buyers:** Start with the **30-Second Glance Scorecard** (Section 1.2), **Key Acronyms Reference** (Section 1.3), and the **University & Academic Lab Buying Guide** (Section 13) before evaluating consumer builds. U.S. federal grant indirect-cost (F&A) thresholds, institutional PO rules, and multi-student isolation invert several standard consumer recommendations.

## Table of Contents
- [1. Executive Verdict & Late-2026 Memory Market Pricing](#1-executive-verdict--late-2026-memory-market-pricing)
- [2. The Physics of Local AI: Why Inference and Training Diverge](#2-the-physics-of-local-ai-why-inference-and-training-diverge)
- [3. Master Hardware Specification Matrix (Late 2026)](#3-master-hardware-specification-matrix-late-2026)
- [4. Platform Deep Dives & Engineering Trade-Offs](#4-platform-deep-dives--engineering-trade-offs)
- [5. Late-2026 Open-Weight LLMs & Frontier Reasoning Benchmarks](#5-late-2026-open-weight-llms--frontier-reasoning-benchmarks)
- [6. Beyond Text: Diffusion, VLMs, Audio, RAG & Robotics VLA](#6-beyond-text-diffusion-vlms-audio-rag--robotics-vla)
- [7. AI Model Training, Fine-Tuning & GRPO / RLVR Post-Training](#7-ai-model-training-fine-tuning--grpo--rlvr-post-training)
- [8. Multi-Lens Efficiency & Price-per-Watt Scorecard](#8-multi-lens-efficiency--price-per-watt-scorecard)
- [9. 3-Year Total Cost of Ownership (TCO), Power Bills & Cloud Break-Even](#9-3-year-total-cost-of-ownership-tco-power-bills--cloud-break-even)
- [10. Software Ecosystem, Production Parity & Day-1 Configuration](#10-software-ecosystem-production-parity--day-1-configuration)
- [11. Multi-Node Clustering, Parallel Scaling & Compact AI Racks (2×–8× vs. 4U Servers)](#11-multi-node-clustering-parallel-scaling--compact-ai-racks-28-vs-4u-servers)
- [12. Actionable Buying Playbooks (Single-Box & Multi-Node Racks)](#12-actionable-buying-playbooks-single-box--multi-node-racks)
- [13. University & Academic Lab Buying Guide](#13-university--academic-lab-buying-guide)
- [14. Verification Audit Log, Quarantined Data & Primary Sources](#14-verification-audit-log-quarantined-data--primary-sources)

---

## 1. Executive Verdict & Late-2026 Memory Market Pricing

No single compact AI system dominates late 2026 because **local inference and local model training are governed by opposing hardware physics**:

- **Single-user LLM token generation** is **memory-bandwidth and capacity bound**. Unified-memory systems (**Apple Mac Studio M5 Max/Ultra**, **AMD Strix/Gorgon Halo**) provide 128–512 GB pools in quiet 0.8–4.5 L enclosures at 6–27 W idle power.
- **Model training, fine-tuning, diffusion, and long-context prefill** are **dense Tensor Core compute and software-ecosystem bound**. Discrete Blackwell CUDA GPUs (**NVIDIA RTX PRO 6000 Blackwell 96 GB**, **RTX 5090**, or budget **Used Dual RTX 3090 + NVLink**) and dedicated multi-GPU boxes (**AMD R9700 / TinyBox**) deliver **3× to 15× higher training step throughput** than low-wattage unified-memory APUs.
- **NVIDIA DGX Spark (GB10)** occupies the middle ground: it shares AMD Strix Halo's ~256–273 GB/s LPDDR5X bandwidth ceiling (dense 70B decode sits at ~5–6 tok/s), but brings **Blackwell Tensor Cores**, **200 Gb/s ConnectX-7 RDMA clustering**, and **DGX OS / NGC CUDA parity** to a 1.14 L box—positioning it as an **overnight fine-tuning and cloud-parity prototyping appliance**, rather than a speed-per-dollar inference unit.

> [!IMPORTANT]
> **Late-2026 Memory Supply Shock:** Global LPDDR5X, GDDR7, and HBM3e shortages triggered 46%–240% retail price increases across nearly every local AI platform during 2026. Any 2025 buyer's guide quoting \$1,999 Strix Halo, \$3,999 DGX Spark, \$8,565 RTX PRO 6000, or \$9,499 512 GB Mac Studios no longer reflects market acquisition costs.

### 1.1 2025 Launch MSRP vs. Verified Late-2026 Market Pricing

| Platform / Configuration | 2025 Launch Price | Late-2026 Verified Price | Change | Late-2026 Market Reality (Dec 2026) |
| :--- | :---: | :---: | :---: | :--- |
| **NVIDIA DGX Spark (128 GB / 4 TB FE)** | \$3,999 *(Oct 2025)* | **\$6,950** *(FE)* / \$5,500–\$7,999 *(OEM)* | **+74%** | Raised to \$4,699 (Feb 2026), then \$6,950 (Oct 2026). A 64 GB OEM tier launched Oct 23, 2026 at \$4,999. |
| **NVIDIA Jetson AGX Thor Dev Kit (128 GB)** | \$3,499 *(Aug 2025)* | **\$5,499** | **+57%** | Quietly repriced due to LPDDR5X costs; bare T5000 module (1k+ volume) rose \$2,999 → \$4,999. |
| **AMD Strix Halo 395 (128 GB Mini-PC)** | \$1,985–\$2,299 | **\$3,449–\$4,899** *(Bosgame ~\$2,999)* | **+73% to +113%** | Framework Desktop 128 GB rose \$1,999 → \$2,459 → \$3,449. Gorgon Halo 495 (192 GB, Oct 2026) sells for \$6,199–\$7,449+. |
| **Apple Mac Studio (128 GB Max)** | \$3,499 *(M4 Max)* | **\$5,099–\$5,399** *(M5 Max, Sep 2026)* | **+46% to +54%** | M5 Max adds per-core GPU Neural Accelerators and 614 GB/s BW; 128 GB configuration costs +\$1,600 over M4 Max. |
| **Apple Mac Studio (512 GB Ultra)** | \$9,499 *(M3 Ultra)* | **\$22,299** *(M5 Ultra, Oct 2026)* | **+135%** | M3 Ultra 512 GB discontinued Mar 2026. Two 64-core M5 Ultra 256 GB units (\$18,998 bare / \$19,548 w/ cables & tray) cost less while delivering 1.35×–1.6× higher TP decode speed (see Section 4.2). |
| **NVIDIA GeForce RTX 5090 (32 GB Card)** | \$1,999 *(MSRP)* | **\$5,500–\$6,800** *(street card)* | **+175% to +240%** | Complete SFF builds cost \$7,000–\$8,500+ at street prices, undermining cloud break-even vs. \$0.62–\$1.39/hr rentals. |
| **NVIDIA RTX PRO 6000 Blackwell (96 GB)** | \$8,565 *(2025)* | **\$16,000** *(official)* / \$16,300–\$20,000 *(street)* | **+87% to +133%** | OEM bundle arbitrage: a complete 32 L Dell Pro Max Tower T2 with RTX PRO 6000 sells for ~\$14,997—below bare-card retail. |
| **AMD Radeon AI PRO R9700 (32 GB Card)** | \$1,299 *(Nov 2025)* | **\$1,244–\$1,500+** *(MSRP \$1,299)* | **0% to +15%** | Most price-resilient discrete workstation GPU of 2026; 2×–4× R9700 on Linux ROCm 10.2 offers strong value per TFLOP. |

### 1.2 30-Second Multi-Lens Glance Scorecard (1 = Weak · 5 = Best-in-Class)

Use this scorecard to narrow the late-2026 market to two finalists before reading detailed benchmarks. *(For university-specific criteria—MIG isolation, OMB \$10k F&A exemption, PO eligibility, and paper-to-HPC portability—see Section 13.1.)*

| Platform / Configuration | Approx. Price | Training & GRPO | Memory Capacity | Single-User Inference | Media & VLA | Office Quiet & 15A Fit | Net 3-Yr Value | Primary Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dell T2 + RTX PRO 6000 (600 W)** | ~\$15,000 | **★★★★★** | ★★★★☆ | **★★★★★** | **★★★★★** | ★★★☆☆ | ★★★★☆ | #1 single-GPU training, GRPO, and media workstation (≤96 GB) |
| **4× RTX PRO 6000 Max-Q 4U** | \$85.5k–\$118k | **★★★★★** | **★★★★★** | **★★★★★** | **★★★★★** | ★☆☆☆☆ *(20A req.)* | ★★★★☆ | Multi-GPU CUDA training & 16× MIG departmental server |
| **NVIDIA DGX Spark 128 GB OEM** | \$5.5k–\$6.95k | ★★★☆☆ | ★★★★☆ | ★★★☆☆ | ★★★★☆ | **★★★★★** | ★★★☆☆ | Quiet CUDA/NGC cloud-parity prototyping & overnight QLoRA |
| **Apple Mac Studio M5 Max 128 GB** | \$5,399 | ★★☆☆☆ | ★★★★☆ | ★★★★☆ | ★★★★☆ | **★★★★★** | **★★★★★** | Quiet 32B–120B desktop inference, ANE audio, daily driver |
| **Apple Mac Studio M5 Ultra 256 GB** | \$9.5k–\$10.8k | ★★☆☆☆ | **★★★★★** | **★★★★★** | ★★★★☆ | **★★★★★** | ★★★★☆ | Silent 235B–400B frontier MoE desktop workstation |
| **2× / 4× M5 Ultra 256 GB (TB5)** | \$19.5k / \$40.5k | ★★☆☆☆ | **★★★★★** | **★★★★★** | ★★★★☆ | ★★★★☆ *(4×: 20A)* | **★★★★★** | 512 GB–1 TB private frontier reasoning without switch overhead |
| **AMD Strix Halo 395 128 GB** | \$3.0k–\$4.7k | ★★☆☆☆ | ★★★★☆ | ★★★☆☆ | ★★★☆☆ | **★★★★★** *(Framework)* | **★★★★★** | Lowest \$/GB (128 GB) budget MoE inference & NPU edge box |
| **2× / 4× AMD R9700 Tower** | \$4.1k / \$10.7k | ★★★★☆ | ★★★☆☆ | ★★★★☆ | ★★★☆☆ | ★★☆☆☆ *(loud)* | **★★★★★** | Non-NVIDIA ROCm training & lowest \$/TB/s 4U serving |
| **NVIDIA Jetson AGX Thor 128 GB** | \$5,499 | ★★★☆☆ | ★★★★☆ | ★★★☆☆ | **★★★★★** | ★★★★☆ | ★★★★☆ | Robotics VLA (25 Hz NVFP4), edge VLM, physical AI |
| **4× / 8× Intel Arc Pro B60 4U** | \$6k–\$16.5k | ★★☆☆☆ | ★★★★☆ | ★★☆☆☆ | ★★☆☆☆ | ★★☆☆☆ *(8×: 240V)* | ★★★★☆ | Budget high-concurrency multi-user (C=16–64) serving |
| **Tenstorrent QuietBox 2 128 GB** | \$9,999 | ★★☆☆☆ | ★★★★☆ | ★★☆☆☆ | ★☆☆☆☆ | ★★☆☆☆ *(1,400 W)* | ★★☆☆☆ | Open RISC-V/Tensix compiler research; 38 dBA but high heat/idle |
| **Used Dual RTX 3090 + NVLink** | ~\$2,900 | ★★★★☆ | ★★☆☆☆ | ★★★★☆ | ★★★☆☆ | ★★☆☆☆ | ★★★★☆ | Unfunded personal/discretionary budget CUDA training only |

### 1.3 Key Acronyms & Metrics Reference

| Domain | Terms & Plain-English Definitions |
| :--- | :--- |
| **Speed & Concurrency** | **`tok/s`**: tokens/sec (`<8` sluggish; `15–30` comfortable chat; `50+` rapid coding/reasoning). **`pp512`/`pp2048`**: prompt-processing speed at N-token input. **`tg`**: single-user decode speed. **`TTFT` / `TTFAT` / `TPOT`**: Time-to-First-Token / Time-to-First-Answer-Token (after hidden reasoning) / Time-Per-Output-Token. **`B=1` vs. `C=32` (`agg`)**: 1 user vs. 32 concurrent users (combined throughput). **`MTP`**: Multi-Token Prediction / speculative decoding. **`tok/J`**: tokens per Joule (`tok/s ÷ Active W`). **`RTF` / `× RT`**: Audio Real-Time Factor (`compute time ÷ audio length`; `× RT = 1/RTF`, higher is faster). |
| **Models, Precision & Memory** | **`MoE`** (Mixture-of-Experts, e.g., `122B-A10B`): stores all 122B weights in RAM but streams only 10B active weights per token, multiplying speed. **`KV Cache`**: working memory holding prompt/conversation state. **`BF16` / `FP8` / `NVFP4` / `MXFP4` / `Q4`**: 16-, 8-, and 4-bit precisions (smaller fits more in RAM and decodes faster; stable training requires BF16 + FP32 accumulation). **`ECC`**: Error-Correcting Code memory preventing silent bit-flip crashes in multi-day jobs. **`UMA`**: Unified Memory shared by CPU & GPU. **`HBM3e` / `GDDR7` / `LPDDR5X`**: stacked datacenter / discrete GPU / low-power unified memory. |
| **Training & Isolation** | **`SFT` / `LoRA` / `QLoRA` / `Full-FT`**: Supervised Fine-Tuning; Low-Rank / 4-bit Quantized adapter tuning vs. Full Fine-Tuning of all weights. **`GRPO` / `RLVR`**: Group Relative Policy Optimization / Reinforcement Learning with Verifiable Rewards (generates many reasoning rollouts per step). **`MFU`**: Model FLOPs Utilization (fraction of peak compute achieved). **`DDP` / `FSDP2`**: Distributed Data Parallel (replicated weights) vs. Fully Sharded Data Parallel (sharded across GPUs). **`MIG` / `SR-IOV` / `Slurm`**: hardware GPU slicing into isolated student partitions + campus job scheduler. |
| **Clustering & Procurement** | **`RDMA` / `RoCEv2` / `TB5` / `DAC`**: direct memory-to-memory networking bypassing the CPU over Ethernet or Thunderbolt 5 via Direct-Attach Copper cables. **`DP` / `PP` / `TP`**: Data (replicas) / Pipeline (layer-split) / Tensor (intra-layer) Parallelism. **`4U` / `SFF` / `OEM` / `FE` / `SI` / `BOM`**: 7-inch rack server / Small Form Factor PC / partner vendor (Dell/HP/Lenovo) / NVIDIA Founders Edition / turnkey System Integrator / auxiliary parts list. **`F&A` / `MTDC` / `OMB 2 CFR 200.313`**: U.S. federal grant Facilities & Administrative indirect-cost overhead, Modified Total Direct Costs base, and capital-equipment exemption threshold. |

---

## 2. The Physics of Local AI: Why Inference and Training Diverge

Every benchmark discrepancy in local AI hardware collapses into two equations from the **Roofline Model**, where `Ops/Byte = Peak FLOPS / Memory Bandwidth` defines the ridge point separating memory-bound workloads from compute-bound workloads. Let `P` = model parameters in billions and `S` = prompt sequence length in tokens:

1. **Single-User Autoregressive Decode (`B=1`) — Strictly Memory-Bandwidth Bound:**  
   Generating each token streams all active model weights from memory once (~1–2 FLOPs/byte, well below every modern chip's ridge point):
   $$\text{Speed-of-Light Decode (tok/s)} \le \frac{\text{Effective Memory Bandwidth (GB/s)}}{\text{Active Weight Footprint (GB)} + \text{KV Cache Read per Token (GB)}}$$
   *Why Sparse MoEs Transform Unified-Memory Boxes:* A dense 70B Q4 model (~42 GB) must read all 42 GB for every token—capping **DGX Spark** (273 GB/s peak, ~250 GB/s practical) at ~6 tok/s and **Apple M5 Ultra** (1,228 GB/s peak, ~1,000 GB/s practical) at ~25 tok/s. By contrast, a sparse **Mixture-of-Experts (MoE)** model such as `gpt-oss-120b` (116.8B total, **5.1B active**) occupies ~61 GB in RAM but streams only ~3 GB of active weights per token—enabling **50–60 tok/s on DGX Spark** and **130–142 tok/s on M5 Ultra**. Any published claim exceeding `Peak BW ÷ Active Weight Size` on single-stream decode is measuring an MoE, speculative decoding (`MTP`), or multi-user batched aggregate throughput.

2. **Prompt Prefill (`S ≥ 512`) and Model Training (Forward + Backward Pass) — Strictly Compute Bound:**  
   Processing long prompts or running backpropagation executes large dense matrix multiplications (GEMMs) at ≫ 100 FLOPs/byte, requiring ~2P FLOPs/token for prefill/forward and **6P FLOPs/token** for full training (2P forward + 4P backward; ~4P–5P for LoRA with gradient checkpointing):
   $$\text{Training Throughput (tok/s)} \propto \frac{\text{Sustained Dense BF16/FP8 TFLOPS} \times \text{MFU}}{6 \times P_{\text{active}}}$$

### 2.1 Three Hardware Traps That Mislead Buyers

- **Trap 1 — Sparse FP4 Marketing TOPS vs. Real Dense BF16 Training Compute:**  
  Vendors advertise **2:4 structured-sparsity FP4 TOPS** (which assumes half the neural weights are exact zeros, inflating headline numbers by **8×** over standard dense training). Standard PyTorch mixed-precision training uses **dense BF16 with FP32 accumulation** (to preserve numerical stability):
  - **NVIDIA DGX Spark (GB10):** Marketed as "1 PFLOP (1,000 TOPS)" sparse FP4 → dense FP4 is ~500 TFLOPS, measured dense FP8 is ~208 TFLOPS, and **measured dense BF16 is 99.8 TFLOPS (~125 theoretical)** (*StorageReview*).
  - **NVIDIA RTX 5090 vs. RTX PRO 6000 Blackwell (The 2.4× Training Cliff):** Both use the `GB202` die at 1,792 GB/s, so single-stream inference matches closely. Per NVIDIA's Blackwell Whitepaper Appendix A, consumer **GeForce RTX 5090 halves BF16-with-FP32-accumulate throughput to 209.5 TFLOPS**, whereas **RTX PRO 6000 Blackwell runs full-rate FP32 accumulation at 503.8 TFLOPS peak (404.6 TFLOPS sustained cuBLAS measured by *Boston Limited*)**—a **2.4× real training compute advantage** alongside 3× ECC VRAM.
- **Trap 2 — Blackwell Spans Four Distinct Sub-Architectures (`sm_100` / `sm_110` / `sm_120` / `sm_121`):**
  - **`sm_100` (Datacenter B200/B300 / DGX Station GB300):** Full datacenter Tensor Cores (`tcgen05` + TMEM) supporting FlashAttention-4 natively.
  - **`sm_110` (Jetson AGX Thor T5000):** Datacenter-lineage wide Tensor Cores delivering **258.5 TFLOPS dense BF16 / 2,070 sparse FP4** from 2,560 CUDA cores (**2× DGX Spark's Tensor compute**).
  - **`sm_120` (RTX 5090 / RTX PRO 6000) & `sm_121` (DGX Spark GB10):** Desktop-lineage Tensor Cores (99 KB shared memory, no `tcgen05`/TMEM). Standard PyTorch and FlashAttention-2 run cleanly, while bleeding-edge H100/B200 FlashAttention-3/4 research repos require CuTe-DSL backports. On `sm_121` ARM64 Linux, bare-metal `pip install` frequently breaks on missing `aarch64` wheels, making NVIDIA NGC Docker containers mandatory.
- **Trap 3 — RDNA 3.5 & Apple Silicon Lack Native Hardware FP8/FP4 Tensor Engines:**
  - **AMD Strix Halo & Gorgon Halo (`gfx1151`, RDNA 3.5):** Hardware WMMA supports FP16, BF16, INT8, and INT4 only (no native FP8/FP4). **AMD RDNA 4 / R9700 (`gfx1201`)** adds native hardware FP8 (383 TFLOPS dense), still without native FP4.
  - **Apple M5 Max & M5 Ultra:** Dedicated per-core **GPU Neural Accelerators** (Metal 4 TensorOps, 1,024 FMA/clk/core) accelerate native FP16, BF16, and INT8—delivering a **3.5×–4.6× prefill speedup over M3/M4**—while relying on software dequantization for 4-bit and FP8 formats.

---

## 3. Master Hardware Specification Matrix (Late 2026)

*Scope note: Prices below reflect **complete single-node acquisition costs (USD)** as of December 2026 (bare-hardware basis; Section 11.7 adds cables, trays, switches, and facilities BOMs for multi-node racks). Dense BF16 separates **Theoretical Peak / Sustained Measured** (or conservative estimate where unmeasured). Acoustics anchor: ~35 dBA = quiet library, ~42 dBA = quiet office, ~60 dBA = loud conversation.*

### 3.1 Unified-Memory Compact Systems (0.8–4.5 L)

| Platform / System | Silicon / Architecture | Memory (Usable GPU) | Memory BW (GB/s) | Dense BF16 TFLOPS (Peak / Sust.) | Native FP8 / FP4 | Wall Power: Idle / LLM / Peak (W) | Volume, Acoustics & Late-2026 Price |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA DGX Spark (128 GB FE)** | GB10 (`sm_121`, 6,144 CUDA, 20c Arm) | 128 GB (~114 GB) | 273 | 125 / **99.8** | Yes / Yes | 27 / 80 / **155** *(240 W PSU)* | 1.14 L · 19–35 dBA · **\$6,950** *(OEM 1 TB ~\$5,500)* |
| **NVIDIA DGX Spark (64 GB OEM)** | GB10 (`sm_121`, Oct 2026 tier) | 64 GB (~54 GB) | 273 | 125 / **99.8** | Yes / Yes | 27 / 80 / **155** | 1.14 L · 19–35 dBA · **\$4,999** |
| **NVIDIA Jetson AGX Thor (T5000)** | T5000 (`sm_110`, 2,560 CUDA, 14c Arm) | 128 GB (~115 GB) | 273.2 | **258.5** / ~210 est. | Yes / Yes | 40 / 85 / **130** *(module TDP; 168 W OCP)* | 1.55 L · Active fan · **\$5,499** |
| **Apple Mac mini M5 Pro (64 GB)** | M5 Pro (15c CPU, 20c GPU w/ Neural Accel.) | 64 GB (~56 GB*) | 307 | ~35 / ~29 est. | No / No *(INT8)* | **6** / 70 / **145** | 0.81 L · 5–46 dBA · **\$2,849** |
| **Apple Mac Studio M5 Max (128 GB)** | M5 Max (18c CPU, 40c GPU w/ Neural Accel.) | 128 GB (~118 GB*) | **614** | 70 / **~60** | No / No *(INT8)* | **7** / 95 / **200** | 3.69 L · Silent–39 dBA · **\$5,399** *(1 TB; \$5,099 512 GB)* |
| **Apple Mac Studio M5 Ultra (256 GB)** | M5 Ultra Quad-Die (36c, 80c GPU w/ Neural Accel.) | 256 GB (~240 GB*) | **1,228** | 140 / **~112** | No / No *(INT8)* | **9** / 200 / **385** | 3.69 L · Quiet · **\$10,799** *(64c: \$9,499)* |
| **Apple Mac Studio M5 Ultra (512 GB)** | M5 Ultra Quad-Die (36c, 80c GPU w/ Neural Accel.) | **512 GB** (~480 GB*) | **1,228** | 140 / **~112** | No / No *(INT8)* | **9** / 210 / **385** | 3.69 L · Quiet · **\$22,299** |
| **Apple Mac Studio M3 Ultra (256 GB)** | M3 Ultra (28c/60c, 2025 legacy) | 256 GB (~240 GB*) | **819** | 54 / ~25 GEMM | No / No | **9** / 155 / **270** | 3.69 L · Whisper-quiet · **\$5,599** *(2025 MSRP; refurb/used)* |
| **AMD Strix Halo 395 (Framework 128 GB)** | Ryzen AI Max+ 395 (`gfx1151`, 40 CU + NPU) | 128 GB (~112 GB Linux) | 256 *(~215 real)* | 59.4 / **~37** | No / No *(INT8/4)* | 15 / 130 / **160** | 4.50 L · 36–41 dBA · **\$3,449** *(Bosgame ~\$2,999)* |
| **AMD Gorgon Halo 495 (192 GB)** | Ryzen AI Max+ PRO 495 (`gfx1151`, Oct 2026) | **192 GB** (~160 GB) | 273.2 *(~230 real)* | 61.4 / **~39** | No / No *(INT8/4)* | 15 / 135 / **165** | 2.8–4.5 L · 39–45 dBA · **\$6,799** *(range \$6.2k–\$7.4k)* |

*\*Apple usable GPU memory assumes a safe `sysctl iogpu.wired_limit_mb` override (~90–95%); default macOS caps GPU wiring at 75% (96 / 192 / 384 GB). None of the unified boxes in Table 3.1 carry GPU ECC.*

### 3.2 Discrete & Multi-GPU Workstations & Appliances (15–78 L)

| Platform / System | Silicon / Architecture | Memory & ECC | Memory BW (GB/s) | Dense BF16 TFLOPS (Peak / Sust.) | Native FP8 / FP4 | Wall Power: Idle / LLM / Peak (W) | Volume, Acoustics & Late-2026 Price |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dell Pro Max Tower T2 + RTX PRO 6000 (600 W)** | Full `GB202` (`sm_120`, 24,064 CUDA) | **96 GB GDDR7 ECC** | **1,792** | **503.8** / **404.6** | Yes / Yes | 95 / 520 / **825** *(600 W GPU)* | 32.0 L · Moderate–Loud · **~\$15,000** *(bare card \$16k–\$20k)* |
| **OEM WS + RTX PRO 6000 Max-Q (300 W)** | Full `GB202` (`sm_120`, 300 W blower) | **96 GB GDDR7 ECC** | **1,792** | 439 / **273** *(264–282)* | Yes / Yes | 85 / 320 / **460** *(300 W GPU)* | 25–32 L OEM *(15–20 L DIY ~\$18.5k–\$21k)* · **~\$14,500** *(OEM)* |
| **SFF Mini-ITX + 1× RTX 5090** | Cut `GB202` (`sm_120`, 21,760 CUDA) | 32 GB GDDR7 | **1,792** | 209.5 *(1/2 FP32 acc)* / ~175 | Yes / Yes | 70 / 450 / **800** *(575 W GPU)* | 15–20 L · Audible · **~\$7,500** *(street; ~\$3.8k @ MSRP)* |
| **AMD 2× Radeon AI PRO R9700 Build** | 2× Navi 48 (`gfx1201`, RDNA 4, 64 CU ea.) | 64 GB GDDR6 **ECC** *(Linux)* | **1,280** agg. | 382 / ~305 est. | **Yes** / No | 80 / 420 / **720** | ~32 L · Loud blowers · **~\$4,100** *(\$1,299/card)* |
| **Intel Dual Arc Pro B60 Build (48 GB)** | Maxsun Dual `BMG-G21` (Xe2, 320 XMX) | 48 GB GDDR6 **ECC** | 912 agg. | 197 / ~145 est. | INT8 / sw MXFP4 | 70 / 320 / **520** *(400 W GPU)* | ~25 L · Blower *(x8/x8 req.)* · **~\$3,200** *(card \$1.5k–\$3k)* |
| **Used Dual RTX 3090 + NVLink Build** | 2× Ampere `GA102` (20,992 CUDA) | 48 GB GDDR6X | **1,872** agg. | 142 / ~115 est. | No / No | 100 / 550 / **880** *(power-lim. ~650 W)* | 35–45 L · Loud · **~\$2,900** *(used, no warranty)* |
| **Tenstorrent QuietBox 2 (Blackhole)** | 2× `p300c` = 4× Blackhole (480 Tensix, RISC-V) | 128 GB GDDR6 + 720 MB SRAM | **2,048** agg. | ~1,328 est. *(2,654 BFP8)* | **BFP8** / No | **320** / 950 / **1,400** *(15A limit)* | 41.2 L · **38 dBA** liquid · **\$9,999** *(Mar 2026)* |
| **TinyBox Red Flash (6× R9700)** | 6× AMD R9700 + 32c EPYC (G4) | **192 GB** GDDR6 **ECC** *(Linux)* | **3,840** agg. | **1,146** / ~915 est. | **Yes** / No | 250 / 1,100 / **1,750** *(2× 15A)* | 68.1 L (12U) · <60 dBA · **\$22,000** *(Red Kimi 16 TB: \$30k)* |
| **NVIDIA DGX Station GB300** | B300 + 72c Grace (`sm_100`) | **748 GB ECC** *(252 HBM3e + 496 LPDDR5X)* | **7,100** HBM / 396 LPDDR | **2,500** / ~2,000 est. | Yes / Yes | 250 / 1,100 / **1,600** *(20A req.)* | 78 L · Liquid (40 kg) · **~\$95,000** *(up to \$160k)* |

---

## 4. Platform Deep Dives & Engineering Trade-Offs

*Operating-system flags, kernel workarounds, and driver checklists for every platform are consolidated in Section 10.1; multi-node wiring and cluster scaling appear in Section 11.*

### 4.1 NVIDIA Compact Lineup: DGX Spark, Jetson AGX Thor & DGX Station GB300

#### NVIDIA DGX Spark (GB10) & The 8-OEM Ecosystem
Built on the TSMC 3 nm **GB10 Grace Blackwell Superchip** (20-core MediaTek/Arm Cortex-X925/A725 + 48-SM `sm_121` Blackwell GPU over NVLink-C2C), DGX Spark combines 128 GB LPDDR5X (273 GB/s), a single **M.2 2242** NVMe bay (standard 2280 SSDs do not fit), 10GbE, Wi-Fi 7, and an integrated **ConnectX-7** dual-QSFP SmartNIC in a 1.14 L chassis.

- **Strengths:** Compact CUDA/NGC cloud parity; strong prompt prefill and batched concurrency (`gpt-oss-120b` achieves 50–60.5 tok/s single-stream and 860+ tok/s aggregate at `C=256`); viable overnight 70B QLoRA (~760 tok/s) and 8B LoRA (~6,969 tok/s) at 80–155 W wall power; native 200 Gb/s RoCEv2 clustering via two internal PCIe Gen5 ×4 root ports (~185–198 Gb/s measured dual-rail RDMA).
- **Trade-Offs (Late 2026):**
  1. **Price Erosion:** At \$6,950 FE (Oct 2026), DGX Spark costs **\$25.46 per GB/s**—nearly 3× the bandwidth cost of Apple M5 Max/Ultra (\$8.79/GB/s) and RTX PRO 6000 Blackwell (\$8.37/GB/s). Two FE Sparks (\$13,900 bare, 546 GB/s agg.) cost \$3,101 more than a single 80-core Mac Studio M5 Ultra 256 GB (\$10,799, 1,228 GB/s). The 64 GB OEM tier at \$4,999 (\$78.1/GB) offers poor value.
  2. **OEM Thermal Disparity (*StorageReview* 6-OEM Shootout):** All GB10 variants perform within 2.6% of each other, but load temperatures span 13–15°C: **Acer Veriton GN100 (74.7°C CPU / 69°C GPU)** and **HP ZGX Nano (77.3°C / 69°C)** run substantially cooler than **NVIDIA FE (87–88°C / 80–82°C)**, **ASUS Ascent GX10 (87.3°C / 82°C)**, **Dell Pro Max GB10 (87.7°C / 80°C, 280 W PSU)**, and **Gigabyte AI TOP ATOM (90°C / 81°C)**. Early FE units required EC firmware updates to resolve sustained-load ACPI thermal shutdowns.
  3. **ARM64 (`aarch64`) Ecosystem Friction:** Requires NVIDIA NGC containers rather than bare-metal `pip install` (see Section 10.1).

#### NVIDIA Jetson AGX Thor Developer Kit (T5000)
Thor shares DGX Spark's 128 GB LPDDR5X (273.2 GB/s) bus, but its `sm_110` Blackwell GPU uses datacenter-lineage wide Tensor Cores delivering **258.5 TFLOPS dense BF16 / 517 dense FP8 / 1,035 dense FP4 (2,070 sparse)** inside a 40–130 W module envelope—more than **2× DGX Spark's Tensor compute**.

- **Trade-Offs vs. Spark:** Thor reduces FP32 vector compute by 3.8× (8.06 vs. 31 TFLOPS), runs **JetPack 7** (Isaac/Holoscan robotics stack) rather than DGX OS, replaces ConnectX-7 200G RDMA with **4× 25GbE (100GbE)** camera/sensor ingestion plus 5GbE, ships with 1 TB NVMe, and idles higher (~40 W). At **\$5,499** (\$1,451 below Spark FE), it is the clear pick for physical AI, robotics, and high-concurrency edge VLMs, whereas Spark remains preferable for enterprise DGX clustering.

#### NVIDIA DGX Station GB300 (Deskside Reference Ceiling)
Shipping via ASUS (`ET900N G3`), MSI (`WS300`), Exxact (**\$94,930 base**), Dell, and HP, GB300 pairs a 72-core Grace CPU with a desktop-binned B300 GPU (`sm_100`), **748 GB coherent ECC memory** (revised from 2025's 784 GB preview to **252 GB HBM3e @ 7,100 GB/s + 496 GB LPDDR5X @ 396 GB/s**), 800 Gb/s ConnectX-8, 7× MIG partitioning, and closed-loop liquid cooling in a 78 L / 40 kg chassis requiring a **dedicated 20A circuit (1,600 W)**.

- **Architectural Spillover Cliff (*StorageReview*):** Models fitting inside the 252 GB HBM3e tier achieve datacenter speeds (`DeepSeek-V4-Flash`: 1,766 tok/s across 32 streams). Once a 433 GB checkpoint spills into Grace LPDDR5X (396 GB/s), aggregate throughput falls to 139 tok/s—until a second station is linked via dual 400G ConnectX-8 DACs (504 GB pooled HBM3e), restoring throughput 11× to 1,525 tok/s (see Section 11.2).

### 4.2 Apple Silicon Lineup: Mac Studio M5 Max/Ultra, M3 Ultra & TB5 RDMA

Apple launched the **Mac Studio M5 Max & M5 Ultra** (and **M5 Pro / M6 Mac mini**) on August 25, 2026 (shipping September 22, 2026; 512 GB M5 Ultra late October 2026), resolving Apple's historical prefill deficit while sharply raising top-tier memory pricing.

#### Architectural Leap & Storage Economics
- **M5 Fusion & GPU Neural Accelerators:** M5 Max uses a dual-die Fusion Architecture, and M5 Ultra is Apple's first quad-die SoC (>4.4 TB/s inter-die UltraFusion). Per-core GPU Neural Accelerators (Metal 4 TensorOps) lift achieved GEMM compute from ~25 TFLOPS (M3 Ultra) to **~60 TFLOPS (M5 Max)** and **~112 TFLOPS (M5 Ultra)**, cutting prompt Time-to-First-Token (TTFT) by **3.5×–4.6×** (*Apple ML Research*, *MacStories*). Bandwidth climbs to **614 GB/s (M5 Max)** and **1,228 GB/s (M5 Ultra)**—4.5× higher than DGX Spark and Strix Halo.
- **External TB5 NVMe Storage Arbitrage (Applies to Single-Box Buyers Too):** Apple's 8 TB–16 TB internal upgrades add \$3,800–\$7,500+. Pairing a \$140–\$170 **80 Gb/s Thunderbolt 5 NVMe enclosure** (Intel JHL9480: `Acasis TB501 Pro`, `OWC Express 1M2 80G`, `UGREEN TB5`) with a 4 TB PCIe 4.0 NVMe (\$300–\$350) yields **6.2 GB/s real sequential reads** for ~\$450 total (saving \$3,000+ per unit; see Section 11.5).

#### 512 GB Pricing Arbitrage & Training Limits
- **2× 256 GB vs. 1× 512 GB Reality Check:** Apple discontinued the \$9,499 M3 Ultra 512 GB in March 2026; the replacement **80-core M5 Ultra 512 GB costs \$22,299** (+\$15,500 RAM upgrade). With native **Thunderbolt 5 RDMA** in macOS Tahoe 26.2+ (3–9 µs latency via MLX `jaccl` / Exo), **two 64-core M5 Ultra 256 GB units cost \$18,998 bare (\$19,548 with cables and RackMac tray)**—saving \$2,751–\$3,301 upfront while delivering 512 GB total RAM, 2,456 GB/s aggregate bandwidth, and **1.35×–1.6× higher real TP=2 decode speed** (note: matching full **80-core** SKUs costs \$21,598 bare / \$22,148 with BOM, closing the upfront price gap while remaining faster and clearing U.S. federal grant \$10k per-unit capitalization rules; see Section 13.3).
- **Training Limits:** M5 Neural Accelerators cut `mlx_lm.lora` step times by ~40–50% vs. M3 Ultra, yet Apple Silicon remains an **inference-first, occasional-QLoRA** platform lacking native FP8/FP4 hardware, Unsloth CUDA kernels, DeepSpeed, and PyTorch MPS distributed stability (PyTorch MPS trails MLX by 10×+ on LoRA loops).
- **Mac mini M5 Pro (64 GB, \$2,849):** The base August 2026 Mac mini moved to M6 (capped at 32 GB); only the M5 Pro offers 64 GB (307 GB/s, 0.81 L, 6 W idle, 45–46 dBA under sustained max load).

### 4.3 AMD Compact Lineup: Strix Halo, Gorgon Halo (192 GB) & Radeon AI PRO R9700

#### Strix Halo (Ryzen AI Max+ 395, 128 GB) & Gorgon Halo (Max+ PRO 495, 192 GB)
On May 21, 2026, AMD unveiled the **Ryzen AI Max PRO 400 Series ("Gorgon Halo")**, followed by the October 12, 2026 Ryzen AI Halo Developer Platform launch (partner mini-PCs shipping Nov 2026–Jan 2027). The flagship **Ryzen AI Max+ PRO 495** pairs 16 Zen 5 cores (5.2 GHz), a 40-CU RDNA 3.5 Radeon 8065S GPU (3.0 GHz), a 55 TOPS XDNA 2 NPU, **LPDDR5X-8533 (~273.2 GB/s)**, and **up to 192 GB unified memory** (~160 GB GPU-assignable). The Zen 6 / RDNA 5 successor ("Siren Halo") is deferred to 2027–2028.

| Shipping 128 GB Strix Halo Model | Volume / Weight | Sustained TDP / PSU | Load Acoustics (dBA) | 2025 Launch | Late-2026 Price (128 GB / 192 GB 495) | Standout Strength / Weakness |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Framework Desktop** | 4.5 L / 3.1 kg | 120 W (140 W boost) / 400 W int. | **39–41 dBA** *(Noctua 120 mm)* | \$1,999 DIY | **\$3,449** / **\$6,799** (192 GB DIY) | Quietest sustained cooling; PCIe 4.0 ×4 slot for RoCE NIC; modular repairability. |
| **Beelink GTR9 Pro** | **2.94 L** / 2.34 kg | Up to 140 W / 230 W int. | **39–41 dBA** *(STH)* | \$1,985 | **\$4,199–\$4,799** / \$7,700+ | Framework-grade acoustics in a sub-3 L chassis with internal PSU; high late-2026 markup. |
| **Minisforum MS-S1 Max** | 3.53 L / 2.8 kg | **130 W** (160 W peak) / 320 W int. | ~43 dBA @ 1 m | \$1,999–\$2,300 | **\$3,919–\$4,899** / \$7,399+ | Best I/O: dual 10GbE, dual 80 Gb/s USB4 v2, PCIe ×4 slot, 2U rackable. |
| **GMKtec EVO-X2** *(EVO-X5 Pro 192 GB)* | 2.76 L / ~1.8 kg | 120 W / 230 W ext. brick | 41–44 dBA *(50 dBA Perf)* | ~\$2,067 | **\$3,499–\$3,649** / \$6,599–\$6,899 | Broad availability; external brick; audible in Performance mode. |
| **Bosgame M5 / M5 Max** | ~2–3 L | 120 W | Moderate | ~\$1,999 | **~\$2,999** / **~\$6,199** (192 GB) | Lowest late-2026 price floor for 128 GB and 192 GB Halo systems. |
| **HP Z2 Mini G1a** | 3.0 L / 2.3 kg | 120–150 W / 300 W int. | **45–50+ dBA** *(loudest)* | \$3,000–\$3,600 | **\$3,300–\$4,700+** | Enterprise ISV certifications, PO-friendly, rack kits; requires UEFI Quiet Mode. |
| **Corsair AI Workstation 300** | 4.4 L / 4.0 kg | 55 / 85 / 120 W switch / 300 W int. | 39–43.4 dBA | \$2,000–\$2,300 | **\$3,999–\$4,599** | Hardware TDP front switch and US retail support; steep 2026 markup. |
| **ASUS ROG Flow Z13 (128 GB)** | 0.9 L tablet / 1.2 kg | ~65–75 W sustained | 48–50+ dBA Turbo | \$2,700–\$3,299 | **\$3,000+** *(scarce)* | Only battery-powered 128 GB local AI tablet; lower sustained clocks. |

- **Strengths:** Lowest new **\$/GB (\$26.9/GB)**; dual Windows 11 and Linux x86 flexibility; AMD's **Lemonade Server + FastFlowLM** offloads background Whisper STT, embeddings, and small VLMs onto the XDNA 2 NPU (~2–20 W NPU rail / ~35 W total wall draw) without contesting the 40-CU GPU; PCIe 4.0 ×4 100GbE RoCEv2 clustering enables 1.6×–1.85× batched vLLM `TP=2` scaling (`gpt-oss-120b` MXFP4 weights with BF16 activations: 124.6 → 228.6 tok/s).
- **Trade-Offs:** No native FP8/FP4 hardware; real `hipBLASLt` BF16 training compute sits at **~37 TFLOPS sustained** (Qwen 9B QLoRA takes ~11–15 s/step); Linux training requires non-trivial kernel and driver configuration (see Section 10.1).

#### AMD Radeon AI PRO R9700 (32 GB RDNA 4, \$1,299 MSRP)
A 2-slot 267 mm blower card (300 W TBP), **1×–4× R9700** in a compact workstation tower is AMD's strongest local training option: **640 GB/s** per card, **191 TFLOPS dense BF16**, **383 TFLOPS native dense FP8**, Linux GDDR6 **ECC**, and **ROCm 10.1–10.2** (Oct–Nov 2026), which resolved early RDNA 4 PyTorch GPU-reset faults. A **2× R9700 build (64 GB, 1,280 GB/s, 382 TFLOPS BF16, ~\$4,100)** substantially outperforms unified-memory boxes on training throughput and dense 32B/70B decode, trading off 720 W load power, blower acoustics, and ROCm maintenance vs. CUDA.

### 4.4 Compact Discrete-GPU Training Baselines

#### NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7 ECC)
- **600 W Workstation Edition:** Full `GB202` (24,064 CUDA cores, 1,792 GB/s), **503.8 TFLOPS peak / 404.6 TFLOPS sustained dense BF16**, 1,007.6 TFLOPS dense FP8, 2,015 dense / 4,030 sparse FP4, 4× MIG, full CUDA/Unsloth/vLLM parity. Matches or rivals single-GPU **H100 80 GB** LoRA throughput with +16 GB additional VRAM.
- **300 W Max-Q Edition (2-Slot Blower):** Retains 100% of the 96 GB ECC and 1,792 GB/s bandwidth at half the card power, sustaining **263.6–282.2 TFLOPS dense BF16** (~65–70% of the 600 W card at 50% card wattage, improving sustained BF16/W to **0.59 vs. 0.49 TFLOPS/W**).
- **OEM Pricing Arbitrage vs. SFF DIY:** Bare retail cards rose from \$8,565 to **\$16,000 official / \$16,300–\$20,000 street**, whereas configuring a complete 32 L **Dell Pro Max Tower T2 (Ubuntu)** delivers the 600 W card plus full workstation for **~\$14,997** (*Tom's Hardware*). Equivalent OEM channel Max-Q workstations (Dell T2 / HP Z4, 25–32 L) price near **~\$14,500**; building a **15–20 L SFF DIY Max-Q rig** from a bare retail card costs **~\$18,500–\$21,000**.

#### SFF Mini-ITX + 1× RTX 5090 (32 GB GDDR7)
Fast single-stream decode on ≤32 GB models (1,792 GB/s; 150–210 tok/s on 8B, 55–84 tok/s on 27B–32B) inside a 15.6 L NCASE M2, but constrained in late 2026 by three factors: (1) 32 GB VRAM blocks 70B models and Qwen3.5-27B/35B BF16 LoRA; (2) halved FP32-accumulate BF16 training (209.5 TFLOPS); and (3) \$5,500–\$6,800 street card prices pushing complete builds to \$7,000–\$8,500+ (\$234.4/GB).

#### Used Dual RTX 3090 + NVLink (48 GB, ~\$2,900 Complete)
The lowest-cost CUDA training baseline: 48 GB GDDR6X, 1,872 GB/s aggregate bandwidth, 142 TFLOPS dense BF16, and **112.5 GB/s bidirectional NVLink 3.0** for 2-GPU gradient synchronization. Trade-offs: 35–45 L tower, 700–880 W load (power-limitable to ~500 W GPUs), no FP8/FP4, no warranty, and ineligible for standard university POs.

#### Intel Arc Pro B60 (24 GB, \$569–\$999) & Maxsun Dual B60 (48 GB, \$1,200 MSRP / \$1.5k–\$3k Street)
Battlemage `Xe2` with ECC and SR-IOV. Standalone IPEX reached EOL in 2026, replaced by upstream PyTorch `torch.device("xpu")`. Offers competitive budget multi-user serving (4× B60 achieves 685 tok/s batched at `C=64`), but the Dual 48 GB board requires motherboard PCIe ×8/×8 bifurcation, batch-1 scaling degrades over PCIe (49 → 23 tok/s across 8× B60), and training lacks CUDA/Unsloth/FA-3/4 parity.

### 4.5 Alternative & Open-Stack Appliances (Tenstorrent, TinyBox & Others)

#### Tenstorrent TT-QuietBox 2 (\$9,999, Launched March 11, 2026)
Pairs two liquid-cooled Blackhole `p300c` dual-ASIC boards (4 Blackhole ASICs, 480 active Tensix cores, **128 GB GDDR6 @ 2,048 GB/s + 720 MB on-chip SRAM**) with an AM5 Ryzen 7 9700X and 256 GB DDR5 host in a 41.2 L tower at **38 dBA max** on a 120V/15A circuit.

- **Trade-Offs:** The headline 476.5 tok/s on Llama 3.1 70B is **batch-32 aggregate** (~14.9 tok/s/user); Fixstars measured 6.9–10.05 tok/s single-user (`B=1`) on `gpt-oss-120b`. Three operational constraints: (1) **320 W idle power** costs \$2,523 in 3-year EU idle electricity alone (and \$5,219 EU at 40% active load); (2) **1,400 W / 4,777 BTU/hr** peak load sits 40 W below a 15A breaker cap and overwhelms typical office AC; (3) the internal Samtec ARP6 bridge removes external 800G QSFP-DD ports, preventing multi-box clustering. Training (`tt-train`, `tt-xla`, `tt-blacksmith`) suits compiler research rather than drop-in PyTorch/Unsloth workflows.

#### Tiny Corp TinyBox Red Flash (\$22,000) & Red Kimi (\$30,000)
Following Tiny Corp's 2026 shift to AMD hardware, **Red Flash** houses **6× AMD R9700 (192 GB GDDR6 ECC, 3,840 GB/s, 1,146 TFLOPS BF16)** on a 32-core EPYC G4 host, while **Red Kimi** pairs 4× R9700 (128 GB) with a 16 TB NVMe RAID (238.4 GB/s) using a `tinygrad`-exclusive GPU-direct NVMe streaming driver targeting ~40 tok/s on 2.8T Kimi K3 MoE.

- **Trade-Offs:** Large footprint (68.1 L / 12U, <60 dBA blowers), **requires two separate 120V/15A circuits** unless power-limited, and bank-wire procurement complicates institutional POs. Standard PyTorch runs via ROCm 10.2 without the custom NVMe-tiering driver.

#### Other Non-GPU Appliances
**Orange Pi AI Studio Pro** (dual Ascend 310, 96–192 GB LPDDR4X, ~\$2.4k–\$2.6k import) is strictly offline quantized inference in Huawei CANN/MindSpore; Qualcomm Cloud AI, Positron Atlas, and Groq are inference-only; Cerebras is datacenter-only. None serve as plug-and-play compact local training workstations in late 2026.

---

## 5. Late-2026 Open-Weight LLMs & Frontier Reasoning Benchmarks

Between mid-2025 and December 2026, sparse MoE models with **3B–18B active parameters** and hybrid linear-attention architectures (**Gated DeltaNet**, **Engram**, **Multi-Head Latent Attention [MLA]**) surpassed legacy dense 70B models in both benchmark accuracy and local decode speed.

### 5.1 Canonical Late-2026 Open-Weight Model Catalog (Intelligence × Hardware Fit)

*All models below are officially released open-weight checkpoints as of December 6, 2026 (Meta's previewed Llama 4 Behemoth ~2T remains unreleased and is excluded).*

| Open-Weight Model | Total / Active Params | Native Ctx | 4-Bit Weight Size | License | Verified Capability Benchmarks | Minimum Hardware Tier (w/ 32K Ctx) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`Gemma 4 E4B` / `12B Unified`** *(Apr–Jun 2026)* | 8B (4.5B eff.) / 12B Dense *(MM)* | 128K / 256K | 5.3 GB / 6.6 GB | **Apache 2.0** | 12B: GPQA 78.8%, AIME26 77.5%, LCB v6 72.0% | Any 16–32 GB box / Mac mini / NPU |
| **`gpt-oss-20b`** *(OpenAI, Aug 2025)* | 21B / **3.6B** MoE | 128K | 12.8–15 GB *(MXFP4)* | **Apache 2.0** | AIME25 91.7% (98.7% tools), GPQA 71.5% | 24–32 GB (Arc B60 / RTX 5090 / R9700) |
| **`Gemma 4 26B-A4B` / `31B`** *(Apr 2026)* | 26B (**3.8B**) / 31B Dense *(MM)* | 256K | 16.8 GB / 19.6 GB | **Apache 2.0** | 26B: GPQA 82.3%, AIME26 88.3%; 31B: GPQA 84.3%, AIME26 89.2% | 32 GB (RTX 5090 / R9700 / 64 GB Mac mini) |
| **`Qwen3.5-27B` / `Qwen3.8-27B`** *(Feb / Aug 2026)* | 27–28B Dense *(MM, DeltaNet)* | 262K (1M) | ~16.7 GB | **Apache 2.0** | 3.5: SWE 72.4%, AIME26 90.8%; 3.8: GPQA 89.2%, LCB v6 >90%, SWE-Pro 61.7% | 32 GB *(tight >32K)* or 64–128 GB |
| **`Qwen3.5/3.6-35B-A3B` & `Qwen4-35B-A3B`** *(Dec 4, 2026)* | 35B (**3B**) · Qwen4: ~57B w/ PLE (**3.8B**) | 262K · **1M** | 20–22 GB *(Qwen4 ~30–35 GB)* | **Apache 2.0** | 3.6: SWE-bench Ver. 73.4%, GPQA 86.0%, AIME26 92.7% | 32 GB *(3.5/3.6 w/ FP8 KV)*; 48–64 GB+ *(Qwen4)* |
| **`GLM-4.7-Flash` / `Devstral Small 2`** *(Dec 2025–Jan 2026)* | 30B (**3B**) MoE / 24B Dense | 200K / 256K | 17.5–18.9 GB / 14–15 GB | **MIT** / **Apache 2.0** | Devstral Small 2: SWE-bench Ver. 68.0%; GLM-4.7-Flash fast coding MoE | 24–32 GB |
| **`gpt-oss-120b`** *(OpenAI, Aug 2025)* | 116.8B / **5.1B** MoE | 128K | ~60.8 GB *(MXFP4)* | **Apache 2.0** | AIME25 92.5% (97.9% tools), GPQA 80.1%, SWE 62.4%, LCB >83% | 96 GB (RTX PRO 6000) or 128 GB Unified |
| **`Llama 4 Scout` / `Devstral 2`** *(Apr / Dec 2025)* | 109B (**17B**) MoE / 123B Dense | **10M** / 256K | 61–67 GB / 70–74 GB | Llama 4 / Mod. MIT | Devstral 2: SWE-bench Ver. 72.2%; Scout: ultra-long multimodal context | 96–128 GB |
| **`Qwen3.5-122B-A10B` / `Nemotron 3.5 Super VL`** *(2026)* | 122B (**10B**) / 120.6B (**12B**) | 262K / **1M** | 76.5 GB / 67–70 GB *(NVFP4)* | **Apache 2.0** / OpenMDW-1.1 | Qwen3.5-122B: SWE 72.4%, GPQA 85.5%; Nemotron 3.5: SWE 71.1%, GPQA ~87% | 96 GB *(tight)* or 128 GB Unified |
| **`Qwen3.8-Flash-Next`** *(Aug 26, 2026)* | ~180B (125B MoE + 51B N-gram) / **~6B** act. | 262K (1M) | ~95–105 GB | Qwen Comm. 1.0 | GPQA 91.7%, LCB v6 91.9%, SWE-Multi 81.0%, SWE-Pro 62.5% | 128 GB *(tight)* or 192–256 GB |
| **`DeepSeek-V4-Flash`** (`-0731`, Jul 2026) | **284B** / **13B** MoE | **1M** | ~162–165 GB | **MIT** | SWE-bench Ver. 73–79%, GPQA 88.1% | 192 GB *(Gorgon Halo / TinyBox)* or 256 GB |
| **`GLM-5.3-Flash` / `Qwen3.5-397B-A17B`** *(2026)* | 320B (**18B**) / 397B (**17B**) | **1M** / 262K | 182–200 GB / 199–214 GB | **MIT** / **Apache 2.0** | Qwen3.5-397B: SWE 76.4%, GPQA 88.4%, AIME26 91.3–96.7% | 256 GB (M5 Ultra / 2× Spark / 2× PRO 6000) |
| **`Llama 4 Maverick` / `GLM-4.7`** *(2025)* | 400B (**17B**) / 355B (**32B**) MoE | 1M / 200K | 224–245 GB / 195–205 GB | Llama 4 / **MIT** | GLM-4.7: SWE 73.8%, GPQA 85.7% | 256–512 GB |
| **`DeepSeek-V3.2` / `V4.1-Flash` / `GLM-5.2` / `GLM-5.3`** | 685B (**37B**) · V4.1: 748B+15B Engram=**763B** · GLM: 744B–753B | 160K–**1M** | 353–433 GB *(V4.1 ~501 GB; GLM-5.3 ~470 GB)* | **MIT** | V3.2: SWE 73.1%, AIME25 93–96.7%; GLM-5: SWE 77.8%, AIME26 92.7% | 512 GB–1 TB (M5 Ultra / 2× M5 Ultra TB5 / 8× Spark / 2× GB300) |
| **`Kimi-K2-Thinking` / `DeepSeek-V4-Pro` / `Kimi-K3`** | 1T (**32B**) · 1.6T (**49B**) · 2.8T (**104B**) | 256K–**1M** | 550 GB · 850–900 GB · 1.4–1.5 TB | Mod. MIT / **MIT** / Custom | V4-Pro: SWE 80.6%, GPQA 90.1–92.8%; K3: GPQA 93.5% | 4× M5 Ultra TB5, 2× DGX Station, or TinyBox Red Kimi |

### 5.2 Cross-Hardware Measured Benchmarks on Modern Open-Weight Models (All Speeds in `tok/s`)

*All figures below are **measured primary benchmarks** (zero synthetic bandwidth estimators; `—` denotes fits memory but unmeasured independently; `OOM` denotes exceeds usable GPU memory). Interactive reading anchor: `<8 tok/s` = sluggish, `15–30 tok/s` = comfortable chat, `50+ tok/s` = responsive coding/Chain-of-Thought. Where M5 runs are not yet published for a specific model, verified M3/M4 baselines are explicitly marked as conservative lower bounds.*

#### 5.2A Single-Stream (`B=1`) Raw Decode (`tg`) & Prompt Prefill (`pp`) in `tok/s`

| Model (4-Bit / Native Quant) | DGX Spark (128 GB, 273 GB/s) | Strix Halo 395 (128 GB, 256 GB/s) | Mac Studio M5 Max (128 GB, 614 GB/s) | Mac Studio M5 Ultra (256/512 GB, 1,228 GB/s) | Mac Studio M3 Ultra (512 GB, 819 GB/s) | RTX 5090 (32 GB, 1,792 GB/s) | RTX PRO 6000 (96 GB, 1,792 GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5/3.6-35B-A3B`** *(~21 GB)* | **37–58** (`pp2048` 2,828) | **53.4** Vulkan / **39.7** ROCm (`pp512` 880) | **120–140** | **160–200+** *(Qwen4 Q8 @ 196K: 85)* | — | **165–215** (`pp` 6,500–12,000) | **~176** *(FP8; `pp` 15,000–17,000)* |
| **`Qwen3.5/3.8-27B Dense`** *(~16.7 GB)* | **12.2** | **11–12** | **24–28** | **48–54** (`pp4K` 1,800–2,733) | **30–38** (`pp4K` 1,150) | **55–84** (`pp` 3,000–8,000) | **60–90+** |
| **`Gemma 4 26B-A4B` / `31B`** *(17 / 20 GB)* | 26B: **40–55**; 31B: **6–9.7** | `pp512`: 1,329 (26B) / 323–428 (31B) | *(M4 Max 26B: 115–118)* | — | — | 26B: **~152**; 31B: **55–65** | — *(batched below)* |
| **`GLM-4.7-Flash`** *(30B-A3B, ~18 GB)* | — | **63.6** Vulkan / **46.3** ROCm (`pp512` 860) | — | — | — | **~174** (`pp` 2,400) | — |
| **`gpt-oss-120b`** *(MXFP4, ~60.8 GB)* | **50–60.5** (`pp2048` 1,820) | **37.5–56** ROCm / ~34 Vulkan (`pp512` 610) | **55–65+** | **130–142** | **70–76** | **OOM** | **160–210** *(up to 230 FlashInfer)* |
| **`Qwen3.5-122B-A10B`** *(~76.5 GB)* | **14–17** | **19–27** | **~60** (`pp` 880–1,230) | — | — | **OOM** | **~105** *(tight)* |
| **`Qwen3.8-Flash-Next`** *(~180B, ~100 GB)* | **OOM** | **OOM** *(fits 192 GB Gorgon)* | **83–90** *(tight)* | **90.7** (4K) → **60.6** (128K); `pp16K` **2,887** | `pp16K` 1,143 | **OOM** | **OOM** *(needs 2×)* |
| **`Llama 3.3 70B Dense`** *(~42 GB)* | **4.5–6.8** Q4 / 2.7–4.7 FP8 | **4.8–5.2** | **12–14** | **23–27** | **16–18** MLX / 13–14 `llama.cpp` | **OOM** | **32–40** |
| **`DeepSeek-V4-Flash`** *(284B, ~165 GB)* | **OOM** *(1 node)* | **OOM** *(128 GB)* | **OOM** | **45–55** *(256 GB)* | — | **OOM** | **OOM** *(needs 2×)* |
| **`Frontier 397B–671B+`** *(Q4)* | **OOM** *(1 node)* | **OOM** | **OOM** | **GLM-5.3-Flash: 47–60+**; **DS-671B: 25–30** | **397B: 35–55**; **DS-671B: 18–21** (short) | **OOM** | **OOM** *(needs 3×–4×)* |

#### 5.2B Speculative (`MTP`), Batched Multi-User (`agg`) & Additional Compact Platform Benchmarks (`tok/s`)

| Model | Speculative / MTP Single-User Speeds | Multi-User Batched Aggregate Speeds | Other Compact Platforms Measured |
| :--- | :--- | :--- | :--- |
| **`Qwen3.5/3.6/4-35B-A3B`** | Spark **115**; M5 Max (Qwen4 Q8e) **149.4** (`pp` 5,793); M3 Ultra **150–199**; RTX 5090 **260–620** | — | **1× AMD R9700:** **127.4**; **Gorgon Halo Q6/Q8:** **32–56** (`pp` 1,117) |
| **`Qwen3.5/3.8-27B Dense`** | Spark (DFlash) **33.2**; Strix Halo **18–24**; RTX 5090 **210–280** | RTX PRO 6000: **2,700+ agg**; 4× Intel B60 (`C=64`): **685 agg** | **1× Intel B60:** **15–19** raw (20–25 MTP); **4× B60 (`TP=4`):** **59** raw / **93** spec |
| **`Gemma 4 26B / 31B`** | — | Spark 26B (`C=8`): **303 agg**; PRO 6000 31B FP8/NVFP4 (`C=12–24`, 700 ms TTFT): **~1,170 agg** | **DGX Spark F16 26B:** **26.5** (`pp2048` 2,273); **RTX 5090 12B QAT:** **139.5** |
| **`gpt-oss-120b`** | — | Spark (`C=256`): **860+ agg**; PRO 6000 (`C=128`): **4,000–6,500+ agg** | **Jetson Thor:** **41.8** (`pp2048` 937); **QuietBox 2:** **6.9–10.05** (`B=1`, Fixstars) |
| **`Qwen3.5-122B-A10B`** | Spark **33–34**; 2× PRO 6000 NVFP4 **190–207** (SGLang) | Strix Halo vLLM: **58.4** (1×) → **105.3** (2× RoCE) | **Gorgon Halo Q6_K:** **~14** |
| **`Llama 3.3 70B Dense`** | — | PRO 6000 FP8 (`C=24`): **450 agg**; QuietBox 2 (`B=32`): **476.5 agg** (~14.9/user) | **2× AMD R9700 (`TP=2`):** **25–45** |
| **`DeepSeek-V4 / Frontier 397B–816B`** | M5 Ultra 512 GB (V4.1 @ 512K warm): **99–130+**; 2× Spark `TP=2` (V4-Flash): **41–53** prose / **70–81** JSON | **1× GB300 HBM3e (`C=32`):** V4-Flash **1,766–3,652**; **2× GB300 (`C=32–256`):** GLM-5.2/5.3 **1,525–5,018** | **GB300 `B=1`:** Qwen3.8-Flash **~354** (`pp64K` 38,000+); GLM-5.2/5.3 **107–165**; **4× M5 Ultra TB5 (816B):** **36.7** |

### 5.3 Long-Context Degradation (0K → 128K) & Reasoning Time-to-Answer (TTFAT)

Modern reasoning models emit **4,000 to 16,000+ internal Chain-of-Thought (CoT)** tokens on top of 16K–64K codebase or RAG prompts. As formalized by *Artificial Analysis* in 2026, user-perceived wait time is **Time-to-First-Answer-Token (TTFAT)**:

$$\text{TTFAT} = \text{TTFT}(\text{context}) + \frac{N_{\text{thinking}}}{\text{tg}(\text{context})}$$

#### Measured Long-Context Curves (Verified 2026 Sweeps)
- **Apple Mac Studio M5 Ultra vs. M3 Ultra (*Context Studios*, `oMLX`, `Qwen3.8-Flash-Next`):** 4K = **90.7 tok/s** (2.5 s TTFT); 16K = **2,887 tok/s** prefill (2.53× M3 Ultra's 1,143 tok/s), 6.2 s TTFT (*MacStories* logged 16K TTFT falling 13.9 s → 5.6 s); 64K = **83.8 tok/s** (-7.6% vs. 4K via hybrid linear attention, 23.7 s TTFT); 128K = **60.6 tok/s** (-33.2%, 49.2 s TTFT).
- **NVIDIA RTX 5090 (32 GB):** Dense `Qwen3-32B` (Q4 + FP16 KV) drops 61 tok/s (4K) → 44 tok/s (32K, 28–30 GB) → OOM at 64K. Enabling `--kv-cache-dtype fp8` on `Qwen3.5-35B-A3B` holds 140–195 tok/s at 32K (cold TTFT 5–7 s; warm prefix 0.06–0.24 s) and reaches **76 tok/s at 128K** inside 31.3 GB.
- **NVIDIA RTX PRO 6000 Blackwell (96 GB):** Holds `gpt-oss-120b` (MXFP4) up to 128K–256K on one card (TTFT ~52 ms at 4K, 0.4–1.5 s cold at 32K, 12–20 s at 128K–256K) and `Qwen3.5-122B-A10B` at 32K–64K via 3:1 Gated DeltaNet (~75% KV reduction).
- **AMD Strix Halo 395 (`gfx1151`):** Functional up to 128K on `gpt-oss-120b` only with `-ub 512 --no-mmap -fa on` (see Section 10.1 for Linux watchdog mitigation).

#### Derived Reasoning Stress Test: 32K Codebase Prompt + 8,000 CoT Thinking Tokens

| Hardware Platform | Local Reasoning Model | Verified 32K TTFT | Verified 32K Decode (`tg`) | Total Wait for 8K CoT (**TTFAT**) | Interactive Usability Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **RTX PRO 6000 (96 GB)** | `gpt-oss-120b` (MXFP4) | 0.4–1.5 s | 145–181 tok/s | **45–57 s (0.8–0.9 min)** | Production-grade interactive 120B reasoning |
| **RTX 5090 (32 GB)** | `Qwen3.5-35B-A3B` (Q4 + FP8 KV) | 5–7 s cold *(0.2 s warm)* | 140–195 tok/s | **46–64 s (0.8–1.1 min)** | Fast, capped at ≤35B MoE |
| **Mac Studio M5 Ultra (256/512 GB)** | `Qwen3.8-Flash-Next` (MLX 4-bit) | 12–15 s | 84–88 tok/s | **103–110 s (1.7–1.8 min)** | Strong silent desktop for 120B–400B+ reasoning |
| **Mac Studio M5 Max (128 GB)** | `Qwen3.8-Flash-Next` (MLX 4-bit) | 18–25 s | 65–83 tok/s | **114–148 s (1.9–2.5 min)** | Viable quiet coding & reasoning desktop |
| **NVIDIA DGX Spark (128 GB)** | `gpt-oss-120b` (MXFP4) | 20–32 s | 41–55 tok/s | **165–227 s (2.8–3.8 min)** | Viable on sparse MoEs only |
| **AMD Strix Halo 395 (128 GB)** | `gpt-oss-120b` (MXFP4, ROCm) | 50–70 s | 35–42 tok/s | **240–299 s (4.0–5.0 min)** | Budget MoE box; noticeable cold-prompt wait |
| **Mac Studio M5 Ultra (256/512 GB)** | **Llama 3.3 70B Dense (Q4)** | 42–50 s | 22–26 tok/s | **350–414 s (5.8–6.9 min)** | Async deep research only |
| **DGX Spark / Strix Halo (128 GB)** | **Llama 3.3 70B Dense (Q4)** | 45–150 s | 3.7–4.7 tok/s | **1,750–2,310 s (29–39 min)** | Unusable interactively for CoT reasoning |

```mermaid
xychart-beta
    title "Reasoning Wait Time (Midpoint TTFAT in Seconds: 32K Prompt + 8K CoT — Lower Is Better)"
    x-axis ["PRO6000 120B", "5090 35B", "M5U 180B", "M5M 180B", "Spark 120B", "Halo 120B", "M5U 70B-D"]
    y-axis "Midpoint Wait Seconds (Lower = Faster)" 0 --> 450
    bar [51, 55, 107, 131, 196, 270, 382]
```

*(Omitted from chart scale for legibility: DGX Spark / Strix Halo on dense 70B = ~2,030 s [~34 min], underscoring why sparse MoEs are mandatory on 256–273 GB/s systems. For disaggregated Prefill/Decode across Spark + Mac Studio and its 10GbE vs. RDMA KV-cache cutoff, see Section 11.3 #3.)*

---

## 6. Beyond Text: Diffusion, VLMs, Audio, RAG & Robotics VLA

Hardware rankings invert outside autoregressive text decode: diffusion denoising, vision encoders, and embedding indexing are **compute-bound**, while always-on audio rewards **low-wattage Apple Neural Engine (ANE) and AMD XDNA 2 NPU offloading**.

### 6.1 Image & Video Diffusion Benchmarks (The Compute Flip & 32 GB VRAM Cliff)

#### Canonical Late-2026 Generative Media Models
- **Image:** **FLUX.1 [dev]** (12B, 24 GB BF16 / 12 GB FP8, non-comm; *Schnell* = Apache 2.0) · **FLUX.2 [dev]** (Nov 2025, 32B DiT + 24B Mistral-3 text encoder = **85–140 GB peak BF16**, 32–45 GB FP8, ~18–20 GB NVFP4, non-comm) · **FLUX.2 [klein] 4B & 9B** (Jan 2026; 4B = Apache 2.0, 8.4–13 GB) · **Qwen-Image v1** (20.4B + 8.3B VL = **44.6 GB peak BF16**, Apache 2.0; v2.1 7B non-comm) · **Z-Image-Turbo** (6B, Apache 2.0, <16 GB) · **HiDream-I1** (17B, MIT).
- **Video:** **Wan 2.2 T2V/I2V-A14B** (27B total / 14B active MoE, Apache 2.0, **74.7 GB [69.6 GiB]–80 GB BF16 resident**) & **TI2V-5B** (~24 GB) · **LTX-2 / LTX-2.5** (Aug 2026, 22B native synchronized audio+video DiT, free commercial <\$10M ARR, 32 GB min FP8/NVFP4, 48–80 GB BF16).

#### 6.1A Verified Image Diffusion Speeds (1024×1024; `—` = Unmeasured Independently)

| Platform (VRAM) | FLUX.1 [dev] (20–25 steps) | FLUX.2 [klein] 4B (4 steps) | FLUX.2 [dev] 32B (1024²) | Qwen-Image v1 (44.6 GB BF16) / SDXL |
| :--- | :---: | :---: | :---: | :---: |
| **RTX 5090 (32 GB)** | **10.8 s** BF16 · **6.0–8.8 s** FP8 · **<4 s** FP4 TRT (30 steps) | **~0.45 s** (NVFP4) | **60–120 s** FP8 *(CPU offload)* · 10–15+ min BF16 | SDXL FP16: **5.2–5.36 s** |
| **RTX PRO 6000 (96 GB)** | **~6.0 s** FP16 (25 steps) | **~0.56 s** (NVFP4, 1.76 img/s) | **100% resident** FP8/NVFP4 *(0 offload)* | **Qwen-Image BF16: 18.03 s** *(2.93× RTX 6000 Ada)*; SDXL: **5.3–5.46 s** |
| **DGX Spark (128 GB)** | **32.61 s** warm (113.2 s cold) · Schnell FP4 TRT: **2.6 s** | — | **50.14 s** FP8 warm *(beats offloading 5090)* · **80.25 s** full | Z-Image-Turbo: **16–43.7 s** warm |
| **Mac Studio M5 Ultra** | *(M3 Ultra baseline: 70–95 s)* | **1.77 s** *(4.0× faster than M3 Ultra's 7.00 s)* | — | Qwen-Image 2.1 Turbo (8 steps): **3.6 s** INT8 / **5.9 s** BF16 |
| **Mac Studio M5 Max** | **3.3× faster than M4 Max** *(Draw Things Metal 4; ~20–40 s quant)* | **≤1 s** *(Lightning draft)* | — | SDXL BF16 (30 steps): **~12 s** |
| **AMD Strix Halo 395** | **75–90 s** warm *(~4.7 s/step Q8)* | — | — *(fits 128 GB UMA)* | SDXL BF16 (30 steps): **~81 s**; Procyon SD 1.5: 937 pts |
| **AMD R9700 (32 GB)** | **~39.8 s** FP16 | — | — | SDXL (20 steps ROCm): **5.2 s** warm / 9.02 s cold |
| **Intel Arc Pro B60 (24 GB)** | **130–140 s** *(Q8_0, 1024×1984, 6.5–7.0 s/step)* | — | — | SDXL (30 steps): **~8 s** |

#### 6.1B Verified Video Diffusion Speeds (`Wan 2.2` & `LTX-2.5` Measured Platforms Only)

| Platform (VRAM) | Wan 2.2 (5 s Clip / Step Rate) | LTX-2.5 (Native Audio + Video) |
| :--- | :--- | :--- |
| **RTX 5090 (32 GB)** | **~2.11 s/step** (4.1× Spark); **30–35 s** (480p 4–8 steps Lightning); BF16 14B hits VRAM offload cliff | **5 s (1280×736 warm):** **22.64 s** NVFP4 / **28.59 s** FP8; **30 s:** **196.58 s** NVFP4 |
| **RTX PRO 6000 (96 GB)** | **I2V-A14B BF16 (74.7 GB resident, 0 offload):** **~5.0 min** (480p 20 steps) / ~160 s mid-tier | — *(holds full BF16 resident; exact timing unverified)* |
| **DGX Spark (128 GB)** | **TI2V-5B (121 frames):** **14.1 min** warm; **14B FP8 (640²):** **9.4 min** warm (~8.60 s/step) | — |
| **Apple M5 Silicon** | **M5 entry/mid baseline (`qlip-mlx` INT8, 14B I2V):** **~21.8 s/step** *(exact M5 Max/Ultra tier timings unverified)* | **M5 Ultra:** **2 s clip = 14.0 s** (vs. M3 Ultra 24.3 s); **4 s clip = 17.8 s** (**2.72×** vs. M3 Ultra 48.4 s) |
| **AMD Strix Halo / R9700 / Intel B60** | Strix Halo 14B (UMA): **~5–15+ min**; R9700 14B 4-step GGUF: **5–9+ min** *(ROCm 7.x 2nd-run `CausalConv3d` hang; ROCm 10.2 status unverified)*; B60 10 s 4-step Q2_K: **~14 min** | — *(unverified across AMD/Intel/Spark/PRO 6000; see Section 14.2)* |

```mermaid
xychart-beta
    title "Single-Model Image Diffusion: FLUX.1 [dev] 1024x1024 Warm Seconds (Lower Is Better)"
    x-axis ["PRO 6000", "RTX 5090", "DGX Spark", "AMD R9700", "Strix Halo", "Arc B60"]
    y-axis "Seconds per Image (Lower = Faster)" 0 --> 150
    bar [6, 7, 33, 40, 82, 135]
```

**Two Key Diffusion Findings:** (1) On **FLUX.2 [dev] 32B FP8**, a 128 GB **DGX Spark (50.14 s warm)** outperforms a 32 GB **RTX 5090 (60–120 s)** because the 5090 offloads the 24B Mistral-3 encoder + 32B DiT to host RAM; only the **96 GB RTX PRO 6000 Blackwell** combines full GDDR7 speed with zero offload on Wan 2.2 A14B and Qwen-Image. (2) Apple M5 Neural Accelerators deliver a **2.7×–4.0×** diffusion speedup over M3/M4 via Metal 4 INT8 attention.

### 6.2 Vision-Language Models (VLMs) & Native Multimodal Benchmarks

Modern open weights (**Qwen3-VL**, **Qwen3.5**, **Gemma 4**, **Llama 4 Scout**, **Mistral Small 3.1/3.2**) integrate vision natively (Gemma 4 12B replaces the 550M ViT with an encoder-free 35M patch embedder). Always pin `mmproj` to GPU to avoid 30 s+ CPU image-decode stalls (see Section 10.1).

| Hardware Platform | Verified VLM & Runtime | Vision Prefill / Latency | Decode Throughput | Primary Source |
| :--- | :--- | :--- | :---: | :--- |
| **Jetson AGX Thor (128 GB)** | **Qwen2.5-VL 3B / 7B** (`vLLM` JetPack 7) | 7B prefill E2E: **83.1 ms** | 3B: **71.7** (`C=1`) / **356.9** (`C=8`); 7B: **45.0** / **252.0** tok/s | NVIDIA Jetson Official (2025–2026) |
| **Jetson AGX Thor (128 GB)** | **Llama 3.2 11B Vision** & **Cosmos VLM** (`TensorRT-Edge-LLM`) | Cosmos image (~911 tok): **190 ms** (4,845 tok/s); video (~1,263 tok): **210 ms** (6,032 tok/s) | 11B: **26.3** (`C=1`) / **69.6** (`C=8`); Cosmos: **41.8–42.6** tok/s | NVIDIA `TensorRT-Edge-LLM` (2026) |
| **DGX Spark (128 GB)** | **Qwen2.5-VL-7B NVFP4** (`TensorRT-LLM`) | *(Official Table 4 65.8k input rate audited in Section 14.1)* | **41.71 tok/s** *(single-stream anchor)* | NVIDIA DGX Spark Table 4 |
| **Mac Studio M4 Max (128 GB)** | **Qwen3-VL-8B 4-bit** (`vllm-mlx`, video) | 2 frames: **5.71 s** · 16 frames: **10.96 s** · 64 frames: **59.81 s** *(prefix cache cuts 21.7 s → <1 s)* | **57.1** (2 fr) / **23.4** (16 fr) / **4.3** tok/s (64 fr) | `vllm-mlx` arXiv (2026) |
| **Apple M5 Max vs. M3/M4 Max** | **Qwen3-VL-8B** (LM Studio / MLX, 4–6 MP PDFs) | **72%–83% faster total image inference** vs. M3/M4 Max *(M5 Neural Accel.)* | +12% bandwidth-scaled vs. M4 Max | LocalLLaMA Comparison (Late 2026) |
| **AMD Strix Halo 395** | **Qwen2.5-VL-7B** (Vulkan) · **Gemma 3 4B Vision** (XDNA 2 NPU) | NPU Gemma 3 4B: **~2 s** image; 2.2K TTFT 3.3 s cold → **1.0 s cached** at **<20 W** | 8060S iGPU (7B Q4): **~21 tok/s** | Strix Halo GitHub & FastFlowLM (2026) |

### 6.3 Audio AI (STT / ASR, TTS) & Audio-Native Omni Models

*Metric note: **RTF (Real-Time Factor)** = processing time ÷ audio length (lower is faster); **× RT** = `1 / RTF` (higher is faster; e.g., `100× RT` transcribes 1 hour of audio in 36 s).*

| Modality & Model | Hardware & Accelerator | Runtime | Latency (TTFA / TTFT) | Verified Speed (`× RT` / RTF) | Memory / Power & Source |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **STT: Parakeet TDT 0.6B v3** *(CC-BY-4.0, 25 langs)* | Apple M4/M5 Pro — **ANE** | `FluidAudio` (CoreML) | Streaming 320 ms–2 s | **128.6× RT** (RTF 0.0078; 1 hr in <28 s) | ~66 MB RSS, **<10 W ANE, 0% GPU** (`FluidAudio`, 2026) |
| **STT: Qwen3-ASR 0.6B / 1.7B** *(Apache 2.0, 52 langs)* | Apple Silicon (MLX) · Datacenter vLLM | `speech-swift` / `vLLM` | vLLM TTFT **92 ms** | MLX: **71.4× RT** (0.6B) / **37.0× RT** (1.7B); vLLM (`C=128`): 2,000+ audio s/s | 1.03–1.92 GB RSS (`soniqo.audio`; arXiv:2601.21337) |
| **STT: Whisper Large v3 Turbo** *(809M, 99 langs)* | RTX 5090 (32 GB) | `faster-whisper` (CTranslate2) | Brief burst | **~53× RT** (RTF 0.019; 1 hr in ~68 s) | 1.6–2.5 GB VRAM (RunPod, 2025–2026) |
| **STT: Whisper Large v3 Turbo** | AMD Strix Halo (**XDNA 2 NPU** vs. iGPU) | `FastFlowLM` vs. `whisper.cpp` | NPU enc: 606 ms / 30 s | NPU: **7.7×–12.5× RT** · iGPU: **17.5× RT** (ROCm) / **13.1× RT** (Vulkan) | NPU rail **~2–20 W** (up to 67× less J/tok than iGPU) |
| **TTS: Kokoro-82M** *(Apache 2.0)* | Apple M4 Max · Discrete GPU / CPU | `mlx-audio` / ONNX | **~100 ms** (M4 Max) / **46–63 ms** (dGPU) | M4 Max: **~22× RT** (BF16) · dGPU: 10×–50× RT · CPU: 1.3×–2.2× RT | ~160–400 MB (`mlx-audio`, 2026) |
| **TTS: Qwen3-TTS 0.6B / 1.7B** *(Apache 2.0, 3 s clone)* | DGX Spark | `faster-qwen3-tts` (CUDA Graphs) | **364 ms** (0.6B) / **400 ms** (1.7B) | **2.26× RT** (0.6B) / **1.87× RT** (1.7B) | Real-time streaming w/ headroom (`faster-qwen3-tts`) |
| **TTS: Qwen3-TTS 0.6B / 1.7B** | RTX 4090 · H100 (`vllm-omni`) | `faster-qwen3-tts` / `vllm-omni` | **156 / 174 ms** (4090) · **64 ms** (H100) | RTX 4090: **4.78–5.56× RT** (0.6B) / **4.22–4.78× RT** (1.7B) | Reference discrete GPU baselines (`vllm.ai`, 2026) |
| **TTS: Chatterbox-Flash** *(MIT, May 2026)* | H100 · Apple M4 Max | FlashInfer / `mlx-audio` | **103–118 ms** (H100) · 200–400 ms (M4 Max) | **9.3×–13.2× RT** (H100) / **1.3×–1.5× RT** (M4 Max) | 2–3.5 GB weights (arXiv:2605.22618) |
| **TTS: OmniVoice** *(Apr 2026, 600+ langs)* | Discrete GPU | Native streaming | Low-latency | **27.2× RT** (`B=1`) / **87.0× RT** (`B=8`) | 2–3.5 GB weights (arXiv:2604.00688) |
| **Omni Audio: `Qwen3-Omni` (30B-A3B)** | Single RTX 5090 (32 GB) vs. H200/A100 | `fractalyze/vllm-omni` (AWQ 4-bit) | **~23 ms** (5090; stock 206–226 ms) · ~934 ms (official) | **17×–19× RT** (RTF 0.052–0.059; 238 tok/s text) vs. **3.1× RT** official | Full speech-to-speech on 1× 32 GB GPU (`fractalyze/vllm-omni`) |

### 6.4 Local RAG Embeddings & Rerankers

- **Verified Throughput (`bge-large-en-v1.5`, 335M FP16, 512-tok chunks — `runcrate.ai`):** **RTX 5090 = 411 passages/s** (~210k tok/s) vs. **H100 (598 passages/s)** and **L40S (305 passages/s)**.
- **Engine Choice Outweighs Hardware (*RunPod Embedding Suite*):** Changing the serving engine swings throughput by **up to 11×** on identical silicon. Use **Hugging Face TEI** for BERT-family encoders (`bge-large`, `MiniLM`), **vLLM (`--runner pooling`)** for decoder-based **`Qwen3-Embedding` (0.6B/4B/8B)**, while **`BGE-M3` (568M)** tracks near parity (L40S/RTX 6000 Ada ~275 passages/s on TEI; H200 ~1,345 passages/s).
- **Low-Power Background Offload:** On Apple Silicon (CoreML ANE), 4-bit BERT embeddings reach **~2,380 short docs/s** (10,000 docs in 4.2 s, <20 ms latency); on AMD Strix Halo, `FastFlowLM` runs `Embedding-Gemma-300M-NPU2` on the XDNA 2 NPU with zero GPU contention. *(Impossible multi-PFLOPS SEO embedding claims were quarantined—see Section 14.1.)*

### 6.5 Robotics Vision-Language-Action (VLA): Official `NVIDIA/Isaac-GR00T N1.7` Matrix

*(4 denoising steps, 1 camera; 10–25 Hz policy inference sustains 30 Hz physical robot control via asynchronous action chunking. Source: `NVIDIA/Isaac-GR00T` official benchmarks, 2026.)*

| Hardware Platform | PyTorch Eager (Hz) | TensorRT FP16 (Hz / Latency) | Quantized / Custom Engine Peak | Single-GPU BF16 Training Step (2-cam) |
| :--- | :---: | :---: | :---: | :--- |
| **RTX PRO 6000 Blackwell (96 GB)** | **12.8 Hz** | **35.9 Hz** (~27.9 ms; ties H100) | — | **119.3 ms** std; max batch **502** (**131.3 samples/s**, ahead of H100 batch 409) |
| **NVIDIA H100 (80 GB Reference)** | 11.7 Hz | **35.9 Hz** (~27.9 ms) | — | 115.5 ms std; max batch 409 (192.6 samples/s) |
| **RTX 5090 (32 GB)** | — | — | GR00T N1.6 `FlashRT`: **76–80 Hz** (12.5–13.1 ms); OpenVLA-OFT: **~55 Hz** (18 ms) | Fast, capped by 32 GB batch ceiling |
| **Jetson AGX Thor (128 GB, `sm_110`)** | **8.9 Hz** | **12.4 Hz** (~80.6 ms; beats Spark) | **GR00T N1.7 TRT NVFP4: 24.7–25.1 Hz** (40 ms; 2.0× vs. TRT FP16 / 2.8× vs. Eager); OpenVLA 7B: 6–7 Hz | Primary on-robot controller (40–130 W) |
| **DGX Spark (GB10, 128 GB, `sm_121`)** | 7.9 Hz | **10.1 Hz** (~99.0 ms) | — | Desktop CUDA prototyping |
| **Jetson AGX Orin (64 GB Legacy)** | 2.9 Hz | 6.6 Hz (~151.5 ms) | — | Legacy baseline (Thor is 1.9×–3.8× faster) |

---

## 7. AI Model Training, Fine-Tuning & GRPO / RLVR Post-Training

When workflows include real training or post-training (SFT, LoRA/QLoRA, or GRPO/RLVR reasoning alignment), memory capacity alone is insufficient. Systems must balance **VRAM ceilings, dense BF16 backward compute, and rollout-decode bandwidth**.

### 7.1 Exact Training Memory Footprint Math

Let `P` = model parameters in billions (`S = 2,048–4,096`, micro-batch `B = 1–2`, **FlashAttention + Gradient Checkpointing enabled**; disabling gradient checkpointing adds +15 to +50 GB):

$$\text{VRAM}_{\text{QLoRA}} \approx 0.72P\text{ GB} + \text{Activations (2–35 GB)}$$
$$\text{VRAM}_{\text{LoRA (BF16)}} \approx 2.25P\text{ GB} + \text{Activations (3–40 GB)}$$
$$\text{VRAM}_{\text{Full-FT (Standard)}} \approx 16\text{–}18P\text{ GB} + \text{Activations} \quad \big(\text{drops to } \sim 6\text{–}8P\text{ GB with 8-bit AdamW \& pure BF16}\big)$$

| Model Size | 4-Bit Inference (32K / 128K Ctx) | QLoRA Fine-Tune (Std / Unsloth) | Standard BF16 LoRA | Standard Full-FT (16–18 bytes/param) | Memory-Optimized Full-FT (8-bit AdamW, No FP32 Master) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **7B / 8B** | ~10.5 / ~23.5 GB | **9–11 GB** *(Unsloth ~7 GB)* | **22–26 GB** | **135–155 GB** | ~60–75 GB |
| **14B** | ~15.5 / ~32.0 GB | **15–18 GB** *(Unsloth ~12 GB)* | **38–42 GB** | **235–265 GB** | ~105–120 GB |
| **32B** | ~30.0 / ~56.0 GB | **27–31 GB** *(Unsloth ~22–25 GB)* | **80–86 GB** | **525–595 GB** | ~230–260 GB |
| **70B** | ~55.0 / ~88.0 GB | **55–65 GB** *(Unsloth ~46–52 GB)* | **165–175 GB** | **1,140–1,290 GB** | ~490–560 GB |
| **120B MoE** (`gpt-oss`) | ~66.5 / ~70.5 GB | **85–95 GB** *(Unsloth ~65–80 GB MXFP4)* | **265–280 GB** | **1,900–2,150 GB** | ~820–950 GB |
| **235B MoE** (`Qwen3`) | ~151 / ~170 GB | **175–190 GB** | **525–550 GB** | **3,800–4,300 GB** | ~1,650–1,850 GB |
| **671B MoE** (`DeepSeek`) | ~410 / ~418 GB | **460–490 GB** | **1,450+ GB** | **10,800–12,200 GB** | ~4,700–5,300 GB |

### 7.2 What Each Hardware Memory Tier Can Actually Train (Without OOM)

| Usable Memory Tier (Representative Hardware) | Max QLoRA Model | Max BF16 LoRA Model | Max Standard Full-FT (16–18 bytes/param) | Max 8-Bit AdamW Full-FT |
| :--- | :--- | :--- | :--- | :--- |
| **32 GB** *(RTX 5090)* | **14B** comfortably *(32B / `gpt-oss-20b` w/ Unsloth)* | **8B–9B** *(OOMs Qwen3.5-27B/35B)* | **1.5B** | **3B** |
| **48 GB** *(Dual RTX 3090 / Dual Arc Pro B60)* | **32B** comfortably | **14B** | **2B–3B** | **7B** |
| **56–64 GB** *(2× AMD R9700 62 GB ROCm; Mac mini M5 Pro ~56 GB MLX only)* | **32B** comfortably *(70B tight w/ Unsloth on R9700; ≤32B on Mac mini)* | **14B–27B** *(Qwen3.5-27B fits 2× R9700; tight on Mac mini)* | **3B–4B** | **8B** |
| **96 GB** *(RTX PRO 6000 Blackwell)* | **70B**, **Llama 4 Scout (109B)** & **`gpt-oss-120b`** | **32B–35B** *(fits Qwen3.5-35B-A3B)* | **4B–5B** | **8B–12B** |
| **128 GB Unified** *(DGX Spark / M5 Max / Strix Halo; ~112–118 GB usable)* | **70B**, **Llama 4 Scout** & **`gpt-oss-120b`** | **32B–35B** | **6B** | **8B–14B** |
| **160–192 GB** *(Gorgon Halo ~160 GB usable / TinyBox Red Flash 188 GB)* | **120B MoE** *(Gorgon Halo)* · **235B MoE tight** *(Red Flash 188 GB only)* | **70B** *(Red Flash 188 GB)* | **8B–10B** | **14B–24B** |
| **256 GB Unified** *(Mac Studio M5 Ultra ~240 GB / 2× DGX Spark ~228 GB)* | **235B MoE** | **70B** | **12B–14B** | **24B–32B** *(tight on 2× Spark)* |
| **512 GB Unified** *(Mac Studio M5 Ultra ~480 GB usable)* | **235B MoE** comfortably *(671B only @ 2–3 bit)* | **120B MoE** | **24B–27B** | **48B–60B** |

### 7.3 GRPO / RLVR Reasoning Post-Training & The Qwen3.5 BF16 Cliff

Unlike static SFT, **GRPO (Group Relative Policy Optimization) / RLVR (Reinforcement Learning with Verifiable Rewards)** generates `G = 4–16` long reasoning rollouts (2K–8K+ tokens each) per prompt before every gradient update:

1. **Rollout Decode Consumes 70%–90%+ of Wall-Clock Time:** Verified `veRL`, `TRL`, and `Unsloth` traces show that during synchronous colocated GRPO, the backward-compute engine sits idle 70%–95% of the time waiting for vLLM/SGLang rollouts. Low-bandwidth unified boxes (DGX Spark 273 GB/s, Strix Halo 256 GB/s) should restrict local GRPO to **sparse MoE models (`gpt-oss-20b/120b`, `Qwen3/3.5-35B-A3B`)**, whereas **RTX PRO 6000 Blackwell (1,792 GB/s + 96 GB ECC)** handles both dense and MoE GRPO effectively.
2. **Unsloth Efficient GRPO + vLLM Standby Mode:** On Llama 3.1 8B at 20K context (`G = 8`), standard HF TRL + FlashAttention-2 requires **510.8 GB VRAM** (the GRPO logprob loss tensor alone takes 78 GB). **Unsloth Efficient GRPO** reduces this ~90% to **54.3 GB** (2× faster), `UNSLOTH_VLLM_STANDBY=1` shares one weight copy between PyTorch and vLLM (+30% context headroom), and **FP8 GRPO** speeds Ada/Blackwell rollouts by ~1.4×.
3. **The Qwen3.5 Gated DeltaNet BF16 Cliff (*Unsloth*, Aug 2026):** Unsloth advises against 4-bit QLoRA on Qwen3.5 due to severe quantization degradation in its hybrid Gated DeltaNet linear-attention kernels, requiring **BF16 LoRA** instead. That lifts verified VRAM floors to **~56 GB (`Qwen3.5-27B`)** and **~74 GB (`Qwen3.5-35B-A3B`)**—excluding 32 GB GPUs (RTX 5090) and establishing 96 GB RTX PRO 6000 and 128 GB DGX Spark as the entry point for full-fidelity Qwen3.5 post-training. *(By contrast, Gemma 4 E4B QLoRA fits in 10.1–11 GB, `gpt-oss-20b` MXFP4 GRPO fits in 14–16 GB up to 20K context, and Llama 4 Scout 109B Unsloth QLoRA fits in 55–71 GB.)*

### 7.4 Verified Real-World Training & GRPO Throughput

> [!WARNING]
> **Cross-Harness Comparison Warning:** The rows below come from **different public test harnesses, batch sizes, and sequence-packing settings** and cannot be divided directly across rows. For example, Exxactcorp measured RTX PRO 6000 (`4,962 tok/s`) on **unoptimized stock Hugging Face DDP**, whereas NVIDIA measured DGX Spark (`6,969 tok/s`) on **packed-sequence LoRA** and community RTX 5090 tests (`~1,850 tok/s`) used small-batch stock HF. On an identical Unsloth/packed LoRA harness (up to 3× speedup), RTX PRO 6000 exceeds **~14,000–15,000 tok/s**—matching its ~4× sustained BF16 advantage over DGX Spark.

| Platform | Verified Fine-Tuning / GRPO Harness | Measured Speed / Wall Time | Engineering Verdict for Training & RLVR |
| :--- | :--- | :--- | :--- |
| **RTX PRO 6000 Blackwell (96 GB)** | Llama 3.1 8B LoRA (Exxactcorp stock HF DDP) · 70B QLoRA · Qwen3.5-35B BF16 · `gpt-oss-120b` MXFP4 | **4,962 tok/s** stock HF (1×, 25 GB) → **9,541 tok/s** (2× PCIe, 96.1% scaling); 70B QLoRA **1.4–2.1 samples/s** (42 GB); **up to 3× faster** w/ Unsloth | Top single-GPU platform for SFT, Qwen3.5 BF16 LoRA (74 GB), Llama 4 Scout (71 GB), and single-card GRPO. |
| **NVIDIA DGX Spark (128 GB)** | Llama 3.2 3B Full-FT · Llama 3.1 8B packed LoRA · Llama 3.3 70B QLoRA · `gpt-oss-20b` RL | **13,519 tok/s** (3B Full-FT) · **6,969 tok/s** (8B packed LoRA) · **759.8 tok/s** (70B QLoRA = **22 min / 1M tok**) · ~8 hrs/epoch (8B 16K Full-FT) · ~4 hrs / 1k steps (20B RL) | Reliable overnight MoE fine-tuner and cloud-parity lab node; keep GRPO restricted to sparse MoEs. |
| **SFF RTX 5090 (32 GB)** | Llama 3.1 8B stock HF LoRA · Mistral 7B QLoRA · Qwen3-8B / `gpt-oss-20b` FP8 GRPO | **~1,850 tok/s** (8B BF16 stock HF) · **~720 tok/s** (7B INT4 QLoRA) · ~26B QLoRA ~1.1 hrs · **2.1× faster** & -33% VRAM w/ Unsloth | Fast for ≤14B–20B GRPO and SFT, but 32 GB OOMs Qwen3.5-27B/35B BF16 LoRA and 70B QLoRA. |
| **Apple Mac Studio (MLX)** | 8B LoRA/QLoRA (M4 Max) · Native MLX GRPO `G=4` (M3 Max 64 GB) | M4 Max 8B LoRA: **~380 tok/s** (0.85–0.95 it/s, 7–14 GB); M3 Max GRPO: Qwen2.5-3B **~150 tok/s** (12 GB), 7B **~80 tok/s** (24 GB) *(M5 Max/Ultra `mlx-tune` tables: unverified)* | Suitable for privacy-first small adaptations, not high-volume training; lacks Unsloth/FP8/FA-3 parity. |
| **AMD Strix Halo (`gfx1151`, ROCm 10)** | Gemma 3 1B Full-FT/LoRA · Qwen 9B QLoRA · 27B QLoRA functional fit | Gemma 3 1B: 2–3 min; **Qwen 9B QLoRA (batch 8): ~11–15 s/step** *(standardized GRPO `s/step`: unverified)* | Capacity without speed; run HF evals out-of-process to avoid TTM SIGKILLs (Section 10.1). |
| **AMD Radeon AI PRO R9700 (1×–6×)** | Unsloth Desktop ROCm 27B QLoRA · TinyBox MLPerf ResNet-50 | Verified 27B QLoRA convergence on 1× card; ROCm 10.1–10.2 resolved mid-backprop GPU resets *(standardized `tok/s`: unverified)* | Strongest non-NVIDIA training value per TFLOP; requires version-matched ROCm stacks. |
| **Tenstorrent QuietBox 2 / Intel Dual B60** | `tt-train` / `tt-xla` (QuietBox 2); PyTorch `xpu` (B60) | 4-chip DDP scales in C++ `tt-train`; 7B–8B LoRA runs on B60 XPU *(no GRPO/Unsloth parity)* | Compiler and systems research only. |

> [!NOTE]
> **Pre-Training From Scratch Reality Check:** Chinchilla-optimal pre-training of a **1B model** (20B tokens) requires ~1.2 × 10²⁰ FLOPs. Assuming 50% efficiency against *sustained* GEMM TFLOPS (~31–40% peak MFU), that takes **~7 days** on an RTX PRO 6000 (405 TFLOPS), **~28 days** on a DGX Spark (100 TFLOPS), and **~75 days** on Strix Halo (37 TFLOPS). Compact local boxes excel at **100M–1.5B research architectures**, **continued pre-training**, and **LoRA/QLoRA/GRPO post-training**—not pre-training 7B+ foundation models from scratch.

---

## 8. Multi-Lens Efficiency & Price-per-Watt Scorecard

When evaluating **"price per watt"**, avoid hardware **CapEx per Peak Watt (`$/Peak W`)**: high-wattage discrete rigs look artificially inexpensive (`$3.3–$9.4/W`) simply because they burn 700–1,400 W, whereas efficient unified boxes appear costly (`$27–$58/W`). Instead, evaluate **true AI work per Watt**: `Sustained BF16 TFLOPS/W` (training efficiency) and `Tokens per Joule = tok/s ÷ Active LLM W` (inference efficiency).

*Reader Key: **`$/GB`** = model capacity value · **`$/GB/s`** = single-user inference value · **`$/Sust. BF16`** = training value · **`Sust. BF16/W`** = compute efficiency · **`GB/L`** = desk compactness · **`tok/J`** = inference energy efficiency. All `tok/J` cells strictly divide Section 5.2 measured midpoints by Section 3 LLM wall power (`—` = fits memory, unmeasured; `OOM` = exceeds memory; `est.*` = derived from verified scaling).*

| System (Late-2026 Price) | \$/GB Mem | \$/GB/s BW | \$/Sust. BF16 | Sust. BF16/W | Density (GB/L) | 70B Dense (tok/J) | 120B MoE (tok/J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD Strix Halo 395 (Framework, \$3,449)** | **\$26.9** *(1st)* | \$13.47 | \$93.2 | 0.23 | 28.4 | 0.038 | 0.360 |
| **AMD Gorgon Halo 495 (192 GB, \$6,799)** | \$35.4 | \$24.89 | \$174.3 | 0.24 | 42.7 | — | — |
| **NVIDIA DGX Spark 128 GB FE (\$6,950)** | \$54.3 | \$25.46 | \$69.6 | **0.64** | **112.3** | 0.071 | **0.691** *(1st)* |
| **NVIDIA DGX Spark 128 GB OEM 1 TB (\$5,500)** | \$43.0 | \$20.15 | \$55.1 | **0.64** | **112.3** | 0.071 | **0.691** *(1st)* |
| **NVIDIA DGX Spark 64 GB OEM (\$4,999)** | \$78.1 | \$18.31 | \$50.1 | **0.64** | 56.1 | — | OOM |
| **NVIDIA Jetson AGX Thor 128 GB (\$5,499)** | \$43.0 | \$20.13 | \$26.2 | **1.62**† *(1st)* | 82.6 | — | 0.492 |
| **Apple Mac mini M5 Pro 64 GB (\$2,849)** | \$44.5 | \$9.28 | \$98.2 | 0.20 | 79.0 | — | OOM |
| **Apple Mac Studio M5 Max 128 GB (\$5,399)** | \$42.2 | \$8.79 | \$90.0 | 0.30 | 34.7 | **0.137** *(1st)* | 0.632 |
| **Apple Mac Studio M5 Ultra 256 GB 80c (\$10,799)** | \$42.2 | \$8.79 | \$96.4 | 0.29 | 69.4 | **0.125** *(2nd)* | **0.680** *(2nd)* |
| **Apple Mac Studio M5 Ultra 512 GB 80c (\$22,299)** | \$43.6 | \$18.16 | \$199.1 | 0.29 | **138.8** *(1st)* | 0.119 | 0.648 *(3rd)* |
| **2× Mac Studio M5 Ultra 256 GB 64c bare (\$18,998)** | **\$37.1** | **\$7.74** | \$105.5 | 0.23 | 69.4 | ~0.094 est.\* | ~0.460 est.\* |
| **AMD 2× Radeon AI PRO R9700 (64 GB, \$4,100)** | \$64.1 | \$3.20 | **\$13.4** *(1st)* | 0.42 | 2.0 | 0.083 | OOM |
| **Intel Dual Arc Pro B60 (48 GB, \$3,200)** | \$66.7 | \$3.51 | \$22.1 | 0.28 | 1.9 | — | OOM |
| **Used Dual RTX 3090 + NVLink (48 GB, \$2,900)** | \$60.4 | **\$1.55** *(1st)* | \$25.2 | 0.13 | 1.3 | — | OOM |
| **SFF Mini-ITX + RTX 5090 street (32 GB, \$7,500)** | \$234.4 | \$4.19 | \$42.9 | 0.22 | 2.0 | OOM | OOM |
| **Dell T2 + RTX PRO 6000 600 W (96 GB, \$15,000)** | \$156.2 | \$8.37 | \$37.1 | 0.49 | 3.0 | 0.069 | 0.356 |
| **OEM WS + RTX PRO 6000 Max-Q 300 W (\$14,500)** | \$151.0 | \$8.09 | \$53.1 | **0.59** | 3.8 | ~0.109 est.\* | ~0.547 est.\* |
| **Tenstorrent QuietBox 2 (128 GB, \$9,999)** | \$78.1 | \$4.88 | — | — | 3.1 | 0.016 *(B=32/u)*‡ | 0.009 *(B=1)* |
| **TinyBox Red Flash 6× R9700 (192 GB, \$22,000)** | \$114.6 | \$5.73 | \$24.0 | 0.52 | 2.8 | — | — |
| **NVIDIA DGX Station GB300 (748 GB, \$95,000)** | \$127.0 | \$13.38§ | \$47.5 | **1.25** | 9.6 | — | — |

*\*`est.*`: RTX PRO 6000 Max-Q retains 1,792 GB/s bandwidth at 320 W LLM draw (~95% of 600 W decode speed); 2× M5 Ultra TB5 reflects realistic 1.45×–1.55× dense / ~1.35× MoE `TP=2` scaling across 400 W combined LLM draw (so `tok/J` drops vs. 1×).*  
*†Jetson AGX Thor `1.62` divides estimated sustained BF16 (~210 TFLOPS) by **130 W module TDP** (excluding AC PSU overhead and 168 W OCP bursts), whereas all other systems use full wall AC power.*  
*‡QuietBox 2 achieves `0.016 tok/J` per user under batch-32 (476.5 agg ÷ 950 W = `0.502 tok/J` aggregate); sustained BF16 TFLOPS is unverified independently.*  
*§GB300 `$/GB` divides by 748 GB total coherent memory (252 GB HBM3e + 496 GB LPDDR5X); `$/GB/s` divides by 7,100 GB/s HBM3e bandwidth.*

### 8.1 Inference Energy Efficiency: Tokens per Joule on `gpt-oss-120b` (MXFP4)

```mermaid
xychart-beta
    title "Inference Energy Efficiency on gpt-oss-120b MXFP4 (Tokens per Joule — Higher Is Better)"
    x-axis ["QuietBox2", "PRO 600W", "StrixHalo", "Thor", "PRO Max-Q*", "M5 Max", "M5 Ultra", "DGX Spark"]
    y-axis "Tokens/Joule (tok/s per W)" 0 --> 0.80
    bar [0.009, 0.356, 0.360, 0.492, 0.547, 0.632, 0.680, 0.691]
```

**Key Efficiency Takeaways:** **DGX Spark (`0.691 tok/J`)** and **Mac Studio M5 Ultra 256 GB (`0.680 tok/J`)** lead `gpt-oss-120b` MoE energy efficiency (with M5 Ultra running 2.4× faster in absolute `tok/s`), while **M5 Max (`0.137 tok/J`)** leads dense 70B efficiency. Among discrete GPUs, **RTX PRO 6000 Max-Q (300 W)** delivers `0.59 sustained BF16/W` (ahead of the 600 W edition's `0.49`). **Mac Studio M5 Max / Ultra (`$8.79/GB/s`)** matches discrete GDDR7 bandwidth economics (`$8.37/GB/s`) at **11.6×–23.1× higher memory density per liter**.

---

## 9. 3-Year Total Cost of Ownership (TCO), Power Bills & Cloud Break-Even

### 9.1 Verified Late-2026 Cloud GPU Hourly Rates & Utility Benchmarks

- **Electricity Rates (2026 Verified):** U.S. Residential Average **\$0.182/kWh** (*U.S. EIA 2026*; commercial ~\$0.14/kWh) · EU Household Average **\$0.300/kWh** (*Eurostat H1 2026* €0.28/kWh; commercial ~\$0.20/kWh).
- **Cloud GPU Hourly Pricing (Per GPU-Hr, USD):**
  - **RTX 5090 (32 GB):** \$0.60–\$0.64 *(Vast.ai median)* · **\$0.69–\$1.39** *(RunPod Comm/Secure)*
  - **RTX PRO 6000 (96 GB):** **\$1.14–\$1.33** *(Vast.ai)* · **\$2.69** *(RunPod)* · **\$3.03** *(Modal)*
  - **H100 (80 GB):** \$2.69–\$4.39 *(RunPod/Vast)* · **\$3.79–\$4.89** *(Lambda)* · **\$6.88** *(AWS `p5`)* · **\$11.06** *(GCP `a3`)*
  - **H200 (141 GB):** \$4.71–\$5.29 *(Vast/RunPod/Modal)* · **\$7.91–\$10.60** *(AWS/GCP)*
  - **B200 (180–192 GB):** \$7.49–\$8.73 *(Modal/Lambda/RunPod/Vast)* · **\$8.06–\$14.24** *(GCP Flex / AWS)*

### 9.2 3-Year Gross TCO & Cloud Break-Even Table (26,280 Hours = 3 Years)

*Duty cycle modeled at **40% active blended load (`10,512 hrs ≈ 9.6 hrs/day` at `[LLM W + Peak W] ÷ 2`) + 60% idle (`15,768 hrs`)**, alongside **24/7 max-load** electricity ceilings. Break-even hours divide Gross 3-Yr US TCO by matched cloud rates (where algebraic break-even diverges meaningfully at >12,000 hrs due to marginal active power, the exact algebraic figure is shown in parentheses).*

| System (Bare CapEx) | 3-Yr Power @ 40% Active (US / EU) | 3-Yr Power @ 24/7 Max (US / EU) | 3-Yr Gross TCO @ 40% Active (US / EU) | Effective \$/Active-Hr (US 40%) | Cloud Break-Even Hours (Gross US TCO vs. Matched Cloud) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AMD Strix Halo 395 128 GB (\$3,449)** | \$320 / \$528 | \$765 / \$1,261 | **\$3,769** / \$3,977 | **\$0.36/hr** | ~2,712 hrs (2.5 hrs/day) vs. RunPod 5090 (\$1.39/hr) |
| **DGX Spark 128 GB OEM 1 TB (\$5,500)** | \$302 / \$498 | \$741 / \$1,222 | **\$5,802** / \$5,998 | **\$0.55/hr** | ~2,157 hrs capacity-matched vs. RunPod PRO 6000 (\$2.69/hr); **~7k–9k hrs compute-matched**\* |
| **DGX Spark 128 GB FE (\$6,950)** | \$302 / \$498 | \$741 / \$1,222 | **\$7,252** / \$7,448 | **\$0.69/hr** | ~2,696 hrs capacity-matched vs. RunPod PRO 6000 (\$2.69/hr); **~8k–11k hrs compute-matched**\* |
| **Jetson AGX Thor 128 GB (\$5,499)** | \$320 / \$528 | \$622 / \$1,025 | **\$5,819** / \$6,027 | **\$0.55/hr** | No cloud equivalent for on-robot physical-AI edge control |
| **Mac Studio M5 Max 128 GB (\$5,399)** | \$302 / \$498 | \$957 / \$1,577 | **\$5,701** / \$5,897 | **\$0.54/hr** | ~4,101 hrs (3.7 hrs/day) vs. RunPod 5090 (\$1.39/hr); beats cloud on 128 GB privacy |
| **Mac Studio M5 Ultra 256 GB 80c (\$10,799)** | \$585 / \$965 | \$1,841 / \$3,035 | **\$11,384** / \$11,764 | **\$1.08/hr** | **~1,520 hrs** vs. 1× B200 (\$7.49/hr); **~1,076 hrs (1.0 hr/day)** vs. 2× H200 (\$10.58/hr) |
| **Mac Studio M5 Ultra 512 GB 80c (\$22,299)** | \$595 / \$981 | \$1,841 / \$3,035 | **\$22,894** / \$23,280 | **\$2.18/hr** | **~1,145 hrs (1.0 hr/day)** vs. 4× H200 (\$20.00/hr for 671B) |
| **2× M5 Ultra 256 GB 64c bare (\$18,998)** | \$1,171 / \$1,930 | \$3,683 / \$6,071 | **\$20,169** / \$20,928 | **\$1.92/hr** | **~1,008 hrs (0.9 hr/day)** vs. 4× H200 (\$20.00/hr) |
| **Used Dual RTX 3090 + NVLink (\$2,900)** | \$1,655 / \$2,728 | \$4,209 / \$6,938 | **\$4,555** / \$5,628 | **\$0.43/hr** | ~3,277 hrs (3.0 hrs/day) vs. RunPod 5090 (\$1.39/hr) |
| **AMD 2× R9700 Build (\$4,100)** | \$1,320 / \$2,176 | \$3,444 / \$5,676 | **\$5,420** / \$6,276 | **\$0.52/hr** | ~2,015 hrs (1.8 hrs/day) vs. RunPod PRO 6000 (\$2.69/hr) |
| **SFF RTX 5090 Street (\$7,500)** | \$1,397 / \$2,302 | \$3,826 / \$6,307 | **\$8,897** / \$9,802 | **\$0.85/hr** | **6,401 hrs (5.8 hrs/day)** vs. RunPod Secure; **14,350 hrs (15,097 alg., 13.8 hrs/day)** vs. Vast.ai (\$0.62) |
| **Dell T2 + RTX PRO 6000 600 W (\$15,000)** | \$1,559 / \$2,570 | \$3,946 / \$6,504 | **\$16,559** / \$17,570 | **\$1.58/hr** | **2,407 hrs** vs. AWS H100 (\$6.88); **4,369 hrs** vs. Lambda H100 (\$3.79); **6,156 hrs** vs. RunPod PRO 6000 (\$2.69); **13,247 hrs (13,498 alg.)** vs. Vast.ai (\$1.25) |
| **OEM WS + PRO 6000 Max-Q 300 W (\$14,500)** | \$990 / \$1,632 | \$2,200 / \$3,627 | **\$15,490** / \$16,132 | **\$1.47/hr** | Saves \$569–\$1,746 US / \$938–\$2,877 EU in power vs. 600 W edition |
| **Tenstorrent QuietBox 2 (\$9,999)** | **\$3,166 / \$5,219** | **\$6,696 / \$11,038** | **\$13,165** / \$15,218 | **\$1.25/hr** | High operating floor: 320 W idle alone costs **\$2,523 EU** over 3 yrs (before active load) |
| **TinyBox Red Flash 6× R9700 (\$22,000)** | \$3,444 / \$5,676 | \$8,370 / \$13,797 | **\$25,444** / \$27,676 | **\$2.42/hr** | **~4,729 hrs** vs. 2× RunPod PRO 6000 (\$5.38/hr); **~3,397 hrs** vs. 1× B200 (\$7.49/hr) |
| **DGX Station GB300 (\$95,000)** | \$3,300 / \$5,440 | \$7,653 / \$12,614 | **\$98,300** / \$100,440 | **\$9.35/hr** | **~3,452 hrs (3.2 hrs/day)** vs. 2× AWS B200 (\$28.48/hr); **~6,903 hrs** vs. 1× AWS B200 (\$14.24/hr) |

*\*DGX Spark matches RTX PRO 6000 on memory capacity (128 GB vs. 96 GB), not compute speed (PRO 6000 trains 3×–4× faster per hour).*

**Three Core Economic Findings:**
1. **Street-priced RTX 5090 builds rarely beat cloud rentals:** Renting RTX 5090s on Vast.ai (\$0.62/hr) or RunPod (\$1.39/hr) is cheaper than a \$7,500 street rig unless utilization exceeds **5.8 to 13.8 hours/day for 3 years** (or data privacy requires local hardware).
2. **High-VRAM Apple Silicon achieves rapid payback for 24/7 giant-MoE inference:** Matching 256–512 GB VRAM in the cloud requires 1×–2× B200 or 2×–4× H200 rentals (\$7.49–\$20/hr), so M5 Ultra pays back in **~1,000–1,520 active hours (~1–1.4 hrs/day)** at ~200 W.
3. **Idle power matters sharply in Europe (\$0.300/kWh):** Purely plugged in at 0% utilization for 3 years (`26,280 hrs × idle W`), EU electricity costs **\$2,523** for QuietBox 2 (320 W idle) and **\$788** for Used Dual RTX 3090 (100 W idle)—compared to **\$213** for DGX Spark (27 W), **\$118** for Strix Halo (15 W), and **\$55** for Mac Studio M5 Max (7 W). At 40% active duty, EU power climbs to \$5,219 (QuietBox 2) and \$2,728 (Dual 3090) vs. \$498 (M5 Max / Spark).

### 9.3 Net 3-Year TCO (After Resale Salvage), Warranty, ECC & Air-Gap Compliance

*Symmetrical formula applied identically across every row: **`Net 3-Yr US TCO = Gross 3-Yr US TCO (Section 9.2) − Conservative 3-Yr Resale Salvage`**. Optional extended warranties and self-insurance reserves are itemized separately in Column 2 rather than asymmetrically embedded.*

| Platform (40% Active US Duty Cycle) | Base Warranty & Optional 3–5 Yr Coverage | Conservative 3-Yr Salvage (% / \$) | **Net 3-Yr US TCO** (\$/Active-Hr) | GPU ECC | Air-Gap / Regulated Compliance & Repairability |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Apple Mac Studio M5 Max 128 GB** | 1-yr std; AppleCare+ **+\$189** (~3-yr / \$69.99/yr) | 40–50% (\$2,160–\$2,700) | **\$3,001–\$3,541** (\$0.29–\$0.34) | No | Hardware FileVault + Secure Enclave; clean offline MLX/GGUF mirrors; no internal upgrades. |
| **Apple Mac Studio M5 Ultra 256 GB (80c)** | 1-yr std; AppleCare+ **+\$189** | 35–45% (\$3,780–\$4,860) | **\$6,524–\$7,604** (\$0.62–\$0.72) | No | Stronger secondary liquidity than 512 GB; quiet regulated-office operation. |
| **Apple Mac Studio M5 Ultra 512 GB (80c)** | 1-yr std; AppleCare+ **+\$189** | 25–35% (\$5,575–\$7,805) | **\$15,089–\$17,319** (\$1.44–\$1.65) | No | Thin resale liquidity on \$22.3k custom-ordered SKU. |
| **2× M5 Ultra 256 GB 64c (bare pair)** | 1-yr std; 2× AppleCare+ **+\$378** | 35–45% (\$6,649–\$8,549) | **\$11,620–\$13,520** (\$1.11–\$1.29) | No | Individual 256 GB units liquidate more easily than a single 512 GB chassis. |
| **NVIDIA DGX Spark 128 GB FE** | 1-yr std FE *(2-yr EU)*; enterprise OEM 3–5 yr **+\$400+ est.** | 25–35% (\$1,738–\$2,432) | **\$4,820–\$5,514** (\$0.46–\$0.52) | No | Self-encrypting NVMe (SED) + Ubuntu LUKS; offline NGC registry; non-ECC requires frequent checkpoints. |
| **Dell T2 + RTX PRO 6000 600 W (96 GB)** | **3-yr std** (PNY/OEM); extendable to 5-yr Advance Parts Replacement (APR) / NVIDIA AI Enterprise (NVAIE) | 40–50% (\$6,000–\$7,500) | **\$9,059–\$10,559** (\$0.86–\$1.00) | **Yes** | Highest regulated-data standard (HIPAA/SOC 2/defense): full GPU+host ECC, LUKS, modular x86 parts. |
| **AMD Strix Halo 395 (Framework)** | 1-yr std *(2-yr EU)*; modular DIY parts | 30–40% (\$1,035–\$1,380) | **\$2,389–\$2,734** (\$0.23–\$0.26) | No | Strong self-repairability on Framework; expect slower overseas RMA on budget mini-PC brands. |
| **AMD 2× Radeon AI PRO R9700 (64 GB)** | **3-yr** workstation GPU warranty | 30–40% (\$1,230–\$1,640) | **\$3,780–\$4,190** (\$0.36–\$0.40) | **Yes** *(Linux)* | Auditable Linux LUKS + open-source ROCm + GDDR6 ECC at lowest new net \$/hr for training. |
| **SFF RTX 5090 Street (32 GB)** | 3-yr GPU partner warranty | 20–30% (\$1,500–\$2,250) | **\$6,647–\$7,397** (\$0.63–\$0.70) | No | Elevated depreciation risk: buying at \$6k street suffers steep resale loss once GDDR7 supply normalizes. |
| **Used Dual RTX 3090 + NVLink (48 GB)** | **0-yr (No Warranty)** *(hold \$700–\$850 failure reserve)* | 20–30% (\$580–\$870) | **\$3,685–\$3,975** (\$0.35–\$0.38) | No | Aging 2020 silicon; unsuitable for SLA-bound production or university PO mandates. |
| **Tenstorrent QuietBox 2 (128 GB)** | 1-yr std developer appliance | 15–25% (\$1,500–\$2,500) | **\$10,665–\$11,665** (\$1.01–\$1.11) | No | Auditable open-ISA RISC-V stack for air-gapped sovereignty; steep niche resale depreciation. |

---

## 10. Software Ecosystem, Production Parity & Day-1 Configuration

| Stack Capability | x86_64 CUDA (`sm_120`: RTX 5090 / PRO 6000) | ARM64 DGX OS (`sm_121`: DGX Spark) | Apple MLX / PyTorch MPS | AMD ROCm 10.x (`gfx1151` Halo vs. `gfx1201` R9700) | Intel PyTorch XPU (Arc Pro B60) | Tenstorrent `TT-Metalium` / Tinygrad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch Training Stability** | **Tier-1** | **Tier-1 (NGC Docker)** / Friction on bare pip | **MLX: Good** / MPS: 10× slower | **R9700: Good (10.1+)** / Halo: Kernel tuning req. | Usable (`torch.device("xpu")`, IPEX EOL) | Experimental (`tt-xla`) / Research (`tinygrad`) |
| **Unsloth / Axolotl / TRL / GRPO** | **Native Day-0** *(vLLM Standby + FP8 GRPO)* | **Supported** *(containerized; MoE GRPO)* | `mlx-tune` / `mlx-guided-grpo` *(separate ecosystem)* | **Supported** *(nightly wheels + Triton flags)* | Partial / Forks required | Not supported |
| **FlashAttention-2 / 3 / 4** | FA-2 native; FA-4 backported | FA-2 (`ARCH=121`); FA-3 incompatible | Metal 4 FlashAttention v2.5 / MLX SDPA | AMD Triton / AOTriton / AITER *(tuning req.)* | PyTorch FlexAttention | Custom TT-NN / Tinygrad ops |
| **vLLM / SGLang / TRT-LLM** | **Tier-1 Production** | **Tier-1 (NGC Docker)** | None *(use `mlx-lm` / `vllm-mlx` / `llama.cpp`)* | **R9700: Good** / Halo: `amdsmi` patches | `vLLM-XPU` *(MXFP4 focus)* | `vllm-tt-plugin` *(phase-constrained)* |
| **ComfyUI / Image & Video Diffusion** | **Tier-1** *(SageAttention v2 + CUDA 13 NVFP4)* | **Good** *(ComfyUI PR #10953+)* | Draw Things / `mflux` / `qlip-mlx` *(M5 Metal 4)* | R9700: Image OK; Wan 2.2 ROCm 7.x hang · Halo: Slow | Usable (SYCL/OpenVINO) | Not supported |
| **Native FP8 / NVFP4 Workflows** | **Mature** *(requires `cu130` for NVFP4)* | **Good** *(avoid Marlin fallbacks)* | No HW FP8/FP4 *(INT8 Metal 4 / sw 4-bit)* | **R9700: Native FP8** / Halo: None | INT8 / sw MXFP4 | BFP8 (`tt-metal`) |
| **Cloud H100/B200 Portability** | **100%** | **~95%** *(watch `aarch64`/`sm_121`)* | **Low** *(MLX ↔ CUDA rewrite)* | **Medium** *(PyTorch portable; kernels differ)* | Low–Medium | Low |

### 10.1 Mandatory Day-1 Configuration Checklists & Sysadmin Burden Tiers

*(Single authoritative source for OS, kernel, and runtime workarounds across all platforms.)*

- **Apple Mac Studio (M3/M4/M5) — Sysadmin Burden: Low (30-min GUI/CLI Setup):**
  - Unlock >75% GPU wiring via `sudo sysctl iogpu.wired_limit_mb=122880` (128 GB) or `251904` (256 GB), retaining ≥8–16 GB headroom for macOS and KV-cache spikes.
  - For TB5 RDMA clustering, upgrade to macOS Tahoe 26.2+, run `rdma_ctl enable` in Recovery Mode, disable macOS `Thunderbolt Bridge` (`bridge0`) to prevent L2 broadcast storms, and use MLX `jaccl` / Exo. *(Precaution: M3 Ultra documented `errno 22 EINVAL` faults on the rear TB5 port adjacent to Ethernet; until Apple TN3205 confirms resolution across all M5 Ultra production runs, avoid that port first.)*
  - Offload always-on Whisper/Parakeet STT and lightweight RAG embeddings to CoreML ANE (<10 W, 0% GPU contention).
- **NVIDIA RTX 5090 / RTX PRO 6000 (`sm_120`) — Sysadmin Burden: Low–Medium (Standard Linux/CUDA):**
  - Use **PyTorch CUDA 13 (`cu130`)** for native NVFP4 diffusion/LLM speedups (CUDA 12.8 falls back slower than FP8).
  - In ComfyUI, raise `EXTRA_RESERVED_VRAM` in `comfy/model_management.py` to prevent 2nd-run Blackwell allocator stalls; pass `--kv-cache-dtype fp8` on 32 GB cards for 128K MoE context; pin VLM `mmproj` to GPU (`--mmdev`).
- **NVIDIA DGX Spark (GB10, `sm_121`) — Sysadmin Burden: Medium (Docker-Fluent User):**
  - Run training and vLLM inside NVIDIA `nvcr.io` CUDA 13 ARM64 containers (avoid bare-metal PyPI builds); compile FlashAttention-2 with `FLASH_ATTN_CUDA_ARCHS="121"`.
  - Flush Linux page cache before large runs (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`) to avoid phantom UMA OOMs; use ComfyUI **PR #10953+** to prevent `safetensors` memory duplication.
  - Explicitly map both 100G MAC rails on ConnectX-7 (and ensure MTU >1500 + updated firmware) to avoid 92 Gb/s single-rail or 13–26 Gb/s RoCE collapse.
- **AMD Radeon AI PRO R9700 (`gfx1201`) — Sysadmin Burden: Medium–High (ROCm Version Discipline):**
  - Run **ROCm 10.1–10.2+** and strictly match host ROCm runtime versions to PyTorch ROCm wheels (mismatched 7.14 host / 7.2 wheels trigger mid-backprop GPU resets). Verify `HSA_AMD_P2P` in kernel for multi-card builds.
  - Under ROCm 7.x, ComfyUI Wan 2.2 exhibited 2nd-run `CausalConv3d` 3D-VAE caching hangs (30–45 min stalls); clear VAE cache between generations if encountered on newer releases.
- **AMD Strix Halo / Gorgon Halo (`gfx1151`) — Sysadmin Burden: High (Linux Kernel & Driver Tuning):**
  - **Kernel & Memory:** Require Linux kernel **6.18+** with MES firmware `>= 0x86`; set BIOS UMA carveout to **512 MB** and unlock dynamic GTT via `ttm.pages_limit=27648000 ttm.page_pool_size=27648000` (108–112 GB usable).
  - **Stability & Compute Flags:** Add `options amdgpu cwsr_enable=0` in `/etc/modprobe.d/` to eliminate MES/CWSR training hangs; export `PYTORCH_TUNABLEOP_ENABLED=1` and `ROCBLAS_USE_HIPBLASLT=1` (`llama.cpp` PR #26046 replaced legacy `GGML_HIP_ROCWMMA_FATTN` with native MMA/AITER).
  - **Runtime Safeguards:** Lower micro-batch to `-ub 512` plus `--no-mmap -fa on` on 128K `gpt-oss-120b` to stop compute-ring watchdog resets; execute HF fine-tuning evaluations out-of-process at `save_steps` to avoid TTM SIGKILLs; avoid concurrent hardware video encoding alongside ROCm compute.
- **Intel Dual Arc Pro B60 (48 GB) — Sysadmin Burden: Medium–High:** Verify motherboard BIOS supports **PCIe ×8/×8 slot bifurcation** prior to purchase—without it, the second 24 GB GPU will not enumerate.

---

## 11. Multi-Node Clustering, Parallel Scaling & Compact AI Racks (2×–8× vs. 4U Servers)

Linking multiple compact systems in a rack does not automatically multiply throughput. Depending on interconnect latency and parallelism strategy, clustering can unlock 512 GB–2 TB frontier models with **1.6×–4.4× speedups**—or make inference **2× slower** while adding thousands in switch, rack, and power costs.

### 11.1 Parallelism Physics: The 4 Modes (and Where Adding Boxes Hurts)

| Parallelism Mode | What Crosses the Wire | Minimum Interconnect | Scaling Reality (2× → 4× → 8×) | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Data Parallelism (DP)** *(Independent replicas)* | HTTP/JSON requests only (KBs) | **1GbE / 10GbE** | **~95–100% linear** aggregate throughput | Multi-user serving, agent swarms, batch ComfyUI rendering, bulk RAG indexing (when model fits 1 node). |
| **Pipeline Parallelism (PP)** *(Layer-by-layer sharding)* | 1 hidden-state tensor per stage | **10GbE / USB4** | **0% `B=1` speedup** (often slightly slower); pools VRAM linearly | Fitting 405B–671B+ models on budget Ethernet clusters (e.g., 4× Strix Halo `llama.cpp` RPC). |
| **Tensor (TP) & Expert Parallelism (EP)** *(Intra-layer sharding)* | **2× `AllReduce` per layer** (64–190 syncs per single token) | **RDMA mandatory** (<10–50 µs: TB5 RDMA, 100/200G RoCEv2, PCIe 5.0 P2P) | **1.4–2.0× (2×)**, **2.5–3.7× (4×)** on large dense/heavy MoEs; **0.45–0.85× (slower)** on ≤32B models or TCP | Accelerating `B=1` decode on dense 30B–70B+ or sharding 235B–816B MoEs across RDMA. |
| **Disaggregated (P/D) / Async / Multi-Role** *(Specialized nodes)* | KV caches (Prefill/Decode, P/D) or LoRA/policy weights (GRPO) | **10GbE** (LoRA RLVR & Multi-Role) · **≥100G RDMA** (70B+ 32K P/D) | **2.57×–2.8× end-to-end speedup** (`AReaL` async GRPO & `EXO` P/D) | Eliminating synchronous idle bubbles and VRAM eviction thrash across mixed office racks. |

> [!WARNING]
> **Never Shard Small Models Across a Cluster:** On Apple TB5 RDMA, `Llama 3.1 8B Q8` drops from **70–95 tok/s (1×) → 44–55 (2× `TP=2`) → 30–40 (4× `TP=4`)**. On Intel Battlematrix, `gpt-oss-20b` drops **−53.6%** from **49.22 tok/s (1×) → 22.83 tok/s (8× `TP=8`)**. Over non-RDMA Ethernet/RPC, `Qwen3-235B 8-bit` drops from **20.4 (1×) → 17.2 (2×) → 15.2 (4×)**. If a model fits on 1 box, run it solo or use Data-Parallel replicas.

### 11.2 Verified Multi-Node Scaling Benchmarks (1× → 2× → 4× → 8×)

*Sysadmin Complexity Threshold: Direct-cabled 2-node DAC pairs and 2×–4× Apple TB5 meshes are manageable by a graduate lab; switched 200GbE RoCEv2 (PFC/WRED/ECN tuning) and out-of-tree Linux USB4 RDMA require a dedicated systems or network engineer.*

#### A. NVIDIA DGX Spark (200 Gb/s ConnectX-7 RoCEv2) & 2× DGX Station GB300 (800 Gb/s ConnectX-8)
- **Verified Multi-Spark Benchmarks (NVIDIA Oct 2026 8-Spark Blog, GPUwerk, Classmethod, `ai.rs`, arXiv:2608.07226):**
  - **`Llama 3.3 70B` (NVFP4, 32K in / 1K out, `B=1`):** 1× = **3.7 tok/s** (269 ms TPOT) → 2× `TP=2` = **7.5 tok/s (2.0×)** → 4× `TP=4` = **13.9 tok/s (3.7×)**.
  - **`Qwen3-32B` (AWQ, `B=1`, GPUwerk):** 1× = **11.47 tok/s** → 2× `TP=2` = **20.10 tok/s (1.75×)**.
  - **`Qwen3.8-27B` (NVFP4, NVIDIA Oct 2026 + `RoCEnante` FlashInfer):** 1× = **~12 tok/s** → 8× `TP=8` = **52.58 tok/s (4.43×)**.
  - **`DeepSeek-V4.1-Flash` (748B + 15B Engram = 763B):** 2× = **~35 tok/s** (`B=1`; ~60 @ `C=4`) → 4× = **~92 tok/s** (`B=1`) / **514 tok/s agg @ `C=16`** / **8,600 tok/s cold prefill**.
  - **`GLM-5.3` (753B, ~470 GB NVFP4, 8K ISL — NVIDIA Oct 2026):** Requires 8× Sparks (1 TB) → **31 tok/s (`B=1`)** / **67 tok/s agg (`C=8`)** / **1,600 tok/s prefill**.
  - **Multi-Spark Training:** 8× Spark `nanochat` (896.5M) pre-training achieved **7.79× speedup (97.4% scaling efficiency)** over 200GbE RoCEv2; 2× Spark DDP sustained **1,890 tok/s** across multi-day runs (`arXiv:2608.07226`); 2× Spark (256 GB) unlocks BF16 70B LoRA via FSDP2. *(Watch documented GB10 `TP=4` lockstep clock-gating latency spikes [63 → 94 ms] requiring full AC power drain, and checkpoint every 100–200 steps on non-ECC LPDDR5X.)*
- **2× NVIDIA DGX Station GB300 (504 GB HBM3e + 992 GB LPDDR5X = 1.5 TB Coherent — *StorageReview*, Oct 2026):** Dual-400G passive DACs achieved **784 Gb/s GPUDirect RDMA (98% line rate)**, **98 GB/s NCCL**, and **1.46 µs write latency**—eliminating Grace LPDDR5X spillover and lifting **`GLM-5.2` (433 GB NVFP4)** **11.0×** (139 → 1,525 tok/s @ `C=32`; 3,141 tok/s @ `C=256`) and **`GLM-5.3`** **26.7×** (188 → 5,018 tok/s).

#### B. Apple Mac Studio (2× / 4× Thunderbolt 5 RDMA, MLX `jaccl` & Exo)
- **Physical Port & 4-Node Ceiling (Apple TN3205, `ml-explore/mlx` #3162):** M4/M5 Max expose **3 usable rear TB5 ports** (4-node full-mesh ceiling = 6 cables); M3/M5 Ultra also expose front TB5 RDMA ports (5–6 total; Apple's Oct 2026 lab ran a 2-cable bonded 4× M5 Ultra full mesh = 12 cables). **No TB5 RDMA switches exist**, and macOS `AppleThunderboltRDMA` enforces a **hard 100 Memory Region (MR) cap per device**—exhausting MRs beyond 4-node full-mesh and forcing 5–8 nodes onto slower multi-hop `jaccl-ring` or 10GbE fallback.
- **Verified Multi-Mac Benchmarks (Apple ML Research Oct 15, 2026; Exo Labs; Jeff Geerling; `arXiv:2609.18066`):**
  - **`Muse Spark Open` (816B/42B MoE NVFP4, 4× M5 Ultra 512 GB):** 2× PP = **15.74 tok/s** (8.4 s TTFT) → 2× `TP=2` = **24.99 tok/s (1.59× vs. PP)** → 4× `TP=4` = **36.73 tok/s** (4.8 s TTFT). At **65,536-token context**, decode held **34.66 tok/s**, and 2-cable bonding cut 64K TTFT from 50.5 s → 40.6 s.
  - **`DeepSeek-V3.1` (671B 8-bit, 4× M3 Ultra 1.5 TB rack):** 2× `TP=2` = **27.8 tok/s** → 4× `TP=4` = **32.5 tok/s** (2.23× faster than `llama.cpp` RPC's 14.6 tok/s). **`Kimi-K2-Thinking` (1T 4-bit):** **20–30 tok/s** on 4× M3 Ultra.
  - **`Qwen3-235B-A22B` (8-bit, M3 Ultra):** 1× = **19.5 tok/s** → 2× `TP=2` = **26.2 (1.34×)** → 4× `TP=4` = **31.9 (1.64×)** *(sparse MoEs scale less than dense 70B's 1.53×–3.2× TP scaling)*.
  - **Multi-Mac Training (`arXiv:2609.18066`, Sep 2026):** 4× M3 Ultra fine-tuning `Qwen3-9B` @ 17,408 ctx reached **936 tok/s** (1.6× over stock JACCL via multi-trunk striping). Hard gaps vs. CUDA NCCL: no PyTorch FSDP2/ZeRO-3, no `Group.split()` (blocking 2D/3D hybrid parallelism), ~5 s Metal GPU timeout on blocking transfers, and JACCL protection-domain leaks on long-running daemons.

#### C. AMD Strix Halo (3 Interconnect Tiers), Multi-R9700 & Intel Arc Pro B60
- **AMD Strix Halo 128 GB — Three Interconnect Tiers:**
  1. **Tier A — Ethernet TCP (4× Framework Desktop = 512 GB, `llama.cpp` RPC):** Pools capacity only (`DeepSeek-R1 671B Q2_K` = **8.25 tok/s**, `pp512` 26.86 tok/s; Llama 3.3 70B ~7.0 tok/s; Llama 405B ~0.7 tok/s). 70–300 µs TCP latency breaks TP.
  2. **Tier B — Experimental Linux USB4 RDMA (`hellas-ai/thunderbolt-ibverbs` & `Donnerkeule`):** Out-of-tree kernel modules lift dual-cable links from stock TCP (~9–32 Gb/s, 110–194 µs) to **74–95 Gb/s bidirectional at 6.3–7.5 µs**, cutting 2-node Gemma 3 27B LoRA FSDP step time **10.8× (1,359 s → 126 s)** *(point-to-point experimental modules only)*.
  3. **Tier C — PCIe 4.0 ×4 100GbE RoCEv2 (`kyuz0` / `jreb.nl`, Intel E810 + patched `librccl.so`, ~5 µs):** Caps at ~50–55 Gb/s over Gen4 ×4, delivering **+62.6% to +83.5% batched vLLM `TP=2` scaling** (`gpt-oss-120b` MXFP4 weights / BF16 activations: **124.6 → 228.6 tok/s**; `Qwen3.5-122B` AWQ: **58.4 → 105.3 tok/s**; `Gemma 4 26B` BF16: **234.9 → 411.3 tok/s**).
- **Multi-GPU AMD Radeon AI PRO R9700 (PCIe 5.0 ×16):** **2× R9700** (*Puget Systems*): `Qwen3.6-27B` FP8 `TP=2` = **15.88 tok/s** (`B=1`) → **156.21 tok/s** (`C=8`, 9.8×), rising to **62.75** (`B=1`) / **320.23 tok/s** (`C=8`) with MTP. **4× R9700 DIY (\$10,700)** yields the lowest **\$/Effective TB/s (\$5,573)** of any multi-GPU rig, though `TP=4+` requires Triton/AITER tuning to curb PCIe AllReduce overhead.
- **Multi-GPU Intel Arc Pro B60 (4× = 96 GB / 8× = 192 GB — *StorageReview*, *NinaBot*):** Single-user `B=1` degrades across PCIe (`gpt-oss-20b`: **49.22 → 22.83 tok/s** on 8×; 120B plateaus at **16.28 tok/s** on both 4× and 8×), whereas multi-user concurrency excels: **8× B60 hits 511.99 tok/s @ `B=16`** (`gpt-oss-20b`), and **4× B60 hits 685 tok/s @ `C=64`** (`Qwen3.8-27B`) at just **211 W** across all 4 GPUs under 12-user load.

### 11.3 Parallel Scaling Beyond Text LLMs (Diffusion Farms, Async GRPO & Heterogeneous Racks)

1. **Distributed Image & Video Diffusion (FLUX.2, Wan 2.2, LTX-2.5):** Batch rendering (`ComfyUI-Distributed` / Ray DP) scales **95–100% linearly over 1GbE/10GbE**. Single-video latency (`xDiT` USP / DeepSpeed-Ulysses / `PipeFusion`) scales 1.8–1.9× (2 GPUs) and 3.2–3.5× (4 GPUs) on NVLink, but 10GbE stalls Ulysses `All-to-All` exchanges; over PCIe 5.0 or 200G RoCEv2, use `cfg_parallel=2` + `PipeFusion` (~1.4–1.8× est.; exact multi-Spark/Mac Wan 2.2 timings remain unverified).
2. **Async Split-Node GRPO / RLVR (`AReaL`, `verl` V1, `OpenRLHF`, `SkyRL`, `TRL vllm-serve`):** Separating Rollout Nodes (vLLM/SGLang) from Trainer Nodes (FSDP/LoRA) removes the 70–90% synchronous idle bubble for a verified **2.57×–2.77× end-to-end RL speedup** (*AReaL*). Because LoRA policy updates weigh only 50–200 MB, syncing weights takes **<0.2 s over 10GbE** (and a full 14B BF16 sync takes 1.3–2.5 s over 100G–200G RoCEv2).
3. **Disaggregated Prefill + Decode (`EXO 1.0`, `NVIDIA NIXL`, `Mooncake`):** *Exo Labs* paired DGX Spark (prefill) + Mac Studio M3 Ultra (decode) on Llama 3.1 8B (8K prompt), cutting latency **2.8×** (Mac 6.42 s, Spark 4.34 s → **Hybrid 2.32 s**). However, **KV-cache transfer limits 10GbE to small models**: an 8B 8K prompt transfers ~1.1 GB (~0.9 s on 10GbE), whereas a **70B 32K FP16 prompt transfers ~10.7 GB**—stalling **9.8 s on 10GbE** and mandating ≥100G–200G RDMA (<0.5–0.9 s).
4. **Dedicated-Role Heterogeneous Office Rack (10GbE Only — Zero RDMA Tuning):**

```mermaid
flowchart LR
    SW["10GbE Switch: MikroTik CRS309 ($270) | 120V/15A Circuit (~1,210 W Peak)"]
    N1["Node 1: Dell T2 + PRO 6000 ($15,000) | 96 GB ECC: Training, GRPO, Diffusion"]
    N2["Node 2: Mac Studio M5 Max ($5,399) | 128 GB: 24/7 Coding LLM, ANE Audio"]
    N3["Node 3: Strix Halo ($3,449) | 128 GB: RAG Vector DB, Agent Sandboxes"]

    SW <--> N1
    SW <--> N2
    SW <--> N3
```

*Itemized All-In Cost: \$15,000 + \$5,399 + \$3,449 + \$270 (CRS309) + \$230 (10GbE DACs/SFP+ optics/shelf) = **\$24,348** (352 GB total across 3 independent engines; upgrading Node 2 to a 64-core M5 Ultra 256 GB adds +\$4,100 = \$28,448, or +\$5,400 = \$29,748 for 80-core). Runs on one 120V/15A circuit with zero RDMA switch administration.*

### 11.4 Networking & Rack Infrastructure BOM Reality (2026 Verified Street Pricing)

- **2× DGX Spark:** 1× passive 200G DAC (`Amphenol NJAAKK-N911` / `Luxshare`, \$80–\$150) + 1.33U dual tray (\$150–\$260) = **~\$320** (\$0 switch).
- **4×–8× DGX Spark:** A 4-node switchless closed ring uses 4× DACs (~\$450; 23.8–24.0 GB/s @ 48 µs vs. 24.1 GB/s @ 59 µs switched) but breaks if any node reboots. A switched rack using **MikroTik CRS804-4DDQ-hRM** (4× 400G → 8× 200G via breakout DACs, \$1,075–\$1,295) + breakouts (\$150–\$180 ea) + trays + rack/PDU/UPS adds **~\$2,800 (4×)** or **~\$4,500 (8×)** *(note: shallow Marvell Prestera buffers require manual RouterOS v7.17+/v7.23 PFC/WRED/ECN + `rs-fec` lock)*. Deep-buffer enterprise alternative: refurb **NVIDIA Spectrum SN3700 (32× 200G)** at \$3,500–\$8,000+ (or 100G refurb **SN2700** at \$1,200–\$2,800).
- **2× / 4× Apple Mac Studio TB5 Mesh:** 2× bonded = 2 TB5 cables (\$46–\$138) + 1× **Sonnet RackMac Studio** 3U dual tray (\$450–\$574) ≈ **\$550** (\$0 switch). 4× full mesh = 6–12 cables + 2× RackMac trays + compact rack/PDU ≈ **\$2,514**.
- **4× AMD Strix Halo 100GbE RoCEv2 Add-On:** 4× Intel E810-CQDA2 (\$380–\$520 ea) + risers/fans/DACs + **MikroTik CRS504-4XQ-IN** (\$710–\$800) + rack/PDU ≈ **\$4,000**.
- **4× RTX PRO 6000 600 W 4U Facilities Tax:** Deep 28"+ rack + 240V/30A PDU + 3000VA UPS + electrician 240V drop + 1-ton (12,000 BTU/hr) mini-split AC (\$2,950–\$6,200 installed) = **\$9,500–\$18,500** (averaged as \$13,500 inside Table 11.7's \$138,500 turnkey total).

### 11.5 Shared Storage, Model-Weight Caching & Cold-Load Bottlenecks

Rotating 200–500 GB open checkpoints (`DeepSeek-V4.1-Flash` = 501 GB, `GLM-5.3` = 470 GB, `Qwen3.5-397B` = 214 GB) quickly fills local boot drives—especially on **DGX Spark's single M.2 2242 slot**, where duplicating 400 GB across 8 nodes wastes 3.2 TB. For 4×–8× racks, *StorageReview* validated a shared NVMe NAS using **dual-200GbE / 400GbE NAS uplinks** serving 100GbE NFS-over-RDMA client rails at **26.7 GB/s (24.9 GiB/s) aggregate** across 8 Sparks. For Mac Studios, an external **\$450 DIY 4 TB TB5 NVMe** (Section 4.2) avoids Apple's \$3,800+ internal SSD markup.

| Storage Tier (Measured Real-World Seq. Read) | Real BW | Cold Load: 60 GB (`gpt-oss-120b`) | Cold Load: 200 GB (`Qwen3.5-397B`) | Cold Load: 400 GB (`DeepSeek-V3.2`) | Cold Load: 500 GB (`DeepSeek-V4.1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1GbE Home NAS** *(TCP/SMB — unusable for racks)* | 0.115 GB/s | 8.7 min | 29.0 min | **58.0 min** | **72.5 min** |
| **10GbE Managed NAS** *(NFS/SMB — OK w/ local cache)* | 1.10 GB/s | 54.5 s | 3.0 min | 6.1 min | 7.6 min |
| **DGX Spark Local M.2 2242** *(PCIe Gen4 ×4, 1-drive seq.)*\* | 4.90 GB/s | **12.2 s** | 40.8 s | 81.6 s\* | 1.7 min\* |
| **Mac Studio External TB5 NVMe** *(\$450 DIY 4 TB)* | 6.20 GB/s | **9.7 s** | 32.3 s | 64.5 s | 80.6 s |
| **Local Gen5 NVMe / Apple Internal Multi-Channel NAND** | 11.0 GB/s | **5.5 s** | **18.2 s** | **36.4 s** | **45.5 s** |
| **Dual-200GbE/400GbE NFS-over-RDMA NAS** *(100G client / 8-Spark agg.)* | 10.5 / 26.7 GB/s | **5.7 s** / 2.2 s | 19.0 s / 7.5 s | **38.1 s** / **15.0 s** | **47.6 s** / **18.7 s** |

*\*Single-drive sequential baseline; on 4×–8× sharded clusters with local checkpoint shards, parallel reads load 4×–8× faster.*

### 11.6 Electrical Breaker Walls (NEC 80% Continuous Rule) & Thermal Limits

*A typical 150–200 sq ft office AC register removes only **~2,000–3,500 BTU/hr** net heat (`1 W = 3.412 BTU/hr`). Above ~1,500–2,000 W continuous, an unventilated office requires dedicated exhaust or a mini-split.*

| Electrical Circuit Standard | Safe Continuous Limit | Spark (155 W) | Strix Halo (160 W) | M5 Ultra (385 W) | 2× Max-Q (950 W) | 4× Max-Q (1.72 kW) | 4× 600 W (3.20 kW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **US 120V / 15A** *(Std Office)* | **1,440 W** | **8×** | **8×** | **3×** *(4× = 1,540 W over)* | **1×** | **0×** *(trips NEC)* | **0×** |
| **US 120V / 20A** *(Dedicated)* | **1,920 W** | **11×** | **11×** | **4×** *(clean fit)* | **1–2×** | **1×** *(clean fit)* | **0×** |
| **EU/UK 230V / 13A–16A** | **2,300–2,760 W** | **14×** | **14×** | **6×** | **2×** | **1×** | **0×** *(CEE 16A req.)* |
| **US 240V / 30A** *(NEMA L6-30)* | **5,760 W** | **32×+** | **32×+** | **14×** | **5–6×** | **3×** | **1×** *(+ 1-ton AC)* |

### 11.7 All-In Cluster & 4U Server ROI Scorecard

*Includes Hardware + Switch/NIC/Cables/Rack/Facilities BOM, realistic effective TP bandwidth, and 3-year US (`$0.182/kWh`) electricity at 40% active / 60% idle strictly summed from Section 3 single-node power plus switch draw (multiply US power by **1.65×** for EU `$0.300/kWh`).*

| Multi-Node Rack or 4U Server Configuration | All-In CapEx (HW + BOM) | Total Mem (\$/GB) | Effective Pooled BW (\$/Eff. TB/s) | Peak W & Circuit | 3-Yr US Power | 3-Yr US Gross TCO (\$/hr) | Cloud Break-Even (vs. Matched Cloud Tier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **2× DGX Spark 128 GB** *(FE, Direct 200G DAC)* | **\$14,220** *(OEM ~\$11.3k)* | 256 GB (\$55.5) | 464 GB/s (\$30,647) | 310 W · 15A | \$605 | **\$14,825** (\$1.41) | ~1,401 hrs vs. 2× H200 (\$10.58/hr) |
| **4× DGX Spark 128 GB** *(FE, CRS804 200G)* | **\$30,600** *(OEM ~\$24.8k)* | 512 GB (\$59.8) | 852 GB/s (\$35,915) | 680 W · 15A | \$1,496 | **\$32,096** (\$3.05) | **1,605 hrs** (1.5 hrs/day) vs. 4× H200 (\$20/hr) |
| **8× DGX Spark 128 GB** *(FE, CRS804 200G)* | **\$60,100** | **1,024 GB** (\$58.7) | 1,420 GB/s (\$42,324) | 1,300 W · 15A | \$2,705 | **\$62,805** (\$5.97) | **1,570 hrs** (1.4 hrs/day) vs. 8× H200 (\$40/hr) |
| **2× M5 Ultra 256 GB (64c, TB5 RDMA)** | **\$19,548** *(80c EDU: \$22,148)* | 512 GB (**\$38.2**) | **1,965 GB/s** (**\$9,948**) | 770 W · 15A | \$1,171 | **\$20,719** (\$1.97) | **1,036 hrs** (0.9 hr/day) vs. 4× H200 (\$20/hr) |
| **4× M5 Ultra 256 GB (64c, TB5 Mesh)** | **\$40,510** *(Zero switch)* | **1,024 GB** (\$39.6) | **3,684 GB/s** (**\$10,996**) | 1,540 W · 20A | \$2,342 | **\$42,852** (\$4.08) | **1,071 hrs** (1.0 hr/day) vs. 8× H200 (\$40/hr) |
| **4× M5 Ultra 512 GB (80c, TB5 Mesh)** | **\$91,710** *(Zero switch)* | **2,048 GB** (\$44.8) | **3,684 GB/s** (\$24,894) | 1,540 W · 20A | \$2,380 | **\$94,090** (\$8.95) | **1,176 hrs** (1.1 hrs/day) vs. 16× H200 (\$80/hr) |
| **4× AMD Strix Halo 128 GB** *(E810 RoCE)* | **\$17,796** | 512 GB (**\$34.8**) | ~600 GB/s est. (\$29,660) | 720 W · 15A | \$1,607 | **\$19,403** (\$1.85) | **970 hrs** (0.9 hr/day) vs. 4× H200 (\$20/hr) |
| **4× AMD R9700 4U DIY** *(128 GB ECC)* | **\$10,700** | 128 GB (\$83.6) | **1,920 GB/s** (**\$5,573** *1st*) | 1,450 W · 20A | \$2,650 | **\$13,350** (\$1.27) | **2,481 hrs** vs. 2× RunPod PRO 6000 (\$5.38/hr) |
| **6× AMD R9700 TinyBox Red Flash** *(192 GB)* | **\$23,500** *(w/ PDUs/freight)* | 192 GB (\$122.4) | 2,688 GB/s (\$8,743) | 1,750 W · 2× 15A | \$3,444 | **\$26,944** (\$2.56) | **5,008 hrs** vs. 2× RunPod PRO 6000 (\$5.38/hr) |
| **8× Intel Arc Pro B60 4U DIY** *(192 GB)* | **\$16,500** | 192 GB (\$85.9) | 1,642 GB/s (\$10,049) | 1,950 W · **240V** *(or PL)* | \$3,549 | **\$20,049** (\$1.91) | **3,727 hrs** vs. 2× RunPod PRO 6000 (\$5.38/hr) |
| **2× RTX PRO 6000 Max-Q 300 W DIY** *(192 GB)*\*\* | **\$43,500** *(SI ~\$52k)* | 192 GB (\$226.6) | **2,867 GB/s** (\$15,173) | 950 W · **15A** | \$2,009 | **\$45,509** (\$4.33) | **8,459 hrs** vs. 2× RunPod PRO 6000; **3,307 hrs** vs. 2× AWS H100 |
| **4× RTX PRO 6000 Max-Q 300 W 4U DIY** *(384 GB)*\*\* | **\$85,500** *(SI ~\$118k)* | 384 GB (\$222.7) | **4,659 GB/s** (\$18,352) | 1,720 W · **20A** | \$3,845 | **\$89,345** (\$8.50) | **8,303 hrs** vs. 4× RunPod PRO 6000; **5,893 hrs** vs. 4× Lambda H100; **3,247 hrs** vs. 4× AWS H100 |
| **4× RTX PRO 6000 600 W 4U Turnkey** *(384 GB)*\*\* | **\$138,500** *(incl. \$13.5k fac.)* | 384 GB (\$360.7) | **4,659 GB/s** (\$29,727) | **3,200 W** · 240V+AC† | \$6,141† | **\$144,641** (\$13.76) | **13,442 hrs** vs. 4× RunPod PRO 6000; **5,256 hrs** vs. 4× AWS H100 (\$27.52/hr) |
| **2× NVIDIA DGX Station GB300** *(1.5 TB / 504 GB HBM)* | **\$195,000** | **1,496 GB** (\$130.3) | **12,780 GB/s** (\$15,258) | **3,200 W** · 2× 20A† | \$6,600† | **\$201,600** (\$19.18) | **6,720 hrs** vs. 4× Neocloud B200 (\$30/hr); **3,539 hrs** vs. 4× AWS B200 (\$56.96/hr) |
| **Hybrid 3-Node Dedicated-Role Rack** *(10GbE)* | **\$24,348** | 352 GB (\$69.2) | 2,662 GB/s\* *(unpooled)* | **1,210 W** · **15A** | \$2,268 | **\$26,616** (\$2.53) | **3,335 hrs** (3.0 hrs/day) vs. mixed cloud (\$7.98/hr) |

*\*Hybrid 3-Node sums independent per-role engines (1,792 + 614 + 256 GB/s) running separate workloads—not pooled TP bandwidth—so it is excluded from the pooled chart below.*  
*\*\*Pricing Reconciliation (1× vs. 2×–4× RTX PRO 6000): Single-GPU systems in Sections 3 & 8 (~\$14.5k–\$15k) use the single-GPU Dell Pro Max Tower T2 OEM bundle loophole. Multi-GPU 2× (\$43.5k) and 4× (\$85.5k) DIY builds must purchase bare cards at \$16k–\$19k retail plus EPYC/Threadripper PRO PCIe 5.0 hosts.*  
*†Cooling Electricity Exclusion: 3,200 W systems (10,918 BTU/hr) require dedicated AC; add ~30% cooling electricity (+\$1,840–\$1,980 US / +\$3,040–\$3,260 EU over 3 yrs) when not hosted in an existing campus datacenter.*

```mermaid
xychart-beta
    title "Pooled Multi-Node & 4U Cluster Cost per Effective TB/s ($K — Lower Is Better)"
    x-axis ["4x R9700", "TinyBox", "2x M5U", "4x M5U", "2x GB300", "4x Max-Q", "4x Halo*", "4x Spark"]
    y-axis "All-In $K per Effective TB/s (Lower = Better)" 0 --> 40
    bar [5.6, 8.7, 9.9, 11.0, 15.3, 18.4, 29.7, 35.9]
```

### 11.8 Architectural Crossover Rules (Compact Rack vs. Single 4U Server)

1. **512 GB–2 TB Frontier MoE Inference:** Compact TB5/RoCE racks beat 4U GPU servers on acquisition cost, acoustics, and circuit draw—delivering 2.6×–5.3× more memory at half the CapEx of a 4× Max-Q 4U server with ~1,000-hr cloud payback.
2. **≤384 GB Compute-Heavy CUDA Training, Async GRPO & Video Diffusion:** A single 2× or 4× RTX PRO 6000 Max-Q (300 W) workstation outperforms any rack of compact boxes (4.66 TB/s effective pooled BW, 96% LoRA DDP scaling) while staying on one 120V/20A circuit (1,720 W) and avoiding 240V/30A + mini-split renovations.
3. **512 GB–1 TB Native CUDA/NGC on a Single 120V/15A Office Plug:** 4×–8× DGX Spark is the only architecture placing 512 GB–1 TB of native CUDA/FSDP2/FP4 compute under 1,440 W (680–1,300 W), trading 2.5×–3.8× higher cost per effective TB/s than an M5 Ultra TB5 mesh.
4. **Mixed Workloads (Training + 24/7 Inference + Diffusion + RAG):** Skip homogeneous TP sharding and deploy dedicated role-separated nodes over 10GbE to eliminate VRAM eviction thrash and RDMA switch maintenance.

---

## 12. Actionable Buying Playbooks (Single-Box & Multi-Node Racks)

*Purchasing on university grant or PO funds? Skip DIY/used consumer builds below and follow **Section 13's PO-Ready Academic Guide**—U.S. federal grant F&A overhead and per-unit capitalization rules invert several consumer recommendations.*

### 12.1 Budget-Tier Hardware Matrix

| Budget Tier | Primary Inference / Frontier MoE Pick | Primary Training / GRPO / Media Pick | Specialized / Alternative Pick |
| :--- | :--- | :--- | :--- |
| **\$2,900–\$4,200** *(Entry Single-Box)* | **AMD Strix Halo 395 128 GB** (Framework \$3,449 / Bosgame ~\$2,999): lowest \$/GB, x86 Linux/Windows, NPU audio/RAG offload. | **Used Dual RTX 3090 + NVLink (~\$2,900)** for lowest-cost CUDA, or **2× AMD R9700 (64 GB, ~\$4,100)** for new warranty + ECC + FP8 + Qwen3.5-27B BF16 fit. | **Mac mini M5 Pro 64 GB (\$2,849)** for silent sub-1 L desktop ≤32B models. |
| **\$5,000–\$7,000** *(Pro Single-Box)* | **Apple Mac Studio M5 Max 128 GB (\$5,399)**: 2.25× DGX Spark's bandwidth, silent, ANE Parakeet STT, Metal 4 diffusion. | **OEM DGX Spark 128 GB** (HP ZGX Nano / Acer GN100 for 10–13°C cooler thermals; Lenovo PGX 1 TB ~\$5,500) for CUDA/NGC parity & overnight QLoRA. *(Skip \$4,999 64 GB tier.)* | **NVIDIA Jetson AGX Thor (\$5,499)** for robotics VLA (25 Hz NVFP4) & edge VLM. |
| **\$10,000–\$16,000** *(Heavyweight Single / Budget 4U)* | **Apple Mac Studio M5 Ultra 256 GB (\$9,499 64c / \$10,799 80c)**: faster, quieter, and \$3,100 below 2× FE Sparks. | **Dell Pro Max Tower T2 + RTX PRO 6000 600 W (~\$14,997)**: best single-GPU training, GRPO, Qwen3.5-35B BF16 LoRA & Wan 2.2/FLUX.2 media (≤96 GB). *(Pick OEM Max-Q 300 W for EU power savings.)* | **4× AMD R9700 4U DIY (\$10,700)** for lowest \$/TB/s; **8× Intel B60 4U (\$16,500)** for budget high-concurrency serving; **QuietBox 2 (\$9,999)** for RISC-V/compiler labs. |
| **\$18,000–\$45,000** *(Compact Office Rack)* | **2× or 4× Mac Studio M5 Ultra 256 GB TB5 Mesh (\$19,548 / \$40,510)**: 512 GB–1 TB silent frontier MoE, zero switch. | **Hybrid 3-Node Dedicated-Role Rack (\$24,348, 10GbE, 15A)**: Dell T2 PRO 6000 + M5 Max + Strix Halo—zero RDMA tuning. | **4× DGX Spark + CRS804 (\$30,600 FE / ~\$24.8k OEM)** for 512 GB CUDA on 15A; **4× Strix Halo RoCE (\$17,796)** for budget 512 GB x86. |
| **\$85,000–\$200,000** *(Heavy Lab / Enterprise)* | **4× Mac Studio M5 Ultra 512 GB TB5 Mesh (\$91,710)** for quiet 2 TB frontier inference on 1× 20A plug. | **4× RTX PRO 6000 Max-Q 300 W 4U (\$85,500 DIY / ~\$118k SI)** on 1× 20A circuit *(avoid 4× 600 W unless 240V/30A + cooling already exists)*. | **2× NVIDIA DGX Station GB300 (\$195,000)** on 2× 20A for 1.5 TB coherent / 504 GB HBM3e turnkey enterprise speed. |

### 12.2 The Hybrid Local + Cloud Strategy (Commercial / Personal Budgets)

For commercial or discretionary buyers training **<2 hours/day**, avoid overbuying a single compromised \$15k–\$22k machine: buy a quiet, low-idle **128–256 GB unified-memory daily box** (Strix Halo \$3.5k, M5 Max \$5.4k, or M5 Ultra 256 GB \$10.8k) for 24/7 private inference, coding, audio, and data curation, and rent burst cloud GPUs for heavy sweeps. At late-2026 neocloud rates, **\$2,500/year** funds ~2.5 hrs/day on RunPod RTX PRO 6000 (\$2.69/hr) or ~0.8 hr/day on B200 (\$8.00/hr). *(University grant PIs: see Section 13.3—federal F&A taxation reverses this math in favor of F&A-exempt ≥\$10k local hardware plus free NAIRR/ACCESS/EuroHPC burst allocations.)*

---

## 13. University & Academic Lab Buying Guide

University hardware procurement operates under different constraints than startups or personal homelabs: **multi-student isolation, federal grant indirect-cost (F&A) capitalization rules, approved-vendor PO mandates, paper-to-HPC reproducibility, and IRB/HIPAA/FERPA data governance** routinely override consumer benchmarks.

### 13.1 Academic Readiness Matrix (University-Specific Lenses Only)

*(For general training/inference/media scores, see Section 1.2.)*

| Platform / Configuration | Multi-Student Isolation (MIG / Slurm) | Paper / HPC Reproducibility | Uni PO & 3–5 Yr Warranty | OMB \$10k F&A Status (US Federal) | Office Quiet & 15A Fit | Best Academic Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dell T2 + RTX PRO 6000 (600 W, ~\$15k)** | **★★★★★** *(4× MIG)* | **★★★★★** *(x86 CUDA)* | **★★★★★** *(Dell EDU)* | **Exempt** *(>\$10k)* | ★★★☆☆ | #1 ML/NLP/CV/Robotics research lab anchor |
| **4× RTX PRO 6000 Max-Q 4U (\$85.5k–\$118k)** | **★★★★★** *(16× MIG)* | **★★★★★** *(x86 CUDA)* | **★★★★★** *(SI turnkey)* | **Exempt** *(>\$10k)* | ★☆☆☆☆ *(20A + loud)* | Departmental NSF MRI grant training & class server |
| **NVIDIA DGX Spark 128 GB OEM (\$5.5k–\$7k)** | ★★★☆☆ *(1 node/student)* | ★★★★☆ *(ARM64 NGC)* | **★★★★★** *(HP/Dell)* | **Taxed** *(<\$10k)* | **★★★★★** | Distributed-systems courses & 2–4× CUDA mini-lab |
| **Apple Mac Studio M5 Max 128 GB (\$5.4k)** | ★☆☆☆☆ *(1-user OS)* | ★★☆☆☆ *(MLX rewrite)* | **★★★★★** *(Apple EDU)* | **Taxed** *(<\$10k)* | **★★★★★** | PI personal desktop, ANE audio, startup-fund box |
| **Apple Mac Studio M5 Ultra 256 GB 80c (\$10.8k)** | ★☆☆☆☆ *(API only)* | ★★☆☆☆ *(MLX rewrite)* | **★★★★★** *(Apple EDU)* | **Exempt** *(>\$10k)* | **★★★★★** | Clinical/Humanities PI box & 235B+ eval/interp |
| **2× / 4× M5 Ultra 256 GB 80c TB5 (\$22.1k / \$45.7k)** | ★★☆☆☆ *(DP/API)* | ★★☆☆☆ *(MLX rewrite)* | **★★★★★** *(Apple EDU)* | **Exempt** *(80c >\$10k/unit)* | ★★★★☆ *(4×: 20A)* | 512 GB–1 TB private frontier-model research |
| **AMD Strix Halo 128 GB (HP Z2 / Framework)** | ★★★☆☆ *(Linux)* | ★★★☆☆ *(ROCm)* | ★★★☆☆ *(HP Z2 best)* | **Taxed** *(<\$10k)* | **★★★★★** *(Framework)* | Startup-fund student boxes, RAG/NPU edge labs |
| **2× / 4× AMD R9700 Tower (\$4.1k / \$10.7k)** | ★★★★☆ *(Slurm)* | ★★★★☆ *(Frontier/LUMI)* | ★★★★☆ *(Puget/SI)* | **Exempt** *(4× single box)* | ★★☆☆☆ *(loud)* | Open ROCm lab & MI300X/Frontier HPC feeder |
| **NVIDIA Jetson AGX Thor (\$5.5k)** | ★★☆☆☆ | ★★★★☆ *(Isaac/GR00T)* | **★★★★★** | **Taxed** *(<\$10k)* | ★★★★☆ | Robotics, autonomous vehicles & embodied-AI courses |
| **4× / 8× Intel Arc Pro B60 4U (\$6k–\$16.5k)** | ★★★★☆ *(SR-IOV)* | ★★☆☆☆ *(XPU)* | ★★★☆☆ *(SI req.)* | **Exempt** *(if >\$10k box)* | ★★☆☆☆ *(8×: 240V)* | Budget 30–100 student classroom API (`vLLM-XPU`) |
| **Tenstorrent QuietBox 2 (\$9,999)** | ★★★☆☆ | ★☆☆☆☆ *(TT-NN)* | ★★★☆☆ | **Taxed** *(unless HW >\$10k)* | ★★☆☆☆ *(1,400 W)* | Compilers, RISC-V & computer-architecture labs |
| **Used Dual RTX 3090 + NVLink (~\$2.9k)** | ★★★☆☆ | ★★★★☆ | ★☆☆☆☆ *(PO blocked)* | **N/A** *(unapprovable)* | ★★☆☆☆ | Personal / discretionary unfunded budget only |

### 13.2 Multi-Student & Classroom Sharing (macOS vs. MIG / Slurm)

- **The Single-User macOS Multi-Tenant Trap:** Apple Mac Studio lacks hardware GPU partitioning (no MIG) and headless Slurm GPU scheduling; a single student's runaway MLX/PyTorch job can OOM-freeze the entire system. Use Mac Studio either as a **PI's personal machine** or locked down as a **managed classroom HTTP API** (`vllm-mlx` / `oMLX` behind `OpenWebUI` or `LiteLLM` with per-student rate limits)—never give 5–6 PhD students concurrent raw SSH training shells on one Mac.
- **Hardware-Isolated Multi-Tenant Sharing (MIG & Physical Node Isolation):**
  - **RTX PRO 6000 Blackwell (96 GB):** Supports **up to 4× hardware-isolated MIG instances** (4× 24 GB or 2× 48 GB) managed via `nvidia-smi mig` + JupyterHub/Slurm (and **16× 24 GB slices** on a 4× Max-Q 4U server).
  - **Four Hard NVIDIA MIG Constraints to Plan Around:** (1) Enabling MIG disables physical display output on that GPU (run headless or via CPU iGPU); (2) resizing slices (e.g., 4× 24 GB → 1× 96 GB for a deadline run) requires draining and killing all active student jobs; (3) cross-MIG P2P/NCCL multi-GPU DDP is unsupported; (4) each 24 GB slice quarters memory bandwidth/compute and cannot run 56 GB Qwen3.5-27B BF16 LoRA or 61 GB `gpt-oss-120b`.
  - **DGX Station GB300** provides 7× MIG + native Slurm/LDAP; buying **2×–4× compact Linux nodes** (DGX Spark or HP Z2 Mini G1a) physically isolates students one node apiece while allowing pooling for deadline jobs.

### 13.3 U.S. Federal Grant Accounting (OMB 2 CFR 200.313 F&A) & Procurement Reality

> [!IMPORTANT]
> **OMB 2 CFR 200.313 (\$5,000 → \$10,000) Capital-Equipment Threshold (U.S. Federal Grants):** Under updated U.S. Federal Uniform Guidance (effective Oct 2024, rolled across R1 campuses through 2025–2026), capital equipment is defined as `≥ the lesser of the university's internal capitalization threshold or $10,000` **per independently functional unit**. Capital equipment is **exempt from MTDC Indirect Costs (F&A, typically 50–60% at R1 universities)**, whereas sub-threshold computers, extended warranties/service contracts, and **all commercial cloud GPU rentals** incur full F&A. *(EU/UK/Canadian PIs operate under national research-council rules such as Horizon Europe/UKRI/NSERC rather than OMB MTDC. Always verify your institution's active \$5k vs. \$10k policy and NIH NOT-OD-25-059 with Sponsored Projects.)*

#### Grant Budget Impact at a Typical 55% U.S. R1 MTDC F&A Rate

| Purchase Option | Vendor Sticker | Total Grant Cost *(\$5k Cap)* | Total Grant Cost *(\$10k Cap)* | Academic Procurement & Compliance Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **AMD Strix Halo 128 GB** *(Framework)* | \$3,449 | \$5,346 *(+55% F&A)* | \$5,346 *(+55% F&A)* | Taxed under both caps; purchase on startup/unrestricted funds. |
| **Apple Mac Studio M5 Max 128 GB** | \$5,399 | **\$5,399** *(Exempt)* | \$8,368 *(+55% F&A)* | Costs +\$2,969 more in grant budget once campus moves to \$10k cap. |
| **NVIDIA DGX Spark 128 GB FE** | \$6,950 | **\$6,950** *(Exempt)* | **\$10,772** *(+55% F&A)* | Under a \$10k cap, one \$6,950 Spark consumes the exact same grant dollars as a \$10,799 M5 Ultra 256 GB. |
| **Tenstorrent QuietBox 2 (128 GB)** | \$9,999 | **\$9,999** *(Exempt)* | **\$15,498** *(+55% F&A)* | **Misses \$10k by \$1.** Extended warranties do *not* capitalize; cross \$10k only via an integrated *hardware* option (e.g., extra NVMe/RAM) or capitalizable freight if permitted by Sponsored Projects. |
| **Apple Mac Studio M5 Ultra 256 GB (80c)** | \$10,799 | **\$10,799** *(Exempt)* | **\$10,799** *(Exempt)* | Clears \$10k per unit cleanly; zero F&A under either threshold. |
| **Dell Pro Max Tower T2 + RTX PRO 6000** | \$14,997 | **\$14,997** *(Exempt)* | **\$14,997** *(Exempt)* | Cheaper in grant dollars than \$10,000 of cloud GPU spend (\$15,500). |
| **2× M5 Ultra 256 GB (64c @ \$9,499/unit)** | \$18,998 | **\$18,998** *(Exempt)* | **\$29,447** *(Per-unit trap)* | **Audit hazard:** Independently functional computers are evaluated *per unit*; Sponsored Projects routinely rejects TB5 cables as "fabricated equipment," hitting both units with +55% F&A. |
| **2× M5 Ultra 256 GB (80c @ \$10,799/unit)** | \$21,598 | **\$21,598** *(Exempt)* | **\$21,598** *(Exempt)* | **Safe grant upgrade:** Each unit clears \$10k independently—saving **\$7,849** in grant funds vs. F&A-taxed 64c units while adding +25% GPU cores. |
| **Section 12 Hybrid: M5 Max + \$7.5k Cloud** | \$12,899 | \$17,024 *(Cloud taxed)* | **\$19,993** *(Both taxed)* | **Grant inversion:** On U.S. grants (\$10k cap), sub-\$10k local + commercial cloud costs **~\$5,000 more** than an F&A-exempt \$14,997 Dell T2 PRO 6000. Pair a ≥\$10k local anchor with **free NAIRR/ACCESS/EuroHPC** burst instead. |
| **3-Yr Commercial Cloud Spend (\$10,000)** | \$10,000 | \$15,500 *(+55% F&A)* | \$15,500 *(+55% F&A)* | Incurs full F&A, expires at grant end, and faces P-card recurring-billing friction. |

- **PO-Friendly Higher-Ed Vendors:** Dell Higher-Ed (Dell Pro Max Tower T2 RTX PRO 6000 & Dell GB10), HP / Lenovo Higher-Ed (HP ZGX Nano, HP Z2 Mini G1a, Lenovo ThinkStation PGX), Apple Education (~\$100–\$200+ EDU discount + institutional AppleCare+), Puget Systems / Exxact / Lambda (turnkey EDU quotes & 3–5 yr support), and PNY Higher Education Kits.
- **Procurement Blockers on Grants:** Used eBay GPUs (Dual RTX 3090), surplus refurb switches (eBay SN2700/E810), and bank-wire-only vendors (TinyBox) routinely fail vendor onboarding, tax-exempt PO, and warranty audits.
- **Apply Before Buying — NVIDIA Academic Grant Program (2026):** Faculty at PhD-granting institutions can apply via NVIDIA's Higher Education & Research portal for in-kind hardware/compute awards including **up to 8× RTX PRO 6000 Blackwell GPUs**, **DGX Spark kits + DGX Cloud credits**, or **up to 30,000 H100 GPU-hours**.

### 13.4 Paper-to-HPC Portability & Regulated Campus Reality

- **Publication & National HPC Alignment (NeurIPS, ICML, ICLR, ACL, CVPR, CoRL):**
  - **x86_64 CUDA (`RTX PRO 6000`):** 100% native portability to **NAIRR, ACCESS, Delta, Vista, and EuroHPC NVIDIA** clusters for camera-ready ablations.
  - **ARM64 CUDA (`DGX Spark` / `Jetson Thor`):** ~95% portability via NGC containers; directly mirrors Grace Hopper/Blackwell (`GH200`/`GB200`) supercomputers (Alps, JUPITER, Vista).
  - **AMD ROCm 10.2 (`R9700` / `Strix Halo`):** ~80–85% portability; natural local feeder for AMD MI250X/MI300X/MI355X supercomputers (**Frontier, El Capitan, LUMI**).
  - **Apple MLX / Tenstorrent / Intel XPU:** Low portability for publishing CUDA training artifacts (requires MLX → PyTorch/CUDA translation); well suited to local inference, interpretability, evaluation, or compiler-systems papers.
- **IRB, HIPAA, FERPA & Campus InfoSec:** Regulated clinical PHI, student FERPA records, human-subjects IRB transcripts, and CUI/ITAR defense datasets generally forbid commercial APIs and community neoclouds. Pair full-disk hardware encryption (Section 9.3: FileVault or Ubuntu LUKS + SED) with offline Hugging Face cache mirrors and institutional MDM/asset tagging. **ECC clarity:** GPU + host ECC (**RTX PRO 6000 / GB300 / R9700 Linux**) is critical for reproducible multi-day *scientific/clinical model training*; non-ECC Apple Mac Studio remains completely valid for local HIPAA/IRB *inference, transcription, and qualitative coding*.
- **Zero-Sysadmin Office Gates:** Without a server closet or IT staff, enforce three hard gates: **(1) ≤1,440 W** (120V/15A circuit, or Facilities sign-off on 20A), **(2) ≤42 dBA** load acoustics, and **(3) 3–5 yr next-business-day vendor warranty**.

### 13.5 Academic Role-to-Hardware PO-Ready Matrix (6 Professor Archetypes)

| Professor / Lab Archetype | Recommended Purchase (University PO-Ready) | Academic Delta vs. Consumer Advice | Avoid |
| :--- | :--- | :--- | :--- |
| **1. New Assistant Prof — ML / NLP / CV** *(Startup \$15k–\$35k, 2–5 PhD students)* | **Dell Pro Max Tower T2 + RTX PRO 6000 600 W (\$15k)** *(+ optional Mac Studio M5 Max \$5.4k on startup funds for PI office)* | 4× MIG slices, 100% NeurIPS/NAIRR CUDA parity, GPU+host ECC, 3–5 yr Dell NBD warranty, F&A-exempt >\$10k. | Sharing 1 Mac Studio across 5 PhD students (no MIG, MLX rewrite tax). |
| **2. Teaching 30–100 Student AI / LLM Course** *(OpenWebUI / API / Grading)* | **1× Dell T2 RTX PRO 6000 (96 GB)** *(4,000+ tok/s vLLM)* OR **Turnkey 4× R9700 / 4× Intel B60** *(685 tok/s @ `C=64`)* | Handles 30–64 concurrent classroom prompts under flat CapEx (no runaway student API bill). | Single 273 GB/s box serving 50 students on dense models; uncapped student cloud keys. |
| **3. Clinical / Medical / Social-Science / Humanities PI** *(IRB/HIPAA/FERPA, zero sysadmin)* | **Apple Mac Studio M5 Ultra 256 GB 80c (\$10.8k)** *(or 2× 80c TB5 \$22.1k for 512 GB)* · *(Only pick HP ZGX Nano GB10 if CUDA/Linux is required; note <\$10k F&A tax & 128 GB limit)* | M5 Ultra 80c is whisper-quiet, zero-Linux, FileVault/AppleCare+, ANE transcription, and F&A-exempt per unit >\$10k. | DIY towers, loud 4U servers, unvetted community clouds, 64c M5 Ultra pairs under \$10k cap. |
| **4. Robotics / Embodied AI / Autonomous Systems** | **2×–4× NVIDIA Jetson AGX Thor (\$5.5k ea)** + **1× Dell T2 RTX PRO 6000 (\$15k)** | PRO 6000 trains `Isaac GR00T N1.7` at H100 speed (35.9 Hz); Thor deploys identical Blackwell stack on-robot at 25 Hz NVFP4 (40–130 W). | Non-CUDA boxes (no Isaac/GR00T/TensorRT-Edge-LLM stack). |
| **5. Systems / Compilers / Computer Architecture** | **Tenstorrent QuietBox 2** *(w/ integrated HW upgrade >\$10k if on \$10k federal cap)* OR **AMD R9700 / Strix Halo** OR **2×–4× DGX Spark** | Open RISC-V/Tensix (`tt-metal`), open ROCm 10.2 kernel tooling, or 200 Gb/s ConnectX-7 RDMA distributed-systems teaching. | Closed-driver appliances lacking kernel/RDMA observability. |
| **6. Shared Departmental Equipment / NSF MRI Grant** *(\$40k–\$120k)* | **4× RTX PRO 6000 Max-Q 300 W 4U (~\$105k–\$118k SI)** *(16× MIG on 1× 20A circuit)* OR **4× M5 Ultra 256 GB 80c TB5 (~\$45.7k)** *(1 TB eval/interp lab)* | Maximizes multi-lab seats without a \$15k 240V/mini-split renovation; single-PO turnkey vendor warranty and >\$10k F&A exemption. | 4× 600 W 4U servers unless campus already supplies a cooled 240V/30A datacenter rack. |

### 13.6 Before You Submit a PO: 5-Step Faculty Execution Checklist

1. **Apply for Free Compute First:** Submit a brief proposal to the **NVIDIA Academic Grant Program** (hardware/H100 hours) and request a **NAIRR / ACCESS / EuroHPC** allocation for burst ablations before spending grant direct costs.
2. **Confirm Capitalization Rules With Sponsored Projects:** Email your grant officer one question: *"Is our active capital-equipment threshold \$5,000 or \$10,000, and how do you classify per-unit clusters (e.g., 2× Mac Studios) vs. integrated turnkey workstations?"*
3. **Specify Exact Workstation Host Specs on the Quote:**
   - **Dell Pro Max Tower T2 + RTX PRO 6000:** Request **≥128 GB host ECC RAM** (exceeding 96 GB GPU VRAM so large checkpoints load without host OOM), **2–4 TB PCIe NVMe**, **factory Ubuntu Linux**, and **3–5 yr Next-Business-Day ProSupport**.
   - **Apple Mac Studio M5 Max/Ultra:** Order base internal SSD (1 TB) via Apple Education and add a **\$450 external 4 TB TB5 NVMe** (Section 4.2) on supply funds to avoid Apple's \$3,800+ internal storage markup.
4. **Verify Power & Cooling With Campus Facilities:** Confirm whether your room has a shared **120V/15A (1,440 W)** or dedicated **120V/20A (1,920 W)** circuit and sufficient HVAC before ordering any system >1,000 W (QuietBox 2, 4× M5 Ultra, or 4× Max-Q 4U).
5. **Clear InfoSec Early for Regulated Data:** If touching IRB/HIPAA/FERPA data, confirm institutional sign-off on FileVault/LUKS full-disk encryption, MDM asset tagging, and local offline Hugging Face mirror workflows before taking delivery.

---

## 14. Verification Audit Log, Quarantined Data & Primary Sources

### 14.1 Quarantined / Physics-Rejected Claims & Documented Measurement Errata

To keep every table strictly accountable, the following published claims were audited against roofline physics and excluded or corrected:

1. **Synthetic Bandwidth Estimators (`llmspeed.dev`, `modelfit.io`, `willitrunai.com`):** Published Gorgon Halo 495 claims (`Qwen3.5-35B-A3B = 95 tok/s`, `Gemma 4 26B = 70 tok/s`) are formula estimates (~87% peak BW), not measured runs. Real `llama-bench` measurements on LPDDR5X-8000/8533 (`kyuz0` Strix Halo 53.4 tok/s; DGX Spark 58.0 tok/s; AMD/LlamaBuilds Gorgon Halo 32–56 tok/s) place real MoE efficiency at 45–64%.
2. **Impossible SEO Embedding Claims:** `gigagpu.com` claimed RTX 5090 reaches 16,000 docs/s on `BGE-M3` FP16 (~1.92 PFLOPS required, 4.6× above RTX 5090's 419 TFLOPS FP16 peak). `contracollective.com` claimed M5 Max reaches 580 passages/s on `Qwen3-Embedding-8B` (~4.75 PFLOPS required, 4.8× above H100 SXM). Both rejected.
3. **M5 Max / M5 Ultra Dense 70B Outliers:** Isolated claims of 22–25 tok/s (M5 Max) or 42–52 tok/s (M5 Ultra) on dense 70B Q4 exceed physical memory-bandwidth ceilings (`614/40 = 15.35` and `1,228/40 = 30.7 tok/s`) and were excluded in favor of verified 12–14 tok/s (M5 Max) and 23–27 tok/s (M5 Ultra).
4. **DGX Spark BF16 & Table 4 VLM Footnotes:** *StorageReview* independently measured 99.8 TFLOPS BF16 / 207.7 TFLOPS FP8 (~125 TFLOPS theoretical dense BF16); an unverified 213 TFLOPS `mmapeak` post contradicting the 4:1 FP4:FP16 ratio was excluded. NVIDIA's DGX Spark Table 4 `65,831.77 tok/s` input rate for `Qwen2.5-VL-7B` NVFP4 implies ~921 TFLOPS (>500 TFLOPS dense FP4) and likely reflects batched/cached ISL evaluation; `41.71 tok/s` decode is retained as the single-stream anchor.
5. **Batch=1 vs. Aggregate Concurrency Corrections:** QuietBox 2's 476.5 tok/s on Llama 3.1 70B exceeds `B=1` physics (`2,048/35 = 58.5 tok/s`) and is verified as batch-32 aggregate (~14.9 tok/s/user; Fixstars measured 6.9–10.05 tok/s `B=1` on `gpt-oss-120b`). Similarly, 4× Intel Arc Pro B60's 93 tok/s on Qwen3.8-27B uses speculative decoding (59 tok/s raw `B=1`; 685 tok/s @ `C=64`).
6. **Puget R9700 Erratum & GB300 Memory/Quant Corrections:** Puget Systems' initial R9700 vLLM 8B run suffered a GenAI-Perf tokenizer inflation bug; the corrected verified figure is **34.5 tok/s `B=1` in BF16/FP16** (~16 GB weights = 86% of 640 GB/s). Spheron's GB300 benchmark labeled `DeepSeek-V4-Flash` (284B) "FP8 (~159.6 GB)", which matches 4-bit (FP4/Q4) rather than 284 GB FP8. Shipping GB300 coherent memory was officially revised from 2025's 784 GB preview to **748 GB (252 GB HBM3e + 496 GB LPDDR5X)**.

### 14.2 Explicit Audit of Unverified Public Benchmark Gaps (As of December 6, 2026)

Rather than extrapolating silently, the following areas currently lack standardized independent public measurements:

- **Multi-Node Clustering Gaps:**
  - No published standardized **8× Mac Studio TB5 RDMA** LLM benchmark table or official Apple TN3205 confirmation that all M5 Ultra production units resolved M3 Ultra's Ethernet-adjacent TB5 port `EINVAL` bug.
  - No reproducible **2×/4×/8× DGX Spark DeepSpeed ZeRO-3 / Megatron / 70B+ FSDP2 scaling efficiency (%)** logs beyond small-model extrapolations.
  - No controlled **1×→2×→4× Strix Halo `B=1` RoCEv2**, **multi-node Gorgon Halo 495**, or **1×→2×→4×→6× R9700 PyTorch/ROCm 10.2 training efficiency** scaling tables.
  - No published **2×–4× Spark or Mac Studio single-clip Wan 2.2 / LTX-2.5 (`xDiT`/USP)** latency benchmarks.
- **Training & Fine-Tuning Gaps:**
  - No single lab has run an identical standardized **GRPO (`G=8`, 4K CoT) `s/step` matrix** across all 7 compact platforms simultaneously.
  - **Apple M5 Max & M5 Ultra native `mlx-tune` / `mlx-lm` training `tok/s`** tables are not yet published (only M2/M3/M4 MLX LoRA/GRPO baselines exist).
  - **AMD Strix Halo 395 & R9700 standardized fine-tuning `tok/s`** tables, ROCm 10.2 `d=0..128K` context curves, and ROCm 10.2 confirmation on Wan 2.2 `CausalConv3d` remain unpublished.
- **Multimodal & Audio Gaps:**
  - Missing standardized cross-platform isolated ViT `ms/image` latency tables and `Qwen3-Embedding` / `BGE-M3` bulk docs/s on PRO 6000, DGX Spark, M5 Ultra, and Strix Halo.
  - Missing exact `LTX-2.5` seconds on PRO 6000, DGX Spark, Strix Halo, R9700, and B60; missing numerical ComfyUI FLUX.2/Wan 2.2 tables on Jetson AGX Thor (Antmicro verified FLUX.1 Schnell/SDXL via Kenning without numerical tables); missing direct TTS TTFA/RTF measurements on RTX 5090, Jetson Thor, M5 Max/Ultra, and Strix Halo.

### 14.3 Primary Sources Referenced (2025–Dec 2026)

- **Hardware Vendors & Architecture:**
  - **NVIDIA:** `nvidia.com` (DGX Spark GB10, Oct 2026 8-Spark `RoCEnante`/`GLM-5.3`/`nanochat` blog, `dgx-spark-playbooks`, Jetson AGX Thor T5000, DGX Station GB300, RTX Blackwell Whitepaper Appendix A, `TensorRT-Edge-LLM`, `NVIDIA/Isaac-GR00T`, Spectrum SN2010–SN5600 datasheets).
  - **Apple:** `apple.com` Newsroom (Mar 2025, Aug–Oct 2026 M5 Max/Ultra/M5 Pro), Support power/BTU specs, **TN3205** TB5 RDMA, **WWDC 2026 Session 233**, Apple ML Research (Nov 2025 & Oct 15, 2026 4× M5 Ultra `jaccl` paper).
  - **AMD, Intel & Open Appliances:** `amd.com` (Strix Halo 395, Gorgon Halo PRO 495 May 21 / Oct 12 2026, Radeon AI PRO R9700, GPUOpen RDNA 4 ISA, ROCm 7.2/7.14/10.0–10.2, Lemonade/FastFlowLM); Intel (Arc Pro B60 Battlematrix, PyTorch XPU); Tenstorrent (`tenstorrent.com` QuietBox 2); Tiny Corp (`tinygrad.org`); MikroTik (`CRS309`/`504`/`804`); Sonnet (`RackMac Studio`).
- **Open-Weight Model Releases & Technical Reports:** Alibaba Qwen (`Qwen3`, `Qwen3-VL`, `Qwen3.5/3.6/3.8`, `Qwen4-35B-A3B` Dec 4 2026, `Qwen3-ASR` arXiv:2601.21337, `Qwen3-TTS`, `Qwen3-Omni`, `Qwen-Image`, `Wan 2.2`); DeepSeek (`R1-0528`, `V3.2`, `V4-Flash`, `V4.1-Flash`, `V4-Pro`); OpenAI (`gpt-oss-20b/120b`); Google (`Gemma 3`, `Gemma 4` Apache 2.0); Zhipu AI (`GLM-4.7-Flash`, `GLM-5/5.2/5.3`); Meta (`Llama 4 Scout/Maverick`); Mistral (`Devstral 2`, `Mistral Small 3.1/3.2`); Moonshot (`Kimi-K2/K3`); Black Forest Labs (`FLUX.1`, `FLUX.2`, `FLUX.2 Klein`); Lightricks (`LTX-2`, `LTX-2.5`); Resemble AI (`Chatterbox-Flash` arXiv:2605.22618); `k2-fsa` (`OmniVoice` arXiv:2604.00688).
- **Independent Benchmark & Cluster Labs:** *StorageReview* (DGX Spark 6-OEM shootout & 8-Spark NFS-RDMA NAS, Oct 2026 2× GB300 ConnectX-8, Intel Arc Pro B60 Battlematrix); *ServeTheHome*; *Jeff Geerling* (4× M3 Ultra TB5 rack, 4× Framework Desktop, DGX Spark RDMA); *Exo Labs* (`EXO 1.0` P/D & TB5 RDMA); *Puget Systems* (1× & 2× R9700 GenAI-Perf/MTP); *Exxactcorp* (1×/2× RTX PRO 6000 LoRA DDP); *Boston Limited*; *Tom's Hardware*; *Fixstars*; *Unsloth AI*; *LMSYS*; *Classmethod DevelopersIO*; `arXiv:2608.07226` (2× Spark DDP); `arXiv:2609.18066` (4× M3 Ultra MLX training); `hellas-ai` (`thunderbolt-ibverbs` / `Donnerkeule`); `kyuz0` & `jreb.nl` (Strix Halo E810 RoCEv2); *AReaL / verl / OpenRLHF / xDiT*; *Context Studios*; *Draw Things*; *RunPod*; `vllm-mlx`; `FluidAudio`; `soniqo.audio`; `faster-qwen3-tts`; `fractalyze/vllm-omni`; `runcrate.ai`; *GPUwerk*; *NinaBot*; *MacStories*; *Artificial Analysis*; *Phoronix*; *Notebookcheck*; *Level1Techs*.
- **Cloud, Energy, Academic & Facilities Economics:** RunPod, Vast.ai, Lambda Labs, Modal, AWS, GCP (late-2026 rates); U.S. EIA (2026); Eurostat (H1 2026); NEC 210.20(A); FS.com / CyberPower / APC / Mitsubishi-Daikin 2026 pricing; **OMB 2 CFR 200.313** & **NIH NOT-OD-25-059**; **Apple Education** & AppleCare+; **NVIDIA Academic Grant Program** & **PNY Higher Education Kits** (2026); AppleInsider / 9to5Mac (TB5 JHL9480 NVMe enclosures).
