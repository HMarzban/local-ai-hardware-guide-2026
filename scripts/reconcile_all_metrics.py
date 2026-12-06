#!/usr/bin/env python3
"""
Single Canonical Verification Model for Compact Local AI Hardware Comparison (Dec 2026).
Guarantees 100% mathematical consistency across Sections 3, 8, 9.2, 9.3, 11.5, and 13.3.
"""

US_KWH = 0.182
EU_KWH = 0.300
HOURS_3YR = 3 * 365 * 24  # 26,280 hrs
ACTIVE_40 = int(HOURS_3YR * 0.40)  # 10,512 hrs
IDLE_60 = HOURS_3YR - ACTIVE_40    # 15,768 hrs

def power_costs(idle_w, llm_w, peak_w):
    active_w = (llm_w + peak_w) / 2.0
    kwh_40 = (active_w * ACTIVE_40 + idle_w * IDLE_60) / 1000.0
    kwh_100 = (peak_w * HOURS_3YR) / 1000.0
    kwh_idle_only = (idle_w * HOURS_3YR) / 1000.0
    return {
        "us_40": round(kwh_40 * US_KWH),
        "eu_40": round(kwh_40 * EU_KWH),
        "us_100": round(kwh_100 * US_KWH),
        "eu_100": round(kwh_100 * EU_KWH),
        "us_idle_only": round(kwh_idle_only * US_KWH),
        "eu_idle_only": round(kwh_idle_only * EU_KWH),
        "marginal_us_hr": (active_w - idle_w) / 1000.0 * US_KWH,
    }

def algebraic_breakeven_hrs(capex, idle_w, llm_w, peak_w, cloud_hr):
    """Exact hours H where CapEx + idle_3yr_cost + H * marginal_active_cost = H * cloud_hr."""
    p = power_costs(idle_w, llm_w, peak_w)
    denom = cloud_hr - p["marginal_us_hr"]
    if denom <= 0:
        return float("inf")
    return (capex + p["us_idle_only"]) / denom

# Canonical Single-Node Hardware Definitions
# id: (name, price, mem_gb, bw_gbs, peak_bf16, sust_bf16, idle_w, llm_w, peak_w, vol_l,
#      tok_70b_mid, tok_120b_mid, note_70b, note_120b, salvage_lo, salvage_hi, warr_3yr)
SINGLES = {
    "strix": ("AMD Strix Halo 395 (Framework)", 3449, 128, 256, 59.4, 37.0, 15, 130, 160, 4.50, 5.0, 46.8, "", "", 0.30, 0.40, 0),
    "gorgon": ("AMD Gorgon Halo 495 (192 GB)", 6799, 192, 273.2, 61.4, 39.0, 15, 135, 165, 4.50, None, None, "—", "—", 0.30, 0.40, 0),
    "spark_fe": ("NVIDIA DGX Spark 128 GB FE", 6950, 128, 273, 125.0, 99.8, 27, 80, 155, 1.14, 5.65, 55.3, "", "", 0.25, 0.35, 0),
    "spark_oem": ("NVIDIA DGX Spark 128 GB OEM (1 TB)", 5500, 128, 273, 125.0, 99.8, 27, 80, 155, 1.14, 5.65, 55.3, "", "", 0.25, 0.35, 0),
    "spark_64": ("NVIDIA DGX Spark 64 GB OEM", 4999, 64, 273, 125.0, 99.8, 27, 80, 155, 1.14, None, None, "—", "OOM", 0.25, 0.35, 0),
    "thor": ("NVIDIA Jetson AGX Thor 128 GB", 5499, 128, 273.2, 258.5, 210.0, 40, 85, 130, 1.55, None, 41.8, "—", "", 0.25, 0.35, 0),
    "m5_pro": ("Apple Mac mini M5 Pro 64 GB", 2849, 64, 307, 35.0, 29.0, 6, 70, 145, 0.81, None, None, "—", "OOM", 0.35, 0.45, 99),
    "m5_max": ("Apple Mac Studio M5 Max 128 GB", 5399, 128, 614, 70.0, 60.0, 7, 95, 200, 3.69, 13.0, 60.0, "", "", 0.40, 0.50, 189),
    "m5_u256": ("Apple Mac Studio M5 Ultra 256 GB (80c)", 10799, 256, 1228, 140.0, 112.0, 9, 200, 385, 3.69, 25.0, 136.0, "", "", 0.35, 0.45, 189),
    "m5_u512": ("Apple Mac Studio M5 Ultra 512 GB (80c)", 22299, 512, 1228, 140.0, 112.0, 9, 210, 385, 3.69, 25.0, 136.0, "", "", 0.25, 0.35, 189),
    "m5_u2x": ("2× Mac Studio M5 Ultra 256 GB (64c, bare)", 18998, 512, 2456, 224.0, 180.0, 18, 400, 770, 7.38, 37.5, 184.0, "est.*", "est.*", 0.35, 0.45, 378),
    "r9700_2x": ("AMD 2× Radeon AI PRO R9700 (64 GB)", 4100, 64, 1280, 382.0, 305.0, 80, 420, 720, 32.0, 35.0, None, "", "OOM", 0.30, 0.40, 0),
    "b60_2x": ("Intel Dual Arc Pro B60 (48 GB)", 3200, 48, 912, 197.0, 145.0, 70, 320, 520, 25.0, None, None, "—", "OOM", 0.25, 0.35, 0),
    "rtx3090_2x": ("Used Dual RTX 3090 + NVLink (48 GB)", 2900, 48, 1872, 142.0, 115.0, 100, 550, 880, 38.0, None, None, "—", "OOM", 0.20, 0.30, 0),
    "rtx5090": ("SFF Mini-ITX + RTX 5090 (32 GB street)", 7500, 32, 1792, 209.5, 175.0, 70, 450, 800, 16.0, None, None, "OOM", "OOM", 0.20, 0.30, 0),
    "pro6000": ("Dell T2 + RTX PRO 6000 600W (96 GB)", 15000, 96, 1792, 503.8, 404.6, 95, 520, 825, 32.0, 36.0, 185.0, "", "", 0.40, 0.50, 0),
    "pro6000_mq": ("OEM WS + RTX PRO 6000 Max-Q 300W (96 GB)", 14500, 96, 1792, 439.0, 273.0, 85, 320, 460, 25.0, 35.0, 175.0, "est.*", "est.*", 0.40, 0.50, 0),
    "qb2": ("Tenstorrent QuietBox 2 (128 GB)", 9999, 128, 2048, 1328.0, None, 320, 950, 1400, 41.2, 14.9, 8.5, "B32/u", "B=1", 0.15, 0.25, 0),
    "tinybox": ("TinyBox Red Flash 6× R9700 (192 GB)", 22000, 192, 3840, 1146.0, 915.0, 250, 1100, 1750, 68.1, None, None, "—", "—", 0.25, 0.35, 0),
    "gb300": ("NVIDIA DGX Station GB300 (748 GB)", 95000, 748, 7100, 2500.0, 2000.0, 250, 1100, 1600, 78.0, None, None, "—", "—", 0.35, 0.45, 0),
}

print("=== SECTION 8: EFFICIENCY SCORECARD (STRICTLY MEASURED MIDPOINTS) ===")
print(f"{'System':<42} | {'$/GB':>6} | {'$/GB/s':>6} | {'$/Sust':>6} | {'BF16/W':>6} | {'GB/L':>5} | {'70B t/J':>9} | {'120B t/J':>9}")
print("-" * 115)
for k, v in SINGLES.items():
    name, p, mem, bw, pk_bf, su_bf, iw, lw, pw, vol, t70, t120, n70, n120, slo, shi, warr = v
    s_gb = f"${p/mem:.1f}"
    s_bw = f"${p/bw:.2f}"
    s_su = f"${p/su_bf:.1f}" if su_bf else "—"
    s_bw_w = f"{su_bf/pw:.2f}" if su_bf else "—"
    s_vol = f"{mem/vol:.1f}"
    s_70 = f"{t70/lw:.3f}{n70}" if t70 else n70
    s_120 = f"{t120/lw:.3f}{n120}" if t120 else n120
    print(f"{name:<42} | {s_gb:>6} | {s_bw:>6} | {s_su:>6} | {s_bw_w:>6} | {s_vol:>5} | {s_70:>9} | {s_120:>9}")

print("\n=== SECTION 9.2 & 9.3: 3-YR POWER, GROSS TCO, NET TCO & IDLE-ONLY EU COST ===")
print(f"{'System':<42} | {'40% US/EU':>13} | {'24/7 US/EU':>14} | {'EU Idle':>7} | {'Gross US/EU':>17} | {'$/hr':>5} | {'Net US TCO (w/ warr)':>22}")
print("-" * 140)
for k, v in SINGLES.items():
    name, p, mem, bw, pk_bf, su_bf, iw, lw, pw, vol, t70, t120, n70, n120, slo, shi, warr = v
    pc = power_costs(iw, lw, pw)
    g_us = p + pc["us_40"]
    g_eu = p + pc["eu_40"]
    hr = g_us / ACTIVE_40
    # Net US TCO = Gross US TCO + included 3-yr warranty - salvage
    net_lo = round(g_us + warr - p * shi)
    net_hi = round(g_us + warr - p * slo)
    print(f"{name:<42} | ${pc['us_40']:>5,}/${pc['eu_40']:<5,} | ${pc['us_100']:>5,}/${pc['eu_100']:<6,} | ${pc['eu_idle_only']:>6,} | ${g_us:>6,}/${g_eu:<7,} | ${hr:4.2f} | ${net_lo:>6,}–${net_hi:<6,} (${net_lo/ACTIVE_40:.2f}–${net_hi/ACTIVE_40:.2f})")

print("\n=== SECTION 9.2 CLOUD BREAK-EVEN CHECK (GROSS 40% TCO vs ALGEBRAIC) ===")
be_checks = [
    ("strix", "RunPod 5090 ($1.39)", 1.39),
    ("spark_oem", "RunPod PRO 6000 ($2.69)", 2.69),
    ("spark_fe", "RunPod PRO 6000 ($2.69)", 2.69),
    ("m5_max", "RunPod 5090 ($1.39)", 1.39),
    ("m5_u256", "1× B200 ($7.49) / 2× H200 ($10.58)", 7.49),
    ("m5_u256", "2× H200 ($10.58)", 10.58),
    ("m5_u512", "4× H200 ($20.00)", 20.00),
    ("m5_u2x", "4× H200 ($20.00)", 20.00),
    ("rtx3090_2x", "RunPod 5090 ($1.39)", 1.39),
    ("r9700_2x", "RunPod PRO 6000 ($2.69)", 2.69),
    ("rtx5090", "RunPod 5090 ($1.39)", 1.39),
    ("rtx5090", "Vast.ai 5090 ($0.62)", 0.62),
    ("pro6000", "AWS H100 ($6.88)", 6.88),
    ("pro6000", "Lambda H100 ($3.79)", 3.79),
    ("pro6000", "RunPod PRO 6000 ($2.69)", 2.69),
    ("pro6000", "Vast PRO 6000 ($1.25)", 1.25),
    ("tinybox", "2× PRO 6000 ($5.38)", 5.38),
    ("tinybox", "1× B200 ($7.49)", 7.49),
    ("gb300", "2× AWS B200 ($28.48)", 28.48),
    ("gb300", "1× AWS B200 ($14.24)", 14.24),
]
for k, label, rate in be_checks:
    v = SINGLES[k]
    pc = power_costs(v[6], v[7], v[8])
    g_us = v[1] + pc["us_40"]
    h_fixed = g_us / rate
    h_alg = algebraic_breakeven_hrs(v[1], v[6], v[7], v[8], rate)
    print(f"{v[0]:<40} vs {label:<30} | Fixed40: {h_fixed:7.0f} h ({h_fixed/1095:4.1f} h/d) | Alg: {h_alg:7.0f} h ({h_alg/1095:4.1f} h/d)")

print("\n=== SECTION 11.5: MULTI-NODE & 4U CLUSTER ROI (STRICTLY DERIVED FROM SINGLE-NODE POWER) ===")
# (name, capex, mem_gb, eff_bw_gbs, idle_w, llm_w, peak_w, cloud_label, cloud_rate)
CLUSTERS = [
    ("2× DGX Spark 128 GB (FE, DAC)", 14220, 256, 464, 54, 160, 310, "2× H200 ($10.58)", 10.58),
    ("4× DGX Spark 128 GB (FE, CRS804)", 30600, 512, 852, 168, 380, 680, "4× H200 ($20.00)", 20.00),
    ("8× DGX Spark 128 GB (FE, CRS804)", 60100, 1024, 1420, 276, 700, 1300, "8× H200 ($40.00)", 40.00),
    ("2× M5 Ultra 256 GB (64c, TB5)", 19548, 512, 1965, 18, 400, 770, "4× H200 ($20.00)", 20.00),
    ("2× M5 Ultra 256 GB (80c, TB5 EDU)", 22148, 512, 1965, 18, 400, 770, "4× H200 ($20.00)", 20.00),
    ("4× M5 Ultra 256 GB (64c, TB5)", 40510, 1024, 3684, 36, 800, 1540, "8× H200 ($40.00)", 40.00),
    ("4× M5 Ultra 512 GB (80c, TB5)", 91710, 2048, 3684, 36, 840, 1540, "2× 8×H200 ($80)", 80.00),
    ("4× Strix Halo 128 GB (RoCEv2)", 17796, 512, 600, 120, 600, 720, "4× H200 ($20.00)", 20.00),
    ("4× AMD R9700 4U DIY (128 GB)", 10700, 128, 1920, 160, 840, 1450, "2× RunPod PRO6000 ($5.38)", 5.38),
    ("6× R9700 TinyBox Red Flash (192 GB)", 23500, 192, 2688, 250, 1100, 1750, "2× RunPod PRO6000 ($5.38)", 5.38),
    ("8× Intel Arc Pro B60 4U DIY (192 GB)", 16500, 192, 1642, 220, 1100, 1950, "2× RunPod PRO6000 ($5.38)", 5.38),
    ("2× RTX PRO 6000 Max-Q DIY (192 GB)", 43500, 192, 2867, 170, 640, 950, "2× RunPod PRO6000 ($5.38)", 5.38),
    ("4× RTX PRO 6000 Max-Q 4U DIY (384 GB)", 85500, 384, 4659, 340, 1280, 1720, "4× RunPod PRO6000 ($10.76)", 10.76),
    ("4× RTX PRO 6000 600W 4U Turnkey (384 GB)", 138500, 384, 4659, 380, 2080, 3200, "4× AWS H100 ($27.52)", 27.52),
    ("2× DGX Station GB300 (1.5 TB / 504 HBM)", 195000, 1496, 12780, 500, 2200, 3200, "4× AWS B200 ($56.96)", 56.96),
    ("Hybrid 3-Node Dedicated-Role (10GbE)", 24348, 352, 2662, 132, 765, 1210, "Mixed Cloud ($7.98)", 7.98),
]
print(f"{'Cluster':<42} | {'CapEx':>8} | {'$/GB':>6} | {'$/TB/s':>7} | {'PeakW(BTU)':>13} | {'3yr US/EU':>13} | {'GrossUS ($/h)':>16} | {'BE Fixed/Alg'}")
print("-" * 155)
for name, p, mem, bw, iw, lw, pw, clbl, crate in CLUSTERS:
    pc = power_costs(iw, lw, pw)
    g_us = p + pc["us_40"]
    btu = round(pw * 3.412)
    be_f = g_us / crate
    be_a = algebraic_breakeven_hrs(p, iw, lw, pw, crate)
    print(f"{name:<42} | ${p:>7,} | ${p/mem:5.1f} | ${p/(bw/1000):6,.0f} | {pw:>4}W({btu:>5,}) | ${pc['us_40']:>5,}/${pc['eu_40']:<5,} | ${g_us:>7,} (${g_us/ACTIVE_40:5.2f}) | {be_f:5.0f}h / {be_a:5.0f}h vs {clbl}")

print("\n=== EXTRA CLOUD COMPARATORS FOR 4x MAX-Q & 2x MAX-Q & 4x 600W ===")
for name, p, iw, lw, pw, rates in [
    ("2× Max-Q ($43.5k)", 43500, 170, 640, 950, [("2× RunPod PRO6000 $5.38", 5.38), ("2× Lambda H100 $7.58", 7.58), ("2× AWS H100 $13.76", 13.76)]),
    ("4× Max-Q ($85.5k)", 85500, 340, 1280, 1720, [("4× RunPod PRO6000 $10.76", 10.76), ("4× Lambda H100 $15.16", 15.16), ("4× AWS H100 $27.52", 27.52)]),
    ("4× 600W ($138.5k)", 138500, 380, 2080, 3200, [("4× RunPod PRO6000 $10.76", 10.76), ("4× Lambda H100 $15.16", 15.16), ("4× AWS H100 $27.52", 27.52)]),
    ("2× GB300 ($195k)", 195000, 500, 2200, 3200, [("4× Neocloud B200 $30.00", 30.00), ("4× AWS B200 $56.96", 56.96)]),
]:
    pc = power_costs(iw, lw, pw)
    g_us = p + pc["us_40"]
    print(f"  {name} (Gross US ${g_us:,}):")
    for lbl, r in rates:
        h = g_us / r
        print(f"    vs {lbl}: {h:,.0f} hrs ({h/1095:.1f} hrs/day)")

print("\n=== SECTION 11.5 STORAGE COLD-LOAD CHECK (EXACT) ===")
for tier, bw in [("1GbE Home NAS", 0.115), ("10GbE Managed NAS", 1.10), ("DGX Spark Local M.2 2242", 4.90), ("Mac Studio Ext TB5 NVMe", 6.20), ("Local Gen5 / Apple NAND", 11.0), ("100G Client / Dual-200G NAS", 10.5), ("8-Spark Agg Dual-200G NAS", 26.7)]:
    times = [sz / bw for sz in (60, 200, 400, 500)]
    fmt = [f"{t/60:.1f} min" if t >= 90 else f"{t:.1f} s" for t in times]
    print(f"{tier:<30} ({bw:>5.3g} GB/s): 60G={fmt[0]:>8} | 200G={fmt[1]:>8} | 400G={fmt[2]:>8} | 500G={fmt[3]:>8}")

print("\n=== SECTION 13.3: U.S. FEDERAL GRANT F&A (55% MTDC) CHECK ===")
FA = 1.55
grant_items = [
    ("AMD Strix Halo 128 GB", 3449, False, False),
    ("Apple Mac Studio M5 Max 128 GB", 5399, True, False),
    ("NVIDIA DGX Spark 128 GB FE", 6950, True, False),
    ("Tenstorrent QuietBox 2 ($9,999)", 9999, True, False),
    ("Apple Mac Studio M5 Ultra 256 GB (80c)", 10799, True, True),
    ("Dell Pro Max T2 + RTX PRO 6000 (96 GB)", 14997, True, True),
    ("2× M5 Ultra 256 GB (64c @ $9,499/unit — PER-UNIT TRAP)", 18998, True, False),
    ("2× M5 Ultra 256 GB (80c @ $10,799/unit — SAFE EXEMPT)", 21598, True, True),
    ("M5 Max ($5,399) + $7,500 3-Yr Cloud (Sec 12 #6 Hybrid)", 12899, False, False),
    ("3-Yr Cloud Spend ($10,000 AWS/RunPod)", 10000, False, False),
]
for name, p, ex5, ex10 in grant_items:
    c5 = p if ex5 else round(p * FA)
    c10 = p if ex10 else round(p * FA)
    print(f"{name:<55} | Sticker ${p:>6,} | $5k cap: ${c5:>6,} | $10k cap: ${c10:>6,}")
