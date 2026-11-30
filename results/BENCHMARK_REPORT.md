# 4× NVIDIA DGX Spark — Wave 7A Full Local Benchmark & IQ Report

**Date:** 2026-11-30  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 7A commit `264ac5b` (21 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 7A Engineering Highlights

Wave 7A breaks **1,000+ tok/s aggregate multi-user decode (`1,047.8 tok/s` standard / `1,058.8 tok/s` `bench_t distinct 60`) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) and Goodput SLO PASS all the way to 60 concurrent streams**, while keeping single-user KL vs strictly lossless **100.0% bit-identical to Waves 5–6** (`0.0241 nats` prefill / `0.1800 nats` matched decode) and `0.0 MiB` swap at `961K` context:

1. **Wave 7A-1 (`08df72b`) — Single-Read Wide Coded LM Head (`G=5..16`), 32-CTA Wide Sampler & BF16 Draft Bulk AR:**
   - Extends `k_gemv16_rg<kBF16X, 1, G, true>` (`DSGB10_HEADG=2`) to `G=5..16` (`MT=1`, `KU=(G>8)?2:4`, `REG:128 STACK:24`), reading the `255 MB` coded LM head **once** for up to `256` rows (`hchunk=256`, vs `4×` reads at `64`).
   - Upgrades `sample_grid<RB>()` to `32` CTAs (`<= 48` SMs on GB10, `38 KB < 48 KB` smem) for `2×` faster wide sampling and adds BF16 bulk all-reduce fallback in `RingComm::all_reduce` + `model.cu` `ffn`/`attention`.
2. **Wave 7A-2 (`264ac5b`) — One-Pass Wide DSpark Accept (`Draft::accept_wide`), `kMaxRows=480` (60 Slots), MXFP4 Wide Drafter & Unified Burst Coalescing:**
   - Adds `Draft::accept_wide` + `attn::kv_write_sets_n` + `kFlagSpecAccept` to populate DSpark KV windows in a single wide pass during both `batch_prefill` and wide verify steps — eliminating stale DSpark KV across slot reuse (lifting wide acceptance `+20%`) and cutting accept collectives from `2*S` down to `2`.
   - Raises `kMaxRows` to `480` (`25` wide buckets up to `480`), enabling full `60`-slot (`1× 1M + 59× 128K = 67` units, `~6.2 GiB` free VRAM) `G=8` `batch_prefill` and 60-stream wide decode, plus lossless MXFP4 `wo_a + wo_b` in `draft_batch_wide` (`DSGB10_DRAFT_FP4=1`), dead-tile skip in prefill MoE epilogues, and lossless wide gate cap (`DSGB10_WIDE_THRESH=0.12`).
   - Adds unified idle burst coalescing (`DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`) in `serve.cpp` so simultaneous short prompts batch cleanly without stranding request #0 in a solo prefill (`-165 ms` TTFT on bursts, `<= 6 ms` on solo `c=1`).
   - Unlocks **60-stream Goodput SLO PASS (Thinking OFF, exact batch argmax) at `1,047.8 agg tok/s`** (`1,058.8` `bench_t distinct 60`, `19.5 tok/s` mean / `18.6` min, `1.836 s` TTFT p95 — **`+227.9 agg tok/s` / `+27.8%` over Wave 6's 48-stream cap!**) and **40-stream Goodput SLO PASS (Thinking ON) at `780.1 agg tok/s`** (`21.4/s` mean, `1.715 s` TTFT p95, `-261 ms` vs Wave 6; **`871.4 agg tok/s`** at 60 streams ON). *(Opt-in near-tie `DSGB10_RELAX_BATCH=1` with per-slot `NOREP=2048` reaches `1,102 tok/s` @ 60u OFF, kept OFF by default to preserve exact batch argmax.)*

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 7A commit `264ac5b` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (single-read 4-bit exponent-coded `G=5..16`); **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 60 --big-slots 1`, `DSGB10_WIDE=480`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_WIDE_COST=24,2.2,80,0.12`, `DSGB10_HEADG=2`, `DSGB10_BATCH_PREFILL=512,4`, `DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005` (`c=1` only; `RELAX_BATCH=0`), `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 264.6 (264.6) | 244.1 | 0.477 | 149.0 / 149.0 / 149.0 | 3.21 / 7.10 | 453.1 | **PASS** |
| 2 | 136.1 (134.5) | 255.3 | 0.499 | 214.7 / 277.0 / 282.5 | 5.73 / 14.35 | 453.1 | **PASS** |
| 4 | 88.0 (82.7) | 314.8 | 0.615 | 306.7 / 307.4 / 307.4 | 9.31 / 32.40 | 453.1 | **PASS** |
| 8 | 63.8 (60.9) | 466.9 *(482.4 `bench_t`)* | 0.912 | 368.7 / 369.9 / 369.9 | 11.56 / 33.50 | 453.2 | **PASS** |
| 12 | 53.8 (50.0) | 573.0 | 1.119 | 505.4 / 508.1 / 508.3 | 13.75 / 39.24 | 453.3 | **PASS** |
| 16 | 45.5 (41.1) | 628.0 *(629.5 `bench_t`)* | 1.227 | 587.9 / 592.2 / 592.3 | 16.36 / 47.53 | 453.5 | **PASS** |
| 20 | 39.4 (37.4) | 712.3 | 1.391 | 707.9 / 711.3 / 712.2 | 18.25 / 54.31 | 453.6 | **PASS** |
| 24 | 35.5 (33.4) | 760.3 | 1.485 | 825.0 / 830.4 / 831.2 | 20.59 / 59.40 | 453.8 | **PASS** |
| 32 | 29.8 (28.2) | 854.9 *(843.9 `bench_t`)* | 1.670 | 1049.7 / 1056.3 / 1057.0 | 24.14 / 71.71 | 453.9 | **PASS** |
| 40 | 25.6 (24.4) | 918.9 | 1.795 | 1283.2 / 1293.6 / 1294.0 | 28.37 / 84.47 | 454.1 | **PASS** |
| 48 | 22.9 (21.6) | 975.0 *(994.2 `bench_t`)* | 1.904 | 1459.0 / 1468.4 / 1469.1 | 31.35 / 93.28 | 454.1 | **PASS** |
| 56 | 20.6 (19.6) | 1,032.3 *(1,033.9 `bench_t`)* | 2.016 | 1710.2 / 1719.5 / 1720.8 | 34.70 / 101.76 | 454.2 | **PASS** |
| **60** | **19.5 (18.6)** | **1,047.8** *(1,058.8 `bench_t`)* | **2.046** | **1822.0 / 1836.0 / 1836.6** | **36.70 / 109.11** | **454.2** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 234.1 (234.1) | 221.4 | 0.288 | 175.2 / 175.2 / 175.2 | 3.61 / 7.70 | 454.2 | **PASS** |
| 2 | 104.7 (103.1) | 201.2 | 0.262 | 258.9 / 333.2 / 339.8 | 7.58 / 23.15 | 454.2 | **PASS** |
| 4 | 75.6 (72.2) | 278.5 | 0.363 | 393.0 / 393.9 / 394.0 | 10.80 / 35.47 | 454.3 | **PASS** |
| 8 | 50.0 (48.4) | 374.9 | 0.488 | 503.4 / 505.6 / 505.8 | 15.41 / 55.29 | 454.3 | **PASS** |
| 12 | 44.4 (41.3) | 478.6 | 0.623 | 649.9 / 652.3 / 652.7 | 17.44 / 65.78 | 454.3 | **PASS** |
| 16 | 36.9 (34.8) | 537.2 | 0.700 | 825.5 / 827.9 / 828.3 | 20.98 / 76.64 | 454.6 | **PASS** |
| 20 | 32.9 (31.3) | 602.5 | 0.784 | 957.0 / 961.1 / 961.3 | 23.24 / 85.88 | 454.6 | **PASS** |
| 24 | 29.2 (27.9) | 643.6 | 0.838 | 1090.6 / 1096.2 / 1096.5 | 26.55 / 97.52 | 454.7 | **PASS** |
| 32 | 24.3 (23.4) | 717.7 | 0.934 | 1414.8 / 1421.3 / 1422.9 | 31.36 / 115.91 | 454.9 | **PASS** |
| **40** | **21.4 (20.4)** | **780.1** | **1.016** | **1705.1 / 1714.6 / 1715.1** | **35.89 / 135.10** | **454.9** | **PASS (MAX GOODPUT)** |
| 48 | 19.0 (18.1) | 832.6 | 1.084 | 2003.0 / 2013.2 / 2014.0 | 39.04 / 149.66 | 455.1 | FAIL (TTFT 2.01 s) |
| 56 | 16.9 (16.1) | 857.9 | 1.117 | 2338.3 / 2349.9 / 2350.7 | 43.98 / 169.05 | 455.2 | FAIL (TTFT 2.35 s) |
| 60 | 16.0 (15.2) | 871.4 | 1.135 | 2464.6 / 2478.0 / 2479.3 | 47.89 / 175.15 | 455.2 | FAIL (TTFT 2.48 s) |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 289.1 | 0.128 | — | — | — | **228.5** | 455.2 |
| 16K (OFF) | 13,794 | 13,719.4 | 1.005 | 96.5% | **0.202** | 68,140 | **211.2** | 455.3 |
| 32K (OFF) | 27,655 | 15,261.5 | 1.812 | 96.3% | **0.253** | 109,308 | **220.4** | 455.4 |
| 64K (OFF / ON) | 55,477 / 55,502 | **16,118.3 / 16,317.7** | 3.442 / 3.401 | 99.7% | **0.193 / 0.195** | 287,441 | **230.1 / 202.4** | 455.5 |
| 128K (OFF) | 110,800 | **16,313.8** | 6.792 | 99.8% | **0.205** | 540,102 | **202.9** | 455.6 |
| 256K (OFF) | 221,580 | **16,178.4** | 13.696 | 99.8% | **0.220** | 1,007,249 | **208.0** | 455.9 |
| 512K (OFF) | 443,622 | **15,411.6** | 28.785 | 99.95% | **0.221** | 2,009,746 | **201.5** | 456.2 |
| 813K (OFF) | 812,771 | **14,838.8** | 54.773 | 99.91% | **0.292** | 2,782,969 | **178.5** | 456.6 |
| **~1M (OFF)** | **960,944** | **14,565.6** | **65.973** | **99.96%** | **0.268** | **3,586,864** | **180.4** *(184.3 cached)* | **462.47** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 119.0 ms | 156.8 ms | +37.8 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **119.0 ms** | **724.6 ms** | +0.61 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Avg Wall-Clock Time** | 2.551 s | 5.529 s | **2.17×** |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `2` cut) | **85.0%** (`85/100`, `7` cut) | **`+1.0 pp`** (`p=1.0`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 60 --big-slots 1`, `67` units, `DSGB10_WIDE=480`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_GATE=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate (`WIDE_FP4=7` and `accept_wide` reuse existing scratch with zero extra weight bytes): `~74.1 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks): **`6.69 GiB`/rank**
  - CUDA graphs (1M step + 60-entry / 480-row wide batch, no copy graph): **`2.20 GiB`/rank** (`1.67 GiB` 60-entry wide graph)
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`6.16–6.35 GiB` free device / `7.45–7.64 GiB` available host on rank 0** (`~9 GiB` ranks 1–3, `0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 60` (OFF & ON): `453.1 – 455.2 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `455.2 – 456.8 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`462.47 GiB / 512 GiB`** (`0.0 MiB` swap delta, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF, Exact Batch Argmax)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 6 Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **81.5% (163 / 200)** *(82.5% standalone)* | 69,522 | 159.7 s | **435.3 tok/s** | 82.5% (165/200) @ 425.5 |
| **GSM8K (200)** | **96.5% (193 / 200)** | 38,149 | 80.0 s | **476.8 tok/s** | 96.5% (193/200) @ 451.5 |
| **HumanEval (full 164)** | **95.1% (156 / 164)** | 26,273 | 65.1 s | **403.7 tok/s** | 96.3% (158/164) @ 386.8 |

*(Paired MMLU-Pro 100: **84.0% OFF / 85.0% ON**, `+1.0 pp` for Thinking ON — new ON record!)*

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| 32K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 64K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| 128K | **4/4 (100%)** | 0/3 (2/3 near) | **PASS** | 66.7% |
| 256K | **4/4 (100%)** | 0/3 (2/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **5/15 exact (13/15 near)** | **5/5 (100%)** | **77.8%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`15,520 tok/s`** / `1.42 s`; 36K prefill **`16,687 tok/s`** / `2.16 s`.)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 6 (`00487ee`) | **Wave 7A (`264ac5b`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | **`0.48916`** *(bit-identical)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | **`1.6310`** *(bit-identical)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | **`0.02410 nats`** *(bit-identical)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | **`0.18002 nats`** *(bit-identical)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | `7.4 tok` |

### 5D. Structured Output, Tool Calling, Spot Checks & 4K–8K+ Degeneration

- **Structured JSON & Tool Calling (`short` & `long`, Thinking OFF & ON):** **100% Tools** (`8/8`); **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` in `off_short`).
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K–8K+ Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`270.2 tok/s`**, `rep16 = 0.0047`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`237.5 tok/s`**, `rep16 = 0.0077`).
  - 4× Concurrent 8K Stress: **4/4 PASS** (`25,436` tokens total @ `283.8 agg tok/s`, `0.03%–4.82%` 8-gram dup, `max_consec_line = 1` on all 4 streams).
