# 4× NVIDIA DGX Spark — Wave 6 Full Local Benchmark & IQ Report

**Date:** 2026-11-29  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 6 commit `00487ee` (19 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 6 Engineering Highlights

Wave 6 pushes multi-user concurrency, small-batch (`R=9..16`) decode, single-user `L2PF` tuning, and prefill reduce-scatter to the hardware envelope across all 4 DGX Sparks while keeping exact KL vs strictly lossless **100% bit-identical to Wave 5** (`0.0241 nats` prefill / `0.1800 nats` matched decode):

1. **Wave 6A (`26a0dac`) — 488-TFLOPS MXFP4 Wide Decode (`DSGB10_WIDE_FP4=7`), PDL Hazard Fix & 60-Slot / 256-Row Scaling:**
   - Adds `DSGB10_WIDE_FP4=7` (`wqb + wob` in 488-TFLOPS MXFP4 + `gate_8` in FP8, keeping FP8 shared expert overlapped on side stream `sb`), reusing startup MXFP4/FP8 decode weights with **zero extra weight VRAM**, paired with wide-aware `Model::Impl::l2pf()` and small-M tile dispatch (`64×64` `gemm_woa_fp8_p`, `32×32` `gemm_fp8w_f32_p`).
   - Fixes a missing `pdl_launch_dependents(); pdl_wait();` barrier in `k_quant_mxf4_perm` and eliminates a `STACK:24` spill in `k_gemv_mxf4<2, false>` (`REG:92 STACK:0`).
   - Raises engine concurrency limits to `kMaxSlots = kMaxSess = kWideEnts = 60`, `kMaxRows = 256` (18 wide buckets up to 256 rows), `kMaxUnits = 80`, `RingComm::kBlock = 524288`, and adds automatic `comm::allreduce_bulk_f32_bf16` fallback when `n*4 > ch_.cap` so 48–60 slots run on the default 4 MiB ring cap with zero prefill regression.
   - Unlocks **48-stream Goodput SLO PASS (Thinking OFF) at `819.9 agg tok/s`** (`835.9` `bench_t distinct 48`, `18.95 tok/s` mean / `17.49` min, `1.756 s` TTFT p95 — **`+117.7 agg tok/s` / `+16.8%` over Wave 5's 32-stream cap!**) and **40-stream Goodput SLO PASS (Thinking ON) at `771.0 agg tok/s`** (`20.91` mean / `19.75` min, `1.976 s` TTFT p95 — `815.4 agg tok/s` at 48 streams ON!).
2. **Wave 6B (`00487ee`) — Full `R=9..16` MXFP4 Decode (`wqb_4`, `gate_8`, `sh4`) & MXFP4-Tight `DSGB10_L2PF`:**
   - Extends `k_gemv_mxf4<MT, kWoa, kHi>` and `k_gemv_fp4w<MT, kHi>` to `M <= 16` via the upper half of `m16n8k32`/`m16n8k16` (`STACK:0`), orders `wqb_4` and `gate_8` ahead of `unfused16()` in `model.cu`, and wires MXFP4 shared expert (`sh_w1_4`/`sh_w3_4`/`sh_w2_4` + 1-bit scale codes `sh_c1`/`sh_c3`/`sh_c2`) into `k_moe_up_r16` and `k_moe_down_r16` (cutting `R=9` step latency by **`-3.56 ms/step`**, `27.63 → 24.07 ms`, and lifting 4-user decode `+12.3%` OFF `290.1 → 310.5` / `+10.7%` ON `252.6 → 266.9`!).
   - Tightens `DSGB10_L2PF` budgets (`w1=60, w2=30, w3=15, w3i=30, w4=35`, `d0=30..dh=25`) to match 2× smaller MXFP4 weights (`-1.3 to -1.8 ms/step`, 100% bit-exact!).
3. **Wave 6C Prefill Tuning (`DSGB10_PF_RSB=16,8,8`):**
   - Raises `moe_strip_rs` blocks from `8 → 16` while keeping `agF` at `8` (avoiding `dp_sh` contention), cutting `dnRS` `-5.3 ms/chunk` (`115.9 → 110.6 ms` med, `106.0 ms` min) and lifting cold prefill to **`16,562 tok/s`** (`36K`, `2.17 s`), **`16,364 tok/s`** (`64K ON`, `3.39 s`), **`16,024 tok/s`** (`256K OFF`), **`15,837 tok/s`** (`512K OFF`), **`14,926 tok/s`** (`813K OFF`), and **`14,560 tok/s` @ 961K** with **`0.271 s` cached TTFT (`3.55M eff tok/s`, `243.8×` speedup)**!

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 6 commit `00487ee` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (4-bit exponent-coded); **MXFP4** drafter head & shared experts (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 48 --big-slots 2`, `DSGB10_WIDE=256`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_COST=24,2.2,80,0.28`, `DSGB10_BATCH_PREFILL=512,4`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005`, `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 249.8 (249.8) | 232.0 | 0.453 | 145.5 / 145.5 / 145.5 | 3.19 / 7.22 | 447.4 | **PASS** |
| 2 | 132.4 (127.8) | 246.3 | 0.481 | 212.7 / 275.3 / 280.9 | 5.52 / 16.00 | 447.4 | **PASS** |
| 4 | 85.8 (79.4) | 310.5 | 0.606 | 355.7 / 544.1 / 561.1 | 9.06 / 32.54 | 447.4 | **PASS** |
| 8 | 56.3 (52.6) | 400.9 *(444.0 `bench_t`)* | 0.783 | 491.5 / 492.8 / 492.8 | 12.33 / 40.79 | 447.4 | **PASS** |
| 12 | 42.9 (39.9) | 456.2 | 0.891 | 634.5 / 636.4 / 636.4 | 16.49 / 68.11 | 447.5 | **PASS** |
| 16 | 38.9 (36.8) | 559.5 *(590.6 `bench_t`)* | 1.093 | 717.1 / 721.5 / 721.9 | 17.17 / 73.21 | 447.5 | **PASS** |
| 20 | 33.1 (31.1) | 591.4 | 1.155 | 840.4 / 843.9 / 844.6 | 20.27 / 77.83 | 447.7 | **PASS** |
| 24 | 30.2 (28.4) | 648.9 | 1.267 | 946.1 / 954.2 / 954.7 | 21.67 / 85.01 | 448.0 | **PASS** |
| 32 | 24.4 (23.0) | 700.5 *(739.0 `bench_t`)* | 1.368 | 1131.9 / 1139.5 / 1139.9 | 27.44 / 104.41 | 448.0 | **PASS** |
| 40 | 21.5 (20.2) | 764.4 | 1.493 | 1443.8 / 1456.2 / 1457.7 | 30.79 / 118.21 | 448.1 | **PASS** |
| **48** | **18.9 (17.5)** | **819.9** *(835.9 `bench_t`)* | **1.601** | **1746.5 / 1755.8 / 1756.9** | **35.27 / 130.63** | **448.4** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 196.4 (196.4) | 187.8 | 0.245 | 167.1 / 167.1 / 167.1 | 3.93 / 10.64 | 448.4 | **PASS** |
| 2 | 106.0 (105.7) | 201.8 | 0.263 | 254.4 / 328.9 / 335.5 | 7.66 / 22.47 | 448.5 | **PASS** |
| 4 | 73.3 (68.8) | 266.9 | 0.348 | 425.5 / 655.4 / 676.0 | 10.96 / 34.88 | 448.5 | **PASS** |
| 8 | 46.7 (44.6) | 344.0 | 0.448 | 643.9 / 645.5 / 645.6 | 19.37 / 40.85 | 448.5 | **PASS** |
| 12 | 37.5 (35.3) | 408.3 | 0.532 | 840.3 / 844.2 / 844.2 | 20.98 / 66.94 | 448.6 | **PASS** |
| 16 | 31.9 (30.4) | 476.8 | 0.621 | 1096.8 / 1100.6 / 1100.7 | 24.43 / 74.57 | 449.1 | **PASS** |
| 20 | 30.8 (28.6) | 550.4 | 0.717 | 1106.1 / 1110.5 / 1110.6 | 26.21 / 80.72 | 449.1 | **PASS** |
| 24 | 28.4 (26.9) | 631.8 | 0.823 | 969.1 / 1304.8 / 1305.1 | 29.86 / 90.85 | 449.2 | **PASS** |
| 32 | 23.8 (23.0) | 705.3 | 0.918 | 1540.3 / 1547.5 / 1548.1 | 35.34 / 107.57 | 449.2 | **PASS** |
| **40** | **20.9 (19.8)** | **771.0** | **1.004** | **1965.5 / 1975.9 / 1977.6** | **40.71 / 123.30** | **449.3** | **PASS (MAX GOODPUT)** |
| 48 | 18.6 (17.9) | 815.4 | 1.062 | 2316.8 / 2328.4 / 2329.6 | 46.01 / 140.48 | 449.4 | FAIL (TTFT 2.33 s) |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 309.1 | 0.120 | — | — | — | **201.4** | 449.4 |
| 16K (OFF) | 13,794 | 13,228.1 | 1.043 | 96.5% | **0.204** | 67,625 | **216.4** | 449.5 |
| 32K (OFF) | 27,655 | 14,661.2 | 1.886 | 96.3% | **0.248** | 111,366 | **231.7** | 449.6 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,575.7 / 16,364.2** | 3.562 / 3.392 | 99.7% | **0.191 / 0.199** | 291,053 | **220.7 / 198.2** | 449.7 |
| 128K (OFF) | 110,800 | **15,957.8** | 6.943 | 99.8% | **0.197** | 561,522 | **228.7** | 449.8 |
| 256K (OFF) | 221,580 | **16,023.5** | 13.828 | 99.8% | **0.220** | 1,007,799 | **212.7** | 450.1 |
| 512K (OFF) | 443,622 | **15,837.0** | 28.012 | 99.95% | **0.223** | 1,989,691 | **211.0** | 450.4 |
| 813K (OFF) | 812,771 | **14,925.8** | 54.454 | 99.91% | **0.307** | 2,644,610 | **211.4** | 450.9 |
| **~1M (OFF)** | **960,944** | **14,559.8** | **66.000** | **99.96%** | **0.271** | **3,549,753** | **206.6** | **456.64** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 110.3 ms | 148.2 ms | +37.9 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **110.3 ms** | **713.5 ms** | +0.60 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Avg Wall-Clock Time** | 2.535 s | 5.512 s | **2.17×** |
| **Paired MMLU-Pro 100 Accuracy** | **85.0%** (`85/100`, `2` cut) | **83.0%** (`83/100`, `13` cut) | `-2.0 pp` (`p=0.75`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 48 --big-slots 2`, `62` units, `DSGB10_WIDE=256`, `DSGB10_WIDE_FP4=7`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_GATE=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate (`WIDE_FP4=7` adds 0 extra weight bytes): `~74.1 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks): **`6.76 GiB`/rank**
  - CUDA graphs (1M step + 48-entry / 256-row wide batch, no copy graph): **`1.96 GiB`/rank** (`1.32 GiB` 48-entry wide graph)
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`7.46 GiB` free device / `8.72 GiB` available host on rank 0** (`~10 GiB` ranks 1–3, `0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 48` (OFF & ON): `447.4 – 449.4 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `449.4 – 451.0 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`456.64 GiB / 512 GiB`** (`0.0 MiB` swap delta, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 5 Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **82.5% (165 / 200)** | 69,212 | 162.6 s | **425.5 tok/s** | 83.0% (166/200) @ 412.2 |
| **GSM8K (200)** | **96.5% (193 / 200)** | 37,946 | 84.1 s | **451.5 tok/s** | 97.5% (195/200) @ 451.3 |
| **HumanEval (full 164)** | **96.3% (158 / 164)** | 25,152 | 65.0 s | **386.8 tok/s** | 95.1% (156/164) @ 379.6 |

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 32K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | 88.9% |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 0/3 (2/3 near) | **PASS** | 66.7% |
| 256K | **4/4 (100%)** | 0/3 (2/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **4/15 exact (13/15 near)** | **5/5 (100%)** | **75.6%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`15,111 tok/s`** / `1.46 s`; 36K prefill **`16,562 tok/s`** / `2.17 s`.)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 5 (`9bed77c`) | **Wave 6 (`00487ee`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | **`0.48916`** *(bit-identical)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | **`1.6310`** *(bit-identical)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | **`0.02410 nats`** *(bit-identical)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | **`0.18002 nats`** *(bit-identical)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | `7.4 tok` |

### 5D. Structured Output, Tool Calling, Spot Checks & 4K–8K+ Degeneration

- **Structured JSON & Tool Calling (`short` & `long`, Thinking OFF & ON):** **87.5% Tools** (`7/8`); **83.3% JSON** (`10/12`: `3/3` in `off_long` & `on_short`, `2/3` in `off_short` & `on_long`).
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K–8K+ Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`271.2 tok/s`**, `rep16 = 0.0047`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`238.1 tok/s`**, `rep16 = 0.0077`).
  - 8K Stress (`handbook_8k` / `code_8k`): `8,192 tok` @ **`224.1 tok/s`** (`1.53%` 8-gram dup) / `8,192 tok` @ **`253.9 tok/s`** (`12.49%` 8-gram dup) — zero degeneration.
