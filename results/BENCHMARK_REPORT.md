# 4× NVIDIA DGX Spark — Wave 8 Full Local Benchmark & IQ Report

**Date:** 2026-11-30  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 8 commit `4364327` (25 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 8 Engineering Highlights

Wave 8 (`4364327`) pushes **multi-user exact-argmax decode to `1,449.2 tok/s` OFF (`c=56`) / `1,425.6 tok/s` OFF & `1,156.0 tok/s` ON (`c=60`, `1,381.5–1,400.5 tok/s` `bench_t distinct 60`, `1,539–1,582 tok/s` `copies 60`) with Goodput SLO PASS at ALL 13 concurrency levels (`1 → 60` streams) on BOTH Thinking OFF AND Thinking ON**, unlocks **60-slot exact-solo `DSGB10_COPY=1` (`+62%` faster verbatim code edits & OpenAI `prediction` at `484.7–492.5 tok/s` for only `0.22 GiB` VRAM)**, **improves** single-user KL vs strictly lossless (**`0.0210 nats` prefill / `0.1766 nats` matched / `1.6181` PPL** vs `0.0241 / 0.1800 / 1.6310` in Waves 5–7B), preserves **0 DSML leaks / 0 invalid JSON** (`DSGB10_DSML_EXACT=1`), and runs **`202.7 tok/s`** decode at **`961K` context** with **`0.0 MiB` swap**:

1. **Single-Read Tiled BF16X LM-Head GEMM (`DSGB10_HEAD_GEMM=1`, `k_gemm_bf16x_head`):**
   - 64 vocab columns per CTA (8 warps, `wk=1`), cooperative double-buffered `sA[2][64][32]`, reading the 255 MB coded LM head weights **once** for any `32 <= M <= 576` (eliminating the 256-row split and launching 4× fewer CTAs than `k_gemv16_rg`).
   - Verified **`0.000e+00`** bit diff vs `gemv_bf16_norm_rows` and 16-row reference on `M=32, 64, 128` (`5.4e-5` rel from 1-ULP RMSNorm rounding on `M=256..480`), lifting `c=32/48/60` by **`+26–42 tok/s`** (`-2.3 to -5.1 ms/step` at `R=320`).
2. **1-Read 320-Thread `D=5120` RMSNorm (`k_rmsnorm_5120`):**
   - Caches `2× uint4 = 16 bf16/thread` in registers, halving `x` DRAM reads on every `D=5120` norm (`0` bit diffs `M=1..16`, `<= 1` BF16 ULP `0.0006%` on `M=64..480`).
3. **Stream-Overlapped Column-Strip Wide Bulk AR+HC (`ops::allreduce_bulk_hc_strip`, `DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_PIPE_BLOCKS=12`):**
   - Splits wide FFN MoE down+combine into 2 column strips (`2,560` cols each) on `R >= 64`, overlapping strip 0's fused bulk all-reduce + `hc_post_pre` on stream `sa` with strip 1's MoE compute on `st` (`-1.7 to -3.0 ms/step` at `R=288..320`; honors `DSGB10_WIDE_BF16RS=0` in `PROFILE=lossless`).
4. **60-Slot 1-Entry Exact-Solo Copy-Step CUDA Graph (`spec.cu`, `DSGB10_COPY=1`, `DSGB10_EXACT_SOLO=136`):**
   - Fixes `nbents = cg ? 1 : sp.bents` (and guards `S == 1 && in.sess_on[0]` + `cudaGraphUpload`), cutting the 60-slot copy-step CUDA graph to **10,192 nodes / `0.22 GiB` VRAM** (built in `0.2 s`).
   - Boosts verbatim file rewrites and OpenAI `prediction` by **`+62%`** (`305.0 → 484.7–492.5 tok/s`, full 3.8K verbatim edit bit-exact in `7.82 s`) with zero impact on non-copy `c=1`, `c=60`, or `961K` context (`0.0 MiB` swap).
5. **Opt-In Small-M Prefill & DSML Knobs Kept Exact by Default:**
   - Controlled A/B testing showed `DSGB10_PF_REPLAY_FP4=0`, `DSGB10_PF_FUSE_STRIPS=0`, and `DSGB10_DSML_PRUNE_MINK=6` (exact `kTopK`) are strictly superior on KL (`0.0210` vs `0.0345` nats), incremental/packed prefill latency (`184.6 ms` / `619.2 ms`), and tool-calling reliability (`0` leaks), so all three remain exact/OFF by default and opt-in for specialized tuning.

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 8 commit `4364327` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (single-read tiled BF16X GEMM `M=32..576`); **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_BATCH_PREFILL_PACKED=1` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 60 --big-slots 1`, `DSGB10_WIDE=480`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_PIPE_BLOCKS=12`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_WIDE_COST=24,2.2,80,0.12`, `DSGB10_WIDE_ATTN_SPLITS=1`, `DSGB10_WIDE_BF16RS=1`, `DSGB10_HEADG=2`, `DSGB10_BATCH_PREFILL=512,4`, `DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`, `DSGB10_DSML_EXACT=1`, `DSGB10_COPY=1`, `DSGB10_COPY_ROWS=64`, `DSGB10_COPY_SHARED=0`, `DSGB10_COPY_ENTER=32`, `DSGB10_COPY_SW=1`, `DSGB10_COPY_DELTA=1`, `DSGB10_EXACT_SOLO=136`, `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005` (`c=1` only; `RELAX_BATCH=0`), `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 257.5 (257.5) | 237.3 | 0.464 | 156.8 / 156.8 / 156.8 | 3.30 / 7.48 | 452.5 | **PASS** |
| 2 | 130.4 (130.2) | 242.3 | 0.473 | 216.8 / 278.6 / 284.0 | 5.56 / 15.89 | 452.3 | **PASS** |
| 4 | 86.8 (83.3) | 318.0 | 0.621 | 292.4 / 292.9 / 292.9 | 9.07 / 33.10 | 452.0 | **PASS** |
| 8 | 68.3 (66.0) | 505.2 *(476.9 `bench_t`)* | 0.987 | 344.6 / 345.6 / 345.6 | 10.43 / 31.81 | 451.9 | **PASS** |
| 12 | 56.2 (52.0) | 600.9 | 1.174 | 390.3 / 392.1 / 392.2 | 12.44 / 36.96 | 451.8 | **PASS** |
| 16 | 51.0 (49.0) | 763.7 *(701.9 `bench_t`)* | 1.492 | 277.6 / 280.4 / 280.5 | 14.08 / 41.05 | 451.8 | **PASS** |
| 20 | 49.1 (46.1) | 893.5 | 1.745 | 363.2 / 368.4 / 368.6 | 15.33 / 45.15 | 451.8 | **PASS** |
| 24 | 45.2 (42.5) | 988.4 | 1.931 | 397.2 / 404.4 / 404.8 | 16.34 / 47.59 | 451.8 | **PASS** |
| 32 | 37.7 (35.9) | **1,111.7** *(1,028.3 `bench_t`)* | 2.171 | 483.6 / 490.0 / 490.5 | 19.18 / 56.91 | 451.8 | **PASS** |
| 40 | 34.0 (32.1) | **1,239.1** | 2.420 | 591.8 / 598.1 / 599.4 | 21.78 / 64.22 | 451.8 | **PASS** |
| 48 | 30.8 (28.9) | **1,346.1** *(1,262.1 `bench_t`)* | 2.629 | 576.6 / 586.2 / 587.0 | 23.60 / 70.39 | 451.9 | **PASS** |
| **56** | **28.4 (26.7)** | **1,449.2** *(1,358.4 `bench_t`)* | **2.830** | **640.6 / 651.5 / 652.7** | **25.70 / 75.94** | **451.9** | **PASS (PEAK GOODPUT)** |
| **60** | **26.3 (24.5)** | **1,425.6** *(1,381.5–1,400.5 `bench_t` / 1,539–1,582 copies)* | **2.784** | **657.3 / 669.9 / 671.7** | **27.38 / 80.65** | **451.9** | **PASS (MAX CONCURRENCY)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 209.4 (209.4) | 199.2 | 0.259 | 177.1 / 177.1 / 177.1 | 3.83 / 8.32 | 451.9 | **PASS** |
| 2 | 106.2 (104.1) | 203.2 | 0.265 | 257.6 / 332.1 / 338.7 | 7.52 / 22.87 | 451.9 | **PASS** |
| 4 | 73.9 (71.5) | 275.9 | 0.359 | 387.2 / 387.6 / 387.6 | 11.26 / 35.48 | 451.9 | **PASS** |
| 8 | 51.2 (49.3) | 382.9 | 0.499 | 454.9 / 457.5 / 457.6 | 17.57 / 51.47 | 452.0 | **PASS** |
| 12 | 47.0 (43.6) | 515.6 | 0.671 | 296.0 / 298.1 / 298.3 | 16.42 / 61.75 | 452.0 | **PASS** |
| 16 | 42.0 (39.2) | 616.9 | 0.803 | 359.8 / 362.5 / 363.5 | 18.32 / 70.05 | 452.1 | **PASS** |
| 20 | 37.9 (36.0) | 705.6 | 0.919 | 414.1 / 418.1 / 418.3 | 20.13 / 76.65 | 452.1 | **PASS** |
| 24 | 34.4 (33.0) | 776.5 | 1.011 | 467.1 / 472.3 / 472.9 | 22.25 / 82.27 | 452.1 | **PASS** |
| 32 | 29.6 (28.1) | 883.9 | 1.151 | 530.4 / 536.6 / 537.5 | 25.62 / 96.17 | 452.2 | **PASS** |
| 40 | 26.1 (24.7) | 969.6 | 1.262 | 613.3 / 621.2 / 621.3 | 28.91 / 111.07 | 452.2 | **PASS** |
| 48 | 23.8 (22.8) | **1,072.1** | 1.396 | 720.7 / 729.5 / 731.2 | 31.29 / 119.00 | 452.2 | **PASS** |
| 56 | 21.7 (20.7) | **1,135.0** | 1.478 | 795.5 / 807.7 / 808.4 | 34.62 / 130.22 | 452.4 | **PASS** |
| **60** | **20.8 (19.7)** | **1,156.0** | **1.505** | **845.0 / 856.3 / 858.0** | **36.75 / 135.85** | **452.4** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 289.7 | 0.128 | — | — | — | **199.4** | 452.4 |
| 16K (OFF) | 13,794 | 13,493.2 | 1.022 | 96.5% | **0.206** | 66,970 | **209.5** | 452.4 |
| 32K (OFF) | 27,655 | 14,436.0 | 1.916 | 96.3% | **0.255** | 108,669 | **231.3** | 452.5 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,544.2 / 16,278.8** | 3.569 / 3.410 | 99.7% | **0.193 / 0.194** | 287,252 | **184.5 / 192.9** | 452.7 |
| 128K (OFF) | 110,800 | **15,592.5** | 7.106 | 99.8% | **0.197** | 561,966 | **204.0** | 452.8 |
| 256K (OFF) | 221,580 | **15,990.6** | 13.857 | 99.8% | **0.220** | 1,005,227 | **226.8** | 453.1 |
| 512K (OFF) | 443,622 | **15,664.8** | 28.320 | 99.95% | **0.222** | 1,996,930 | **208.6** | 453.5 |
| 813K (OFF) | 812,771 | **14,780.7** | 54.989 | 99.91% | **0.298** | 2,726,064 | **205.7** *(219.8 cached)* | 454.0 |
| **~1M (OFF)** | **960,944** | **14,525.4** | **66.156** | **99.96%** | **0.280** | **3,429,304** | **202.7** *(199.9 cached)* | **460.79** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 120.8 ms | 157.6 ms | +36.8 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **120.8 ms** | **961.6 ms** | +0.84 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `571.2` | `878.8` / `81.0` | +878.8 think tok |
| **Solo Avg Wall-Clock Time** | 2.635 s | 5.458 s | **2.07×** |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `2` cut) | **85.0%** (`85/100`, `7` cut) | `+1.0 pp` (`p=1.000`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 60 --big-slots 1`, `67` units, `DSGB10_WIDE=480`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_COPY=1` exact-solo `0.22 GiB`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate: `~74.1 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks): **`6.69 GiB`/rank**
  - CUDA graphs (1M step + 60-entry / 480-row wide batch + 1-entry exact-solo copy graph `0.22 GiB`): **`2.42 GiB`/rank**
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`~5.24 GiB` free device / `~7.31 GiB` available host on rank 0** (`~9 GiB` ranks 1–3, `0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 60` (OFF & ON): `451.8 – 452.5 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `452.4 – 454.0 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`460.79 GiB / 512 GiB`** (`0.0 MiB` swap delta across all 4 Sparks, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF, Exact Batch Argmax)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 7B Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **81.5% (163 / 200)** | 69,882 | 149.2 s | **468.4 tok/s** | 83.0% (166/200) @ 476.7 |
| **GSM8K (200)** | **97.5% (195 / 200)** | 37,884 | 71.0 s | **533.8 tok/s** | 97.5% (195/200) @ 545.1 |
| **HumanEval (full 164)** | **95.7% (157 / 164)** *(2/2 clean runs)* | 25,741 | 49.0 s | **525.6 tok/s** | 95.7% (157/164) @ 541.5 |

*(Paired MMLU-Pro 100: **84.0% OFF / 85.0% ON**, `p=1.000`. Standalone GPU unit tests: `spec_batch_test` = `22,580,392` checks / `0` failed; `gemm_bf16x_head` vs `gemv_bf16_norm_rows` & 16-row ref = `0.000e+00` diff on `M=32, 64, 128`, `5.4e-5` rel on `M=256..480`; `k_rmsnorm_5120` = `0` bit diffs `M=1..16`, `<= 1` BF16 ULP `M=64..480`.)*

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 32K | **4/4 (100%)** | 2/3 (2/3 near) | **PASS** | **88.9%** |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 256K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **5/15 exact (14/15 near)** | **5/5 (100%)** | **77.8%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`15,571 tok/s`**; 36K prefill **`16,611 tok/s`** (`2.17 s`).)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 7B (`8fdcb2b`) | **Wave 8 (`4364327`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | **`0.48124`** *(improved)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | **`1.6181`** *(improved)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | **`0.02097 nats`** *(improved)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | **`0.17658 nats`** *(improved)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | **`7.9 tok`** *(improved)* |

### 5D. Structured Output, Tool Calling, `COPY=1` File Edits, Spot Checks & 4K Degeneration

- **Structured JSON & Tool Calling (`DSGB10_DSML_EXACT=1`):**
  - Full-suite cells: **100% Tools** (`8/8`); **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` in `off_short`).
  - Wave 8 Multi-Mode Tool-Calling Stress (64 calls across `c=1 T=0.0`, `c=1 T=0.26`, `c=16 OFF`, `c=16 ON`): **`0 / 64` leaked DSML, `0 / 64` invalid JSON** (`16/16` across all OFF modes; `14/16` `c=16 ON`, `0` leaks) — preserving Wave 7C's **`0 / 764` BFCL v3** leak guarantee.
- **`COPY=1` Exact-Solo Verbatim File Edit & OpenAI `prediction` (`DSGB10_EXACT_SOLO=136`):**
  - 3.8K-token Python file single-line edit (`pt=3,836`, `ct=3,789`): **`484.7 tok/s` end-to-end (`7.82 s`, `492.5 tok/s` pure decode, `+62%` vs `305.0 tok/s` `COPY=0`)** with **100% bit-exact verbatim output** (`ch22=True`, `ch44=True`, exact `44× 0.25` / `1× 0.50` counts) and 5/5 echo-diverge-re-echo stress passes.
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`242.4 tok/s`**, `rep16 = 0.0012`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`244.8 tok/s`**, `rep16 = 0.0060`).
