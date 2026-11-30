# 4× NVIDIA DGX Spark — Wave 7B Full Local Benchmark & IQ Report

**Date:** 2026-11-30  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 7B commit `8fdcb2b` (23 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 7B Engineering Highlights

Wave 7B shatters **1,400+ tok/s aggregate multi-user decode (`1,404.6 tok/s` OFF / `1,139.4 tok/s` ON across 60 concurrent streams — `+34.1%` OFF and `+46.1%` ON Goodput vs Wave 7A!) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) and Goodput SLO PASS at ALL 13 concurrency levels (`1 → 60` streams) for BOTH Thinking OFF AND Thinking ON**, while cutting 60-stream burst TTFT p95 by **2.75–2.84× (`1.84 → 0.67 s` OFF, `2.48 → 0.87 s` ON)**, keeping single-user KL vs strictly lossless **100.0% bit-identical to Waves 5–7A** (`0.0241 nats` prefill / `0.1800 nats` matched decode), hitting **new highs across all three IQ benchmarks** (`83.0%` MMLU-Pro, `97.5%` GSM8K, `95.7%` HumanEval), and running `204.3 tok/s` decode at `961K` context with `0.0 MiB` swap:

1. **Wave 7B-1 (`d1f4247`) — Packed Multi-Session Prefill (`kCmdBatchPrefill`, 2.75–2.84× Faster Burst TTFT):**
   - Adds `Model::prefill_batch`, `kCmdBatchPrefill = 22`, `attn::kv_write_packed`, and optional `seg_base` in `prefill_attn.cu` (`DSGB10_BATCH_PREFILL_PACKED=1` default when `N >= 2 && total_tok >= 768 && max_len <= 128`), routing coalesced short-prompt bursts through the fast Blackwell prefill path (`488T` MXFP4 MoE + `wo_b`, `244T` FP8 `wo_a`) instead of per-token `batch_tf_loop`.
   - Cuts 60-stream burst TTFT p95 from **`1.836 s → 0.668 s`** (Thinking OFF, **2.75× faster**) and **`2.478 s → 0.871 s`** (Thinking ON, **2.84× faster**), bringing **48, 56, and 60 streams Thinking ON** comfortably under the `2.0 s` TTFT / `15 tok/s` Goodput SLO!
2. **Wave 7B-2 (`8fdcb2b`) — Profile-Guided Wide-Decode Kernel Suite (`+34.1%` 60u OFF / `+46.1%` ON Goodput):**
   - Driven by live `nsys` + `specprof.py` profiling of `c=60` (`R=288–320`, `201.6–213.7 ms/step`), eliminates every major non-MoE bottleneck in wide decode:
     1. **Adaptive wide `sparse_attn` splits + empty compressed-KV block skip (`DSGB10_WIDE_ATTN_SPLITS=1`):** Uses `splits=1` for `R >= 48` and `(96+R-1)/R` for `17..47` (unchanged for `R <= 16`), eliminating `attn_combine_kernel` (`18.9 ms`) and 10× Q/scratch DRAM traffic (`43.5 ms → ~5 ms`), verified **0 / 1,572,864 bit diffs** vs `splits=10`.
     2. **Multi-CTA OEA router (`k_oea_zero` + `k_oea_pass1` + `k_oea_pass2`):** Replaces the serial 1-CTA `k_router_topk_oea` (`10.4 ms` excl / `13.7 ms` busy → `~0.4 ms`) using static `__device__ uint32_t g_oea_cmask[16]` for `M > 32` (CUDA-graph safe and deterministic).
     3. **Skip decode-only `l2pf` + `join(sc)` on wide steps (`R > 16`):** Saves `-4.1 ms/step` exclusive time, bit-exact.
     4. **Vectorized 4-col `hc_post_pre_kernel`:** Verified **0 / 4,915,200 bit diffs** vs separate `hc_post` + `hc_pre`.
     5. **Fused 32-SM `ops::allreduce_bulk_hc` (`DSGB10_WIDE_AR_BLOCKS=32`) + BF16-wire reduce-scatter (`DSGB10_WIDE_BF16RS=1`):** Fuses `hc_post_pre` into `gather` (eliminating 80 kernel launches and `~525 MB/step` of `sub` DRAM round-trips) and halves RS wire bytes so up to `409` rows fit in a **single** 4 MiB chunk instead of 2; also enables `comm::allreduce_bulk_f32_bf16_wire` in `RingComm::all_reduce` (100% output-lossless drafter).
     6. **Single-read `markov_wide_kernel`:** 505 CTAs read `mhead`/`mscale` once across all `n <= 60` entries (`60×` less DRAM traffic, `-1.9 ms/step`).
     7. **Parallel 64-thread `k_spec_gate_batch_all`:** 2-warp reduction + writes only `ops::kSessTok` tokens instead of `kMaxRows=480` (`-0.85 ms/step`, bit-exact).

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 7B commit `8fdcb2b` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (single-read 4-bit exponent-coded `G=5..16`); **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_BATCH_PREFILL_PACKED=1` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 60 --big-slots 1`, `DSGB10_WIDE=480`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_WIDE_COST=24,2.2,80,0.12`, `DSGB10_WIDE_ATTN_SPLITS=1`, `DSGB10_WIDE_BF16RS=1`, `DSGB10_WIDE_AR_BLOCKS=32`, `DSGB10_HEADG=2`, `DSGB10_BATCH_PREFILL=512,4`, `DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005` (`c=1` only; `RELAX_BATCH=0`), `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 247.9 (247.9) | 229.7 | 0.449 | 151.7 / 151.7 / 151.7 | 3.39 / 7.87 | 452.1 | **PASS** |
| 2 | 136.3 (133.5) | 248.0 | 0.484 | 215.9 / 278.1 / 283.6 | 5.35 / 15.09 | 452.1 | **PASS** |
| 4 | 89.4 (84.3) | 321.4 | 0.628 | 294.9 / 295.7 / 295.7 | 9.06 / 33.36 | 452.1 | **PASS** |
| 8 | 68.5 (65.8) | 504.5 *(484.0 `bench_t`)* | 0.985 | 333.8 / 335.1 / 335.3 | 10.52 / 31.09 | 452.2 | **PASS** |
| 12 | 57.7 (52.4) | 604.6 | 1.181 | 399.1 / 401.4 / 401.7 | 12.65 / 36.78 | 452.3 | **PASS** |
| 16 | 52.7 (50.0) | 777.9 *(705.1 `bench_t`)* | 1.519 | 300.1 / 302.8 / 303.3 | 14.06 / 40.41 | 452.4 | **PASS** |
| 20 | 47.6 (45.4) | 881.3 | 1.721 | 343.2 / 347.2 / 348.0 | 15.42 / 46.02 | 452.4 | **PASS** |
| 24 | 44.0 (41.6) | 969.0 | 1.893 | 392.1 / 397.5 / 398.2 | 16.66 / 48.57 | 452.3 | **PASS** |
| 32 | 37.5 (35.8) | **1,108.7** *(997.8 `bench_t`)* | 2.165 | 486.4 / 493.8 / 494.9 | 19.43 / 57.59 | 452.4 | **PASS** |
| 40 | 33.2 (31.8) | **1,226.5** | 2.395 | 585.2 / 594.9 / 595.6 | 22.27 / 65.36 | 452.4 | **PASS** |
| 48 | 29.9 (28.3) | **1,315.0** *(1,225.6 `bench_t`)* | 2.568 | 584.8 / 594.1 / 595.0 | 24.21 / 71.72 | 452.4 | **PASS** |
| 56 | 27.4 (25.9) | **1,404.4** *(1,300.3 `bench_t`)* | 2.743 | 636.0 / 645.3 / 646.2 | 26.30 / 77.71 | 452.4 | **PASS** |
| **60** | **25.5 (24.1)** | **1,404.6** *(1,335.1–1,351.1 `bench_t`)* | **2.743** | **657.5 / 668.2 / 668.8** | **28.28 / 83.89** | **452.5** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 223.2 (223.2) | 211.8 | 0.276 | 172.7 / 172.7 / 172.7 | 3.61 / 8.03 | 452.5 | **PASS** |
| 2 | 109.0 (107.7) | 210.5 | 0.274 | 256.7 / 330.6 / 337.2 | 7.29 / 23.01 | 452.4 | **PASS** |
| 4 | 73.3 (70.0) | 270.5 | 0.352 | 383.7 / 384.2 / 384.2 | 11.31 / 35.60 | 452.4 | **PASS** |
| 8 | 54.1 (51.9) | 403.1 | 0.525 | 450.6 / 451.3 / 451.4 | 14.26 / 50.62 | 452.5 | **PASS** |
| 12 | 46.9 (43.7) | 515.0 | 0.671 | 311.7 / 314.8 / 315.3 | 16.42 / 62.97 | 452.6 | **PASS** |
| 16 | 41.6 (39.7) | 622.4 | 0.810 | 396.6 / 399.4 / 399.6 | 18.51 / 68.68 | 452.6 | **PASS** |
| 20 | 37.5 (36.1) | 707.9 | 0.922 | 419.0 / 422.6 / 422.6 | 20.44 / 76.22 | 452.6 | **PASS** |
| 24 | 34.3 (32.1) | 755.6 | 0.984 | 485.0 / 489.6 / 490.2 | 22.43 / 83.78 | 452.7 | **PASS** |
| 32 | 29.1 (27.8) | 873.7 | 1.138 | 524.3 / 528.8 / 529.4 | 26.02 / 97.32 | 452.7 | **PASS** |
| 40 | 26.1 (24.9) | 974.5 | 1.269 | 638.1 / 645.2 / 645.8 | 29.34 / 109.66 | 452.8 | **PASS** |
| 48 | 23.3 (22.4) | **1,053.1** | 1.371 | 722.9 / 735.4 / 735.6 | 32.29 / 119.85 | 452.8 | **PASS** |
| 56 | 21.2 (20.3) | **1,113.4** | 1.450 | 782.5 / 794.9 / 796.8 | 35.21 / 134.11 | 452.9 | **PASS** |
| **60** | **20.7 (19.4)** | **1,139.4** | **1.484** | **858.3 / 871.5 / 873.0** | **37.44 / 138.56** | **452.9** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 289.9 | 0.128 | — | — | — | **216.6** | 452.9 |
| 16K (OFF) | 13,794 | 13,569.3 | 1.017 | 96.5% | **0.206** | 66,786 | **203.3** | 453.0 |
| 32K (OFF) | 27,655 | 13,936.4 | 1.984 | 96.3% | **0.254** | 108,986 | **186.0** | 453.1 |
| 64K (OFF / ON) | 55,477 / 55,502 | **16,232.5 / 16,192.1** | 3.418 / 3.428 | 99.7% | **0.191 / 0.192** | 291,063 | **206.9 / 197.3** | 453.2 |
| 128K (OFF) | 110,800 | **15,478.1** | 7.159 | 99.8% | **0.198** | 560,641 | **213.6** | 453.3 |
| 256K (OFF) | 221,580 | **16,177.7** | 13.697 | 99.8% | **0.218** | 1,014,314 | **201.8** | 453.5 |
| 512K (OFF) | 443,622 | **15,807.3** | 28.064 | 99.95% | **0.218** | 2,037,740 | **194.5** | 453.9 |
| 813K (OFF) | 812,771 | **14,871.6** | 54.652 | 99.91% | **0.295** | 2,752,611 | **194.1** | 454.3 |
| **~1M (OFF)** | **960,944** | **14,562.0** | **65.990** | **99.96%** | **0.275** | **3,497,200** | **204.3** *(188.8 cached)* | **460.83** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 118.9 ms | 156.7 ms | +37.8 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **118.9 ms** | **721.3 ms** | +0.60 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Avg Wall-Clock Time** | 2.546 s | 5.529 s | **2.17×** |
| **Paired MMLU-Pro 100 Accuracy** | **86.0%** (`86/100`, `3` cut) | **83.0%** (`83/100`, `10` cut) | `-3.0 pp` (`p=0.508`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 60 --big-slots 1`, `67` units, `DSGB10_WIDE=480`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_GATE=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate (Wave 7B kernels reuse existing scratch with zero extra weight VRAM): `~74.1 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks): **`6.69 GiB`/rank**
  - CUDA graphs (1M step + 60-entry / 480-row wide batch, no copy graph): **`2.20 GiB`/rank**
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`~6.2 GiB` free device / `~7.5 GiB` available host on rank 0** (`~9 GiB` ranks 1–3, `0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 60` (OFF & ON): `452.1 – 452.9 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `452.9 – 454.4 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`460.83 GiB / 512 GiB`** (`0.0 MiB` swap delta across all 4 Sparks, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF, Exact Batch Argmax)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 7A Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **83.0% (166 / 200)** | 69,377 | 145.5 s | **476.7 tok/s** | 81.5% (163/200) @ 435.3 |
| **GSM8K (200)** | **97.5% (195 / 200)** | 38,288 | 70.2 s | **545.1 tok/s** | 96.5% (193/200) @ 476.8 |
| **HumanEval (full 164)** | **95.7% (157 / 164)** *(3/3 runs)* | 27,335 | 50.5 s | **541.5 tok/s** | 95.1% (156/164) @ 403.7 |

*(Paired MMLU-Pro 100: **86.0% OFF / 83.0% ON**, `p=0.508`. Standalone unit tests: `spec_batch_test` = `22,580,392` checks / `0` failed; `sparse_attn splits=1 vs 10` = `0 / 1,572,864` bit diffs; `hc_post_pre` = `0 / 4,915,200` bit diffs; `router_topk_oea` `M=192` `det_diff=0`.)*

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 0/3 (2/3 near) | **PASS** | 66.7% |
| 32K | **4/4 (100%)** | 2/3 (2/3 near) | **PASS** | **88.9%** |
| 64K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| 128K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| 256K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **4/15 exact (13/15 near)** | **5/5 (100%)** | **75.6%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`15,589 tok/s`**; 36K prefill **`16,619 / 16,466 / 16,548 tok/s`**.)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 7A (`264ac5b`) | **Wave 7B (`8fdcb2b`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | **`0.48916`** *(bit-identical)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | **`1.6310`** *(bit-identical)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | **`0.02410 nats`** *(bit-identical)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | **`0.18002 nats`** *(bit-identical)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | `7.4 tok` |

### 5D. Structured Output, Tool Calling, Spot Checks & 4K–8K+ Degeneration

- **Structured JSON & Tool Calling (`short` & `long`, Thinking OFF & ON) + Wave 7C (`bd141de`) BFCL v3 Verification:**
  - Full-suite cells: **100% Tools** (`8/8`); **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` in `off_short`).
  - Wave 7C (`bd141de`) **BFCL v3 (191 cases × 4 modes = 764 calls):** **`0 / 764` leaked DSML, `0 / 764` invalid JSON, `0 / 764` HTTP errors** (`c=1 T=0.0` `81.7%` [up from `77.0%` / `7` leaks], `c=1 T=0.26` `82.2%` [up from `78.0%` / `10` leaks], `c=16` OFF `83.8%`, `c=16` ON `84.3%` [`multiple` `92%`]).
  - Wave 7C **OpenAI/Agentic 12×5 diagnostic (`tool_choice` none/required/named, `response_format`, parallel, multi-turn, HTML/XML payloads, streaming & non-streaming, OFF/ON, `T=0` & `T=1`):** **`60 / 60 (100%)`** pass with zero `bench.py` non-tool decode regression (`174.9 prose / 245.5 code / 209.3 agentic / 284.1 json tok/s`).
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K–8K+ Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`270.2 tok/s`**, `rep16 = 0.0047`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`237.5 tok/s`**, `rep16 = 0.0077`).
  - 4× Concurrent 8K Stress: **4/4 PASS** (`25,436` tokens total @ `283.8 agg tok/s`, `0.03%–4.82%` 8-gram dup, `max_consec_line = 1` on all 4 streams).
