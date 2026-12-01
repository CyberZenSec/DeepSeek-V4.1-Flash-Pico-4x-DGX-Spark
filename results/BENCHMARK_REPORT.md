# 4× NVIDIA DGX Spark — Wave 9 Full Local Benchmark & IQ Report

**Date:** 2026-11-30  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 9 commits `ee83678` (Wave 9B) & `7cf112d` (Wave 9C) (27 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 9 Engineering Highlights

Wave 9 (`ee83678` + `7cf112d`) pushes **multi-user exact-argmax Goodput to `1,562.3 tok/s` OFF (`c=72`) & `1,289.3 tok/s` ON (`c=72`) (`1,454.4–1,472.0 tok/s` `bench_t distinct 72`, `1,655.5 tok/s` `copies 72`) with Goodput SLO PASS across ALL 16 concurrency levels (`1 → 72` streams) on BOTH Thinking OFF (`0.761 s` TTFT p95) AND Thinking ON (`0.989 s` TTFT p95 — sub-1 s p95 at 72 concurrent reasoning streams!)**, cuts **mixed-length (`121–898` tok) cold burst p99 TTFT by `6.64×` (`5,175 → 783 ms`)**, retains **72-slot exact-solo `DSGB10_COPY=1` (`484.6–509.6 tok/s` verbatim file edits, `0.22 GiB` VRAM)**, **bit-identical KL vs Wave 8 (`0.0210 nats` prefill / `0.1766 nats` matched / `1.6181` PPL)**, **`0` DSML leaks / `0` invalid JSON**, and **`194.1 tok/s` decode at `961K` context with `0.0 MiB` swap**:

1. **Wave 9B — 100%-Lossless Packed Multi-Session Burst Prefill up to `1024` Tokens (`ee83678`):**
   - Extends `Model::prefill_batch` (`kCmdBatchPrefill`) from `max_len <= 128` to **`max_len <= 1024`**, lowers `DSGB10_BATCH_PREFILL_MINTOK` from `768 → 384` (accelerating `c=8..12` bursts too), and adds automatic sub-batching `[b0, b1)` when `total_tok > prefill_cap()` (`8192`).
   - Adds per-slot compressed KV addressing (`c_cur`/`c_nxt` + `ckv.slot` in `issue_block` & `issue_block32` across all 3 prefill attention kernels), exact `k_fill_batch_topk` for `max_nc <= kIdxTopk` (`512`, covering `L=2..19` up to `1024` tokens and `L=20..39` up to `512` tokens), and exact per-row multi-session `attn::index_fused` on `L=20,24,28,32,36` for `513..1024` tokens (reusing disjoint `p.pool` scratch with `0` extra VRAM).
   - Guards parallel ring-wrap races (`seg_len[row] - p <= kRing` in `kv_write_packed_kernel` + tail-only `acc_pos_h` chunks in `accept_wide`).
   - **Measured wins:** 8-way mixed-length (`121–898` tok, `3,903` total) cold burst p99 TTFT **`5,175.1 → 782.7 ms` (`6.64×` faster)**, wall **`7.33 → 2.85 s` (`2.57×` faster)**, `5,067–6,471 tok/s` packed prefill (including `16 × 790`-tok = `12,627`-tok automatic sub-batched burst); `c=8` TTFT p95 **`-39%` OFF (`345.6 → 212.3 ms`) / `-44%` ON (`457.5 → 257.5 ms`)**; cold HumanEval 164 throughput **`+34.4%` (`423.9 → 569.8 tok/s`, `157/164 = 95.7%`)**; lossless 64-token parity verified across `116..953` tokens.
2. **Wave 9C — 72-Slot Concurrency with Zero-Overhead 128-Bit `ctl` & 128-Thread Gate (`7cf112d`):**
   - Scales `kMaxSlots = kMaxSess = kMaxEnts = kWideEnts = 72` (`--slots 72 --big-slots 1`, `1× 1M + 71× 128K = 79 <= kMaxUnits=80`) while keeping `kMaxRows = 480` (`72 × (1+5) = 432 <= 480` -> **0 extra wide CUDA graph switch bodies**, `3.81 GiB` free VRAM on rank 0 with `COPY=1` exact-solo `0.22 GiB` and `0.0 MiB` swap at `961K`).
   - Expands rank 0's control word to **128 bits** (`SampleOut::ctl` + `ctl_hi`) packed into the existing unused half of the 16-byte `kHdr` `uint4` (`0` extra wire bytes; slots `0..63` in `ctl`, slots `64..126` in `ctl_hi`, `kCtlPauseHi = 1ull << 63` in `ctl_hi` preventing `slot 63` collision) — verified live with simultaneous 72-slot cancel (slots `64..71`) + pause tests.
   - Upgrades `k_spec_gate_batch_all` to 4-warp 128-thread parallel reduction (`kMaxSess <= 128`, `spec_batch_test`: `25,138,178` checks, `0` failed) and calibrates lossless `DSGB10_WIDE_COST=24,2.2,70,0.24` (`+62.4 tok/s` ON @ `c=72`, `+77.8 tok/s` `copies 72`).
3. **Wave 9A (Tested & Reverted):** MXFP4×MXFP4 wide decode MoE (`k_moe_down_p_fp4`) and `DSGB10_DRAFT_MAXB=6` were benchmarked and cleanly reverted because wide decode MoE at `R=320` is weight-bandwidth bound (slower by ~2 ms/step and dropped MMLU-Pro/GSM8K by `-2.5 pp`), and `MAXB=5` outperformed `MAXB=6`.

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 9 commit `7cf112d` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (single-read tiled BF16X GEMM `M=32..576`); **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_BATCH_PREFILL=1024,4`, `DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`, `DSGB10_BATCH_PREFILL_PACKED=1` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 72 --big-slots 1`, `DSGB10_WIDE=480`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_PIPE_BLOCKS=12`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_WIDE_COST=24,2.2,70,0.24`, `DSGB10_WIDE_ATTN_SPLITS=1`, `DSGB10_WIDE_BF16RS=1`, `DSGB10_HEADG=2`, `DSGB10_DSML_EXACT=1`, `DSGB10_COPY=1`, `DSGB10_COPY_ROWS=64`, `DSGB10_COPY_SHARED=0`, `DSGB10_COPY_ENTER=32`, `DSGB10_COPY_SW=1`, `DSGB10_COPY_DELTA=1`, `DSGB10_EXACT_SOLO=136`, `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005` (`c=1` only; `RELAX_BATCH=0`), `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 259.4 (259.4) | 239.3 | 0.467 | 152.2 / 152.2 / 152.2 | 3.31 / 5.99 | 458.3 | **PASS** |
| 2 | 127.3 (121.8) | 234.9 | 0.459 | 216.8 / 280.1 / 285.8 | 5.94 / 20.91 | 458.1 | **PASS** |
| 4 | 86.1 (83.1) | 317.1 | 0.619 | 292.3 / 292.8 / 292.9 | 9.36 / 31.87 | 457.9 | **PASS** |
| 8 | 68.3 (65.3) | 508.7 *(513.0 `bench_t`)* | 0.994 | 211.0 / 212.3 / 212.5 | 10.47 / 31.12 | 457.7 | **PASS** |
| 12 | 58.7 (55.7) | 651.5 | 1.273 | 241.9 / 244.2 / 244.7 | 11.88 / 35.77 | 457.6 | **PASS** |
| 16 | 54.1 (51.2) | 797.1 *(713.3 `bench_t`)* | 1.557 | 272.4 / 275.3 / 275.4 | 13.57 / 39.35 | 457.5 | **PASS** |
| 20 | 48.5 (45.4) | 882.8 | 1.724 | 331.4 / 334.3 / 334.4 | 15.13 / 44.52 | 457.5 | **PASS** |
| 24 | 44.5 (41.4) | 962.0 | 1.879 | 413.8 / 417.9 / 418.2 | 16.23 / 47.63 | 457.5 | **PASS** |
| 32 | 37.4 (35.1) | **1,086.6** *(1,037.1 `bench_t`)* | 2.122 | 484.7 / 490.2 / 491.5 | 18.87 / 55.61 | 457.5 | **PASS** |
| 40 | 34.5 (32.4) | **1,251.2** | 2.444 | 582.4 / 589.5 / 590.1 | 20.91 / 60.12 | 457.6 | **PASS** |
| 48 | 30.7 (28.6) | **1,329.1** *(1,260.8 `bench_t`)* | 2.596 | 591.6 / 601.3 / 601.8 | 23.28 / 66.47 | 457.6 | **PASS** |
| 56 | 27.5 (25.7) | **1,393.8** *(1,327.9 `bench_t`)* | 2.722 | 636.5 / 648.7 / 649.6 | 25.86 / 75.73 | 457.6 | **PASS** |
| 60 | 26.4 (24.6) | **1,429.5** *(1,390.4 `bench_t`)* | 2.792 | 663.9 / 679.0 / 679.1 | 27.00 / 77.46 | 457.6 | **PASS** |
| 64 | 25.9 (24.0) | **1,487.1** *(1,401.8 `bench_t`)* | 2.904 | 706.6 / 718.1 / 718.9 | 27.59 / 79.46 | 457.6 | **PASS** |
| 68 | 24.8 (22.9) | **1,509.1** *(1,403.5–1,428.3 `bench_t`)* | 2.947 | 727.0 / 739.4 / 740.9 | 28.50 / 83.11 | 457.6 | **PASS** |
| **72** | **23.9 (22.4)** | **1,562.3** *(1,454.4–1,472.0 `bench_t` / **1,655.5** copies)* | **3.051** | **745.2 / 760.5 / 762.8** | **30.25 / 84.94** | **457.6** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 202.0 (202.0) | 192.5 | 0.251 | 176.4 / 176.4 / 176.4 | 4.08 / 11.24 | 457.6 | **PASS** |
| 2 | 112.0 (110.2) | 210.1 | 0.274 | 255.1 / 329.2 / 335.8 | 7.06 / 22.75 | 457.6 | **PASS** |
| 4 | 72.7 (70.6) | 272.6 | 0.355 | 390.7 / 391.3 / 391.3 | 11.39 / 35.70 | 457.7 | **PASS** |
| 8 | 53.5 (51.6) | 406.2 | 0.529 | 256.4 / 257.5 / 257.5 | 14.26 / 53.91 | 457.7 | **PASS** |
| 12 | 45.1 (43.2) | 509.6 | 0.664 | 298.7 / 301.3 / 301.4 | 16.74 / 61.28 | 457.7 | **PASS** |
| 16 | 41.1 (39.9) | 626.8 | 0.816 | 364.7 / 367.9 / 368.0 | 18.45 / 68.45 | 457.8 | **PASS** |
| 20 | 38.2 (36.8) | 721.3 | 0.939 | 445.5 / 449.2 / 449.8 | 19.73 / 74.72 | 457.8 | **PASS** |
| 24 | 34.6 (33.2) | 781.9 | 1.018 | 484.0 / 488.5 / 489.2 | 22.02 / 80.54 | 457.8 | **PASS** |
| 32 | 29.9 (28.4) | 893.1 | 1.163 | 532.9 / 539.5 / 540.6 | 25.33 / 93.67 | 457.9 | **PASS** |
| 40 | 26.8 (25.7) | **1,005.8** | 1.310 | 633.1 / 642.2 / 642.9 | 29.81 / 102.18 | 457.9 | **PASS** |
| 48 | 24.3 (23.4) | **1,096.7** | 1.428 | 732.5 / 742.0 / 743.2 | 35.49 / 112.12 | 458.0 | **PASS** |
| 56 | 22.2 (21.1) | **1,157.8** | 1.508 | 798.4 / 809.7 / 811.4 | 39.06 / 121.09 | 458.0 | **PASS** |
| 60 | 21.2 (20.2) | **1,184.5** | 1.542 | 839.6 / 850.4 / 851.2 | 40.29 / 123.03 | 458.1 | **PASS** |
| 64 | 20.8 (19.8) | **1,233.5** | 1.611 | 868.2 / 882.3 / 884.8 | 41.20 / 128.64 | 458.2 | **PASS** |
| 68 | 19.6 (18.8) | **1,251.5** | 1.630 | 948.8 / 961.2 / 962.4 | 43.66 / 133.19 | 458.2 | **PASS** |
| **72** | **19.2 (18.3)** | **1,289.3** | **1.679** | **975.2 / 989.2 / 991.3** | **44.36 / 134.51** | **458.2** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 290.4 | 0.127 | — | — | — | **198.5** | 458.20 |
| 16K (OFF) | 13,794 | 13,920.4 | 0.991 | 96.5% | **0.204** | 67,522 | **196.6** *(216.5 cached)* | 458.27 |
| 32K (OFF) | 27,655 | 15,205.1 | 1.819 | 96.3% | **0.252** | 109,634 | **194.4** *(215.9 cached)* | 458.34 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,406.5 / 16,306.3** | 3.601 / 3.404 | 99.7% | **0.190 / 0.194** | 291,596 | **209.0 / 200.7** | 458.47 |
| 128K (OFF) | 110,800 | **15,401.4** | 7.194 | 99.8% | **0.199** | 555,889 | **209.6** | 458.63 |
| 256K (OFF) | 221,580 | **15,385.2** | 14.402 | 99.8% | **0.218** | 1,013,965 | **195.1** *(210.3 cached)* | 458.90 |
| 512K (OFF) | 443,622 | **15,695.8** | 28.264 | 99.95% | **0.225** | 1,970,757 | **205.2** | 459.26 |
| 813K (OFF) | 812,771 | **14,837.2** | 54.779 | 99.91% | **0.296** | 2,743,542 | **191.9** | 459.76 |
| **~1M (OFF)** | **960,944** | **14,538.2** | **66.098** | **99.96%** | **0.277** | **3,465,640** | **194.1** *(193.3 cached)* | **462.38** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 118.7 ms | 131.8 ms | +13.1 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **118.7 ms** | **941.4 ms** | +0.82 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `571.2` | `878.8` / `81.0` | +878.8 think tok |
| **Solo Avg Wall-Clock Time** | 2.632 s | 5.438 s | **2.07×** |
| **Paired MMLU-Pro 100 Accuracy** | **87.0%** (`87/100`, `2` cut) | **83.0%** (`83/100`, `14` cut) | `-4.0 pp` (`p=0.289`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 72 --big-slots 1`, `79/80` units, `DSGB10_WIDE=480`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_COPY=1` exact-solo `0.22 GiB`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate: `~74.1 GiB`/rank
  - KV pools (`79` units = `1× 1M + 71× 128K`, `+1.44 GiB` vs 60 slots) + Prefill buffers (`6.69 GiB`/rank)
  - CUDA graphs (1M step `0.54 GiB` + 72-entry / 480-row wide batch `1.62 GiB` + 1-entry exact-solo copy graph `0.22 GiB`): **`2.38 GiB`/rank** (0 extra wide bodies vs 60 slots)
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`~3.81 GiB` free device / `~5.87 GiB` available host on rank 0** (`~7 GiB` ranks 1–3, `0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 72` (OFF & ON): `457.5 – 458.3 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `458.2 – 459.9 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`462.38 GiB / 512 GiB`** (`0.0 MiB` swap across all 4 Sparks, `5.5–7.0 GiB` RAM available per node = `24.8 GiB` cluster headroom, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF, Exact Batch Argmax)

| Suite | Full-Suite Run (`7cf112d`) | Tokens | Wall Time | Aggregate Speed | Standalone Wave 9 Cold |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **82.0% (164 / 200)** | 78,397 | 152.6 s | **513.8 tok/s** | **82.5% (165 / 200)** in 143.0 s (`+6.2 s` faster vs W8) |
| **GSM8K (200)** | **97.0% (194 / 200)** | 37,110 | **66.8 s** | **555.7 tok/s** | **97.5% (195 / 200)** in 71.0 s |
| **HumanEval (full 164)** | **93.3% (153 / 164)** | 28,971 | 53.8 s | **538.1 tok/s** | **95.7% (157 / 164)** @ **`569.8 tok/s`** (`+34.4%` vs W8 `423.9 tok/s`) |

*(Paired MMLU-Pro 100: **87.0% OFF / 83.0% ON**, `p=0.289`. Unit & parity checks: `spec_batch_test` = `25,138,178` checks / `0` failed; 72-slot `ctl_hi` cancel [slots `64..71`] + `kCtlPauseHi` pause = `64/64 ok`, `8/8 cancelled`, late resumed; lossless 64-token parity verified across `116..953` tokens.)*

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 32K | **4/4 (100%)** | 2/3 (2/3 near) | **PASS** | **88.9%** |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| 256K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **4/15 exact (14/15 near)** | **5/5 (100%)** | **75.6%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`14,874 tok/s`**; 36K prefill **`16,418 tok/s`** (`2.19 s`).)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 7B (`8fdcb2b`) | Wave 8 (`4364327`) | **Wave 9 (`7cf112d`)** |
|---|---:|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | `0.48124` | **`0.48124`** *(bit-identical)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | `1.6181` | **`1.6181`** *(bit-identical)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | `0.02097 nats` | **`0.02097 nats`** *(bit-identical)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | `0.17658 nats` | **`0.17658 nats`** *(bit-identical)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | `7.9 tok` | **`7.9 tok`** *(bit-identical)* |

### 5D. Structured Output, Tool Calling, `COPY=1` File Edits, Spot Checks & 4K Degeneration

- **Structured JSON & Tool Calling (`DSGB10_DSML_EXACT=1`):**
  - Full-suite cells: **100% Tools** (`8/8`); **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` in `off_short`).
  - Wave 9 Multi-Mode Tool-Calling Stress (64 calls across `c=1 T=0.0`, `c=1 T=0.26`, `c=16 OFF`, `c=16 ON`): **`0 / 64` leaked DSML, `0 / 64` invalid JSON** (`16/16` across all OFF modes; `14/16` `c=16 ON`, `0` leaks) — preserving Wave 7C's **`0 / 764` BFCL v3** leak guarantee.
- **`COPY=1` Exact-Solo Verbatim File Edit & OpenAI `prediction` (`DSGB10_EXACT_SOLO=136`, 72 slots live):**
  - 3.8K-token Python file single-line edit (`pt=3,841`, `ct=3,789`): **`484.6 tok/s` end-to-end (`7.82 s`, `509.6 tok/s` pure decode, `+62%` vs `305.0 tok/s` `COPY=0`)** with **100% bit-exact verbatim output** (`ok=True`).
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`242.2 tok/s`**, `rep16 = 0.0012`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`244.7 tok/s`**, `rep16 = 0.0060`).
