# 4× NVIDIA DGX Spark — Wave 10 Full Local Benchmark & IQ Report

**Date:** 2026-12-01  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 10 commits `98d97b1` (10B), `5d71f64` (10A), `d33bb5e` (10C), `89dab0a` (10D), `f1a4526` (10E) (32 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 10 Engineering Highlights

Wave 10 (`98d97b1`..`f1a4526`) pushes **multi-user exact-argmax Goodput to `1,743.9 tok/s` OFF (`c=96`, sub-1 s `972.8 ms` p95!) & `1,451.8 tok/s` ON (`c=96`, `1,235.7 ms` p95) (`1,629.0 tok/s` `bench_t distinct 96`, `1,859.9 tok/s` `copies 96`, `1,492.0` `distinct 72`) with Goodput SLO PASS across ALL 19 concurrency levels (`1 → 96` streams) on BOTH Thinking OFF and Thinking ON**, cuts **16-agent 7.1K shared-prefix warm burst p95 TTFT by `4.40×` (`3,261 → 742 ms`)** via lossless Packed CED, slashes **matched-prefix decode KL by `-40.0%` (`0.1766 → 0.1061 nats`)** while lifting **MMLU-Pro (`88.0%` paired OFF / `82.5%` 200-OFF), GSM8K (`97.5%`), HumanEval (`96.3%` — all-time high!), and JSON/Tools (`100%` / `0` DSML leaks)**, and **frees `+2.02 GiB` MORE VRAM/rank** (`456.94 GiB` peak @ `961K`, `0.0 MiB` swap across all 4 Sparks):

1. **Wave 10B — Target Verify-Step Kernel Fusions & Wide Attention Pipeline (`98d97b1`, 100% Bit-Exact):**
   - Fused MXFP8 output quantization epilogue directly inside `attn::sparse_attn` (eliminating standalone `act_quant` on all wide + MXFP4-`wo_a` decode layers).
   - 1-read 160-thread `dsk::rmsnorm_1280_mxf4` fusing `q_norm(1280)` + MXFP4-perm (+ simultaneous FP8 on indexer layers).
   - Single-read BF16 wide compressor GEMM (`dsk::gemm_bf16_rows_p`, replacing 24× 16-row GEMV weight re-reads).
   - Dynamic GPU short-context fast-path in `index_dense_kernel` + 2-strip overlapped wide attention `wo_b` bulk AR+HC (`DSGB10_WIDE_ATTN_PIPE=2`, `+40 tok/s` @ `c=72`).
2. **Wave 10A — Lossless Multi-User Drafter Acceleration (`5d71f64`, 100% Output-Lossless):**
   - Hybrid `draft_batch_head` routing `R <= 16` (`c=1..3`) to 88 MB MXFP4 `w_.head4` (`gemv_fp4w_f32`) and `R > 16` to 3-stage `cp.async` `gemm_fp8w_f32_p` on `w_.head8` (plus 2D-tiled `k_gemm_fp4w_head` fallback).
   - `DSGB10_DRAFT_FP4=47` (quantizing `wq_b/wo_a/wo_b` in batch draft passes while bit `32` preserves FP8 dense in solo `c=1` drafting) + adaptive `dsp_sp = R >= 48 ? 1 : ...`.
   - **Eliminates the `c=2 < c=1` dip:** `c=2` OFF `234.9 → 240.3` std (`263.1` `bt`), `c=4` OFF `317.1 → 333.8` (`+16.7`), `c=4` ON `272.6 → 294.2` (`+21.6`), `c=8` OFF `508.7 → 530.1` (`+21.4`).
3. **Wave 10C — 100%-Lossless Packed Warm-Prefix & Packed CED Burst Prefill (`d33bb5e`, `DSGB10_BATCH_PREFILL_WARM=1`):**
   - Exact 40-layer warm packed prefill (`kv_copy_ring_prefix`, `kv_write_packed` w/ `seg_base`, `lin_cap = M + kMaxSess*127`, `index_fused` using `p.keys` up to `16,384` ctx, `prefill_engram_batch` from `hist_of(unit)`).
   - **Packed CED (`kFlagPrefillCed = 128`):** runs encoder `L=0..19` + `L=20` compressor on all `M` packed rows, repacks the last `kReplay=128` rows/session via `p.ced_rows`/`p.ced_gath`, and replays `L=20..39` on `N*128` rows with per-row `seg_lo` window lower bound, plus automatic pre-pass `unspill` + `persist_slot` for shared bases.
   - **Measured wins:** 16-agent 7.1K shared-system-prompt burst (`5,872` new tokens, Packed CED): **TTFT p50 `1,827.5 → 735.3 ms` (`2.49×`), TTFT p95 `3,260.8 → 741.7 ms` (`4.40×`), wall `4,530.6 → 1,863.5 ms` (`2.43×`)**, `8.1–11.3K tok/s`, **`16/16` exact factual recall & `16/16` exact string match**; post-suite 9.3K shared-prefix 16-agent burst: **`790.0 ms` p50 / `796.0 ms` p95 TTFT**, `1.20 s` wall, **`16/16` recall**.
4. **Wave 10D — 96-Slot Concurrency with `+2.02 GiB` MORE Free VRAM/Rank (`89dab0a`, 100% Lossless):**
   - Scales `kMaxSlots = kMaxSess = kMaxEnts = kWideEnts = 96`, `kUnitMul = 16` (`1× 1M + 95× 64K = 111 <= kMaxUnits=112`), `kMaxRows = 576` (`DSGB10_WIDE=576`, `kNumWideBuckets=28` up to `576`), and chunks `markov_wide_kernel` by `kMarkovChunk = 72` (`41.5 KB < 48 KB` static smem).
   - **`spec_batch_test`:** `32,243,468` checks over 20,000 iterations, **`0` failed**.
   - **VRAM & memory:** `5.42 GiB` free VRAM on rank 0 (`+2.02 GiB` vs Wave 9's `3.40–3.81 GiB`), **`456.94 GiB` peak cluster RAM @ `961K`** (`-5.44 GiB` vs Wave 9!), **`0.0 MiB` swap** across all 4 Sparks.
5. **Wave 10E — Solo `c=1` Bandwidth Roofline Polish (`f1a4526`, 0-Bit Diff & `-40%` Matched Decode KL):**
   - Two 0-bit-diff fused RMSNorm+GEMV kernels eliminating **74 kernel launches + 74 DRAM round-trips per decode step** (`c=1..3`, `R <= 8`): `dsk::gemv_fp8w_f32_norm` (`ffn_norm + gate_8`, CTA 0 writes `yq/ys`) and `dsk::gemv_mxf4_norm` (`q_norm + wqb_4`, CTA 0 writes `oq/os` on indexer layers). Verified `0`-bit diff across `M=1..16`.
   - Matching the lossless baseline's 256-thread `cgate` RMSNorm summation order simultaneously slashes matched-prefix decode KL by **`-40.0%` (`0.1766 → 0.1061 nats`)**, improves PPL (`1.6181 → 1.5636`), and lifts exact greedy prefix match **`+50.6%` (`7.9 → 11.9 tok`)**!

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 10 commit `f1a4526` (32 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense across `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) w/ fused `q_norm+wqb_4` + **MXFP4** wide decode (`WIDE_FP4=7`) + **FP8-L1** decode/wide router gate (`L=2..38`) w/ fused `ffn_norm+gate_8`; **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (single-read tiled BF16X GEMM `M=32..576`); **MXFP4** drafter head (`R<=16`), shared experts & batch `wq_b/wo_a/wo_b` (`DSGB10_DRAFT_FP4=47`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3`, `DSGB10_PF_WOA_FP8=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_BATCH_PREFILL=1024,4`, `DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`, `DSGB10_BATCH_PREFILL_PACKED=1`, `DSGB10_BATCH_PREFILL_WARM=1` (Packed CED) |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 96 --big-slots 1`, `DSGB10_WIDE=576`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_ATTN_PIPE=2`, `DSGB10_WIDE_PIPE_BLOCKS=12`, `DSGB10_WIDE_FP4=7`, `DSGB10_WIDE_THRESH=0.12`, `DSGB10_WIDE_COST=24,2.2,70,0.24`, `DSGB10_WIDE_ATTN_SPLITS=1`, `DSGB10_WIDE_BF16RS=1`, `DSGB10_HEADG=2`, `DSGB10_DSML_EXACT=1`, `DSGB10_COPY=1`, `DSGB10_COPY_ROWS=64`, `DSGB10_COPY_SHARED=0`, `DSGB10_COPY_ENTER=32`, `DSGB10_COPY_SW=1`, `DSGB10_COPY_DELTA=1`, `DSGB10_EXACT_SOLO=136`, `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:...w1=60,w2=30,w3=15,w3i=30,w4=35`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=47`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005` (`c=1` only; `RELAX_BATCH=0`), `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling / Prefix Cache** | `temperature=0.0`, `top_p=1.0`, `top_k=0` · **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 249.3 (249.3) | 231.5 | 0.452 | 147.2 / 147.2 / 147.2 | 3.35 / 6.39 | 451.6 | **PASS** |
| 2 | 130.7 (124.8) | 240.3 *(263.1 `bt`)* | 0.469 | 216.4 / 278.5 / 284.0 | 5.56 / 20.06 | 451.6 | **PASS** |
| 4 | 90.8 (87.5) | 333.8 *(353.4 `bt`)* | 0.652 | 277.0 / 277.4 / 277.4 | 8.95 / 29.29 | 451.5 | **PASS** |
| 8 | 70.9 (68.2) | 530.1 *(501.7 `bt`)* | 1.035 | 212.9 / 215.0 / 215.1 | 10.43 / 30.24 | 451.5 | **PASS** |
| 12 | 59.8 (57.6) | 672.4 | 1.313 | 243.2 / 245.1 / 245.4 | 12.03 / 35.80 | 451.5 | **PASS** |
| 16 | 51.7 (48.4) | 752.8 *(661.0 `bt`)* | 1.470 | 304.4 / 307.1 / 307.3 | 13.50 / 40.09 | 451.5 | **PASS** |
| 20 | 49.9 (47.1) | 915.3 | 1.788 | 321.3 / 325.8 / 325.8 | 14.90 / 43.17 | 451.5 | **PASS** |
| 24 | 45.3 (43.0) | 999.7 | 1.952 | 375.1 / 380.7 / 381.9 | 15.96 / 46.57 | 451.6 | **PASS** |
| 32 | 37.7 (35.6) | **1,103.3** *(991.3 `bt`)* | 2.155 | 491.0 / 496.5 / 496.9 | 18.71 / 55.53 | 451.6 | **PASS** |
| 40 | 34.5 (32.4) | **1,247.7** | 2.437 | 591.4 / 598.9 / 599.8 | 20.45 / 60.15 | 451.6 | **PASS** |
| 48 | 31.0 (28.9) | **1,344.5** *(1,238.2 `bt`)* | 2.626 | 573.6 / 583.9 / 584.8 | 22.82 / 65.70 | 451.6 | **PASS** |
| 56 | 28.1 (26.0) | **1,409.5** *(1,302.0 `bt`)* | 2.753 | 633.1 / 645.4 / 646.8 | 26.03 / 71.90 | 451.6 | **PASS** |
| 60 | 27.4 (25.4) | **1,477.5** *(1,323.7 `bt` / 1,544.8 copies)* | 2.886 | 660.1 / 672.4 / 673.9 | 25.86 / 75.89 | 451.6 | **PASS** |
| 64 | 26.4 (24.8) | **1,535.2** *(1,407.3 `bt`)* | 2.998 | 690.9 / 703.3 / 704.8 | 27.27 / 76.63 | 451.6 | **PASS** |
| 68 | 24.9 (22.9) | **1,509.3** *(1,422.5 `bt`)* | 2.948 | 737.1 / 751.6 / 753.1 | 29.52 / 81.62 | 451.6 | **PASS** |
| 72 | 24.3 (22.8) | **1,583.2** *(1,492.0 `bt` / 1,667.3 copies)* | 3.092 | 799.5 / 815.0 / 816.1 | 30.22 / 83.11 | 451.6 | **PASS** |
| 80 | 23.0 (20.9) | **1,616.9** *(1,519.2 `bt`)* | 3.158 | 794.5 / 810.9 / 813.2 | 31.59 / 88.89 | 451.7 | **PASS** |
| 88 | 21.1 (19.7) | **1,674.9** *(1,568.4 `bt`)* | 3.271 | 935.2 / 952.3 / 953.9 | 35.07 / 117.58 | 451.7 | **PASS** |
| **96** | **20.3 (18.8)** | **1,743.9** *(1,629.0 `bt` / **1,859.9** copies)* | **3.406** | **956.9 / 972.8 / 975.9** | **36.54 / 100.34** | **451.7** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 210.9 (210.9) | 200.7 | 0.261 | 174.9 / 174.9 / 174.9 | 3.99 / 8.50 | 451.7 | **PASS** |
| 2 | 106.8 (103.9) | 202.7 | 0.264 | 260.6 / 334.4 / 341.0 | 7.49 / 22.39 | 451.7 | **PASS** |
| 4 | 82.5 (76.4) | 294.2 | 0.383 | 384.8 / 385.7 / 385.9 | 9.52 / 33.85 | 451.7 | **PASS** |
| 8 | 53.2 (51.5) | 405.3 | 0.528 | 259.1 / 261.6 / 261.8 | 14.15 / 52.53 | 451.7 | **PASS** |
| 12 | 46.4 (44.5) | 525.1 | 0.684 | 298.9 / 300.8 / 300.9 | 16.66 / 60.29 | 451.8 | **PASS** |
| 16 | 40.9 (39.5) | 620.1 | 0.807 | 363.2 / 365.4 / 365.7 | 18.55 / 68.87 | 451.8 | **PASS** |
| 20 | 37.6 (35.9) | 703.6 | 0.916 | 422.4 / 426.5 / 427.1 | 20.06 / 75.29 | 451.8 | **PASS** |
| 24 | 35.0 (33.4) | 784.8 | 1.022 | 523.5 / 528.9 / 529.8 | 21.47 / 81.03 | 451.9 | **PASS** |
| 32 | 30.1 (28.6) | 898.7 | 1.170 | 546.8 / 552.7 / 554.2 | 25.87 / 91.81 | 451.9 | **PASS** |
| 40 | 27.1 (26.0) | **1,018.9** | 1.327 | 641.6 / 651.0 / 651.9 | 31.96 / 100.72 | 452.0 | **PASS** |
| 48 | 24.3 (23.2) | **1,084.5** | 1.419 | 747.0 / 756.8 / 757.5 | 35.42 / 109.63 | 452.0 | **PASS** |
| 56 | 22.4 (21.5) | **1,177.8** | 1.534 | 782.7 / 794.3 / 796.0 | 38.32 / 118.80 | 452.1 | **PASS** |
| 60 | 21.5 (20.6) | **1,206.9** | 1.571 | 863.8 / 877.1 / 878.2 | 39.67 / 121.19 | 452.1 | **PASS** |
| 64 | 21.1 (20.1) | **1,251.3** | 1.629 | 1,045.7 / 1,060.4 / 1,061.3 | 40.60 / 125.17 | 452.1 | **PASS** |
| 68 | 20.3 (19.3) | **1,282.0** | 1.669 | 924.2 / 938.6 / 940.4 | 41.85 / 129.07 | 452.2 | **PASS** |
| 72 | 19.7 (18.8) | **1,325.0** | 1.725 | 969.4 / 983.0 / 984.7 | 42.80 / 130.83 | 452.2 | **PASS** |
| 80 | 18.2 (17.3) | **1,354.6** | 1.764 | 1,075.8 / 1,092.4 / 1,094.6 | 46.28 / 139.89 | 452.2 | **PASS** |
| 88 | 17.1 (16.4) | **1,406.9** | 1.832 | 1,242.3 / 1,261.9 / 1,263.3 | 48.33 / 144.09 | 452.3 | **PASS** |
| **96** | **16.1 (15.5)** | **1,451.8** | **1.890** | **1,219.2 / 1,235.7 / 1,237.5** | **52.00 / 156.39** | **452.4** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 292.4 | 0.127 | — | — | — | 192.8 | 452.32 |
| 16K (OFF) | 13,794 | 12,737.1 | 1.083 | 96.5% | **0.215** | 64,032 | **241.5** *(197.9 cached)* | 452.38 |
| 32K (OFF) | 27,655 | 15,044.2 | 1.838 | 96.3% | **0.252** | 109,865 | 193.9 *(211.3 cached)* | 452.47 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,271.0 / 16,325.8** | 3.633 / 3.400 | 99.7% | **0.192 / 0.197** | 288,929 | **234.0 / 193.5** | 452.59 |
| 128K (OFF) | 110,800 | **16,197.5** | 6.841 | 99.8% | **0.197** | 563,716 | **206.1** | 452.73 |
| 256K (OFF) | 221,580 | **16,142.6** | 13.726 | 99.8% | **0.222** | 996,136 | **220.1** | 452.99 |
| 512K (OFF) | 443,622 | **15,780.5** | 28.112 | 99.95% | **0.225** | 1,976,200 | **223.7** | 453.35 |
| 813K (OFF) | 812,771 | **14,893.5** | 54.572 | 99.91% | **0.293** | 2,774,025 | **211.5** | 453.89 |
| **~1M (OFF)** | **960,944** | **14,551.7** | **66.037** | **99.96%** | **0.277** | **3,467,744** | **196.8** *(201.4 cached)* | **456.94** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 119.4 ms | 155.8 ms | +36.4 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **119.4 ms** | **3.770 s** | +3.65 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `540.2` | `668.6` / `211.0` | +668.6 think tok |
| **Solo Avg Wall-Clock Time** | 2.559 s | 4.824 s | **1.89×** |
| **Paired MMLU-Pro 100 Accuracy** | **88.0%** (`88/100`, `1` cut) | **84.0%** (`84/100`, `12` cut) | `-4.0 pp` (`p=0.289`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 96 --big-slots 1`, `kUnitMul=16`, `111/112` units, `DSGB10_WIDE=576`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_ATTN_PIPE=2`, `DSGB10_COPY=1` exact-solo `0.22 GiB`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate: `~74.1 GiB`/rank
  - KV pools (`111` units = `1× 1M + 95× 64K`, **`-2.18 GiB`/rank LESS KV memory than Wave 9's 72 slots!**) + Prefill buffers (`6.69 GiB`/rank)
  - CUDA graphs (1M step `0.54 GiB` + 96-entry / 576-row wide batch `1.80 GiB` + 1-entry exact-solo copy graph `0.22 GiB`): **`2.56 GiB`/rank**
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`5.42 GiB` free device VRAM on rank 0 (`+2.02 GiB` MORE free VRAM than Wave 9!)**, `7–9 GiB` available host RAM per Spark, **`0 MiB` swap**.
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 96` (OFF & ON): `451.5 – 452.4 GiB / 512 GiB` (**`-6.0 GiB`** vs Wave 9, `0.0 MiB` swap)
  - Context `0K → 813K`: `452.3 – 453.9 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`456.94 GiB / 512 GiB`** (**`-5.44 GiB`** vs Wave 9's `462.38 GiB`, **`0.0 MiB` swap** across all 4 Sparks, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF, Exact Batch Argmax)

| Suite | Wave 10 Full-Suite (`f1a4526`) | Tokens | Wall Time | Aggregate Speed | Delta vs Wave 9 |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **82.5% (165 / 200)** | 72,922 | 140.6 s | **518.6 tok/s** | **+0.5 pp**, `-12.0 s` |
| **GSM8K (200)** | **97.5% (195 / 200)** | 36,561 | **60.7 s** | **601.9 tok/s** | **+0.5 pp**, `+46.2 tok/s` |
| **HumanEval (full 164)** | **96.3% (158 / 164)** *(ALL-TIME HIGH)* | 26,736 | **46.1 s** | **580.2 tok/s** | **+3.0 pp**, `+42.1 tok/s` |

*(Paired MMLU-Pro 100: **88.0% OFF / 84.0% ON**, `p=0.289` — both `+1.0 pp` vs Wave 9! Unit & parity checks: `spec_batch_test` = `32,243,468` checks / `0` failed; `test_10e_exact` = `0`-bit diff across `M=1..16` for both `gemv_fp8w_f32_norm` and `gemv_mxf4_norm`; Wave 10C warm Packed CED & Turn-2 exact 40L warm packed = `16/16` exact factual recall & `16/16` exact string match.)*

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 32K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| 256K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | **88.9%** |
| **Aggregate** | **20/20 (100%)** | **8/15 exact (15/15 = 100% near)** | **5/5 (100%)** | **84.4%** (`100%` MN, QA & near-AGG) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at `14,167 tok/s`; 36K prefill **`16,383 tok/s`** (`2.20 s`).)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 7B (`8fdcb2b`) | Wave 8–9 (`7cf112d`) | **Wave 10 (`f1a4526`)** |
|---|---:|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.48916` | `0.48124` | **`0.44697`** *(improved!)* |
| **Perplexity (`exp(NLL)`)** | **1.1184** | `1.6310` | `1.6181` | **`1.5636`** *(`-0.0545` better!)* |
| **Prefill First-Token Forward KL** | `0.0000` | `0.02410 nats` | `0.02097 nats` | **`0.02097 nats`** *(bit-identical)* |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.18002 nats` | `0.17658 nats` | **`0.10606 nats`** *(**`-40.0%` better!**)* |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `7.4 tok` | `7.9 tok` | **`11.9 tok`** *(**`+50.6%` longer!**)* |

### 5D. Structured Output, Tool Calling, Warm Burst, `COPY=1` File Edits, Spot Checks & 4K Degeneration

- **Structured JSON & Tool Calling (`DSGB10_DSML_EXACT=1`):**
  - Full-suite matrix across all 4 cells (`off_short`, `off_long`, `on_short`, `on_long`): **100% JSON (`12/12`) & 100% Tools (`8/8`)**, **`0` leaked DSML / `0` invalid JSON** (preserving Wave 7C's `0 / 764` BFCL v3 leak guarantee).
- **Wave 10C Shared-Prefix Warm Burst (`DSGB10_BATCH_PREFILL_WARM=1`, Packed CED):**
  - 16-agent 7.1K shared-system-prompt burst (`5,872` new tokens): **TTFT p50 `735.3 ms` (`2.49×`), p95 `741.7 ms` (`4.40×` vs `3,260.8 ms` sequential), `16/16` exact factual recall**.
  - Post-suite 16-agent 9.3K shared-system-prompt burst (`pt=9,299`): **TTFT p50 `790.0 ms`, p95 `796.0 ms`, `1.20 s` wall, `16/16` recall**.
- **`COPY=1` Exact-Solo Verbatim File Edit & OpenAI `prediction` (`DSGB10_EXACT_SOLO=136`, 96 slots live):**
  - 3.2K-token C++ header verbatim edit (`pt=3,231`, `ct=3,180`): **`520.6 tok/s` pure decode / `488.6–515.3 tok/s` end-to-end (`63.6 ms` cached TTFT, `6.17 s` wall)**, 100% bit-exact (`ok=True`).
- **Spot Checks:** **5/6 OFF** & **6/6 ON**.
- **4K Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`253.4 tok/s`**, `rep16 = 0.0006`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`237.2 tok/s`**, `rep16 = 0.0067`).
