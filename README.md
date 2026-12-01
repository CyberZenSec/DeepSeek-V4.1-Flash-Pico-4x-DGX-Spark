# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.6K%20tok%2Fs%20cold%20%7C%203.43M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-258--267%201u%20%7C%20493%20COPY%20%7C%201,449%20OFF%20%7C%201,156%20ON-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(203%20tok%2Fs,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 8)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,611 tok/s** cold prefill at 36K (`16,279` at 64K ON / `15,544` OFF, `15,991` at 256K OFF, `15,665` at 512K OFF), **14,781 tok/s** at 813K, and **14,525 tok/s** at **~1M (`960,944` tokens in 66.2 s)** — **0.280 s cached TTFT** (`99.96%` prefix hit, **3.43M eff tok/s**, **236.1× speedup**).
- **1,449.2 tok/s OFF (`c=56`) / 1,425.6 tok/s OFF & 1,156.0 tok/s ON (`c=60`) (`1,381.5–1,400.5 tok/s` `bench_t distinct 60`, `1,539–1,582 tok/s` `copies 60`) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) — passing Goodput SLO at ALL 13 concurrency levels (`1 → 60` streams) on BOTH Thinking OFF (`TTFT p95 0.652–0.670 s < 2 s`, `28.4–26.3 tok/s` mean) AND Thinking ON (`TTFT p95 0.856 s < 2 s`, `20.8 tok/s` mean / `19.7` min)!** Single-user decode reaches **257.5 tok/s** std OFF (**258.4 median / 267.4 peak** code), **484.7–492.5 tok/s** verbatim file edits & OpenAI `prediction` (`+62%` via 60-slot exact-solo `DSGB10_COPY=1`), **1,111.7 tok/s** @ 32u, and **1,346.1 tok/s** @ 48u.
- **1M-context decode with zero spill:** **209.5 tok/s** at 16K, **231.3 tok/s** at 32K, **204.0 tok/s** at 128K, **226.8 tok/s** at 256K, **208.6 tok/s** at 512K, **205.7 tok/s** at 813K, and **202.7 tok/s** cold (**199.9** cached) at **960,944 tokens** with **60 active session slots (`1× 1M + 59× 128K`)**, **zero OOM and zero layer or KV disk spill** (`460.79 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap across all 4 Sparks).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **Wave 8 Wide LM-Head GEMM, 1-Read RMSNorm, Overlapped Wide Bulk AR & 60-Slot Copy Graph (`4364327`):** Single-read tiled BF16X LM-head GEMM `k_gemm_bf16x_head` (`DSGB10_HEAD_GEMM=1`, `M=32..576`, `0.000e+00` diff), 1-read 320-thread `k_rmsnorm_5120`, stream-overlapped 2-strip wide MoE bulk AR+HC (`DSGB10_WIDE_PIPE=2`, `DSGB10_WIDE_PIPE_BLOCKS=12`), and 1-entry exact-solo copy-step CUDA graph (`DSGB10_COPY=1`, `DSGB10_EXACT_SOLO=136`, only `0.22 GiB` VRAM, `+62%` file rewrites & OpenAI `prediction`) layered atop Wave 7B packed prefill & Wave 7C exact DSML tool-calling hardening (`0` DSML leaks / `0` invalid JSON).
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 8 `1,449.2` @ 56u / `1,425.6` OFF & `1,156.0` ON @ 60u exact-argmax goodput, `484.7–492.5 tok/s` `COPY=1` edits, improved **`0.0210` nats prefill KL / `0.1766` nats matched KL**, paired MMLU-Pro **`84.0%` OFF / `85.0%` ON** [`81.5%` 200-OFF], **`97.5%` GSM8K / `95.7%` HumanEval**) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, `DSGB10_WIDE_BF16RS=0`, keeping lossless ConnectX-7 hairpin, `HEAD_GEMM=1`, `WIDE_PIPE=2`, `COPY=1` exact-solo, `DRAFT_FP4=1`, 60 slots / `WIDE=480`, packed `kCmdBatchPrefill`, adaptive `WIDE_ATTN_SPLITS=1`, `accept_wide`, and `RSB=16,8,8`).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 6 (`00487ee`) | Wave 7A (`264ac5b`) | Wave 7B (`8fdcb2b`) | **Wave 8 `spark-max` (`4364327`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | 11.54 / 7.47 GiB | 22.00 / 12.00 GiB (`48` slots) | 21.3 / 12.00 GiB (`60` slots) | 21.3 / 12.00 GiB (`60` slots) | **21.1 / 12.00 GiB (`60` slots + `COPY=1`, `0.0 MiB` swap)** | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10,293 (3.50 s) | 16,562 (2.17 s) | 16,687 (2.16 s) | 16,619 (2.17 s) | **16,611 tok/s** (`2.17 s`) | **+61.4%** |
| Cold prefill, 64K ON / 256K / 512K | — | 16.4K / 16.0K / 15.8K | 16.3K / 16.2K / 15.4K | 16.2K / 16.2K / 15.8K | **16.3K / 16.0K / 15.7K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | 14,560 (`66.0 s`) / `0.271 s` | 14,566 (`66.0 s`) / `0.268 s` | 14,562 (`66.0 s`) / `0.275 s` | **14,525 (`66.2 s`) / `0.280 s` (3.43M eff, `202.7` dec)** | **236.1×** cached |
| 1-user Std OFF (`c=1` / code / `COPY` edit) | 84–147 | 249.8 / 251–277 / — | 264.6 / 255–274 / — | 247.9 / 256–274 / 305 | **257.5 / 258–267 / 485–493 tok/s** (`+62%` edit!) | **+75%–235%** |
| 16-user / 32-user (`std` OFF) | 347–410 / — | 559.5 / 700.5 | 628.0 / 854.9 | 777.9 / 1,108.7 | **763.7 / 1,111.7 tok/s** (`1,028.3` `bt` 32u) | **+86%–120%** @ 16u |
| **48-user OFF (`std` / `bench_t`)** | — *(16-slot cap)* | 819.9 / 835.9 | 975.0 / 994.2 | 1,315.0 / 1,225.6 | **1,346.1 / 1,262.1 tok/s** (`0.586 s` p95) | **+38.1%** vs W7A |
| **Max Goodput OFF (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 819.9 @ 48u | 1,047.8 @ 60u (`1.84 s` p95) | 1,404.6 @ 60u (`0.668 s` p95) | **1,449.2 @ 56u / 1,425.6 @ 60u** (**`1,382–1,401` `bt`**, **`1,539–1,582` copies**) | **+38.3% vs W7A / 3.75× cap** |
| **Max Goodput ON (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 771.0 @ 40u (`1.98 s`) | 780.1 @ 40u (`1.71 s` p95) | 1,139.4 @ 60u (`0.871 s` p95) | **1,156.0 tok/s @ 60u** (**ALL 60u PASS**, **`0.856 s` p95**) | **+48.2% vs W7A / 3.75× cap** |

---

## Hardware Requirements & Ring Wiring

- **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, CUDA 13.0+, Ubuntu / DGX OS).
- **4× 200G QSFP112 DAC/AOC cables** wired in a closed switchless ring across both ConnectX-7 domains (`rocep1s0f0`/`f1` and `roceP2p1s0f0`/`f1`) — **no switch required**:
  - `rank 0 f0 ↔ rank 1 f1`, `rank 1 f0 ↔ rank 2 f1`, `rank 2 f0 ↔ rank 3 f1`, `rank 3 f0 ↔ rank 0 f1` (on both Domain 0 and Domain 1).
- Passwordless SSH (`BatchMode=yes`) from rank 0 to ranks 1–3, plus `libibverbs-dev` / `libmlx5-dev` / `iproute2` / `ethtool` for hardware ConnectX-7 hairpin.
- ~200 GiB free NVMe on rank 0 (checkpoint + converted shards) and ~110 GiB free NVMe on ranks 1–3 (72 GiB `rank{r}.dsw` + 3 GiB Engram + 32 GiB spill reserve).

---

## Quick Start

Run every step from **rank 0** (`spark1`) unless noted otherwise.

### 1. Clone & Configure

```bash
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark

cp .env.example .env
cp fleet.conf.example fleet.conf
```

Edit `fleet.conf` with your 4 hostnames, SSH targets (`RANK1_SSH`..`RANK3_SSH`), and ring IPs (`10.20.x.y`).  
Edit `.env` to pick your profile (`PROFILE=max-speed` or `PROFILE=lossless`) and checkpoint variant (`MODEL_VARIANT=official` or `abliterated`).

### 2. Build Engine, Front End & Hairpin Tagger

```bash
./build.sh                  # Adds --with-vision if you want image/video support
```

Builds `dsgb10_rank`, `dsw_convert`, `engram_pack`, `ring_test` (CUDA 13 `sm_121a`), `dsfront` (Rust OpenAI server), and `networking/cx7_tx_tag` (`mlx5dv` RDMA-TX tagger).

### 3. Download, Convert & Distribute Weights

```bash
# Official DeepSeek-V4.1-Flash-1017:
./prepare-weights.sh --official

# Or official + Keys abliterated wo_b L10-35 overlay (drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated):
./prepare-weights.sh --abliterated
```

This downloads the checkpoint, builds `rank0.dsw`–`rank3.dsw` (~72 GiB each), packs Engram shards (`engram-l1/l14`), installs `cfmlp_wave3.bin` + `cfmlp_cml.bin`, generates `$HOME/api-key` if absent, and distributes rank shards to ranks 1–3 over the 200G ring.

### 4. Enable ConnectX-7 Hardware ASIC Hairpin (Recommended, Lossless)

Auto-discover all 16 ConnectX-7 MACs & ring IPs from `fleet.conf`, copy the hairpin bundle to all 4 Sparks, and bring hardware hairpin up (see [docs/HAIRPIN.md](docs/HAIRPIN.md) for systemd persistence and `ring_test` verification):

```bash
bash networking/generate-hairpin-conf.sh ./fleet.conf

# Copy networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag} to ~/dsgb10/ on all 4 Sparks, then on each Spark:
sudo bash ~/dsgb10/setup-nic-hairpin.sh up
sudo bash ~/dsgb10/setup-nic-hairpin.sh status   # verify skip_sw in_hw rules + hairpin_queue_size=8192
```

*(Prefer CPU-relay ring without sudo NIC changes? Simply set `USE_HAIRPIN=0` in `.env`.)*

### 5. Start & Verify

```bash
./start.sh
./status.sh
./smoke.sh
```

OpenAI-compatible endpoint: **`http://<RANK0_IP>:8888/v1`** (Bearer token in `$HOME/api-key`, served model ID `DeepSeek-V4.1-Flash-1017`, `1,048,576` max context).

Day-to-day controls:
- `./status.sh` — service health, `/v1/models`, 4-node unified RAM, ConnectX-7 hardware counters.
- `./stop.sh` (or `./stop.sh --forget` to clear kept KV sessions).
- `PROFILE=lossless ./start.sh` — switch to strictly exact FP16/BF16 mode without editing `.env`.

---

## Full 5-Section Local Benchmark & IQ Summary

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 8**, commit `4364327` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + 60-slot exact-solo `DSGB10_COPY=1`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 8 commit `4364327` (25 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense across all `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`: `wqb+wob+gate_8`, zero extra VRAM) + **FP8-L1** decode/wide router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head (single-read tiled BF16X GEMM `M=32..576`), **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 8 Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a` w/ FP4 epilogue), `PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `PF_RSB=16,8,8`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, `COPY=1` (`EXACT_SOLO=136`, `WIDE_EXACT=95`, `NORM_EXACT=1`, `0.22 GiB`), MXFP4-tight `L2PF`, `--slots 60 --big-slots 1`, `WIDE=480`, `HEAD_GEMM=1` (tiled BF16X LM-head GEMM), 1-read 320T `k_rmsnorm_5120`, `WIDE_PIPE=2` / `WIDE_PIPE_BLOCKS=12` (overlapped 2-strip wide MoE bulk AR+HC), `WIDE_FP4=7`, `WIDE_THRESH=0.12`, `WIDE_COST=24,2.2,80,0.12`, `WIDE_ATTN_SPLITS=1`, `WIDE_BF16RS=1`, multi-CTA OEA, single-read `markov_wide`, parallel batch gate, `WIDE_ACCEPT=1`, `BATCH_PREFILL=512,4`, `BATCH_PREFILL_WAIT_MS=6,5,35`, `BATCH_PREFILL_PACKED=1`, `DSML_EXACT=1`, `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005` (`c=1` only; exact batch argmax `RELAX_BATCH=0`), `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 257.5 (257.5) | 237.3 | 0.464 | 156.8 / 156.8 / 156.8 | 3.30 / 7.48 | **PASS** |
| 2 | 130.4 (130.2) | 242.3 | 0.473 | 216.8 / 278.6 / 284.0 | 5.56 / 15.89 | **PASS** |
| 4 | 86.8 (83.3) | 318.0 | 0.621 | 292.4 / 292.9 / 292.9 | 9.07 / 33.10 | **PASS** |
| 8 | 68.3 (66.0) | 505.2 *(476.9 `bench_t`)* | 0.987 | 344.6 / 345.6 / 345.6 | 10.43 / 31.81 | **PASS** |
| 12 | 56.2 (52.0) | 600.9 | 1.174 | 390.3 / 392.1 / 392.2 | 12.44 / 36.96 | **PASS** |
| 16 | 51.0 (49.0) | 763.7 *(701.9 `bench_t`)* | 1.492 | 277.6 / 280.4 / 280.5 | 14.08 / 41.05 | **PASS** |
| 20 | 49.1 (46.1) | 893.5 | 1.745 | 363.2 / 368.4 / 368.6 | 15.33 / 45.15 | **PASS** |
| 24 | 45.2 (42.5) | 988.4 | 1.931 | 397.2 / 404.4 / 404.8 | 16.34 / 47.59 | **PASS** |
| 32 | 37.7 (35.9) | **1,111.7** *(1,028.3 `bench_t`)* | 2.171 | 483.6 / 490.0 / 490.5 | 19.18 / 56.91 | **PASS** |
| 40 | 34.0 (32.1) | **1,239.1** | 2.420 | 591.8 / 598.1 / 599.4 | 21.78 / 64.22 | **PASS** |
| 48 | 30.8 (28.9) | **1,346.1** *(1,262.1 `bench_t`)* | 2.629 | 576.6 / 586.2 / 587.0 | 23.60 / 70.39 | **PASS** |
| **56** | **28.4 (26.7)** | **1,449.2** *(1,358.4 `bench_t`)* | **2.830** | **640.6 / 651.5 / 652.7** | **25.70 / 75.94** | **PEAK GOODPUT (PASS)** |
| **60** | **26.3 (24.5)** | **1,425.6** *(1,382–1,401 `bt` / 1,539–1,582 copies)* | **2.784** | **657.3 / 669.9 / 671.7** | **27.38 / 80.65** | **MAX CONCURRENCY (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 209.4 (209.4) | 199.2 | 0.259 | 177.1 / 177.1 / 177.1 | 3.83 / 8.32 | **PASS** |
| 2 | 106.2 (104.1) | 203.2 | 0.265 | 257.6 / 332.1 / 338.7 | 7.52 / 22.87 | **PASS** |
| 4 | 73.9 (71.5) | 275.9 | 0.359 | 387.2 / 387.6 / 387.6 | 11.26 / 35.48 | **PASS** |
| 8 | 51.2 (49.3) | 382.9 | 0.499 | 454.9 / 457.5 / 457.6 | 17.57 / 51.47 | **PASS** |
| 12 | 47.0 (43.6) | 515.6 | 0.671 | 296.0 / 298.1 / 298.3 | 16.42 / 61.75 | **PASS** |
| 16 | 42.0 (39.2) | 616.9 | 0.803 | 359.8 / 362.5 / 363.5 | 18.32 / 70.05 | **PASS** |
| 20 | 37.9 (36.0) | 705.6 | 0.919 | 414.1 / 418.1 / 418.3 | 20.13 / 76.65 | **PASS** |
| 24 | 34.4 (33.0) | 776.5 | 1.011 | 467.1 / 472.3 / 472.9 | 22.25 / 82.27 | **PASS** |
| 32 | 29.6 (28.1) | 883.9 | 1.151 | 530.4 / 536.6 / 537.5 | 25.62 / 96.17 | **PASS** |
| 40 | 26.1 (24.7) | 969.6 | 1.262 | 613.3 / 621.2 / 621.3 | 28.91 / 111.07 | **PASS** |
| 48 | 23.8 (22.8) | **1,072.1** | 1.396 | 720.7 / 729.5 / 731.2 | 31.29 / 119.00 | **PASS** |
| 56 | 21.7 (20.7) | **1,135.0** | 1.478 | 795.5 / 807.7 / 808.4 | 34.62 / 130.22 | **PASS** |
| **60** | **20.8 (19.7)** | **1,156.0** | **1.505** | **845.0 / 856.3 / 858.0** | **36.75 / 135.85** | **MAX GOODPUT (PASS)** |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 289.7 | 0.128 | — | — | — | 199.4 |
| 16K | 13,794 | 13,493.2 | 1.022 | 96.5% | **0.206** | 66,970 | 209.5 |
| 32K | 27,655 | 14,436.0 | 1.916 | 96.3% | **0.255** | 108,669 | **231.3** |
| 64K | 55,477 | **15,544.2** *(16,279 ON)* | 3.569 | 99.7% | **0.193** | 287,252 | 184.5 *(192.9 ON)* |
| 128K | 110,800 | **15,592.5** | 7.106 | 99.8% | **0.197** | 561,966 | 204.0 |
| 256K | 221,580 | **15,990.6** | 13.857 | 99.8% | **0.220** | 1,005,227 | **226.8** |
| 512K | 443,622 | **15,664.8** | 28.320 | 99.95% | **0.222** | 1,996,930 | **208.6** |
| 813K | 812,771 | **14,780.7** | 54.989 | 99.91% | **0.298** | 2,726,064 | **205.7** *(219.8 cached)* |
| **~1M** | **960,944** | **14,525.4** | **66.156** | **99.96%** | **0.280** | **3,429,304** | **202.7** *(199.9 cached)* |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `120.8 ms` → `120.8 ms` | `157.6 ms` → **`961.6 ms`** | +0.84 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `571.2` | `878.8` / `81.0` | +878.8 think tok |
| **Solo Wall-Clock Time** | `2.635 s` | `5.458 s` | `2.07×` |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `2` cut) | **85.0%** (`85/100`, `7` cut) | `+1.0 pp` (`p=1.000`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 60` (OFF & ON) | `451.8 – 452.5` | **0.0 MiB** | **None** (`--slots 60 --big-slots 1`, `67` units, `WIDE=480`, `COPY=1` exact-solo `0.22 GiB`) |
| Context `0K → 813K` | `452.4 – 454.0` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`460.79`** (~`115.2`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **81.5%** (`163/200` @ **`468.4 tok/s`**; paired 100: **`84.0%` OFF / `85.0%` ON**) |
| **GSM8K (200, `t=0`, OFF)** | **97.5%** (`195/200` @ **`533.8 tok/s`**) |
| **HumanEval (full 164, `t=0`, OFF)** | **95.7%** (`157/164` @ **`525.6 tok/s`**, verified 2/2 consecutive clean runs; `46.0–49.0 s`) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **14/15** near-AGG (**88.9%** @ 32K) |
| **Exact KL & Perplexity vs Strictly Lossless** | **Improved over Waves 5–7B:** Prefill 1st-tok KL **`0.0210 nats`** (was `0.0241`) · Matched-prefix decode KL **`0.1766 nats`** (was `0.1800`) · PPL **`1.6181`** vs `1.1184` |
| **Structured JSON & Tool Calling (BFCL v3 & OpenAI Diagnostics)** | **BFCL v3 (764 calls, `bd141de`) & Wave 8 Multi-Mode Stress (64 calls `c=1` T=0/0.26 & `c=16` OFF/ON):** **`0` leaked DSML · `0` invalid JSON** · Full-bench **100% Tools** (`8/8`) · **91.7% JSON** (`11/12`) |
| **Spot Checks, `COPY=1` File Edit & 4K Long-Out (`NOREP=2048`)** | **5/6** Spot OFF & **6/6** Spot ON · **4K Long-Out PASS** OFF (`242.4 tok/s`, `rep16=0.0012`) & ON (`244.8 tok/s`, `rep16=0.0060`) · **`COPY=1` 3.8K Verbatim File Edit:** **`484.7 tok/s` e2e (`492.5` decode, `+62%`, 100% bit-exact)** |

---

## Optional: 4-Spark DSpark Self-Distillation & Benchmarking

- **Self-Distill DSpark Drafter (`training/`):** If you serve an abliterated or fine-tuned checkpoint, `training/` provides the full 4-Spark parallel FP8-STE distillation and `cfmlp` recalibration pipeline (improving held-out exact & Wave-3 acceptance on the Keys abliterated checkpoint). See [training/README.md](training/README.md).
- **Re-run the 5-Section Benchmark (`bench/`):**
  ```bash
  FLEET=./fleet.conf python3 bench/full_bench.py --out results/my-bench.json --sections all
  ```

---

## Repository Map

| Path | Purpose |
|---|---|
| `.env.example`, `fleet.conf.example` | Cluster, profile (`max-speed` / `lossless`), and 4-Spark ring topology templates |
| `build.sh`, `prepare-weights.sh` | Compile engine/frontend/tagger; download, convert (`--official` / `--abliterated`), and distribute shards |
| `start.sh`, `stop.sh`, `status.sh`, `smoke.sh` | Cluster lifecycle, health/memory/hairpin status, and live smoke checks |
| `vision-enc.sh`, `vision.Dockerfile` | Optional multimodal image & video encoder sidecar (`dsgx10-vision:v2`) |
| `cfmlp_wave3.bin` | Recalibrated Wave-3 speculative confidence MLP gate (`Val BCE 0.592 → 0.371`) |
| `networking/` | ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag.c`, `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, `cx7-hairpin.service`) |
| `training/` | 4-Spark parallel FP8-STE DSpark drafter self-distillation & CF_MLP recalibration scripts |
| `bench/`, `results/` | 5-section local benchmark harness, GPU LM-head KL evaluator, and verified results |
| `docs/` | [PATCHES.md](docs/PATCHES.md) (`spark-max` commits), [HAIRPIN.md](docs/HAIRPIN.md), [TUNING.md](docs/TUNING.md), [UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) |
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 25 `spark-max` commits (Waves 1–8) baked in |

---

## Troubleshooting

- **Rank 0 has less free RAM than ranks 1–3 (smaller session store):** Commit `262fccd` automatically evicts Linux page cache from `~/dsgb10` (`engram-src`), `~/.cache/huggingface`, and `ckpt-ablit` at startup. If you store large extra training dumps on rank 0, remove them or `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` before `./start.sh` so all 4 ranks allocate the full `12.00 GiB` RAM session store.
- **Hairpin `status` shows 0 hardware packets or `ring_test` fails:** Verify `sudo bash setup-nic-hairpin.sh status` shows `in_hw`, `skip_sw`, `hairpin_queue_size=8192`, and `cx7_tx_tag` running on **all 4 Sparks**, and test with Pico stopped:
  ```bash
  cd ds41f-4xgx10-switchless
  DSGB10_RING_DIRECT=3 DSGB10_RING_RSBAL=1 FLEET=../fleet.conf engine/comm/run4.sh engine/build/comm/ring_test
  ```
- **Need bit-exact zero-KL reproducibility:** Run `PROFILE=lossless ./start.sh` (see [docs/TUNING.md](docs/TUNING.md)).

---

## Credits

See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for full upstream attribution (`Picom-code/pico-dgx-ds4`, DeepSeek AI, NVIDIA CUDA/mlx5dv, and the Keys abliteration overlay).
