# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.7K%20tok%2Fs%20cold%20%7C%203.59M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-265%20tok%2Fs%201u%20%7C%201,048--1,059%20tok%2Fs%2060u-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(180--230%20tok%2Fs,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 7A)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,687 tok/s** cold prefill at 36K (`16,318` at 64K ON, `16,314` at 128K OFF, `16,178` at 256K OFF, `15,412` at 512K OFF), **14,839 tok/s** at 813K, and **14,566 tok/s** at **~1M (`960,944` tokens in 66.0 s)** — **0.268 s cached TTFT** (`99.96%` prefix hit, **3.59M eff tok/s**, **246.3× speedup**).
- **1,047.8 tok/s OFF across 60 concurrent streams (`1,058.8 tok/s` `bench_t distinct 60`) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) — passing Goodput SLO all the way to 60 streams OFF (`TTFT p95 1.84 s < 2 s`, `19.5 tok/s` mean / `18.6` min) & 40 streams ON (`780.1 tok/s`, `1.71 s` p95, `21.4/s` mean; `871.4 tok/s` @ 60u ON)!** Single-user decode reaches **264.6 tok/s** std OFF (`234.1` std ON, **255–274** code, **270.2** @ 4K), **466.9–482.4 tok/s** @ 8u, **628.0–629.5 tok/s** @ 16u, **854.9 tok/s** @ 32u (`+22.0%` vs Wave 6), and **975.0–994.2 tok/s** @ 48u (`+18.9%` vs Wave 6).
- **1M-context decode with zero spill:** **228.5 tok/s** at 0K, **230.1 tok/s** at 64K, **208.0 tok/s** at 256K, **201.5 tok/s** at 512K, and **180.4–184.3 tok/s** at **960,944 tokens** with **60 active session slots (`1× 1M + 59× 128K`)**, **zero OOM and zero layer or KV disk spill** (`462.47 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **One-Pass Wide DSpark Accept (`Draft::accept_wide`), Single-Read Wide LM Head (`G=5..16`), 32-CTA Sampler & Unified Burst Coalescing:** Eliminates stale DSpark KV across slot reuse, cuts multi-stream accept collectives `2*S → 2`, reads the 255 MB coded LM head once for up to 256 rows, extends `kMaxRows` to `480` (full 60-slot `G=8` `batch_prefill`), and batches simultaneous arrivals (`DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35`) without stranding request 0.
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 7A 60-stream `1,048–1,059 tok/s` exact-argmax batch goodput & 16.7K prefill, bit-identical `0.0241` nats prefill KL / `0.1800` nats matched KL) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, keeping lossless ConnectX-7 hairpin, `DSGB10_DRAFT_FP4=1`, 60 slots / `WIDE=480`, single-read LM head, `accept_wide`, `RSB=16,8,8` & coalesced `kFlagNoHead` batch prefill).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 4 (`ec71fb7`) | Wave 5 (`9bed77c`) | Wave 6 (`00487ee`) | **Wave 7A `spark-max` (`264ac5b`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | 11.54 / 7.47 GiB | 22.63 / 12.00 GiB | 22.55 / 12.00 GiB | 22.00 / 12.00 GiB (`48` slots) | **21.3 / 12.00 GiB (`60` slots, `0.0 MiB` swap)** | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10,293 (3.50 s) | 16,380 (2.20 s) | 16,495 (2.18 s) | 16,562 (2.17 s) | **16,687 tok/s** (`2.16 s`) | **+62.1%** |
| Cold prefill, 64K ON / 128K / 256K / 512K | — | 16.1K / 15.9K / 15.6K / 15.3K | 16.3K / 15.8K / 15.9K / 15.7K | 16.4K / 16.0K / 16.0K / 15.8K | **16.3K / 16.3K / 16.2K / 15.4K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | 14,399 (`66.7 s`) / `0.274 s` | 14,595 (`65.8 s`) / `0.273 s` | 14,560 (`66.0 s`) / `0.271 s` | **14,566 (`66.0 s`) / 0.268 s (3.59M eff tok/s)** | **246.3×** cached |
| 1-user Std OFF (`c=1` / `4K` / code) | 84–147 | 235.7 / 267.7 / 259 | 253.8 / 274.5 / 266 | 249.8 / 271.2 / 251 | **264.6 / 270.2 / 255.3 tok/s** (`234.1` ON) | **+80%–100%+** |
| 16-user / 32-user (`std` OFF) | 347–410 / — | 540 / 708.6 | 527.7 / 702.2 | 559.5 / 700.5 | **628.0 (`629.5` `bt`) / 854.9 tok/s** | **+53%–81%** @ 16u |
| **48-user OFF (`std` / `bench_t`)** | — *(16-slot cap)* | — *(32-slot cap)* | — *(32-slot cap)* | 819.9 / 835.9 | **975.0 / 994.2 tok/s** (`1.47 s` p95) | **+18.9%** vs W6 |
| **Max Goodput OFF (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 708.6 @ 32u | 702.2 @ 32u | 819.9 @ 48u | **1,047.8 tok/s @ 60u** (**`1,058.8` `bench_t`**, `1.84 s` p95) | **3.75× Goodput cap** |
| **Max Goodput ON (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 674.7 @ 32u | 698.8 @ 32u | 771.0 @ 40u (`1.98 s`) | **780.1 tok/s @ 40u** (`1.71 s` p95; **`871.4`** @ 60u ON) | **3.3× Goodput cap** |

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

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 7A**, commit `264ac5b` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + `DSGB10_COPY=0`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 7A commit `264ac5b` (21 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense across all `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`: `wqb+wob+gate_8`, zero extra VRAM) + **FP8-L1** decode/wide router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head (single-read coded LM head `G=5..16`), **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 7A Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a` w/ FP4 epilogue), `PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `PF_RSB=16,8,8`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, `COPY=0`, MXFP4-tight `L2PF`, `--slots 60 --big-slots 1`, `WIDE=480`, `WIDE_FP4=7`, `WIDE_THRESH=0.12`, `WIDE_COST=24,2.2,80,0.12`, `HEADG=2` (single-read `G=5..16`), `WIDE_ACCEPT=1` (`Draft::accept_wide` + `kFlagSpecAccept`), `BATCH_PREFILL=512,4`, `BATCH_PREFILL_WAIT_MS=6,5,35`, `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005` (`c=1` only; exact batch argmax `RELAX_BATCH=0`), `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 264.6 (264.6) | 244.1 | 0.477 | 149.0 / 149.0 / 149.0 | 3.21 / 7.10 | **PASS** |
| 2 | 136.1 (134.5) | 255.3 | 0.499 | 214.7 / 277.0 / 282.5 | 5.73 / 14.35 | **PASS** |
| 4 | 88.0 (82.7) | 314.8 | 0.615 | 306.7 / 307.4 / 307.4 | 9.31 / 32.40 | **PASS** |
| 8 | 63.8 (60.9) | 466.9 *(482.4 `bench_t`)* | 0.912 | 368.7 / 369.9 / 369.9 | 11.56 / 33.50 | **PASS** |
| 12 | 53.8 (50.0) | 573.0 | 1.119 | 505.4 / 508.1 / 508.3 | 13.75 / 39.24 | **PASS** |
| 16 | 45.5 (41.1) | 628.0 *(629.5 `bench_t`)* | 1.227 | 587.9 / 592.2 / 592.3 | 16.36 / 47.53 | **PASS** |
| 20 | 39.4 (37.4) | 712.3 | 1.391 | 707.9 / 711.3 / 712.2 | 18.25 / 54.31 | **PASS** |
| 24 | 35.5 (33.4) | 760.3 | 1.485 | 825.0 / 830.4 / 831.2 | 20.59 / 59.40 | **PASS** |
| 32 | 29.8 (28.2) | 854.9 *(843.9 `bench_t`)* | 1.670 | 1049.7 / 1056.3 / 1057.0 | 24.14 / 71.71 | **PASS** |
| 40 | 25.6 (24.4) | 918.9 | 1.795 | 1283.2 / 1293.6 / 1294.0 | 28.37 / 84.47 | **PASS** |
| 48 | 22.9 (21.6) | 975.0 *(994.2 `bench_t`)* | 1.904 | 1459.0 / 1468.4 / 1469.1 | 31.35 / 93.28 | **PASS** |
| 56 | 20.6 (19.6) | 1,032.3 *(1,033.9 `bench_t`)* | 2.016 | 1710.2 / 1719.5 / 1720.8 | 34.70 / 101.76 | **PASS** |
| **60** | **19.5 (18.6)** | **1,047.8** *(1,058.8 `bench_t`)* | **2.046** | **1822.0 / 1836.0 / 1836.6** | **36.70 / 109.11** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 234.1 (234.1) | 221.4 | 0.288 | 175.2 / 175.2 / 175.2 | 3.61 / 7.70 | **PASS** |
| 2 | 104.7 (103.1) | 201.2 | 0.262 | 258.9 / 333.2 / 339.8 | 7.58 / 23.15 | **PASS** |
| 4 | 75.6 (72.2) | 278.5 | 0.363 | 393.0 / 393.9 / 394.0 | 10.80 / 35.47 | **PASS** |
| 8 | 50.0 (48.4) | 374.9 | 0.488 | 503.4 / 505.6 / 505.8 | 15.41 / 55.29 | **PASS** |
| 12 | 44.4 (41.3) | 478.6 | 0.623 | 649.9 / 652.3 / 652.7 | 17.44 / 65.78 | **PASS** |
| 16 | 36.9 (34.8) | 537.2 | 0.700 | 825.5 / 827.9 / 828.3 | 20.98 / 76.64 | **PASS** |
| 20 | 32.9 (31.3) | 602.5 | 0.784 | 957.0 / 961.1 / 961.3 | 23.24 / 85.88 | **PASS** |
| 24 | 29.2 (27.9) | 643.6 | 0.838 | 1090.6 / 1096.2 / 1096.5 | 26.55 / 97.52 | **PASS** |
| 32 | 24.3 (23.4) | 717.7 | 0.934 | 1414.8 / 1421.3 / 1422.9 | 31.36 / 115.91 | **PASS** |
| **40** | **21.4 (20.4)** | **780.1** | **1.016** | **1705.1 / 1714.6 / 1715.1** | **35.89 / 135.10** | **MAX GOODPUT (PASS)** |
| 48 | 19.0 (18.1) | 832.6 | 1.084 | 2003.0 / 2013.2 / 2014.0 | 39.04 / 149.66 | FAIL (TTFT 2.01 s) |
| 56 | 16.9 (16.1) | 857.9 | 1.117 | 2338.3 / 2349.9 / 2350.7 | 43.98 / 169.05 | FAIL (TTFT 2.35 s) |
| 60 | 16.0 (15.2) | 871.4 | 1.135 | 2464.6 / 2478.0 / 2479.3 | 47.89 / 175.15 | FAIL (TTFT 2.48 s) |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 289.1 | 0.128 | — | — | — | 228.5 |
| 16K | 13,794 | 13,719.4 | 1.005 | 96.5% | **0.202** | 68,140 | 211.2 |
| 32K | 27,655 | 15,261.5 | 1.812 | 96.3% | **0.253** | 109,308 | 220.4 |
| 64K | 55,477 | **16,118.3** *(16,318 ON)* | 3.442 | 99.7% | **0.193** | 287,441 | **230.1** |
| 128K | 110,800 | **16,313.8** | 6.792 | 99.8% | **0.205** | 540,102 | 202.9 |
| 256K | 221,580 | **16,178.4** | 13.696 | 99.8% | **0.220** | 1,007,249 | 208.0 |
| 512K | 443,622 | **15,411.6** | 28.785 | 99.95% | **0.221** | 2,009,746 | 201.5 |
| 813K | 812,771 | **14,838.8** | 54.773 | 99.91% | **0.292** | 2,782,969 | 178.5 |
| **~1M** | **960,944** | **14,565.6** | **65.973** | **99.96%** | **0.268** | **3,586,864** | **180.4** *(184.3 cached)* |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `119.0 ms` → `119.0 ms` | `156.8 ms` → **`724.6 ms`** | +0.61 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Wall-Clock Time** | `2.551 s` | `5.529 s` | `2.17×` |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `2` cut) | **85.0%** (`85/100`, `7` cut) | **`+1.0 pp`** (`p=1.0`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 60` (OFF & ON) | `453.1 – 455.2` | **0.0 MiB** | **None** (`--slots 60 --big-slots 1`, `67` units, `WIDE=480`, `DSGB10_COPY=0`) |
| Context `0K → 813K` | `455.2 – 456.8` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`462.47`** (~`115.6`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **81.5%–82.5%** (`163/200` in full suite @ `435.3 tok/s`; `165/200` standalone; paired 100: `84.0%` OFF / **`85.0%` ON**) |
| **GSM8K (200, `t=0`, OFF)** | **96.5%** (`193/200`, **`476.8 tok/s`**) |
| **HumanEval (full 164, `t=0`, OFF)** | **95.1%** (`156/164`, **`403.7 tok/s`**) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **13/15** near-AGG (**88.9%** @ 16K & 64K) |
| **Exact KL & Perplexity vs Strictly Lossless** | **Bit-identical to Wave 5/6:** Prefill 1st-tok KL **`0.0241 nats`** · Matched-prefix decode KL **`0.1800 nats`** · PPL **`1.6310`** vs `1.1184` |
| **Structured JSON & Tool Calling (`short` & `long`, ON/OFF)** | **100% Tools** (`8/8`) · **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`) |
| **Spot Checks & 4K–8K+ Degeneration (`NOREP=2048`)** | **5/6** Spot OFF & **6/6** Spot ON · **4K Long-Out PASS** OFF (`270.2 tok/s`, `rep16=0.0047`) & ON (`237.5 tok/s`, `rep16=0.0077`) · **4× Concurrent 8K** `4/4 PASS` (`0.03%–4.82%` 8-gram dup, `max_consec_line=1`, `283.8 agg tok/s`) |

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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 21 `spark-max` commits (Waves 1–7A) baked in |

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
