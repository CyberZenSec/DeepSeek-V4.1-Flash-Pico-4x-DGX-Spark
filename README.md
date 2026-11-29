# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.6K%20tok%2Fs%20cold%20%7C%203.55M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-277%20tok%2Fs%201u%20%7C%20820--836%20tok%2Fs%2048u-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(207--211%20tok%2Fs,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 6)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,562 tok/s** cold prefill at 36K (`16,364` at 64K ON, `15,958` at 128K OFF, `16,024` at 256K OFF, `15,837` at 512K OFF), **14,926 tok/s** at 813K, and **14,560 tok/s** at **~1M (`960,944` tokens in 66.0 s)** — **0.271 s cached TTFT** (`99.96%` prefix hit, **3.55M eff tok/s**, **243.8× speedup**).
- **249.8 tok/s** single-user standard decode (`250.9–266.5 tok/s` code median, peak **277.0**, **271.2 tok/s** @ 4K, **253.9 tok/s** @ 8K), **310.5 tok/s** @ 4u (`+12.3%` from R16 MXFP4), **559.5–590.6 tok/s** @ 16u, **700.5–739.0 tok/s** @ 32u, and **819.9 tok/s OFF across 48 concurrent streams (`835.9` `bench_t distinct 48`) — passing Goodput SLO at 48 streams OFF (`TTFT p95 1.76 s < 2 s`, `18.95/s` mean) & 40 streams ON (`771.0 tok/s`, `1.98 s` p95, `20.91/s` mean)!**
- **Flat 207–232 tok/s 1M-context decode:** **201.4 tok/s** at 0K, **231.7 tok/s** at 32K, **228.7 tok/s** at 128K, **212.7 tok/s** at 256K, **211.4 tok/s** at 813K, and **206.6 tok/s** at **960,944 tokens** with **zero OOM and zero layer or KV disk spill** (`456.64 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **4-Spark Parallel DSpark Self-Distillation (`training/`), Lossless MXFP4 Drafter (`DRAFT_FP4=1`) & Wave-3 Gate (`cfmlp_wave3.bin`):** Built-in FP8-STE training scripts to adapt the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) to any fine-tune or abliterated overlay, paired with a device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) delivering loop-free 4K–8K+ outputs (**271.2 tok/s** OFF / **238.1 tok/s** ON @ 4K; **224.1–253.9 tok/s** @ 8K).
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 6 maximum TPS, prefill & 48-stream goodput, bit-identical `0.0241` nats prefill KL / `0.1800` nats matched KL) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, keeping lossless ConnectX-7 hairpin, `DSGB10_DRAFT_FP4=1`, 48 slots, 256-row wide drafter, `RSB=16,8,8` & `kFlagNoHead` batch prefill).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 3 (`2d77627`) | Wave 4 (`ec71fb7`) | Wave 5 (`9bed77c`) | **Wave 6 `spark-max` (`00487ee`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | 11.54 / 7.47 GiB | 22.84 / 12.00 GiB | 22.63 / 12.00 GiB | 22.55 / 12.00 GiB | **22.00 / 12.00 GiB** (`48` slots, `0.0 MiB` swap) | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10,293 (3.50 s) | 14,557 (2.47 s) | 16,380 (2.20 s) | 16,495 (2.18 s) | **16,562 tok/s** (`2.17 s`, `RSB=16,8,8`) | **+60.9%** |
| Cold prefill, 64K ON / 128K / 256K / 512K | — | 14.3–14.5K | 16.1K / 15.9K / 15.6K / 15.3K | 16.3K / 15.8K / 15.9K / 15.7K | **16.4K / 16.0K / 16.0K / 15.8K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | 13,447 (`71.4 s`) / `0.330 s` | 14,399 (`66.7 s`) / `0.274 s` | 14,595 (`65.8 s`) / `0.273 s` | **14,560 (`66.0 s`) / 0.271 s (3.55M eff tok/s)** | **243.8×** cached |
| Decode @ Deep Context (`256K` / `813K` / `961K`) | — | — / 177.1 / 159.4 | — / — / 199.3 | 232.7 / 200.8 / 213.1 | **212.7 / 211.4 / 206.6 tok/s** (`228.7` @ 128K) | **+29.6%** vs W3 |
| 1-user Std OFF (`c=1` / `4K` / `8K`) | — | — / 233.1 / 258.5 | 235.7 / 267.7 / 269.2 | 253.8 / 274.5 / 277.9 | **249.8 / 271.2 / 253.9 tok/s** (code `251–277`) | **+81%–89%** code |
| 4-user / 16-user (`std` OFF) | — / 347–410 | — / 519 | 290 / 540 | 290.1 / 527.7 | **310.5 (`+12.3%`)/u / 559.5 (`590.6` `bench_t`)** | **+44%–61%** @ 16u |
| **Max Goodput OFF (`standard_bench` SLO PASS)** | — *(16-slot cap)* | — *(FAIL >16)* | 708.6 @ 32u | 702.2 @ 32u | **819.9 tok/s @ 48u** (`835.9` `bench_t`, `1.76 s` p95) | **3× Goodput cap** |
| **Max Goodput ON (`standard_bench` SLO PASS)** | — *(16-slot cap)* | — *(12u cap)* | 674.7 @ 32u | 698.8 @ 32u | **771.0 tok/s @ 40u** (`815.4` @ 48u, `1.98 s` p95) | **3.3× Goodput cap** |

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

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 6**, commit `00487ee` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + `DSGB10_COPY=0`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 6 commit `00487ee` (19 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense across all `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`: `wqb+wob+gate_8`, zero extra VRAM) + **FP8-L1** decode/wide router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head, **MXFP4** drafter head & shared experts (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 6 Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a` w/ FP4 epilogue), `PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `PF_RSB=16,8,8`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, `COPY=0`, MXFP4-tight `L2PF`, `--slots 48 --big-slots 2`, `WIDE=256`, `WIDE_FP4=7`, `WIDE_COST=24,2.2,80,0.28`, `BATCH_PREFILL=512,4` (`kFlagNoHead`), `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005`, `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 249.8 (249.8) | 232.0 | 0.453 | 145.5 / 145.5 / 145.5 | 3.19 / 7.22 | **PASS** |
| 2 | 132.4 (127.8) | 246.3 | 0.481 | 212.7 / 275.3 / 280.9 | 5.52 / 16.00 | **PASS** |
| 4 | 85.8 (79.4) | 310.5 | 0.606 | 355.7 / 544.1 / 561.1 | 9.06 / 32.54 | **PASS** |
| 8 | 56.3 (52.6) | 400.9 *(444.0 `bench_t`)* | 0.783 | 491.5 / 492.8 / 492.8 | 12.33 / 40.79 | **PASS** |
| 12 | 42.9 (39.9) | 456.2 | 0.891 | 634.5 / 636.4 / 636.4 | 16.49 / 68.11 | **PASS** |
| 16 | 38.9 (36.8) | 559.5 *(590.6 `bench_t`)* | 1.093 | 717.1 / 721.5 / 721.9 | 17.17 / 73.21 | **PASS** |
| 20 | 33.1 (31.1) | 591.4 | 1.155 | 840.4 / 843.9 / 844.6 | 20.27 / 77.83 | **PASS** |
| 24 | 30.2 (28.4) | 648.9 | 1.267 | 946.1 / 954.2 / 954.7 | 21.67 / 85.01 | **PASS** |
| 32 | 24.4 (23.0) | 700.5 *(739.0 `bench_t`)* | 1.368 | 1131.9 / 1139.5 / 1139.9 | 27.44 / 104.41 | **PASS** |
| 40 | 21.5 (20.2) | 764.4 | 1.493 | 1443.8 / 1456.2 / 1457.7 | 30.79 / 118.21 | **PASS** |
| **48** | **18.9 (17.5)** | **819.9** *(835.9 `bench_t`)* | **1.601** | **1746.5 / 1755.8 / 1756.9** | **35.27 / 130.63** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 196.4 (196.4) | 187.8 | 0.245 | 167.1 / 167.1 / 167.1 | 3.93 / 10.64 | **PASS** |
| 2 | 106.0 (105.7) | 201.8 | 0.263 | 254.4 / 328.9 / 335.5 | 7.66 / 22.47 | **PASS** |
| 4 | 73.3 (68.8) | 266.9 | 0.348 | 425.5 / 655.4 / 676.0 | 10.96 / 34.88 | **PASS** |
| 8 | 46.7 (44.6) | 344.0 | 0.448 | 643.9 / 645.5 / 645.6 | 19.37 / 40.85 | **PASS** |
| 12 | 37.5 (35.3) | 408.3 | 0.532 | 840.3 / 844.2 / 844.2 | 20.98 / 66.94 | **PASS** |
| 16 | 31.9 (30.4) | 476.8 | 0.621 | 1096.8 / 1100.6 / 1100.7 | 24.43 / 74.57 | **PASS** |
| 20 | 30.8 (28.6) | 550.4 | 0.717 | 1106.1 / 1110.5 / 1110.6 | 26.21 / 80.72 | **PASS** |
| 24 | 28.4 (26.9) | 631.8 | 0.823 | 969.1 / 1304.8 / 1305.1 | 29.86 / 90.85 | **PASS** |
| 32 | 23.8 (23.0) | 705.3 | 0.918 | 1540.3 / 1547.5 / 1548.1 | 35.34 / 107.57 | **PASS** |
| **40** | **20.9 (19.8)** | **771.0** | **1.004** | **1965.5 / 1975.9 / 1977.6** | **40.71 / 123.30** | **MAX GOODPUT (PASS)** |
| 48 | 18.6 (17.9) | 815.4 | 1.062 | 2316.8 / 2328.4 / 2329.6 | 46.01 / 140.48 | FAIL (TTFT 2.33 s) |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 309.1 | 0.120 | — | — | — | 201.4 |
| 16K | 13,794 | 13,228.1 | 1.043 | 96.5% | **0.204** | 67,625 | 216.4 |
| 32K | 27,655 | 14,661.2 | 1.886 | 96.3% | **0.248** | 111,366 | **231.7** |
| 64K | 55,477 | **15,575.7** *(16,364 ON)* | 3.562 | 99.7% | **0.191** | 291,053 | 220.7 |
| 128K | 110,800 | **15,957.8** | 6.943 | 99.8% | **0.197** | 561,522 | **228.7** |
| 256K | 221,580 | **16,023.5** | 13.828 | 99.8% | **0.220** | 1,007,799 | 212.7 |
| 512K | 443,622 | **15,837.0** | 28.012 | 99.95% | **0.223** | 1,989,691 | 211.0 |
| 813K | 812,771 | **14,925.8** | 54.454 | 99.91% | **0.307** | 2,644,610 | **211.4** |
| **~1M** | **960,944** | **14,559.8** | **66.000** | **99.96%** | **0.271** | **3,549,753** | **206.6** |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `110.3 ms` → `110.3 ms` | `148.2 ms` → **`713.5 ms`** | +0.60 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Wall-Clock Time** | `2.535 s` | `5.512 s` | `2.17×` |
| **Paired MMLU-Pro 100 Accuracy** | **85.0%** (`85/100`, `2` cut) | **83.0%** (`83/100`, `13` cut) | `-2.0 pp` (`p=0.75`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 48` (OFF & ON) | `447.4 – 449.4` | **0.0 MiB** | **None** (`--slots 48 --big-slots 2`, `62` units, `WIDE=256`, `DSGB10_COPY=0`) |
| Context `0K → 813K` | `449.4 – 451.0` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`456.64`** (~`114.2`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **82.5%** (`165/200`, **`425.5 tok/s`**; paired 100: `85.0%` OFF / `83.0%` ON) |
| **GSM8K (200, `t=0`, OFF)** | **96.5%** (`193/200`, **`451.5 tok/s`**) |
| **HumanEval (full 164, `t=0`, OFF)** | **96.3%** (`158/164`, **`386.8 tok/s`** — **+1.2 pp over Wave 5**) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **13/15** near-AGG |
| **Exact KL & Perplexity vs Strictly Lossless** | **Bit-identical to Wave 5:** Prefill 1st-tok KL **`0.0241 nats`** · Matched-prefix decode KL **`0.1800 nats`** · PPL **`1.6310`** vs `1.1184` |
| **Structured JSON & Tool Calling (`short` & `long`, ON/OFF)** | **87.5% Tools** (`7/8`) · **83.3% JSON** (`10/12`: `3/3` in `off_long`, `on_short`) |
| **Spot Checks & 4K–8K+ Degeneration (`NOREP=2048`)** | **5/6** Spot OFF & **6/6** Spot ON · **4K Long-Out PASS** OFF (`271.2 tok/s`, `rep16=0.0047`) & ON (`238.1 tok/s`, `rep16=0.0077`) · **8K `handbook_8k` / `code_8k`** @ **`224.1` (`1.53%` dup) / `253.9 tok/s` (`12.49%` dup)** |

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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 19 `spark-max` commits (Waves 1–6) baked in |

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
