# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.6K%20tok%2Fs%20cold%20%7C%203.50M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-257--274%20tok%2Fs%201u%20%7C%201,405%20OFF%20%7C%201,139%20ON%20(60u)-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(204%20tok%2Fs,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 7B)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,619 tok/s** cold prefill at 36K (`16,233` at 64K OFF / `16,192` ON, `16,178` at 256K OFF, `15,807` at 512K OFF), **14,872 tok/s** at 813K, and **14,562 tok/s** at **~1M (`960,944` tokens in 66.0 s)** — **0.275 s cached TTFT** (`99.96%` prefix hit, **3.50M eff tok/s**, **240.2× speedup**).
- **1,404.6 tok/s OFF & 1,139.4 tok/s ON across 60 concurrent streams (`1,335.1–1,351.1 tok/s` `bench_t distinct 60`) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) — passing Goodput SLO at ALL 13 concurrency levels (`1 → 60` streams) on BOTH Thinking OFF (`TTFT p95 0.668 s < 2 s`, `25.5 tok/s` mean / `24.1` min) AND Thinking ON (`TTFT p95 0.871 s < 2 s`, `20.7 tok/s` mean / `19.4` min)!** Single-user decode reaches **247.9 tok/s** std OFF (`223.2` std ON, **256.5–273.7** code, **270.2** @ 4K), **504.5 tok/s** @ 8u, **777.9 tok/s** @ 16u, **1,108.7 tok/s** @ 32u (`+29.7%` vs Wave 7A), and **1,315.0 tok/s** @ 48u (`+34.9%` vs Wave 7A).
- **1M-context decode with zero spill:** **216.6 tok/s** at 0K, **213.6 tok/s** at 128K, **201.8 tok/s** at 256K, **194.5 tok/s** at 512K, **194.1 tok/s** at 813K, and **204.3 tok/s** cold (**188.8** cached) at **960,944 tokens** with **60 active session slots (`1× 1M + 59× 128K`)**, **zero OOM and zero layer or KV disk spill** (`460.83 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap across all 4 Sparks).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **Wave 7B Packed Multi-Session Prefill + Profile-Guided Wide-Decode Kernel Suite:** `kCmdBatchPrefill` cuts 60-stream burst TTFT p95 by **2.75–2.84×** (`1.84 → 0.67 s` OFF, `2.48 → 0.87 s` ON); adaptive wide `sparse_attn` splits (`0/1.57M` bit diffs), multi-CTA OEA router (`-10 ms/step`), wide `l2pf` skip, vectorized `hc_post_pre` (`0/4.92M` bit diffs), fused 32-SM `allreduce_bulk_hc` + single-chunk BF16-wire RS, single-read `markov_wide`, and parallel 64-thread batch gate deliver **`+34.1%` OFF / `+46.1%` ON Goodput** over Wave 7A.
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 7B 60-stream `1,404.6` OFF / `1,139.4` ON exact-argmax batch goodput & 16.6K prefill, bit-identical `0.0241` nats prefill KL / `0.1800` nats matched KL, **`83.0%` MMLU-Pro / `97.5%` GSM8K / `95.7%` HumanEval**) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, `DSGB10_WIDE_BF16RS=0`, keeping lossless ConnectX-7 hairpin, `DSGB10_DRAFT_FP4=1`, 60 slots / `WIDE=480`, packed `kCmdBatchPrefill`, adaptive `WIDE_ATTN_SPLITS=1`, multi-CTA OEA, fused 32-SM `allreduce_bulk_hc`, single-read LM head, `accept_wide`, and `RSB=16,8,8`).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 5 (`9bed77c`) | Wave 6 (`00487ee`) | Wave 7A (`264ac5b`) | **Wave 7B `spark-max` (`8fdcb2b`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | 11.54 / 7.47 GiB | 22.55 / 12.00 GiB | 22.00 / 12.00 GiB (`48` slots) | 21.3 / 12.00 GiB (`60` slots) | **21.3 / 12.00 GiB (`60` slots, `0.0 MiB` swap)** | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10,293 (3.50 s) | 16,495 (2.18 s) | 16,562 (2.17 s) | 16,687 (2.16 s) | **16,619 tok/s** (`2.17 s`) | **+61.5%** |
| Cold prefill, 64K / 256K / 512K | — | 16.3K / 15.9K / 15.7K | 16.4K / 16.0K / 15.8K | 16.3K / 16.2K / 15.4K | **16.2K / 16.2K / 15.8K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | 14,595 (`65.8 s`) / `0.273 s` | 14,560 (`66.0 s`) / `0.271 s` | 14,566 (`66.0 s`) / `0.268 s` | **14,562 (`66.0 s`) / 0.275 s (3.50M eff, `204.3` dec)** | **240.2×** cached |
| 1-user Std OFF (`c=1` / `4K` / code) | 84–147 | 253.8 / 274.5 / 266 | 249.8 / 271.2 / 251 | 264.6 / 270.2 / 255.3 | **247.9 / 270.2 / 256.5–273.7 tok/s** (`223.2` ON) | **+75%–100%+** |
| 16-user / 32-user (`std` OFF) | 347–410 / — | 527.7 / 702.2 | 559.5 / 700.5 | 628.0 / 854.9 | **777.9 / 1,108.7 tok/s** (`0.30 / 0.49 s` p95) | **+90%–124%** @ 16u |
| **48-user OFF (`std` / `bench_t`)** | — *(16-slot cap)* | — *(32-slot cap)* | 819.9 / 835.9 | 975.0 / 994.2 | **1,315.0 / 1,225.6 tok/s** (`0.594 s` p95) | **+34.9%** vs W7A |
| **Max Goodput OFF (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 702.2 @ 32u | 819.9 @ 48u | 1,047.8 @ 60u (`1.84 s` p95) | **1,404.6 tok/s @ 60u** (**`1,335–1,351` `bt`**, **`0.668 s` p95**) | **+34.1% vs W7A / 3.75× cap** |
| **Max Goodput ON (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 698.8 @ 32u | 771.0 @ 40u (`1.98 s`) | 780.1 @ 40u (`1.71 s` p95) | **1,139.4 tok/s @ 60u** (**ALL 60u PASS**, **`0.871 s` p95**) | **+46.1% vs W7A / 3.75× cap** |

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

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 7B**, commit `8fdcb2b` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + `DSGB10_COPY=0`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 7B commit `8fdcb2b` (23 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense across all `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`: `wqb+wob+gate_8`, zero extra VRAM) + **FP8-L1** decode/wide router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head (single-read coded LM head `G=5..16`), **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 7B Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a` w/ FP4 epilogue), `PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `PF_RSB=16,8,8`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, `COPY=0`, MXFP4-tight `L2PF`, `--slots 60 --big-slots 1`, `WIDE=480`, `WIDE_FP4=7`, `WIDE_THRESH=0.12`, `WIDE_COST=24,2.2,80,0.12`, `WIDE_ATTN_SPLITS=1`, `WIDE_BF16RS=1`, `WIDE_AR_BLOCKS=32`, multi-CTA OEA, fused `allreduce_bulk_hc`, single-read `markov_wide`, parallel batch gate, `HEADG=2` (single-read `G=5..16`), `WIDE_ACCEPT=1`, `BATCH_PREFILL=512,4`, `BATCH_PREFILL_WAIT_MS=6,5,35`, `BATCH_PREFILL_PACKED=1` (`kCmdBatchPrefill`), `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005` (`c=1` only; exact batch argmax `RELAX_BATCH=0`), `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 247.9 (247.9) | 229.7 | 0.449 | 151.7 / 151.7 / 151.7 | 3.39 / 7.87 | **PASS** |
| 2 | 136.3 (133.5) | 248.0 | 0.484 | 215.9 / 278.1 / 283.6 | 5.35 / 15.09 | **PASS** |
| 4 | 89.4 (84.3) | 321.4 | 0.628 | 294.9 / 295.7 / 295.7 | 9.06 / 33.36 | **PASS** |
| 8 | 68.5 (65.8) | 504.5 *(484.0 `bench_t`)* | 0.985 | 333.8 / 335.1 / 335.3 | 10.52 / 31.09 | **PASS** |
| 12 | 57.7 (52.4) | 604.6 | 1.181 | 399.1 / 401.4 / 401.7 | 12.65 / 36.78 | **PASS** |
| 16 | 52.7 (50.0) | 777.9 *(705.1 `bench_t`)* | 1.519 | 300.1 / 302.8 / 303.3 | 14.06 / 40.41 | **PASS** |
| 20 | 47.6 (45.4) | 881.3 | 1.721 | 343.2 / 347.2 / 348.0 | 15.42 / 46.02 | **PASS** |
| 24 | 44.0 (41.6) | 969.0 | 1.893 | 392.1 / 397.5 / 398.2 | 16.66 / 48.57 | **PASS** |
| 32 | 37.5 (35.8) | **1,108.7** *(997.8 `bench_t`)* | 2.165 | 486.4 / 493.8 / 494.9 | 19.43 / 57.59 | **PASS** |
| 40 | 33.2 (31.8) | **1,226.5** | 2.395 | 585.2 / 594.9 / 595.6 | 22.27 / 65.36 | **PASS** |
| 48 | 29.9 (28.3) | **1,315.0** *(1,225.6 `bench_t`)* | 2.568 | 584.8 / 594.1 / 595.0 | 24.21 / 71.72 | **PASS** |
| 56 | 27.4 (25.9) | **1,404.4** *(1,300.3 `bench_t`)* | 2.743 | 636.0 / 645.3 / 646.2 | 26.30 / 77.71 | **PASS** |
| **60** | **25.5 (24.1)** | **1,404.6** *(1,335–1,351 `bench_t`)* | **2.743** | **657.5 / 668.2 / 668.8** | **28.28 / 83.89** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 223.2 (223.2) | 211.8 | 0.276 | 172.7 / 172.7 / 172.7 | 3.61 / 8.03 | **PASS** |
| 2 | 109.0 (107.7) | 210.5 | 0.274 | 256.7 / 330.6 / 337.2 | 7.29 / 23.01 | **PASS** |
| 4 | 73.3 (70.0) | 270.5 | 0.352 | 383.7 / 384.2 / 384.2 | 11.31 / 35.60 | **PASS** |
| 8 | 54.1 (51.9) | 403.1 | 0.525 | 450.6 / 451.3 / 451.4 | 14.26 / 50.62 | **PASS** |
| 12 | 46.9 (43.7) | 515.0 | 0.671 | 311.7 / 314.8 / 315.3 | 16.42 / 62.97 | **PASS** |
| 16 | 41.6 (39.7) | 622.4 | 0.810 | 396.6 / 399.4 / 399.6 | 18.51 / 68.68 | **PASS** |
| 20 | 37.5 (36.1) | 707.9 | 0.922 | 419.0 / 422.6 / 422.6 | 20.44 / 76.22 | **PASS** |
| 24 | 34.3 (32.1) | 755.6 | 0.984 | 485.0 / 489.6 / 490.2 | 22.43 / 83.78 | **PASS** |
| 32 | 29.1 (27.8) | 873.7 | 1.138 | 524.3 / 528.8 / 529.4 | 26.02 / 97.32 | **PASS** |
| 40 | 26.1 (24.9) | 974.5 | 1.269 | 638.1 / 645.2 / 645.8 | 29.34 / 109.66 | **PASS** |
| 48 | 23.3 (22.4) | **1,053.1** | 1.371 | 722.9 / 735.4 / 735.6 | 32.29 / 119.85 | **PASS** |
| 56 | 21.2 (20.3) | **1,113.4** | 1.450 | 782.5 / 794.9 / 796.8 | 35.21 / 134.11 | **PASS** |
| **60** | **20.7 (19.4)** | **1,139.4** | **1.484** | **858.3 / 871.5 / 873.0** | **37.44 / 138.56** | **MAX GOODPUT (PASS)** |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 289.9 | 0.128 | — | — | — | 216.6 |
| 16K | 13,794 | 13,569.3 | 1.017 | 96.5% | **0.206** | 66,786 | 203.3 |
| 32K | 27,655 | 13,936.4 | 1.984 | 96.3% | **0.254** | 108,986 | 186.0 |
| 64K | 55,477 | **16,232.5** *(16,192 ON)* | 3.418 | 99.7% | **0.191** | 291,063 | **206.9** |
| 128K | 110,800 | **15,478.1** | 7.159 | 99.8% | **0.198** | 560,641 | **213.6** |
| 256K | 221,580 | **16,177.7** | 13.697 | 99.8% | **0.218** | 1,014,314 | 201.8 |
| 512K | 443,622 | **15,807.3** | 28.064 | 99.95% | **0.218** | 2,037,740 | 194.5 |
| 813K | 812,771 | **14,871.6** | 54.652 | 99.91% | **0.295** | 2,752,611 | 194.1 |
| **~1M** | **960,944** | **14,562.0** | **65.990** | **99.96%** | **0.275** | **3,497,200** | **204.3** *(188.8 cached)* |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `118.9 ms` → `118.9 ms` | `156.7 ms` → **`721.3 ms`** | +0.60 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Wall-Clock Time** | `2.546 s` | `5.529 s` | `2.17×` |
| **Paired MMLU-Pro 100 Accuracy** | **86.0%** (`86/100`, `3` cut) | **83.0%** (`83/100`, `10` cut) | `-3.0 pp` (`p=0.508`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 60` (OFF & ON) | `452.1 – 452.9` | **0.0 MiB** | **None** (`--slots 60 --big-slots 1`, `67` units, `WIDE=480`, `DSGB10_COPY=0`) |
| Context `0K → 813K` | `452.9 – 454.4` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`460.83`** (~`115.2`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **83.0%** (`166/200` @ **`476.7 tok/s`**; paired 100: **`86.0%` OFF** / `83.0%` ON) |
| **GSM8K (200, `t=0`, OFF)** | **97.5%** (`195/200` @ **`545.1 tok/s`**) |
| **HumanEval (full 164, `t=0`, OFF)** | **95.7%** (`157/164` @ **`541.5 tok/s`**, verified 3/3 consecutive runs) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **13/15** near-AGG (**88.9%** @ 32K & 64K) |
| **Exact KL & Perplexity vs Strictly Lossless** | **Bit-identical to Waves 5–7A:** Prefill 1st-tok KL **`0.0241 nats`** · Matched-prefix decode KL **`0.1800 nats`** · PPL **`1.6310`** vs `1.1184` |
| **Structured JSON & Tool Calling (BFCL v3 & OpenAI Diagnostics)** | **BFCL v3 (764 calls across `c=1` T=0/0.26 & `c=16` OFF/ON, `bd141de`):** **`0 / 764` leaked DSML · `0 / 764` invalid JSON** (`81.7–82.2%` `c=1` / `83.8%` `c=16` OFF / `84.3%` `c=16` ON) · **OpenAI/Agentic Diagnostics:** **`60 / 60 (100%)`** incl. `tool_choice` (`none`/`required`/named), `parallel_tool_calls: false`, `response_format` (`json_object`/`json_schema`), multi-turn & streaming · Full-bench **100% Tools** (`8/8`) · **91.7% JSON** (`11/12`) |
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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 24 `spark-max` commits (Waves 1–7C) baked in |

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
