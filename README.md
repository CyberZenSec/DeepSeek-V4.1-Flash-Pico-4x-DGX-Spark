# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.4K%20tok%2Fs%20cold%20%7C%203.47M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-259--269%201u%20%7C%20510%20COPY%20%7C%201,562%20OFF%20%7C%201,289%20ON-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(72%20slots,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 9)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,418 tok/s** cold prefill at 36K (`16,306` at 64K ON / `15,407` OFF, `15,696` at 512K OFF), **14,837 tok/s** at 813K, and **14,538 tok/s** at **~1M (`960,944` tokens in 66.1 s)** — **0.277 s cached TTFT** (`99.96%` prefix hit, **3.47M eff tok/s**, **238.4× speedup**).
- **1,562.3 tok/s OFF (`c=72`) & 1,289.3 tok/s ON (`c=72`) (`1,454.4–1,472.0 tok/s` `bench_t distinct 72`, `1,655.5 tok/s` `copies 72`) with 100% exact batch argmax (`DSGB10_RELAX_BATCH=0`) — passing Goodput SLO at ALL 16 concurrency levels (`1 → 72` streams) on BOTH Thinking OFF (`TTFT p95 0.761 s < 2 s`, `23.9 tok/s` mean / `22.4` min) AND Thinking ON (`TTFT p95 0.989 s < 2 s`, `19.2 tok/s` mean / `18.3` min — sub-1 s p95 at 72 concurrent reasoning streams)!** Single-user decode reaches **259.4 tok/s** std OFF (**253.0 median / 268.6 peak** code), **484.6–509.6 tok/s** verbatim file edits & OpenAI `prediction` (`+62%` via 72-slot exact-solo `DSGB10_COPY=1`), **1,086.6 tok/s** @ 32u, and **1,329.1 tok/s** @ 48u.
- **100%-Lossless Packed Burst Prefill up to `1024` Tokens (`ee83678`):** Extends `kCmdBatchPrefill` from `128 → 1024` tokens with exact per-slot compressed KV, exact `attn::index_fused` on `L=20,24,28,32,36` for `513–1024` tokens, ring-wrap guards, and automatic sub-batching above `prefill_cap()` (`8192`) — cutting 8-way mixed-length (`121–898` tok) cold burst p99 TTFT by **`6.64×` (`5,175 → 783 ms`)**, `c=8` TTFT by **`-39%` to `-44%`**, and lifting cold HumanEval batch throughput **`+34.4%` (`423.9 → 569.8 tok/s`, `157/164 = 95.7%`)**.
- **72-Slot Concurrency with Zero Extra Graph Bodies & Zero Swap at 1M (`7cf112d`):** Scales `kMaxSlots = kMaxSess = kMaxEnts = kWideEnts = 72` (`1× 1M + 71× 128K = 79 <= kMaxUnits=80`) with a zero-overhead 128-bit control word in the existing 16-byte `kHdr`, 128-thread (4-warp) parallel batch gate, and calibrated lossless `DSGB10_WIDE_COST=24,2.2,70,0.24`, running **194.1 tok/s** decode at **960,944 tokens** with **zero OOM and zero spill** (`462.38 / 512 GiB` peak unified RAM, **`0.0 MiB` swap** across all 4 Sparks, `3.81 GiB` free VRAM on rank 0 at idle).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 9 `1,562.3` OFF & `1,289.3` ON @ 72u exact-argmax goodput, `484.6–509.6 tok/s` `COPY=1` edits, bit-identical **`0.0210` nats prefill KL / `0.1766` nats matched KL**, paired MMLU-Pro **`87.0%` OFF** [`82.0%` 200-OFF], **`97.0–97.5%` GSM8K / `93.3–95.7%` HumanEval**, **`0` DSML leaks**) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, `DSGB10_WIDE_BF16RS=0`, keeping lossless ConnectX-7 hairpin, `HEAD_GEMM=1`, `WIDE_PIPE=2`, `COPY=1` exact-solo, `DRAFT_FP4=1`, 72 slots / `WIDE=480`, 100%-lossless packed `kCmdBatchPrefill` up to `1024` tokens, adaptive `WIDE_ATTN_SPLITS=1`, `accept_wide`, and `RSB=16,8,8`).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 7A (`264ac5b`) | Wave 7B (`8fdcb2b`) | Wave 8 (`4364327`) | **Wave 9 `spark-max` (`7cf112d`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Active slots / RAM store / Swap | `16` / 7.47 GiB | `60` / 12.00 GiB | `60` / 12.00 GiB | `60` + `COPY=1` / 12.00 GiB | **`72` (`79/80` units) + `COPY=1` / 12.00 GiB / `0.0 MiB` swap** | **4.5× slots** |
| Cold prefill, 36K (`verify_prefill`) | 10,293 (3.50 s) | 16,687 (2.16 s) | 16,619 (2.17 s) | 16,611 (2.17 s) | **16,418 tok/s** (`2.19 s`) | **+59.5%** |
| Cold prefill, 64K ON / 512K / 813K | — | 16.3K / 15.4K / 14.8K | 16.2K / 15.8K / 14.8K | 16.3K / 15.7K / 14.8K | **16.3K / 15.7K / 14.8K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | 14,566 / `0.268 s` | 14,562 / `0.275 s` | 14,525 / `0.280 s` | **14,538 (`66.1 s`) / `0.277 s` (3.47M eff, `194.1` dec)** | **238.4×** cached |
| 1-user Std OFF (`c=1` / code / `COPY` edit) | 84–147 | 264.6 / 255–274 / — | 247.9 / 256–274 / 305 | 257.5 / 258–267 / 485–493 | **259.4 / 253–269 / 485–510 tok/s** (`+62%` edit!) | **+76%–247%** |
| 8-way mixed burst p99 TTFT (`121–898` tok) | — | — | `5,175 ms` (`batch_tf`) | `5,175 ms` (`batch_tf`) | **`783 ms`** (`5,067–6,471 tok/s` packed prefill) | **6.64× lower TTFT** |
| 16-user / 48-user (`std` OFF) | 347–410 / — | 628.0 / 975.0 | 777.9 / 1,315.0 | 763.7 / 1,346.1 | **797.1 / 1,329.1 tok/s** (`275 ms` / `601 ms` p95) | **+94%–130%** @ 16u |
| **Max Goodput OFF (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 1,047.8 @ 60u (`1.84 s`) | 1,404.6 @ 60u (`0.668 s`) | 1,449.2 @ 56u / 1,425.6 @ 60u | **`1,562.3` tok/s @ 72u (`0.761 s` p95, `1,454–1,472` `bt`, `1,656` copies)** | **+49.1% vs W7A / 4.5× cap** |
| **Max Goodput ON (`standard_bench` SLO PASS)** | — *(16-slot cap)* | 780.1 @ 40u (`1.71 s`) | 1,139.4 @ 60u (`0.871 s`) | 1,156.0 @ 60u (`0.856 s`) | **`1,289.3` tok/s @ 72u (ALL 72u PASS, `0.989 s` p95)** | **+65.3% vs W7A / 4.5× cap** |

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

OpenAI-compatible endpoint: **`http://<RANK0_IP>:8888/v1`** (Bearer token in `$HOME/api-key`, served model ID `DeepSeek-V4.1-Flash-1017`, `1,048,576` max context, **72 concurrent slots**).

Day-to-day controls:
- `./status.sh` — service health, `/v1/models`, 4-node unified RAM, ConnectX-7 hardware counters.
- `./stop.sh` (or `./stop.sh --forget` to clear kept KV sessions).
- `PROFILE=lossless ./start.sh` — switch to strictly exact FP16/BF16 mode without editing `.env`.

---

## Full 5-Section Local Benchmark & IQ Summary

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 9**, commit `7cf112d` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + 72-slot exact-solo `DSGB10_COPY=1`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 9 commit `7cf112d` (27 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense across all `1..16` rows (`L=2..38`; `L=0,1,39` exact FP8) + **MXFP4** wide decode (`WIDE_FP4=7`: `wqb+wob+gate_8`, zero extra VRAM) + **FP8-L1** decode/wide router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head (single-read tiled BF16X GEMM `M=32..576`), **MXFP4** drafter head, shared experts & wide `wo_a/wo_b` (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 9 Prefill / Decode / Concurrency Flags** | `--slots 72 --big-slots 1` (`79 <= 80` units, 128-bit zero-overhead `ctl`, 128-thread parallel batch gate), `BATCH_PREFILL=1024,4` (`WAIT_MS=6,5,35`, `PACKED=1` lossless up to `1024` tokens w/ exact per-slot ckv & `index_fused` + auto sub-batching > `prefill_cap`), `WIDE=480`, `WIDE_FP4=7`, `WIDE_THRESH=0.12`, `WIDE_COST=24,2.2,70,0.24`, `HEAD_GEMM=1`, 1-read 320T `k_rmsnorm_5120`, `WIDE_PIPE=2` / `WIDE_PIPE_BLOCKS=12`, `WIDE_ATTN_SPLITS=1`, `WIDE_BF16RS=1`, `WIDE_ACCEPT=1`, `COPY=1` (`EXACT_SOLO=136`, `WIDE_EXACT=95`, `NORM_EXACT=1`, `0.22 GiB`), `DSML_EXACT=1`, `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3`, `PF_WOA_FP8=1`, `PF_DENSE_FP4=4`, `PF_MOE_FP4=1`, `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `PF_RSB=16,8,8`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, MXFP4-tight `L2PF`, `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005` (`c=1` only; exact batch argmax `RELAX_BATCH=0`), `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 259.4 (259.4) | 239.3 | 0.467 | 152.2 / 152.2 / 152.2 | 3.31 / 5.99 | **PASS** |
| 2 | 127.3 (121.8) | 234.9 | 0.459 | 216.8 / 280.1 / 285.8 | 5.94 / 20.91 | **PASS** |
| 4 | 86.1 (83.1) | 317.1 | 0.619 | 292.3 / 292.8 / 292.9 | 9.36 / 31.87 | **PASS** |
| 8 | 68.3 (65.3) | 508.7 *(513.0 `bench_t`)* | 0.994 | 211.0 / 212.3 / 212.5 | 10.47 / 31.12 | **PASS** |
| 12 | 58.7 (55.7) | 651.5 | 1.273 | 241.9 / 244.2 / 244.7 | 11.88 / 35.77 | **PASS** |
| 16 | 54.1 (51.2) | 797.1 *(713.3 `bench_t`)* | 1.557 | 272.4 / 275.3 / 275.4 | 13.57 / 39.35 | **PASS** |
| 20 | 48.5 (45.4) | 882.8 | 1.724 | 331.4 / 334.3 / 334.4 | 15.13 / 44.52 | **PASS** |
| 24 | 44.5 (41.4) | 962.0 | 1.879 | 413.8 / 417.9 / 418.2 | 16.23 / 47.63 | **PASS** |
| 32 | 37.4 (35.1) | **1,086.6** *(1,037.1 `bench_t`)* | 2.122 | 484.7 / 490.2 / 491.5 | 18.87 / 55.61 | **PASS** |
| 40 | 34.5 (32.4) | **1,251.2** | 2.444 | 582.4 / 589.5 / 590.1 | 20.91 / 60.12 | **PASS** |
| 48 | 30.7 (28.6) | **1,329.1** *(1,260.8 `bench_t`)* | 2.596 | 591.6 / 601.3 / 601.8 | 23.28 / 66.47 | **PASS** |
| 56 | 27.5 (25.7) | **1,393.8** *(1,327.9 `bench_t`)* | 2.722 | 636.5 / 648.7 / 649.6 | 25.86 / 75.73 | **PASS** |
| 60 | 26.4 (24.6) | **1,429.5** *(1,390.4 `bench_t`)* | 2.792 | 663.9 / 679.0 / 679.1 | 27.00 / 77.46 | **PASS** |
| 64 | 25.9 (24.0) | **1,487.1** *(1,401.8 `bench_t`)* | 2.904 | 706.6 / 718.1 / 718.9 | 27.59 / 79.46 | **PASS** |
| 68 | 24.8 (22.9) | **1,509.1** *(1,403.5–1,428.3 `bt`)* | 2.947 | 727.0 / 739.4 / 740.9 | 28.50 / 83.11 | **PASS** |
| **72** | **23.9 (22.4)** | **1,562.3** *(1,454–1,472 `bt` / **1,655.5** copies)* | **3.051** | **745.2 / 760.5 / 762.8** | **30.25 / 84.94** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`, Exact Batch Argmax)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 202.0 (202.0) | 192.5 | 0.251 | 176.4 / 176.4 / 176.4 | 4.08 / 11.24 | **PASS** |
| 2 | 112.0 (110.2) | 210.1 | 0.274 | 255.1 / 329.2 / 335.8 | 7.06 / 22.75 | **PASS** |
| 4 | 72.7 (70.6) | 272.6 | 0.355 | 390.7 / 391.3 / 391.3 | 11.39 / 35.70 | **PASS** |
| 8 | 53.5 (51.6) | 406.2 | 0.529 | 256.4 / 257.5 / 257.5 | 14.26 / 53.91 | **PASS** |
| 12 | 45.1 (43.2) | 509.6 | 0.664 | 298.7 / 301.3 / 301.4 | 16.74 / 61.28 | **PASS** |
| 16 | 41.1 (39.9) | 626.8 | 0.816 | 364.7 / 367.9 / 368.0 | 18.45 / 68.45 | **PASS** |
| 20 | 38.2 (36.8) | 721.3 | 0.939 | 445.5 / 449.2 / 449.8 | 19.73 / 74.72 | **PASS** |
| 24 | 34.6 (33.2) | 781.9 | 1.018 | 484.0 / 488.5 / 489.2 | 22.02 / 80.54 | **PASS** |
| 32 | 29.9 (28.4) | 893.1 | 1.163 | 532.9 / 539.5 / 540.6 | 25.33 / 93.67 | **PASS** |
| 40 | 26.8 (25.7) | **1,005.8** | 1.310 | 633.1 / 642.2 / 642.9 | 29.81 / 102.18 | **PASS** |
| 48 | 24.3 (23.4) | **1,096.7** | 1.428 | 732.5 / 742.0 / 743.2 | 35.49 / 112.12 | **PASS** |
| 56 | 22.2 (21.1) | **1,157.8** | 1.508 | 798.4 / 809.7 / 811.4 | 39.06 / 121.09 | **PASS** |
| 60 | 21.2 (20.2) | **1,184.5** | 1.542 | 839.6 / 850.4 / 851.2 | 40.29 / 123.03 | **PASS** |
| 64 | 20.8 (19.8) | **1,233.5** | 1.611 | 868.2 / 882.3 / 884.8 | 41.20 / 128.64 | **PASS** |
| 68 | 19.6 (18.8) | **1,251.5** | 1.630 | 948.8 / 961.2 / 962.4 | 43.66 / 133.19 | **PASS** |
| **72** | **19.2 (18.3)** | **1,289.3** | **1.679** | **975.2 / 989.2 / 991.3** | **44.36 / 134.51** | **MAX GOODPUT (PASS)** |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 290.4 | 0.127 | — | — | — | 198.5 |
| 16K | 13,794 | 13,920.4 | 0.991 | 96.5% | **0.204** | 67,522 | 196.6 *(216.5 cached)* |
| 32K | 27,655 | 15,205.1 | 1.819 | 96.3% | **0.252** | 109,634 | 194.4 *(215.9 cached)* |
| 64K | 55,477 | **15,406.5** *(16,306 ON)* | 3.601 | 99.7% | **0.190** | 291,596 | **209.0** *(200.7 ON)* |
| 128K | 110,800 | **15,401.4** | 7.194 | 99.8% | **0.199** | 555,889 | **209.6** |
| 256K | 221,580 | **15,385.2** | 14.402 | 99.8% | **0.218** | 1,013,965 | 195.1 *(210.3 cached)* |
| 512K | 443,622 | **15,695.8** | 28.264 | 99.95% | **0.225** | 1,970,757 | **205.2** |
| 813K | 812,771 | **14,837.2** | 54.779 | 99.91% | **0.296** | 2,743,542 | 191.9 |
| **~1M** | **960,944** | **14,538.2** | **66.098** | **99.96%** | **0.277** | **3,465,640** | **194.1** *(193.3 cached)* |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `118.7 ms` → `118.7 ms` | `131.8 ms` → **`941.4 ms`** | +0.81 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `571.2` | `878.8` / `81.0` | +878.8 think tok |
| **Solo Wall-Clock Time** | `2.632 s` | `5.438 s` | `2.07×` |
| **Paired MMLU-Pro 100 Accuracy** | **87.0%** (`87/100`, `2` cut) | **83.0%** (`83/100`, `14` cut) | `-4.0 pp` (`p=0.289`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 72` (OFF & ON) | `457.5 – 458.3` | **0.0 MiB** | **None** (`--slots 72 --big-slots 1`, `79/80` units, `WIDE=480`, `COPY=1` exact-solo `0.22 GiB`) |
| Context `0K → 813K` | `458.2 – 459.9` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`462.38`** (~`115.6`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store, `24.8 GiB` cluster RAM free) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **82.0%** (`164/200` @ **`513.8 tok/s`**; paired 100: **`87.0%` OFF / `83.0%` ON**; standalone Wave 9B: `165/200 = 82.5%`) |
| **GSM8K (200, `t=0`, OFF)** | **97.0%** (`194/200` @ **`555.7 tok/s`**, `66.8 s`; standalone Wave 9B: **`97.5%`** `195/200`) |
| **HumanEval (full 164, `t=0`, OFF)** | **93.3%** (`153/164` @ **`538.1 tok/s`** in full post-sweep suite; cold Wave 9B A/B: **`95.7%` `157/164` @ `569.8 tok/s`**, `+34.4%` vs Wave 8 `423.9 tok/s`) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **14/15** near-AGG (**88.9%** @ 32K) |
| **Exact KL & Perplexity vs Strictly Lossless** | **Bit-identical to Wave 8:** Prefill 1st-tok KL **`0.0210 nats`** · Matched-prefix decode KL **`0.1766 nats`** · PPL **`1.6181`** vs `1.1184` |
| **Structured JSON & Tool Calling (BFCL v3 & OpenAI Diagnostics)** | **BFCL v3 (764 calls, `bd141de`) & Wave 9 Multi-Mode Stress (64 calls `c=1` T=0/0.26 & `c=16` OFF/ON):** **`0` leaked DSML · `0` invalid JSON** · Full-bench **100% Tools** (`8/8`) · **91.7% JSON** (`11/12`) |
| **Spot Checks, `COPY=1` File Edit & 4K Long-Out (`NOREP=2048`)** | **5/6** Spot OFF & **6/6** Spot ON · **4K Long-Out PASS** OFF (`242.2 tok/s`, `rep16=0.0012`) & ON (`244.7 tok/s`, `rep16=0.0060`) · **`COPY=1` 3.8K Verbatim File Edit (72 slots live):** **`484.6 tok/s` e2e (`509.6` decode, `+62%`, 100% bit-exact)** |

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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 27 `spark-max` commits (Waves 1–9) baked in |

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
