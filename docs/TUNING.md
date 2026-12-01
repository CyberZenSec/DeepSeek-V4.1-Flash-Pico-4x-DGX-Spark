# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`15.4–16.4K tok/s` cold, `14.8K` @ 813K, `14.5K` @ 961K, `0.277 s` cached `3.47M eff tok/s`, `238.4×`) and decode (`259.4` std 1u OFF / `202.0` std 1u ON / `253.0–268.6` code / **`484.6–509.6` `COPY=1` verbatim file rewrite & OpenAI `prediction` (`+62%`)** / `194.1` @ 961K / **`1,562.3` @ 72u OFF [ALL 1..72 SLO PASS, `0.761 s` TTFT p95, `23.9 tok/s` mean, exact batch argmax] / `1,454.4–1,472.0` `bench_t distinct 72` / `1,655.5` `copies 72` / `1,289.3` @ 72u ON [ALL 1..72 SLO PASS, `0.989 s` TTFT p95, `19.2 tok/s` mean]**), plus **`6.64×` lower mixed-length (`121–898` tok) cold burst TTFT (`5,175 → 783 ms`)**, verified across the full 5-section + IQ benchmark (**`82.0%`** MMLU-Pro 200 [paired 100: **`87.0%` OFF / `83.0%` ON**], **`97.0–97.5%`** GSM8K 200, **`93.3–95.7%`** HumanEval 164, `100%` RULER MN & QA 16K–256K [`14/15` near-AGG], **`0` DSML leaks / `0` invalid JSON**, bit-identical **`0.0210` nats prefill KL / `0.1766` nats matched KL**, `0.0 MiB` swap).
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference, sets `DSGB10_WIDE_BF16RS=0`) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_DRAFT_FP4=1`, `--slots 72 --big-slots 1`, 128-bit `ctl`, `DSGB10_WIDE=480`, single-read tiled BF16X LM-head GEMM `DSGB10_HEAD_GEMM=1`, 1-read 320T `k_rmsnorm_5120`, stream-overlapped `DSGB10_WIDE_PIPE=2` (`BLOCKS=12`, exact FP32 wire under `WIDE_BF16RS=0`), 72-slot exact-solo `DSGB10_COPY=1` (`EXACT_SOLO=136`, `0.22 GiB` VRAM), 32-CTA wide sampler, one-pass `Draft::accept_wide` + `kFlagSpecAccept`, 100%-lossless packed `kCmdBatchPrefill` up to `1024` tokens (`DSGB10_BATCH_PREFILL=1024,4`, `DSGB10_BATCH_PREFILL_PACKED=1`, `WAIT_MS=6,5,35`), adaptive `DSGB10_WIDE_ATTN_SPLITS=1`, multi-CTA OEA, single-read wide Markov, parallel 128-thread batch gate, external `--draft-weights`, and `12.00 GiB` session store).

## Flag Comparison

| Subsystem | Flag | `max-speed` | `lossless` | Notes |
|---|---|---|---|---|
| **Interconnect** | `DSGB10_RING_DIRECT` / `RING_RSBAL` | `3` / `1` | `3` / `1` | 100% lossless ConnectX-7 ASIC hairpin (`USE_HAIRPIN=1`) |
| **Prefill DP** | `DSGB10_PF_DP` / `PF_SH` | `1` / `1` | `1` / `1` | 100% lossless row-sharded DP=4 attention + overlapped shared expert |
| **Prefill QK** | `DSGB10_PF_ATTN32` | `3` | `1` | `3` = Blackwell 488-TFLOPS NVFP4 sparse QK + FP8 window QK; `1` = exact FP16 |
| **Prefill `wo_a`** | `DSGB10_PF_WOA_FP8` | `1` | unset | `1` = fused MXFP8 attn out + 244-TFLOPS FP8 `wo_a` w/ vectorized FP4 epilogue (`36.5 → 17.5 ms/chunk`) |
| **Prefill `wo_b` FP4** | `DSGB10_PF_DENSE_FP4` | `4` | unset | `4` = 488-TFLOPS zero-spill MXFP4 `wo_b` prefill (L2..19, `23.5 → 17.5 ms/chunk`, frees `~0.4 GiB`/rank FP8 `wob_all`) |
| **Prefill MoE FP4** | `DSGB10_PF_MOE_FP4` | `1` | unset | `1` = 488-TFLOPS MXFP4 MoE prefill w/ `sO`-coalesced 128 B L2 atomics + half-size MXFP4 `agF` |
| **Prefill MoE** | `DSGB10_PF_MOE_AT` / `AT_BF16` / `BF16RS` / `RSB` | `10` / `1` / `1` / `16,8,8` | `0` / unset / unset / `16,8,8` | L2-resident ping-pong BF16 atomic strip combine + BF16 RS wire (`RSB=16,8,8` cuts `dnRS` `-5.3 ms/chunk`) |
| **Prefill mHC** | `DSGB10_PF_MHC_PARTS` | `1` | unset | 1-part mHC boundary |
| **Decode Dense FP4** | `DSGB10_DEC_FP4` / `DEC_FP4_SKIP` | `15` / `2` | unset | Startup GPU MSE-optimal MXFP4 L3 dense decode across all `1..16` rows (`sh+wob+woa+wqb`, layers `0,1,39` exact FP8; incl. `k_moe_up_r16`/`k_moe_down_r16` `sh4`, `-3.9 ms`/8-row, `-3.6 ms`/9-row) |
| **Decode Gate FP8** | `DSGB10_DEC_GATE` | `1` | unset | Startup GPU FP8-L1 decode router gate across `1..16` rows (L2..38, keeping L0/L1/L39 exact BF16, `-73 MB`/step) |
| **L2 Prefetch** | `DSGB10_L2PF` | MXFP4-tight (`w1=60..w4=35`) | FP8-sized (`w1=110..w4=60`) | **100% bit-exact:** right-sized L2 prefetch budgets for MXFP4 weights (`-1.3 ms`/step, `+10–14 tok/s` 1-user) |
| **Drafter FP4** | `DSGB10_DRAFT_FP4` | `1` | `1` | **100% output-lossless:** MXFP4 DSpark shared experts + wide `wo_a/wo_b` in `draft_batch_wide` |
| **Wide MXFP4 & Gate** | `DSGB10_WIDE_FP4` / `WIDE_THRESH` / `WIDE_COST` | `7` / `0.12` / `24,2.2,70,0.24` | unset / unset / `24,2.2,57,1.1` | 488-TFLOPS MXFP4 wide decode (`wqb + wob + FP8 gate_8`, FP8 `sh` overlapped on `sb`) + calibrated lossless wide gate (`WIDE_THRESH=0.12`, `WIDE_COST=24,2.2,70,0.24`) unlocking **`1,562.3` tok/s @ 72u OFF & `1,289.3` tok/s @ 72u ON (ALL 1..72 SLO PASS, exact batch argmax)** |
| **Slots, Wide Accept & Coalescing** | `--slots` / `--big-slots` / `DSGB10_WIDE` / `BATCH_PREFILL` / `WAIT_MS` | `72` / `1` / `480` / `1024,4` / `6,5,35` | `72` / `1` / `480` / `1024,4` / `6,5,35` | **100% lossless:** 1× 1M + 71× 128K slots (79 <= 80 units, `~3.81 GiB` free VRAM on rank 0, `0.0 MiB` swap @ 961K), 128-bit zero-overhead `ctl` (slots `0..126` + `kCtlPauseHi`), 480-row wide buckets (`72×(1+5)=432<=480`, 0 extra graph bodies), single-read tiled LM head, 32-CTA wide sampler, one-pass `Draft::accept_wide` + `kFlagSpecAccept`, unified idle burst coalescing (`6,5,35` ms) |
| **Packed Burst Prefill (Wave 9B)** | `DSGB10_BATCH_PREFILL_PACKED` / `MAXLEN` / `MINTOK` | `1` / `1024` / `384` *(defaults)* | `1` / `1024` / `384` *(defaults)* | **100% lossless:** `kCmdBatchPrefill` routes coalesced bursts up to **`1024` tokens** (`N>=2, total_tok>=384`) through fast Blackwell prefill with exact per-slot compressed KV, exact `index_fused` on `L=20,24,28,32,36` for `513..1024` tokens, ring-wrap guards, and automatic sub-batching > `prefill_cap()`, cutting 8-way mixed-length p99 TTFT **`6.64×` (`5,175 → 783 ms`)** and `c=8` TTFT **`-39%` to `-44%`** |
| **Wide Kernel Suite (Wave 7B–9)** | `DSGB10_HEAD_GEMM` / `WIDE_PIPE` / `WIDE_PIPE_BLOCKS` / `WIDE_ATTN_SPLITS` / `WIDE_BF16RS` | `1` / `2` / `12` / `1` / `1` | `1` / `2` / `12` / `1` / `0` | Single-read tiled BF16X LM-head GEMM (`M=32..576`, `0.000e+00` diff), 1-read 320T `k_rmsnorm_5120`, stream-overlapped 2-strip wide MoE bulk AR+HC (`allreduce_bulk_hc_strip`, `12` blocks, honors `WIDE_BF16RS=0` in `lossless`), adaptive `sparse_attn` splits (`splits=1` for `R>=48`), multi-CTA OEA, wide `l2pf` skip, vectorized `hc_post_pre`, single-read `markov_wide`, parallel 128-thread (4-warp) batch gate |
| **Opt-in Batch Relax** | `DSGB10_RELAX_BATCH` / `_GAP` / `_P` / `_THRESH` | unset (`0`, exact argmax) | unset | Opt-in near-tie batch spec accept w/ per-slot `NOREP=2048` (kept OFF by default to preserve exact batch argmax) |
| **72-Slot Copy-Draft Graph (Wave 8–9)** | `DSGB10_COPY` / `EXACT_SOLO` / `WIDE_EXACT` / `NORM_EXACT` | `1` / `136` / `95` / `1` | `1` / `136` / `95` / `1` | **100% lossless:** 1-entry exact-solo copy-step graph (`nbents = cg ? 1 : sp.bents`, only `0.22 GiB` VRAM at 72 slots, `0.0 MiB` swap at `961K`), boosting verbatim file edits & OpenAI `prediction` **`+62%` (`305 → 484.6–509.6 tok/s`)** with zero impact on non-copy `c=1` or `c=72` |
| **Opt-in Small-M Prefill / DSML Knobs** | `DSGB10_PF_FUSE_STRIPS` / `PF_REPLAY_FP4` / `DSML_PRUNE_MINK` | `0` / `0` / `6` *(defaults)* | `0` / `0` / `6` | Kept exact/OFF by default to preserve optimal `0.0210` nats prefill KL and `0`-leak exact DSML; opt-in `DSML_PRUNE_MINK=4` speeds long `write_file` payloads `+16%` |
| **Confidence Gate** | `DSGB10_CF_MLP` | `cfmlp_wave3.bin` | `cfmlp_cml.bin` | Wave-3 recalibrated MLP (`Val BCE 0.371`) vs upstream gate |
| **Draft Depth** | `DSGB10_DRAFT_MAX` / `DRAFT_DYN` | `7` / `3` | `7` / `5` | Speculative tree depth & dynamic cutoff |
| **Relaxed Spec** | `DSGB10_RELAX_P` / `THRESH` / `MAXT` / `TGAP` | `0.005` / `0.05` / `0.25` / `1.8` | unset | High-probability relaxed draft acceptance under `CERT=1` |
| **Anti-Repetition** | `DSGB10_RELAX_NOREP` | `2048` | unset | Device-side 2048-tok trigram + 32-tok bigram guard (`0.00%` 8K loop) |
| **Solo MoE Prune** | `DSGB10_MOE_PRUNE` / `DSML_EXACT` | `0.14,4,1.0,1,0` / `1` *(default)* | unset / `1` | Row 0 protected (`0.14,4`); draft rows keep shared experts + top-1 singleton; `DSML_EXACT=1` automatically upgrades DSML tool-call blocks (`tok 128825`) to exact `kTopK=6` MoE + exact sampling (`0/764` BFCL v3 leaks, zero non-tool slowdown) |
| **Wide Batch OEA** | `DSGB10_OEA` / `MOE_PRUNE_WIDE` | `1,24,9` / `0.0,2,1` | unset | Compact `k0=1` core with `top-24` pool and guaranteed `min-2` experts/tok |
| **Drafter Weights** | `--draft-weights` | optional | optional | 100% lossless external self-distilled `.mtp.dsw` (`DRAFT_WEIGHTS_TEMPLATE`) |

## One-Off Experiments

Use `PICO_EXTRA` without editing scripts:

```bash
PICO_EXTRA="--setenv DSGB10_PF_PROF=1" ./start.sh
```
