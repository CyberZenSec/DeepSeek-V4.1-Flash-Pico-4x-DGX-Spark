# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`15.5–16.6K tok/s` cold, `14.8K` @ 813K, `14.5K` @ 961K, `0.280 s` cached `3.43M eff tok/s`, `236.1×`) and decode (`257.5` std 1u OFF / `209.4` std 1u ON / `258.4–267.4` code / **`484.7–492.5` `COPY=1` verbatim file rewrite & OpenAI `prediction` (`+62%`)** / `202.7` @ 961K / **`1,449.2` @ 56u & `1,425.6` @ 60u OFF [SLO PASS, `0.652–0.670 s` TTFT p95, `28.4–26.3 tok/s` mean, exact batch argmax] / `1,381.5–1,400.5` `bench_t distinct 60` / `1,539–1,582` `copies 60` / `1,346.1` @ 48u OFF / `1,156.0` @ 60u ON [SLO PASS, `0.856 s` TTFT p95, `20.8 tok/s` mean]**), verified across the full 5-section + IQ benchmark (**`81.5%`** MMLU-Pro 200 [paired 100: **`84.0%` OFF / `85.0%` ON**], **`97.5%`** GSM8K 200, **`95.7%`** HumanEval 164, `100%` RULER MN & QA 16K–256K [`14/15` near-AGG], **`0` DSML leaks / `0` invalid JSON**, improved **`0.0210` nats prefill KL / `0.1766` nats matched KL**, `0.0 MiB` swap).
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference, sets `DSGB10_WIDE_BF16RS=0`) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_DRAFT_FP4=1`, `--slots 60 --big-slots 1`, `DSGB10_WIDE=480`, single-read tiled BF16X LM-head GEMM `DSGB10_HEAD_GEMM=1`, 1-read 320T `k_rmsnorm_5120`, stream-overlapped `DSGB10_WIDE_PIPE=2` (`BLOCKS=12`, exact FP32 wire under `WIDE_BF16RS=0`), 60-slot exact-solo `DSGB10_COPY=1` (`EXACT_SOLO=136`, `0.22 GiB` VRAM), 32-CTA wide sampler, one-pass `Draft::accept_wide` + `kFlagSpecAccept`, packed `kCmdBatchPrefill` (`DSGB10_BATCH_PREFILL_PACKED=1`) + `WAIT_MS=6,5,35`, adaptive `DSGB10_WIDE_ATTN_SPLITS=1`, multi-CTA OEA, single-read wide Markov, parallel batch gate, external `--draft-weights`, and `12.00 GiB` session store).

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
| **Wide MXFP4 & Gate** | `DSGB10_WIDE_FP4` / `WIDE_THRESH` / `WIDE_COST` | `7` / `0.12` / `24,2.2,80,0.12` | unset / unset / `24,2.2,57,1.1` | 488-TFLOPS MXFP4 wide decode (`wqb + wob + FP8 gate_8`, FP8 `sh` overlapped on `sb`) + lossless wide gate cap (`WIDE_THRESH=0.12`) unlocking **1,404.6 tok/s @ 60u OFF & 1,139.4 tok/s @ 60u ON (ALL 60u SLO PASS, exact batch argmax)** |
| **Slots, Wide Accept & Coalescing** | `--slots` / `--big-slots` / `DSGB10_WIDE` / `BATCH_PREFILL` / `WAIT_MS` | `60` / `1` / `480` / `512,4` / `6,5,35` | `60` / `1` / `480` / `512,4` / `6,5,35` | **100% lossless:** 1× 1M + 59× 128K slots (67 units, `~6.2 GiB` free VRAM), 480-row wide buckets (`G=8` for all 60 slots), single-read coded LM head (`G=5..16`), 32-CTA wide sampler, one-pass `Draft::accept_wide` + `kFlagSpecAccept`, unified idle burst coalescing (`6,5,35` ms) |
| **Packed Burst Prefill** | `DSGB10_BATCH_PREFILL_PACKED` | `1` *(default)* | `1` *(default)* | **100% lossless:** `kCmdBatchPrefill` routes coalesced short-prompt bursts (`N>=2, total_tok>=768, max_len<=128`) through fast Blackwell prefill, cutting 60u TTFT p95 **2.75–2.84×** (`1.84 → 0.67 s` OFF, `2.48 → 0.87 s` ON) |
| **Wide Kernel Suite (Wave 7B–8)** | `DSGB10_HEAD_GEMM` / `WIDE_PIPE` / `WIDE_PIPE_BLOCKS` / `WIDE_ATTN_SPLITS` / `WIDE_BF16RS` | `1` / `2` / `12` / `1` / `1` | `1` / `2` / `12` / `1` / `0` | Wave 8 single-read tiled BF16X LM-head GEMM (`M=32..576`, `0.000e+00` diff, `+26–42 tok/s`), 1-read 320T `k_rmsnorm_5120`, stream-overlapped 2-strip wide MoE bulk AR+HC (`allreduce_bulk_hc_strip`, `12` blocks, honors `WIDE_BF16RS=0` in `lossless`), adaptive `sparse_attn` splits (`splits=1` for `R>=48`), multi-CTA OEA, wide `l2pf` skip, vectorized `hc_post_pre`, single-read `markov_wide`, parallel 64-thread batch gate |
| **Opt-in Batch Relax** | `DSGB10_RELAX_BATCH` / `_GAP` / `_P` / `_THRESH` | unset (`0`, exact argmax) | unset | Opt-in near-tie batch spec accept w/ per-slot `NOREP=2048` (kept OFF by default to preserve exact batch argmax) |
| **60-Slot Copy-Draft Graph (Wave 8)** | `DSGB10_COPY` / `EXACT_SOLO` / `WIDE_EXACT` / `NORM_EXACT` | `1` / `136` / `95` / `1` | `1` / `136` / `95` / `1` | **100% lossless:** 1-entry exact-solo copy-step graph (`nbents = cg ? 1 : sp.bents`, only `0.22 GiB` VRAM at 60 slots, `0.0 MiB` swap at `961K`), boosting verbatim file edits & OpenAI `prediction` **`+62%` (`305 → 484.7–492.5 tok/s`)** with zero impact on non-copy `c=1` or `c=60` |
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
