# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`16.4–16.6K tok/s` cold, `14.9K` @ 813K, `14.6K` @ 961K, `0.271 s` cached `3.55M eff tok/s`) and decode (`249.8` std / `251–277` code / `271.2` 4K / `253.9` 8K / `206.6–211.4` @ 813K–961K / **`819.9` @ 48-user OFF [SLO PASS] / `835.9` `bench_t distinct 48` / `771.0` @ 40-user ON [SLO PASS]**), verified across the full 5-section + IQ benchmark (`82.5%` MMLU-Pro 200 [85% OFF / 83% ON paired], `96.5%` GSM8K 200, **`96.3%` HumanEval 164**, `100%` RULER MN & QA 16K–256K, `0.0241` nats prefill KL / `0.1800` nats matched KL, `0.0 MiB` swap).
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_DRAFT_FP4=1`, `--slots 48 --big-slots 2`, `DSGB10_WIDE=256` w/ single-pass wide `draft_batch_wide`, `DSGB10_BATCH_PREFILL=512,4` w/ `kFlagNoHead`, external `--draft-weights`, and `12.00 GiB` session store).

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
| **Drafter FP4** | `DSGB10_DRAFT_FP4` | `1` | `1` | **100% output-lossless:** MXFP4 DSpark shared experts (keeps `main_proj`/`wq_b`/`wo_a`/`wo_b` FP8 for peak chat acceptance) |
| **Wide MXFP4** | `DSGB10_WIDE_FP4` / `WIDE_COST` | `7` / `24,2.2,80,0.28` | unset / `24,2.2,57,1.1` | 488-TFLOPS MXFP4 wide decode (`wqb + wob + FP8 gate_8`, FP8 `sh` overlapped on `sb`; zero extra VRAM, unlocks 48-stream Goodput SLO PASS @ `820–836 tok/s`) |
| **Slots & Batch Prefill** | `--slots` / `--big-slots` / `DSGB10_WIDE` / `BATCH_PREFILL` | `48` / `2` / `256` / `512,4` | `48` / `2` / `256` / `512,4` | **100% lossless:** 2× 1M + 46× 128K slots (62 units, engine supports up to 60), 256-row wide buckets, single-pass wide `draft_batch_wide`, `kFlagNoHead` parallel short prefill |
| **Copy-Mode Guard** | `DSGB10_COPY` | `0` | `0` | Disables solo copy-step graph (saves `~1.5 GiB` cluster VRAM, avoids prompt-echo graph switch hang, lifts throughput) |
| **Confidence Gate** | `DSGB10_CF_MLP` | `cfmlp_wave3.bin` | `cfmlp_cml.bin` | Wave-3 recalibrated MLP (`Val BCE 0.371`) vs upstream gate |
| **Draft Depth** | `DSGB10_DRAFT_MAX` / `DRAFT_DYN` | `7` / `3` | `7` / `5` | Speculative tree depth & dynamic cutoff |
| **Relaxed Spec** | `DSGB10_RELAX_P` / `THRESH` / `MAXT` / `TGAP` | `0.005` / `0.05` / `0.25` / `1.8` | unset | High-probability relaxed draft acceptance under `CERT=1` |
| **Anti-Repetition** | `DSGB10_RELAX_NOREP` | `2048` | unset | Device-side 2048-tok trigram + 32-tok bigram guard (`0.00%` 8K loop) |
| **Solo MoE Prune** | `DSGB10_MOE_PRUNE` | `0.14,4,1.0,1,0` | unset | Row 0 protected (`0.14,4`); draft rows keep shared experts + top-1 singleton |
| **Wide Batch OEA** | `DSGB10_OEA` / `MOE_PRUNE_WIDE` | `1,24,9` / `0.0,2,1` | unset | Compact `k0=1` core with `top-24` pool and guaranteed `min-2` experts/tok |
| **Drafter Weights** | `--draft-weights` | optional | optional | 100% lossless external self-distilled `.mtp.dsw` (`DRAFT_WEIGHTS_TEMPLATE`) |

## One-Off Experiments

Use `PICO_EXTRA` without editing scripts:

```bash
PICO_EXTRA="--setenv DSGB10_PF_PROF=1" ./start.sh
```
