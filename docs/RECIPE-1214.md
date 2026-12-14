# DeepSeek-V4.1-Flash-1214 Production Recipe (4× NVIDIA DGX Spark)

This branch packages the validated **DeepSeek-V4.1-Flash-1214** stack on a 4× NVIDIA DGX Spark (GB10, TP=4, 400G ConnectX-7 hairpin) ring, built on top of `bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark` Wave 12 (`3448989`).

## Included Patches & Community PRs

### Engine & Runtime
- **PR #26 (`fast-quality` profile + `guard_seed` + exact JSON):** Opt-in `PROFILE=fast-quality` (non-renormalized MoE pruning with adaptive batch core, `<think>`/`DSML`/`JSON` exact-routing protection, greedy-only `RELAX=2.0`, `cfmlp_cml.bin` draft gate), plus host-side GPU guard re-seeding across paused decode slices (`guard_seed`).
- **PR #32:** Fixes multi-CTA OEA PDL race (`pdl_wait()` in `k_oea_pass2`).
- **PR #16:** Prevents in-place session + fork collision in `try_batch_start`.
- **PR #14:** Aligns wide-step Engram pad rows across ranks and replicates last active token.
- **PR #25:** Single race-free full-`R` `compressor_emit` launch + bounded 4 ms warm-arrival coalescing.
- **PR #18:** Early `1024` and `2048` token KV prefix snapshots (`kSnapPos`).
- **PR #13:** Opt-in ARM `WFET` host waits (`MS_SET="HOST_WFE=7"` → drops idle `dsgb10_rank` CPU to ~2% with zero speed loss).
- **16 KB CUDA `__constant__` CJK Logit Bitmask (`engine/model/cjk_ban_mask.h`):** Masks `36,008` tokens (Han ideographs, CJK punctuation, UTF-8 Han lead bytes `0xE4..0xE9`, and 14 literal `U+FFFD` mojibake tokens) across `sample.cu`, `CERT=2` (`model.cu`), and DSpark (`dspark.cu`). Auto-enabled on non-Han prompts, auto-unlocked on Han prompts, and explicitly controllable per request via `allow_cjk: true|false` (or `chat_template_kwargs.allow_cjk`) and `DSGB10_BAN_CJK={0,1,2}`.

### Frontend (`dsfront`) & Vision
- **PR #11 (Track 2):** Incremental DSML tool-call streaming over SSE.
- **PR #2:** Dual Prometheus `/metrics` (`tensorfold:*` and `vllm:*` series).
- **PR #21:** Raises `LoopGuard` identical-token threshold to `512` and eliminates all-identical n-gram false positives.
- **PR #34:** `--max-tokens` defaults to `0` (follows full 1M context window instead of silently capping at `32,768`).
- **Vision scaling:** `kMaxImages=200`, `--max-image-rows 80000`, `--max-image-rows-in-flight 80000`, `--max-body-mb 128`, `dsgx10-vision:v2` pointed at `DeepSeek-V4.1-Flash-1214`.

## Verified Results (`DeepSeek-V4.1-Flash-1214`, `fast-quality + HOST_WFE=7`, 1M ctx)

| Workload | Result | Notes |
|---|---|---|
| `1u` Rust code (`T=0`, 450 tok) | **162.4 tok/s E2E / 171.6 pure decode** | `3.98` accepted drafts/step, 0 Han, 0 `U+FFFD` |
| `1u` Thinking (`T=1.0`, 406 tok) | **129.3 tok/s E2E / 135.9 pure decode** | `2.01` accepted drafts/step, `finish=stop`, 0 Han |
| `8u` Concurrent Tool + JSON | **291.6 agg tok/s** | `4/4` valid tool calls, `4/4` valid JSON, 0 Han |
| `8u` Wide Batch (`T=0`, 2,400 tok) | **309.3 agg tok/s** | 2,400 tokens, 0 Han |
| `c=1..32` Concurrency Sweep (300 tok/u) | `177.0 → 829.7 agg tok/s` | `177 / 102 / 73 / 48 / 36 / 26` tok/s per user |
| Vision (`carrots.jpeg`) | **PASS** | `1214` vision weights (`266` tensors, `0.95 GiB`) |
| `1K` Early Prefix Snapshot (PR #18) | **PASS** | `cached=1024` on turn 2 of 1.9K system prompt |
| `max_tokens=65536` Uncapped (PR #34) | **PASS** | No cap header, full 1M ceiling |

## Quick Start

```bash
cp .env.example .env
# Edit .env (LISTEN_ADDR, DATA_DIR, SLOTS=36 BIG_SLOTS=5 WIDE_ROWS=256 for 128 GB Sparks, ENABLE_VISION=1)
./build.sh -j 8
./prepare-weights.sh --official
./start.sh
```
