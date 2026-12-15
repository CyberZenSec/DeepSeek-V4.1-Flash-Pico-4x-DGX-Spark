# DeepSeek-V4.1-Flash-1214 Production Recipe (4× NVIDIA DGX Spark)

This branch packages the validated **DeepSeek-V4.1-Flash-1214** stack on a 4× NVIDIA DGX Spark (GB10, TP=4, 400G ConnectX-7 hairpin) ring, built on top of `bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark` Wave 12 (`3448989`).

## Selected Production Configuration

```bash
PROFILE=max-speed
SLOTS=64
KV_UNITS=112
WIDE_ROWS=256
PICO_FRONT_EXTRA="--thinking --effort 25 --max-image-rows 80000 --max-image-rows-in-flight 80000 --max-body-mb 128"
MS_SET="HOST_WFE=7 PREFILL_INTERLEAVE=2 WIDE_FP4=15"
```

Why this **hybrid Wave 12** configuration won our controlled 3-axis A/B benchmark (prioritizing code quality `pass@1`, `T>0` agentic decode speed & prefix reuse, and concurrent throughput):
- **Unpruned Wave 12 quality (`PROFILE=max-speed`):** No MoE expert pruning (`DSGB10_OEA=2,24,9`, `DSGB10_THINK_OEA=2,24`, `DSGB10_THINK_EXACT=3`) and no relaxed draft acceptance (exact verification at all temperatures `T=0`, `T=0.6`, `T=1.0`, plus `DSGB10_EXACT_SOLO=136`). Lifted 10-task executable coding `pass@1` from **8/10 → 9/10** while keeping **0** Han/CJK leaks.
- **Wave 12 drafting (`cfmlp_wave12.bin`, `DRAFT_DYN=2`, `--spec-gate ratio`, `COPY_ENTER=16`):** Lifted `T=0.6` thinking decode by **+13.8%** (`105.5 → 120.1 tok/s`) and `T=1.0` thinking decode by **+20.6%** (`89.2 → 107.6 tok/s`).
- **4-bit wide concurrent decode (`WIDE_FP4=15`) + PR #17 + PR #9:** Lifted `8u@18K + cold 22K` aggregate throughput by **+29.8%** (`177.8 → 230.8 tok/s`, `22.2 → 28.8 tok/s/user`), cut warm TTFT `p95` by **4.9×** (`0.964s → 0.198s`, all 8 warm 18.5K agents packed into a single `187 ms` `batch_prefill_packed` pass), and cut cold 22K arrival TTFT by **2.26×** (`4.974s → 2.200s`) while decoding `10–22` tokens per active agent inside prefill gaps.
- **Default `--effort 25` (measured Pareto sweet spot):** Sweeping `chat/0`, `10`, `15`, `25`, `35`, `50` on `bench.py` showed a trained-anchor U-curve where `effort=25` cuts thinking tokens by **40.4%** (`1,925 → 1,146`) and mean coding wall time by **29.0%** (`19.60s → 13.91s`, **1.41× faster**) while holding **9/10 coding pass@1** and **4/4 agentic** (untrained values `10`/`15` backfire to `1,519–2,025` think tokens). Non-thinking `chat` mode (`thinking=false`, exposed via `deepseek-fast-local`) runs **5.3× faster** (`3.68s`, **169.7 tok/s**) with **4/4 agentic** and **7/10 coding**.
- **Monotonic `EFFORT_LEVELS` in `dsfront`:** Upstream `server.rs` mapped `"low" -> 50` and `"medium" -> None` (server default), which became non-monotonic (`low=50 > medium=25`) once `--effort 25` was set as the default. Patched `EFFORT_LEVELS` to strictly monotonic DeepSeek-V4.1 anchors: `none=0`, `minimal=1`, `low=25`, `medium=50`, `high=75`, `xhigh=90`, `ultra=95`, `max=100` (omitted effort still uses `--effort 25`).

## Included Patches & Community PRs

### Engine & Runtime
- **PR #15 (Dynamic buddy KV unit pool `--kv-units` + `ops::reset_unit_state`):** Replaces static `SLOTS=36 / BIG_SLOTS=5` with a `112`-unit (`7.34M`-token) binary buddy pool shared across `64` logical slots, eliminating the 5-session cap for `>64K..1M` agents (verified live with **8 concurrent ~100K-token sessions / 797K total prompt tokens in 50.6s at 15.6–16.0K tok/s**) and lifting rank-0 free device memory from `1.85 → 4.39 GiB`. Clears `g_rep_init` and all 4 `dsml_state` lanes on slot bind (`buddy_test: ALL PASS`).
- **PR #17 (`1M` warm batched prefill + `DSGB10_BATCH_MIN_MS`):** Extends `attention_p_batch` / `batch_prefill_packed` warm prefix batching from `16K` to full `1M` context and lowers the warm batch floor to `64`.
- **PR #9 (`DSGB10_PREFILL_INTERLEAVE=2`):** Decodes 2 steps for active flights between 8K prefill chunks so cold 20K–35K arrivals do not stall active decoding agents.
- **PR #26 (`fast-quality` profile + `guard_seed` + exact JSON):** Opt-in `PROFILE=fast-quality` plus host-side GPU guard re-seeding across paused decode slices (`guard_seed`).
- **PR #32:** Fixes multi-CTA OEA PDL race (`pdl_wait()` in `k_oea_pass2`).
- **PR #16:** Prevents in-place session + fork collision in `try_batch_start`.
- **PR #14:** Aligns wide-step Engram pad rows across ranks and replicates last active token.
- **PR #25:** Single race-free full-`R` `compressor_emit` launch + bounded 4 ms warm-arrival coalescing.
- **PR #18:** Early `1024` and `2048` token KV prefix snapshots (`kSnapPos`).
- **PR #13:** Opt-in ARM `WFET` host waits (`HOST_WFE=7` → drops idle `dsgb10_rank` CPU to ~2% with zero speed loss).
- **16 KB CUDA `__constant__` CJK Logit Bitmask (`engine/model/cjk_ban_mask.h`):** Masks `36,008` tokens (Han ideographs, CJK punctuation, UTF-8 Han lead bytes `0xE4..0xE9`, and 14 literal `U+FFFD` mojibake tokens) across `sample.cu`, `CERT=2` (`model.cu`), and DSpark (`dspark.cu`). Auto-enabled on non-Han prompts, auto-unlocked on Han prompts, and explicitly controllable per request via `allow_cjk: true|false` (or `chat_template_kwargs.allow_cjk`) and `DSGB10_BAN_CJK={0,1,2}`.

### Frontend (`dsfront`) & Vision
- **PR #19 (Prompt/stream disconnect cancel):** Wraps `start()` and `gen.next()` in `tokio::select!` on `tx.closed()` so client disconnects abort in-flight prefill/decode immediately (verified live: a `42,176`-token cold prompt cancelled after 1 chunk / `555 ms` / `0` decode tokens upon client drop at `0.25s`).
- **1214 `_Prompt` special-span protection & `StreamParser` control-token marking (`62063ea`):** Ports `DeepSeek-V4.1-Flash-1214`'s `_Prompt` span tracking and `tokenize_prompt` (`Tokenizer::encode_spans`, `EncodedPrompt`, `SessionTable::plan_with_spans`) so literal `<think>`, `</think>`, `<｜DSML｜...>` in user prompts, code, diffs, and tool outputs encode via plain BPE instead of control token IDs, while template markers and assistant grounding tokens (`<｜ref｜>..<｜/polygon｜>`) retain special IDs. Adds `StreamParser::set_control_marks` so plain BPE control-tag strings in reasoning, content, and tool arguments round-trip untouched (`64/64` `cargo test --lib` passing).
- **PR #11 (Track 2):** Incremental DSML tool-call streaming over SSE.
- **PR #2:** Dual Prometheus `/metrics` (`tensorfold:*` and `vllm:*` series).
- **PR #21:** Raises `LoopGuard` identical-token threshold to `512` and eliminates all-identical n-gram false positives.
- **PR #34:** `--max-tokens` defaults to `0` (follows full 1M context window instead of silently capping at `32,768`).
- **Vision scaling:** `kMaxImages=200`, `--max-image-rows 80000`, `--max-image-rows-in-flight 80000`, `--max-body-mb 128`, `dsgx10-vision:v2` pointed at `DeepSeek-V4.1-Flash-1214`.

## Reproducible Before/After A/B Benchmark (`DeepSeek-V4.1-Flash-1214`, `bench.py`)

All runs use the identical 3-axis benchmark fixture (`T=0.6`, `reasoning_effort="low"`, 10 executable coding tasks, 4 agentic tool/JSON/literal-tag checks, `T=0/0.6/1.0` + `COPY=1` + `33.8K` cache latency probes, and `8u@18K warm + 22K cold` concurrent load):

| Metric | Baseline (`fast-quality`, pre-patch) | Cand A (`fast-quality` + PR #17/#9 + `_Prompt`) | Cand B (`max-speed` W12 + PR #17/#9 + `_Prompt`) | **Winner: Cand C (`max-speed` + `WIDE_FP4=15` + PR #17/#9 + `_Prompt`)** |
|---|---:|---:|---:|---:|
| Coding `pass@1` (10 tasks) | `8/10` | `8/10` | **`9/10`** | **`9/10`** |
| Coding med decode (tok/s, ms/tok) | `117.0` (`8.55`) | `138.2` (`7.24`) | `130.4` (`7.67`) | **`134.9` (`7.41`, +15.3%)** |
| Coding mean wall (s) | `21.38` | `13.99` | `19.44` | **`17.36` (-18.8%)** |
| Agentic `pass@1` (fixed fixture) | `3/4` | **`4/4`** | **`4/4`** | **`4/4` (100%)** |
| Han/CJK leaks | `0` | `0` | `0` | **`0`** |
| `think_low` `T=0.0` (tok/s) | `92.8` | `96.0` | `104.8` | **`105.5` (+13.7%)** |
| `think_low` `T=0.6` (tok/s) | `105.5` | `105.4` | `114.5` | **`120.1` (+13.8%)** |
| `think_low` `T=1.0` (tok/s) | `89.2` | `105.4` | `110.5` | **`107.6` (+20.6%)** |
| `copy_edit` `T=0` (tok/s, secondary) | `455.4` | `454.5` | `443.9` | `427.9` |
| `33.8K` cold / warm cached TTFT (s) | `7.76` / `0.155` | `2.48` / `0.119` | `2.47` / `0.114` | **`2.61` / `0.117` (3.0× cold)** |
| `8u@18K + cold 22K` agg (tok/s, per-u) | `177.8` (`22.2/u`) | `254.8` (`31.9/u`) | `222.7` (`27.8/u`) | **`230.8` (`28.8/u`, +29.8%)** |
| `8u` warm TTFT `p50` / `p95` (s) | `0.612` / `0.964` | `0.191` / `0.192` | `0.182` / `0.183` | **`0.197` / `0.198` (4.9× p95)** |
| `8u` cold 22K arrival TTFT (s) | `4.974` | `2.304` | `2.240` | **`2.200` (2.26×)** |

## Quick Start & Reproducing the Benchmark

```bash
cp .env.example .env
# Edit .env (LISTEN_ADDR, DATA_DIR, SLOTS=36 BIG_SLOTS=5 WIDE_ROWS=256 for 128 GB Sparks, ENABLE_VISION=1)
./build.sh -j 4
./prepare-weights.sh --official
./start.sh

# Run C++ & Rust verification tests
./ds41f-4xgx10-switchless/engine/build/server/buddy_test
./ds41f-4xgx10-switchless/engine/build/model/wave12_invariants_test
./ds41f-4xgx10-switchless/engine/build/server/spec_batch_test
(cd ds41f-4xgx10-switchless/frontend && cargo test --lib)
```
