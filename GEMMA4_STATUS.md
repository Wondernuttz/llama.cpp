# Gemma 4 on the llama.cpp OpenVINO backend — status

Working notes for getting the Gemma 4 family running on the llama.cpp OpenVINO
backend (`-DGGML_OPENVINO=ON`) on Intel Arc Pro B70 (Battlemage, 32GB), Linux,
OpenVINO 2026.2. This is experimental, single-machine validation. It is not
production-ready; see "Known broken" below before drawing conclusions.

Branches:
- `gemma4-openvino` — core fixes (rope, masks, per-layer geometry, mmap loading)
- `static-gpu` — everything above plus llama-server fixes, profiling tooling,
  and an experimental static-shape-on-GPU mode

## Why bother

Same card, same GGUF (Qwen3-8B Q4_K_M, `-fa 1`), llama-bench head to head:

| test   | OpenVINO backend | SYCL (tuned master + AOT) | ratio |
|--------|------------------:|--------------------------:|------:|
| pp512  | 5764 t/s          | 2401 t/s                  | 2.4x  |
| pp2048 | 5423 t/s          | 1816 t/s                  | 3.0x  |
| tg128  | 75.1 t/s          | 77.2 t/s                  | ~1.0x |

Prefill is the win. Decode is bandwidth-bound and roughly unchanged on models
the backend already handles well.

## Measured Gemma 4 results (conditions matter — read them)

| measurement | number | conditions |
|---|---|---|
| 12B pp512 | 3042 t/s | llama-bench, stateful, warm graphs |
| 31B heretic pp512 | 1253 t/s | llama-bench, stateful, warm (SYCL same model: 575) |
| 12B decode | 13.2 t/s | llama-completion, stateful, warm, short prompt |
| 31B decode | 13.7 t/s | llama-completion, stateful, warm, short prompt |
| 12B decode via llama-server | 15.6 t/s | stateful, warm, short prompt, checkpoints off |
| 12B prefill via llama-server | 73 t/s small / 478 t/s large prompt | STATELESS mode (see below) |

The fast numbers above are stateful mode. **Stateful mode currently corrupts
output on large multi-chunk prompts** (see Known broken), so for real
workloads only the much slower stateless numbers apply today. Do not quote
the headline numbers without this caveat.

## What works

- 12B and 31B dense Gemma 4 Q4_K_M load and generate correct output
  (greedy-validated) in stateless mode at any tested prompt size, and in
  stateful mode for short/medium single-chunk prompts.
- 31B loads on a 30GB-RAM host via mmap weight loading (was OOM-impossible
  before; still needs ~19GB anon for extracted weights + swap headroom for
  compile transients).
- llama-server serves the backend after the day-2 fixes (web UI + OpenAI API).

## Fixes in these branches (all bisect-verified on hardware)

Core (`gemma4-openvino`):
1. RoPE: slice oversized `rope_freqs.weight`; per-node sin/cos when widths
   mix; partial-rotary passthrough.
2. iSWA mask name collision: llama.cpp names both attention masks
   `attn_inp_kq_mask`; the name-keyed tensor map silently bound one mask to
   all 48 FA nodes. Also silently corrupted long-context stateless output.
3. Per-layer attention geometry: Gemma 4 mixes 8-head/256-wide and
   1-head/512-wide KV layers; global reshapes "succeeded" with garbage.
4. **RoPE rank normalization (the GPU hang):** stateful mode emitted rank-3
   reshapes, making rotate-half multiplies rank-3 x rank-4 mixed-rank
   broadcasts. intel_gpu's `generic_eltwise_ref` kernel hangs the GPU
   (xe engine reset) on that pattern at half-width 256; half-width 128
   happens to survive. Unsqueeze to rank-4 fixes it. Also fixes a latent
   TYPE_NORMAL stateful interleave bug.
5. mmap weight loading (`buffer_from_host_ptr` + a dedicated external buffer
   type): raw weights stay file-backed instead of doubling into anon RAM.
   Bit-identical greedy outputs vs `--no-mmap`; ~9x faster model loads.
6. Stateful rewind: off-by-shape size update, ROI self-aliasing in
   `set_state`.

llama-server support (`static-gpu`):
7. TANH unary translation (Gemma logit softcap). Without it llama.cpp places
   the entire 262k-vocab output layer on CPU: ~2s/token decode and ~22s
   prompt processing through the server.
8. Zero-size tensor handling: empty-logits ubatches sent zero-row tensors
   that crashed or static-baked zero dims into cached compiled models
   (three separate fixes: supports_op rejection, dynamic-dim baking,
   scratch output tensors).
9. Stateful graph reuse safety: a graph converted from an n-token cgraph
   must not serve larger chunks (1-token cgraphs are structurally different;
   larger-through-smaller corrupts or hangs). Reuse guard + KV state
   carry-over across reconversion + size bookkeeping for mid-sequence
   conversion.
10. `--ctx-checkpoints 0` is required for usable stateful serving: SWA
    checkpointing copies the full KV state per ubatch (~2s/token tax).

## Known broken / open

- **Stateful + large multi-chunk prompts corrupts output** (e.g. 983-token
  prompt split 512+471 → degenerate text). Survives every fix above,
  including forcing the output layer to CPU f32 (tanh bisect). Suspected
  interaction at the 512 chunk/SWA-window boundary. Reproducer: greedy
  llama-completion with ~1000-token filler prompt. THIS IS THE GATE between
  the headline numbers and real workloads.
- **Stateless long-generation degradation at -c 16384**: coherent start,
  progressive collapse into token loops. Not yet bisected (4K stateless on
  the same workload was coherent). Park at -c 8192 or below.
- **Decode is host-overhead-bound, not GPU-bound**: per-step kernel
  profiling shows the GPU does ~23ms of work per 12B token while wall time
  is 77-90ms; ~3400 primitives x ~20us host launch/sync each. Static shapes
  alone do not fix this (measured). Fix direction: primitive-count
  reduction (static+stateful states, rope consolidation). 31B GPU-bound
  ceiling is ~24 t/s; don't expect more from this card.
- **31B under llama-server OOMs during compile at -c 4096** (pinned GPU
  staging pages exceed 30GB host RAM). Works under llama-completion at
  -c 1024 with 24G extra swap. Compiled-blob caching (`ov::cache_dir`)
  is the likely fix; untested.
- **Static-shape mode on GPU** (`GGML_OPENVINO_STATIC=1`): generates
  correctly after three fixes but is slower than dynamic (8.3 vs 13 t/s) —
  same host-overhead disease, plus full-ctx attention per step. Experimental
  only. NPU static path untested after these changes.
- MoE variants (gemma4 A4B family): expert FFN translation unsupported
  upstream; not addressed here.
- Hybrid linear-attention models (cache_r recurrent buffers): unsupported.

## Operational notes (B70 / xe driver)

- After any GPU kernel hang, the card stays wedged for single-digit minutes;
  anything launched in that window gives bogus timings or false failures.
  Gate every run on a trivial compile+infer sanity probe.
- One GPU workload at a time. Concurrent compile/infer on the same card
  produced wedges, D-state processes, and contaminated measurements.
- llama.cpp's warmup is 2 tokens; it does not pre-bake realistic graph
  shapes. Prime servers with a realistic-size request before real traffic.
