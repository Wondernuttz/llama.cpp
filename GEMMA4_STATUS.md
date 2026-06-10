# Gemma 4 on the llama.cpp OpenVINO backend — status

Working branch for getting the Gemma 4 family running on the new OpenVINO
backend (`-DGGML_OPENVINO=ON`), targeting Intel Arc Pro B70 (Battlemage, 32GB).
Goal: serve dense Gemma 4 Q4 models (including QAT drops) with OpenVINO's
prefill performance instead of SYCL's.

## Why bother

Same card, same GGUF (Qwen3-8B Q4_K_M, `-fa 1`), measured head to head:

| test   | OpenVINO backend | SYCL (tuned master + AOT) | ratio |
|--------|------------------:|--------------------------:|------:|
| pp512  | 5764 t/s          | 2401 t/s                  | 2.4x  |
| pp2048 | 5423 t/s          | 1816 t/s                  | 3.0x  |
| tg128  | 75.1 t/s          | 77.2 t/s                  | ~1.0x |

Prefill is 2.4–3x faster and barely degrades with depth. Decode is
bandwidth-bound and unchanged, as expected. For prompt-heavy workloads
(long context, RAG, game-NPC serving) this is the difference between
~10s and ~3.5s to first token on a 31B model.

## What this branch fixes (all verified)

Upstream's OpenVINO backend validates against full-attention models with one
global attention geometry (Llama 3.x, Qwen3 dense, Phi-3, Mistral). Gemma 4
breaks several of its assumptions. Three commits:

1. **RoPE translation fixes** (`openvino/utils.cpp`, `openvino/op/rope.cpp`)
   - `rope_freqs.weight` can carry more entries than `n_dims/2` (Gemma ships
     256, ggml kernels read 128) → slice before the divide.
   - Partial rotary support in NEOX mode: rotate the first `n_dims` dims,
     pass the tail through (matches ggml kernel semantics).
   - The graph-wide shared `rope_sin`/`rope_cos` pair is sized for one
     `n_dims`; Gemma 4 mixes 256- and 512-wide ropes in one graph → only
     reuse the shared pair when the width matches, else build per-node.

2. **Crash fix** (`utils.cpp`): a failed graph conversion left a null decoder
   in the cache; the next compute call dereferenced it (SIGSEGV). Null is now
   treated as a cache miss.

3. **Per-layer attention geometry** (`ggml-decoder.{h,cpp}`,
   `openvino/op/flash_attn_ext.cpp`): Gemma 4 mixes attention geometries
   across layers (most layers 256-wide heads, some 512-wide Q/K with 256-wide
   V). The decoder assumed one global head size; the stateful KV-cache
   reshape silently corrupted layout because `16 heads x 512 == 32 x 256`.
   Now `n_heads`, `n_heads_kv`, `head_size_k`, `head_size_v` are collected
   per layer from every flash-attn node, SDPA tiles K and V with their own
   widths (dk != dv), and all SWA layers are recorded instead of just the
   first one found.

**Validation:** dense Gemma 4 12B Q4_K_M produces correct, coherent output in
stateless mode (first known run of any Gemma 4 on this backend). Qwen3-8B is
unaffected by the patches (re-benched identical).

## Current blockers

1. **Stateful execution faults on Gemma** (`CL_OUT_OF_RESOURCES` from
   `clFinish`, sometimes a hang — racy). Stateless mode works but is
   unusably slow by design (re-ships KV state every step). Qwen3-8B runs
   stateful fine, so this is Gemma-specific — prime suspects are the state
   plumbing in `update_io()` / `add_extra_inputs()` meeting Gemma's dual
   cache groups (SWA + full) and per-layer head sizes. `--swa-full` does not
   help. Next step: `GGML_OPENVINO_DUMP_IR` on Qwen-stateful vs
   Gemma-stateful and diff the state shapes.

2. **Host RAM blowup during conversion.** The backend copies weights into
   anonymous host memory while building the OV graph (no mmap sharing). A
   31B Q4 model needs ~20GB+ anon and gets OOM-killed on a 30GB box even at
   `-c 1024 --no-warmup`. Scoped fix: implement `buffer_from_host_ptr` in
   the backend's device API so llama.cpp's loader keeps weights file-backed.
   (SYCL is unaffected — it streams from mmap without a conversion step.)

3. **MoE FFN translation is broken upstream** (independent of this branch):
   shared-expert output `[1,1,T,H]` + routed-experts `[1,T,E,H]` fails to
   broadcast — the experts dim is never reduced. Blocks all Gemma 4 A4B
   variants. Attention layers of those models pass with this branch's
   patches.

## In progress / next

- Stateful-mode debugging (blocker 1) — the only gate between dense Gemma 4
  and full-speed serving.
- `buffer_from_host_ptr` for mmap-backed weights (blocker 2) — unblocks 31B
  on 30GB-RAM hosts.
- Upstream issue + PR once stateful is resolved.

## Build / run notes (Linux, Arc dGPU)

```sh
source /path/to/openvino_2026.2/setupvars.sh
cmake -B build-ov -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON -DLLAMA_CURL=OFF
cmake --build build-ov --parallel
```

- Device selection: `GGML_OPENVINO_DEVICE=GPU.N` — note OpenVINO enumerates
  the iGPU first on hybrid systems (GPU.0 = iGPU, dGPUs follow). Verify with
  `ov::Core().get_available_devices()` before trusting an index.
- `GGML_OPENVINO_STATEFUL_EXECUTION=1` is the fast path (and the recommended
  GPU mode upstream) — currently broken for Gemma, see blocker 1.
- Gemma chat templates need `--jinja`.
