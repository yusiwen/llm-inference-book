# One Run: Step, Chapter, Code

> - **Status**: written - every row links a chapter with prose; rows 1 and 15 name the two stages that have no lesson yet rather than pointing at a neighbour. The page owns no measurements and adds nothing to the provenance ledger.
> - **Rule of this book**: an address is a path plus a symbol at the [pinned baseline](baseline.md); line numbers are never published. A row that says "no lesson yet" gives the code pointer and says what it cannot give.

This is the **run view**: the order one inference touches the engine, the chapter that teaches each stage, and the minfer entry that implements it. It complements two other maps: [One Run by the Numbers](one-run-by-the-numbers.md) runs the same path at toy size with arithmetic you can check by hand, and [Where the Code Lives](reading.md) is the module view, directory by directory.

Rows 1-16 are one run in engine order. Rows 17-18 are the two proof stages that decide whether you can trust it. Row numbers are addresses, not measurements. The minfer entry for each row is listed under the table, so the table stays readable at a normal column width.

| Step | What crosses the boundary | Where it is explained |
|---|---|---|
| 1 | argv -> a model path and a prompt (CLI parse, model resolution) | **no lesson yet** - the CLI host appears only in the Reading lists of [Ch 1](../01-one-token-at-a-time/index.md) and [Ch 20](../20-the-engine-loop/index.md) |
| 2 | GGUF header, metadata keys, tensor table | [Ch 2 L2-L3](../02-the-file-is-the-model/index.md) |
| 3 | the data blob mapped, not copied (mmap), and split files | [Ch 2 L4-L5](../02-the-file-is-the-model/index.md) |
| 4 | `general.architecture` -> model definition, weights registered | [Ch 19 L2-L4](../19-architectures-as-graph-construction/index.md); block formats in [Ch 4-5](../04-quantized-blocks-the-base-formats/index.md) |
| 5 | text -> ids, chat template rendered | [Ch 11 L1-L4](../11-the-tokenizer/index.md); [Ch 12 L1-L2](../12-chat-templates/index.md) |
| 6 | tokens -> a graph | [Ch 14 L1-L4](../14-the-declarative-graph/index.md); [Ch 15 L1-L2](../15-ops-nodes-and-fusion/index.md); [Ch 19 L1](../19-architectures-as-graph-construction/index.md) |
| 7 | node -> backend, splits, the one guarded fusion | [Ch 16 L1-L3](../16-backend-assignment-and-registry/index.md); [Ch 15 L3](../15-ops-nodes-and-fusion/index.md) |
| 8 | buffers: liveness sharing, two KV regions per layer | [Ch 17 L2-L3](../17-allocation-liveness-and-offload/index.md); [Ch 18 L1](../18-the-kv-cache-subsystem/index.md) |
| 9 | splits executed in build order | [Ch 16 L2-L3](../16-backend-assignment-and-registry/index.md) |
| 10 | prefill: every prompt token through the graph, last-token logits out | [Ch 20 L1](../20-the-engine-loop/index.md), on the graph built in Ch 14-19 |
| 11 | the per-op math: quantized dot, norm, rope, softmax, attention, KV write | [Ch 6-10](../06-the-dot-product-contract/index.md) |
| 12 | logits -> one id: the sampler gate chain and the grammar mask | [Ch 13 L1-L5](../13-sampling-and-constrained-decoding/index.md) |
| 13 | decode loop: one token per step, graph reused, one KV row appended | [Ch 20 L1-L3](../20-the-engine-loop/index.md); [Ch 18 L2](../18-the-kv-cache-subsystem/index.md) |
| 14 | the same graph on a device - Metal / CUDA | [Ch 21](../21-metal-the-first-backend/index.md); [Ch 22-25](../22-cuda-the-machine/index.md) |
| 15 | ids -> text, and the token that ends the run | [Ch 11 L5](../11-the-tokenizer/index.md) and [Ch 13 L4](../13-sampling-and-constrained-decoding/index.md) - the mechanism, not a run-stage lesson |
| 16 | several requests at once, streamed back | [Ch 29 L1-L3](../29-serving-and-speculation/index.md) |
| 17 | proof: golden fixtures, bitwise classes, dumps and the first divergent node | [Ch 27](../27-correctness-the-identity-gate/index.md) |
| 18 | proof: warmup, interleaved A/B, medians and a stated noise floor | [Ch 28](../28-speed-you-can-defend/index.md) |

## The minfer entry beside each row

- **1** - `crates/minfer-cli/src/main.rs`; `crates/minfer-cli/src/download/mod.rs::resolve`
- **2** - `src/gguf.rs::load_gguf_model`
- **3** - `src/gguf.rs::MmapFile`
- **4** - `src/models/mod.rs::load_model`; `src/graph/alloc.rs::register_weight`
- **5** - `src/tokenizer.rs::encode`; `src/template.rs::render_template`
- **6** - `src/graph/builder.rs::build`; `src/models/qwen2/graph.rs::build`
- **7** - `src/graph/scheduler.rs::assign_backends`; `src/graph/fusion.rs::run`
- **8** - `src/graph/alloc.rs::alloc_graph`; `src/graph/cache.rs`
- **9** - `src/graph/scheduler.rs::execute`
- **10** - `src/engine/generate.rs::generate` (prefill path)
- **11** - `src/quants.rs`; `src/kernel.rs`; `src/vec_ops.rs`; `src/graph/cpu_backend.rs`
- **12** - `src/sampler.rs::sample_with_config_grammar`
- **13** - `src/engine/generate.rs::generate` (decode path); `src/graph/cache.rs::try_reuse`
- **14** - `src/graph/metal_backend.rs`; `src/cuda.rs`; `src/graph/cuda_backend.rs`
- **15** - `src/tokenizer.rs::decode_bytes`
- **16** - `crates/minfer-cli/src/server/mod.rs::run`
- **17** - `src/models/tests.rs::llama_greedy_tokens_match_the_pinned_llama_cpp_reference`
- **18** - `crates/minfer-cli/src/bench.rs::run`; `crates/minfer-cli/src/spec_verify.rs::measure_phase`

## The two rows without a lesson

- **Step 1 (CLI parse and model resolution)** has no chapter that teaches it; the book follows the engine from a loaded file, and only cites the CLI host in Reading. The row keeps the real entry so a reader can find the code, and says "no lesson yet" instead of linking to the nearest chapter.
- **Step 15 (ids -> text and the stopping token)** has a mechanism in Chapter 11 Lesson 5 and a stop-condition policy in Chapter 13 Lesson 4, but no lesson that walks detokenisation as a stage of one run. The code address is here; the explanation is split across those two lessons.

## Reading

- [One Run by the Numbers](one-run-by-the-numbers.md) - the same path at toy size, every number a definition you can recompute
- [Where the Code Lives](reading.md) - the module view, directory by directory
- [The Build Ladder](build-ladder.md) - the order you build your tree, which is not the order a run happens
- [The minfer baseline](baseline.md) - the commit every address on this page is read at
- upstream: [minfer's own end-to-end walkthrough](https://github.com/yusiwen/minfer/blob/master/docs/inference_e2e_walkthrough/index.md) - the long stage-by-stage tour this page maps back to chapters
