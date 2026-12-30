# Building a Minimal Dynamo-Style KV Router for GRPO Rollouts (and Benchmarking It on 4× RTX 3090s)

*Draft for [nikhilkuniyil.com](https://nikhilkuniyil.com) — ready for author edits.*

In Parts 1 and 2, I trained `allenai/OLMo-2-0425-1B` on **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** (OpenAI's benchmark of ~8,500 multi-step grade-school math word problems with verifiable numerical answers) with GRPO and dissected what the RL update changed inside the weights. While running those experiments, one operational reality kept staring me in the face: **60–85% of wall-clock RL training time is spent waiting on rollout generation, not backprop.**

Most GRPO tutorials treat rollout generation as a black-box `model.generate()` call. Most LLM serving posts only benchmark synthetic chat traffic. Yet GRPO rollouts hit the exact three systems bottlenecks that modern KV-aware routers like NVIDIA Dynamo were built to solve—plus one RL-specific twist:

1. **Shared prefixes:** Every group of $G$ rollouts shares the exact same prompt (and in long-context or multi-turn reasoning, multiple prompts share 2k–4k token prefixes).
2. **Heavy-tailed decode stragglers:** In our GSM8K traces, wrong reasoning chains averaged 50–70 tokens longer than correct ones, with a long tail hitting the 512-token cap.
3. **Policy weight updates:** Unlike static inference serving, RL weights change every step—meaning cached KV blocks become stale and must be invalidated cleanly.

To understand these tradeoffs from first principles, I built **`tiny-dynamo-grpo`**: a minimal, zero-dependency Python implementation (~780 lines of core stdlib code) of Dynamo's KV-aware routing primitives, paired with a trace-driven discrete-event simulator and live **4× NVIDIA RTX 3090** benchmarks running isolated `vLLM` workers.

### The Short Version (Four Systems Takeaways)

1. **Always benchmark against `rr_group`, not per-rollout Round-Robin.** Naive per-rollout Round-Robin is `3.5×` slower (`73.4s` vs. `21.2s`) on short-prefix GSM8K—a classic strawman. When all prompts share a single short prefix (`P ≈ 384`), simple prompt-level Round-Robin (`rr_group`) is already within `1.1%` of KV-aware routing (`21.23s` vs. `20.99s`).
2. **On long shared prefixes (`P = 2,048`), pure prefix routing backfires—balanced KV-aware routing wins.** `pure_prefix` achieved the highest cache hit rate (`48.3%`) yet posted the **worst wall time (`110.59s`, `6,128 tok/s`)** due to straggler pileups on cache-hot GPUs. Balanced KV-aware routing (`α = 1.0`) got the fastest wall time (`105.66s`, `6,414 tok/s`) and **slashed `p95` Time-to-First-Token by `-42%` (`463 ms → 270 ms`)** over `rr_group`.
3. **Difficulty-aware LPT scheduling turns our interpretability probe into a `-9.0%` live GPU speedup.** Ordering prompts by *prompt length* failed (`+1.8%` slower than FIFO). Ordering by a realistic noisy difficulty predictor (`r = 0.57`, matching the Layer-10 solvability probe from Part 2—zero oracle leakage) cut live 4× RTX 3090 rollout wall time by **`-9.0%` (`128.7s → 117.1s`, `+9.9%` throughput)**, capturing **88%** of the oracle upper bound (`115.6s`).
4. **Replacing global step barriers with 1-step-async versioned routing is the biggest win of all.** Using `(policy_version, block_hash)` keys in the radix tree with rolling per-worker cache invalidation cut live 4× RTX 3090 rollout wall time by **`-17.3%` (`108.2s → 89.5s`)**, group `p95` latency by **`-26%` (`16.7s → 12.4s`)**, and `p95` TTFT by **`-85%` (`481 ms → 72 ms`)**, lifting throughput **`+20.9%` (`6,266 → 7,574 tok/s`)**.

---

## 1. Architecture: Dynamo's Core Primitives in ~780 Lines of Stdlib Python

Production NVIDIA Dynamo includes distributed control planes (NATS/etcd) and disaggregated prefill-to-decode RDMA KV transfer (NIXL). To isolate the *routing* algorithms cleanly without hiding them behind infrastructure boilerplate, `tiny-dynamo-grpo` keeps every core algorithmic primitive in four readable, dependency-free files:

```text
GRPO Trainer / Client
   │  POST /v1/rollout_group  {token_ids, n=G, max_tokens, stream=true}
   ▼
router/server.py  (GRPORouterEngine, stdlib ThreadingHTTPServer)
   ├─ 1. compute_block_hashes(token_ids, block_size=16)         [router/radix.py]
   ├─ 2. policy.route(req, radix, tracker) -> RouteDecision(s)  [router/policy.py]
   ├─ 3. tracker.admit(ActiveRequest)  (immediate slot reservation)
   ├─ 4. POST http://worker_k/v1/completions (SSE stream: live TTFT + decode blocks)
   └─ 5. On first token: radix.insert(worker_k, policy_ver, hashes) + finish_prefill()

On GRPO Policy Weight Update:
   POST /admin/bump_version  (global or rolling per-worker async update)
   └─ tracker.set_worker_version(...) + radix.evict_worker(...) + radix.invalidate_below(...)
```

Four implementation details turned out to be non-negotiable once we audited and tested the router:

1. **Versioned Radix Tree (`router/radix.py`, 168 LOC):** Each 16-token block is hashed cumulatively (`h_i = blake2b(h_{i-1} || block_i)`), and the radix tree is partitioned by `policy_version`. When workers roll over from $\theta_t \to \theta_{t+1}$, stale cached prefixes can *never* falsely match newer policy requests—even while another worker is still finishing $\theta_t$.
2. **Immediate admission-slot reservation (`router/tracker.py` + `router/policy.py`):** In my first prototype, scoring only *already-generated* `active_decode_blocks` caused a classic systems bug: newly admitted workers looked "empty" until their first 16 tokens finished, causing incoming groups to flood a single GPU (`53%` idle bubble in simulation). Reserving `active_prefill_blocks + active_decode_blocks + active_seqs` immediately on admission eliminated the flood completely.
3. **SSE streaming + exact `token_ids` forwarding (`router/server.py`, 245 LOC):** Forwarding raw `token_ids` (not strings) to vLLM `/v1/completions` guarantees 1:1 alignment with vLLM's 16-token KV cache blocks, and streaming SSE chunks lets the router fire `finish_prefill()` on the first token (capturing real TTFT) and call `advance_decode()` live as decode blocks accumulate.
4. **Leaf-first bounded LRU eviction:** Both the live router and simulator mirror a finite per-worker LRU that evicts leaf blocks before shared root blocks (matching RadixAttention) and prunes descendant keys in lockstep with the radix tree.

---

## 2. Experimental Setup: Avoiding the Standard Serving-Benchmark Traps

Serving benchmarks are notoriously easy to fool. I built four guardrails directly into the hardware setup:

- **Real isolated multi-GPU hardware:** All live experiments ran on **4× NVIDIA GeForce RTX 3090 (24 GB each)**, running 4 completely independent `vLLM 0.36.0` workers (`1` GPU per worker, `bfloat16`, `--block-size 16 --enable-prefix-caching`, ports `8001–8004`)—no single-GPU multi-process illusion.
- **Real GRPO length traces, zero sampling-length confound:** Every condition replayed the exact completion lengths logged from `grpo-dissected` (`OLMo-2-0425-1B` on GSM8K: `min=18, p50=107, p95=233, max=512, mean=124.2` tokens) with `ignore_eos=True` and controlled `max_tokens`. That guarantees every routing policy executes the **exact same token workload**—100% of measured differences come from routing, KV caching, and scheduling.
- **Two contrasted regimes:** Short-prefix GSM8K (`P ≈ 384`, single shared 3-shot prompt) vs. long-shared-prefix reasoning (`P = 2,048` across 4 shared prefix buckets, heavy-tailed decode).
- **Apples-to-apples group latency:** `p50`/`p95` latency is always measured at the **prompt-group level** (arrival to last rollout completion), never per sub-request.

---

## 3. Experiment 1: Calibrating Real RTX 3090 Silicon

Before comparing routing policies, I profiled a single RTX 3090 running `OLMo-2-0425-1B` in `vLLM` to measure how much prefix caching actually buys—and how decode latency scales with batch size:

![RTX 3090 hardware profile: cold vs warm prefill TTFT and decode batch scaling](../results/figures/fig1_gpu_profile.svg)

- **Prefix caching scales dramatically with prompt length:** Warm cache hits cut TTFT from **`19.4 → 8.7 ms` (`2.2×`)** at `P = 384`, **`45.2 → 9.7 ms` (`4.7×`)** at `P = 1,024`, **`77.0 → 10.9 ms` (`7.1×`)** at `P = 2,048`, and **`137.0 → 12.9 ms` (`10.6×`)** at `P = 3,584`.
- **Decode loves batching:** Inter-token latency rises gently from `3.62 ms/tok` at `B = 1` (`276 tok/s`) to `6.92 ms/tok` at `B = 32` (`4,622 tok/s` on one GPU—a `16.7×` throughput jump for a `<2×` latency increase).

Those two curves immediately predict the entire routing story: at `P = 384`, saving `10.7 ms` of prefill barely moves the needle next to `~1–2 s` of decode; at `P = 2,048+`, saving `66–124 ms` per prefill matters *a lot*, but piling too many decode sequences onto one cache-hot GPU quickly erases that win.

---

## 4. Experiment 2: Five Routing Policies Across Both Regimes (Live 4× RTX 3090)

Each policy ran 6 GRPO steps × 32 prompt groups (`G = 8`, `1,536` rollouts) across the 4 isolated RTX 3090 workers:

![Live 4x RTX 3090 routing policies across Regime A and Regime B](../results/figures/fig2_policies_regimes.svg)

### Short-Prefix GSM8K (`P ≈ 384`, `G = 8`)

| Policy | Rollout Wall (s) | Group p95 (s) | TTFT p95 | Prefix Hit % | Throughput (tok/s) |
|---|---:|---:|---:|---:|---:|
| `rr_rollout` (strawman) | 73.40 | 11.74 | 6,183 ms | 43.1% | 3,693 |
| `rr_group` (honest baseline) | 21.23 | 2.96 | 48 ms | 43.1% | 12,769 |
| `least_loaded` ($\alpha=0$) | 21.21 | 2.98 | 47 ms | 43.1% | 12,781 |
| `pure_prefix` ($\alpha \gg 1$) | 21.38 | 2.98 | 46 ms | 43.1% | 12,680 |
| **`kv_balanced` ($\alpha=1.0$)** | **20.99** | **2.97** | **48 ms** | **43.1%** | **12,916** |

**Honest takeaway:** Comparing against per-rollout Round-Robin (`73.4s`) would let you claim a fake `3.5×` speedup. Against the real baseline (`rr_group`, `21.2s`), all four workers warm up the single 384-token prefix within one request, so KV-aware routing only trims wall time by `1.1%`.

### Long Shared Prefix (`P = 2,048`, 4 Shared Prefix Buckets, `G = 8`)

| Policy | Rollout Wall (s) | Group p95 (s) | TTFT p95 | Prefix Hit % | Throughput (tok/s) |
|---|---:|---:|---:|---:|---:|
| `rr_group` (honest baseline) | 106.02 | 15.61 | **463 ms** | 38.6% | 6,392 |
| `least_loaded` ($\alpha=0$) | 106.36 | 15.32 | 270 ms | 36.6% | 6,372 |
| `pure_prefix` ($\alpha \gg 1$) | **110.59** | **16.18** | 275 ms | **48.3%** | **6,128** |
| `kv_balanced` ($\alpha=0.5$) | 105.95 | 16.16 | 269 ms | 38.6% | 6,396 |
| **`kv_balanced` ($\alpha=1.0$)** | **105.66** | 16.10 | **270 ms** | **41.2%** | **6,414** |
| `kv_balanced` ($\alpha=2.0$) | 107.47 | 15.29 | 274 ms | 42.7% | 6,306 |

Here the Dynamo tradeoff shows up cleanly on live silicon:
- **`pure_prefix` gets trapped by its own cache hits:** it pushes hit rate up to `48.3%`, but repeatedly routes groups to the same cache-hot GPUs, creating straggler pileups that slow wall time down to **`110.59s`** (4.7% *worse* than `kv_balanced`).
- **`kv_balanced (α = 1.0)`** sits on the sweet spot of the Pareto frontier: fastest overall wall time (`105.66s`, `6,414 tok/s`) while **slashing `p95` TTFT by `-42%` (`463 ms → 270 ms`)** compared to `rr_group`.

---

## 5. Experiment 3: Turning Interpretability into a `-9.0%` Systems Speedup (LPT Scheduling)

In synchronous GRPO, every step blocks at a barrier until the single slowest straggler finishes. Classic scheduling theory (Longest-Processing-Time-First, LPT) says you should dispatch the *longest* jobs first so they overlap with shorter jobs instead of starting late and extending the tail.

The catch is that you don't know a rollout's length before generating it. **Except in Part 2 (`grpo-dissected`), we discovered two things:** (1) wrong math answers ramble 50–70 tokens longer than right ones, and (2) a lightweight linear probe on the prompt's residual stream predicts problem pass rate with **`r = 0.57`** before generating a single token.

I tested four step-ordering strategies on live 4× RTX 3090s (`P = 2,048`, `kv_balanced α=1.0`, `max_concurrency = 8`):

![Difficulty-aware LPT scheduling on live 4x RTX 3090s](../results/figures/fig3_lpt_scheduling.svg)

| Ordering Strategy | Rollout Wall (s) | Δ vs. FIFO | Throughput (tok/s) |
|---|---:|---:|---:|
| `fifo` (baseline) | 128.66 | — | 5,267 |
| `lpt_prompt_len` (prompt length proxy) | **131.03** | **+1.8% slower** | 5,172 |
| **`lpt_est_decode` (`r = 0.57` probe-calibrated)** | **117.10** | **`-9.0%`** | **5,787 (+9.9%)** |
| `lpt_oracle` (future ground-truth upper bound) | 115.55 | `-10.2%` | 5,865 |

Two crisp lessons jump right out:
1. **Prompt length is a bad straggler proxy:** Sorting by prompt length actually made wall time `+1.8%` *worse*—short word problems can trigger long, looping wrong derivations.
2. **Even a noisy `r = 0.57` predictor captures `88%` of the oracle speedup:** Without touching ground truth, dispatching predicted-hard prompts first cut live 4× GPU rollout wall time by **`-9.0%`** (`+9.9%` throughput).

*(I also tested **straggler-aware group splitting** at `G = 16` in Experiment 4: splitting a group across workers shaved only `1.9%` off wall time (`36.67s → 35.96s`) while **spiking `p95` TTFT by `8×` (`52 ms → 413 ms`)** due to extra concurrent prefills and lost intra-worker decode batching—another clean case where keeping `n=G` intact on one worker is usually better unless groups are massive.)*

---

## 6. Experiment 5: Sync Step Barriers vs. 1-Step-Async Versioned Radix Tree

The single largest bottleneck in synchronous GRPO isn't prefill or intra-step routing—it's the **step barrier itself**, where 3 GPUs sit idle waiting for the 1 remaining straggler before flushing all KV caches and loading new weights.

With our versioned radix tree `(policy_version, block_hash)`, workers don't need a stop-the-world global flush. In `async_1step` mode, prompt groups stream continuously across the cluster while workers roll over to `policy_version + 1` one by one:

![Sync step barrier vs 1-step-async versioned radix tree on live 4x RTX 3090s](../results/figures/fig4_sync_vs_async.svg)

| Execution Mode (`P = 2,048`, 4× RTX 3090) | Rollout Wall (s) | Group p95 (s) | TTFT p95 | Prefix Hit % | Throughput (tok/s) |
|---|---:|---:|---:|---:|---:|
| `sync` (step barrier + global flush) | 108.15 | 16.68 | 481 ms | 40.6% | 6,266 |
| **`async_1step` (versioned rolling rollover)** | **89.48 (-17.3%)** | **12.35 (-26.0%)** | **72 ms (-85.0%)** | **56.9%** | **7,574 (+20.9%)** |

Eliminating the synchronous step barrier delivered a **`-17.3%` live wall-clock speedup**, cut group `p95` latency by **`-26%`**, slashed `p95` TTFT by **`-85%` (`481 ms → 72 ms`)**, and raised prefix hit rate from `40.6% → 56.9%`—all with zero stale-version prefix contamination.

---

## 7. A Practitioner's Playbook for RL Rollout Serving

If you're building or tuning a multi-GPU GRPO rollout cluster, here is the prioritized order of what actually moved wall-clock time on real hardware:

1. **First, break the synchronous barrier (1-step-async + versioned radix keys):** Worth **`-17.3%` wall time and `+20.9%` throughput** on 4 GPUs (even larger at 8–16 GPUs), with the tradeoff of 1-step off-policy staleness (which PPO/GRPO clipping already handles).
2. **Second, schedule predicted-hard prompts first (LPT):** Worth **`-9.0%` wall time** in synchronous GRPO with zero algorithmic staleness—just don't use prompt length as your proxy; use a lightweight difficulty/length predictor.
3. **Third, use balanced KV-aware routing (`α ≈ 1.0`) when prefixes are long and shared:** Cuts `p95` TTFT by **`-42%`** over `rr_group` while avoiding `pure_prefix`'s straggler pileups—and make sure your slot tracker reserves in-flight prefill + sequence slots immediately on admission.
4. **Skip group splitting (`G=16 → 8+8`) unless single-GPU KV memory forces it:** Keeping `n=G` intact preserves continuous-batching decode efficiency and avoids `8×` TTFT spikes.

**Limitations:** Benchmarks used `OLMo-2-0425-1B` on 4× RTX 3090s with controlled `ignore_eos=True` trace lengths (to eliminate sampling noise) and simulated rolling weight-version bumps via vLLM `/reset_prefix_cache` rather than full NCCL weight broadcasts; measuring the exact reward/KL staleness frontier of 1-step-async GRPO training is the natural Phase 2 follow-up.

**Code & Reproducibility:** Every line of the router, discrete-event simulator, 21 unit + live HTTP/SSE tests, raw 4× RTX 3090 JSON logs, and SVG figure scripts lives in [github.com/nikhilkuniyil/tiny-dynamo-grpo](https://github.com/nikhilkuniyil/tiny-dynamo-grpo).
