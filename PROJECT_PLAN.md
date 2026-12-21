# GRPO-Router: Minimal KV-Aware & Straggler-Aware Rollout Routing for RL Post-Training

> **Status:** Planned (queued behind completion of `grpo-study` Articles 1 & 2).
> **Target publication:** Standalone systems article on `nikhilkuniyil.com` (separate from the `grpo-study` RL algorithm and interpretability writeups).

---

## 1. Core Thesis & Research Question

In GRPO (and RLVR post-training generally), autoregressive rollout generation consumes **60–85% of wall-clock training time**. Standard RL tutorials treat rollout generation as a black-box `model.generate()` call, while most LLM serving / KV-router posts only evaluate synthetic chat traffic.

**Primary research question:**
> *Under realistic GRPO rollout workloads (shared prefixes, heavy-tailed reasoning lengths, and periodic policy weight updates), when does a minimal (~300–500 LOC) KV-cache-aware + active-decode-slot-aware router measurably reduce rollout step time and tail latency compared to honest strong baselines (`n=G` prompt-level sharding and least-loaded routing)?*

**What this project must demonstrate:**
1. A clean, readable, Karpathy-style minimal Dynamo-inspired router (`router.py`, ~250–400 LOC) with:
   - A **versioned Radix Tree Indexer** mapping `(policy_version, cumulative_block_hash) -> set[worker_id]`.
   - An **Active Slot Tracker** tracking in-flight prefill + decode KV blocks per worker.
   - A **tunable cost function** $\text{cost}(w, r) = \alpha \cdot \text{UncachedPrefillBlocks}(w, r) + \beta \cdot \text{ActiveDecodeBlocks}(w)$ plus explicit `flush_all()` / version-bump invalidation on policy weight updates.
2. **Controlled, non-strawman benchmarks** across real multi-GPU workers (and a trace-calibrated discrete-event simulator for parameter sweeps), showing both *where KV-aware routing wins* and *where simpler baselines are already enough*.
3. **End-to-end RL integration** verifying that routing changes throughput/latency without silently corrupting policy math (exact log-prob / reward parity vs. `grpo-study`, and measured staleness impact if testing 1-step-async pipelining).

---

## 2. Systems Traps to Explicitly Avoid

Senior ML systems engineers will immediately discount a serving benchmark if any of these four confounds are present. Every design choice below exists to eliminate them:

### Trap 1: Single-GPU Multi-Worker Illusion
- **The trap:** Running 2–4 worker processes on a single 24 GB GPU means all workers share the same SMs and HBM bandwidth. "Worker 1 is stuck with a straggler while Worker 2 sits idle" is masked by GPU time-slicing, and cross-process contention adds artificial overhead.
- **How we avoid it:**
  - **Real hardware benchmark:** Rent a **2× or 4× cheap GPU node** (e.g. 2–4× RTX 3090/4090 or L4 on Vast.ai — isolated compute + HBM per worker).
  - **Calibrated simulator:** Build a fast deterministic discrete-event simulator (`sim.py`) parameterized by real measured prefill/decode latency curves on our target GPU, fed by real rollout length traces from `grpo-study`. Use the simulator to sweep $\alpha$, $G$, cluster size $W \in \{2, 4, 8, 16\}$, and prefix length, then validate key operating points on the real multi-GPU cluster.

### Trap 2: The "Per-Rollout Round-Robin" Strawman
- **The trap:** Sending the $G$ completions of prompt $q$ as $G$ independent round-robin requests and celebrating that KV-aware routing beats it. Any sane synchronous GRPO harness simply sends `(prompt=q, n=G)` as one batched request to one worker (vLLM/SGLang prefills $q$ once and forks $G$ decodes locally).
- **How we avoid it — mandatory 5-policy comparison:**
  1. `rr_rollout`: Per-rollout Round-Robin (naive lower bound).
  2. **`rr_group` (Honest Strong Baseline):** Prompt-level Round-Robin sending all $G$ rollouts of prompt $q$ to one worker.
  3. **`least_loaded` ($\alpha = 0$):** Ignores prefix cache; routes to the worker with fewest active decode KV blocks.
  4. **`pure_prefix` ($\alpha \gg 1$):** Maximizes radix-tree prefix hits; ignores decode queue buildup (exposes straggler pileups).
  5. **`kv_balanced` (sweep $\alpha \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$):** Balances uncached prefill work against active decode load.

### Trap 3: Wrong Prefill-to-Decode Regime (Trivial Tradeoff)
- **The trap:** On short-prompt GSM8K (~383 prompt tokens, ~120 decode tokens), prefill takes ~5–15 ms while decode takes ~1–3 s. Decode stragglers completely dominate, so prefix-awareness barely moves wall time.
- **How we avoid it — test two explicitly contrasted regimes:**
  - **Regime A (Short-prefix reasoning — directly from `grpo-study`):** ~383-token 3-shot GSM8K prompts, 100–512 token completions, $G \in \{4, 8, 16\}$. Hypothesis: `least_loaded` and `kv_balanced` tie or beat `rr_group` on tail latency; `pure_prefix` hurts when $G$ is large.
  - **Regime B (Long-shared-prefix + heavy-tail reasoning / multi-turn):** 2k–4k token shared prefixes (e.g., 8-shot / long-context math or code-repo context, or 2–3 turn tool/self-correction rollouts where turn $t+1$ extends turn $t$'s KV prefix) with heavy-tailed decode up to 1,024–2,048 tokens. Hypothesis: `kv_balanced` strictly Pareto-dominates both `rr_group` (straggler pileup when $G=16$ lands on one worker) and `least_loaded` (repeated 3k-token prefills).

### Trap 4: Synchronous Step Barrier & Trivial Cache Flush
- **The trap:** In strictly synchronous GRPO, every step blocks on the single longest rollout across the entire cluster (`max_i L_i`), and `flush_all()` at a step boundary is a trivial `O(1)` reset.
- **How we avoid it:**
  - Measure **both** synchronous GRPO (step-barrier makespan + bubble fraction = idle worker GPU-seconds / total GPU-seconds) **and** **continuous / 1-step-async pipelined GRPO** (workers pull from a continuous prompt queue while the learner updates $\theta_t \to \theta_{t+1}$).
  - Use **versioned Radix Tree keys `(policy_version, block_hash)`**: when workers receive updated weights asynchronously (or roll over one by one), stale prefix entries naturally expire without a stop-the-world global stall, and we measure the real weight-sync + cache-rewarm cost directly.

---

## 3. Minimal Architecture (~400–600 LOC Core)

```text
grpo-router/
├── router/
│   ├── radix.py        # ~120 LOC: versioned prefix radix tree (policy_ver, block_hash) -> workers
│   ├── tracker.py      # ~80 LOC:  per-worker active KV block & in-flight request slot tracker
│   ├── policy.py       # ~120 LOC: routing policies (rr_rollout, rr_group, least_loaded, pure_prefix, kv_balanced)
│   └── server.py       # ~150 LOC: async HTTP/RPC router dispatching to vLLM/SGLang worker URLs
├── workers/
│   └── launch_vllm.sh  # launches W independent vLLM/SGLang workers (1 GPU each, --enable-prefix-caching)
├── sim/
│   ├── profile_gpu.py  # measures real prefill(P) and decode(D, batch) latency surfaces on target GPU
│   └── replay_sim.py   # discrete-event simulator replaying grpo-study rollout length traces
├── train/
│   └── grpo_loop.py    # thin RL driver calling router + updating policy + triggering weight sync / version bump
├── benchmarks/
│   └── run_matrix.py   # runs the 5 policies x 2 regimes x G in {4, 8, 16}, logs step time, p50/p95/p99, bubble %, cache hit %
└── tests/              # deterministic unit tests for radix tree, version invalidation, slot accounting, simulator invariants
```

---

## 4. Cool Ideas & High-Signal Extensions

1. **Straggler-Aware Group Splitting (`G = 16 -> 8+8` or `4×4`):**
   - Instead of treating a group of $G$ rollouts as an indivisible lump *or* $G$ independent requests, let the router dynamically decide whether to co-locate all $G$ on one worker or split into $m$ sub-groups based on current decode slot pressure and prefix length $P$. Derive the closed-form break-even point where paying 1 extra prefill of length $P$ saves more expected tail time than keeping all $G$ sequences on one worker!
2. **Length-Aware / Difficulty-Aware Scheduling (Direct Bridge from `grpo-study` P5 & Experiment F!):**
   - In `grpo-study` Experiment F, we found wrong reasoning chains are **50–70 tokens longer** than correct ones, and in `P5`, we showed a lightweight linear probe on the prompt's residual stream predicts pass rate ($r = 0.565$ at Layer 10).
   - **Systems twist:** Longest-Processing-Time-First (LPT) scheduling is the classic optimal heuristic for minimizing makespan under stragglers! Dispatching *predicted-hard / longer* prompts first at the start of a synchronous GRPO step (using either prompt length or a tiny difficulty predictor) hides tail stragglers inside the step instead of letting them start late and block the barrier. Compare `FIFO` vs `LPT` scheduling on real GRPO step makespan!
3. **Measured Weight-Sync & Cache-Invalidation Overhead Breakdown:**
   - Profile the exact wall-clock anatomy of a GRPO step: `prefill` vs `decode` vs `straggler bubble` vs `learner backward` vs `weight broadcast` vs `KV cache re-warm`. Show a stacked bar chart that MLEs rarely see in public posts.
4. **Correctness & Reproducibility Guardrail:**
   - Verify that routing policy changes **do not** alter GRPO reward/accuracy (up to sampling seed / floating-point noise) in synchronous mode, and explicitly plot the **throughput vs. accuracy/KL staleness frontier** if evaluating 1-step-async pipelining.

---

## 5. Integration Contract with `grpo-study` (Separate Repos, Shared Evidence)

The two projects will be **completely separate repositories and separate writeups** on `nikhilkuniyil.com`:
- **`grpo-study` (Articles 1 & 2):** Focuses on GRPO algorithm behavior (group size `G`, `lr=1e-5` fp32/bf16 diagnosis, seed/KL variance) and mechanistic interpretability (`P1` weight directions, `P2` component transplants & early-layer localization, `P7` create vs. elicit, `P5` Layer-10 solvability probe, `P3` fork-token patching).
- **`grpo-router` (Article 3 / Systems Post):** Focuses purely on RL rollout serving & KV-aware routing systems engineering.

**Clean integration points (one-way read-only dependency on `grpo-study` artifacts):**
1. **Pinned model & prompts:** Reuse `allenai/OLMo-2-0425-1B` (rev `a1847dff...`), `openai/gsm8k` splits, and `r1_zero_three_shot_gsm8k.prompt` so numbers are directly comparable.
2. **Real rollout length traces:** Export per-step `(prompt_len, [completion_len_1..G], [reward_1..G])` from `grpo-study/results/raw/` as a lightweight JSONL trace fixture for `grpo-router/sim/replay_sim.py` (no synthetic Poisson assumptions!).
3. **Cross-links in writing:** Article 3 can reference `grpo-study`'s measured rollout-length skew (`LenW >> LenC`) and `P5` solvability probe as motivation for LPT scheduling, while remaining 100% self-contained.

---

## 6. Execution Plan (Once `grpo-study` Wraps Up)

1. **Phase 0 (Laptop, free):** Build `router/` (`radix.py`, `tracker.py`, `policy.py`) + unit tests + `sim/replay_sim.py` replaying `grpo-study`'s real length traces; freeze hypotheses for the 5 routing policies before touching GPUs.
2. **Phase 1 (2× or 4× GPU node, ~2–3 GPU-h):** Profile real vLLM/SGLang prefill & decode latency curves on `OLMo-2-0425-1B`, calibrate simulator, run the 5-policy × 2-regime benchmark matrix.
3. **Phase 2 (2× or 4× GPU node, ~2–3 GPU-h):** Run short end-to-end GRPO training runs (20–40 steps) comparing `rr_group` vs `kv_balanced` (+ optional LPT scheduling and 1-step-async versioned radix tree) to verify end-to-end step-time speedup and training-curve parity.
4. **Phase 3 (Writeup):** Publish standalone systems post with stacked step-anatomy plots, throughput vs. tail-latency Pareto curves, and reproducible scripts.
