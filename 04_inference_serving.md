# Block 4 — Inference & Serving Infrastructure (90–120 min)

> **Goal:** Build a deep understanding of how trained models actually serve predictions in production — the serving patterns, the performance levers you can pull, the hard constraints of latency budgets, the special considerations for LLMs, and the operational discipline of rolling out new versions safely.

---

## Why this block matters

Training produces a model. **Serving turns that model into business value.** A model that scores well in a notebook is worthless if you can't:

- Hit your latency SLO at the load your application demands.
- Scale up and down with traffic without bankrupting the company.
- Roll out new versions without breaking users.
- Detect and recover when something goes wrong.
- Operate it sustainably with a small team.

Almost every interesting tradeoff in serving traces back to one of three fundamental constraints:

1. **Latency budget.** You have N milliseconds per request, period. Every layer (network, feature fetch, preprocessing, model forward pass, post-processing) eats into it.
2. **Throughput economics.** GPUs cost real money. The unit economics of "cost per inference" determines what's viable.
3. **Reliability requirements.** Production systems must keep working even when individual components fail.

This block gives you the vocabulary, the patterns, and the tradeoffs to reason through serving questions in interviews and in real designs.

---

## 1. The five serving patterns

Pick the pattern first. Almost every other decision flows from it.

### 1.1 Real-time / online (synchronous)

The classic pattern: client sends a request, blocks waiting, gets a response back, usually within tens to hundreds of milliseconds.

**When to use:**
- User-facing recommendations, ranking, search.
- Fraud scoring on payment transactions.
- Bidding decisions in ad auctions.
- Anything where the user or upstream system is *waiting* for the answer.

**Characteristics:**
- p99 latency budgets, typically 10–500 ms.
- Sustained QPS, sometimes bursty (e.g., morning login spikes).
- Each request is independent.
- Failures must return quickly (degrade gracefully, don't hang).

**Reference tech:** SageMaker Real-time Endpoints, EKS + Triton, ECS + custom containers behind ALB.

### 1.2 Batch / offline

Score a large set of inputs in one go, asynchronously, on a schedule. Throughput-optimized; latency doesn't matter.

**When to use:**
- Nightly recommendation generation for all users.
- Daily LTV / churn scoring for the customer base.
- Periodic embedding refreshes for an entire item catalog.
- Backfilling predictions for newly added entities.

**Characteristics:**
- High throughput required; latency irrelevant.
- Typically a Spark / SageMaker Batch Transform job.
- Output lands in a store (S3, DynamoDB, a warehouse) for later lookup at serving time.
- Fault tolerance is easy — re-run failed shards.

**Reference tech:** SageMaker Batch Transform, EMR/Spark, Glue, plain Python with multiprocessing.

### 1.3 Async / near-real-time

Client submits a request, gets a job ID back immediately, and either polls or receives a callback when results are ready. Decouples request submission from response delivery.

**When to use:**
- Long-running LLM generation (10s+ of seconds).
- Video / audio / image analysis where inference takes longer than a typical HTTP timeout.
- Large document summarization.
- Any workload where the *acceptable* latency is well above what a synchronous connection can sustain.

**Characteristics:**
- Request and response decoupled by a queue.
- Backpressure naturally absorbed by the queue depth.
- The client must handle "not done yet" states.
- Useful for cost optimization too — async lets you batch aggressively without latency penalty.

**Reference tech:** SageMaker Async Inference Endpoints (S3-backed I/O via SNS notifications), SQS + ECS workers + Redis result store.

### 1.4 Streaming

A long-running consumer reads events from a stream, scores each, and writes the result back to another stream (or to a store).

**When to use:**
- Score every transaction in a Kafka topic for fraud.
- Score every page view for personalization signals.
- Enrich events with model predictions as they flow through the pipeline.

**Characteristics:**
- Throughput driven by upstream stream rate.
- Per-event latency matters but usually less strict than synchronous serving.
- Stateful scaling: must keep up with the producer rate or lag grows.

**Reference tech:** Flink/KDA, Kafka Streams, Spark Structured Streaming, custom consumer apps in ECS/EKS.

### 1.5 Edge

Model runs on the device — phone, browser, IoT sensor, in-vehicle compute. No server round-trip.

**When to use:**
- Privacy-sensitive (input never leaves device).
- Latency-critical with poor connectivity (smart cameras, AR).
- Cost-driven — device compute is "free" to the operator.
- Offline operation required.

**Characteristics:**
- Severe resource constraints (memory, compute, battery).
- Heavy use of quantization, pruning, distillation.
- Specialized runtimes: TFLite, ONNX Runtime Mobile, Core ML, Android NNAPI, MediaPipe, web frameworks (TensorFlow.js, ONNX Runtime Web with WebGPU).
- Updates are hard — you can't just redeploy; you must ship a new app version or use a model-delivery mechanism.

### Choosing among them

```
Does the caller need the answer right now (< 1s)?
  ├─ Yes → real-time / online
  └─ No
       │
       ├─ Is the input volume huge and predictable?
       │      └─ Batch
       │
       ├─ Is it tens of seconds to minutes per request?
       │      └─ Async
       │
       ├─ Is it an event stream you're enriching?
       │      └─ Streaming
       │
       └─ Does it run on a user's device with no server?
              └─ Edge
```

These aren't mutually exclusive. A typical product mixes them: real-time ranking for the feed, batch precompute for tomorrow's candidates, async for occasional heavy operations, streaming for signal enrichment, edge for on-device personalization.

---

## 2. The serving stack — what actually runs the model

The serving stack is the software that loads the model artifact and exposes a network API for predictions. Several layers, each with choices.

### 2.1 The inference server

This is the process that holds the model in memory and answers requests.

**TorchServe.** PyTorch-native, simple, good defaults. Built-in dynamic batching, multi-model support. Good for vanilla PyTorch deployments.

**TensorFlow Serving.** TF-native. The original "serve a model over gRPC" project. Very mature.

**NVIDIA Triton Inference Server.** The most flexible. Supports PyTorch, TensorFlow, ONNX, TensorRT, OpenVINO, Python custom backends, ensemble graphs. Dynamic batching with per-model config. Strong GPU/multi-GPU story. The right default for serious GPU serving.

**vLLM.** LLM-specialized: PagedAttention, continuous batching, optimized for high-throughput text generation. The reference stack for self-hosting open-source LLMs.

**TGI (Text Generation Inference).** Hugging Face's LLM server. Similar role to vLLM with slightly different optimizations and ergonomics.

**KServe.** Kubernetes-native abstraction; lets you declare "this model, this runtime, autoscale to N replicas" as a Kubernetes resource. Sits *above* an inference server like Triton.

**Custom (Python with FastAPI / Flask).** Easiest to write, hardest to scale efficiently. Fine for low-traffic / internal tools; bad for production at scale.

### 2.2 The container

Inference servers ship as containers. Decisions:

- **Base image.** AWS Deep Learning Containers (DLCs) come pre-baked with framework + CUDA + cuDNN. Saves you from cuda-versioning hell.
- **Image size.** Big images = slow cold starts. Strip unused frameworks. Multi-stage builds.
- **Health checks.** A `/health` endpoint that actually verifies model load — not just "is the process alive."
- **Graceful shutdown.** On SIGTERM, drain in-flight requests, then exit. Otherwise rolling deploys drop traffic.

### 2.3 The orchestration layer

What runs your containers across many machines.

- **Managed (SageMaker Endpoints).** AWS handles provisioning, scaling, load balancing. Less flexibility, less ops.
- **Kubernetes (EKS) + KServe / Triton.** Most flexible. Standard if you already run a Kubernetes platform.
- **ECS / Fargate.** Simpler than Kubernetes; good for CPU inference and modest GPU workloads.
- **Bare EC2 with autoscaling groups.** Maximum control; you operate everything.

### 2.4 The load balancer and routing

- **ALB / NLB.** Application Load Balancer for HTTP, Network Load Balancer for raw TCP or low-latency. NLB is usually preferred for gRPC and high-QPS.
- **Service mesh** (Istio, Linkerd). Adds retry, circuit breaker, traffic splitting, mTLS. Worth it for complex multi-model topologies.

### 2.5 Putting the stack together

A typical EKS-based serving stack:

```
   Internet / internal clients
            │
            ▼
        ALB / NLB
            │
            ▼
    Kubernetes Ingress
            │
            ▼
   KServe InferenceService
            │
            ▼
   Triton Inference Server (in a Pod, on a GPU node)
            │
            ▼
    Model artifact (loaded from S3 / FSx into GPU memory)
            │
            ▼
   Feature lookups (DynamoDB online store / Redis cache)
```

A typical SageMaker-based serving stack:

```
   Clients
      │
      ▼
   SageMaker Real-time Endpoint
      │
      ├── Variant A (e.g., production model, 90% traffic)
      │      └── Container A (Triton or BYOC) on GPU instances, autoscaled
      │
      └── Variant B (e.g., canary, 10% traffic)
             └── Container B on smaller fleet
```

---

## 3. The performance levers

These are the techniques you reach for when latency or throughput aren't meeting targets. Each has tradeoffs — none is free.

### 3.1 Dynamic batching

**The idea.** Combine multiple concurrent requests into one model forward pass.

**Why it works on GPUs.** GPU throughput scales sub-linearly with batch size — running 32 inputs at once is *much* less than 32x the cost of running one. So batching converts wasted GPU cycles into throughput. The serving system buffers requests for up to `max_batch_delay_ms` and dispatches whatever has accumulated.

**The tradeoff.** Each request waits up to `max_batch_delay_ms` for batch-mates. Bigger delay = bigger batches = more throughput, but worse p99.

**Tuning.** Start with batch size 8, delay 10 ms. Measure. The right values depend on:
- Per-token model compute (small models hit batch saturation faster).
- Traffic level (high QPS fills batches naturally; low QPS waits the full delay).
- Latency SLO (tight SLO → smaller delay → smaller batches).

**Where it lives:** Triton, TorchServe, vLLM (continuous batching, see LLM section).

### 3.2 Quantization

**The idea.** Store weights (and sometimes activations) in lower precision: FP16, BF16, INT8, FP8, INT4. Smaller model, faster compute, lower memory bandwidth.

**Variants:**
- **Post-training quantization (PTQ).** Take a trained FP32 model and quantize. Cheap; small accuracy loss.
- **Quantization-aware training (QAT).** Simulate quantization during training so the model learns weights that quantize well. More expensive; preserves more accuracy.
- **Weight-only quantization.** Quantize weights, keep activations in FP16. Common for LLMs (INT4 weights, FP16 activations).
- **Full INT8 inference.** Both weights and activations in INT8. Requires calibration.

**Why it's huge for LLMs.** A 70B-parameter model in FP16 needs ~140 GB. In INT4: ~35 GB — fits in a single H100. Throughput scales similarly with memory bandwidth savings.

**Tradeoffs.** Accuracy degrades slightly (rarely > 1-2% on standard tasks). Tooling complexity. Hardware support varies (INT8 supported widely; INT4 needs newer GPUs).

### 3.3 Distillation

**The idea.** Train a small "student" model to mimic a large "teacher" model. Deploy the student.

**Why it works.** The teacher's full output distribution (logits) carries more information than just the hard labels. The student learns to match it.

**Tradeoffs.** Requires a training pipeline; not just an inference-time trick. Best when the teacher's domain is well-defined and the student is allowed to specialize.

**Examples.** DistilBERT (Hugging Face) is ~60% the size of BERT with ~95% the accuracy. Many production NLP systems use distilled models.

### 3.4 Pruning

**The idea.** Remove weights that contribute little (typically those with small magnitude).

**Variants:**
- **Unstructured pruning** — zero out individual weights. Compresses well but doesn't speed up generic dense matmuls.
- **Structured pruning** — remove whole channels, heads, or layers. Speeds up inference on standard hardware.

**Where it's used.** Vision models, language models with structured sparsity. Less common than quantization because the speedup is harder to realize without specialized hardware support.

### 3.5 Compilation and graph optimization

**The idea.** Ahead-of-time compile the model into a target runtime that fuses operators, eliminates Python overhead, and uses hardware-optimized kernels.

**Targets:**
- **TensorRT** — NVIDIA's compiler. Fuses ops, picks best CUDA kernels, supports INT8/FP16. Often 2–5× speedup over raw PyTorch.
- **ONNX Runtime** — cross-platform, supports CPU/GPU/various accelerators. Good for portability.
- **AWS Neuron compiler** — for Inferentia and Trainium chips.
- **torch.compile** (PyTorch 2.x) — JIT compilation, integrates with backends like Triton (the language, not the server) and TorchInductor.

**Tradeoffs.** Compile time can be long. Some Python flexibility is lost. Debugging compiled models is harder. But for steady-state production serving, the speedup is usually worth it.

### 3.6 Caching

Three layers:

- **Request-level cache.** Memoize predictions for identical inputs. Huge for workloads with repeat queries (search auto-complete, popular product recommendations).
- **Feature cache.** Cache feature lookups for hot entities to avoid repeated online-store reads.
- **KV cache (LLM-specific).** Cache attention keys/values across tokens of a generation. The single biggest LLM serving optimization.

**Tradeoffs.** Cache invalidation. Stale predictions if upstream data changes. Memory cost. Use TTLs, LRU eviction, and explicit invalidation triggers.

### 3.7 Hardware choice

The implicit lever — picking the right chip dramatically changes economics:

- **A100/H100** — flagship NVIDIA training+inference. Expensive but fastest.
- **L4/L40S** — NVIDIA's inference-optimized GPUs. Lower cost per inference for many workloads.
- **AWS Inferentia (Inf1, Inf2)** — custom inference chips. 2–4× better price/perf than equivalent GPUs for supported models. Requires using AWS Neuron SDK; not all models compile cleanly.
- **CPU (AVX-512, AMX on Intel)** — perfectly fine for small models. Cheaper per inference for sub-100ms latency budgets on small NN/tree models.
- **Specialized chips** — Google TPUs, Groq LPUs, SambaNova, Cerebras. Niche but real.

---

## 4. Autoscaling and capacity

Serving load varies. The question is how to track it without overshooting or undershooting.

### 4.1 Scaling signals

What metric do you scale on?

- **CPU/GPU utilization.** Classic, but lagging — by the time GPU is pegged, requests are already queuing.
- **Request rate (QPS).** Good leading indicator if you know the per-replica capacity.
- **Queue depth.** The best leading indicator — if requests are piling up, scale before users notice.
- **In-flight requests per replica.** Similar to queue depth, often easier to measure.
- **Custom business metrics.** "Scale up before market open."

Best practice: combine multiple signals and use the **most aggressive** (highest replica count) of them.

### 4.2 The cold start problem

A "cold start" happens when a new replica must:
1. Schedule onto a node (potentially launching new EC2 instances).
2. Pull the container image.
3. Pull the model weights into memory.
4. Run warm-up requests to JIT-compile / fill caches.

For a small NN, this might take 10–30 seconds. For a 30 GB LLM, it can be **2–5 minutes**.

If you autoscale reactively, by the time the new replica is ready, the traffic spike has already caused alerts.

### 4.3 Mitigations for cold starts

- **Minimum warm replicas.** Always keep N replicas running, even at low traffic. Pay for idle to absorb spikes.
- **Pre-warming.** Schedule extra replicas before predictable traffic spikes (market open, daily peak).
- **Predictive autoscaling.** Use historical traffic to anticipate. Available in some platforms (AWS Predictive Scaling).
- **Weights on local fast storage.** Mount weights from FSx for Lustre or local NVMe instead of pulling from S3 each cold start. Cuts minutes off LLM cold-start time.
- **Snapshot-based warm starts.** Some serving stacks support resuming from a memory snapshot (CRIU, Firecracker snapshots) — sub-second cold starts.
- **Provisioned concurrency** (AWS Lambda, SageMaker Serverless Inference). Pay for a baseline of pre-warmed instances.

### 4.4 Scale-down behavior

Scaling down is also a tradeoff:
- **Too aggressive** — you'll be cold-starting constantly as traffic fluctuates.
- **Too conservative** — you pay for unused capacity.

Typical pattern: scale up fast (within seconds of a signal), scale down slow (only after several minutes of low utilization).

---

## 5. Multi-model serving

When you have many models, each with low individual QPS, dedicating a GPU per model is wasteful.

### 5.1 Multi-model endpoints (MME)

A single serving host loads multiple models on demand. Hot models stay loaded; cold models get evicted (LRU).

- **First request to a cold model** — load from S3, several-hundred-ms latency.
- **Subsequent requests** — served from in-memory copy, normal latency.

**SageMaker MME** is the AWS-managed version. Triton supports this natively too.

**Use case.** Per-customer personalized models, per-tenant models, hundreds of variants of small models.

### 5.2 Multi-container endpoints (MCE)

A single endpoint hosts multiple containers behind one URL, with routing logic. Useful when models have different runtimes or dependencies.

### 5.3 Inference pipelines

Multiple models composed into a graph. E.g., embedding model → re-ranker → calibrator. Triton supports this natively as "model ensembles."

### 5.4 Tradeoffs

- **Pros.** Massive cost savings when you have many low-QPS models.
- **Cons.** Cold-load latency on first request. Cache thrashing if working set > GPU memory. Noisy neighbors (one model's heavy request degrades others).

### 5.5 Adapter-based serving (LoRA) — the modern answer for LLM personalization

For LLM workloads, multi-model serving has been revolutionized by **LoRA (Low-Rank Adaptation)** — a *parameter-efficient fine-tuning* (PEFT) technique. Instead of one full fine-tuned model per tenant, you ship **one shared base model plus a tiny per-tenant adapter**.

#### What LoRA is

For a frozen weight matrix `W ∈ ℝ^(d×k)` in the base model, LoRA learns two small matrices:

```
W_new = W + ΔW    where    ΔW = B × A
                           B ∈ ℝ^(d×r)
                           A ∈ ℝ^(r×k)
                           r << min(d, k)   ← the "rank", typically 4-64
```

The insight: the *update* `ΔW` produced by fine-tuning tends to be **low-rank** in practice, so it can be captured by a rank-`r` decomposition instead of a full `d×k` matrix.

**Parameter savings.** A 4096×4096 attention weight has ~16M parameters. With LoRA at rank=8, the adapter is `4096×8 + 8×4096 ≈ 65K` — **~250× smaller** for that layer. For a 70B base model:
- **Full fine-tune:** ~140 GB checkpoint at FP16.
- **LoRA fine-tune:** typically <0.5% of params → **~30-200 MB** adapter file.

#### Why this transforms multi-tenant serving

The artifact you swap on demand shrinks by 3+ orders of magnitude — from GBs to MBs. This collapses both the storage bill and the cold-start problem.

```
GPU memory:
┌──────────────────────────────────────┐
│  Base Llama-3-70B (shared, ~35 GB)   │  ← loaded once
├──────────────────────────────────────┤
│  Tenant A adapter (80 MB)            │  ← swap in/out per request
│  Tenant B adapter (80 MB)            │
│  ... up to thousands cached ...      │
└──────────────────────────────────────┘
```

| Approach | GPU memory for 10K tenants | Cold-start per tenant |
|---|---|---|
| **One full fine-tuned model per tenant** | 10,000 × 35 GB = **350 TB** (infeasible) | Load 35 GB (~minutes) |
| **One base + LoRA adapters** | 35 GB base + ~100 cached × 80 MB ≈ **43 GB** | Load 80 MB (~100 ms) |

#### How a request flows

```
Request: (tenant_id="acme", prompt="...")
   │
   ▼
Router → fetch acme_lora.safetensors (80 MB) if not cached
   │
   ▼
Inference: at each adapted layer,
   output = X @ W_base + X @ A_acme @ B_acme
   │
   ▼
Response
```

#### The hard serving problem these frameworks solve

In a single batched forward pass, different requests in the batch may need *different* adapters. Naive implementations would run one batch per adapter — killing throughput. Modern kernels apply per-request adapters within a single kernel launch:

- **vLLM** — built-in multi-LoRA support; serve hundreds of adapters from one base model.
- **TensorRT-LLM** — LoRA plugin.
- **TGI** (Hugging Face) — multi-LoRA.
- **Punica** — high-throughput LoRA serving (BGMV kernel batches requests with different adapters).
- **S-LoRA** (research) — efficient batched serving of thousands of adapters.

#### Related PEFT techniques

- **QLoRA** — LoRA on top of a 4-bit quantized base. Lets you fine-tune 70B models on a single consumer GPU.
- **Prompt / prefix tuning** — learn soft tokens instead of weight adapters. Even smaller (KBs).
- **IA³** — learn scaling vectors instead of low-rank matrices. Tiny but less expressive.
- **DoRA** — decomposes the update into magnitude + direction; better quality than vanilla LoRA at the same rank.

**Bottom line:** for LLM-based personalization at scale, adapter-based serving is the answer to "how do I serve 10,000 customized models?" — it converts a huge multi-tenant memory problem into a manageable adapter cache problem.

---

## 6. Safe rollouts

You never go straight from "trained" to "100% of prod traffic." The progression:

### 6.1 Shadow deployment

The candidate model receives **mirrored traffic** — every prod request is also sent to the candidate, asynchronously. The candidate's response is **discarded**, never shown to users.

- Logs candidate predictions for offline comparison.
- Zero user impact, even if candidate is broken.
- Catches obvious issues (crashes, latency spikes, prediction divergence).
- Limitation: doesn't measure business impact (no users see the new predictions).

### 6.2 Canary

Route a small percentage (1–5%) of real traffic to the candidate. Monitor:
- System metrics (latency, error rate).
- Model metrics (prediction distribution, score histograms).
- Business metrics (CTR, conversion, revenue).

If any regress beyond tolerance, automatically roll back.

### 6.3 A/B test

Split traffic more substantially (e.g., 50/50) for **statistically significant** business-metric comparison. Run for days or weeks depending on traffic and effect size.

- Random assignment per user (or per session, or per request — depends on what introduces correlation).
- Account for novelty effects (users react to *anything* new for the first week).
- Watch out for interaction effects with other concurrent experiments.

### 6.4 Ramp

If the candidate clearly wins the A/B test, gradually shift more traffic: 50% → 75% → 90% → 100%. Each ramp step is a checkpoint for last-minute regressions.

### 6.5 Blue/green deployment

Keep the **old model fully running** even after the new one reaches 100%. If something breaks in the next hour, flip back instantly.

After a sufficient observation window (often 24–72 hours), tear down the old model.

### 6.6 Rollback discipline

Rollback must be **fast, automatic, and tested**.

- The old model artifact stays in the registry (Block 3) tagged as `previous-production`.
- Deployment manifests reference immutable digests (not mutable tags) so rollback redeploys exactly what was there before.
- Rollback is rehearsed regularly (game days), not just documented.

### 6.7 Common pitfalls

- **Skipping shadow.** Candidate works in staging but breaks on real prod traffic distributions.
- **Canary too small for too short.** Issues only show up at scale or over time.
- **No automated rollback.** Engineer has to manually intervene at 3 AM.
- **A/B contamination.** Users see different model versions across sessions, polluting the experiment.
- **Cookie-based assignment with no stickiness for logged-out users.** Cohort assignments change, biasing results.

---

## 7. The latency budget

If you remember one mental model from this block, make it the latency budget. Every real-time serving question reduces to it.

### 7.1 A typical breakdown

For a synchronous inference call with a p99 SLO of, say, 200 ms:

| Layer                                     | Typical ms     | Notes                                          |
|-------------------------------------------|----------------|------------------------------------------------|
| Network (client to LB)                    | 5–20           | Worse cross-region. CDN helps for static.      |
| Load balancer + TLS termination + routing | 1–5            | NLB is faster than ALB.                        |
| Auth / authz                              | 1–10           | Don't make a DB call per request — cache JWTs. |
| Feature fetch (online store + joins)      | 5–20           | Often the second-biggest contributor.          |
| Preprocessing                             | 1–10           | Tokenization, normalization, encoding.         |
| Model forward pass                        | 5–100          | The headline number. Depends entirely on model.|
| Postprocessing                            | 1–5            | Threshold, calibrate, format.                  |
| Response back to client                   | 5–20           | Same as inbound network.                       |
| **Total (rough p50)**                     | **~30–100**    |                                                |
| **p99 with tails**                        | **~150–300**   | Tails dominated by GC pauses, retries, cold paths. |

### 7.2 The discipline

When asked "how would you cut latency by 30%?" — don't guess. Walk down the budget:

1. **Measure each layer** (distributed tracing — AWS X-Ray, OpenTelemetry).
2. **Find the fattest item.**
3. **Pick the right lever** for that layer:
   - Network: move serving closer to clients, use NLB instead of ALB, gRPC instead of REST.
   - Feature fetch: cache hot entities, batch lookups, denormalize features into a single online row.
   - Preprocessing: precompute features, ship a smaller tokenizer.
   - Model: quantize, compile, distill, use a smaller model.
   - Postprocessing: simplify business rules, defer non-critical work to async.

### 7.3 Tail latency (p99 and p99.9)

p50 is rarely the problem. The pain lives at the tails:

- **GC pauses** — JVM-based servers (Kafka, some custom services) can pause tens of ms.
- **Retries** — a failed first attempt + retry doubles latency.
- **Cold starts** — first request after scale-up hits a cold path.
- **Cache misses** — when the rare-key request misses the cache.
- **Hot keys / contention** — when many requests hit the same shard.
- **Network glitches** — TCP retransmits add 100s of ms.

Mitigations:
- **Hedged requests.** Send to two replicas, take the first response.
- **Speculative execution.** Issue the slow operation early in parallel with cheaper checks.
- **Capacity headroom.** Run at < 70% utilization so tails don't blow up.

### 7.4 Resiliency patterns — circuit breakers, bulkheads, hedging

Tail-latency mitigations are paired with **resiliency patterns** that keep the serving stack from collapsing when an upstream (model server, feature store, vector DB) gets sick.

#### Circuit breakers for upstream failures

A circuit breaker is borrowed from electrical engineering: when calls to a downstream dependency start failing repeatedly, the breaker "trips" and **fails fast** instead of letting failures pile up.

**Three states:**

```
CLOSED ──(failures exceed threshold)──> OPEN
  ▲                                      │
  │                                      │ (after cooldown)
  │                                      ▼
  └──(test request succeeds)──── HALF-OPEN
```

| State | Behavior |
|---|---|
| **Closed** | Normal — requests flow through. Counting failures. |
| **Open** | Tripped — requests fail fast (return error immediately, no network call). |
| **Half-Open** | Cooldown expired — allow a few probe requests; if they succeed, close; if they fail, re-open. |

**Why it matters in an inference stack.** Consider `Gateway → Router → Model Server → GPU` with side calls to a Feature Store and Vector DB. If the model server starts timing out (OOM, hung GPU, slow batch), *without* a circuit breaker:
- Requests pile up in the router's queue.
- Threads / connections get exhausted waiting on the dead upstream.
- The router itself becomes unhealthy → **cascading failure** propagates back to the gateway.
- Healthy replicas get swamped by retry storms.

*With* a circuit breaker: after N failures (or P% error rate in a sliding window), the breaker opens for that upstream replica/pool. New requests fail fast (e.g., 503 in microseconds) instead of waiting on a 30s timeout. The router sheds load, routes to other replicas, or returns a fallback. The failing upstream gets breathing room to recover.

**Common trip conditions:** consecutive failures (e.g., 5 in a row), error rate over a sliding window (e.g., >50% in last 10s), latency thresholds (e.g., p99 > 5s for 30s), concurrent in-flight requests exceed budget.

**Tuning trade-off:** too sensitive → flaps open on transient blips (hurts availability); too lenient → cascading failures still happen. Tune per dependency based on its SLO and blast radius.

#### Companion patterns

- **Retries with backoff.** Retry transient failures, but the breaker prevents infinite retry loops.
- **Bulkheads.** Separate connection pools / thread pools per upstream so one bad dependency doesn't drain everything.
- **Hedging.** Send duplicate requests to multiple replicas; the breaker decides which replicas are eligible.
- **Load shedding.** When open, drop low-priority traffic first.
- **Fallbacks.** Cached response, default value, simpler model — anything to keep the user-visible path working.

**Where you'll see it:** Envoy / Istio outlier detection, Meta's ServiceRouter, Hystrix (Netflix, the canonical implementation), resilience4j, gobreaker. In LLM serving (vLLM/TensorRT-LLM behind a router): per-replica breakers so a wedged GPU doesn't poison the whole pool.

---

## 8. LLM serving — the special case

LLM serving deserves its own treatment because the physics is different. Three things that don't apply to traditional ML:

1. **Decoding is sequential.** Each output token requires a forward pass; tokens can't be generated in parallel within a single sequence.
2. **The KV cache often dominates GPU memory.** More than the weights themselves at long contexts and large batches.
3. **Output length is variable.** Some requests generate 10 tokens, others 10,000. Static batching is hugely wasteful.

### 8.1 The KV cache

During generation, the model needs to attend to all previous tokens. Without caching, each new token would re-process the entire history.

The **KV cache** stores the attention keys and values for every previously generated token, so each new token only needs to compute its own K/V and run attention against the cached ones.

Size: roughly `2 × n_layers × n_heads × head_dim × dtype_bytes` per token. For a 70B model at FP16, this is on the order of **0.5–1 MB per token**. A 4K-token context for a batch of 32 sequences = **64–128 GB** just for KV.

**This is why GPU memory becomes the constraint, not raw compute, for LLM serving.**

### 8.2 PagedAttention (vLLM)

The original implementation of KV cache used contiguous memory per sequence — like static memory allocation. Problems:
- **Internal fragmentation.** A sequence reserves max-length-worth of KV up front, even if it only generates 100 tokens.
- **External fragmentation.** Variable-length sequences leave unusable gaps.

**PagedAttention** (vLLM) treats KV cache like virtual memory in an OS: fixed-size pages, allocated on demand, shared via reference where possible (e.g., across beams of beam search or across requests sharing a common prompt prefix). Eliminates fragmentation; doubles or triples effective batch size.

This is the single most impactful LLM-serving optimization of the last few years.

### 8.3 Continuous batching

Static batching: pick N sequences, run them together until all N finish, then start the next batch. Wasteful because:
- Short sequences finish early; their GPU slot sits idle waiting for long sequences.
- New requests arriving mid-batch must wait for the whole batch to complete.

**Continuous batching** (also called "in-flight batching"): when any sequence in the batch completes, evict it and slot a new waiting request into its place — without waiting for the rest of the batch.

Result: GPU utilization stays near 100% even with highly variable output lengths. Throughput often 5–10× static batching.

Implementations: vLLM, TGI, Triton's TensorRT-LLM backend.

### 8.4 Speculative decoding

A small "draft" model proposes the next k tokens. The big model verifies them in **one forward pass** (much cheaper than k sequential passes). Accepted tokens are kept; rejected tokens trigger re-generation from the divergence point.

Result: 2–3× speedup when the draft model agrees with the big model often (which it does, on average — easy tokens are easy).

Variants: regular speculative decoding (separate draft model), self-speculation (the same model predicts several tokens ahead), Medusa (multi-head extension to the model).

### 8.5 Quantization for LLMs

A specialized art:

- **AWQ, GPTQ** — weight-only INT4 quantization. Standard for serving open-source LLMs.
- **SmoothQuant, INT8** — weights + activations. Bigger speedup but more accuracy risk.
- **FP8** — emerging on H100/H200. Bigger throughput than INT8 with simpler tooling.

Modern stacks (vLLM, TGI) accept quantized weights directly and serve them with minimal config.

#### 8.5.1 Mixed-precision schemes: "INT4 (AWQ) weights, FP8 activations" explained

This is the modern high-throughput config you'll see on H100/H200 (e.g., vLLM, TensorRT-LLM W4A8). It uses **different precisions for weights and activations**.

**INT4 (AWQ) weights.** Weights are stored as 4-bit integers — ~4× memory reduction vs FP16. **AWQ** = *Activation-aware Weight Quantization*: the observation that ~1% of weight channels are "salient" because they pair with high-magnitude activation channels. Instead of keeping those channels in high precision (hardware-unfriendly), AWQ applies a per-channel scaling factor before quantization to protect salient weights, then quantizes everything uniformly to INT4. Near-FP16 quality, simple kernels.

**FP8 activations.** Activations (tensors flowing between layers at runtime) stay in 8-bit floating point — typically E4M3 or E5M2. FP8's wider dynamic range handles activation outliers that INT8 struggles with. Requires hardware FP8 tensor cores (Hopper, Blackwell, MI300).

**Why mix them.**

| Component | Why this precision |
|---|---|
| Weights at INT4 | Weights are *static* → can be carefully calibrated offline with AWQ. Memory bandwidth (loading weights from HBM) dominates LLM inference, so shrinking weights gives the biggest win. |
| Activations at FP8 | Activations are *dynamic* per input → hard to quantize aggressively. FP8 keeps enough range/precision for quality while being 2× smaller than FP16 and usable by FP8 tensor cores. |

**Compute path in a matmul `Y = X @ W`:** load INT4 weights from HBM (4× less bandwidth) → dequantize on-the-fly to FP8 → multiply with FP8 activations on FP8 tensor cores → accumulate in FP32 → write FP8 activations back.

**Trade-off vs alternatives:**
- **W4A16** (INT4 weights, FP16 activations) — simpler, broader HW support, slower compute.
- **W8A8** (FP8 weights + FP8 activations) — better quality, ~2× more weight memory.
- **W4A8** (this scheme) — best memory + throughput, requires careful calibration (AWQ) to preserve quality.

### 8.6 Tensor parallelism at inference time

Big LLMs don't fit on one GPU even with quantization. You split the model across multiple GPUs and shard the weights of each layer. Each forward pass involves cross-GPU communication.

This is exactly the tensor parallelism from Block 2, but at inference time. It works at serving because intra-node NVLink is fast enough to keep latency reasonable. Cross-node tensor parallelism for serving is generally not viable for latency-sensitive workloads.

### 8.7 Prefill vs decode

LLM serving has two distinct phases:

- **Prefill.** Process the input prompt (all tokens in parallel). Compute-bound. High GPU utilization. Latency = "time to first token (TTFT)."
- **Decode.** Generate output tokens one at a time. Memory-bandwidth-bound. Underutilizes compute. Latency = "time per output token (TPOT)."

These have different optimal batch sizes, hardware preferences, and tuning knobs. Modern serving stacks (vLLM, TensorRT-LLM) separate prefill and decode into different phases or even different replicas (**disaggregated serving**) to optimize each independently.

#### How often each phase runs

**Prefill runs once per request** (or once per new chunk of input — see edge cases below). **Decode runs once per output token.**

```
Request: "What is the capital of France?"  (8 tokens prompt)
Output:  "The capital is Paris."           (5 tokens)

┌──────────────────────────────────────────────────────────┐
│  PREFILL — 1 forward pass                                │
│  Process all 8 input tokens in parallel                  │
│  Build KV cache for positions 0..7                       │
│  Sample first output token: "The"                        │
└──────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────┐
│  DECODE — 5 forward passes (one per output token)        │
│  Step 1: in="The"     attend KV[0..7]   → "capital"      │
│  Step 2: in="capital" attend KV[0..8]   → "is"           │
│  Step 3: in="is"      attend KV[0..9]   → "Paris"        │
│  Step 4: in="Paris"   attend KV[0..10]  → "."            │
│  Step 5: in="."       attend KV[0..11]  → <EOS>          │
└──────────────────────────────────────────────────────────┘
```

**Why prefill is one-shot.** All input tokens are known up front, so attention can be computed for every position in a single parallel pass — just a normal transformer forward where sequence length = `prompt_length`.

**Why decode can't be parallelized.** Generation is autoregressive: token `t+1` depends on token `t`, which doesn't exist until generated. So each output token needs its own pass: read prior KV cache, compute Q/K/V for one new position, attend, sample, append to cache, repeat.

**Latency math on H100 for a 70B model:**
- Prefill of 1000 tokens: ~200-300 ms (one big compute-bound pass).
- Decode: ~20-40 ms *per token*. 200 output tokens = 4-8 seconds total.
- **Decode dominates total latency** for typical chat workloads despite prefill doing more raw work per call.

#### Same model, different execution modes

Prefill and decode use the **exact same model weights** — same parameters, same architecture, same layers. The difference is purely in how the forward pass is called:

| | Prefill | Decode |
|---|---|---|
| **Weights** | Same | Same |
| **Input shape** | `[batch, prompt_len, hidden]` | `[batch, 1, hidden]` |
| **KV cache read** | Empty (or shared prefix) | Read all prior positions |
| **KV cache write** | Write all prompt positions | Append 1 position |
| **Attention mask** | Causal over full prompt | Just attend to cache |
| **Bottleneck** | Compute (FLOPs) | HBM bandwidth |

This is exactly why **disaggregated serving** works: deploy two copies of the same model on different GPU pools — one pool only does prefill (compute-heavy, large batches, high-FLOP GPUs ideal), the other only does decode (bandwidth-heavy, latency-sensitive). When prefill finishes for a request, the **KV cache is transferred over the network** (NVLink, RDMA, or fabric) to a decode replica, which picks up generation. No retraining, no separate models — just different deployment configs for the same weights.

#### Edge cases worth knowing

1. **Chunked prefill.** For very long prompts (e.g., 100K tokens), a single prefill pass can OOM or block other requests' decodes for too long. Solution: split the prompt into chunks (e.g., 2K tokens each) and run prefill across several passes. Still per-request, not per-output-token.
2. **Prefix caching.** If the prompt shares a prefix with a prior request (system prompt, RAG context, conversation history), the KV for those tokens already exists. Prefill only computes the *new* suffix.
3. **Multi-turn chat.** Each new user turn triggers another prefill — but only over the new user message, since prior turns' KV cache is preserved. A 10-turn conversation has ~10 prefills total plus all the decodes.
4. **Speculative decoding.** The big-model verification pass over k draft tokens is structurally a mini-prefill (k tokens at once) — lets you produce multiple output tokens per big-model forward pass when the draft agrees.

**Mental model:**
> **Prefill** = "process what the user gave you." Runs once per new chunk of input.
> **Decode** = "produce one token at a time." Runs once per output token.

### 8.8 Streaming output

LLMs generate token by token; users want to see partial output as it's produced. Server-Sent Events (SSE) or streaming HTTP/gRPC sends each token (or small group) to the client as soon as it's ready.

This dramatically improves perceived latency — even if total generation takes 30 seconds, the first token arrives in 200 ms and the user starts reading.

### 8.9 LLM serving rule of thumb

For self-hosted LLMs at scale, the modern stack is:

> **vLLM (or TGI / TensorRT-LLM) running on H100 / H200 with quantized weights (AWQ INT4), continuous batching, PagedAttention KV cache, streaming output over SSE, behind a load balancer with sticky sessions per conversation.**

For prototyping or low scale: Bedrock or OpenAI API; let someone else solve the serving problem.

---

## 9. Cost optimization

Serving costs can dwarf training costs over the life of a model. Key levers:

### 9.1 Right-size the hardware

- Don't serve a 7B model on an H100 if an L40S would suffice.
- Test on Inferentia — for supported models, 2-4x better price/perf.
- Use spot capacity for batch and async workloads (not real-time — too risky).

### 9.2 Maximize utilization

- Dynamic batching to keep the GPU busy.
- Multi-model endpoints to amortize GPU cost across low-QPS models.
- Pack multiple models per GPU (Triton supports this) when memory allows.

### 9.3 Reduce per-inference cost

- Quantization (smaller memory footprint → bigger batches → lower cost per token).
- Distillation (smaller model → less compute).
- Caching (free predictions for repeat queries).

### 9.4 Reduce inference volume

- Cascade: cheap model filters, expensive model only on hard cases.
- Pre-compute (batch) for entities that don't need real-time scoring.
- Defer or batch low-priority requests.

### 9.5 Reserved/savings plan capacity

For steady baseline load, reserve capacity (1-year or 3-year) for 30-60% discount over on-demand. Use spot/on-demand for the spike.

### 9.6 Multi-tenancy

Share serving infrastructure across teams. Tradeoff: noisy-neighbor risk vs cost efficiency. Service mesh + rate limiting helps.

---

## 10. The AWS reference stack

| Need | AWS service |
|------|-------------|
| Real-time endpoint | **SageMaker Real-time Endpoints** (with autoscaling) |
| Async inference | **SageMaker Async Endpoints** (S3-backed I/O) |
| Batch | **SageMaker Batch Transform** |
| Multi-model | **SageMaker Multi-Model Endpoints (MME)** |
| Serverless | **SageMaker Serverless Inference** (cold-start tradeoff) |
| Custom container | **ECR + SageMaker BYOC**, or **EKS** with Triton / KServe |
| Inference chips | **Inferentia (Inf1, Inf2)** — cost-optimized via Neuron SDK |
| Hosted LLMs | **Bedrock** — managed access to Claude, Llama, Titan, etc. |
| Load balancing | **ALB** (HTTP) / **NLB** (TCP/gRPC) in front of EKS/ECS |
| Caching | **ElastiCache (Redis)**, **CloudFront** for CDN-able responses |
| Tracing | **X-Ray** for per-request latency breakdown |
| Streaming | **API Gateway WebSockets** or **ALB** with HTTP/2 SSE |
| Edge | **SageMaker Edge Manager**, **Greengrass** for IoT, on-device runtimes |

---

## 11. Common interview questions

### Easier

**1. What are the different serving patterns? When do you use each?**

Five patterns:
- **Real-time / online (synchronous):** request blocks until response. Use for user-facing low-latency needs (recs, fraud, search ranking). Latency-driven.
- **Batch / offline:** process a large dataset on a schedule, write results to a store. Use when freshness of hours/days is acceptable (nightly precomputed recs, embeddings refresh). Throughput-driven, cheapest per inference.
- **Async / near-real-time:** caller submits a request and polls for the result (or gets a callback). Use when latency tolerance is seconds-to-minutes but you want managed queuing (long doc summarization, image generation).
- **Streaming:** continuous processing of an event stream, scoring each event as it arrives. Use for real-time fraud, anomaly detection, click prediction.
- **Edge:** model runs on the device (phone, browser, IoT). Use when offline capability, privacy, or sub-10ms latency dictate it.

The choice is driven by latency SLO, data freshness needs, cost per inference, and where the data lives.

**2. Why does dynamic batching help GPU throughput?**

GPUs are memory-bandwidth-bound at batch=1 — reading the model weights from HBM dominates the cost of a single forward pass. Batching amortizes that one weight read across many requests, raising FLOPs-per-byte until you cross into the compute-bound regime (typically batch ~100-300). In the memory-bound regime, throughput is roughly linear in batch size while latency grows only modestly. Dynamic batching adds the operational piece: collect requests for up to a few milliseconds, then run them together — capturing most of the throughput win while bounding the queueing delay added to any single request.

**3. When would you use async inference instead of real-time?**

When the per-request work is expensive (seconds to minutes) and the caller can tolerate the latency, async wins on cost, operational simplicity, and reliability. Concrete examples: document summarization, image/video generation, large-document embedding, long-context LLM tasks. Async lets you:
- Use a managed queue (SQS, SageMaker Async) to absorb traffic spikes without scaling endpoints aggressively.
- Scale workers down to zero when idle (huge savings for sporadic workloads).
- Retry failures without the caller knowing.
- Avoid HTTP timeout problems for jobs longer than ~30s.

Choose real-time when a human or downstream service is blocked waiting on the response and the work fits in a single-digit-hundred-ms budget.

**4. What's the difference between quantization, distillation, and pruning?**

All three reduce model cost; they attack different parts of the equation.

- **Quantization:** reduce the precision of weights (and sometimes activations) — FP32 → FP16 → INT8 → INT4. Same model architecture, smaller numbers. Easy, framework-supported, 2-8× memory/throughput gains. Some accuracy loss, usually small with techniques like AWQ/GPTQ.
- **Distillation:** train a smaller "student" model to mimic the outputs of a larger "teacher." Different (smaller) architecture. Big inference speedup, but you pay training cost and lose some capability. Common for shipping a 7B distilled from a 70B.
- **Pruning:** remove weights (set them to zero) that contribute little. Same architecture but sparse. Hardware-supported sparse compute is limited, so the win is often less than headline numbers suggest. Most useful when combined with retraining.

They compose. Many production models are distilled, then quantized, sometimes with structured sparsity on top.

**5. How does CloudFront help with inference latency?**

CloudFront is AWS's CDN. For inference it helps in three ways:
- **Edge-cacheable responses.** If many users get identical responses to identical inputs (think popular search queries, public product recommendations), cache them at the edge — the inference never runs.
- **Network latency reduction.** Even if the request hits origin, terminating TLS at the edge and routing over AWS's backbone is faster than the public internet.
- **Geographic distribution.** Users in Singapore hit a Singapore POP instead of crossing the Pacific.

CloudFront is *not* a GPU host — model inference still runs at origin (SageMaker, EKS, etc.). For dynamic personalized predictions (each user gets a different score) the caching layer doesn't help, but the network path improvements still do. Pair with Lambda@Edge for very lightweight inference at the edge itself.

---

### Medium

**6. Design a real-time recommendation system serving 100K QPS with p99 < 50 ms.**

A two-stage funnel:

```
Request → API Gateway → Recommendation service
                         │
                         ├── 1. Feature fetch (parallel)
                         │     ├── User features    ← DynamoDB / online feature store
                         │     ├── Context features ← from request payload
                         │     └── Candidate pool   ← cached top-N items
                         │
                         ├── 2. Retrieval (cheap, ANN)
                         │     FAISS or OpenSearch k-NN → top 1000 candidates
                         │
                         ├── 3. Ranking (expensive, deep model)
                         │     Score 1000 candidates → top 50
                         │     Triton on g5.2xlarge with dynamic batching
                         │
                         └── 4. Post-process (business rules, dedup, diversity)

Response (top 10-50 items) → user
```

Key decisions:
- **Two-stage funnel** — cannot run the deep model on millions of items per request; retrieval gates it.
- **Co-locate features in DynamoDB.** Single-digit-ms lookups. Pre-fetch in parallel.
- **Cache hot users** — top X% of traffic in ElastiCache (Redis).
- **Stateless ranker.** Horizontal scale with ALB. Autoscale on QPS + GPU utilization.
- **Dynamic batching** at the ranker to keep GPU utilization high without breaking latency budget.

Capacity sizing: 100K QPS × 5ms ranker = 500 batched inferences/sec needed; with batch=32 per call, ~16 ranker calls/sec per replica; ~10 replicas with headroom.

Latency budget: network 5ms · features 10ms · retrieval 5ms · rank 15ms · post 5ms · buffer 10ms = 50ms p99.

Failure modes to mention: cold start for new users (fall back to popular-items list), DynamoDB throttling (caching + adaptive capacity), ranker GPU saturation (autoscale + load shedding).

**7. How would you do a safe rollout of a new model version?**

A staged rollout with gates at each step:

1. **Offline eval** — candidate model must beat the production baseline on a frozen test set by some minimum margin. Gates registration.
2. **Shadow deployment** — mirror live traffic to the candidate alongside prod. Candidate's responses are logged, never returned to users. Compare prediction distributions and (when labels arrive) accuracy.
3. **Canary** — 1% of real traffic to the candidate. Monitor latency, error rate, business KPIs vs control. Automatic rollback on any alarm.
4. **Ramp** — 5% → 25% → 50% → 100% over hours or days. Each step requires "no regressions" gates.
5. **Blue/green switch** — once at 100%, keep the prior version warm and ready (`previous-production` tag in the registry).
6. **Monitor post-rollout** — for delayed metrics like accuracy that catch up with label arrival.

Critical accompanying disciplines:
- **Immutable model digests** — point production at a hash, not a mutable tag (Block 3).
- **Instant rollback** — switching traffic back to the prior version should be one command.
- **Log model version on every prediction** so post-hoc analysis can attribute behavior.

For LLMs, add an offline evaluation suite of representative prompts plus human eval on a sample before any traffic exposure.

**8. Walk through an LLM-serving stack and explain each optimization.**

Bottom to top:

1. **Quantization (AWQ/GPTQ INT4 or FP8 weights)** — cuts weight memory by 2-4×, lets a 70B model fit in ~17 GB.
2. **Tensor parallelism** — shards weights and KV cache across multiple GPUs within a node via NVLink. Used when model + KV pool exceeds one GPU.
3. **PagedAttention** — KV cache allocated in fixed 16-token blocks via per-sequence block tables. Eliminates internal fragmentation, enables prefix sharing across requests with shared prompts.
4. **Continuous batching** — re-build the batch every forward pass step. New requests join at the next step, finished ones leave immediately. 5-20× throughput vs naive batching.
5. **Disaggregated prefill/decode (advanced)** — run prompt prefill on a separate GPU pool from decode, so long prompts don't slow down concurrent decodes.
6. **Speculative decoding** — small draft model proposes N tokens, big model verifies in one forward pass. 1.5-3× speedup on decode.
7. **CUDA graphs / compiled kernels** — eliminate kernel launch overhead for the repeated decode step.
8. **Streaming output (SSE)** — emit tokens as they're generated so user sees first token in <500ms.
9. **Prompt caching / KV cache sharing** — system prompts and RAG contexts are stored once and reference-counted across users.
10. **Autoscaling on KV cache pressure** — scale up before memory is exhausted, not just on QPS.

Frameworks that bundle these: vLLM, TensorRT-LLM, TGI, SGLang.

**9. How do you handle cold starts for a 30 GB model?**

The 30 GB number rules out anything that loads weights from S3 on demand — that takes minutes over network. The strategy is *avoid* cold starts, then mitigate when unavoidable:

**Avoid:**
- **Minimum warm replicas** — never scale to zero in prod.
- **Provisioned concurrency** if using SageMaker Serverless.
- **Pre-warm before peak** — scheduled scaling ahead of known traffic.

**Mitigate when scaling up:**
- **Weights on FSx for Lustre** mounted on the node — parallel filesystem, near-instant load vs S3.
- **Local NVMe cache** seeded from a snapshot at AMI build time.
- **Bake the model into the container image** — pull image, model is already in the layer (works up to a point; very large images become slow themselves).
- **Pre-load on a sidecar / DaemonSet** so when a new pod schedules on an existing node, weights are local.
- **Persistent volumes (EBS snapshots)** that are pre-populated and attached to new instances.

For LLMs specifically: pair this with **persistent KV cache pools** that don't need to be re-warmed, and warm the engine with a few dummy inferences before serving real traffic.

**10. Your p99 latency just doubled. How do you diagnose it?**

A funnel from cheap to expensive checks:

1. **Confirm it's real and not a metric artifact.** Check p50, p95, p99 trends together. Check error rate — sometimes p99 spikes because retries are masking real failures.
2. **Was anything deployed recently?** New model version, container, autoscaling config, feature pipeline change, dependency bump.
3. **Layer-by-layer breakdown.** Decompose end-to-end latency into the stages from §7 (network → feature fetch → preprocess → model → postprocess). Find which stage's p99 grew.
4. **System metrics on the serving layer.** GPU/CPU utilization, memory pressure, queue depth, autoscaler events.
5. **Tail-specific causes:**
   - **Cold starts** — new replicas spinning up (check scale events).
   - **GC pauses** — JVM-based stacks (TGI, Triton's Java front-end).
   - **Hot keys** — one shard / one user / one tenant getting disproportionate traffic.
   - **Retries** — upstream timeouts causing your service to retry, exhausting connection pools.
   - **Noisy neighbor** — shared infrastructure (DB, feature store) under pressure from another workload.
6. **Input distribution shift** — longer prompts (LLM), bigger images, more candidates per ranking request all stretch latency.
7. **Downstream dependencies** — feature store, model registry pull on cold start, vector DB.

The trap: don't fix what isn't broken. Tail latency is almost always one specific cause; resist the urge to throw parallel "fixes" at it. Diagnose first, then fix.

**11. When would you choose Inferentia over an H100?**

**Inferentia (AWS Inf2/Trn1)** wins when:
- Workload is steady, high-volume, and well-supported by Neuron SDK (transformers, embeddings, ranking).
- Cost-per-inference is the dominant concern — Inferentia is roughly 30-50% cheaper than equivalent H100 capacity for many workloads.
- You don't need cutting-edge model support — Neuron lags slightly on the newest models / kernel optimizations.
- You're AWS-native and have the engineering bandwidth to port and tune for Neuron.

**H100 (or H200/B100) wins** when:
- You need maximum performance for frontier LLMs (70B+, MoE) — NVIDIA's software stack (vLLM, TensorRT-LLM, FlashAttention) is far more mature.
- You need bleeding-edge features (FP8, latest kernels, newest model architectures).
- You want portability — your stack runs on any NVIDIA GPU anywhere, not just AWS.
- Engineering time is more expensive than compute — H100 stacks "just work" with off-the-shelf frameworks.

Rule of thumb: **start on H100 to ship fast, evaluate Inferentia later if cost dominates and engineering effort is available**. For embeddings and small/medium models, Inferentia often wins decisively.

**12. What's the difference between dynamic batching and continuous batching?**

**Dynamic batching** is *request-level*: collect arriving requests for up to a few ms (or until a max batch size), then run them through the model as one batch. Each request is processed start-to-finish within that batch — they all enter and exit together. Works great for single-pass models (classification, embedding, vision).

**Continuous batching** is *iteration-level*: rebuild the batch every forward pass step. New requests can join at any iteration, finished requests leave immediately. Designed specifically for autoregressive LLMs where requests take many forward passes and finish at different times.

Why LLMs need the more complex version: with dynamic batching on an LLM, a 1000-token request locks the batch slot for 100× longer than a 10-token request, killing throughput. Continuous batching lets the short request finish and free its slot while the long one keeps going.

Continuous batching depends on PagedAttention to manage variable-length KV caches without pre-allocating max-length slabs.

---

### Harder

**13. Design serving for an LLM chatbot with 10K concurrent users, p99 first-token < 500 ms, streaming output, $X budget.**

Assumptions to state: average prompt 1000 tokens, average response 200 tokens, 80B-parameter model (e.g., Llama-3-70B-class), AWS-native.

**Architecture:**

```
Client → CloudFront → API Gateway → Chat service
                                       │
                                       ├── Prompt assembly (system + context + user)
                                       ├── Auth + rate limit
                                       ├── Content moderation (small classifier)
                                       │
                                       └── vLLM serving cluster on EKS
                                            ├── Replicas with TP=8 on p5.48xlarge
                                            ├── Continuous batching + PagedAttention
                                            ├── INT4 (AWQ) weights, FP8 activations
                                            └── Streaming responses via SSE/WebSocket
```

**Sizing:**
- Llama-3-70B INT4: ~35 GB weights, fits in TP=4 on H100s; TP=8 gives larger KV pool.
- KV cache pool per replica: ~400 GB on p5.48xlarge → supports ~1500-2000 concurrent sequences at 2K tokens each.
- 10K concurrent users / 1500 per replica ≈ 7-10 replicas. Provision 12 for headroom and rolling deploys.

**Hitting first-token < 500ms:**
- Prefill of 1000-token prompt on TP=8 H100 ≈ 200-300ms.
- Queue wait under continuous batching < 50ms typical.
- Network + auth + moderation ~100ms.
- Use **disaggregated prefill** if budget allows — separate prefill GPU pool keeps decode tail latency low.

**Cost levers:**
- INT4 quantization halves replica count needed.
- Prefix sharing for the system prompt — many users share it, KV stored once.
- Cache common interactions (greetings, FAQs).
- Use spot instances for non-peak hours (with eviction handling).
- Consider Inferentia for cheaper steady-state if model supported.

**Monitoring:**
- TTFT, TPOT, throughput tokens/sec.
- KV cache utilization per replica (autoscale on >70%).
- Per-user fairness (no one user starving others).

**14. Your customer-facing model needs to make calls to two upstream models and combine the results, all within 100 ms. Design the architecture.**

This is an **inference pipeline** problem. Three architecture patterns to consider:

**Option A: Sequential calls (bad).**
Service → Model A (40ms) → Model B (40ms) → Combine (5ms) → Response. ~85ms p50, but p99 blows past 100ms easily.

**Option B: Parallel calls (good for independent models).**
```
Service ──┬── Model A (40ms)  ──┐
          │                      ├── Combine (5ms) → Response
          └── Model B (40ms)  ──┘
```
End-to-end ≈ max(A, B) + 5ms ≈ 45ms. Use when A and B are independent (don't need each other's output).

**Option C: One model conditioned on the other (must be sequential).** If B needs A's output, you're stuck with sequential. Mitigations:
- Co-locate A and B on the same host (eliminate network hop).
- Make A's output as small as possible (don't pass huge tensors).
- Use shared memory or local gRPC instead of HTTP.

**Design considerations:**
- **Timeouts and fallbacks.** If Model A takes >70ms, don't wait for it — use a cached / default value and continue. Don't let one slow model break the whole pipeline.
- **Hedged requests for tail latency.** If first request to A doesn't respond in 30ms, send a second request to a different replica; take whichever returns first.
- **Circuit breakers** for upstream failures.
- **Co-locate the orchestration layer with the models** — same VPC, ideally same AZ, to minimize network.
- **Budget allocation:** 100ms total = 10ms network + 50ms parallel inference + 10ms combine/postprocess + 30ms buffer for p99.

If A and B are both small enough, an alternative is **inference pipeline mode** (SageMaker Pipelines or Triton ensembles) running both models in the same container — no network between them.

**15. How would you serve 10,000 small personalized models, each with low QPS but tight latency requirements?**

This is the classic **multi-model serving** problem. Dedicating one endpoint per model is wasteful (10,000 idle endpoints) and probably impossible cost-wise.

**Solution: Multi-Model Endpoint (MME) pattern.**

```
Request (model_id, input) → Router → Inference replica fleet
                                        │
                                        ├── In-memory cache of recently used models (LRU)
                                        ├── Load model from S3 on cache miss (cold)
                                        └── Serve inference
```

**SageMaker MME** does this natively: a single endpoint can host thousands of models on a shared fleet. Models are loaded into memory on demand and evicted (LRU) when memory fills.

**Design choices:**

- **Sticky routing.** Route requests for the same model to the same replica when possible to maximize cache hits. Consistent hashing on `model_id`.
- **Cold-load mitigation.** Models on local SSD / FSx, not just S3. Pre-warm popular models.
- **Memory-aware admission.** If a model doesn't fit in memory and no eviction candidate exists, return error or queue.
- **Per-tenant SLOs.** Some customers' models may need dedicated capacity — hybrid of MME for tail + dedicated endpoints for VIPs.
- **Right-size the underlying instances.** Many small models per instance = high density.

**Tight latency on cold load:**
- Keep models small enough to load in <100ms.
- Predict which models will be needed (pre-warm based on usage patterns).
- If a model is rare, accept the cold-start hit and surface it in SLOs.
- Consider **adapter-based serving** (LoRA): base model loaded once, per-tenant adapters loaded on demand (much smaller — KB to MB instead of MB to GB).

The fundamental tradeoff: **density (cost) vs cold-start tail latency.** LoRA-style adapter sharing has emerged as a game-changer here for 2025.

**16. Design the serving infrastructure for a fraud detection system that must score every transaction within 30 ms, including a 7-day rolling feature lookup.**

A tight budget. Every component has to be tuned.

**Architecture:**

```
Transaction event → API → Fraud scoring service
                            │
                            ├── 1. Feature fetch (parallel, 5-10 ms)
                            │     ├── User profile features    ← DynamoDB
                            │     ├── 7-day rolling features   ← DynamoDB (precomputed)
                            │     └── Transaction features     ← from payload
                            │
                            ├── 2. Preprocess (1-2 ms)
                            │
                            ├── 3. Model inference (5-10 ms)
                            │     XGBoost or compact NN on CPU
                            │     (Inferentia or g5 if NN-based)
                            │
                            └── 4. Threshold + response (1 ms)
```

**Latency budget breakdown (30ms target):**
- Network ingress: 3ms
- Feature fetch (parallel): 8ms
- Preprocess: 2ms
- Inference: 8ms
- Post-process: 1ms
- Network egress: 3ms
- Buffer: 5ms

**The 7-day rolling features — the critical design choice.** Computing them at request time is impossible in 30ms. Solution:

- **Precompute via streaming.** Flink/Kinesis Data Analytics maintains rolling 7-day aggregates per user, continuously writing to the online feature store (DynamoDB).
- **Read-only at request time.** The scoring service just does a single-digit-ms KV lookup.
- **Watermarks** to handle late events without breaking aggregates.

**Other design notes:**
- **Synchronous (request blocks).** Fraud scoring sits in the payment auth path — async isn't an option.
- **Tree-based or small NN model.** A 100MB XGBoost on CPU is faster and cheaper than a deep model here; use deep model only if accuracy gap justifies it.
- **Fallback path.** If model inference times out, default to a rules-based score; never block a payment because the model is slow.
- **Idempotency.** Retries must not double-score (use a transaction ID).
- **Logging every prediction** (model version, features, score) for offline analysis and label-joining when chargebacks arrive.

**Capacity:** depends on transaction rate. At 50K TPS, with a 10ms inference, ~500 batched scores per second per replica → ~100 replicas.

**Monitoring:** p99 latency, error rate, prediction drift (fraud rate suddenly tripled?), feature staleness (rolling features should be <30s old).

**17. Walk me through what happens to GPU memory during an LLM generation request, from prefill through decode.**

**Initial state (before request).** GPU memory contains:
- Model weights (sharded across TP group): e.g., 17.5 GB per H100 for Llama-3-70B FP16 TP=8.
- Activations / workspace: ~5 GB.
- Free KV cache pool: ~57 GB per GPU (≈460 GB across 8 GPUs).
- Some existing sequences may already be active, holding KV cache blocks.

**Prefill phase.** Request arrives with a 1000-token prompt.

1. Scheduler checks: is there enough free KV cache pool to hold 1000 tokens for this sequence? Compute required blocks (1000 / 16 = 63 blocks per GPU).
2. If yes, allocate 63 blocks from the pool, populate the sequence's block table.
3. Tokenize → token IDs → embed → forward pass through all transformer layers.
4. During each layer's attention, compute K and V for all 1000 positions in parallel; write them into the allocated KV blocks.
5. Compute attention output, FFN, all-reduce across TP group, continue.
6. Generate first output token from the final hidden state.

Memory state after prefill: model weights unchanged, this sequence now holds 63 KV blocks per GPU (~2.5 GB per GPU just for this one sequence).

**Decode phase.** Generate output tokens one at a time.

For each step (say, generating the 200 output tokens):
1. Scheduler picks active sequences for this step (continuous batching).
2. For *this* sequence: read its block table, gather K and V from its 63 (then 64, 65, ...) blocks.
3. Compute Q for the single new token, compute attention vs the gathered KV.
4. Compute new K and V for this new position; append to the sequence's last block.
5. If the last block is full (every 16 tokens), request a new block from the pool, extend the block table by one entry. Pool's free list shrinks by one.

Each decode step adds one slot (a fraction of a block) to KV memory usage.

**Completion.** Sequence emits `<EOS>` or hits max length.

1. All blocks in the sequence's block table are returned to the free pool.
2. Pool's free list grows by however many blocks the sequence held.
3. Other waiting sequences can now be admitted.

**Failure modes:**
- **OOM mid-decode.** A sequence's KV grows past available pool. Scheduler may **preempt** another sequence (evict its blocks, recompute or swap to CPU later) to make room.
- **Prefix sharing.** If this request's prompt matches an existing cached prefix, the block table points at existing blocks — KV memory is reused, not duplicated.

**The mental model:** GPU memory is roughly **weights + active KV cache pool + activations**. Weights are fixed; activations are bounded by batch size; **KV cache fluctuates with concurrent sequences and their lengths**. The serving system's central job is to manage that fluctuation without dropping requests or running out of memory.

---

## 12. Exercises

### Exercise A (15 min) — Architecture and budget
Sketch this architecture and annotate the latency budget for each hop:
```
Client → ALB → SageMaker real-time endpoint (Triton, dynamic batching, autoscaled)
                       │
                       ▼
               Feature Store (DynamoDB online) ← Redis cache
```
For a p99 SLO of 100 ms, what's your budget for each layer? Where would you cache? What's the biggest risk to the SLO?

### Exercise B (15 min) — Pick the serving pattern
For each scenario, pick a serving pattern (real-time / batch / async / streaming / edge) and justify:
1. Nightly LTV scoring for 100M users.
2. Real-time fraud detection on payment transactions.
3. AI-generated 500-word product descriptions on demand.
4. Anomaly detection on server metrics streamed every 10 seconds.
5. Voice transcription on a smart speaker.
6. Generating personalized email subject lines for tomorrow's campaign.
7. Live captioning during a video conference.

### Exercise C (15 min) — LLM serving design
A team wants to self-host Llama-3-70B (FP16 ≈ 140 GB) for a chatbot. p99 TTFT < 500 ms, streaming output, expected peak 200 concurrent users.

Design the serving stack. Choose:
- Hardware (which GPU(s), how many)
- Quantization (or not)
- Serving software (vLLM/TGI/TensorRT-LLM)
- Batching strategy
- KV cache memory budget per user (estimate)
- How you'd handle cold starts
- How you'd autoscale

---

## 13. Recap — the spine of Block 4

- Pick the **serving pattern** first (real-time / batch / async / streaming / edge); everything flows from it.
- The **inference server + container + orchestrator + load balancer** stack runs the model. Triton on EKS, or SageMaker Endpoints, are the AWS defaults.
- **Performance levers**: dynamic batching, quantization, distillation, pruning, compilation, caching, hardware choice. Each has a tradeoff.
- **Autoscaling** runs into the **cold start** problem — mitigate with warm replicas, fast-load storage, pre-warming, snapshot-based starts.
- **Multi-model endpoints** amortize GPU cost across many low-QPS models.
- **Safe rollouts**: shadow → canary → A/B → ramp → 100%, with blue/green for instant rollback. Automated, rehearsed, fast.
- The **latency budget** is the master discipline. Measure each layer; attack the fattest.
- **Tail latency** (p99, p99.9) is the real interview question. Hedged requests, capacity headroom, no surprise GC pauses.
- **LLM serving** is its own world: KV cache dominates memory, PagedAttention and continuous batching are essential, speculative decoding helps, prefill vs decode have different optimal configs, streaming output is non-negotiable for UX.
- **Cost optimization** comes from right-sizing, utilization, per-inference cost reduction, and volume reduction (cascades, caching, pre-compute).

---

**Next:** [Block 5 — Orchestration, Pipelines & MLOps](05_orchestration_mlops.md)
