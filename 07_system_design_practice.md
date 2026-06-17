# Block 7 — System Design Practice (90–120 min)

> **Goal:** Synthesize everything from the previous blocks. The objective isn't to design five new systems from scratch — it's to internalize a **repeatable structure** for ML system-design interviews, then walk through enough problems that you can answer "design X" questions fluently.
>
> **How to use this block:** read sections 1-3 to lock in the framework, then pick **two** problems and design end-to-end with a timer (20-25 min each). Draw the architecture on paper. Articulate the tradeoffs out loud. The goal is to develop the *motor pattern* of doing system design — that's the differentiator in interviews.

---

## Why this block matters

System design questions are the highest-signal part of ML infrastructure interviews. They're how interviewers separate "knows the concepts" from "can build it." Specifically they reveal:

- **Whether you can frame requirements** (or just dive into solutions).
- **Whether you can estimate** (or just hand-wave at "it'll scale").
- **Whether you understand tradeoffs** (or just recite buzzwords).
- **Whether you've actually operated systems** (or just read about them).

The good news: ML system design has a **repeatable structure**. You don't have to invent the architecture each time. You have a small library of patterns (two-stage funnel, online feature lookup, async inference, multi-model serving, LLM serving stack, batch precompute) and the work in the interview is *matching* patterns to constraints, then articulating the choices.

This block teaches the framework, then provides five canonical problems with complete worked solutions — your reference vocabulary for the next month of interviews.

---

## 1. The system-design framework

A repeatable template that works across ML system-design questions. Use this exact order in interviews; don't skip steps.

### 1.1 Clarify requirements (2-3 min)

The single most under-invested step in junior candidates' answers. Half of the interview's signal is in the questions you ask before drawing anything.

What to clarify:

- **Scale.** QPS, users, data volume, model size, growth.
- **Latency SLO.** p50, p99, p99.9. Different decisions for 10ms vs 1000ms.
- **Freshness.** How stale can features / models / predictions be?
- **Cost / budget.** Is this a $1K / month or $1M / month system?
- **Reliability target.** 99% or 99.99% uptime?
- **Geography.** Single region or global?
- **Privacy / compliance.** Healthcare, finance, EU users, child data?
- **What the predictions affect.** User experience? Money? Lives?
- **Existing infrastructure.** AWS? Multi-cloud? Constraints on what you can use?
- **Team size and skill.** A 3-person team won't run Kubernetes from scratch.

Ask 2-4 clarifying questions; state your assumptions for everything else. Don't fish for a perfect spec — make defensible assumptions and move on.

### 1.2 Sketch the high-level architecture (5 min)

Boxes and arrows. Components labeled, data flow direction shown. Cover ingest, training, serving, monitoring at minimum.

Don't put implementation details in this picture (e.g., "vLLM with TP=8" goes in the deep-dive, not the high-level sketch). The high-level architecture is the conversation map; the details come next.

### 1.3 Walk through the request / data path (5-10 min)

Narrate end-to-end. "A request comes in, it goes to the API gateway, then..." This is where the interviewer learns whether you understand the system viscerally or just at the diagram level.

For each stage, mention:
- What it does.
- What it talks to.
- What can go wrong.

### 1.4 Identify the bottleneck (2 min)

Explicitly. "The bottleneck here will be..." Some candidates skip this and miss the chance to show they understand what's actually expensive. Senior interviewers care a lot about this.

The bottleneck is usually one of:
- **The model itself** (compute-bound) — common for LLMs, big NNs.
- **Feature fetch / I/O** (memory bandwidth or network).
- **Cross-service coordination** (the long tail of dependencies).
- **Cold starts** at scale-up.
- **Hot keys** / data skew.

### 1.5 Discuss the hard parts (10 min)

The interesting questions: drift, cold starts, consistency, fairness, multi-tenancy, data quality, cost. Pick the 3-4 that matter most for this system; spend real time on each.

### 1.6 Cover failure modes and monitoring (5 min)

What breaks, how you detect it, what you do about it. Be specific: not "we monitor things" but "we alarm on p99 latency, prediction drift, feature freshness, and per-cohort accuracy regression."

### 1.7 Discuss tradeoffs and alternatives (5 min)

For your big design choices, name 2-3 alternatives you considered and why you rejected them. This is the strongest signal you've actually reasoned about the problem and aren't just defaulting to the first idea.

---

## 2. The pattern library — what good designs draw from

Most ML systems are assembled from a small set of patterns. Knowing the catalog is half the work.

### 2.1 Real-time online inference
Sync request → model → response, p99 in single-digit to hundreds of milliseconds. SageMaker Endpoints, EKS+vLLM, custom service. Use for user-facing decisions.

### 2.2 Async inference
Caller submits, polls or callback for results. Latency tolerance: seconds to minutes. Good for expensive jobs (long-context LLM, video generation, document summarization).

### 2.3 Batch inference
Scheduled job over a large dataset, results written to a store. Good for precomputed recommendations, embedding refresh, periodic scoring.

### 2.4 Two-stage retrieval + ranking
Cheap retrieval (ANN, heuristic) gates expensive ranking. Used in recsys, search, ads, RAG. Essential when candidate space is huge.

### 2.5 Online feature lookup
Online feature store (DynamoDB / Redis / ScyllaDB) keyed by entity ID. Single-digit ms reads. Pair with batch / streaming materialization (Block 1).

### 2.6 Streaming feature computation
Flink / Kinesis Data Analytics maintains rolling features, writes to online store. Use when features must reflect recent events (last 5 minutes, last hour).

### 2.7 Multi-model serving
One endpoint hosts many models (MME), or one model with many adapters (LoRA). Use when you have thousands of small models or per-customer personalization.

### 2.8 LLM serving stack
vLLM / TensorRT-LLM with continuous batching, PagedAttention, TP, quantization. Use for any frontier-scale LLM serving.

### 2.9 Shadow / canary deployment
New model runs alongside old, evaluated quietly, then ramped up. Mandatory for production model rollouts.

### 2.10 Continuous training loop
Drift detection or schedule triggers retraining → eval gate → register → staging → canary → prod. Closes the feedback loop.

### 2.11 Prediction logging + delayed-label evaluation
Every prediction logged with features and model version; join with labels when they arrive; compute true accuracy by cohort.

### 2.12 Pre-deployment safety gate
Offline eval must beat baseline + slice-level non-regression + fairness check. Combination prevents bad models from reaching production.

In an interview, you'll usually assemble 4-7 of these into the answer.

---

## 3. Capacity estimation — the math you should be able to do quickly

Interviewers love when candidates can estimate. The math is simple but you have to do it cold.

### 3.1 Numbers worth memorizing

- **GPU compute**: H100 ≈ 1000 TFLOPs FP16 (with tensor cores). A100 ≈ 300 TFLOPs.
- **GPU memory**: H100 = 80 GB HBM. H200 = 141 GB. B100/B200 ≈ 192 GB+.
- **GPU bandwidth**: HBM ≈ 2-3 TB/s. NVLink intra-node ≈ 600-900 GB/s. EFA inter-node ≈ 50 GB/s.
- **DynamoDB**: single-digit ms reads at any scale.
- **Redis / ElastiCache**: sub-millisecond.
- **S3**: ~100 ms first-byte latency; high parallelism for throughput.
- **Average inference latency for a single transformer forward pass**: 1ms - 100ms depending on model size.
- **Cost rough**: H100 ≈ $5-10 per GPU-hour on-demand on AWS.
- **LLM serving throughput**: order of magnitude 100-10,000 tokens/sec depending on model size, batch, quantization.

### 3.2 The estimation recipe

For "how many replicas do I need for X QPS at Y latency?":

```
1. Per-replica throughput = (per-replica batch size) / (per-request latency)
   e.g., batch 32, 20ms per batch → 1600 requests/sec per replica

2. Replicas needed = target QPS / per-replica throughput
   e.g., 100K QPS / 1600 = ~63 replicas

3. Add 20-50% headroom for spikes, deployments, failures.
```

For "how much memory does this model need at training time?":

```
Per-GPU memory = (16N / parallelism degree) + activations + workspace

where N = parameter count, 16 bytes per param covers Adam + master weights + grads + working copy.
Activations depend on batch × seq × layers × ~dtype × ~constant; usually estimable to ±30%.
```

For "how much memory does this model need for serving?":

```
Per-GPU memory ≈ (weights / TP) + activations + KV cache pool

For Llama-3 70B in FP16 with TP=8:
  weights: 140/8 = 17.5 GB per GPU
  KV cache pool: ~57 GB per GPU free
  Concurrent sequences: depends on context length
```

### 3.3 Common sanity checks

- **Is the latency budget realistic?** Sum the unavoidable hops (network, feature fetch, model, post-process). If it exceeds the SLO, you have a problem.
- **Is the QPS achievable on the proposed hardware?** Per-replica QPS × replicas ≥ peak QPS × headroom.
- **Does the storage I/O keep up with the training compute?** If your data loader can't feed the GPUs, expensive GPUs sit idle.
- **Does the cost make sense?** Hardware × time × utilization should land in a believable range. Order-of-magnitude check.

---

## 4. The five canonical problems

The rest of the block is worked-through system designs. Read each as a template; the actual goal is to practice these patterns until they're reflexive.

For each problem, the structure is:
1. Requirements / clarifications.
2. High-level architecture.
3. Walk through the path.
4. Bottleneck.
5. Hard parts.
6. Failure modes + monitoring.
7. Alternatives considered.

---

## 5. Problem A — News-feed ranking

### 5.1 Stated problem

> Design a news-feed ranking system. 1B users, ~10K candidate items per request, p99 < 100 ms, ~500K QPS peak.

### 5.2 Clarifying assumptions

I'd ask the interviewer; in the absence of an interviewer, state these:

- **Personalized ranking per user**, not global.
- **Candidates already retrieved** by an upstream service (or in-scope to design).
- **Items are short-lived posts/articles** — content turnover is high; embeddings change.
- **Cold-start users are common** (new signups every day).
- **Single-region for now**, can extend.
- **Budget: pragmatic but not unlimited** — optimize cost subject to SLO.

### 5.3 High-level architecture

```
                                ┌──────────────────────┐
                                │ Client app           │
                                └──────────┬───────────┘
                                           │
                                           ▼
                                ┌──────────────────────┐
                                │ Feed API (request)   │
                                └──────────┬───────────┘
                                           │
                                           ▼
                       ┌───────────────────────────────────────┐
                       │ Feed Ranking Service                  │
                       │                                       │
                       │   1. Fetch user context (parallel)    │
                       │       ├─ User features (DDB)          │
                       │       ├─ Cached user embedding (Redis)│
                       │       └─ Real-time signals (Kinesis)  │
                       │                                       │
                       │   2. Retrieval (cheap)                │
                       │       ANN over item embeddings        │
                       │       (FAISS / OpenSearch k-NN)       │
                       │       → top 1000 candidates           │
                       │                                       │
                       │   3. Ranker (expensive, deep model)   │
                       │       Triton or TorchServe with       │
                       │       dynamic batching                │
                       │       g5.2xlarge replicas, autoscaled │
                       │       → top 100 candidates with scores│
                       │                                       │
                       │   4. Post-process                     │
                       │       Business rules, dedup, diversity│
                       │       → top 30 items                  │
                       └──────────────────┬────────────────────┘
                                          │
                                          ▼
                                ┌──────────────────────┐
                                │ Response             │
                                └──────────────────────┘
```

Supporting infrastructure:

```
Item embedding refresh (batch nightly + streaming for new items)
   ↓
Vector store (FAISS / OpenSearch)

User feature pipeline
   ↓
SageMaker Feature Store (DDB online, S3 offline)

Item engagement events → Kinesis → Flink
   ├→ Online features (5-min rolling)
   └→ Logs / training data

Model training
   Daily/weekly on engagement data
   Eval + register + canary deploy

Prediction logging
   Every served slate logged for training and monitoring
```

### 5.4 Walking through the request

A request from user U arrives:

1. **Feed API** authenticates and routes to the feed ranking service.
2. **Parallel feature fetch:**
   - User profile features from DynamoDB (~5 ms).
   - User embedding cache lookup from Redis (~1 ms).
   - Real-time signals (last 5 minutes of activity) from online store updated by Flink (~5 ms).
3. **Retrieval:** ANN search over the item index using the user embedding returns top 1000 candidates (~10 ms).
4. **Feature enrichment for candidates:** batch-fetch features for the 1000 items from DynamoDB (~5-10 ms — batched calls, multi-get).
5. **Ranking:** the 1000 (user × item) pairs are scored by the deep ranking model. Dynamic batching at the model server groups multiple users' candidates into batches (~15 ms model inference on GPU).
6. **Post-processing:** business rules (no duplicates within last 24h, content moderation flags, diversity boost), trim to top 30 (~5 ms).
7. **Logging:** the served slate plus the model version, features used, and scores logged asynchronously to Kinesis for monitoring and future training.
8. **Response** returned to user (~5 ms network).

### 5.5 Latency budget

```
Network ingress           5 ms
Feature fetch (parallel)  10 ms
Retrieval                 15 ms
Candidate features        10 ms
Ranking model            15 ms
Post-process              5 ms
Logging (async)           0 ms (off the hot path)
Network egress            5 ms
Buffer (p99 vs p50)      35 ms
─────────────────────────────
p99 budget               100 ms ✓
```

### 5.6 Bottleneck

**The ranking model is the most expensive single step**, and at peak QPS it dominates GPU cost.

Capacity math:
- 500K QPS / dynamic batch size 32 ≈ 16K batched inferences/sec needed.
- One g5.2xlarge replica with this model handles ~50 batched inferences/sec.
- 16K / 50 ≈ 320 replicas needed at peak. Add 30% headroom → ~420 replicas.

### 5.7 Hard parts

**Cold-start users (no history).**
- Fall back to a popularity-based candidate set + a "general" user embedding.
- Use signup-time context (locale, sign-up source) for initial personalization.
- Update embedding aggressively as signals accumulate.

**Item freshness.**
- New items must enter the index quickly.
- Streaming pipeline indexes new items within minutes of creation.
- Embedding for a new item starts as a content-based embedding (text + image features); updates as engagement data arrives.

**Feedback loops.**
- The ranker shows X → users click X → model learns "users like X." Over time, diversity collapses.
- Mitigation: ε-greedy exploration in retrieval, diversity penalty in post-processing, periodic holdout cohorts that get diverse content.

**Per-region latency.**
- For global scale, replicate the feed service per region, feature store per region. Vector index can be central with replicas at the edge, or fully regional.

**Hot users / influencers.**
- A celebrity's content might be in 100M users' candidate sets per minute, hitting the same DDB rows.
- Cache hot item features in Redis. DynamoDB DAX for adaptive caching.

### 5.8 Monitoring and failure modes

- **System:** p50 / p99 latency per stage, error rate, replica utilization, autoscaler events.
- **Quality:** CTR per slate position, dwell time, downstream business KPIs (DAU, time spent).
- **Drift:** prediction score distribution drift, feature drift, per-cohort CTR drop.
- **Per-slice:** per country, per device, per cohort.
- **Specific failure modes:**
  - Feature store throttling → fall back to cached / default features.
  - Ranker model OOM → autoscaler + circuit breaker.
  - Vector index stale → alert on freshness; fail open with popularity ranking.

### 5.9 Alternatives considered

- **Single-stage model over all items:** infeasible — 10K candidates × deep model × 500K QPS doesn't fit any budget.
- **Pre-computed feed (batch only):** loses real-time personalization; staleness too high.
- **Pull-only ranking (on-demand for each item):** wastes compute on items users won't see; doesn't scale.

The two-stage retrieval + ranking pattern is the only viable answer for this scale.

---

## 6. Problem B — Real-time fraud detection on payments

### 6.1 Stated problem

> Design real-time fraud detection. Each transaction must be scored in <50 ms (synchronous, blocks payment authorization). Features include 7-day rolling spend history, velocity, merchant patterns. False positives cost customer trust; false negatives cost the company money.

### 6.2 Clarifying assumptions

- **Synchronous scoring** in the payment authorization path. Hard latency budget.
- **High volume**: say 50K transactions per second peak.
- **Labels arrive late**: chargebacks come in 1-90 days.
- **Asymmetric costs**: false positive blocks legit transaction (bad UX, lost revenue); false negative lets fraud through.
- **Regulatory**: explainability required for disputed denials.

### 6.3 High-level architecture

```
Payment authorization gateway
       │ (transaction event, sync call)
       ▼
┌─────────────────────────────────────────────────┐
│ Fraud Scoring Service                            │
│                                                  │
│   1. Feature fetch (parallel, 5-10 ms)           │
│     ├ User profile features    ← DynamoDB        │
│     ├ 7-day rolling features   ← DynamoDB        │
│     │   (precomputed by Flink streaming job)     │
│     ├ Merchant features        ← DynamoDB        │
│     └ Transaction features     ← from payload    │
│                                                  │
│   2. Preprocess (1-2 ms)                         │
│                                                  │
│   3. Model inference (5-10 ms)                   │
│     XGBoost on CPU, or compact NN                │
│     Triton with dynamic batching                 │
│                                                  │
│   4. Score → decision (threshold + business      │
│             rule overlay) (1 ms)                 │
│                                                  │
│   5. Log everything → Kinesis (async)            │
└──────────────────┬───────────────────────────────┘
                   │
                   ▼
        approve / decline / step-up auth

Supporting infrastructure:

   Transaction events → Kinesis → Flink (rolling features)
        │
        └─→ updates DynamoDB online store every few seconds

   Long-term storage: Kinesis → Firehose → S3 (training data)

   Daily training pipeline:
     S3 events → labels (chargebacks, delayed) → training set
     Train candidate → eval → register → canary

   Monitoring:
     Per-transaction logged with model version, score, features
     Daily: prediction drift, score distribution
     Weekly+: accuracy as labels accumulate
```

### 6.4 Latency budget

```
Network ingress           3 ms
Feature fetch (parallel)  8 ms
Preprocess                2 ms
Model inference           8 ms
Decision + post           2 ms
Logging (async)           0 ms
Network egress            3 ms
Buffer for p99           24 ms
─────────────────────────────
p99 budget               50 ms ✓
```

### 6.5 The critical design decision: where the 7-day rolling features come from

Computing 7-day rolling spend from raw events at request time is impossible in 50 ms.

**Solution:** precompute via streaming.
- Flink (or Kinesis Data Analytics for Apache Flink) consumes the transaction stream.
- Maintains per-user 7-day rolling aggregates (sum, count, max, std) as stateful operators.
- Writes the current value to DynamoDB online store every few seconds.
- At request time, the scoring service does a single-digit-ms DDB read.

This is the textbook streaming-precomputed-feature pattern from Block 1.

### 6.6 Bottleneck

**Either the model inference or the feature fetch**, depending on tuning. For tree-based models like XGBoost, inference is dominated by CPU work, often comparable to the feature fetch over network. For NN-based models on GPU, inference may dominate.

At 50K TPS:
- Per replica handling ~500 requests/sec → ~100 replicas.
- DynamoDB read capacity: 50K reads/sec × 4 reads per transaction = 200K read capacity units sustained. Set up auto-scaling with provisioned + on-demand.

### 6.7 Hard parts

**Asymmetric cost in thresholding.**
- Don't optimize for accuracy; optimize for expected business value.
- Cost matrix: false positive cost ≠ false negative cost.
- Different thresholds per user segment (a high-value customer may have different cost ratios than a new user).

**Label delay (chargebacks arrive in 1-90 days).**
- Can't measure accuracy in real time. Rely on proxies: prediction drift, transaction approval rate, customer complaint rate, fraud team disposition rate.
- Long-running daily job joins chargebacks with prior predictions.

**Selection bias.**
- The model blocks what it flags. We never see whether blocked transactions would have been fraud.
- Mitigation: reserve a small holdout (e.g., 1%) where the model's "block" decision is not enforced — these provide unbiased labels.

**Adversarial drift.**
- Fraudsters adapt to model signals. Drift is not random; it's actively pushed against you.
- Mitigation: aggressive retraining cadence (weekly or faster), prediction drift monitoring, ensemble with rules that capture latest patterns.

**Explainability for disputed declines.**
- For a denied transaction the user disputes, you must justify the decision (regulatory).
- Use models supporting explainability (XGBoost with SHAP, or a separate explainability service for NN models).
- Log feature contributions per decision.

**Failure mode: model is slow / down.**
- The payment cannot wait — must default to a fallback rule-based score or to "approve with monitoring" or "step-up auth" (extra friction but not denial).
- Never block payments due to model unavailability; the business cost is too high.

### 6.8 Monitoring

- **System:** latency per stage, error rate, DDB throttling, Flink lag.
- **Quality (proxies):** prediction drift (score distribution), approval rate, chargeback rate over rolling windows.
- **Quality (delayed):** weekly accuracy on labels that have arrived.
- **Per-segment:** by country, merchant category, transaction size buckets.
- **Adversarial signals:** sudden spike in transactions just below decline thresholds (people testing the line).

### 6.9 Alternatives considered

- **Async scoring (after-the-fact):** doesn't help — fraud is in the auth path.
- **Rule-only system:** too rigid; misses subtle fraud patterns and overblocks legit users.
- **Deep model on GPU:** higher latency, higher cost; tree models are sufficient and cheaper at this scale.
- **Compute rolling features at request time:** impossible in 50 ms.

---

## 7. Problem C — LLM-powered chatbot

### 7.1 Stated problem

> Design serving for an LLM chatbot. 10K concurrent users, p99 first-token latency < 500 ms, streaming output. Average prompt 1000 tokens, average response 200 tokens. Reasonable cost-sensitivity (this is a product, not a free demo).

### 7.2 Clarifying assumptions

- **Model size**: assume a 70B-class open model (Llama-3 70B or equivalent), good quality, manageable footprint.
- **Multi-turn conversations**: prior turns concatenated to the prompt.
- **System prompts shared across users**: prefix caching is valuable.
- **Geographic spread**: assume single region for the design; multi-region as extension.
- **Budget**: optimize cost subject to SLO; not free, not unlimited.

### 7.3 High-level architecture

```
Client (browser / mobile)
   │  (WebSocket / SSE for streaming)
   ▼
CloudFront / API Gateway
   │
   ▼
Chat service (orchestration)
   ├ Auth & rate limiting
   ├ Conversation state load (DynamoDB)
   ├ System prompt assembly
   ├ Content moderation (small classifier)
   │
   ▼
vLLM serving cluster on EKS
   │
   ├ Replicas: p5.48xlarge (8× H100), TP=8 per replica
   ├ INT4 weights (AWQ) → ~17 GB per GPU after sharding
   ├ Continuous batching + PagedAttention
   ├ Prefix cache: system prompt shared across users
   ├ Streaming output (SSE)
   │
   ▼
Response streamed back to client token-by-token
```

Supporting infrastructure:

```
- Prompt logs → Kinesis → S3 (with PII handling)
- Conversation state → DynamoDB (TTL'd)
- Model artifacts → S3, mounted via FSx for Lustre on serving nodes
  for fast load
- Monitoring:
    System: GPU utilization, KV cache utilization, TTFT, TPOT
    Quality: refusal rate, response length, sampled LLM-judge eval
    Cost: tokens generated per request, cost-per-conversation
- Pre-deployment:
    Eval suite of representative prompts run before any traffic
    Sampled human eval before production rollout
- Output moderation: streaming-aware safety classifier on output
```

### 7.4 Sizing

Llama-3 70B at INT4: ~35 GB total weights. On p5.48xlarge (8× H100), TP=8 gives larger KV cache pool.

**Per replica:**
- Weights: 35 GB / 8 = 4.4 GB per GPU.
- KV cache pool: ~70 GB per GPU = ~560 GB across the replica.
- At 330 KB / token of KV cache, that's ~1.7M tokens of KV cache available.
- Supports ~1500-2000 concurrent active sequences at 2K context, more at shorter contexts.

**Replicas for 10K concurrent users:**
- 10K / ~1500 per replica ≈ 7 replicas. Provision 10-12 for headroom, rolling deploys, and tail handling.

### 7.5 Hitting TTFT < 500ms

The user perceives latency until the first token arrives. This is dominated by:

1. **Network ingress to chat service:** ~50 ms.
2. **Auth + moderation:** ~50 ms.
3. **Conversation state load:** ~10 ms.
4. **Routing to a vLLM replica:** ~5 ms.
5. **Queue wait at the replica:** continuous batching keeps this low (< 50 ms typical).
6. **Prefill of 1000-token prompt at TP=8:** ~200-300 ms.
7. **First token sampling:** ~20 ms.

Total: 350-500 ms. Tight; depends on prefill performance.

**Levers to hit it consistently:**
- **Prefix cache hits** for shared system prompts cut prefill time dramatically (only the new tokens prefilled).
- **Disaggregated prefill** (separate GPU pool for prefill) keeps prefill from blocking decodes of other users.
- **Smaller model fallback** for trivial requests (route by intent classifier).
- **Aggressive autoscale on KV cache pressure** to keep batch sizes from saturating.

### 7.6 Cost levers

- **INT4 quantization** halves replica count needed vs FP16.
- **Prefix sharing** (the same long system prompt isn't stored 10K times).
- **Cache** frequent identical exchanges (greetings, FAQs) at the edge.
- **Spot instances** for non-peak hours, with graceful preemption.
- **Inferentia / Trainium** for cheaper steady-state once the model is supported.
- **Per-customer rate limits** to avoid abusive users eating the budget.

### 7.7 Hard parts

**Streaming output.**
- Use Server-Sent Events (SSE) or WebSocket. HTTP chunked is also possible but worse for proxies.
- Client must handle partial responses, reconnects, mid-stream errors.

**KV cache pressure.**
- The bottleneck for concurrent users isn't compute, it's KV cache memory.
- Long-context conversations consume disproportionate KV memory.
- Eviction policy: longest-idle? Or use CPU-swap to keep them but slower to resume?

**Quality monitoring without ground truth.**
- LLM-as-judge on sampled outputs for ongoing quality.
- Refusal rate, response length distribution as proxies.
- User feedback (thumbs, regenerate) as soft signal.
- Periodic golden-set evaluation.

**Multi-turn context length growth.**
- Long conversations grow KV cache linearly per turn.
- Summarization-based context compression for very long histories.
- Limit context to last N turns + system prompt.

**Cold starts.**
- A 70B model loading on a fresh replica takes minutes from S3.
- Mitigation: minimum warm replicas, weights on FSx, predictive scaling ahead of peak.

**Safety / moderation.**
- Input moderation: classifier on the user prompt.
- Output moderation: streaming-aware classifier on generated tokens; can interrupt mid-stream if necessary.
- Jailbreak detection.

### 7.8 Monitoring

- **System:** TTFT, TPOT (time per output token), tokens/sec throughput, GPU utilization, KV cache utilization per replica.
- **Cost:** average tokens generated per conversation, cost per active user per day.
- **Quality:** refusal rate, response length distribution, LLM-judge sampled scores, user feedback rate.
- **Safety:** flagged response rate, jailbreak attempt rate.
- **Fairness:** quality metrics by language and user cohort.

### 7.9 Alternatives considered

- **Hosted API (Bedrock, OpenAI):** simpler, but cost at this scale and customization needs push toward self-hosting.
- **FP16 weights:** higher quality but 2× the replica count.
- **Smaller model (7-13B):** cheaper but worse quality; valid if quality is sufficient.
- **Single endpoint, no continuous batching:** untenable at 10K concurrent.

---

## 8. Problem D — Daily batch recommendations

### 8.1 Stated problem

> Generate top-50 personalized item recommendations for 500M users every night. Results must land in the online store before the next day's serving window begins.

### 8.2 Clarifying assumptions

- **Items**: large catalog (millions to tens of millions).
- **Compute window**: 6-12 hours overnight.
- **Output**: written to an online store (DynamoDB) keyed by user_id.
- **Reads at serving time**: a single DDB lookup per request — already covered.
- **Quality bar**: matches existing recommendations, possibly via incremental model improvement.

### 8.3 High-level architecture

```
Trigger (EventBridge cron at 02:00 UTC)
   │
   ▼
SageMaker Pipelines / Step Functions

   Step 1: Stage features
     Materialize user features and item features from
     SageMaker Feature Store offline → S3 partition

   Step 2: Generate candidates per user (parallel, sharded)
     EMR/Spark or SageMaker Processing
     Shard users by hash; each shard processed by N workers.
     For each user: retrieve top-K candidates (vector ANN).
     Output: (user_id → top-1000 candidates) Parquet on S3.

   Step 3: Rank candidates per user (parallel)
     GPU-backed jobs scoring user × candidate pairs.
     Output: (user_id → top-50 with scores) Parquet on S3.

   Step 4: Post-process (dedup, diversity, business rules)
     Spark job → final user → top-50 with metadata.

   Step 5: Write to online store
     Bulk write to a "staging" DDB table.

   Step 6: Atomic swap
     Update routing config so reads now go to staging table.
     Old "current" table becomes "staging" for next run.

   Step 7: Validate + alert
     Sample reads, validate format and freshness.
     Alert if not done by SLA.
```

### 8.4 Parallelization strategy

500M users / per-worker capacity of (say) 100K users/hour means ~5K worker-hours needed. With 1000 workers running in parallel, 5 hours wall-clock. Add headroom for the long tail (shards with whales or new users), 6-8 hours total.

**Shard strategy:**
- Hash users into N=1000 shards.
- Each shard processed by one Spark task / SageMaker job.
- Heavy users / new users may need special handling (different shard size).

### 8.5 The atomic-swap pattern

**Why staging + swap, not in-place update?**
- In-place writes during the swap window mean inconsistent state (some users have today's recs, others yesterday's).
- Partial failure leaves the table corrupted.
- Atomic swap (via a pointer config) gives clean cutover.

**Implementation:**
- Two DDB tables: `recs_a` and `recs_b`.
- A small config / parameter store entry says which is "current."
- New job always writes to the non-current one.
- After validation, flip the pointer.
- Old "current" becomes the next write target.

This is a standard pattern (blue/green for data, not just services).

### 8.6 Bottleneck

**Almost always the long tail of slow shards (skew).**

Some users have hundreds of thousands of historical interactions (whales), some have 5 (cold-start). Naive sharding gives one task that takes 4× longer than the average, blocking job completion.

**Mitigations:**
- Skew-aware sharding: detect heavy users, give them their own shards.
- Backup tasks: spin up duplicate workers for the slowest shards, take whichever finishes first.
- Time-bounded execution: kill any shard taking > X hours, retry with smaller subdivision.

### 8.7 Hard parts

**Cold-start users.**
- Users with no history get a default recommendation (popular items per locale).
- Handled outside the main pipeline; merged in at write time.

**Pipeline failure mid-run.**
- Per-shard idempotency: a failed shard rerun produces the same output.
- Checkpoint partial state to S3 so we don't redo expensive work.
- If too many shards fail, abort job; keep yesterday's recommendations live (don't break the user experience).

**Cost optimization.**
- Spot instances for the bulk compute (per-shard work is restart-able).
- Use ARM (Graviton) for CPU steps where supported.
- Reserved capacity for predictable nightly load.

**Combining batch with real-time.**
- Pure batch can't react to "user just opened this category, recommend similar."
- Hybrid: batch produces a base layer; serving combines with real-time signals.
- Could blend with a streaming pipeline for hot users.

**Online store write throughput.**
- 500M users / 6-hour write window = ~23K writes/sec sustained, with peaks.
- DDB on-demand handles this; provisioned needs scaling rules.
- BatchWriteItem in groups of 25, asynchronous.

### 8.8 Monitoring

- **Pipeline SLA:** end-to-end completion before serving window opens.
- **Per-stage runtime:** identify which stage degraded.
- **Shard skew:** max shard runtime / average shard runtime.
- **Output quality:** sample N user_ids and verify recommendations look reasonable.
- **Cost per run:** trend over time.
- **Online store freshness post-swap:** confirm reads return today's recs.

### 8.9 Alternatives considered

- **Real-time per-request recommendation:** higher latency, much higher cost at 500M users.
- **Incremental updates throughout the day:** more complex orchestration, higher cost; useful only for very hot users.
- **Single huge job, no sharding:** can't scale; one slow worker stalls everything.

The batch precompute pattern is the canonical answer for "many users, precomputed per-user output."

---

## 9. Problem E — Continuous training pipeline with delayed labels

### 9.1 Stated problem

> Design a continuous training pipeline. New labeled data arrives hourly. The model must be retrained daily with automated evaluation and safe rollout. Labels for fresh predictions take 30 days to mature.

### 9.2 Clarifying assumptions

- **Existing production model** to compare against.
- **Daily retraining cadence** (already given).
- **Sufficient compute** for both training and evaluation — not the bottleneck.
- **Labels have known delay** of 30 days; the system must handle this gracefully.
- **Engineering team is small** — automate everything; humans only intervene at policy gates.

### 9.3 High-level architecture

```
Inference endpoint (production)
   │ Every prediction logged: (timestamp, model version, features, prediction)
   ▼
S3 (prediction logs, Iceberg table)

Labels (chargebacks, conversions, etc.) → S3 (Iceberg table)

Daily join pipeline (Step Functions, runs at 02:00):
   Join predictions from day D-30 with labels arriving now.
   Compute D-30 accuracy by model version.
   Store in evaluation history table.

Retraining trigger pipeline (Step Functions, runs at 03:00):
   Triggered by: schedule (always), drift signal (sometimes), accuracy drop (rarely)
       │
       ▼
   Step 1: Snapshot training data (Iceberg snapshot)
       │
       ▼
   Step 2: Feature engineering (Spark / Glue)
       │
       ▼
   Step 3: Train candidate model (SageMaker Training Job)
       Warm-started from current production weights to reduce wall-clock
       │
       ▼
   Step 4: Offline evaluation
       Candidate vs production on the labels that have already arrived.
       Slice-level: per-cohort metrics.
       Gate: candidate must match or exceed production on each tracked slice.
       │   no  →  alert, halt, retain current production
       │  yes  →  proceed
       ▼
   Step 5: Register candidate in Model Registry → state: staging
       │
       ▼
   Step 6: Deploy to staging endpoint, enable shadow traffic
       │
       ▼
   Step 7: Shadow evaluation (4-24 hours)
       Mirror live traffic to candidate. Compare:
         - Prediction distribution vs production
         - Business KPIs that arrive faster than full labels (CTR, conversion)
       Gate: no significant regression.
       │
       ▼
   Step 8: Promote to approved → canary rollout
       1% → 5% → 25% → 100% over 4-12 hours
       Auto-rollback on regressions (latency, error rate, KPI deltas)
       │
       ▼
   Step 9: Final mark as production; previous version → deprecated (kept warm 7 days)
       │
       ▼
   Step 10: Long-term tracking
       30 days later, when labels for promoted-period traffic arrive,
       evaluate true accuracy. Alert if regression vs prediction.
```

### 9.4 The label delay is the central design problem

You cannot wait 30 days to know whether the new model is good. You must rely on **proxies during the gate** while still validating with real accuracy once labels arrive.

Proxies during deployment (real-time):
- **Prediction distribution drift** vs production model on shadow traffic.
- **Business KPIs that arrive faster** than full labels (clicks, conversions, intermediate engagement).
- **Shadow comparison** of predictions on the same inputs.

Eventual ground truth (30 days later):
- Compute true accuracy on the cohort of predictions made during this model's tenure.
- If regression, this is detected later — must be capable of rolling back even after weeks of production use.

### 9.5 The most underrated risk: selection bias

If the model influences which transactions get approved / which content gets shown / which loans get issued, the labels you observe are biased toward the model's selections.

**Mitigation: holdout population.**
- Reserve a small fraction (1-5%) of traffic where the model's "filtering" decision is overridden.
- These users / transactions provide unbiased ground truth on the full distribution.
- Without this, every successive model trains on data its predecessor selected, compounding bias.

### 9.6 Hard parts

**Drift-based vs schedule-based retraining tradeoff.**
- Schedule: predictable cost, possibly wasteful or too slow.
- Drift-based: reactive, can be noisy.
- Hybrid: schedule as baseline; drift triggers pull retraining forward.

**Cold model risk.**
- The new model might be subtly broken (data shift, code bug). Without immediate feedback, you might deploy a bad model and not know for 30 days.
- Mitigations:
  - Strict gates on offline + shadow eval.
  - Slow canary ramp.
  - Multiple intermediate checkpoints during ramp where a regression on a proxy halts the rollout.
  - Maintain a curated golden test set with known labels for sanity checks (independent of the production label stream).

**Feedback loops.**
- Hard to detect from inside the system; usually surfaces when a slice degrades or a long-term metric trends bad.
- Mitigation: small randomization / exploration in production; periodic counterfactual analysis.

**Warm-start vs from-scratch.**
- Warm-start: faster; risk of accumulated drift over many warm-starts.
- From-scratch: cleaner; expensive.
- Common: weekly warm-starts, monthly from-scratch.

**Reproducibility.**
- A candidate must be reproducible — same code + same data snapshot + same hyperparams + container = same model (within tolerance).
- Required for debugging months later when the model misbehaves.

### 9.7 Monitoring (across the pipeline)

- **Pipeline SLA:** training and deployment must complete by a fixed time.
- **Gate decisions:** track promotions and blocks; if too many blocks, investigate.
- **Deployment health:** canary metrics tracked actively.
- **Long-term accuracy tracking:** the 30-day-delayed evaluation pipeline.
- **Model freshness:** alarm if the production model is older than N days (something failed silently).

### 9.8 Alternatives considered

- **Manual retraining only:** doesn't scale; ML team becomes a bottleneck.
- **Daily fully automated promotion with no gates:** risky; one bad model reaches production.
- **No canary ramp, just flip the switch:** higher risk of user-visible regressions.
- **Wait for labels before deploying anything:** the model becomes obsolete; the world has moved on.

The full continuous-training + gated-deployment pattern is the answer; the only variable is how aggressive the gates are.

---

## 10. Cross-cutting tradeoffs to know

A few tradeoffs that come up across all five problems. Be able to discuss any of these in an interview.

### 10.1 Build vs buy
- **Build:** custom infrastructure, more cost-effective at scale, more engineering investment.
- **Buy:** vendor (SageMaker, Vertex AI, Bedrock), faster to ship, harder to customize.
- **Decision factors:** team size, scale, customization needs, switching cost.

### 10.2 Batch vs streaming for features
- **Batch:** cheap, simple, easy to backfill; staleness measured in hours.
- **Streaming:** complex, more expensive; staleness in seconds.
- **Decision driver:** how stale can the feature be before it hurts the model?

### 10.3 Real-time vs precomputed predictions
- **Real-time:** fresh per request, expensive at scale.
- **Precomputed:** cheap per read, but stale and only for known users.
- **Hybrid:** precompute the base, blend with real-time signals.

### 10.4 Single big model vs many small models
- **Single big:** simpler ops, often higher quality, expensive.
- **Many small (per cohort / per language / per use case):** can outperform on each cohort, complex ops, multi-model serving.
- **Adapter pattern (LoRA):** the modern middle ground.

### 10.5 Tight integration vs loose coupling
- **Tight (SageMaker end-to-end):** less wiring, lock-in.
- **Loose (Kubernetes + open source):** more flexibility, more ops.
- **Decision driver:** team preference, vendor strategy, future portability needs.

### 10.6 Cost vs latency
- Lower latency means smaller batches → less GPU utilization → higher cost per request.
- Use the lowest acceptable latency to maximize batch efficiency.
- Defining "acceptable" requires talking to product, not just engineering.

---

## 11. Common interview pitfalls

Watch for these — they're the difference between strong and weak system design responses.

### 11.1 Jumping to the solution
"We'd use a Triton + vLLM + DDB stack" before asking what the problem is. Stop. Clarify first.

### 11.2 Vague scale
"It would need to scale" — to what? 10 QPS or 1M QPS? Make assumptions explicit.

### 11.3 No bottleneck identified
Don't just describe components. Say "the bottleneck is X, and here's why."

### 11.4 Ignoring the unhappy path
The happy path is 30% of the design. Errors, failures, drift, retries — discuss these.

### 11.5 Skipping monitoring and rollout
Production systems aren't done when they work. Monitoring + safe rollout are part of the design, not afterthoughts.

### 11.6 Buzzword soup
"We'd use Kafka and Flink and Iceberg and DDB and EKS and..." — but never explain why. Each component needs a reason.

### 11.7 No alternatives
Show you considered other approaches and rejected them. This is the highest signal that you've thought rigorously about the problem.

### 11.8 Forgetting cost
For most ML systems, cost is a real constraint, not a footnote. Mention it where it matters (LLM serving, large-scale training, big DDB tables).

### 11.9 Over-engineering
Don't add Kubernetes, multi-region replication, and a model registry to a problem that needs none of them. Match complexity to requirements.

### 11.10 Hand-waving on hard parts
"We'd handle drift." How? "We'd handle cold starts." How specifically? Specifics show depth.

---

## 12. Capacity-estimation cheat sheet

For interviews where you need to estimate quickly:

| Quantity | Order of magnitude |
|----------|-------------------|
| 1 H100 peak compute | ~10^15 FLOPs/sec (1 PFLOPs) FP16 |
| 1 H100 HBM | 80 GB |
| 1 H100 HBM bandwidth | ~3 TB/s |
| 1 H100 cost | ~$5-10/hour on-demand |
| DynamoDB single read | ~5 ms p99 |
| Redis read | ~1 ms p99 |
| S3 first byte | ~100 ms |
| LLM 70B FP16 weights | 140 GB |
| LLM 70B INT4 weights | ~35 GB |
| KV cache per token (70B FP16) | ~330 KB |
| Inter-node EFA bandwidth | ~50 GB/s |
| NVLink intra-node bandwidth | ~600-900 GB/s |
| A second has | 1000 ms = 10^9 ns |
| A day has | ~10^5 seconds |
| A year has | ~3 × 10^7 seconds |

Common conversions:
- 100K QPS × 86400 sec/day ≈ 9B requests/day.
- 1 PB / 1 GB-per-sec = ~12 days of continuous reading.

---

## 13. End-of-day practice plan

If you have 90 minutes for this block:

- **0-15 min:** read sections 1-3, internalize the framework and capacity-estimation rules.
- **15-45 min:** pick one of problems A-E and design it on paper from scratch, *without* looking at the worked solution. Time yourself for 30 min.
- **45-50 min:** compare your design to the worked solution. Note what you missed.
- **50-80 min:** pick a second problem. Same drill.
- **80-90 min:** review what you missed both times; identify your weakest area (often: clarifying requirements, identifying bottleneck, or covering failure modes); resolve to drill that next time.

If you have more time, do all five. The patterns become reflexive after the third or fourth.

---

## 14. The interview-ready posture

When the interviewer says "design X":

1. **Pause.** Don't dive in.
2. **Restate the problem in your own words.** Confirm understanding.
3. **Ask 2-4 clarifying questions.** Scale, latency, freshness, constraints.
4. **State your assumptions.** "I'm going to assume X, Y, Z. Let me know if I should think differently."
5. **Sketch the high-level architecture.** Boxes and arrows.
6. **Walk through the request path.** Narrate.
7. **Identify the bottleneck.** Explicitly.
8. **Discuss the 3-4 hard parts.** Specifics.
9. **Cover failure modes and monitoring.** Don't skip.
10. **Discuss alternatives.** 2-3 you considered.
11. **Summarize.** "So the design is: [pattern], optimized for [constraint], with [hard parts] handled by [specific mitigations]. The main risks are [risks], mitigated by [strategies]."

That structure works for every ML system design question. Practice it until it's reflex.

---

## 15. Recap — the spine of Block 7

- **System design has a repeatable structure.** Use it. Don't reinvent for each question.
- **Clarify before designing.** Half the signal is in the questions you ask.
- **Capacity estimation is non-optional.** Memorize the orders of magnitude.
- **Identify the bottleneck explicitly.** It's usually the model, the I/O, or the long tail.
- **Cover the hard parts.** Drift, cold starts, fairness, multi-tenancy, label delay.
- **Monitoring and safe rollout are part of the design.** Not afterthoughts.
- **Name alternatives.** Show you reasoned, not just defaulted.
- **The five canonical problems** (feed ranking, fraud detection, LLM chatbot, batch recs, CT pipeline) cover ~80% of what you'll see. Master these and you have transfer to the rest.

---

**Back to:** [README](README.md) · [Cheat sheet](99_cheat_sheet.md)
