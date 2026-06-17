# Cheat Sheet

Quick-reference page. Skim before an interview.

---

## Acronyms

| Acronym  | Expansion                                          |
|----------|----------------------------------------------------|
| DP       | Data Parallelism                                   |
| TP       | Tensor (model) Parallelism                         |
| PP       | Pipeline Parallelism                               |
| FSDP     | Fully Sharded Data Parallel (PyTorch)              |
| ZeRO     | Zero Redundancy Optimizer (DeepSpeed)              |
| NCCL     | NVIDIA Collective Comms Library                    |
| EFA      | Elastic Fabric Adapter (AWS high-BW networking)    |
| HPO      | Hyperparameter Optimization                        |
| CI/CD/CT | Continuous Integration / Deployment / Training    |
| KV cache | Key-Value cache in attention (LLM serving)         |
| ANN      | Approximate Nearest Neighbor                       |
| p99      | 99th percentile latency                            |
| QPS      | Queries Per Second                                 |
| SLO      | Service Level Objective                            |
| MME      | Multi-Model Endpoint (SageMaker)                   |
| BYOC     | Bring Your Own Container                           |
| BF16     | Brain Float 16 — wider exponent range than FP16    |
| FP8      | 8-bit float (Hopper+ GPUs)                         |
| PSI      | Population Stability Index (drift metric)          |
| MWAA     | Managed Workflows for Apache Airflow               |
| ECR      | Elastic Container Registry                         |

---

## Numbers to know roughly

### GPU memory
- A100: 40 GB or 80 GB HBM
- H100: 80 GB HBM
- H200: 141 GB HBM
- B100/B200: 192 GB+ (Blackwell)

### Bandwidth (mental ranking)
- HBM (on-chip): ~2–3 TB/s
- NVLink/NVSwitch (intra-node): 600–900 GB/s
- EFA / InfiniBand (inter-node): ~400 Gbps = ~50 GB/s
- 100 GbE: 12.5 GB/s
- S3 (single connection): tens of MB/s; massively parallel: many GB/s

### Datastores
- DynamoDB: single-digit ms reads at any scale.
- ElastiCache (Redis): sub-millisecond.
- S3: ~hundreds of ms for first byte; high parallelism for throughput.

### Memory math for training (Adam, mixed precision)
For a model with `N` parameters in FP16:
- Weights (FP16): `2N` bytes
- Gradients (FP16): `2N` bytes
- Adam state (FP32 m + v + master weights): `~12N` bytes
- **Total (no activations): ~16N bytes**

So a 7B model needs ~112 GB just for state. Activations add tens of GB more depending on batch size and seq length.

### LLM inference memory
KV cache size per token ≈ `2 × n_layers × n_heads × head_dim × dtype_bytes`.
At long contexts and large batches, KV cache often dominates GPU memory.

---

## "Always have a story for" — things interviewers love to ask about

| Topic                                         | The short story                                                                  |
|-----------------------------------------------|----------------------------------------------------------------------------------|
| **Training/serving skew**                     | One feature definition writes to both stores. Validate parity in CI.             |
| **Point-in-time correctness**                 | Use as-of joins in the feature store; never read "today's value" for an old label. |
| **Safe model rollout**                        | Shadow → canary → ramp → 100%. Keep prior version warm for rollback.             |
| **Drift detection with delayed labels**       | Use prediction drift + feature drift as proxies until labels arrive.             |
| **Online inference latency budget**           | Network 10–30 ms · features 5–20 ms · preprocess 1–10 ms · model 5–100 ms · post 1–5 ms. |
| **Distributed training: which parallelism?**  | DP for throughput; FSDP/ZeRO when model+state > GPU mem; TP for huge layers; PP for huge depth; 3D for LLMs at scale. |
| **Why feature stores?**                       | Solve training/serving skew + reuse. Two-store architecture (offline + online).  |
| **LLM serving levers**                        | Continuous batching, KV cache (PagedAttention), quantization, speculative decoding, TP. |
| **Cold-start mitigation**                     | Min warm replicas, weights on FSx/SSD, pre-warm on schedule.                     |
| **Model registry value**                      | Lineage, auditability, governed promotion, instant rollback.                     |

---

## Mental triage for "the system is slow / wrong" questions

When asked to debug a hypothetical issue, walk top-down:

1. **Is it system-level or model-level?** Check latency, error rate, CPU/GPU, queue depth first.
2. **Is it the model or the inputs?** Check feature freshness, schema, value distributions.
3. **Is it recent or always?** Tie to a recent deployment, data change, or upstream event.
4. **Is it everyone or a segment?** Slice by user cohort, geography, device, traffic source.
5. **Confirm the root cause before fixing.** "It got better when I redeployed" is not a root cause.

---

## Resources (skim later)

- AWS SageMaker docs — Training, Endpoints, Feature Store, Model Registry pages.
- *Designing Machine Learning Systems* by Chip Huyen — chapters 4, 5, 7, 8.
- DeepSpeed ZeRO paper — just the diagrams.
- vLLM paper on PagedAttention.
- Blog posts: Uber Michelangelo, Meta FBLearner, Netflix Metaflow — for big-picture architectures.
