# Block 3 — Model Registry, Artifacts & Lineage (60–90 min)

> **Goal:** Build a thorough understanding of what gets stored when we say "we have a trained model," why a registry is the right abstraction for managing it, and how lineage and reproducibility close the loop. This block ties data infrastructure (Block 1) to deployment (Block 4) — without it, neither can be trusted.

---

## Why this block matters

A model is the most valuable artifact your ML system produces — and the most easily mishandled. Three painful failure modes recur in real systems:

1. **"Which model is in production right now?"** The team can't answer, or worse, gives different answers depending on whom you ask.
2. **"This model is misbehaving — can you reproduce it?"** Nobody can rebuild it because the training data has moved, the code has changed, and the dependency versions weren't recorded.
3. **"We need to roll back to last week's model."** The artifact is gone, or it exists but no one knows how to deploy it, or it does deploy but doesn't actually serve correctly because some sidecar config has moved on.

A **model registry** is the infrastructure that makes these scenarios impossible — or at least makes them visible. It's the equivalent of source control for models, paired with a metadata system that captures the broader context the weights alone don't tell you.

---

## 1. What a model actually is — the artifact bundle

When a data scientist hands you "the model," they almost always mean "the weights." But a *deployable* model is a bundle of artifacts. If any piece of the bundle drifts between training and serving, you get the kind of "same model, different predictions" bug we covered as an interview question.

### The components of a model artifact

**1. The weights / parameters.**
The learned numeric values — typically a `.bin`, `.safetensors`, `.pt`, `.h5`, `.onnx`, or framework-specific file. Sizes range from kilobytes (a logistic regression's coefficients) to hundreds of gigabytes (a frontier LLM's weights).

Format choices and what they imply:
- **safetensors** — modern, safe, fast, no arbitrary code execution. The right default for new projects.
- **PyTorch `.pt` / pickle** — flexible but can execute arbitrary code on load. Risky for untrusted weights.
- **ONNX** — open, portable across frameworks. Good for handoff to optimized runtimes (TensorRT, ONNX Runtime).
- **TensorFlow SavedModel** — bundles weights, graph, signatures together. TF-ecosystem default.
- **GGUF** — quantized format popular in the LLM-on-CPU world (llama.cpp).

**2. The architecture / graph definition.**
The code or config that describes the layers, shapes, activations, etc. Weights are meaningless without the graph that consumes them.

In PyTorch, this is your `nn.Module` subclass — code that must be importable at load time. In TF SavedModel and ONNX, the graph is embedded in the artifact. This difference matters: a SavedModel can be loaded without the original code; a PyTorch checkpoint usually cannot.

**3. The tokenizer / preprocessor.**
For NLP, this is the tokenizer (BPE merges, vocab file). For vision, it's the resize/crop/normalization spec. For tabular, it's the encoders, scalers, and imputers fit on training data.

This piece is the #1 source of training/serving skew. If you train with tokenizer A and serve with tokenizer A', the model gets different token IDs and predictions degrade silently. The preprocessor **must** travel with the weights as part of the artifact.

**4. The inference signature.**
A formal contract: what inputs does the model expect (names, shapes, dtypes), what does it return? Examples:
- ONNX: input/output names + dtypes baked into the graph.
- TF SavedModel: signatures defined via `tf.function`.
- HuggingFace: a `config.json` + standard tokenizer interface.
- SageMaker: `inference.py` exposing `input_fn`, `predict_fn`, `output_fn`.

The signature is what serving infrastructure calls against. Drift here is a contract break.

**5. Inference configuration / hyperparameters.**
Generation parameters (temperature, top_p, beam size for LLMs), classification thresholds, prediction post-processing rules. These shape model behavior at serving time and must be versioned with the model.

**6. The container image.**
The runtime — Python version, framework version, CUDA version, system libraries — that loads and serves the weights. Two services running "the same model" with different containers can produce different predictions due to framework numerical changes, kernel selection, or quantization differences.

**7. The model card and documentation.**
Intended use, known limitations, fairness/bias notes, training data summary, evaluation results, contact owner. Increasingly required by governance frameworks (NIST AI RMF, EU AI Act, internal AI review boards).

### Putting it together

A deployable bundle looks roughly like:

```
my_model_v3/
├── model.safetensors          # the weights
├── config.json                # architecture config
├── tokenizer.json             # tokenizer
├── tokenizer_config.json
├── inference.py               # serving entry point
├── requirements.txt           # Python deps (pinned)
├── Dockerfile                 # or reference to a container in ECR
├── inference_config.yaml      # temperature, thresholds, etc.
├── model_card.md              # human-readable docs
└── metadata.json              # links to training run, dataset version, owner
```

In SageMaker the bundle is usually a `model.tar.gz` in S3 plus a Model Package entry. In MLflow it's the `MLmodel` directory. The packaging detail varies; the conceptual bundle is the same.

### Why bundling matters

If you only ship the weights, you've passed half a contract. The receiver must reconstruct the tokenizer, preprocessor, and inference logic from memory — which is exactly when skew creeps in. **The artifact bundle's job is to make it impossible to deploy the model without all the pieces it needs.**

---

## 2. The model registry — what it is and what it gives you

A **model registry** is a versioned, metadata-rich store of model artifacts. The most useful analogy is Git for models, though the workflow has its own shape.

### What it stores per model version

For each registered model:

- **Identity.** Model name + version (or numeric version + tag). E.g., `fraud_scorer:v17` or `fraud_scorer:production`.
- **The artifact bundle** (or a pointer to it in S3).
- **Lineage references** — pointers to:
  - The training run that produced it.
  - The dataset version(s) used.
  - The code commit hash.
  - The container image digest used for training.
  - The hyperparameters used.
- **Offline evaluation metrics** — accuracy, AUC, F1, loss, fairness metrics, on which test set.
- **Approval / lifecycle state** — `draft`, `staging`, `approved`, `production`, `deprecated`, `archived`.
- **Owner and team** — who is responsible.
- **Tags and labels** — searchable metadata (`use_case=fraud`, `customer_segment=B2B`, `framework=pytorch`).
- **Deployment history** — when this version was promoted, by whom, where it's currently serving.
- **Model card** — the structured human-readable governance document.

### What it gives you

**A. Auditability.** "Which model handled request X on day Y?" If you log model version with every prediction (which you should), this question is one query away. Without a registry, you're trying to piece it together from container tags, deployment logs, and team memory.

**B. Promotion workflows.** Models progress through lifecycle states with gates. A typical flow:
- `draft` (just registered, not yet evaluated)
- → `staging` (passed offline eval, deployed to a non-prod endpoint for shadow testing)
- → `approved` (passed online eval, ready for production)
- → `production` (actually serving traffic)
- → `deprecated` (replaced, but kept for rollback)
- → `archived` (cold storage)

The registry enforces these transitions — `production` requires `approved`, promotion requires sign-off, etc.

**C. Instant rollback.** Yesterday's model version is still in the registry, tagged `previous-production`. You point serving back at it, traffic shifts, you're rolled back in seconds. Without this, rollback means re-running training or hunting through S3.

**D. Discoverability.** Other teams can search the registry — "what fraud-related models exist?" — and find yours with documentation, sample inputs, and contact info. This is how a registry compounds value as the org grows.

**E. Governance and compliance.** Regulated industries (finance, healthcare, anything in EU) increasingly require model inventories, bias evaluations, model cards, and approval trails. A registry is the natural place for all of this to live.

**F. Cross-account / cross-environment sharing.** A model trained in a dev account can be promoted to a prod account through registry cross-account sharing without copying artifacts. The registry is the trust boundary.

### What a registry is *not*

- **Not just an S3 bucket of weights.** S3 has no notion of lifecycle state, evaluation metrics, lineage, or approvals. You'd end up reinventing the registry on top of S3 anyway.
- **Not a feature store** (Block 1) — that's for input features.
- **Not an experiment tracker** (Block 5) — though they often interoperate. Experiment tracking captures *all* training runs (most of which are throwaways); the registry captures the small subset you intend to deploy.
- **Not a model artifact repository like Hugging Face Hub** in the sense of public discoverability — though internal registries serve a similar function within an org.

---

## 3. Lineage — the chain from data to deployment

**Lineage** is the directed graph that links every artifact in the ML lifecycle to its provenance. The canonical chain:

```
   raw events
       │
       ▼
   dataset version (immutable snapshot)
       │
       ▼
   training run (specific code commit + container + dataset + hyperparams)
       │
       ▼
   model version (in registry)
       │
       ▼
   deployed endpoint (with timestamp, traffic %, region)
```

Every link needs an **immutable identifier**. "Latest" is the enemy of lineage. The whole point is that you can revisit any past prediction and answer "where did this come from?"

### What lineage lets you answer

- **"This model is misbehaving — which dataset did it train on?"** Follow the link backward, inspect the dataset version, check whether anything was wrong with it.
- **"This dataset turned out to have a labeling bug — which models trained on it?"** Forward traversal: find all model versions whose dataset reference matches.
- **"Which production endpoints are serving models trained before our schema change?"** Multi-hop traversal — schema → datasets that included it → models trained on them → endpoints currently serving them.
- **"A regulator asked us to explain how this prediction was made."** Walk the chain: prediction → model version → training run → dataset → preprocessing → upstream data sources.

This is the kind of question that makes engineers love good infrastructure and hate the absence of it.

### How lineage gets captured

There are three patterns, and most platforms use a mix:

**1. Implicit / pipeline-captured.** The orchestrator (SageMaker Pipelines, Kubeflow, MLflow, Vertex AI Pipelines) knows which step produced which artifact and which step consumed it. It writes lineage records automatically. This is the cleanest path — *if* you use the orchestrator's primitives.

**2. Explicit / SDK-tagged.** The training code calls `register_model(parent_dataset=ds_id, parent_run=run_id, ...)`. Works but relies on developer discipline.

**3. Inferred / scanned.** A separate system parses pipeline logs and tags artifacts post-hoc. Brittle and incomplete.

The right strategy: **make the orchestrator capture lineage automatically as a byproduct of normal use**, so developers can't accidentally lose it.

### Dataset versioning

For lineage to mean anything, the dataset must be versioned. Options:

- **Iceberg/Delta snapshots** (lakehouse-native). Every commit to the table is a snapshot you can reference by ID. Training jobs read "snapshot xyz" instead of "the table."
- **S3 paths with date partitions + immutability.** `s3://data/training_sets/v=2026-06-11/` — never mutate, never overwrite.
- **LakeFS, DVC.** Git-like branching/tagging for data. Branching lets you experiment without disturbing production data.
- **Hashes.** Hash the dataset's content and refer to it by hash. Bit-exact but expensive to compute on large data.

The choice depends on data volume, edit frequency, and how tightly your platform is integrated. For ML, **Iceberg snapshots are the modern default** — they give cheap immutability with time travel built in.

### Code and dependency versioning

Equally important and equally easy to forget:

- **Code commit hash** of the training script.
- **Container image digest** (not tag — see §6 on mutable tags).
- **Pinned dependency lockfile** (`requirements.txt` with exact versions, or `poetry.lock`).
- **Hardware fingerprint** (GPU model, driver version, CUDA version) — relevant for numerical reproducibility.

A model whose lineage records "trained from commit abc123, container sha256:def456, dataset snapshot xyz" is reproducible. A model whose lineage records "trained from `main` branch, container `latest`, dataset `latest`" is not.

---

## 4. Reproducibility

Reproducibility means: given the same inputs (code + data + dependencies + config + seed), training produces a model functionally equivalent to the original.

"Functionally equivalent" is doing a lot of work in that sentence. Three tiers:

### Bit-exact reproducibility
The output weights match byte-for-byte. Required for legal/regulatory audits in some domains; impossible in others. Blockers:
- **GPU nondeterminism.** Many CUDA kernels (atomic adds in particular) produce non-deterministic results. Set `torch.use_deterministic_algorithms(True)` and `torch.backends.cudnn.deterministic = True`, accept the speed hit.
- **Multi-GPU collective ops.** Order of all-reduce can vary slightly.
- **Threading.** Different thread schedules → different floating-point order.
- **Mixed-precision rounding.** Slightly different summation order in FP16/BF16 paths.

True bit-exactness usually requires single-GPU, deterministic-mode, fixed seeds, and a willingness to pay 30%+ in throughput.

### Statistical reproducibility
The output model has the same metrics on the same test set, within tight bounds. This is what most teams actually want. Achievable with reasonable hygiene:
- Fixed random seeds.
- Pinned everything (deps, container, dataset).
- Same hardware class.

### Behavioral reproducibility
The output model produces the same predictions on a held-out evaluation set. Weaker than statistical but often sufficient — "I can't reproduce the exact weights, but I can show the new model behaves like the old one within acceptable tolerance."

### Why this matters

- **Debugging.** "I can't reproduce this bug because I can't rebuild the model" is the worst kind of stuck.
- **Compliance.** Auditors want to see that you *can* reproduce a model if asked.
- **Iteration.** "Let me retrain with one variable changed" is a normal workflow — it requires being able to reproduce the baseline.
- **Recovery.** Disaster scenario: registry corrupted, artifacts lost. You need to be able to rebuild from source.

The infrastructure investment is small (capture the lineage, pin the inputs) and the dividends are high.

---

## 5. The lifecycle states in detail

Promotion workflows are where the registry earns its operational keep. A typical state machine:

```
        ┌─────────┐
        │  draft  │  registered but not yet evaluated
        └────┬────┘
             │ offline eval passes
             ▼
        ┌─────────┐
        │ staging │  deployed to staging endpoint
        └────┬────┘
             │ shadow eval passes
             ▼
        ┌──────────┐
        │ approved │  ready for prod, not yet deployed
        └────┬─────┘
             │ canary rollout completes
             ▼
        ┌──────────────┐
        │  production  │  serving live traffic
        └──────┬───────┘
               │ replaced by newer version
               ▼
        ┌──────────────┐
        │  deprecated  │  not serving, kept for rollback
        └──────┬───────┘
               │ retention period elapses
               ▼
        ┌──────────┐
        │ archived │  cold storage; not directly deployable
        └──────────┘
```

### Gates between states

Each transition is a gate — a check the registry enforces.

- **draft → staging:** offline eval must beat baseline on a frozen holdout set by some minimum delta. Automated. If the candidate is worse, it doesn't promote.
- **staging → approved:** shadow test in production must show no regressions on logged business metrics over N hours. Often automated, sometimes requires a human sign-off.
- **approved → production:** canary rollout (1% → 5% → 25% → 100%) must complete without alerts firing on latency, error rate, or business metrics.
- **production → deprecated:** triggered automatically when a new version reaches `production`.
- **deprecated → archived:** after retention window (e.g., 90 days), to keep registry storage bounded.

### Who can promote?

Usually role-based:
- **Data scientists** can register `draft` and move to `staging`.
- **ML engineers / oncall** can approve `staging → approved`.
- **A specific approver group** (often platform team or governance) can move `approved → production`, sometimes requiring two signatures.

Audit trails — who promoted what, when, and why — are essential for regulated domains.

### Multi-environment registries

Larger orgs separate registries by environment:
- **Dev registry** — anything goes, used for experimentation.
- **Prod registry** — only models that have passed all gates appear here.

Promotion across environments often involves cross-account artifact copy and re-tagging.

---

## 6. The deeply underrated failure mode: mutable tags

This deserves its own section because it's the source of so many "same model, different behavior" incidents.

### The problem

When you reference a container as `myorg/inference:production` or a model as `fraud_scorer:latest`, you're using a **mutable tag**. The same string can point to different artifacts at different times. Today's `production` is not yesterday's `production`.

Failure modes this creates:
- **Service A pulled the image last week; Service B pulled it today.** Both think they're running `production` — they're not.
- **You roll back by re-tagging.** Now nobody knows what `production` previously meant; the old artifact may still be in S3 but with no record of what it was tagged as when.
- **An incident requires you to deploy "exactly what was running last Tuesday."** With mutable tags, you have to guess.
- **A registry update mid-deployment** — half your replicas pull the new artifact, half pull the old, both call it `production`.

### The fix: immutable digests

Reference artifacts by **content hash** (digest), not tag:
- Container: `myorg/inference@sha256:def456...`
- Model: `fraud_scorer@v17` where v17 is immutable forever (cannot be re-released)
- Dataset: `dataset@snapshot:xyz`

Tags can still exist as *pointers* (`production` points to digest `abc`), but production deployments resolve the pointer once and pin to the digest for the deployment's lifetime.

### How registries enforce this

Good registries (SageMaker Model Registry, MLflow with proper config, internal registries at most large tech companies) treat versions as immutable by design — you can't republish `v17` with different content. Tags like `production` are pointers that change, but they always point to an immutable version.

Where registries don't enforce this, you have to enforce it yourself — usually by recording the resolved digest in your deployment manifest and re-deploying *that* on rollback, not by re-resolving the tag.

---

## 7. Model cards and governance

A **model card** is a structured document that travels with the model and describes:

- **Intended use** — what was this model designed for? What use cases are out of scope?
- **Training data** — sources, time period, known biases, exclusions.
- **Evaluation** — metrics, test sets, fairness analysis across cohorts.
- **Known limitations** — failure modes, edge cases, drift sensitivity.
- **Performance characteristics** — latency, throughput, resource needs.
- **Ethical considerations** — fairness, privacy, dual-use concerns.
- **Owner and contact** — who do you call when this breaks?

The concept comes from a 2018 paper ("Model Cards for Model Reporting") and has been adopted by Hugging Face, Google, AWS, Microsoft, and most major MLOps platforms.

### Why this matters now

Three converging pressures have made model cards mandatory in many contexts:

- **EU AI Act** classifies systems by risk; high-risk systems require documented model characteristics.
- **NIST AI Risk Management Framework** prescribes model documentation as a core control.
- **Internal AI governance review boards** at large companies (Meta, Google, etc.) increasingly require structured model documentation before a model can be deployed.

A model registry that doesn't have a slot for the model card is an inadequate registry for production use in 2026.

### What's hard about model cards

Writing them well requires:
- Honest evaluation across demographic subgroups (not just aggregate metrics).
- Documenting things the model *can't* do.
- Naming the dataset's biases.

These conflict with the natural pressure to present your model favorably. Treat model cards as a peer-reviewed artifact, not a marketing doc.

---

## 8. Cross-cutting concerns

### Storage backends

Where do artifacts actually live? A few patterns:

- **Object storage (S3, GCS).** Universal default. Cheap, durable, fits multi-GB artifacts.
- **Container registry (ECR, GCR, Docker Hub).** When the model is shipped inside a container.
- **Specialized model storage.** Some registries (DVC, certain enterprise products) offer content-addressable storage with deduplication.
- **Local disk / FSx for fast access.** For huge LLMs, you want weights on local NVMe or a parallel filesystem near the serving GPUs, not pulled from S3 on every cold start.

A common pattern: **registry holds metadata + S3 URI; serving infra pulls weights from S3 to local SSD on warm-up.**

### Access control

Registries are sensitive — they hold IP (proprietary model weights), potentially personal data (memorized training data), and the keys to production behavior. RBAC matters:
- Who can register? Who can read? Who can promote? Who can delete?
- Audit logs of every action.
- Separation between dev and prod registries.
- KMS encryption at rest.

### Cost

Model storage can be surprisingly expensive:
- Frontier LLM weights: 100s of GB per version × multiple versions × multiple regions.
- Multi-region replication for fast load times.
- Long retention for rollback and compliance.

Strategies: aggressively archive old versions to cheaper storage (S3 Glacier), prune intermediate training checkpoints, use compression (safetensors with zstd) where supported.

### Multi-region deployment

If you serve in multiple AWS regions, model artifacts need to be available in each. Two patterns:
- **Pull on demand from a central region** — simple but adds cold-start latency on first request.
- **Replicate to each serving region** — faster cold starts, more storage cost. Usually preferred for big models.

---

## 9. The AWS reference stack

| Need | AWS service |
|------|-------------|
| Model registry | **SageMaker Model Registry** — model packages, versioning, approval states, cross-account sharing |
| Container registry | **ECR** — inference container images, immutable digests, vulnerability scanning |
| Artifact storage | **S3** (with versioning enabled) — weights, tokenizers, configs as tarballs |
| Fast-load storage | **FSx for Lustre** — for huge models near GPU instances |
| Model documentation | **SageMaker Model Cards** — structured governance metadata |
| Lineage tracking | **SageMaker Lineage** — automatic capture from SageMaker Pipelines |
| Bias / explainability | **SageMaker Clarify** — generates bias and explainability reports tied to the registry |
| Cross-account sharing | **SageMaker Model Registry + AWS RAM** — promote dev → prod across account boundaries |
| CI/CD integration | **CodePipeline + EventBridge** — trigger downstream deployment on `model-package approved` events |

In a typical AWS-native MLOps stack:

```
SageMaker Pipelines                    SageMaker Model Registry
   │   (training step)                    ▲
   │                                      │ register_model_step
   ▼                                      │
training job (in container from ECR)──────┤
   │                                      │
   ▼                                      │
artifact → S3 (versioned)                 │
   │                                      │
   ▼                                      │
   evaluation step ──────────────────────▶│ attach metrics
                                          │
                                          │
EventBridge ◀───── ApprovalStatus changed │
   │
   ▼
CodePipeline ──▶ deploy to SageMaker Endpoint
                 (canary rollout)
```

This isn't the only stack — MLflow on EC2/EKS, Kubeflow, Vertex AI on GCP, Databricks all have analogous structures — but it's the AWS-native default and worth knowing concretely.

---

## 10. Common interview questions

### Easier
1. What goes in a "model artifact"? Why is it more than the weights?
2. Why use a model registry instead of just S3?
3. What's a model card and what's in it?
4. How would you implement "promote to prod requires manager approval"?

### Medium
5. A model is misbehaving in prod. Walk me through how you trace it back to the training data.
6. Two services are using the same model but getting different predictions for the same input. Where do you look? *(See the dedicated answer in your notes.)*
7. What's the difference between a registry and an experiment tracker?
8. How would you handle rollback if the production model crashes?
9. Walk me through the lifecycle of a model version from training to production to deprecation.

### Harder
10. Your organization is acquiring another company. How do you merge their model registry with yours?
11. A regulator asks you to prove that a specific past prediction was made by a specific model. Can you? How?
12. You want to retrain a model from a year ago to test a hypothesis. What would have to be true for that to work?
13. How do you version a model whose definition includes a prompt template (LLM)?
14. Design the model registry for a company serving 10,000 small models (e.g., personalized models per customer). How does it differ from the registry for one giant model?

---

## 11. Exercises

### Exercise A (10 min) — Inventory your bundle
Pick a model you (or your team) has shipped. List every component that has to travel with it for it to actually serve correctly. Are any pieces *not* captured in source control or in the registry? Where do they live? Could you reproduce a deployment if all your engineers left tomorrow?

### Exercise B (10 min) — Lineage trace
Pick a hypothetical production model version. Sketch the full lineage graph backward to raw data and forward to the deployed endpoint. Annotate every link with the kind of identifier needed (commit hash, snapshot ID, image digest, etc.). Note any link that, in your real systems today, you couldn't actually retrieve.

### Exercise C (10 min) — Design a promotion gate
Design the gate between `staging` and `approved` for a fraud-scoring model. Specify:
- What metrics must improve over the current production model? By how much?
- What metrics must *not* degrade?
- Across what cohorts must improvements hold?
- What's the minimum sample size?
- Who has to sign off?
- What happens if the gate fails — does the candidate go back to `draft`, or is it kept in `staging` for iteration?

---

## 12. Recap — the spine of Block 3

- A **model artifact** is a bundle (weights + architecture + preprocessor + signature + config + container + docs), not just weights. The bundle must travel as a unit.
- A **model registry** is versioned, metadata-rich storage of those bundles, with lifecycle states (`draft → staging → production → deprecated → archived`) and gated transitions.
- **Lineage** links every model to its training run, dataset version, code commit, and container digest. Without it, debugging and reproducibility are guesswork.
- **Reproducibility** comes in tiers (bit-exact, statistical, behavioral). Most teams target statistical reproducibility by pinning all inputs.
- **Mutable tags** (`production`, `latest`) are convenient but dangerous; production deployments should resolve to immutable digests.
- **Model cards** are no longer optional in regulated or large-org contexts — they're how governance is operationalized.
- The combination of registry + lineage + immutability + governance is what lets a team confidently answer: *"Which model is in production? How did it get there? How do I roll back? How do I rebuild it?"*

---

**Next:** [Block 4 — Inference & Serving Infrastructure](04_inference_serving.md)
