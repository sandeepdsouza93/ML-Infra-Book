# Block 5 — Orchestration, Pipelines & MLOps (60–90 min)

> **Goal:** Build a thorough understanding of how the ML lifecycle gets automated end-to-end — how pipelines are structured, how CI/CD/CT works for ML, what experiment tracking and HPO buy you, and how you wire it all together into a system that ships models continuously and safely.

---

## Why this block matters

ML pipelines are where infrastructure decisions become operational reality. The same model trained the same way will succeed or fail in production based on:

- **Whether the pipeline is reproducible** — can you rebuild this model six months from now?
- **Whether retraining is automated** — when data shifts, does a fresh model ship in hours or weeks?
- **Whether deployments are safe** — can you ship without paging on-call?
- **Whether experiments are tracked** — can you tell whether last quarter's improvement was real?

A good MLOps stack is the difference between a team that ships a model once a year and a team that ships a new version every day. The mechanics matter — most of the failure modes in production ML are caused by missing pipeline discipline, not by the model itself.

This block ties together everything before it: data (Block 1) feeds pipelines, distributed training (Block 2) runs as a pipeline step, the model registry (Block 3) is the handoff between training and serving (Block 4). Orchestration is the connective tissue.

---

## 1. ML pipelines as DAGs

An **ML pipeline** is a directed acyclic graph of steps that turn raw inputs into deployable outputs.

### 1.1 The canonical shape

```
   ┌──────────┐
   │ ingest   │  Pull or wait for upstream data
   └────┬─────┘
        │
   ┌────▼─────┐
   │ validate │  Schema, distribution, freshness checks
   └────┬─────┘
        │
   ┌────▼─────┐
   │ process  │  Clean, join, derive features
   └────┬─────┘
        │
   ┌────▼─────┐
   │ split    │  Train / val / test (by time, not random)
   └────┬─────┘
        │
   ┌────▼─────┐
   │ train    │  The expensive step (Block 2)
   └────┬─────┘
        │
   ┌────▼─────┐
   │ evaluate │  Compare against baseline + slice-level metrics
   └────┬─────┘
        │
   ┌────▼─────┐
   │ register │  Push to model registry (Block 3)
   └────┬─────┘
        │
   ┌────▼─────┐
   │ deploy   │  Promote to staging → production (Block 4)
   └──────────┘
```

The exact shape varies, but every pipeline is some specialization of this. The discipline is the same.

### 1.2 Step contracts

Each step has a typed contract:

- **Inputs** — usually S3 URIs, table references, or registry IDs.
- **Outputs** — same kinds of references.
- **Image** — the container the step runs in (immutable digest, not tag).
- **Resources** — CPU, memory, GPU type and count.
- **Configuration** — hyperparameters, paths, flags.

The orchestrator tracks all of this. Re-running a step with the same inputs and config should produce the same outputs.

### 1.3 Required properties of a pipeline step

These properties separate professional pipelines from ad-hoc scripts:

- **Idempotency.** Re-running with the same inputs produces the same outputs and the same side effects. Critical because retries *will* happen.
- **Atomicity.** Either the step finishes successfully and produces all its outputs, or it produces nothing. No partial writes left behind to confuse the next run.
- **Determinism.** Same inputs → same outputs. Avoid `random.random()` without a seed, avoid `current_timestamp()` mid-computation, pin dependencies.
- **Isolation.** Steps run in their own container; environment differences are explicit, not implicit.
- **Observability.** Every step logs structured events, emits metrics, and writes its config and inputs to a known location.
- **Retryable.** If the step crashes due to transient infrastructure failure, the orchestrator can rerun it without manual intervention.

When you hear "pipeline hygiene," this is the list.

### 1.4 Common DAG patterns

Beyond the linear shape above, real pipelines have richer topologies:

**Fan-out / fan-in.** Train N models in parallel with different hyperparameters, then collect their results.

```
        ┌──▶ train(lr=1e-3) ──┐
process─┼──▶ train(lr=1e-4) ──┼─▶ pick_best ──▶ register
        └──▶ train(lr=1e-5) ──┘
```

**Conditional branches.** Train a candidate; deploy only if it beats baseline.

```
train ─▶ evaluate ─▶ choice ─▶ {beats baseline? deploy : alert}
```

**Map / parallel-shard.** Process N data partitions in parallel.

```
ingest ─▶ map(partition_0 ... partition_N) ─▶ join
```

**Sub-pipelines.** A step can be a whole pipeline itself. Lets you compose at multiple levels of abstraction.

---

## 2. How pipelines get triggered

The trigger determines the operational character of the pipeline.

### 2.1 Schedule

Cron or interval. "Retrain every Sunday at 02:00." The simplest model.

- **Pros:** predictable, easy to reason about, easy to test locally.
- **Cons:** wasted compute if data hasn't actually changed; stale models if the world moves faster than the schedule.

### 2.2 Event-driven

Pipeline triggers when something happens upstream. Examples:
- "New partition landed in `events.purchases` for yesterday → kick off feature compute."
- "Data drift alarm fired → retrain."
- "New labeled batch arrived → re-evaluate current model."
- "Code merged to `main` in the model repo → run CI + smoke training."

Implementation: **EventBridge** receives the event (S3 PutObject, CloudWatch alarm state change, custom event), routes to a Step Function or Lambda that kicks off the pipeline.

- **Pros:** efficient (only runs when needed), naturally reactive.
- **Cons:** harder to test, harder to reason about timing, requires upstream systems to emit events reliably.

### 2.3 Manual

Triggered by a human, usually via CLI, web UI, or a chat command. Used for:
- First-time pipeline runs (smoke test, debug).
- Backfills.
- Emergency retrains after an incident.
- Ad-hoc experiments.

Manual triggers should be **the same code path** as automated triggers — never have "the cron version" and "the manual version" diverge.

### 2.4 Hybrid (the common production pattern)

A pipeline is *both* scheduled (as a baseline) *and* event-driven (for urgent retrains), with manual triggers always available. The orchestrator must handle deduplication — don't run twice if both the schedule and an event fire at once.

---

## 3. Orchestration tools — the landscape

A handful of orchestrators dominate the ML world. They differ in execution model, ergonomics, and what they natively integrate with.

### 3.1 SageMaker Pipelines

AWS-native ML pipeline orchestrator. Defined in Python via the SageMaker SDK; compiles to a JSON spec executed by the SageMaker service.

- **Best for:** AWS-native ML stacks; tight integration with SageMaker Training, Processing, Tuning, Model Registry, Endpoints.
- **Strengths:** zero infrastructure to manage; lineage is captured automatically; integrates cleanly with the SageMaker Model Registry.
- **Weaknesses:** ties you to SageMaker; less expressive than general-purpose orchestrators; mixing non-ML steps is awkward.

### 3.2 Step Functions

AWS's general workflow orchestrator. State machine written in Amazon States Language (JSON DSL). Each step is a call to AWS service (Lambda, ECS, SageMaker, DynamoDB).

- **Best for:** workflows that mix ML and non-ML steps, or when ML pipelines need to call out to other AWS services for orchestration of broader business processes.
- **Strengths:** rock-solid execution; great UI; handles long-running workflows up to a year; cheap.
- **Weaknesses:** JSON DSL is verbose; not ML-specialized; you'll wire up SageMaker job calls by hand.

### 3.3 Airflow / MWAA

The veteran. DAGs written in Python; scheduler + workers + metadata DB.

- **Best for:** teams with existing Airflow culture, or where the data engineering team already runs Airflow for batch ETL.
- **Strengths:** vast operator library; battle-tested; well-known.
- **Weaknesses:** scheduler can be a bottleneck; DAG definitions and task execution are awkward to combine (DAG file runs *every* scheduler tick); not ML-native — you bring your own train/eval/register steps.

MWAA is the managed AWS version. Less ops, same Airflow.

### 3.4 Kubeflow Pipelines

Kubernetes-native. DAGs as containers; each step is a pod. Argo Workflows underneath.

- **Best for:** organizations already on Kubernetes, where ML and the rest of platform engineering share infrastructure.
- **Strengths:** Kubernetes-native; great for hybrid/multi-cloud; rich ecosystem (KFServing, Katib for HPO, KFP UI).
- **Weaknesses:** operational complexity of Kubernetes; KFP versioning and upgrades are non-trivial.

### 3.5 Vertex AI Pipelines

GCP's managed Kubeflow Pipelines. Same DSL (KFP SDK), no infrastructure to manage.

### 3.6 Metaflow

Netflix's open-source orchestrator. Python-native; works locally and scales to AWS Batch / EKS / SageMaker behind the same API.

- **Best for:** data-scientist-friendly workflows where the gap between "running on my laptop" and "running in production" should be minimal.
- **Strengths:** lovely developer ergonomics; native versioning of data and code per run.
- **Weaknesses:** smaller ecosystem; less mature than alternatives.

### 3.7 Prefect / Dagster

Modern Python-native orchestrators. Dagster in particular treats data assets as first-class and tracks lineage at the column level. Smaller in the ML space but growing.

### 3.8 The choice in practice

The decision is rarely made on technical merit alone. The right orchestrator is usually **whatever your platform team already operates**. If you're starting fresh on AWS, SageMaker Pipelines is the path of least resistance for ML-specific work, Step Functions when you need broader orchestration. If you're on Kubernetes, Kubeflow or KFP-on-Vertex. If you're inheriting Airflow, stay on Airflow.

---

## 4. CI/CD/CT — the three letters that define ML release engineering

Regular software has one moving part: code. ML has three: **code + data + model**. CI/CD/CT is the discipline of automating their joint release.

### 4.1 CI — Continuous Integration

Triggered on every code change. Run fast tests that don't require expensive compute.

What CI checks for ML code:

- **Unit tests** on data transformations, preprocessing logic, custom loss functions, custom layers.
- **Type checks** (mypy, pyright).
- **Lint** (ruff, black).
- **Smoke training** — run the full training pipeline on a tiny subset (e.g., 1000 rows, 1 epoch) to catch breakage early. Should take minutes, not hours.
- **Inference smoke test** — load the trained tiny model, run a sample input, check output shape and dtype.
- **Container build** — ensure the inference and training containers build cleanly.
- **Schema tests** — does the data contract still hold? Are all expected columns present?

CI's job is to catch obvious breakage in minutes, before expensive downstream work runs.

### 4.2 CD — Continuous Deployment

Once code passes CI and a model is trained and registered, automated deployment kicks in.

A typical CD pipeline for an ML model:

```
   code merged to main
        │
        ▼
   build inference container + push to ECR (immutable digest)
        │
        ▼
   trigger training pipeline (full data)
        │
        ▼
   offline evaluation: candidate vs baseline
        │ (pass)
        ▼
   register model in registry → state: staging
        │
        ▼
   deploy to staging endpoint
        │
        ▼
   shadow traffic comparison vs prod for N hours
        │ (no regression)
        ▼
   automated promotion to → approved
        │
        ▼ (or: human approval gate)
   promote to production via canary rollout
        │
        ▼
   monitor for M hours, auto-rollback on regressions
```

The whole flow runs without human intervention in the happy path. Humans intervene only at gates that policy requires (e.g., "production deploy requires manager sign-off").

### 4.3 CT — Continuous Training

The retraining loop. Triggered by:
- **Schedule** (every Sunday).
- **Data signals** — new labeled batch, distribution drift, accuracy drop.
- **Code signals** — new model architecture released.
- **Manual** — incident response.

CT is what closes the lifecycle loop. Without it, your team manually retrains, gets bored or busy, and models go stale.

### 4.4 The combined picture

```
   Code commit ──▶ CI
                    │
                    ▼
                  pass?
                    │
                    ▼
   Data event ──▶ CT (triggers training)
                    │
                    ▼
                  trained model
                    │
                    ▼
                   CD (registry → staging → prod)
                    │
                    ▼
                  in production
                    │
                    ▼
                  monitoring
                    │
                    ▼ (drift detected)
                   CT (retrain)
                    │
                    ▼
                   ... (the loop)
```

### 4.5 What's different from regular software CI/CD

Five things worth being able to articulate in an interview:

1. **Data is an input to "the build."** A change in data should be able to trigger a release, just like a change in code. Most regular CI/CD systems don't think this way.
2. **Outputs are not deterministic.** Same training code + same data + same hyperparameters can produce subtly different models (GPU non-determinism, random seeds). "Did the test pass?" becomes "did the metrics stay within tolerance?"
3. **Validation gates require eval, not just tests.** A passing build is necessary but not sufficient; the model must demonstrably outperform the baseline.
4. **Deployment is gradual, not atomic.** Shadow → canary → ramp, not a single cutover. Because model regressions are subtle (works for 99% of users, breaks for 1%), you need to validate against real traffic.
5. **Rollback is non-trivial.** The previous model version must be retained, warm, and routable. Code rollback is trivial; model rollback requires infrastructure.

---

## 5. Hyperparameter optimization (HPO)

Searching the space of hyperparameters (learning rate, batch size, layer counts, regularization, optimizer, schedule) to find the best configuration.

### 5.1 Why bother

For a fixed model architecture and dataset, hyperparameter choice can move your headline metric by several percentage points. That's often more than what a model architecture change buys. The catch: HPO is expensive, so you do it selectively.

### 5.2 The search strategies

**Grid search.** Try every combination of values from a discrete grid. Exhaustive but wasteful — most of the grid is uninteresting.

**Random search.** Sample combinations randomly from defined ranges. Surprisingly effective — often beats grid for the same compute budget, because most hyperparameters don't matter for any given problem and random sampling explores the few that do.

**Bayesian optimization.** Model the objective function with a Gaussian process (or similar); pick the next configuration that maximizes expected improvement. Spends compute where it's most informative. Widely used in production (SageMaker Automatic Model Tuning).

**Hyperband / Successive Halving / ASHA.** Early stopping for HPO. Run many configurations briefly; promote only the promising ones to longer training. Dramatically more efficient than running every config to completion.

**Population-based training (PBT).** Train a population in parallel; periodically replace bad performers with mutated copies of good performers. Allows hyperparameters to *change during training*. Used heavily at DeepMind for RL.

**Multi-fidelity methods** combine many of these: start cheap (1 epoch, small data), promote the best, run them longer, eventually run the very best to completion.

### 5.3 Practical tuning order

You don't tune everything. Rough order of importance for most deep models:

1. Learning rate (the single most important).
2. Learning rate schedule (warmup, decay).
3. Batch size (limited by memory).
4. Optimizer choice and its hyperparameters.
5. Weight decay / regularization.
6. Model architecture details (layers, hidden size, dropout).

Anything past #5 usually has diminishing returns versus the compute spent.

### 5.4 What HPO infrastructure looks like

A managed HPO service (SageMaker Automatic Model Tuning, Vertex AI Vizier, KFP Katib) gives you:
- A specification of the search space.
- A strategy (Bayesian, random, Hyperband).
- A budget (max parallel trials, max total trials, max time).
- Automatic parallelization across compute.
- A leaderboard of trials and their metrics.

The "trials" are training jobs; the service orchestrates them, picks hyperparameters intelligently, kills early-stopped trials, returns the best.

### 5.5 Costs and pitfalls

- **HPO can blow up budgets** — 100 trials × 8 GPU-hours × $5/GPU-hour = $4000 per HPO sweep. Set hard limits.
- **Overfitting the validation set.** If you do thousands of HPO trials, you're effectively training on the validation set via the hyperparameter choice. Hold out a final test set you never look at during HPO.
- **HPO results don't transfer when data changes.** A great config from January may be wrong in June. Periodic re-tuning is expected.

---

## 6. Experiment tracking

Every training run should leave an auditable record. The system that captures this is the **experiment tracker**.

### 6.1 What gets tracked

For each run:

- **Hyperparameters** — every knob set, even if at default.
- **Metrics over time** — loss, accuracy, validation metrics, learning rate, gradient norms.
- **Artifacts** — final model, sample predictions, learned embeddings, plots.
- **System metrics** — GPU utilization, memory, training throughput.
- **Code reference** — Git commit hash of the training code.
- **Dataset reference** — version / snapshot of the data used.
- **Environment** — container image digest, dependency lockfile.
- **Tags** — searchable labels (`experiment=new-loss-function`, `owner=alice`).

### 6.2 Why it's separate from the model registry

A subtle but important distinction (asked in interviews):

- **Experiment tracker** captures *every* training run. Most are throwaway exploration.
- **Model registry** captures only the small subset of runs that you intend to deploy or share.

You promote a run from "tracked experiment" to "registered model" when it's been evaluated and is a candidate for deployment. The tracker is exploratory; the registry is governed.

The same tool sometimes serves both (MLflow does), but the conceptual separation matters.

### 6.3 The tools

- **MLflow** — most common open-source; runs anywhere; integrates with SageMaker, Databricks, Kubeflow.
- **Weights & Biases (wandb)** — premium UX, strong visualization; SaaS.
- **SageMaker Experiments** — native AWS option, integrated with SageMaker Pipelines and Training jobs.
- **Vertex AI Experiments** — GCP equivalent.
- **Comet, Neptune.ai** — competitors to W&B with similar value props.

### 6.4 What good experiment tracking enables

- **Comparing runs side-by-side** — "did the new optimizer help, or was it noise?"
- **Reproducing past results** — "what config produced last quarter's leading model?"
- **Avoiding repeated work** — "did anyone try this hyperparameter combo already?"
- **Producing reports** — "here's the table of all candidate models with their tradeoffs."
- **Onboarding** — "how does the team train this model?" becomes "look at the tracked runs."

Teams that don't track experiments inevitably re-run them. Cost is real.

---

## 7. Reproducibility (revisited)

Block 3 covered this in detail. The pipeline angle:

A pipeline is reproducible if running it again on the same code + data + container produces a functionally equivalent model. Requirements:

1. **Containerize everything.** No "works on my laptop" steps.
2. **Pin the container image by digest**, not tag (Block 3 §6).
3. **Snapshot the data.** Read from `dataset_snapshot:abc123`, not `dataset:latest`.
4. **Pin random seeds** (with awareness of GPU non-determinism — bit-exact is hard, statistical is achievable).
5. **Lock all dependencies.** `requirements.txt` with exact versions, or `poetry.lock`.
6. **Capture the run.** Code commit, container digest, dataset snapshot, hyperparameters — all written to the experiment tracker.

The single test of reproducibility: **can a new engineer rebuild this model six months from now using only the registered metadata?** If yes, you have reproducibility. If they need to ask three people and dig through Slack, you don't.

---

## 8. Pipeline patterns for common ML workflows

A few specific pipeline shapes worth knowing.

### 8.1 The training pipeline

The most common shape, as in §1.1.

### 8.2 The feature backfill pipeline

When you add a new feature, you need it computed for all historical training dates.

```
for date in [start_date ... end_date]:
   compute_feature_for_date(date) → write to offline feature store
```

Parallelized by date. Idempotent per date (rerun-safe). Usually orchestrated as a map/parallel step.

### 8.3 The continuous-training pipeline

```
trigger (schedule or drift) → fetch latest labeled data
                            → re-snapshot training dataset
                            → train (warm-started from current prod or from scratch)
                            → evaluate vs current prod
                            → if better, register + auto-promote to staging
                            → shadow eval
                            → if no regression, canary → prod
```

The non-obvious bits: warm-starting can be much faster than from scratch, but introduces drift accumulation; sometimes you alternate periodic from-scratch retrains with frequent warm-starts.

### 8.4 The evaluation-only pipeline

Run a registered model against a new test set, report metrics. Used when:
- A regulator asks for fresh evaluation.
- You want to test a fairness slice you didn't evaluate before.
- You're comparing many registered models against a new benchmark.

Separating "evaluate" from "train" as its own pipeline is a useful discipline.

### 8.5 The data quality pipeline

A pipeline whose only job is to validate data before downstream pipelines consume it.

```
load → schema check → distribution check → freshness check → emit GOOD or BAD
```

If `BAD`, alert and block downstream. If `GOOD`, downstream pipelines see the validated dataset version.

### 8.6 The promotion / deployment pipeline

Separated from training. Triggered when a registered model transitions to `approved`.

```
fetch model from registry → build serving container → deploy to staging
                          → run integration tests → deploy to prod (canary → ramp)
                          → monitor → rollback or hold
```

Keeping deployment separate from training lets you redeploy a previously trained model without retraining (essential for rollback and infrastructure migrations).

---

## 9. The infrastructure underneath

A pipeline definition needs compute to actually run. The orchestration tool delegates execution to one of these.

### 9.1 Managed batch compute

**AWS Batch** — managed batch on EC2 (or Fargate for CPU). Handles queue, scaling, retries.
**SageMaker Processing / Training Jobs** — managed ML-specific containers. Auto-tears-down after the job.

These are the workhorses for periodic batch steps.

### 9.2 Spark / EMR / Glue

For data-heavy preprocessing steps that benefit from distributed compute. The orchestrator submits a Spark job to EMR or Glue and tracks completion.

### 9.3 Kubernetes

For pipelines on Kubeflow / Argo. Each step is a pod. Karpenter or cluster autoscaler provisions nodes.

### 9.4 Serverless steps

Lightweight steps (file validation, metadata updates, triggering downstream) run as Lambdas or Step Function service integrations. Avoids spinning up a container for trivial work.

### 9.5 The right compute for each step

A well-designed pipeline uses different compute for different steps:
- Validation step: Lambda.
- Feature computation: Spark on EMR.
- Training: SageMaker Training Job (on appropriate GPU).
- Evaluation: SageMaker Processing Job.
- Promotion: Lambda + Step Function.

Pipelines that run every step on the heaviest available compute are wasteful and slow.

---

## 10. Observability for pipelines

A pipeline that runs in production needs:

- **Run status dashboard.** Which pipelines are running, succeeded, failed, retrying.
- **Step-level logs.** stdout/stderr from each step, persisted (CloudWatch Logs).
- **Step-level metrics.** Runtime, success rate, retries.
- **End-to-end SLAs.** "Daily retraining pipeline must complete by 06:00 UTC." Alert if it doesn't.
- **Lineage view.** What pipeline produced this dataset / model / report.
- **Cost attribution.** Which pipeline burned $1000 of GPU-hours last week.

This is operational hygiene that pays for itself the first time the pipeline silently fails for a week.

---

## 11. Common pipeline anti-patterns (and the fixes)

Patterns you'll see in real codebases that signal trouble:

| Anti-pattern | Fix |
|--------------|-----|
| One giant Jupyter notebook that does everything | Decompose into pipeline steps with typed I/O |
| `if local: use small dataset else: use big dataset` branches in code | Parameterize the dataset; pipeline picks the right one |
| `import pandas; pd.read_csv("s3://...")` in random places | Centralize data access; pipeline passes dataset references |
| Training script that reads `current_date` mid-run | Use the pipeline's run date as the only "now" |
| Failures handled by catching exceptions and continuing | Let the step fail; let the orchestrator retry |
| Models written to `s3://prod-models/latest.bin` | Versioned writes; registry-managed promotion |
| "Just rerun it if it fails" without idempotency | Make every step idempotent; rerunning is safe |
| Hyperparameters hardcoded in script | Pass as pipeline parameters; track in experiment tracker |
| No way to run the pipeline locally | Provide a local runner with mocked data |
| Pipeline definitions live in one repo, training code in another, deployment configs in a third | Co-locate; treat the pipeline as the unit of release |

---

## 12. AWS reference stack for MLOps

A representative AWS-native MLOps architecture:

```
   GitHub / Phabricator
         │
         ▼
   ┌─────────────┐
   │ CodeBuild   │  CI: lint, test, build container
   └──────┬──────┘
          │  push container with immutable digest
          ▼
   ┌─────────────┐
   │ ECR         │  Container registry
   └──────┬──────┘
          │
          ▼
   ┌─────────────┐    triggered by    ┌────────────────┐
   │ EventBridge │ ◀──────────────────│ Data event (S3)│
   └──────┬──────┘     or schedule    │ Drift alarm    │
          │                            │ Manual         │
          ▼                            └────────────────┘
   ┌──────────────────────┐
   │ SageMaker Pipelines  │ (or Step Functions)
   │                      │
   │   ingest             │
   │   validate           │
   │   process (Glue/EMR) │
   │   train (SageMaker)  │
   │   evaluate           │
   │   register ─────────────────┐
   │                      │       │
   └──────────────────────┘       ▼
                           ┌─────────────────────┐
                           │ SageMaker Model     │
                           │ Registry            │
                           └──────┬──────────────┘
                                  │ ApprovalStatus change
                                  ▼
                           ┌─────────────────────┐
                           │ EventBridge         │
                           └──────┬──────────────┘
                                  │
                                  ▼
                           ┌─────────────────────┐
                           │ CodePipeline /      │
                           │ Step Functions      │
                           │   deploy to staging │
                           │   shadow eval       │
                           │   canary → prod     │
                           └─────────────────────┘
                                  │
                                  ▼
                           ┌─────────────────────┐
                           │ SageMaker Endpoint  │
                           │ (Block 4)           │
                           └─────────────────────┘
```

Throughout: **CloudWatch** for metrics + logs, **SageMaker Experiments** for tracked runs, **SageMaker Lineage** for automatic lineage capture.

This isn't the only stack. The same shape with Kubeflow + Argo on EKS is common; with Airflow as the orchestrator is also common. The components are roughly substitutable.

---

## 13. Tradeoffs and decisions you'll be asked about

### Schedule-based vs drift-based retraining
- **Schedule:** predictable cost; can over- or under-retrain.
- **Drift-based:** reactive; can be noisy (false alarms cause model treadmill).
- **Hybrid:** baseline schedule, drift triggers an early run.

### Warm-start vs from-scratch retraining
- **Warm-start:** much cheaper; risk of accumulated drift.
- **From-scratch:** clean slate; expensive.
- **Periodic refresh:** weekly warm-starts, monthly from-scratch.

### Build vs buy your orchestrator
- **Build:** rare and almost always a mistake at small/medium scale; tempting at very large scale where you've outgrown the open-source options.
- **Buy/adopt:** start with the off-the-shelf option that fits your existing infrastructure.

### Tight vs loose orchestrator-registry coupling
- **Tight (SageMaker Pipelines + SageMaker Registry):** less wiring; lineage automatic; locked into the vendor.
- **Loose (Airflow + MLflow Registry):** more flexibility; you wire lineage yourself.

### Mono-pipeline vs micro-pipelines
- **Mono:** one giant pipeline that does everything end-to-end. Easy to reason about; failure of one step kills the whole run.
- **Micro:** small composable pipelines (data quality, training, eval, deploy as separate flows). More moving parts; better isolation; easier to retry individual stages.

### Automated promotion vs human gate
- **Automated:** faster iteration; risk of bad models reaching prod.
- **Human gate:** safer; bottleneck on humans being available.
- **Hybrid:** automated for low-risk changes (retraining with same architecture), human gate for high-risk (architecture change, new use case).

---

## 14. Common interview questions

### Easier

**1. What does CI/CD/CT mean and how do they differ for ML vs regular software?**

Regular software has CI (run tests on code change) and CD (deploy on successful build). ML adds **CT (continuous training)** because the model is a function of data, and data changes independently of code. Differences from regular CI/CD:

- **Three moving parts** (code + data + model) instead of one.
- **Outputs aren't deterministic** — tests become "metrics within tolerance."
- **Validation requires evaluation, not unit tests** — the model must beat the baseline.
- **Deployment is gradual** (shadow → canary → ramp), not atomic.
- **Rollback requires infrastructure** to keep prior model versions warm and routable.

**2. Walk through a CI/CD pipeline for an ML model from code commit to prod deployment.**

```
code commit
  ↓ CI: lint, type-check, unit tests, smoke training on 1% data, container build
build container, push to ECR with immutable digest
  ↓ trigger
training pipeline runs (full data, distributed if needed)
  ↓
offline evaluation: candidate vs production baseline on frozen test set
  ↓ (pass)
register model in registry as `staging`
  ↓
deploy to staging endpoint, run shadow traffic for N hours
  ↓ (no regressions)
auto-promote to `approved` (or human gate)
  ↓
canary rollout: 1% → 5% → 25% → 100% over hours
  ↓ (monitoring clean)
mark `production`, deprecate old version (keep warm for rollback)
  ↓
monitor for delayed metrics (accuracy as labels arrive)
```

Every transition is gated; failures route to alerting and (usually) automatic rollback.

**3. What triggers retraining in your system?**

Three common triggers, often combined:

- **Schedule:** baseline cadence (e.g., weekly).
- **Drift signals:** data drift, prediction drift, or accuracy regression past thresholds.
- **New labeled data:** sufficient new labels accumulated since last training.

Plus manual triggers for incidents. The best systems use schedule as the baseline and drift to pull retraining forward when needed.

**4. What's the difference between an experiment tracker and a model registry?**

- **Experiment tracker** captures every training run — most are exploratory and never deployed. Optimized for searchability, comparison, and reproducibility of *all* attempts.
- **Model registry** captures the small subset of runs intended for deployment. Optimized for governance, versioning, lifecycle states, and rollback.

You promote a tracked run to a registered model when it's a deployment candidate. Some tools (MLflow) serve both; the conceptual split matters even when the storage is shared.

**5. Why is idempotency important for pipeline steps?**

Because retries are inevitable — transient infrastructure failures, preemption, scheduler quirks. If a step isn't idempotent, retrying it can corrupt outputs (e.g., double-inserting rows, half-written files mistaken for successful runs). With idempotency, the orchestrator can safely retry any failed step without manual cleanup. The standard mechanism is `INSERT OVERWRITE PARTITION` style writes (rewrite a target completely instead of appending), or write-then-rename for files (so a partial write is invisible).

---

### Medium

**6. How do you ensure a model evaluated in staging will behave the same in prod?**

Several disciplines combined:

- **Same container, same dependencies.** Staging and prod pull the same image digest. No "works in staging" version skew.
- **Same feature pipeline.** Staging reads from the same feature store as prod (or an exact mirror), not a manually-prepared dataset.
- **Shadow traffic.** Mirror real prod traffic to the staging endpoint; compare predictions on the same inputs.
- **Same hardware class.** Floating-point determinism can vary subtly across GPU generations.
- **Same inference config.** Decoding parameters, thresholds, post-processing must match.
- **Log model version on every request.** When investigating discrepancies, you can pin down exactly which version produced which output.

When things still diverge, the debug funnel from Block 4 (raw input → preprocessed tensor → weights hash → runtime → config → post-process) localizes the issue.

**7. How do you decide between "retrain on a schedule" vs "retrain on drift detection"?**

Drivers in the decision:

- **How fast does the world change?** Recommendation systems for trending content: drift-based, possibly hourly. Credit scoring: schedule-based, possibly quarterly.
- **How noisy are your drift signals?** Drift detection on small data is noisy and triggers spurious retrains. If you'd page on the alarm, you can retrain on it.
- **How cheap is retraining?** If a retrain costs $10K, you avoid triggering it unnecessarily. If $50, you can be liberal.
- **How quickly can you catch a regression after deployment?** If you have strong monitoring, you can afford more aggressive retraining; if not, you want fewer changes per week.

The pragmatic default is **schedule-based with drift as a tripwire that pulls retraining forward**. Pure drift-based is rare in practice — too jittery — and pure schedule-based is too slow for fast-moving systems.

**8. Walk through how you'd implement automated promotion from staging to production.**

```
trigger: model registered in staging state
  ↓
deploy candidate to staging endpoint (warm)
  ↓
shadow traffic enabled: mirror 100% of prod traffic to candidate
candidate's responses logged, not returned
  ↓
wait N hours (configurable, typically 4-24)
  ↓
compute comparison metrics:
  - prediction agreement vs prod
  - prediction distribution divergence
  - latency comparison
  - error rate
  - on subset where labels arrive in real time, accuracy
  ↓
gate: all metrics within acceptance thresholds?
  ├─ no → mark candidate as failed; alert owner; remain in staging
  └─ yes → proceed
        ↓
   (optional) human approval gate based on policy
        ↓
   transition state → approved
        ↓
   trigger deployment pipeline:
     canary 1% → 5% → 25% → 100%, each step gated on monitoring
        ↓
   mark previous prod as deprecated, keep warm for rollback
```

Key design choices: how long to shadow (longer = more confidence, slower iteration), what gates to automate vs require humans (more automation = faster, more risk), how to handle delayed metrics like accuracy (rely on proxies during the gate).

**9. Design a pipeline that backfills a new feature for 365 days of historical data.**

```
trigger: manual or scheduled "backfill request"
  ↓
parallelize by date:
   for each date in [start ... end]:
     map step:
       fetch raw events for that date from S3 / lake
       compute feature
       INSERT OVERWRITE PARTITION (offline feature store, date=X)
  ↓
verify completeness: every date has a partition
  ↓
update feature metadata: backfill complete, valid from start_date
```

Critical details:

- **Idempotent per partition.** Re-running a single date safely overwrites just that partition.
- **Parallel with a cap.** Don't unleash 365 concurrent jobs — you'll hit cluster quotas. Cap at e.g. 20 concurrent.
- **Resource scaling per partition** — older days may have less data; use a small instance.
- **Resume on failure.** If the backfill fails halfway, restarting it should only redo failed partitions.
- **Validation step at the end** — count rows, compare against expected, confirm no holes.
- **Communicate downstream** — once backfill completes, models can include this feature in training datasets that span the backfilled period.

**10. How do you handle pipeline failures? Walk through your incident response.**

Tiered response by severity:

**Tier 1 — transient infra failure (most common).** Pipeline retries automatically. No human intervention. Logged for trending.

**Tier 2 — pipeline failed after retries.** Alert routes to on-call.
- Open the orchestrator UI, find the failed step, read the logs.
- Identify cause: data issue, code issue, infrastructure issue.
- If data: alert upstream data team; possibly skip this run if not critical, or run with prior day's data as a fallback.
- If code: revert the offending commit; redeploy; re-trigger.
- If infrastructure: file infra ticket, wait, retry.

**Tier 3 — silent corruption.** The pipeline ran but produced bad output. Caught by validation steps, drift monitoring, or downstream complaints.
- Halt downstream consumers immediately.
- Identify scope of bad data via lineage.
- Roll back affected models if any were trained on bad data.
- Re-run the corrupted partition / pipeline run.
- Run a postmortem.

**Always:** post-incident, add a validation check that would have caught this failure mode earlier. Pipelines accumulate validation over time as a museum of past pain.

**11. Your team is doing HPO with 200 trials per run and burning the GPU budget. How do you reduce cost without losing model quality?**

Several levers:

- **Use Hyperband / ASHA instead of grid or full-completion runs.** Early-stop bad configurations after a fraction of the budget; only run the best to completion. 5-10× cost reduction with minimal quality loss.
- **Switch from random to Bayesian search.** Spends compute where it's most informative.
- **Reduce search space.** Most hyperparameters don't matter for any specific problem. Fix the unimportant ones; tune only the top 3-5.
- **Use spot instances for trials.** Trials are short and restart-able; spot fits perfectly.
- **Warm-start from prior HPO.** If you've tuned this model before, start the new search near the prior best, not from scratch.
- **Lower-fidelity proxy.** HPO on a subset of data or with fewer epochs; final retrain at full fidelity using the best config.
- **Cap concurrency.** 200 trials in parallel is wasteful if Bayesian search benefits from sequential information; cap at 8-16 concurrent.

A combination of these often cuts HPO cost by 80% without measurable quality loss.

**12. How would you migrate a team from notebooks to a proper pipeline?**

Incremental, not big-bang:

1. **Pick one model.** Don't try to migrate everything at once.
2. **Identify pipeline steps.** From the notebook, extract logical chunks: data load, preprocess, train, evaluate. Each becomes a function.
3. **Containerize.** Build a single container that can run any step; later split if needed.
4. **Add typed I/O.** Each step reads/writes to S3 paths or registry IDs, not in-memory variables.
5. **Wire into an orchestrator.** Start with a simple sequential pipeline mirroring the notebook flow.
6. **Add idempotency.** Make steps safe to retry.
7. **Add experiment tracking.** Log every run to MLflow/SageMaker Experiments.
8. **Add the registry.** Promote successful runs.
9. **Add CI** — smoke tests, container builds.
10. **Add CD + scheduled retraining** last.

The notebook stays usable throughout — for new exploration, ad-hoc analysis, debugging — but the pipeline becomes the path to production.

---

### Harder

**13. Design a continuous training system for a model where labels arrive 30 days after predictions.**

The label delay is the central design problem. You can't measure today's model on today's predictions; you have to wait a month.

**Architecture:**

```
   Inference logs → S3 (every prediction logged with timestamp, features, model version)
       │
   Labels (chargebacks, conversions, etc.) → S3 (with reference to original prediction)
       │
   Daily join pipeline: match predictions from D-30 with labels arriving now
       ↓
   Compute D-30 accuracy by model version
       ↓
   Store in evaluation history table
       ↓
   Drift / accuracy monitoring pipeline runs daily:
     - Look at last 7 days of joined labels
     - Flag: accuracy of current prod model drops past threshold?
     - Flag: prediction drift suggesting world has changed?
       ↓
   Retraining triggered by: schedule (weekly), accuracy regression, OR prediction drift
       ↓
   Training pipeline runs (Block 2)
       ↓
   Evaluation: candidate vs current prod, on labels that have arrived
       (NB: this evaluates the candidate on 30-day-old predictions
        — not a perfect proxy for how it'll do going forward,
        but the best we have)
       ↓
   Registry → staging → shadow on live traffic for prediction drift
       ↓
   Canary → ramp → prod
       ↓
   30 days later, evaluate prod model on freshly-arrived labels
```

**Hard parts to flag:**

- **Online evaluation must use proxies** — prediction distribution drift, business KPIs that arrive faster (CTR, etc.), shadow comparison vs prod. You cannot wait 30 days to know if the new model is bad.
- **Cold model risk** — what if the new model is genuinely bad and you only learn 30 days later? Mitigations: aggressive shadow testing pre-deployment, slow canary ramp, multiple intermediate checkpoints during ramp.
- **Feedback loops** — if the model rejects fraudulent transactions, you may never see the "would have been fraud" labels for those. Account for selection bias by reserving a small holdout that gets approved regardless.
- **Reservoir of trusted labels** — maintain a curated, slowly-evolving golden set for sanity checking, independent of the production label stream.

**14. Your platform supports 50 ML teams. How do you give them flexibility without chaos?**

Build a **shared MLOps platform** with strong defaults and escape hatches.

**Standardize:**
- The orchestrator (one, not three).
- The model registry.
- The container base images.
- The feature store.
- The monitoring stack.
- The deployment patterns (shadow → canary → ramp).
- The lineage capture.

**Let teams own:**
- Their model code.
- Their hyperparameters.
- Their training data (within shared governance).
- Their evaluation criteria.
- Their retraining schedule.

**Provide platform primitives:**
- A pipeline template library — "here's a starter pipeline; customize the train step."
- A self-service onboarding flow — "register your model in 10 minutes."
- Shared dashboards for monitoring + cost.
- An on-call rotation for the platform itself, separate from team on-call.

**Govern centrally:**
- Promotion to prod requires a model card.
- All training runs use the shared experiment tracker.
- All deployments go through the standard rollout pattern.
- Cost is attributed back to teams; budgets enforced.

The principle is **"paved road, not walled garden."** Teams that follow the recommended path get everything for free; teams that go off-road can, but they own the consequences.

**15. Your nightly retraining pipeline started silently producing worse models a month ago. Walk through your investigation.**

**Confirm the regression is real.**
- Look at logged accuracy / business metrics over the last 90 days. Is the drop continuous, or did it happen at one specific point?
- Check whether the offline eval gates fired but were ignored.

**Identify the inflection point.**
- A specific date when models started degrading.
- Cross-reference with deployments, data pipeline changes, dependency bumps, schema changes.

**Walk the lineage backward from a known-bad model.**
- What dataset snapshot did it train on?
- What did that snapshot look like — row count, distribution by key features, label distribution?
- Compare against a snapshot from before the regression.

**Common culprits:**
- **Upstream data change.** A feature pipeline started silently producing nulls; the model trained on garbage data.
- **Schema change.** A column was renamed; the training script silently ignored it.
- **Dependency bump.** A library update changed numerical behavior; not caught because tests checked output shape, not value.
- **Selection bias.** A change in how training data is sampled (filter, time window) excluded important cases.
- **Label drift.** The labeling process changed (different annotators, different guidelines).
- **Container drift.** Someone re-tagged the base image without bumping the version pin.

**The fix.**
- Roll back to the last known-good model (from registry).
- Identify the root cause and fix it.
- Backfill any retrains that depend on this fix.
- Add a validation check that would have caught this failure mode.

**The systemic fix.**
- Why did this go undetected for a month? Strengthen monitoring (accuracy as labels arrive, prediction drift, training data quality checks). Add a "production model freshness vs baseline" alarm.

**16. Design HPO for a model that takes 8 hours to train per trial and where you have a 7-day deadline.**

7 days = 168 hours. 168 / 8 = 21 sequential trials max. Need parallelism and intelligent search.

**Strategy:**

- **Parallel trials.** Run 8 concurrent trials. 168 hours / 8 trials = 21 hours per "round" — you can do ~8 rounds.
- **Hyperband / ASHA.** Don't run every trial to completion. First round: 64 trials at 1/8 fidelity (1 hour each, 8 concurrent → 8 hours total). Promote top 16. Second round: 16 trials at 1/4 fidelity (2 hours each, 8 concurrent → 4 hours total). Promote top 4. Third round: 4 trials at full fidelity (8 hours each, 8 concurrent → 8 hours). Total: ~20 hours for ASHA. Then iterate.
- **Bayesian optimizer over the configs surviving early rounds** — focus compute on promising regions.
- **Reduce search space first.** Spend day 1 doing a coarse random search over a wide space, then narrow.
- **Warm-start each trial** if applicable (start from a pretrained checkpoint).
- **Cap with a budget enforcer** — kill any trial showing no improvement after early steps.

**Operational structure:**

```
Day 1: coarse random search over wide space (64 short trials at 1/8 fidelity)
Day 2: analyze, narrow space, run ASHA with promotions
Days 3-5: Bayesian search in the narrowed space, full fidelity for survivors
Day 6: final candidates trained to convergence
Day 7: evaluate, pick winner, document
```

The constraint forces discipline. If you tried to grid-search this, you'd cover ~3 hyperparameters with 4 values each in the time available.

**17. How would you migrate your MLOps stack from Airflow + custom registry to SageMaker Pipelines + SageMaker Registry without downtime?**

A multi-quarter migration. Big-bang switchovers are how you cause SEVs.

**Phase 1 — observe and prepare.**
- Catalog every existing pipeline and its dependencies.
- Inventory all models in the custom registry.
- Build SageMaker Pipelines equivalents of 1-2 pilot pipelines in parallel — they coexist, comparing outputs.

**Phase 2 — shadow.**
- New SageMaker pipelines run alongside Airflow, producing parallel outputs.
- Compare model quality; verify lineage is captured.
- Migrate the model registry: dual-write to both old and new registries.

**Phase 3 — switchover, one model at a time.**
- For each model: cut the deployment pipeline to read from SageMaker Registry.
- Run for 2-4 weeks in this dual state; if no issues, decommission Airflow pipeline for that model.

**Phase 4 — sunset.**
- Once all models migrated, stop dual-writes to old registry.
- Decommission Airflow.
- Archive old registry as read-only history.

**Critical discipline:**
- **Never cut over more than one model at a time without weeks of dual-running.**
- **Keep both systems' outputs comparable** during transition.
- **Owner-by-owner communication** — model owners must validate the new path for their models, not have it imposed.
- **A clear rollback plan** at every step. "We're rolling back model X to Airflow tomorrow" must be a one-day operation.

Total timeline for a real migration of any size: 3-9 months. Be honest with stakeholders.

---

## 15. Exercises

### Exercise A (15 min) — Design a CT pipeline

Pick a use case you know (recommendations, fraud, ranking, spam filtering). Design the continuous training pipeline end to end. Specify:
- What triggers retraining?
- What does the training step look like?
- What's the evaluation gate?
- How does deployment proceed from staging to prod?
- What metrics do you monitor post-deploy?
- How do you detect a regression?

### Exercise B (10 min) — Find the anti-patterns

Review a real ML codebase you've worked on (or a public one — Hugging Face transformers fine-tuning examples are good). List the pipeline anti-patterns from §11 that appear. For each, sketch how you'd refactor.

### Exercise C (15 min) — Tradeoff decision

You manage a model that's currently retrained nightly via cron. Your team's data scientists are pushing for drift-based retraining instead. Write a 1-page proposal for which approach to adopt, including:
- The case for each.
- The hidden costs of each.
- Your recommendation, with the conditions that would change it.
- The monitoring you'd need either way.

---

## 16. Recap — the spine of Block 5

- **ML pipelines are DAGs of containerized steps** with typed I/O, idempotency, determinism, and isolation. The lifecycle is the canonical shape: ingest → process → train → evaluate → register → deploy.
- **Triggers** come from schedules, events, or humans. Production pipelines combine schedule (baseline) + event-driven (urgency) with manual escape hatches.
- **Orchestrators** include SageMaker Pipelines, Step Functions, Airflow, Kubeflow, Vertex AI Pipelines, Metaflow. Pick the one that fits your existing infrastructure.
- **CI/CD/CT** is the discipline of automating code, deployment, and training together. ML's complications: three moving parts, non-deterministic outputs, gradual deployment, real rollback infrastructure.
- **HPO** is essential but expensive — use intelligent strategies (ASHA, Bayesian) and tune only the few hyperparameters that matter.
- **Experiment tracking** captures every run; the **model registry** captures the subset you intend to deploy. They are different tools doing different jobs.
- **Pipeline observability** is non-negotiable — run status, step logs, end-to-end SLAs, lineage, cost attribution.
- **Pipeline anti-patterns** (notebooks, hardcoded params, non-idempotent steps, silent failures) compound into operational pain. Catch them early.
- The strongest MLOps platforms **standardize the road and let teams own their cars** — paved paths for common workflows, escape hatches for edge cases.

---

**Next:** [Block 6 — Monitoring, Observability & Reliability](06_monitoring.md)
